"""V9a-1 Unified Adaptive Commander + O(M) ISAB Squad Drafter (CommanderV9Policy — V9-77M-SweetSpot).

Apples-to-apples architecture upgrade over V8 Turbo (exact GRID_CH=36, 157 train / 16 unseen stages,
200 train / 16 unseen ops, 734 demos; no multi-skill/modules yet):
 1. V9-77M-SweetSpot (~68-70M Combat / ~75-78M Total):
    d_model=448, n_heads=7 (d_head=64), stem_ch=192, n_latents=16 (L = 1+8+8+16 = 33).
 2. 2L GridSelfAttnBlockV9 with Route-DAG pair_bias [140, 140, 4] -> n_heads additive bias,
    gathered on the fly from a precomputed [N_stages+1, 140, 140, 4] table (never stored in rollout/SIL!).
 3. 6L Perceiver: layers 0..1 Dense SwiGLU; layers 2..5 Frame-Gated Aux-Loss-Free MoE:
    - 1 Shared Expert (d_ff=512) + 16 Routed Experts (d_ff=768, Top-2)
    - core_valid-masked frame_ctx (never unmasked x.mean(dim=1)!)
    - Aux-Loss-Free router_bias [16] buffer (biases Top-2 selection ONLY; unbiased softmax weights;
      NEVER mutated inside forward() — updated strictly via update_moe_biases() once per PPO macro-batch!)
    - Drop-Free Grouped Dispatch (zero capacity-dropping, exact train==eval parity, torch.compile safe!)
 4. Continuous Leaky 8F + 8S Multi-Timescale Memory ([B, 16, 448]):
    Slots 0..7 update-gate bias = 0.0 (fast), slots 8..15 update-gate bias = -2.0 (~8-step slow decay).
    Zero extra ONNX inputs, zero clock-phase bugs under NOOP-skipping or SIL right-aligned chunks!
 5. Preserves V8's future_wave_head, SymlogTwoHotValueHead, and DraftHeadV9ISAB (O(M) ISAB-16).
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Categorical

from route_dag_v9 import PAIR_BIAS_CH


GRID_CH = 36
OP_STATIC_DIM = 26
SQUAD_DIM = 37
GLOBAL_DIM = 19
ENTITY_DIM = 16
EVENT_DIM = 15
DIR_GEOM_DIMS = 8
STAGE_PREVIEW_DIM = 8
DRAFT_PERF_DIM = 4


def _compiler_disable(fn):
    """Wrap drop-free dynamic grouped MoE dispatch so torch.compile compiles the full surrounding graph cleanly."""
    if hasattr(torch, "compiler") and hasattr(torch.compiler, "disable"):
        return torch.compiler.disable(fn)
    return fn


def masked_logits(logits: torch.Tensor, valid_mask: torch.Tensor) -> torch.Tensor:
    """Float-safe masking with -1e4 (never -inf so INT8 & reverse KL never produce NaN)."""
    m = valid_mask.to(dtype=logits.dtype)
    has_any = (m.sum(dim=-1, keepdim=True) > 0.5)
    safe_m = torch.where(has_any, m, torch.ones_like(m))
    return logits.float() + (1.0 - safe_m.float()) * (-1e4)


def make_2d_coords(H: int, W: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    """Continuous extrapolable 2D tile coordinates [1, H*W, 4]."""
    ys = torch.arange(H, device=device, dtype=dtype)
    xs = torch.arange(W, device=device, dtype=dtype)
    gy, gx = torch.meshgrid(ys, xs, indexing="ij")
    y_norm = gy / max(1.0, float(H - 1))
    x_norm = gx / max(1.0, float(W - 1))
    y_cen = (gy - 0.5 * float(H - 1)) / 6.0
    x_cen = (gx - 0.5 * float(W - 1)) / 8.0
    return torch.stack([y_norm, x_norm, y_cen, x_cen], dim=-1).reshape(1, H * W, 4)


class MaskedRMSNorm2d(nn.Module):
    """Explicit NCHW RMSNorm2d (no GroupNorm opset-18 bug, no Transpose overhead)."""
    def __init__(self, channels: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(1, channels, 1, 1))
        self.eps = eps

    def forward(self, x: torch.Tensor, valid_mask_2d: torch.Tensor) -> torch.Tensor:
        rms = torch.rsqrt(x.float().pow(2).mean(dim=1, keepdim=True) + self.eps).to(x.dtype)
        return x * rms * self.weight.to(x.dtype) * valid_mask_2d.to(x.dtype)


class LeanMaskedResBlock2d(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.c1 = nn.Conv2d(channels, channels, 3, padding=1, bias=False)
        self.n1 = MaskedRMSNorm2d(channels)
        self.c2 = nn.Conv2d(channels, channels, 3, padding=1, bias=False)
        self.n2 = MaskedRMSNorm2d(channels)

    def forward(self, x: torch.Tensor, valid_mask_2d: torch.Tensor) -> torch.Tensor:
        h = F.silu(self.n1(self.c1(x), valid_mask_2d))
        h = self.n2(self.c2(h), valid_mask_2d)
        return (x + h) * valid_mask_2d.to(x.dtype)


class ExportSafeMHA(nn.Module):
    """Dual-path MHA with optional additive pairwise attention bias [B, n_heads, Lq, Lk]:
    - Training / GPU (mobile_export=False): Fused F.scaled_dot_product_attention.
    - ONNX Export (mobile_export=True): Explicit Q/K/V/O matmuls + float -1e4 mask (opset-17 INT8 safe).
    """
    def __init__(self, d_model: int, n_heads: int):
        super().__init__()
        assert d_model % n_heads == 0
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.scale = 1.0 / math.sqrt(self.head_dim)
        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.o_proj = nn.Linear(d_model, d_model)
        self.mobile_export = False

    def forward(
        self,
        q_in: torch.Tensor,
        kv_in: torch.Tensor,
        kv_valid_mask: torch.Tensor | None = None,
        attn_bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        B, Lq, D = q_in.shape
        Lk = kv_in.shape[1]
        q = self.q_proj(q_in).view(B, Lq, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(kv_in).view(B, Lk, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(kv_in).view(B, Lk, self.n_heads, self.head_dim).transpose(1, 2)

        if not self.mobile_export:
            attn_mask = None
            if kv_valid_mask is not None:
                attn_mask = (1.0 - kv_valid_mask.to(q.dtype)).view(B, 1, 1, Lk) * (-1e4)
            if attn_bias is not None:
                ab = attn_bias.to(q.dtype)
                attn_mask = ab if attn_mask is None else (attn_mask + ab)
            out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, scale=self.scale)
            out = out.transpose(1, 2).reshape(B, Lq, D)
            return self.o_proj(out)

        scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale
        if attn_bias is not None:
            scores = scores + attn_bias.to(scores.dtype)
        if kv_valid_mask is not None:
            bias = (1.0 - kv_valid_mask.to(scores.dtype)).view(B, 1, 1, Lk) * (-1e4)
            scores = scores + bias
        attn = F.softmax(scores.float(), dim=-1).to(v.dtype)
        out = torch.matmul(attn, v).transpose(1, 2).reshape(B, Lq, D)
        return self.o_proj(out)


class DenseFFN(nn.Module):
    def __init__(self, d_model: int, d_ff: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Linear(d_ff, d_model),
        )

    def forward(self, x: torch.Tensor, core_valid: torch.Tensor | None = None):
        return self.net(x), None


class SwiGLUFFN(nn.Module):
    """Dense SwiGLU FFN for the first 2 Perceiver layers."""
    def __init__(self, d_model: int, d_ff: int):
        super().__init__()
        self.w_gate = nn.Linear(d_model, d_ff)
        self.w_up = nn.Linear(d_model, d_ff)
        self.w_down = nn.Linear(d_ff, d_model)

    def forward(self, x: torch.Tensor, core_valid: torch.Tensor | None = None):
        return self.w_down(F.silu(self.w_gate(x)) * self.w_up(x)), None


@_compiler_disable
def _drop_free_grouped_dispatch(
    x: torch.Tensor,
    topk_idx: torch.Tensor,
    topk_w: torch.Tensor,
    W1: torch.Tensor,
    b1: torch.Tensor,
    W2: torch.Tensor,
    b2: torch.Tensor,
    n_routed: int,
) -> torch.Tensor:
    """Drop-free grouped dispatch across E routed experts:
    - Zero capacity-dropping (every frame gets its exact Top-2 experts)
    - Sparse 2/E compute and memory (no [B, D, d_ff] weight gather explosion)
    - Exact numerical parity (<1e-6) with B=1 mobile Gather->MatMul path!
    """
    B, L, D = x.shape
    K = topk_idx.shape[1]
    flat_e = topk_idx.reshape(-1)
    flat_b = torch.arange(B, device=x.device).unsqueeze(1).expand(B, K).reshape(-1)
    flat_w = topk_w.reshape(-1)

    order = torch.argsort(flat_e, stable=True)
    sorted_e = flat_e.index_select(0, order)
    sorted_b = flat_b.index_select(0, order)
    sorted_w = flat_w.index_select(0, order)

    counts = torch.bincount(sorted_e, minlength=n_routed).tolist()
    x_sorted = x.index_select(0, sorted_b)  # [B*K, L, D]

    w1_t = W1.to(x.dtype)
    b1_t = b1.to(x.dtype)
    w2_t = W2.to(x.dtype)
    b2_t = b2.to(x.dtype)

    y_chunks = []
    off = 0
    for e, cnt in enumerate(counts):
        if cnt == 0:
            continue
        xe = x_sorted[off : off + cnt]  # [cnt, L, D]
        he = F.gelu(torch.matmul(xe, w1_t[e]) + b1_t[e])
        ye = torch.matmul(he, w2_t[e]) + b2_t[e]
        y_chunks.append(ye * sorted_w[off : off + cnt].view(cnt, 1, 1))
        off += cnt

    out = x.new_zeros((B, L, D))
    if y_chunks:
        y_sorted = torch.cat(y_chunks, dim=0)
        out.index_add_(0, sorted_b, y_sorted)
    return out


class FrameGatedMoEFFNV9(nn.Module):
    """Frame-Gated Aux-Loss-Free Sparse MoE (1 Shared Expert + 16 Routed Experts Top-2):
    - Uses core_valid-masked mean for frame_ctx (padded entity tokens never pollute routing!).
    - DeepSeek-V3 Aux-Loss-Free routing: `scores + router_bias` selects Top-2 indices,
      UNBIASED `softmax(scores_topk)` computes gating weights!
    - NEVER mutates `router_bias` inside forward() — returns detached `expert_counts [16]`
      so the trainer updates `router_bias` strictly ONCE per PPO macro-batch (never in SIL!).
    - Dual path: Drop-Free Grouped Dispatch in training/eval; B=1 Gather->MatMul in mobile_export.
    """
    def __init__(
        self,
        d_model: int = 448,
        d_ff_shared: int = 512,
        d_ff_moe: int = 768,
        n_routed: int = 16,
        top_k: int = 2,
    ):
        super().__init__()
        self.d_model = d_model
        self.d_ff_shared = d_ff_shared
        self.d_ff_moe = d_ff_moe
        self.n_routed = n_routed
        self.top_k = top_k

        # 1 Always-On Shared Expert (d_ff=512)
        self.shared_fc1 = nn.Linear(d_model, d_ff_shared)
        self.shared_fc2 = nn.Linear(d_ff_shared, d_model)

        # Frame-level FP32 router + Aux-Loss-Free router_bias buffer (NEVER mutated in forward!)
        self.router = nn.Linear(d_model, n_routed)
        self.register_buffer("router_bias", torch.zeros(n_routed, dtype=torch.float32))

        # 16 Routed Experts stored in MatMul-ready [E, in, out] layout (zero runtime Transpose!)
        self.W1 = nn.Parameter(torch.empty(n_routed, d_model, d_ff_moe))
        self.b1 = nn.Parameter(torch.zeros(n_routed, d_ff_moe))
        self.W2 = nn.Parameter(torch.empty(n_routed, d_ff_moe, d_model))
        self.b2 = nn.Parameter(torch.zeros(n_routed, d_model))

        self.mobile_export = False
        self._reset_parameters()

    def _reset_parameters(self):
        with torch.no_grad():
            # Correct fan_in initialization on [in, out] transposed view
            for e in range(self.n_routed):
                nn.init.kaiming_uniform_(self.W1[e].t(), a=math.sqrt(5))
                nn.init.kaiming_uniform_(self.W2[e].t(), a=math.sqrt(5))
            nn.init.zeros_(self.b1)
            nn.init.zeros_(self.b2)
            # Well-conditioned initial router weights (near-uniform routing at step 0)
            nn.init.normal_(self.router.weight, mean=0.0, std=0.02)
            nn.init.zeros_(self.router.bias)

    def forward(self, x: torch.Tensor, core_valid: torch.Tensor | None = None):
        # x: [B, L, D], core_valid: [B, L]
        shared_out = self.shared_fc2(F.gelu(self.shared_fc1(x)))

        # CRITICAL FIX: core_valid-masked mean (NEVER unmasked x.mean(dim=1)!)
        if core_valid is not None:
            m = core_valid.unsqueeze(-1).to(x.dtype)
            frame_ctx = (x * m).sum(dim=1) / m.sum(dim=1).clamp(min=1.0)
        else:
            frame_ctx = x[:, 0]  # fallback to h_glob token if mask omitted

        # FP32 router + Aux-Loss-Free selection (router_bias NEVER mutated here!)
        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            scores = self.router(frame_ctx.float())                          # [B, E]
            biased_scores = scores + self.router_bias.unsqueeze(0)           # [B, E]
            _, topk_idx = torch.topk(biased_scores, k=self.top_k, dim=-1)    # [B, K]
            topk_scores = scores.gather(-1, topk_idx)                        # [B, K] unbiased!
            topk_w = F.softmax(topk_scores, dim=-1).to(x.dtype)              # [B, K]

        if self.mobile_export:
            routed_out = None
            for k in range(self.top_k):
                ek = topk_idx[0, k]
                w1 = self.W1[ek]  # ONNX Gather(W1, ek, axis=0) -> [D, d_ff_moe]
                b1 = self.b1[ek]
                w2 = self.W2[ek]  # ONNX Gather(W2, ek, axis=0) -> [d_ff_moe, D]
                b2 = self.b2[ek]
                h = F.gelu(torch.matmul(x, w1) + b1)
                y = torch.matmul(h, w2) + b2
                term = y * topk_w[0, k]
                routed_out = term if routed_out is None else (routed_out + term)
            return shared_out + routed_out, None

        routed_out = _drop_free_grouped_dispatch(
            x, topk_idx, topk_w, self.W1, self.b1, self.W2, self.b2, self.n_routed
        )
        expert_counts = F.one_hot(topk_idx, num_classes=self.n_routed).sum(dim=(0, 1)).to(torch.float32).detach()
        return shared_out + routed_out, expert_counts


class GridSelfAttnBlockV9(nn.Module):
    """Spatial Grid Self-Attention with Route-DAG pairwise additive attention bias (4 -> n_heads)."""
    def __init__(self, d_model: int, n_heads: int):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.pair_bias_proj = nn.Linear(PAIR_BIAS_CH, n_heads, bias=False)
        self.attn = ExportSafeMHA(d_model, n_heads)
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = DenseFFN(d_model, d_model * 2)

    def forward(
        self,
        x: torch.Tensor,
        valid_mask: torch.Tensor,
        pair_bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        attn_bias = None
        if pair_bias is not None:
            # pair_bias: [B, T, T, 4] -> [B, n_heads, T, T]
            attn_bias = self.pair_bias_proj(pair_bias.to(x.dtype)).permute(0, 3, 1, 2)
        h_n = self.norm1(x)
        x = x + self.attn(h_n, h_n, valid_mask, attn_bias=attn_bias)
        f_out, _ = self.ffn(self.norm2(x))
        return (x + f_out) * valid_mask.unsqueeze(-1).to(x.dtype)


class PerceiverV9Block(nn.Module):
    def __init__(
        self,
        d_model: int,
        n_heads: int,
        use_cross_grid: bool,
        use_cross_ev: bool,
        use_moe: bool,
        n_routed: int = 16,
        d_ff_dense: int = 896,
        d_ff_shared: int = 512,
        d_ff_moe: int = 768,
    ):
        super().__init__()
        self.use_cross_grid = use_cross_grid
        self.use_cross_ev = use_cross_ev
        self.use_moe = use_moe

        if use_cross_grid:
            self.cg_norm_q = nn.LayerNorm(d_model)
            self.cg_norm_kv = nn.LayerNorm(d_model)
            self.cross_grid = ExportSafeMHA(d_model, n_heads)

        if use_cross_ev:
            self.ce_norm_q = nn.LayerNorm(d_model)
            self.ce_norm_kv = nn.LayerNorm(d_model)
            self.cross_ev = ExportSafeMHA(d_model, n_heads)
            self.ev_gate = nn.Parameter(torch.full((1, 1, d_model), 0.20))

        self.sa_norm = nn.LayerNorm(d_model)
        self.self_attn = ExportSafeMHA(d_model, n_heads)

        self.ffn_norm = nn.LayerNorm(d_model)
        if use_moe:
            self.ffn = FrameGatedMoEFFNV9(
                d_model=d_model,
                d_ff_shared=d_ff_shared,
                d_ff_moe=d_ff_moe,
                n_routed=n_routed,
                top_k=2,
            )
        else:
            self.ffn = SwiGLUFFN(d_model, d_ff=d_ff_dense)

    def forward(
        self,
        core: torch.Tensor,
        core_valid: torch.Tensor,
        h_grid: torch.Tensor,
        grid_valid: torch.Tensor,
        h_ev: torch.Tensor,
        safe_ev_valid: torch.Tensor,
        has_ev: torch.Tensor,
    ):
        if self.use_cross_grid:
            core = core + self.cross_grid(self.cg_norm_q(core), self.cg_norm_kv(h_grid), grid_valid)
        if self.use_cross_ev:
            ev_out = self.cross_ev(self.ce_norm_q(core), self.ce_norm_kv(h_ev), safe_ev_valid)
            core = core + (has_ev.view(-1, 1, 1).to(core.dtype) * torch.tanh(self.ev_gate).to(core.dtype)) * ev_out
        sa_in = self.sa_norm(core)
        core = core + self.self_attn(sa_in, sa_in, core_valid)
        ffn_out, expert_counts = self.ffn(self.ffn_norm(core), core_valid)
        core = core + ffn_out
        return core, expert_counts


class MultiTimescaleGRUCell(nn.Module):
    """Continuous Leaky 8F + 8S Multi-Timescale Recurrent Memory ([B, 16, D]).

    Uses leaky update-gate form: `h_next = (1 - u) * h + u * n`, where `u = sigmoid(i_u + h_u + slot_u_bias)`.
    - Slots 0..7: `slot_u_bias = 0.0`  -> u ~ 0.50 (fast ~1-2 step reactive memory)
    - Slots 8..15: `slot_u_bias = -2.0` -> u ~ 0.119 (smooth ~8-step slow strategic memory)
    Zero extra ONNX inputs, zero clock-phase bugs under NOOP-skipping, SIL chunks, or 4fps Android!
    """
    def __init__(self, d_model: int, n_latents: int = 16, n_fast: int = 8, slow_bias: float = -2.0):
        super().__init__()
        self.d_model = d_model
        self.n_latents = n_latents
        self.n_fast = n_fast
        self.ih = nn.Linear(d_model, 3 * d_model, bias=True)
        self.hh = nn.Linear(d_model, 3 * d_model, bias=True)
        self.slot_u_bias = nn.Parameter(torch.zeros(1, n_latents, d_model))
        with torch.no_grad():
            # Zero the shared update-gate bias so slot_u_bias directly sets the exact timescale!
            self.ih.bias[d_model : 2 * d_model].zero_()
            self.hh.bias[d_model : 2 * d_model].zero_()
            self.slot_u_bias[:, :n_fast, :].zero_()
            self.slot_u_bias[:, n_fast:, :].fill_(slow_bias)

    def forward(self, x: torch.Tensor, h: torch.Tensor) -> torch.Tensor:
        # x, h: [B, L, D] in FP32
        gi = self.ih(x)
        gh = self.hh(h)
        i_r, i_u, i_n = gi.chunk(3, dim=-1)
        h_r, h_u, h_n = gh.chunk(3, dim=-1)
        r = torch.sigmoid(i_r + h_r)
        u = torch.sigmoid(i_u + h_u + self.slot_u_bias.to(x.dtype))
        n = torch.tanh(i_n + r * h_n)
        return (1.0 - u) * h + u * n


class SymlogTwoHotValueHead(nn.Module):
    """DreamerV3-style Symlog Two-Hot distributional critic with branchless masked loss."""
    def __init__(self, d_model: int, n_bins: int = 129, v_min: float = -4.0, v_max: float = 4.0):
        super().__init__()
        self.n_bins = n_bins
        self.v_min = v_min
        self.v_max = v_max
        self.net = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.SiLU(),
            nn.Linear(d_model // 2, n_bins),
        )
        self.register_buffer("bins", torch.linspace(v_min, v_max, n_bins))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    @staticmethod
    def symlog(x: torch.Tensor) -> torch.Tensor:
        return torch.sign(x) * torch.log1p(torch.abs(x))

    @staticmethod
    def symexp(x: torch.Tensor) -> torch.Tensor:
        return torch.sign(x) * (torch.exp(torch.clamp(torch.abs(x), max=15.0)) - 1.0)

    def forward(self, h: torch.Tensor):
        logits = self.net(h).float()
        probs = F.softmax(logits, dim=-1)
        val_symlog = (probs * self.bins.float()).sum(dim=-1)
        return self.symexp(val_symlog), logits

    def _per_elem_loss(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        t_sym = torch.clamp(self.symlog(target.float()), self.v_min, self.v_max)
        step = (self.v_max - self.v_min) / (self.n_bins - 1)
        pos = (t_sym - self.v_min) / step
        lo = torch.floor(pos).long().clamp(0, self.n_bins - 2)
        hi = lo + 1
        w_hi = (pos - lo.float()).clamp(0.0, 1.0)
        w_lo = 1.0 - w_hi
        twohot = torch.zeros_like(logits.float())
        twohot.scatter_add_(-1, lo.unsqueeze(-1), w_lo.unsqueeze(-1))
        twohot.scatter_add_(-1, hi.unsqueeze(-1), w_hi.unsqueeze(-1))
        return -(twohot * F.log_softmax(logits.float(), dim=-1)).sum(dim=-1)

    def loss(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        return self._per_elem_loss(logits, target).mean()

    def loss_masked(
        self,
        logits: torch.Tensor,
        target: torch.Tensor,
        mask: torch.Tensor,
        denom_override: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Branchless masked loss with optional macro-batch denominator override for exact grad_accum parity!"""
        per = self._per_elem_loss(logits, target)
        m = mask.float()
        denom = denom_override.clamp(min=1.0) if denom_override is not None else m.sum().clamp(min=1.0)
        return (per * m).sum() / denom


class DraftHeadV9ISAB(nn.Module):
    """V9 O(M) ISAB-16 Unified Pre-Battle & Try-2 Adaptive Squad Drafter (V8-compatible API)."""
    def __init__(self, d_model: int = 448, n_heads: int = 7, k_latents: int = 16):
        super().__init__()
        self.d_model = d_model
        self.k_latents = k_latents

        self.map_pool_q = nn.Parameter(torch.randn(1, 16, d_model) * 0.02)
        self.map_pool_attn = ExportSafeMHA(d_model, n_heads)
        self.map_pool_norm = nn.LayerNorm(d_model)

        self.preview_enc = nn.Sequential(
            nn.Linear(STAGE_PREVIEW_DIM, d_model),
            nn.LayerNorm(d_model),
            nn.SiLU(),
            nn.Linear(d_model, d_model),
        )

        self.ev_pool_q = nn.Parameter(torch.randn(1, 4, d_model) * 0.02)
        self.ev_pool_attn = ExportSafeMHA(d_model, n_heads)
        self.ev_pool_norm = nn.LayerNorm(d_model)

        self.cand_enc = nn.Sequential(
            nn.Linear(OP_STATIC_DIM + DRAFT_PERF_DIM, d_model),
            nn.LayerNorm(d_model),
            nn.SiLU(),
            nn.Linear(d_model, d_model),
        )

        # O(M * K) ISAB-16 replacing V8's O(M^2) cand_sa (ready for M=600+ in V9a-2!)
        self.roster_latents = nn.Parameter(torch.randn(1, k_latents, d_model) * 0.02)
        self.isab_pool_norm_kv = nn.LayerNorm(d_model)
        self.isab_pool_attn = ExportSafeMHA(d_model, n_heads)
        self.isab_ind_norm = nn.LayerNorm(d_model)
        self.isab_ind_ffn = DenseFFN(d_model, d_model * 2)
        self.isab_bcast_norm_q = nn.LayerNorm(d_model)
        self.isab_bcast_norm_kv = nn.LayerNorm(d_model)
        self.isab_bcast_attn = ExportSafeMHA(d_model, n_heads)

        self.cand_ctx_norm_q = nn.LayerNorm(d_model)
        self.cand_ctx_norm_kv = nn.LayerNorm(d_model)
        self.cand_ctx_attn = ExportSafeMHA(d_model, n_heads)
        self.cand_ffn2_norm = nn.LayerNorm(d_model)
        self.cand_ffn2 = DenseFFN(d_model, d_model * 2)
        self.cand_out_norm = nn.LayerNorm(d_model)

        # Autoregressive squad pointer decoder (exact V8 step_logits signature)
        self.draft_query = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        self.dec_sel_norm1 = nn.LayerNorm(d_model)
        self.dec_sel_attn1 = ExportSafeMHA(d_model, n_heads)
        self.dec_ctx_norm1 = nn.LayerNorm(d_model)
        self.dec_ctx_attn1 = ExportSafeMHA(d_model, n_heads)
        self.dec_ffn1_norm = nn.LayerNorm(d_model)
        self.dec_ffn1 = DenseFFN(d_model, d_model * 2)

        self.ptr_q = nn.Linear(d_model, d_model)
        self.ptr_k = nn.Linear(d_model, d_model)

    def encode_context(
        self,
        h_grid0: torch.Tensor,
        grid_valid: torch.Tensor,
        stage_preview: torch.Tensor,
        cand_feats: torch.Tensor,
        cand_valid: torch.Tensor,
        h_ev: torch.Tensor | None = None,
        safe_ev_valid: torch.Tensor | None = None,
        has_ev: torch.Tensor | None = None,
    ):
        B = h_grid0.shape[0]
        dt = h_grid0.dtype
        h_map = self.map_pool_norm(self.map_pool_attn(self.map_pool_q.expand(B, -1, -1).to(dt), h_grid0, grid_valid))
        h_prev = self.preview_enc(stage_preview.to(dt)).unsqueeze(1)
        if h_ev is not None and safe_ev_valid is not None and has_ev is not None:
            h_ev_p = self.ev_pool_norm(self.ev_pool_attn(self.ev_pool_q.expand(B, -1, -1).to(dt), h_ev, safe_ev_valid))
            h_ev_p = h_ev_p * has_ev.view(B, 1, 1).to(dt)
            ctx = torch.cat([h_prev, h_map, h_ev_p], dim=1)
            ev_on = has_ev.view(B, 1).to(dt).expand(B, 4)
        else:
            ctx = torch.cat([h_prev, h_map, h_map.new_zeros((B, 4, self.d_model))], dim=1)
            ev_on = h_map.new_zeros((B, 4))
        ctx_valid = torch.cat([h_map.new_ones((B, 17)), ev_on], dim=1)

        hc = self.cand_enc(cand_feats.to(dt))

        # O(M * K) ISAB-16
        ind = self.roster_latents.expand(B, -1, -1).to(dt)
        ind = ind + self.isab_pool_attn(ind, self.isab_pool_norm_kv(hc), cand_valid)
        f_ind, _ = self.isab_ind_ffn(self.isab_ind_norm(ind))
        ind = ind + f_ind
        hc = hc + self.isab_bcast_attn(self.isab_bcast_norm_q(hc), self.isab_bcast_norm_kv(ind), None)

        hc = hc + self.cand_ctx_attn(self.cand_ctx_norm_q(hc), self.cand_ctx_norm_kv(ctx), ctx_valid)
        f2, _ = self.cand_ffn2(self.cand_ffn2_norm(hc))
        hc = self.cand_out_norm(hc + f2) * cand_valid.unsqueeze(-1).to(dt)
        return hc, ctx

    def step_logits(
        self,
        h_cand: torch.Tensor,
        ctx_tokens: torch.Tensor,
        selected_embs: torch.Tensor,
        selected_valid: torch.Tensor,
        avail_mask: torch.Tensor,
    ) -> torch.Tensor:
        B = h_cand.shape[0]
        dt = h_cand.dtype
        q = self.draft_query.expand(B, -1, -1).to(dt)

        has_sel = (selected_valid.sum(dim=-1, keepdim=True) > 0.5).to(dt)
        slot0 = torch.zeros_like(selected_valid)
        slot0[:, 0] = 1.0
        safe_sel_valid = torch.where(has_sel > 0.5, selected_valid, slot0)
        ev_on = (ctx_tokens[:, 17:].abs().sum(dim=(1, 2)) > 1e-6).to(dt).view(B, 1).expand(B, 4)
        ctx_valid = torch.cat([ctx_tokens.new_ones((B, 17)), ev_on], dim=1)

        q = q + has_sel.unsqueeze(-1) * self.dec_sel_attn1(self.dec_sel_norm1(q), selected_embs, safe_sel_valid)
        q = q + self.dec_ctx_attn1(self.dec_ctx_norm1(q), ctx_tokens, ctx_valid)
        f1, _ = self.dec_ffn1(self.dec_ffn1_norm(q))
        q = q + f1

        pq = self.ptr_q(q.squeeze(1))
        pk = self.ptr_k(h_cand)
        raw = torch.einsum("bd,bmd->bm", pq, pk) / math.sqrt(self.d_model)
        return masked_logits(raw, avail_mask)


class CommanderV9Policy(nn.Module):
    """V9a-1 Unified Adaptive Commander + O(M) ISAB Squad Drafter (V9-77M-SweetSpot)."""
    def __init__(
        self,
        d_model: int = 448,
        n_heads: int = 7,
        stem_ch: int = 192,
        n_grid_sa: int = 2,
        n_latents: int = 16,
        n_layers: int = 6,
        n_routed: int = 16,
        d_ff_dense: int = 896,
        d_ff_shared: int = 512,
        d_ff_moe: int = 768,
        n_slots: int = 8,
        n_entities: int = 8,
        n_events: int = 64,
        dir_dims: int = DIR_GEOM_DIMS,
        default_H: int = 10,
        default_W: int = 14,
    ):
        super().__init__()
        assert n_latents == 16, "V9a-1 mandates n_latents=16 (L = 1+8+8+16 = 33, NEVER 32!)"
        assert d_model % n_heads == 0
        self.d_model = d_model
        self.n_heads = n_heads
        self.stem_ch = stem_ch
        self.n_grid_sa = n_grid_sa
        self.n_latents = n_latents
        self.n_layers = n_layers
        self.n_routed = n_routed
        self.n_slots = n_slots
        self.n_entities = n_entities
        self.n_events = n_events
        self.dir_dims = dir_dims
        self.default_H = default_H
        self.default_W = default_W

        # 1. Masked Spatial Stem (GRID_CH=36 -> 192ch) + 2D continuous tile_pos + 2L Route-DAG GridSelfAttn
        self.stem_in = nn.Conv2d(GRID_CH, stem_ch, 3, padding=1, bias=False)
        self.stem_in_norm = MaskedRMSNorm2d(stem_ch)
        self.stem_blocks = nn.ModuleList([LeanMaskedResBlock2d(stem_ch) for _ in range(4)])
        self.stem_proj = nn.Conv2d(stem_ch, d_model, 1, bias=True)
        self.tile_pos_mlp = nn.Linear(4, d_model)
        self.register_buffer("default_coords", make_2d_coords(default_H, default_W, torch.device("cpu"), torch.float32))
        self.grid_sa_blocks = nn.ModuleList([GridSelfAttnBlockV9(d_model, n_heads) for _ in range(n_grid_sa)])

        # Non-persistent precomputed Route-DAG pair_bias table [N_stages+1, 140, 140, 4] (populated via set_pair_bias_table)
        self.register_buffer(
            "pair_bias_table",
            torch.zeros((1, default_H * default_W, default_H * default_W, PAIR_BIAS_CH), dtype=torch.float16),
            persistent=False,
        )

        # 2. Token Encoders
        self.global_enc = nn.Sequential(nn.Linear(GLOBAL_DIM, d_model), nn.LayerNorm(d_model), nn.SiLU(), nn.Linear(d_model, d_model))
        self.squad_enc = nn.Sequential(nn.Linear(SQUAD_DIM, d_model), nn.LayerNorm(d_model), nn.SiLU(), nn.Linear(d_model, d_model))
        self.entity_enc = nn.Sequential(nn.Linear(ENTITY_DIM, d_model), nn.LayerNorm(d_model), nn.SiLU(), nn.Linear(d_model, d_model))
        self.event_enc = nn.Sequential(nn.Linear(EVENT_DIM, d_model), nn.LayerNorm(d_model), nn.SiLU(), nn.Linear(d_model, d_model))
        self.latents = nn.Parameter(torch.randn(1, n_latents, d_model) * 0.02)

        # 3. 6L Perceiver (cross_grid at 0,3; cross_ev at 2,5; Dense SwiGLU at 0,1; Frame-Gated MoE at 2,3,4,5)
        self.blocks = nn.ModuleList([
            PerceiverV9Block(
                d_model=d_model,
                n_heads=n_heads,
                use_cross_grid=(i in (0, 3)),
                use_cross_ev=(i in (2, 5)),
                use_moe=(i >= 2),
                n_routed=n_routed,
                d_ff_dense=d_ff_dense,
                d_ff_shared=d_ff_shared,
                d_ff_moe=d_ff_moe,
            )
            for i in range(n_layers)
        ])
        self.n_moe_layers = sum(1 for b in self.blocks if b.use_moe)
        self.core_out_norm = nn.LayerNorm(d_model)

        self.gb_norm_q = nn.LayerNorm(d_model)
        self.gb_norm_kv = nn.LayerNorm(d_model)
        self.grid_back_attn = ExportSafeMHA(d_model, n_heads)
        self.grid_out_norm = nn.LayerNorm(d_model)

        # Keep V8's future_wave_head (no extra noisy World-Model loss in V9a-1)
        self.future_wave_head = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.SiLU(),
            nn.Linear(d_model // 2, 6),
        )

        # 4. Continuous Leaky 8F + 8S Multi-Timescale Recurrent Memory ([B, 16, 448])
        self.mem_gru = MultiTimescaleGRUCell(d_model, n_latents=n_latents, n_fast=8, slow_bias=-2.0)
        self.mem_norm = nn.LayerNorm(d_model)
        self.mem_sa = ExportSafeMHA(d_model, n_heads)
        self.mem_to_glob = nn.Sequential(nn.Linear(d_model, d_model), nn.SiLU(), nn.Linear(d_model, d_model))
        self.mem_glob_gate = nn.Parameter(torch.full((1, d_model), 0.10))
        self.mem_squad_attn = ExportSafeMHA(d_model, n_heads)
        self.mem_squad_gate = nn.Parameter(torch.full((1, 1, d_model), 0.10))

        # 5. Unified 5-way Action Heads + Joint 560-way (Tile, Dir) Pointer + SymlogTwoHot Critic
        self.risk_head = nn.Sequential(nn.Linear(d_model, d_model // 2), nn.SiLU(), nn.Linear(d_model // 2, 2))
        self.action_head = nn.Sequential(nn.Linear(d_model + 2, d_model // 2), nn.SiLU(), nn.Linear(d_model // 2, 5))
        self.type_emb = nn.Embedding(4, d_model)
        self.slot_q = nn.Linear(d_model, d_model)
        self.slot_k = nn.Linear(d_model, d_model)

        self.tile_q = nn.Linear(d_model, d_model)
        self.tile_k = nn.Linear(d_model, d_model)
        self.td_sq_proj = nn.Linear(d_model, 64)
        self.td_gr_proj = nn.Linear(d_model, 64)
        self.td_geom_proj = nn.Linear(dir_dims, 64)
        self.td_dir_emb = nn.Parameter(torch.randn(1, 1, 4, 64) * 0.02)
        self.td_out = nn.Linear(64, 1)
        self.td_geom_skip = nn.Linear(dir_dims, 1, bias=False)

        self.value_head = SymlogTwoHotValueHead(d_model, n_bins=129, v_min=-4.0, v_max=4.0)

        # 6. DraftHeadV9ISAB (O(M) ISAB-16, V8-compatible signature)
        self.draft_head = DraftHeadV9ISAB(d_model=d_model, n_heads=n_heads, k_latents=16)

        self._init_weights()
        self._compiled_backbone = None
        self._compiled_eval_chunk = None
        self._compiled_anchor_chunk = None

    def _init_weights(self):
        nn.init.orthogonal_(self.action_head[-1].weight, gain=0.05)
        with torch.no_grad():
            self.action_head[-1].bias.copy_(torch.tensor([0.2, 0.5, 0.5, -0.5, -1.2]))
            self.td_geom_skip.weight.copy_(torch.tensor([[1.0, 0.8, 0.8, 0.1, 0.0, 0.7, 0.9, -1.5]]))
        nn.init.orthogonal_(self.td_out.weight, gain=0.05)
        nn.init.zeros_(self.td_out.bias)
        for gsa in self.grid_sa_blocks:
            nn.init.normal_(gsa.pair_bias_proj.weight, mean=0.0, std=0.05)

    def set_pair_bias_table(self, table: torch.Tensor):
        """Attach precomputed [N_stages+1, 140, 140, 4] Route-DAG table on this model's device."""
        dev = self.default_coords.device
        self.pair_bias_table = table.to(device=dev)

    @torch.no_grad()
    def update_moe_biases(self, expert_counts: torch.Tensor, rate: float = 1e-3):
        """DeepSeek-V3 Aux-Loss-Free router_bias update: call strictly ONCE per PPO macro-batch (NEVER in SIL!)."""
        moe_i = 0
        for blk in self.blocks:
            if blk.use_moe:
                c = expert_counts[moe_i].to(device=blk.ffn.router_bias.device, dtype=torch.float32)
                total = c.sum()
                if total > 0:
                    target = total / float(blk.ffn.n_routed)
                    blk.ffn.router_bias.add_(rate * torch.sign(target - c))
                    blk.ffn.router_bias.sub_(blk.ffn.router_bias.mean())
                    blk.ffn.router_bias.clamp_(-2.0, 2.0)
                moe_i += 1

    def set_mobile_export(self, enabled: bool):
        """Toggle ExportSafeMHA & B=1 Gather->MatMul MoE across ALL submodules for exact ONNX opset-17 export."""
        for m in self.modules():
            if isinstance(m, (ExportSafeMHA, FrameGatedMoEFFNV9)):
                m.mobile_export = enabled

    def init_memory(self, batch_size: int, device: torch.device, dtype: torch.dtype = torch.float32) -> torch.Tensor:
        return torch.zeros((batch_size, self.n_latents, self.d_model), device=device, dtype=dtype)

    def compile_for_training(self):
        if hasattr(torch, "compile"):
            self._compiled_backbone = torch.compile(self._backbone_tensors, dynamic=True)
            self._compiled_eval_chunk = torch.compile(self._eval_chunk_core, dynamic=True)

    def compile_anchor(self):
        if hasattr(torch, "compile"):
            self._compiled_anchor_chunk = torch.compile(self._anchor_chunk_core, dynamic=True)

    def _tile_pos_for(self, H: int, W: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        if H == self.default_H and W == self.default_W:
            coords = self.default_coords.to(device=device, dtype=dtype)
        else:
            coords = make_2d_coords(H, W, device=device, dtype=dtype)
        return self.tile_pos_mlp(coords)

    def _gather_pair_bias(self, stage_idx: torch.Tensor | None, H: int, W: int) -> torch.Tensor | None:
        if stage_idx is None:
            return None
        if H != self.default_H or W != self.default_W:
            return None
        max_idx = self.pair_bias_table.shape[0] - 1
        idx = stage_idx.long().clamp(0, max_idx)
        return self.pair_bias_table.index_select(0, idx)  # [B, 140, 140, 4]

    def encode_grid_only(
        self,
        grid: torch.Tensor,
        stage_idx: torch.Tensor | None = None,
        pair_bias: torch.Tensor | None = None,
    ):
        B, _, H, W = grid.shape
        valid_2d = (grid[:, 0:1] > 0.5).to(grid.dtype)
        grid_valid = valid_2d.flatten(1)
        g = F.silu(self.stem_in_norm(self.stem_in(grid), valid_2d))
        for sb in self.stem_blocks:
            g = sb(g, valid_2d)
        g = self.stem_proj(g).flatten(2).transpose(1, 2)
        tpos = self._tile_pos_for(H, W, grid.device, g.dtype)
        g = (g + tpos) * grid_valid.unsqueeze(-1)
        pb = pair_bias if pair_bias is not None else self._gather_pair_bias(stage_idx, H, W)
        for gsa in self.grid_sa_blocks:
            g = gsa(g, grid_valid, pair_bias=pb)
        return g, grid_valid, tpos

    def encode_events(self, events: torch.Tensor, event_tiles: torch.Tensor, t_now: torch.Tensor, tpos: torch.Tensor):
        B, E, _ = events.shape
        T = tpos.shape[1]
        t_ev = events[:, :, 7]
        delta_t = torch.clamp(t_ev - t_now.view(B, 1), -1.0, 1.0)
        ev_in = torch.cat([events[:, :, :6], delta_t.unsqueeze(-1), events[:, :, 7:]], dim=-1)
        ev_valid = (events[:, :, -1] > 0.5).to(events.dtype)
        has_ev = (ev_valid.sum(dim=-1) > 0.5).to(events.dtype)

        slot0 = torch.zeros_like(ev_valid)
        slot0[:, 0] = 1.0
        safe_ev_valid = torch.where(has_ev.unsqueeze(-1) > 0.5, ev_valid, slot0)

        idx = event_tiles.long().clamp(0, T - 1)
        ev_pos = tpos.squeeze(0).index_select(0, idx.reshape(-1)).view(B, E, self.d_model)
        h_ev = (self.event_enc(ev_in) + ev_pos) * ev_valid.unsqueeze(-1)
        return h_ev, safe_ev_valid, has_ev

    def _backbone_tensors(
        self,
        grid: torch.Tensor,
        squad: torch.Tensor,
        glob: torch.Tensor,
        entities: torch.Tensor,
        entity_tiles: torch.Tensor,
        events: torch.Tensor,
        event_tiles: torch.Tensor,
        stage_idx: torch.Tensor | None = None,
        pair_bias: torch.Tensor | None = None,
    ):
        B = grid.shape[0]
        h_grid, grid_valid, tpos = self.encode_grid_only(grid, stage_idx=stage_idx, pair_bias=pair_bias)
        T = tpos.shape[1]

        h_glob = self.global_enc(glob).unsqueeze(1)
        h_squad = self.squad_enc(squad)

        ent_valid = (entities[:, :, -1] > 0.5).to(grid.dtype)
        e_idx = entity_tiles.long().clamp(0, T - 1)
        ent_pos = tpos.squeeze(0).index_select(0, e_idx.reshape(-1)).view(B, self.n_entities, self.d_model)
        h_ent = (self.entity_enc(entities) + ent_pos) * ent_valid.unsqueeze(-1)

        h_ev, safe_ev_valid, has_ev = self.encode_events(events, event_tiles, glob[:, 5], tpos)

        lat = self.latents.expand(B, -1, -1).to(h_grid.dtype)
        core = torch.cat([h_glob, h_squad, h_ent, lat], dim=1)  # L = 1 + 8 + 8 + 16 = 33!
        ones_gs = torch.ones((B, 1 + self.n_slots), device=grid.device, dtype=grid.dtype)
        ones_lat = torch.ones((B, self.n_latents), device=grid.device, dtype=grid.dtype)
        core_valid = torch.cat([ones_gs, ent_valid, ones_lat], dim=1)

        moe_counts_list = []
        for blk in self.blocks:
            core, ec = blk(core, core_valid, h_grid, grid_valid, h_ev, safe_ev_valid, has_ev)
            if blk.use_moe and ec is not None:
                moe_counts_list.append(ec)
        moe_counts = (
            torch.stack(moe_counts_list, dim=0)
            if moe_counts_list
            else grid.new_zeros((self.n_moe_layers, self.n_routed), dtype=torch.float32)
        )

        core = self.core_out_norm(core)
        gb_out = self.grid_back_attn(self.gb_norm_q(h_grid), self.gb_norm_kv(core), core_valid)
        h_grid_out = self.grid_out_norm(h_grid + gb_out) * grid_valid.unsqueeze(-1)

        h_glob_out = core[:, 0]
        h_squad_out = core[:, 1 : 1 + self.n_slots]
        h_lat_out = core[:, 1 + self.n_slots + self.n_entities :]
        fw_logits = self.future_wave_head(h_glob_out).float()
        return h_glob_out, h_squad_out, h_grid_out, h_lat_out, fw_logits, moe_counts

    def _apply_memory_proj(
        self,
        h_glob: torch.Tensor,
        h_squad: torch.Tensor,
        mem_fp32: torch.Tensor,
    ):
        """Non-recurrent memory projections (hoisted outside C-step loop in eval_chunk!)."""
        mem_n = self.mem_norm(mem_fp32).to(h_glob.dtype)
        mem_n = mem_n + self.mem_sa(mem_n, mem_n, None)
        h_glob = h_glob + torch.tanh(self.mem_glob_gate).to(h_glob.dtype) * self.mem_to_glob(mem_n.mean(dim=1))
        sq_mem = self.mem_squad_attn(h_squad, mem_n, None)
        h_squad = h_squad + torch.tanh(self.mem_squad_gate).to(h_squad.dtype) * sq_mem
        return h_glob, h_squad

    def _apply_memory_step(
        self,
        h_glob: torch.Tensor,
        h_squad: torch.Tensor,
        h_lat: torch.Tensor,
        h_mem: torch.Tensor,
    ):
        with torch.amp.autocast(device_type=h_lat.device.type, enabled=False):
            next_mem = self.mem_gru(h_lat.float(), h_mem.float())
        h_glob, h_squad = self._apply_memory_proj(h_glob, h_squad, next_mem)
        return h_glob, h_squad, next_mem

    def _heads_tensors(
        self,
        h_glob: torch.Tensor,
        h_squad: torch.Tensor,
        h_grid: torch.Tensor,
        mask_type: torch.Tensor,
        mask_slot_all: torch.Tensor,
        mask_tile_all: torch.Tensor,
        dir_bias_in: torch.Tensor,
        actions: torch.Tensor | None = None,
        deterministic: bool = False,
    ):
        B, T, _ = h_grid.shape
        device = h_glob.device
        b_idx = torch.arange(B, device=device)

        value, v_logits = self.value_head(h_glob)
        risk_logits = self.risk_head(h_glob).float()
        risk_probs = torch.sigmoid(risk_logits)

        mask_act5 = torch.cat([torch.ones((B, 1), device=device, dtype=mask_type.dtype), mask_type], dim=-1)
        act5_logits = masked_logits(
            self.action_head(torch.cat([h_glob, risk_probs.detach().to(h_glob.dtype)], dim=-1)),
            mask_act5,
        )
        if actions is None:
            dist_act5 = Categorical(logits=act5_logits)
            a_act5 = act5_logits.argmax(dim=-1) if deterministic else dist_act5.sample()
        else:
            a_act5 = actions[:, 0]
        a_type = (a_act5 - 1).clamp(min=0)

        q_slot = self.slot_q(h_glob + self.type_emb(a_type))
        slot_raw = torch.einsum("bd,bsd->bs", q_slot, self.slot_k(h_squad)) / math.sqrt(self.d_model)
        slot_logits = masked_logits(slot_raw, mask_slot_all[b_idx, a_type])
        if actions is None:
            dist_slot = Categorical(logits=slot_logits)
            a_slot = slot_logits.argmax(dim=-1) if deterministic else dist_slot.sample()
        else:
            a_slot = actions[:, 1]

        chosen_squad = h_squad[b_idx, a_slot]
        if dir_bias_in.ndim == 5:
            slot_dir_geom = dir_bias_in[b_idx, a_slot]
        else:
            slot_dir_geom = dir_bias_in
        if slot_dir_geom.dtype == torch.uint8:
            slot_dir_geom = slot_dir_geom.to(h_glob.dtype) * (1.0 / 64.0)
        else:
            slot_dir_geom = slot_dir_geom.to(h_glob.dtype)

        tile_base = torch.einsum("bd,btd->bt", self.tile_q(chosen_squad + h_glob), self.tile_k(h_grid)) / math.sqrt(self.d_model)
        sq_p = self.td_sq_proj(chosen_squad).view(B, 1, 1, 64)
        gr_p = self.td_gr_proj(h_grid).view(B, T, 1, 64)
        geom_p = self.td_geom_proj(slot_dir_geom)
        td_delta = self.td_out(F.silu(sq_p + gr_p + self.td_dir_emb.to(h_glob.dtype) + geom_p)).squeeze(-1)
        td_raw = (tile_base.unsqueeze(-1) + td_delta + self.td_geom_skip(slot_dir_geom).squeeze(-1)).reshape(B, T * 4)

        mask_td = mask_tile_all[b_idx, a_slot].unsqueeze(-1).expand(B, T, 4).reshape(B, T * 4)
        td_logits = masked_logits(td_raw, mask_td)
        if actions is None:
            dist_td = Categorical(logits=td_logits)
            a_td = td_logits.argmax(dim=-1) if deterministic else dist_td.sample()
            a_tile = a_td // 4
            a_dir = a_td % 4
        else:
            a_tile = actions[:, 2]
            a_dir = actions[:, 3]
            a_td = a_tile * 4 + a_dir

        lsm_a5 = F.log_softmax(act5_logits, dim=-1)
        lsm_sl = F.log_softmax(slot_logits, dim=-1)
        lsm_td = F.log_softmax(td_logits, dim=-1)

        lp_act5 = lsm_a5.gather(-1, a_act5.unsqueeze(-1)).squeeze(-1)
        lp_slot = lsm_sl.gather(-1, a_slot.unsqueeze(-1)).squeeze(-1)
        lp_td = lsm_td.gather(-1, a_td.unsqueeze(-1)).squeeze(-1)

        ent_a5 = -(lsm_a5.exp() * lsm_a5).sum(dim=-1)
        ent_sl = -(lsm_sl.exp() * lsm_sl).sum(dim=-1)
        ent_td = -(lsm_td.exp() * lsm_td).sum(dim=-1)

        is_act = (a_act5 > 0).float()
        is_deploy = (a_act5 == 1).float()
        log_prob = lp_act5 + is_act * lp_slot + is_deploy * lp_td
        entropy = 0.15 * ent_a5 + is_act * ent_sl + is_deploy * ent_td
        return (
            torch.stack([a_act5, a_slot, a_tile, a_dir], dim=-1),
            log_prob, entropy, value, v_logits, risk_logits,
            lp_act5, lp_slot, lp_td, act5_logits, slot_logits, td_logits,
        )

    def act_step(self, obs: dict, h_mem: torch.Tensor | None = None, deterministic: bool = False):
        B = obs["grid"].shape[0]
        if h_mem is None:
            h_mem = self.init_memory(B, obs["grid"].device)
        stage_idx = obs.get("stage_idx")
        fn = self._compiled_backbone if self._compiled_backbone is not None else self._backbone_tensors
        h_glob, h_squad, h_grid, h_lat, _, _ = fn(
            obs["grid"], obs["squad"], obs["global"],
            obs["entities"], obs["entity_tiles"], obs["events"], obs["event_tiles"],
            stage_idx,
        )
        h_glob, h_squad, next_mem = self._apply_memory_step(h_glob, h_squad, h_lat, h_mem)
        out = self._heads_tensors(
            h_glob, h_squad, h_grid,
            obs["mask_type"], obs["mask_slot"], obs["mask_tile"], obs["dir_bias"],
            actions=None, deterministic=deterministic,
        )
        return out[0], out[1], out[3], next_mem

    def _eval_chunk_core(
        self,
        grid_seq: torch.Tensor,
        squad_seq: torch.Tensor,
        glob_seq: torch.Tensor,
        ent_seq: torch.Tensor,
        et_seq: torch.Tensor,
        ev_seq: torch.Tensor,
        evt_seq: torch.Tensor,
        mt_seq: torch.Tensor,
        ms_seq: torch.Tensor,
        ml_seq: torch.Tensor,
        db_seq: torch.Tensor,
        stage_idx_seq: torch.Tensor | None,
        act_seq: torch.Tensor,
        done_seq: torch.Tensor,
        h_init: torch.Tensor,
    ):
        C, Bc = act_seq.shape[0], act_seq.shape[1]
        CB = C * Bc
        H, W = grid_seq.shape[-2], grid_seq.shape[-1]

        si_flat = stage_idx_seq.reshape(CB) if stage_idx_seq is not None else None
        h_glob_f, h_squad_f, h_grid_f, h_lat_f, fw_logits_f, moe_counts = self._backbone_tensors(
            grid_seq.reshape(CB, GRID_CH, H, W),
            squad_seq.reshape(CB, self.n_slots, SQUAD_DIM),
            glob_seq.reshape(CB, GLOBAL_DIM),
            ent_seq.reshape(CB, self.n_entities, ENTITY_DIM),
            et_seq.reshape(CB, self.n_entities),
            ev_seq.reshape(CB, self.n_events, EVENT_DIM),
            evt_seq.reshape(CB, self.n_events),
            si_flat,
        )

        # ONLY FP32 MultiTimescaleGRUCell loops over C; non-recurrent memory projections are hoisted at full CB!
        L, D = self.n_latents, self.d_model
        h_lat_s = h_lat_f.view(C, Bc, L, D)
        h = h_init.float()
        mem_list = []
        h_pre_list = []
        with torch.amp.autocast(device_type=h_lat_f.device.type, enabled=False):
            for t in range(C):
                h_pre_list.append(h)
                h_next = self.mem_gru(h_lat_s[t].float(), h)
                mem_list.append(h_next)
                h = h_next * (1.0 - done_seq[t].float()).view(Bc, 1, 1)

        all_mem = torch.stack(mem_list, dim=0).reshape(CB, L, D)
        h_pre_all = torch.stack(h_pre_list, dim=0)

        h_glob_f, h_squad_f = self._apply_memory_proj(h_glob_f, h_squad_f, all_mem)

        _, logp, ent, val, v_logits, risk_logits, lp_a5, lp_sl, lp_td, a5_l, sl_l, td_l = self._heads_tensors(
            h_glob_f, h_squad_f, h_grid_f,
            mt_seq.reshape(CB, 4),
            ms_seq.reshape(CB, 4, self.n_slots),
            ml_seq.reshape(CB, self.n_slots, H * W),
            db_seq.reshape(CB, *db_seq.shape[2:]),
            actions=act_seq.reshape(CB, 4),
            deterministic=False,
        )
        return (
            logp.view(C, Bc),
            ent.view(C, Bc),
            val.view(C, Bc),
            v_logits.view(C, Bc, -1),
            risk_logits.view(C, Bc, 2),
            fw_logits_f.view(C, Bc, 6),
            moe_counts,
            lp_a5.view(C, Bc),
            lp_sl.view(C, Bc),
            lp_td.view(C, Bc),
            a5_l.view(C, Bc, 5),
            sl_l.view(C, Bc, self.n_slots),
            td_l.view(C, Bc, -1),
            h.detach(),
            h_pre_all.detach(),
        )

    def _anchor_chunk_core(
        self,
        grid_seq: torch.Tensor,
        squad_seq: torch.Tensor,
        glob_seq: torch.Tensor,
        ent_seq: torch.Tensor,
        et_seq: torch.Tensor,
        ev_seq: torch.Tensor,
        evt_seq: torch.Tensor,
        mt_seq: torch.Tensor,
        ms_seq: torch.Tensor,
        ml_seq: torch.Tensor,
        db_seq: torch.Tensor,
        stage_idx_seq: torch.Tensor | None,
        act_seq: torch.Tensor,
        done_seq: torch.Tensor,
        h_init: torch.Tensor,
    ):
        res = self._eval_chunk_core(
            grid_seq, squad_seq, glob_seq, ent_seq, et_seq, ev_seq, evt_seq,
            mt_seq, ms_seq, ml_seq, db_seq, stage_idx_seq, act_seq, done_seq, h_init,
        )
        return res[10], res[11], res[12], res[13]

    def eval_chunk(
        self,
        obs_seq: dict,
        act_seq: torch.Tensor,
        done_seq: torch.Tensor,
        h_init: torch.Tensor,
        return_h_pre: bool = False,
    ):
        fn = self._compiled_eval_chunk if self._compiled_eval_chunk is not None else self._eval_chunk_core
        res = fn(
            obs_seq["grid"], obs_seq["squad"], obs_seq["global"],
            obs_seq["entities"], obs_seq["entity_tiles"],
            obs_seq["events"], obs_seq["event_tiles"],
            obs_seq["mask_type"], obs_seq["mask_slot"], obs_seq["mask_tile"], obs_seq["dir_bias"],
            obs_seq.get("stage_idx"),
            act_seq, done_seq, h_init,
        )
        out = (
            res[0], res[1], res[2], res[3], res[4], res[5], res[6],
            (res[7], res[8], res[9], res[10], res[11], res[12]),
            res[13],
        )
        if return_h_pre:
            return (*out, res[14])
        return out

    def anchor_logits_chunk(
        self,
        obs_seq: dict,
        act_seq: torch.Tensor,
        done_seq: torch.Tensor,
        h_init: torch.Tensor,
    ):
        fn = self._compiled_anchor_chunk if self._compiled_anchor_chunk is not None else self._anchor_chunk_core
        return fn(
            obs_seq["grid"], obs_seq["squad"], obs_seq["global"],
            obs_seq["entities"], obs_seq["entity_tiles"],
            obs_seq["events"], obs_seq["event_tiles"],
            obs_seq["mask_type"], obs_seq["mask_slot"], obs_seq["mask_tile"], obs_seq["dir_bias"],
            obs_seq.get("stage_idx"),
            act_seq, done_seq, h_init,
        )

    def draft_encode(
        self,
        grid0: torch.Tensor,
        stage_preview: torch.Tensor,
        cand_feats: torch.Tensor,
        cand_valid: torch.Tensor,
        events: torch.Tensor | None = None,
        event_tiles: torch.Tensor | None = None,
        stage_idx: torch.Tensor | None = None,
        pair_bias: torch.Tensor | None = None,
    ):
        h_grid0, grid_valid, tpos = self.encode_grid_only(grid0, stage_idx=stage_idx, pair_bias=pair_bias)
        h_ev = safe_ev_valid = has_ev = None
        if events is not None and event_tiles is not None:
            t_zero = torch.zeros((grid0.shape[0],), device=grid0.device, dtype=grid0.dtype)
            h_ev, safe_ev_valid, has_ev = self.encode_events(events, event_tiles, t_zero, tpos)
        return self.draft_head.encode_context(
            h_grid0, grid_valid, stage_preview, cand_feats, cand_valid,
            h_ev=h_ev, safe_ev_valid=safe_ev_valid, has_ev=has_ev,
        )

    def draft_step(
        self,
        h_cand: torch.Tensor,
        ctx_tokens: torch.Tensor,
        selected_embs: torch.Tensor,
        selected_valid: torch.Tensor,
        avail_mask: torch.Tensor,
    ) -> torch.Tensor:
        return self.draft_head.step_logits(h_cand, ctx_tokens, selected_embs, selected_valid, avail_mask)


# ---- Clean ONNX Export Wrappers ----

class CombatONNXWrapperV9(nn.Module):
    """Exports V9a-1 combat.onnx: explicit FP32 h_in -> h_out + stage pair_bias [1, 140, 140, 4], Critic stripped."""
    def __init__(self, policy: CommanderV9Policy):
        super().__init__()
        self.policy = policy

    def forward(
        self,
        grid: torch.Tensor,
        squad: torch.Tensor,
        glob: torch.Tensor,
        entities: torch.Tensor,
        entity_tiles: torch.Tensor,
        events: torch.Tensor,
        event_tiles: torch.Tensor,
        mask_type: torch.Tensor,
        mask_slot: torch.Tensor,
        mask_tile: torch.Tensor,
        dir_bias_f32: torch.Tensor,
        h_in: torch.Tensor,
        pair_bias: torch.Tensor,
    ):
        p = self.policy
        h_glob, h_squad, h_grid, h_lat, _, _ = p._backbone_tensors(
            grid, squad, glob, entities, entity_tiles, events, event_tiles,
            stage_idx=None, pair_bias=pair_bias,
        )
        h_glob, h_squad, h_out = p._apply_memory_step(h_glob, h_squad, h_lat, h_in)

        B, T, _ = h_grid.shape
        risk_probs = torch.sigmoid(p.risk_head(h_glob).float())
        mask_act5 = torch.cat([torch.ones((B, 1), device=grid.device, dtype=mask_type.dtype), mask_type], dim=-1)
        act5_logits = masked_logits(p.action_head(torch.cat([h_glob, risk_probs.to(h_glob.dtype)], dim=-1)), mask_act5)

        a_act5 = act5_logits.argmax(dim=-1)
        a_type = (a_act5 - 1).clamp(min=0)
        q_slot = p.slot_q(h_glob + p.type_emb(a_type))
        slot_raw = torch.einsum("bd,bsd->bs", q_slot, p.slot_k(h_squad)) / math.sqrt(p.d_model)
        m_slot = mask_slot.gather(1, a_type.view(B, 1, 1).expand(B, 1, p.n_slots)).squeeze(1)
        slot_logits = masked_logits(slot_raw, m_slot)

        a_slot = slot_logits.argmax(dim=-1)
        chosen_squad = h_squad.gather(1, a_slot.view(B, 1, 1).expand(B, 1, p.d_model)).squeeze(1)
        slot_dir_geom = dir_bias_f32.gather(
            1, a_slot.view(B, 1, 1, 1, 1).expand(B, 1, T, 4, p.dir_dims)
        ).squeeze(1)
        tile_base = torch.einsum("bd,btd->bt", p.tile_q(chosen_squad + h_glob), p.tile_k(h_grid)) / math.sqrt(p.d_model)
        sq_p = p.td_sq_proj(chosen_squad).view(B, 1, 1, 64)
        gr_p = p.td_gr_proj(h_grid).view(B, T, 1, 64)
        geom_p = p.td_geom_proj(slot_dir_geom)
        td_delta = p.td_out(F.silu(sq_p + gr_p + p.td_dir_emb + geom_p)).squeeze(-1)
        td_raw = (tile_base.unsqueeze(-1) + td_delta + p.td_geom_skip(slot_dir_geom).squeeze(-1)).reshape(B, T * 4)
        m_tile = mask_tile.gather(1, a_slot.view(B, 1, 1).expand(B, 1, T)).squeeze(1)
        td_logits = masked_logits(td_raw, m_tile.unsqueeze(-1).expand(B, T, 4).reshape(B, T * 4))
        return act5_logits, slot_logits, td_logits, h_out


class DraftEncodeONNXWrapperV9(nn.Module):
    def __init__(self, policy: CommanderV9Policy):
        super().__init__()
        self.policy = policy

    def forward(
        self,
        grid0: torch.Tensor,
        stage_preview: torch.Tensor,
        cand_feats: torch.Tensor,
        cand_valid: torch.Tensor,
        events: torch.Tensor,
        event_tiles: torch.Tensor,
        pair_bias: torch.Tensor,
    ):
        return self.policy.draft_encode(
            grid0, stage_preview, cand_feats, cand_valid, events, event_tiles,
            stage_idx=None, pair_bias=pair_bias,
        )


class DraftStepONNXWrapperV9(nn.Module):
    def __init__(self, policy: CommanderV9Policy):
        super().__init__()
        self.policy = policy

    def forward(
        self,
        h_cand: torch.Tensor,
        ctx_tokens: torch.Tensor,
        selected_embs: torch.Tensor,
        selected_valid: torch.Tensor,
        avail_mask: torch.Tensor,
    ):
        return self.policy.draft_step(h_cand, ctx_tokens, selected_embs, selected_valid, avail_mask)
