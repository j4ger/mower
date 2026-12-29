"""V8 Turbo Unified Adaptive Commander + Squad Drafter (CommanderV8Policy).

Speedups & Upgrades over V7:
 1. GRID_CH = 36 (32 V7 channels + 4 analytical spatial coverage channels: phys/arts/heal/anti-air DPS).
 2. Fused SDPA (`F.scaled_dot_product_attention`) during training; exact `ExportSafeMHA` path when `mobile_export=True`
    for 100% ONNX opset-17 + QDQ INT8 XNNPACK parity.
 3. Fused MoE `nn.Parameter` weights (`W1 [E*d_ff, D]`, `b1 [E*d_ff]`, `W2_T [D, E*d_ff]`, `b2 [E, D]`) eliminating
    the 80 MB per-forward `torch.stack`/`.permute()` weight copy, with exact Dummy-Slot-0 mobile export path!
 4. Hoisted non-recurrent memory layers (`mem_norm`, `mem_sa`, `mem_to_glob`, `mem_squad_attn`) OUT of the `for t in range(C)`
    loop in `eval_chunk`: only FP32 `mem_gru` loops over `C=16`, then all projections run ONCE at full `CB = C * Bc`!
 5. Full-graph `torch.compile` support for `_eval_chunk_core` and compiled `anchor_logits_chunk` (0 graph breaks!).
 6. Branchless `SymlogTwoHotValueHead.loss_masked` eliminating per-minibatch `.any()`/`.item()` GPU sync stalls.
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Categorical


GRID_CH = 36
OP_STATIC_DIM = 26
SQUAD_DIM = 37
GLOBAL_DIM = 19
ENTITY_DIM = 16
EVENT_DIM = 15
DIR_GEOM_DIMS = 8
STAGE_PREVIEW_DIM = 8
DRAFT_PERF_DIM = 4


def masked_logits(logits: torch.Tensor, valid_mask: torch.Tensor) -> torch.Tensor:
    """Float-safe masking with -1e4 (never -inf so INT8 QDQ & reverse KL never produce NaN)."""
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
    """Dual-path MHA:
    - Training / GPU (`mobile_export=False`): Fused `F.scaled_dot_product_attention` (Flash/MemEff kernel!).
    - ONNX Export (`mobile_export=True`): 4 explicit nn.Linear + manual matmul + float -1e4 mask (opset-17 QDQ safe).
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
            out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, scale=self.scale)
            out = out.transpose(1, 2).reshape(B, Lq, D)
            return self.o_proj(out)

        scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale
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

    def forward(self, x: torch.Tensor):
        return self.net(x), x.new_zeros((), dtype=torch.float32)


class Top2SparseMoEFFN(nn.Module):
    """Fused-Parameter Dual-Path Top-2 Sparse MoE:
    - GPU / torch.compile path: pre-fused `W1 [E*d_ff, D]`, `b1 [E*d_ff]`, `W2_T [D, E*d_ff]`, `b2 [E, D]`
      eliminating the 80 MB per-forward `torch.stack`/`.permute()` weight copy!
    - Android B=1 ONNX export path (`mobile_export=True`): Dummy-Slot-0 per-expert linear dispatch
      (slices fold into static per-expert constants under ONNX constant folding, exact parity <1e-5!).
    """
    def __init__(self, d_model: int, d_ff: int, n_experts: int = 8, top_k: int = 2):
        super().__init__()
        self.d_model = d_model
        self.d_ff = d_ff
        self.n_experts = n_experts
        self.top_k = top_k
        self.router = nn.Linear(d_model, n_experts)

        self.W1 = nn.Parameter(torch.empty(n_experts * d_ff, d_model))
        self.b1 = nn.Parameter(torch.empty(n_experts * d_ff))
        self.W2_T = nn.Parameter(torch.empty(d_model, n_experts * d_ff))
        self.b2 = nn.Parameter(torch.empty(n_experts, d_model))
        self.mobile_export = False
        self._reset_expert_parameters()

    def _reset_expert_parameters(self):
        bound1 = 1.0 / math.sqrt(self.d_model)
        bound2 = 1.0 / math.sqrt(self.d_ff)
        with torch.no_grad():
            for e in range(self.n_experts):
                s = e * self.d_ff
                t = s + self.d_ff
                nn.init.kaiming_uniform_(self.W1[s:t], a=math.sqrt(5))
                nn.init.uniform_(self.b1[s:t], -bound1, bound1)
                nn.init.kaiming_uniform_(self.W2_T[:, s:t], a=math.sqrt(5))
                nn.init.uniform_(self.b2[e], -bound2, bound2)

    def forward(self, x: torch.Tensor):
        if self.mobile_export:
            return self.forward_mobile_b1(x), x.new_zeros((), dtype=torch.float32)

        B, N, D = x.shape
        M = B * N
        x_flat = x.reshape(M, D)

        logits = self.router(x_flat)
        probs = F.softmax(logits.float(), dim=-1)
        topk_w, topk_idx = torch.topk(probs, k=self.top_k, dim=-1)  # [M, K]
        topk_w = topk_w / topk_w.sum(dim=-1, keepdim=True).clamp(min=1e-6)

        one_hot = F.one_hot(topk_idx, num_classes=self.n_experts).float()  # [M, K, E]
        f_e = one_hot.sum(dim=1).mean(dim=0) / float(self.top_k)           # [E]
        p_e = probs.mean(dim=0)                                            # [E]
        lb_loss = self.n_experts * (f_e * p_e).sum() - 1.0

        mask_w = torch.zeros((M, self.n_experts), device=x.device, dtype=x.dtype)
        mask_w.scatter_add_(1, topk_idx, topk_w.to(x.dtype))

        # Direct 2-GEMM over fused Parameters — ZERO stack/permute copies!
        h_all = F.linear(x_flat, self.W1.to(x.dtype), self.b1.to(x.dtype))
        h_all = F.gelu(h_all.view(M, self.n_experts, self.d_ff))
        h_weighted = (h_all * mask_w.unsqueeze(-1)).reshape(M, self.n_experts * self.d_ff)
        y = F.linear(h_weighted, self.W2_T.to(x.dtype)) + torch.matmul(mask_w, self.b2.to(x.dtype))
        return y.view(B, N, D), lb_loss

    def forward_mobile_b1(self, x: torch.Tensor) -> torch.Tensor:
        """ONNX-exportable Dummy-Slot-0 per-expert linear path (exact match to fused 2-GEMM)."""
        B, N, D = x.shape
        M = B * N
        x_flat = x.reshape(M, D)
        probs = F.softmax(self.router(x_flat).float(), dim=-1)
        topk_w, topk_idx = torch.topk(probs, k=self.top_k, dim=-1)
        topk_w = (topk_w / topk_w.sum(dim=-1, keepdim=True).clamp(min=1e-6)).to(x.dtype)

        x_pad = torch.cat([x_flat.new_zeros((1, D)), x_flat], dim=0)  # [M+1, D]
        token_ids = torch.arange(1, M + 1, device=x.device, dtype=torch.long).unsqueeze(1).expand(M, self.top_k)
        out = x_flat.new_zeros((M, D))

        for e_idx in range(self.n_experts):
            match = (topk_idx == e_idx)
            sel_ids = torch.where(match, token_ids, torch.zeros_like(token_ids))
            sel_w = torch.where(match, topk_w, torch.zeros_like(topk_w))
            idx_1 = sel_ids.sum(dim=1)
            w_1 = sel_w.sum(dim=1)
            x_e = x_pad.index_select(0, idx_1)
            s = e_idx * self.d_ff
            t = s + self.d_ff
            h_e = F.gelu(F.linear(x_e, self.W1[s:t].to(x.dtype), self.b1[s:t].to(x.dtype)))
            y_e = F.linear(h_e, self.W2_T[:, s:t].to(x.dtype), self.b2[e_idx].to(x.dtype))
            out = out + y_e * w_1.unsqueeze(-1)
        return out.view(B, N, D)


class GridSelfAttnBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.attn = ExportSafeMHA(d_model, n_heads)
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = DenseFFN(d_model, d_model * 2)

    def forward(self, x: torch.Tensor, valid_mask: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.norm1(x), self.norm1(x), valid_mask)
        f_out, _ = self.ffn(self.norm2(x))
        return (x + f_out) * valid_mask.unsqueeze(-1).to(x.dtype)


class PerceiverV8Block(nn.Module):
    def __init__(
        self,
        d_model: int,
        n_heads: int,
        use_cross_grid: bool,
        use_cross_ev: bool,
        use_moe: bool,
        n_experts: int = 8,
        d_ff: int = 768,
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
            self.ffn = Top2SparseMoEFFN(d_model, d_ff=d_ff, n_experts=n_experts, top_k=2)
        else:
            self.ffn = DenseFFN(d_model, d_ff=d_ff)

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
        core = core + self.self_attn(self.sa_norm(core), self.sa_norm(core), core_valid)
        ffn_out, lb_loss = self.ffn(self.ffn_norm(core))
        core = core + ffn_out
        return core, lb_loss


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

    def loss_masked(self, logits: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """Branchless masked loss (zero GPU sync stalls!)."""
        per = self._per_elem_loss(logits, target)
        m = mask.float()
        return (per * m).sum() / m.sum().clamp(min=1.0)


class DraftHeadV8(nn.Module):
    """Unified Pre-Battle & Try-2 Adaptive Squad Drafter."""
    def __init__(self, d_model: int = 384, n_heads: int = 6):
        super().__init__()
        self.d_model = d_model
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
        self.cand_sa_norm = nn.LayerNorm(d_model)
        self.cand_sa = ExportSafeMHA(d_model, n_heads)
        self.cand_ffn1_norm = nn.LayerNorm(d_model)
        self.cand_ffn1 = DenseFFN(d_model, d_model * 2)

        self.cand_ctx_norm_q = nn.LayerNorm(d_model)
        self.cand_ctx_norm_kv = nn.LayerNorm(d_model)
        self.cand_ctx_attn = ExportSafeMHA(d_model, n_heads)
        self.cand_ffn2_norm = nn.LayerNorm(d_model)
        self.cand_ffn2 = DenseFFN(d_model, d_model * 2)
        self.cand_out_norm = nn.LayerNorm(d_model)

        self.draft_query = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        self.dec_sel_norm1 = nn.LayerNorm(d_model)
        self.dec_sel_attn1 = ExportSafeMHA(d_model, n_heads)
        self.dec_ctx_norm1 = nn.LayerNorm(d_model)
        self.dec_ctx_attn1 = ExportSafeMHA(d_model, n_heads)
        self.dec_ffn1_norm = nn.LayerNorm(d_model)
        self.dec_ffn1 = DenseFFN(d_model, d_model * 2)

        self.dec_sel_norm2 = nn.LayerNorm(d_model)
        self.dec_sel_attn2 = ExportSafeMHA(d_model, n_heads)
        self.dec_ctx_norm2 = nn.LayerNorm(d_model)
        self.dec_ctx_attn2 = ExportSafeMHA(d_model, n_heads)
        self.dec_ffn2_norm = nn.LayerNorm(d_model)
        self.dec_ffn2 = DenseFFN(d_model, d_model * 2)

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
        hc = hc + self.cand_sa(self.cand_sa_norm(hc), self.cand_sa_norm(hc), cand_valid)
        f1, _ = self.cand_ffn1(self.cand_ffn1_norm(hc))
        hc = hc + f1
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

        q = q + has_sel.unsqueeze(-1) * self.dec_sel_attn2(self.dec_sel_norm2(q), selected_embs, safe_sel_valid)
        q = q + self.dec_ctx_attn2(self.dec_ctx_norm2(q), ctx_tokens, ctx_valid)
        f2, _ = self.dec_ffn2(self.dec_ffn2_norm(q))
        q = q + f2

        pq = self.ptr_q(q.squeeze(1))
        pk = self.ptr_k(h_cand)
        raw = torch.einsum("bd,bmd->bm", pq, pk) / math.sqrt(self.d_model)
        return masked_logits(raw, avail_mask)


class CommanderV8Policy(nn.Module):
    """V8 Turbo Unified Adaptive Commander + Squad Drafter."""
    def __init__(
        self,
        d_model: int = 384,
        n_heads: int = 6,
        stem_ch: int = 160,
        n_latents: int = 16,
        n_layers: int = 6,
        n_experts: int = 8,
        d_ff: int = 768,
        n_slots: int = 8,
        n_entities: int = 8,
        n_events: int = 64,
        dir_dims: int = DIR_GEOM_DIMS,
        default_H: int = 10,
        default_W: int = 14,
    ):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.stem_ch = stem_ch
        self.n_latents = n_latents
        self.n_layers = n_layers
        self.n_experts = n_experts
        self.n_slots = n_slots
        self.n_entities = n_entities
        self.n_events = n_events
        self.dir_dims = dir_dims
        self.default_H = default_H
        self.default_W = default_W

        # 1. Lean Masked Spatial Stem (GRID_CH=36 -> 160ch) + 2D continuous tile_pos + 1L GridSelfAttn
        self.stem_in = nn.Conv2d(GRID_CH, stem_ch, 3, padding=1, bias=False)
        self.stem_in_norm = MaskedRMSNorm2d(stem_ch)
        self.stem_blocks = nn.ModuleList([LeanMaskedResBlock2d(stem_ch) for _ in range(4)])
        self.stem_proj = nn.Conv2d(stem_ch, d_model, 1, bias=True)
        self.tile_pos_mlp = nn.Linear(4, d_model)
        self.register_buffer("default_coords", make_2d_coords(default_H, default_W, torch.device("cpu"), torch.float32))
        self.grid_sa = GridSelfAttnBlock(d_model, n_heads)

        # 2. Token Encoders
        self.global_enc = nn.Sequential(nn.Linear(GLOBAL_DIM, d_model), nn.LayerNorm(d_model), nn.SiLU(), nn.Linear(d_model, d_model))
        self.squad_enc = nn.Sequential(nn.Linear(SQUAD_DIM, d_model), nn.LayerNorm(d_model), nn.SiLU(), nn.Linear(d_model, d_model))
        self.entity_enc = nn.Sequential(nn.Linear(ENTITY_DIM, d_model), nn.LayerNorm(d_model), nn.SiLU(), nn.Linear(d_model, d_model))
        self.event_enc = nn.Sequential(nn.Linear(EVENT_DIM, d_model), nn.LayerNorm(d_model), nn.SiLU(), nn.Linear(d_model, d_model))
        self.latents = nn.Parameter(torch.randn(1, n_latents, d_model) * 0.02)

        # 3. 6L Perceiver (cross_grid at 0,3; cross_ev at 2,5; Fused Top-2 Sparse MoE at 2,3,4,5)
        self.blocks = nn.ModuleList([
            PerceiverV8Block(
                d_model=d_model, n_heads=n_heads,
                use_cross_grid=(i in (0, 3)),
                use_cross_ev=(i in (2, 5)),
                use_moe=(i >= 2),
                n_experts=n_experts, d_ff=d_ff,
            )
            for i in range(n_layers)
        ])
        self.core_out_norm = nn.LayerNorm(d_model)

        self.gb_norm_q = nn.LayerNorm(d_model)
        self.gb_norm_kv = nn.LayerNorm(d_model)
        self.grid_back_attn = ExportSafeMHA(d_model, n_heads)
        self.grid_out_norm = nn.LayerNorm(d_model)

        self.future_wave_head = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.SiLU(),
            nn.Linear(d_model // 2, 6),
        )

        # 4. Cross-Frame Recurrent Latent Working Memory (FP32 GRUCell + Hoisted Memory Projections)
        self.mem_gru = nn.GRUCell(d_model, d_model)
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

        # 6. Unified DraftHead
        self.draft_head = DraftHeadV8(d_model=d_model, n_heads=n_heads)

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

    def set_mobile_export(self, enabled: bool):
        """Toggle ExportSafeMHA & Dummy-Slot-0 MoE across ALL submodules for exact ONNX opset-17 export."""
        for m in self.modules():
            if isinstance(m, (ExportSafeMHA, Top2SparseMoEFFN)):
                m.mobile_export = enabled

    def init_memory(self, batch_size: int, device: torch.device, dtype: torch.dtype = torch.float32) -> torch.Tensor:
        return torch.zeros((batch_size, self.n_latents, self.d_model), device=device, dtype=dtype)

    def compile_for_training(self):
        """Compile both single-step backbone and full eval_chunk (backbone + GRU + hoisted mem + heads)."""
        if hasattr(torch, "compile"):
            self._compiled_backbone = torch.compile(self._backbone_tensors, dynamic=True)
            self._compiled_eval_chunk = torch.compile(self._eval_chunk_core, dynamic=True)

    def compile_anchor(self):
        """Compile inference-only anchor logit evaluator (used in opt via 1 pass instead of rollout!)."""
        if hasattr(torch, "compile"):
            self._compiled_anchor_chunk = torch.compile(self._anchor_chunk_core, dynamic=True)

    def _tile_pos_for(self, H: int, W: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        if H == self.default_H and W == self.default_W:
            coords = self.default_coords.to(device=device, dtype=dtype)
        else:
            coords = make_2d_coords(H, W, device=device, dtype=dtype)
        return self.tile_pos_mlp(coords)

    def encode_grid_only(self, grid: torch.Tensor):
        B, _, H, W = grid.shape
        valid_2d = (grid[:, 0:1] > 0.5).to(grid.dtype)
        grid_valid = valid_2d.flatten(1)
        g = F.silu(self.stem_in_norm(self.stem_in(grid), valid_2d))
        for sb in self.stem_blocks:
            g = sb(g, valid_2d)
        g = self.stem_proj(g).flatten(2).transpose(1, 2)
        tpos = self._tile_pos_for(H, W, grid.device, g.dtype)
        g = (g + tpos) * grid_valid.unsqueeze(-1)
        h_grid = self.grid_sa(g, grid_valid)
        return h_grid, grid_valid, tpos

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
    ):
        B = grid.shape[0]
        h_grid, grid_valid, tpos = self.encode_grid_only(grid)
        T = tpos.shape[1]

        h_glob = self.global_enc(glob).unsqueeze(1)
        h_squad = self.squad_enc(squad)

        ent_valid = (entities[:, :, -1] > 0.5).to(grid.dtype)
        e_idx = entity_tiles.long().clamp(0, T - 1)
        ent_pos = tpos.squeeze(0).index_select(0, e_idx.reshape(-1)).view(B, self.n_entities, self.d_model)
        h_ent = (self.entity_enc(entities) + ent_pos) * ent_valid.unsqueeze(-1)

        h_ev, safe_ev_valid, has_ev = self.encode_events(events, event_tiles, glob[:, 5], tpos)

        lat = self.latents.expand(B, -1, -1).to(h_grid.dtype)
        core = torch.cat([h_glob, h_squad, h_ent, lat], dim=1)
        ones_gs = torch.ones((B, 1 + self.n_slots), device=grid.device, dtype=grid.dtype)
        ones_lat = torch.ones((B, self.n_latents), device=grid.device, dtype=grid.dtype)
        core_valid = torch.cat([ones_gs, ent_valid, ones_lat], dim=1)

        lb_terms = []
        for blk in self.blocks:
            core, lb = blk(core, core_valid, h_grid, grid_valid, h_ev, safe_ev_valid, has_ev)
            if blk.use_moe:
                lb_terms.append(lb)
        lb_loss = torch.stack(lb_terms).mean() if lb_terms else grid.new_zeros((), dtype=torch.float32)

        core = self.core_out_norm(core)
        gb_out = self.grid_back_attn(self.gb_norm_q(h_grid), self.gb_norm_kv(core), core_valid)
        h_grid_out = self.grid_out_norm(h_grid + gb_out) * grid_valid.unsqueeze(-1)

        h_glob_out = core[:, 0]
        h_squad_out = core[:, 1 : 1 + self.n_slots]
        h_lat_out = core[:, 1 + self.n_slots + self.n_entities :]
        fw_logits = self.future_wave_head(h_glob_out).float()
        return h_glob_out, h_squad_out, h_grid_out, h_lat_out, fw_logits, lb_loss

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
        B, L, D = h_lat.shape
        with torch.amp.autocast(device_type=h_lat.device.type, enabled=False):
            next_mem = self.mem_gru(h_lat.reshape(B * L, D).float(), h_mem.reshape(B * L, D).float()).view(B, L, D)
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

        # Direct log_softmax + gather for logp & entropy (faster & cleaner under torch.compile than Categorical!)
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
        fn = self._compiled_backbone if self._compiled_backbone is not None else self._backbone_tensors
        h_glob, h_squad, h_grid, h_lat, _, _ = fn(
            obs["grid"], obs["squad"], obs["global"],
            obs["entities"], obs["entity_tiles"], obs["events"], obs["event_tiles"],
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
        act_seq: torch.Tensor,
        done_seq: torch.Tensor,
        h_init: torch.Tensor,
    ):
        """Tensor-only full chunk forward (0 graph breaks, hoisted memory projections at full CB = C*Bc!)."""
        C, Bc = act_seq.shape[0], act_seq.shape[1]
        CB = C * Bc
        H, W = grid_seq.shape[-2], grid_seq.shape[-1]

        h_glob_f, h_squad_f, h_grid_f, h_lat_f, fw_logits_f, lb_loss = self._backbone_tensors(
            grid_seq.reshape(CB, GRID_CH, H, W),
            squad_seq.reshape(CB, self.n_slots, SQUAD_DIM),
            glob_seq.reshape(CB, GLOBAL_DIM),
            ent_seq.reshape(CB, self.n_entities, ENTITY_DIM),
            et_seq.reshape(CB, self.n_entities),
            ev_seq.reshape(CB, self.n_events, EVENT_DIM),
            evt_seq.reshape(CB, self.n_events),
        )

        # ONLY FP32 mem_gru loops over C; all other memory layers are hoisted outside the loop!
        L, D = self.n_latents, self.d_model
        h_lat_s = h_lat_f.view(C, Bc, L, D)
        h = h_init.float()
        mem_list = []
        h_pre_list = []
        with torch.amp.autocast(device_type=h_lat_f.device.type, enabled=False):
            for t in range(C):
                h_pre_list.append(h)
                h_next = self.mem_gru(h_lat_s[t].reshape(Bc * L, D).float(), h.reshape(Bc * L, D)).view(Bc, L, D)
                mem_list.append(h_next)
                h = h_next * (1.0 - done_seq[t].float()).view(Bc, 1, 1)

        all_mem = torch.stack(mem_list, dim=0).reshape(CB, L, D)
        h_pre_all = torch.stack(h_pre_list, dim=0)

        # Hoisted projections run ONCE at full CB = C * Bc!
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
            lb_loss,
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
        act_seq: torch.Tensor,
        done_seq: torch.Tensor,
        h_init: torch.Tensor,
    ):
        """Lightweight compiled anchor forward returning ONLY (a5_logits, sl_logits, td_logits, h_end)."""
        res = self._eval_chunk_core(
            grid_seq, squad_seq, glob_seq, ent_seq, et_seq, ev_seq, evt_seq,
            mt_seq, ms_seq, ml_seq, db_seq, act_seq, done_seq, h_init,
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
        """Compute exact BC-anchor (act5_logits, slot_logits, td_logits, h_next) in 1 compiled pass."""
        fn = self._compiled_anchor_chunk if self._compiled_anchor_chunk is not None else self._anchor_chunk_core
        return fn(
            obs_seq["grid"], obs_seq["squad"], obs_seq["global"],
            obs_seq["entities"], obs_seq["entity_tiles"],
            obs_seq["events"], obs_seq["event_tiles"],
            obs_seq["mask_type"], obs_seq["mask_slot"], obs_seq["mask_tile"], obs_seq["dir_bias"],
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
    ):
        h_grid0, grid_valid, tpos = self.encode_grid_only(grid0)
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

class CombatONNXWrapper(nn.Module):
    """Exports combat.onnx (GRID_CH=36): explicit FP32 h_in -> h_out, Critic stripped."""
    def __init__(self, policy: CommanderV8Policy):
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
    ):
        p = self.policy
        h_glob, h_squad, h_grid, h_lat, _, _ = p._backbone_tensors(
            grid, squad, glob, entities, entity_tiles, events, event_tiles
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


class DraftEncodeONNXWrapper(nn.Module):
    def __init__(self, policy: CommanderV8Policy):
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
    ):
        return self.policy.draft_encode(grid0, stage_preview, cand_feats, cand_valid, events, event_tiles)


class DraftStepONNXWrapper(nn.Module):
    def __init__(self, policy: CommanderV8Policy):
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
