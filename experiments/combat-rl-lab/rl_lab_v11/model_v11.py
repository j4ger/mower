"""V11 Unified Adaptive Commander (`CommanderV11Policy`): 5D ONNX + Tactical Aggro/Air/Choke + APC + DraftSkillV11.

Upgrades V10.5's `CommanderV10Policy` for V11:
  - Frozen V11 dimensions:
      `GRID_CH=38` (ch36 ranged_enemy_threat_zone, ch37 ally_aggro_rank),
      `OP_STATIC_DIM=45` ([43] baseTauntNorm, [44] hasSelfShieldOrInvuln),
      `SQUAD_DIM=59` (45 static + 14 dynamic: deployOrderRank, effectiveTauntNorm, underRangedFire),
      `ENTITY_DIM=18` ([15] isRangedEnemy, [16] enemyRangeNorm, [17] valid),
      `DIR_GEOM_DIMS=12` ([10] exactAirPathCov, [11] chokeCov).
  - `V11_FULL_CFG`: d_model=448, n_heads=7, stem_ch=192, n_latents=16, 1S 512 + 16R 768 Top-2 MoE (~82.5M total)
  - `V11_MINI_CFG`: d_model=224, n_heads=4, stem_ch=96,  n_latents=16, 1S 256 + 8R 384 Top-2 MoE (~15.3M total)
  - Preserves V10.5's CUDA BF16 `_probe_cuda_grouped_mm_ok`, checkpointed `_chunked_bmm_dispatch`,
    post-memory `grid_back_attn`, `squad_tiles` binding, 128d gated `td_delta`,
    `AsymmetricHLGaussCritic` (HL-Gauss-75 `[-16, +20]` + Osband Priors `gain=1.5, scale=1.5`),
    and multi-tier zero-annotation aux heads.
  - `td_geom_skip` init: `[1.0, 0.8, 0.8, 0.1, 0.0, 0.7, 0.9, -1.5, 0.3, 0.0, 0.3, 0.3]`
    (`dim9` `failHeatmapCov == 0.0` so Try-2 is learned via gated `td_delta`; `dim10/11` get `+0.3`).
  - CRITICAL FIX — 5D `dir_bias` `CombatONNXWrapperV11(policy, export_v_obs=False)`:
    ALWAYS accepts 5D `dir_bias [B, 8, 140, 4, 12]` (uint8) and dynamically gathers `a_slot`
    via an ONNX-clean `Gather(axis=1)` (zero `if dir_bias.ndim == 5:` branch compiled out!).
    Optional `export_v_obs=True` exposes `(v_obs_mean, v_obs_std)` (<0.2 ms tiny 2-MLP) while
    `export_v_obs=False` (default) strictly strips `value_head` completely!
"""
from __future__ import annotations

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Categorical
from torch.utils.checkpoint import checkpoint as _grad_checkpoint

from draft_skill_v11 import (
    H_PAD,
    W_PAD,
    TILES_PAD,
    N_SLOTS,
    GRID_CH,
    OP_STATIC_DIM,
    SQUAD_DYN_DIM,
    SQUAD_DIM,
    GLOBAL_DIM,
    N_ENTITIES,
    ENTITY_DIM,
    N_EVENTS,
    EVENT_DIM,
    DIR_GEOM_DIMS,
    STAGE_PREVIEW_DIM,
    PRIV_DIM,
    DRAFT_PERF_DIM,
    SKILL_FEAT_DIM,
    MAX_SKILLS,
    masked_logits,
    ExportSafeMHA,
    DenseFFN,
    DraftSkillHeadV11,
    DraftSkillEncodeONNXWrapper,
    DraftSkillStepONNXWrapper,
)
from route_dag_v9 import PAIR_BIAS_CH


V11_FULL_CFG = dict(
    d_model=448,
    n_heads=7,
    stem_ch=192,
    n_grid_sa=2,
    n_latents=16,
    n_layers=6,
    n_routed=16,
    d_ff_dense=896,
    d_ff_shared=512,
    d_ff_moe=768,
    td_hidden=192,
    draft_k_latents=32,
    draft_n_isab_layers=2,
)

V11_FULL_XL_CFG = dict(
    d_model=448,
    n_heads=7,
    stem_ch=192,
    n_grid_sa=3,
    n_latents=16,
    n_layers=6,
    n_routed=16,
    d_ff_dense=896,
    d_ff_shared=512,
    d_ff_moe=1024,
    td_hidden=192,
    draft_k_latents=32,
    draft_n_isab_layers=2,
)

V11_MINI_CFG = dict(
    d_model=224,
    n_heads=4,
    stem_ch=96,
    n_grid_sa=2,
    n_latents=16,
    n_layers=6,
    n_routed=8,
    d_ff_dense=448,
    d_ff_shared=256,
    d_ff_moe=384,
    td_hidden=192,
    draft_k_latents=16,
    draft_n_isab_layers=1,
)


_GROUPED_MM = getattr(F, "grouped_mm", None) or getattr(torch, "_grouped_mm", None)
_CUDA_GMM_PROBE_CACHE: dict[int, bool] = {}


def _probe_cuda_grouped_mm_ok(device: torch.device) -> bool:
    """One-time cached probe verifying CUDA BF16 F.grouped_mm fwd+bwd with L=33, odd counts & 0-token expert."""
    if _GROUPED_MM is None or device.type != "cuda":
        return False
    dev_idx = 0 if device.index is None else int(device.index)
    cached = _CUDA_GMM_PROBE_CACHE.get(dev_idx)
    if cached is not None:
        return cached
    if not torch.cuda.is_available() or torch.cuda.get_device_capability(dev_idx)[0] < 8:
        _CUDA_GMM_PROBE_CACHE[dev_idx] = False
        return False
    if torch.compiler.is_compiling():
        return False
    ok = False
    try:
        with torch.inference_mode(False), torch.enable_grad(), torch.amp.autocast(device_type="cuda", enabled=False):
            L, D, H, E = 33, 64, 128, 4
            counts = torch.tensor([1, 0, 3, 1], device=device, dtype=torch.int32)
            offs = torch.cumsum(counts * L, dim=0, dtype=torch.int32)
            x = torch.randn((5 * L, D), device=device, dtype=torch.bfloat16, requires_grad=True)
            W = torch.randn((E, D, H), device=device, dtype=torch.bfloat16, requires_grad=True)
            y = _GROUPED_MM(x, W, offs=offs)
            loss = (y * torch.randn_like(y)).sum()
            gx, gW = torch.autograd.grad(loss, (x, W))
            ok = bool(
                torch.isfinite(y).all().item()
                and torch.isfinite(gx).all().item()
                and torch.isfinite(gW).all().item()
            )
    except Exception:
        ok = False
    _CUDA_GMM_PROBE_CACHE[dev_idx] = ok
    return ok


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


def _make_small_orth_mlp(in_dim: int, hidden_dim: int, out_dim: int, gain: float = 0.01) -> nn.Sequential:
    """2-layer SiLU MLP with small orthogonal final layer init + zero bias."""
    net = nn.Sequential(
        nn.Linear(in_dim, hidden_dim),
        nn.SiLU(),
        nn.Linear(hidden_dim, out_dim),
    )
    nn.init.orthogonal_(net[-1].weight, gain=gain)
    nn.init.zeros_(net[-1].bias)
    return net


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


class SwiGLUFFN(nn.Module):
    """Dense SwiGLU FFN for the first 2 Perceiver layers."""

    def __init__(self, d_model: int, d_ff: int):
        super().__init__()
        self.w_gate = nn.Linear(d_model, d_ff)
        self.w_up = nn.Linear(d_model, d_ff)
        self.w_down = nn.Linear(d_ff, d_model)

    def forward(self, x: torch.Tensor, core_valid: torch.Tensor | None = None):
        return self.w_down(F.silu(self.w_gate(x)) * self.w_up(x)), None


def _grouped_mm_dispatch(
    x: torch.Tensor,
    topk_idx: torch.Tensor,
    topk_w: torch.Tensor,
    counts_i32: torch.Tensor,
    W1: torch.Tensor,
    b1: torch.Tensor,
    W2: torch.Tensor,
    b2: torch.Tensor,
) -> torch.Tensor:
    """Zero-sync, 100% drop-free, torch.compile-fusible grouped GEMM MoE dispatch (0 CPU-GPU sync!)."""
    B, L, D = x.shape
    K = topk_idx.shape[1]
    BK = B * K
    flat_e = topk_idx.reshape(BK)
    flat_b = torch.arange(B, device=x.device).unsqueeze(1).expand(B, K).reshape(BK)
    flat_w = topk_w.reshape(BK)

    order = torch.argsort(flat_e, stable=True)
    sorted_e = flat_e.index_select(0, order)
    sorted_b = flat_b.index_select(0, order)
    sorted_w = flat_w.index_select(0, order)

    offs = torch.cumsum(counts_i32 * L, dim=0, dtype=torch.int32)
    x_sorted = x.index_select(0, sorted_b).reshape(BK * L, D).contiguous()

    dt = x.dtype
    w1_t = W1.to(dt)
    b1_t = b1.to(dt)
    w2_t = W2.to(dt)
    b2_t = b2.to(dt)

    h = _GROUPED_MM(x_sorted, w1_t, offs=offs)
    b1_s = b1_t.index_select(0, sorted_e).unsqueeze(1).expand(BK, L, -1).reshape(BK * L, -1)
    h = F.gelu(h + b1_s)
    y = _GROUPED_MM(h, w2_t, offs=offs)
    b2_s = b2_t.index_select(0, sorted_e).unsqueeze(1).expand(BK, L, -1).reshape(BK * L, D)
    y = (y + b2_s).reshape(BK, L, D) * sorted_w.view(BK, 1, 1)

    out = x.new_zeros((B, L, D))
    out.index_add_(0, sorted_b, y)
    return out


def _chunked_bmm_step(
    xc: torch.Tensor,
    ec: torch.Tensor,
    wc: torch.Tensor,
    w1_t: torch.Tensor,
    b1_t: torch.Tensor,
    w2_t: torch.Tensor,
    b2_t: torch.Tensor,
) -> torch.Tensor:
    hc = F.gelu(torch.bmm(xc, w1_t.index_select(0, ec)) + b1_t.index_select(0, ec).unsqueeze(1))
    yc = torch.bmm(hc, w2_t.index_select(0, ec)) + b2_t.index_select(0, ec).unsqueeze(1)
    return yc * wc.view(-1, 1, 1)


def _chunked_bmm_dispatch(
    x: torch.Tensor,
    topk_idx: torch.Tensor,
    topk_w: torch.Tensor,
    W1: torch.Tensor,
    b1: torch.Tensor,
    W2: torch.Tensor,
    b2: torch.Tensor,
    chunk_size: int = 64,
    use_checkpoint: bool = True,
) -> torch.Tensor:
    """Zero-sync, 100% drop-free, checkpointed batched fallback for FP32/FP16 or non-grouped_mm CUDA."""
    B, L, D = x.shape
    K = topk_idx.shape[1]
    BK = B * K
    flat_e = topk_idx.reshape(BK)
    flat_b = torch.arange(B, device=x.device).unsqueeze(1).expand(B, K).reshape(BK)
    flat_w = topk_w.reshape(BK)

    dt = x.dtype
    w1_t = W1.to(dt)
    b1_t = b1.to(dt)
    w2_t = W2.to(dt)
    b2_t = b2.to(dt)

    do_ckpt = (
        use_checkpoint
        and torch.is_grad_enabled()
        and (
            x.requires_grad
            or topk_w.requires_grad
            or W1.requires_grad
            or b1.requires_grad
            or W2.requires_grad
            or b2.requires_grad
        )
    )
    out = x.new_zeros((B, L, D))
    for off in range(0, BK, chunk_size):
        end = min(BK, off + chunk_size)
        ec = flat_e[off:end]
        bc = flat_b[off:end]
        wc = flat_w[off:end]
        xc = x.index_select(0, bc)
        if do_ckpt:
            yc_w = _grad_checkpoint(_chunked_bmm_step, xc, ec, wc, w1_t, b1_t, w2_t, b2_t, use_reentrant=False)
        else:
            yc_w = _chunked_bmm_step(xc, ec, wc, w1_t, b1_t, w2_t, b2_t)
        out.index_add_(0, bc, yc_w)
    return out


class FrameGatedMoEFFNV11(nn.Module):
    """Frame-Gated Aux-Loss-Free Sparse MoE (Zero-sync grouped_mm training + U8U8 ARM64 export)."""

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

        self.shared_fc1 = nn.Linear(d_model, d_ff_shared)
        self.shared_fc2 = nn.Linear(d_ff_shared, d_model)

        self.router = nn.Linear(d_model, n_routed)
        self.register_buffer("router_bias", torch.zeros(n_routed, dtype=torch.float32))

        self.W1 = nn.Parameter(torch.empty(n_routed, d_model, d_ff_moe))
        self.b1 = nn.Parameter(torch.zeros(n_routed, d_ff_moe))
        self.W2 = nn.Parameter(torch.empty(n_routed, d_ff_moe, d_model))
        self.b2 = nn.Parameter(torch.zeros(n_routed, d_model))

        self.mobile_export = False
        self._reset_parameters()

    def _reset_parameters(self):
        with torch.no_grad():
            for e in range(self.n_routed):
                nn.init.kaiming_uniform_(self.W1[e].t(), a=math.sqrt(5))
                nn.init.kaiming_uniform_(self.W2[e].t(), a=math.sqrt(5))
            nn.init.zeros_(self.b1)
            nn.init.zeros_(self.b2)
            nn.init.normal_(self.router.weight, mean=0.0, std=0.02)
            nn.init.zeros_(self.router.bias)

    def _apply(self, fn, recurse=True):
        res = super()._apply(fn, recurse=recurse)
        if self.W1.device.type == "cuda":
            _probe_cuda_grouped_mm_ok(self.W1.device)
        return res

    def forward(self, x: torch.Tensor, core_valid: torch.Tensor | None = None):
        shared_out = self.shared_fc2(F.gelu(self.shared_fc1(x)))

        if core_valid is not None:
            m = core_valid.unsqueeze(-1).to(x.dtype)
            frame_ctx = (x * m).sum(dim=1) / m.sum(dim=1).clamp(min=1.0)
        else:
            frame_ctx = x[:, 0]

        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            scores = self.router(frame_ctx.float())
            biased_scores = scores + self.router_bias.unsqueeze(0)
            _, topk_idx = torch.topk(biased_scores, k=self.top_k, dim=-1)
            topk_scores = scores.gather(-1, topk_idx)
            topk_w = F.softmax(topk_scores, dim=-1).to(x.dtype)

        if self.mobile_export:
            routed_out = None
            for k in range(self.top_k):
                ek = topk_idx[0, k]
                w1 = self.W1[ek]
                b1 = self.b1[ek]
                w2 = self.W2[ek]
                b2 = self.b2[ek]
                h = F.gelu(torch.matmul(x, w1) + b1)
                y = torch.matmul(h, w2) + b2
                term = y * topk_w[0, k]
                routed_out = term if routed_out is None else (routed_out + term)
            return shared_out + routed_out, None

        counts_i32 = F.one_hot(topk_idx, num_classes=self.n_routed).sum(dim=(0, 1), dtype=torch.int32)
        use_gmm = (
            _GROUPED_MM is not None
            and (
                (x.device.type == "cpu" and x.dtype in (torch.float32, torch.bfloat16))
                or (x.device.type == "cuda" and x.dtype == torch.bfloat16 and _probe_cuda_grouped_mm_ok(x.device))
            )
        )
        if use_gmm:
            routed_out = _grouped_mm_dispatch(
                x, topk_idx, topk_w, counts_i32, self.W1, self.b1, self.W2, self.b2
            )
        else:
            routed_out = _chunked_bmm_dispatch(
                x, topk_idx, topk_w, self.W1, self.b1, self.W2, self.b2
            )
        expert_counts = counts_i32.to(torch.float32).detach()
        return shared_out + routed_out, expert_counts


class GridSelfAttnBlockV11(nn.Module):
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
            attn_bias = self.pair_bias_proj(pair_bias.to(x.dtype)).permute(0, 3, 1, 2)
        h_n = self.norm1(x)
        x = x + self.attn(h_n, h_n, valid_mask, attn_bias=attn_bias)
        f_out, _ = self.ffn(self.norm2(x))
        return (x + f_out) * valid_mask.unsqueeze(-1).to(x.dtype)


class PerceiverV11Block(nn.Module):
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
            self.ffn = FrameGatedMoEFFNV11(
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
    """Continuous Leaky 6F (0.0) + 5M (-1.2) + 5S (-2.5) Multi-Timescale Recurrent Memory ([B, 16, D])."""

    def __init__(
        self,
        d_model: int,
        n_latents: int = 16,
        n_fast: int = 6,
        n_mid: int = 5,
        mid_bias: float = -1.2,
        slow_bias: float = -2.5,
    ):
        super().__init__()
        assert n_fast + n_mid < n_latents, f"Expected n_fast+n_mid < n_latents ({n_fast}+{n_mid} vs {n_latents})"
        self.d_model = d_model
        self.n_latents = n_latents
        self.n_fast = n_fast
        self.n_mid = n_mid
        self.n_slow = n_latents - n_fast - n_mid
        self.ih = nn.Linear(d_model, 3 * d_model, bias=True)
        self.hh = nn.Linear(d_model, 3 * d_model, bias=True)
        self.slot_u_bias = nn.Parameter(torch.zeros(1, n_latents, d_model))
        with torch.no_grad():
            self.ih.bias[d_model : 2 * d_model].zero_()
            self.hh.bias[d_model : 2 * d_model].zero_()
            self.slot_u_bias[:, :n_fast, :].zero_()
            self.slot_u_bias[:, n_fast : n_fast + n_mid, :].fill_(mid_bias)
            self.slot_u_bias[:, n_fast + n_mid :, :].fill_(slow_bias)

    def forward(self, x: torch.Tensor, h: torch.Tensor) -> torch.Tensor:
        gi = self.ih(x)
        gh = self.hh(h)
        i_r, i_u, i_n = gi.chunk(3, dim=-1)
        h_r, h_u, h_n = gh.chunk(3, dim=-1)
        r = torch.sigmoid(i_r + h_r)
        u = torch.sigmoid(i_u + h_u + self.slot_u_bias.to(x.dtype))
        n = torch.tanh(i_n + r * h_n)
        return (1.0 - u) * h + u * n


class HLGaussValueHead(nn.Module):
    """HL-Gauss Categorical Distributional Value Head (Farebrother et al., ICML 2024).

    75 bins over [-16.0, +20.0], sigma = 0.75 * bin_width, LayerNorm + orthogonal(0.10) final init.
    """

    def __init__(
        self,
        in_dim: int,
        hidden_dim: int | None = None,
        n_bins: int = 75,
        v_min: float = -16.0,
        v_max: float = 20.0,
        sigma_ratio: float = 0.75,
        final_orth_gain: float = 0.10,
    ):
        super().__init__()
        self.in_dim = int(in_dim)
        self.hidden_dim = int(hidden_dim if hidden_dim is not None else max(64, in_dim // 2))
        self.n_bins = int(n_bins)
        self.v_min = float(v_min)
        self.v_max = float(v_max)
        self.bin_width = (self.v_max - self.v_min) / float(self.n_bins)
        self.sigma = float(sigma_ratio) * self.bin_width

        edges = torch.linspace(self.v_min, self.v_max, self.n_bins + 1, dtype=torch.float32)
        centers = 0.5 * (edges[:-1] + edges[1:])
        self.register_buffer("edges", edges)
        self.register_buffer("centers", centers)

        self.net = nn.Sequential(
            nn.Linear(self.in_dim, self.hidden_dim),
            nn.LayerNorm(self.hidden_dim),
            nn.SiLU(),
            nn.Linear(self.hidden_dim, self.n_bins),
        )
        if final_orth_gain > 0.0:
            nn.init.orthogonal_(self.net[-1].weight, gain=final_orth_gain)
        else:
            nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, h: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        logits = self.net(h).float()
        probs = F.softmax(logits, dim=-1)
        val = (probs * self.centers.float()).sum(dim=-1)
        return val, logits

    def target_probs(self, target: torch.Tensor) -> torch.Tensor:
        y = torch.clamp(target.float(), self.v_min, self.v_max).unsqueeze(-1)
        denom = math.sqrt(2.0) * self.sigma
        cdf_evals = torch.special.erf((self.edges.float() - y) / denom)
        z = (cdf_evals[..., -1:] - cdf_evals[..., :1]).clamp(min=1e-8)
        probs = (cdf_evals[..., 1:] - cdf_evals[..., :-1]) / z
        return probs.clamp(min=0.0)

    def _per_elem_loss(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        probs = self.target_probs(target)
        log_p = F.log_softmax(logits.float(), dim=-1)
        return -(probs * log_p).sum(dim=-1)

    def loss(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        return self._per_elem_loss(logits, target).mean()

    def loss_masked(
        self,
        logits: torch.Tensor,
        target: torch.Tensor,
        mask: torch.Tensor,
        denom_override: torch.Tensor | None = None,
    ) -> torch.Tensor:
        per = self._per_elem_loss(logits, target)
        m = mask.float()
        denom = denom_override.clamp(min=1.0) if denom_override is not None else m.sum().clamp(min=1.0)
        return (per * m).sum() / denom


class AsymmetricHLGaussCritic(nn.Module):
    """V11 Asymmetric Privileged Critic + Observable 2-Head Distilled Value Ensemble with Osband Priors.

    - `V_priv`: HL-Gauss-75 (`[-16, +20]`, `sigma_ratio=0.75`, `orth(0.10)`) reading
      `cat([ln_glob(h_glob_out), ln_fast(mem_fast_mean), ln_slow(mem_slow_mean), ln_priv(priv_enc(priv_obs))])`.
    - `V_obs_1`, `V_obs_2`: 2 independent observable-only 2-layer MLPs + frozen Osband Priors
      (`gain=1.5, scale=1.5`) reading ONLY normalized observable streams for calibrated OOD LCB reranking.
    """

    def __init__(
        self,
        d_model: int,
        priv_dim: int = PRIV_DIM,
        n_bins: int = 75,
        v_min: float = -16.0,
        v_max: float = 20.0,
        sigma_ratio: float = 0.75,
        final_orth_gain: float = 0.10,
    ):
        super().__init__()
        self.d_model = d_model
        self.priv_dim = priv_dim
        half_d = d_model // 2
        obs_in_dim = 3 * d_model
        priv_in_dim = obs_in_dim + half_d

        self.ln_glob = nn.LayerNorm(d_model)
        self.ln_fast = nn.LayerNorm(d_model)
        self.ln_slow = nn.LayerNorm(d_model)
        self.ln_priv = nn.LayerNorm(half_d)

        self.priv_enc = nn.Sequential(
            nn.Linear(priv_dim, half_d),
            nn.SiLU(),
            nn.Linear(half_d, half_d),
            nn.SiLU(),
        )
        self.v_priv = HLGaussValueHead(
            in_dim=priv_in_dim,
            hidden_dim=priv_in_dim // 2,
            n_bins=n_bins,
            v_min=v_min,
            v_max=v_max,
            sigma_ratio=sigma_ratio,
            final_orth_gain=final_orth_gain,
        )
        self.v_obs_1 = nn.Sequential(
            nn.Linear(obs_in_dim, half_d),
            nn.LayerNorm(half_d),
            nn.SiLU(),
            nn.Linear(half_d, 1),
        )
        nn.init.orthogonal_(self.v_obs_1[-1].weight, gain=final_orth_gain)
        nn.init.zeros_(self.v_obs_1[-1].bias)
        self.v_obs_2 = nn.Sequential(
            nn.Linear(obs_in_dim, half_d),
            nn.LayerNorm(half_d),
            nn.SiLU(),
            nn.Linear(half_d, 1),
        )
        nn.init.orthogonal_(self.v_obs_2[-1].weight, gain=final_orth_gain)
        nn.init.zeros_(self.v_obs_2[-1].bias)
        self.prior_scale = 1.5
        self.v_obs_prior_1 = _make_small_orth_mlp(obs_in_dim, max(16, half_d // 2), 1, gain=1.5)
        self.v_obs_prior_2 = _make_small_orth_mlp(obs_in_dim, max(16, half_d // 2), 1, gain=1.5)
        for p in self.v_obs_prior_1.parameters():
            p.requires_grad_(False)
        for p in self.v_obs_prior_2.parameters():
            p.requires_grad_(False)

    def _norm_obs_feat(
        self,
        h_glob_out: torch.Tensor,
        mem_fast_mean: torch.Tensor,
        mem_slow_mean: torch.Tensor,
    ) -> torch.Tensor:
        return torch.cat(
            [self.ln_glob(h_glob_out), self.ln_fast(mem_fast_mean), self.ln_slow(mem_slow_mean)],
            dim=-1,
        )

    def predict_v_obs(
        self,
        h_glob_out: torch.Tensor,
        mem_fast_mean: torch.Tensor,
        mem_slow_mean: torch.Tensor,
        detach_feat: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        obs_feat = self._norm_obs_feat(h_glob_out, mem_fast_mean, mem_slow_mean)
        if detach_feat:
            obs_feat = obs_feat.detach()
        with torch.no_grad():
            p1 = self.v_obs_prior_1(obs_feat).float().squeeze(-1)
            p2 = self.v_obs_prior_2(obs_feat).float().squeeze(-1)
        v1 = self.v_obs_1(obs_feat).float().squeeze(-1) + self.prior_scale * p1
        v2 = self.v_obs_2(obs_feat).float().squeeze(-1) + self.prior_scale * p2
        return v1, v2

    def predict_v_priv(
        self,
        h_glob_out: torch.Tensor,
        mem_fast_mean: torch.Tensor,
        mem_slow_mean: torch.Tensor,
        priv_obs: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        obs_feat = self._norm_obs_feat(h_glob_out, mem_fast_mean, mem_slow_mean)
        h_priv = self.ln_priv(self.priv_enc(priv_obs.to(h_glob_out.dtype)))
        feat = torch.cat([obs_feat, h_priv], dim=-1)
        return self.v_priv(feat)

    def forward(
        self,
        h_glob_out: torch.Tensor,
        mem_fast_mean: torch.Tensor,
        mem_slow_mean: torch.Tensor,
        priv_obs: torch.Tensor,
        detach_v_obs: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        v_priv_val, v_priv_logits = self.predict_v_priv(h_glob_out, mem_fast_mean, mem_slow_mean, priv_obs)
        v_obs_1, v_obs_2 = self.predict_v_obs(h_glob_out, mem_fast_mean, mem_slow_mean, detach_feat=detach_v_obs)
        return v_priv_val, v_priv_logits, v_obs_1, v_obs_2

    def loss(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        return self.v_priv.loss(logits, target)

    def loss_masked(
        self,
        logits: torch.Tensor,
        target: torch.Tensor,
        mask: torch.Tensor,
        denom_override: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return self.v_priv.loss_masked(logits, target, mask, denom_override=denom_override)


class CommanderV11Policy(nn.Module):
    """V11 Unified Adaptive Commander + APC Critic + Multi-Tier Aux + DraftSkillHeadV11."""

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
        td_hidden: int = 192,
        draft_k_latents: int = 32,
        draft_n_isab_layers: int = 2,
        n_slots: int = N_SLOTS,
        n_entities: int = N_ENTITIES,
        n_events: int = N_EVENTS,
        dir_dims: int = DIR_GEOM_DIMS,
        priv_dim: int = PRIV_DIM,
        default_H: int = H_PAD,
        default_W: int = W_PAD,
    ):
        super().__init__()
        assert n_latents == 16, "V11 mandates n_latents=16 (6F + 5M + 5S; L = 1+8+8+16 = 33)"
        assert d_model % n_heads == 0
        self.d_model = d_model
        self.n_heads = n_heads
        self.stem_ch = stem_ch
        self.n_grid_sa = n_grid_sa
        self.n_latents = n_latents
        self.n_layers = n_layers
        self.n_routed = n_routed
        self.td_hidden = int(td_hidden)
        self.n_slots = n_slots
        self.n_entities = n_entities
        self.n_events = n_events
        self.dir_dims = dir_dims
        self.priv_dim = priv_dim
        self.default_H = default_H
        self.default_W = default_W

        # 1. Masked Spatial Stem (GRID_CH=38 -> stem_ch -> d_model) + 2L Route-DAG GridSelfAttn
        self.stem_in = nn.Conv2d(GRID_CH, stem_ch, 3, padding=1, bias=False)
        self.stem_in_norm = MaskedRMSNorm2d(stem_ch)
        self.stem_blocks = nn.ModuleList([LeanMaskedResBlock2d(stem_ch) for _ in range(4)])
        self.stem_proj = nn.Conv2d(stem_ch, d_model, 1, bias=True)
        self.tile_pos_mlp = nn.Linear(4, d_model)
        self.register_buffer("default_coords", make_2d_coords(default_H, default_W, torch.device("cpu"), torch.float32))
        self.grid_sa_blocks = nn.ModuleList([GridSelfAttnBlockV11(d_model, n_heads) for _ in range(n_grid_sa)])

        self.register_buffer(
            "pair_bias_table",
            torch.zeros((1, default_H * default_W, default_H * default_W, PAIR_BIAS_CH), dtype=torch.float16),
            persistent=False,
        )

        # 2. V11 Token Encoders (GLOBAL_DIM=27, SQUAD_DIM=59, ENTITY_DIM=18, EVENT_DIM=15) + squad_tiles binding
        self.global_enc = nn.Sequential(nn.Linear(GLOBAL_DIM, d_model), nn.LayerNorm(d_model), nn.SiLU(), nn.Linear(d_model, d_model))
        self.squad_enc = nn.Sequential(nn.Linear(SQUAD_DIM, d_model), nn.LayerNorm(d_model), nn.SiLU(), nn.Linear(d_model, d_model))
        self.squad_pos_proj = nn.Linear(d_model, d_model)
        self.squad_grid_gate = nn.Parameter(torch.full((1, 1, d_model), -2.0))
        self.entity_enc = nn.Sequential(nn.Linear(ENTITY_DIM, d_model), nn.LayerNorm(d_model), nn.SiLU(), nn.Linear(d_model, d_model))
        self.event_enc = nn.Sequential(nn.Linear(EVENT_DIM, d_model), nn.LayerNorm(d_model), nn.SiLU(), nn.Linear(d_model, d_model))
        self.latents = nn.Parameter(torch.randn(1, n_latents, d_model) * 0.02)

        # 3. 6L Perceiver (2 Dense SwiGLU + 4 Frame-Gated Aux-Loss-Free MoE)
        self.blocks = nn.ModuleList([
            PerceiverV11Block(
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

        # 4. Continuous Leaky 6F (0.0) + 5M (-1.2) + 5S (-2.5) Multi-Timescale Recurrent Memory ([B, 16, D])
        self.mem_gru = MultiTimescaleGRUCell(
            d_model, n_latents=n_latents, n_fast=6, n_mid=5, mid_bias=-1.2, slow_bias=-2.5
        )
        self.mem_norm = nn.LayerNorm(d_model)
        self.mem_sa = ExportSafeMHA(d_model, n_heads)
        self.mem_to_glob = nn.Sequential(nn.Linear(d_model, d_model), nn.SiLU(), nn.Linear(d_model, d_model))
        self.mem_glob_gate = nn.Parameter(torch.full((1, d_model), 0.10))
        self.mem_squad_attn = ExportSafeMHA(d_model, n_heads)
        self.mem_squad_gate = nn.Parameter(torch.full((1, 1, d_model), 0.10))

        # 5. Combat Actor Heads (exported to mobile ONNX, kept FP32!)
        self.risk_head = nn.Sequential(nn.Linear(d_model, d_model // 2), nn.SiLU(), nn.Linear(d_model // 2, 2))
        self.action_head = nn.Sequential(nn.Linear(d_model + 2, d_model // 2), nn.SiLU(), nn.Linear(d_model // 2, 5))
        self.type_emb = nn.Embedding(4, d_model)
        self.slot_q = nn.Linear(d_model, d_model)
        self.slot_k = nn.Linear(d_model, d_model)

        self.tile_q = nn.Linear(d_model, d_model)
        self.tile_k = nn.Linear(d_model, d_model)
        self.td_gr_proj = nn.Linear(d_model, self.td_hidden)
        self.td_geom_proj = nn.Linear(dir_dims, self.td_hidden)
        self.td_sq_gate = nn.Linear(d_model, self.td_hidden)
        self.td_dir_emb = nn.Parameter(torch.randn(1, 1, 4, self.td_hidden) * 0.02)
        self.td_out = nn.Linear(self.td_hidden, 1)
        self.td_geom_skip = nn.Linear(dir_dims, 1, bias=False)

        # 6. Training-Only Asymmetric Privileged Critic + Observable 2-Head Distilled Value
        self.value_head = AsymmetricHLGaussCritic(
            d_model=d_model,
            priv_dim=priv_dim,
            n_bins=75,
            v_min=-16.0,
            v_max=20.0,
            sigma_ratio=0.75,
            final_orth_gain=0.10,
        )

        # 7. Multi-Tier Zero-Annotation Training-Only Aux Heads (all orth(0.01) + zero bias, 0.0 ms ONNX!)
        self.future_wave_head = _make_small_orth_mlp(d_model, d_model // 2, 6, gain=0.01)
        self.aux_fast_head = _make_small_orth_mlp(d_model, d_model // 2, 2, gain=0.01)
        self.aux_slow_head = _make_small_orth_mlp(d_model, d_model // 2, 3, gain=0.01)
        self.tile_aux_head = _make_small_orth_mlp(d_model, d_model // 2, 2, gain=0.01)
        self.op_aux_head = _make_small_orth_mlp(d_model, d_model // 2, 3, gain=0.01)

        # 8. V11 Joint Operator + Skill Squad Drafter (Full: 2L ISAB-32, Mini: 1L ISAB-16)
        self.draft_head = DraftSkillHeadV11(
            d_model=d_model,
            n_heads=n_heads,
            k_latents=draft_k_latents,
            n_isab_layers=draft_n_isab_layers,
            op_static_dim=OP_STATIC_DIM,
            draft_perf_dim=DRAFT_PERF_DIM,
            skill_feat_dim=SKILL_FEAT_DIM,
            stage_preview_dim=STAGE_PREVIEW_DIM,
            max_skills=MAX_SKILLS,
        )

        self._init_weights()
        self._compiled_backbone_noaux = None
        self._compiled_eval_chunk = None
        self._compiled_anchor_chunk = None

    def _init_weights(self):
        nn.init.orthogonal_(self.action_head[-1].weight, gain=0.05)
        nn.init.orthogonal_(self.squad_pos_proj.weight, gain=0.10)
        nn.init.zeros_(self.squad_pos_proj.bias)
        with torch.no_grad():
            self.action_head[-1].bias.copy_(torch.tensor([0.2, 0.5, 0.5, -0.5, -1.2]))
            # dim8 (skillRangePathCov): +0.3; dim9 (failHeatmapCov): strictly 0.0 so Try-2 is learned via gated td_delta;
            # dim10 (exactAirPathCov): +0.3; dim11 (chokeCov): +0.3
            base_skip = [1.0, 0.8, 0.8, 0.1, 0.0, 0.7, 0.9, -1.5, 0.3, 0.0, 0.3, 0.3]
            if self.dir_dims > len(base_skip):
                base_skip = base_skip + [0.0] * (self.dir_dims - len(base_skip))
            self.td_geom_skip.weight.copy_(torch.tensor([base_skip[: self.dir_dims]]))
        nn.init.orthogonal_(self.td_out.weight, gain=0.05)
        nn.init.zeros_(self.td_out.bias)
        for gsa in self.grid_sa_blocks:
            nn.init.normal_(gsa.pair_bias_proj.weight, mean=0.0, std=0.05)

    def set_pair_bias_table(self, table: torch.Tensor):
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
        for m in self.modules():
            if isinstance(m, (ExportSafeMHA, FrameGatedMoEFFNV11)):
                m.mobile_export = enabled

    def init_memory(self, batch_size: int, device: torch.device, dtype: torch.dtype = torch.float32) -> torch.Tensor:
        return torch.zeros((batch_size, self.n_latents, self.d_model), device=device, dtype=dtype)

    def compile_for_training(self, mode: str = "default"):
        if hasattr(torch, "compile"):
            self._compiled_backbone_noaux = torch.compile(self._backbone_tensors_noaux, dynamic=True, mode=mode)
            self._compiled_eval_chunk = torch.compile(self._eval_chunk_core, dynamic=True, mode=mode)

    def compile_anchor(self, mode: str = "default"):
        if hasattr(torch, "compile"):
            self._compiled_anchor_chunk = torch.compile(self._anchor_chunk_core, dynamic=True, mode=mode)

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
        return self.pair_bias_table.index_select(0, idx)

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
        squad_tiles: torch.Tensor | None = None,
        stage_idx: torch.Tensor | None = None,
        pair_bias: torch.Tensor | None = None,
        run_aux: bool = False,
    ):
        B = grid.shape[0]
        h_grid, grid_valid, tpos = self.encode_grid_only(grid, stage_idx=stage_idx, pair_bias=pair_bias)
        T = tpos.shape[1]

        h_glob = self.global_enc(glob).unsqueeze(1)
        h_squad = self.squad_enc(squad)
        if squad_tiles is not None:
            deployed_mask = (squad[:, :, OP_STATIC_DIM + 1] > 0.5).to(h_squad.dtype).unsqueeze(-1)
            sq_idx = squad_tiles.long().clamp(0, T - 1)
            tpos_sq = tpos.squeeze(0).index_select(0, sq_idx.reshape(-1)).view(B, self.n_slots, self.d_model)
            h_squad = h_squad + self.squad_pos_proj(tpos_sq) * deployed_mask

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
        h_glob_out = core[:, 0]
        h_squad_out = core[:, 1 : 1 + self.n_slots]
        h_ent_out = core[:, 1 + self.n_slots : 1 + self.n_slots + self.n_entities]
        h_lat_out = core[:, 1 + self.n_slots + self.n_entities :]
        fw_logits = self.future_wave_head(h_glob_out).float() if run_aux else None
        return (
            h_glob_out,
            h_squad_out,
            h_grid,
            h_ent_out,
            h_lat_out,
            grid_valid,
            core_valid,
            fw_logits,
            moe_counts,
        )

    def _backbone_tensors_noaux(
        self,
        grid: torch.Tensor,
        squad: torch.Tensor,
        glob: torch.Tensor,
        entities: torch.Tensor,
        entity_tiles: torch.Tensor,
        events: torch.Tensor,
        event_tiles: torch.Tensor,
        squad_tiles: torch.Tensor | None = None,
        stage_idx: torch.Tensor | None = None,
    ):
        h_glob, h_squad, h_grid, h_ent, h_lat, grid_valid, core_valid, _, moe_counts = self._backbone_tensors(
            grid, squad, glob, entities, entity_tiles, events, event_tiles,
            squad_tiles=squad_tiles, stage_idx=stage_idx, pair_bias=None, run_aux=False,
        )
        return h_glob, h_squad, h_grid, h_ent, h_lat, grid_valid, core_valid, moe_counts

    def _post_memory_grid_and_squad(
        self,
        h_glob_m: torch.Tensor,
        h_squad_m: torch.Tensor,
        h_grid: torch.Tensor,
        h_ent: torch.Tensor,
        mem_n: torch.Tensor,
        grid_valid: torch.Tensor,
        core_valid: torch.Tensor,
        squad: torch.Tensor,
        squad_tiles: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Post-memory `grid_back_attn` (KV length=33) + `squad_tiles` tile->op binding."""
        kv = torch.cat([h_glob_m.unsqueeze(1), h_squad_m, h_ent, mem_n], dim=1)
        gb_out = self.grid_back_attn(self.gb_norm_q(h_grid), self.gb_norm_kv(kv), core_valid)
        h_grid_out = self.grid_out_norm(h_grid + gb_out) * grid_valid.unsqueeze(-1)
        if squad_tiles is not None:
            B, T, D = h_grid_out.shape
            sq_idx = squad_tiles.long().clamp(0, T - 1)
            h_grid_sq = h_grid_out.gather(1, sq_idx.unsqueeze(-1).expand(B, self.n_slots, D))
            deployed_mask = (squad[:, :, OP_STATIC_DIM + 1] > 0.5).to(h_squad_m.dtype).unsqueeze(-1)
            h_squad_m = h_squad_m + torch.sigmoid(self.squad_grid_gate).to(h_squad_m.dtype) * h_grid_sq * deployed_mask
        return h_grid_out, h_squad_m

    def _apply_memory_proj(
        self,
        h_glob: torch.Tensor,
        h_squad: torch.Tensor,
        mem_fp32: torch.Tensor,
    ):
        """Non-recurrent memory projections (returns post-memory h_glob, h_squad, and mem_n [B, 16, D])."""
        mem_n = self.mem_norm(mem_fp32).to(h_glob.dtype)
        mem_n = mem_n + self.mem_sa(mem_n, mem_n, None)
        h_glob = h_glob + torch.tanh(self.mem_glob_gate).to(h_glob.dtype) * self.mem_to_glob(mem_n.mean(dim=1))
        sq_mem = self.mem_squad_attn(h_squad, mem_n, None)
        h_squad = h_squad + torch.tanh(self.mem_squad_gate).to(h_squad.dtype) * sq_mem
        return h_glob, h_squad, mem_n

    def _apply_memory_step(
        self,
        h_glob: torch.Tensor,
        h_squad: torch.Tensor,
        h_lat: torch.Tensor,
        h_mem: torch.Tensor,
    ):
        with torch.amp.autocast(device_type=h_lat.device.type, enabled=False):
            next_mem = self.mem_gru(h_lat.float(), h_mem.float())
        h_glob, h_squad, mem_n = self._apply_memory_proj(h_glob, h_squad, next_mem)
        return h_glob, h_squad, next_mem, mem_n

    def _actor_heads_tensors(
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
        temperature: float = 1.0,
    ):
        B, T, _ = h_grid.shape
        device = h_glob.device
        b_idx = torch.arange(B, device=device)

        risk_logits = self.risk_head(h_glob).float()
        risk_probs = torch.sigmoid(risk_logits)

        mask_act5 = torch.cat([torch.ones((B, 1), device=device, dtype=mask_type.dtype), mask_type], dim=-1)
        act5_logits = masked_logits(
            self.action_head(torch.cat([h_glob, risk_probs.detach().to(h_glob.dtype)], dim=-1)),
            mask_act5,
        )
        inv_t = 1.0 / max(1e-4, float(temperature))
        if actions is None:
            if deterministic:
                a_act5 = act5_logits.argmax(dim=-1)
            else:
                samp_a5 = torch.where(act5_logits > -5e3, act5_logits * inv_t, act5_logits)
                a_act5 = Categorical(logits=samp_a5).sample()
        else:
            a_act5 = actions[:, 0]
        a_type = (a_act5 - 1).clamp(min=0)

        q_slot = self.slot_q(h_glob + self.type_emb(a_type))
        slot_raw = torch.einsum("bd,bsd->bs", q_slot, self.slot_k(h_squad)) / math.sqrt(self.d_model)
        slot_logits = masked_logits(slot_raw, mask_slot_all[b_idx, a_type])
        if actions is None:
            if deterministic:
                a_slot = slot_logits.argmax(dim=-1)
            else:
                samp_sl = torch.where(slot_logits > -5e3, slot_logits * inv_t, slot_logits)
                a_slot = Categorical(logits=samp_sl).sample()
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
        gr_p = self.td_gr_proj(h_grid).view(B, T, 1, self.td_hidden)
        geom_p = self.td_geom_proj(slot_dir_geom)
        sq_gate = self.td_sq_gate(chosen_squad).view(B, 1, 1, self.td_hidden)
        h_td = F.silu(gr_p + self.td_dir_emb.to(h_glob.dtype) + geom_p * torch.sigmoid(sq_gate))
        td_delta = self.td_out(h_td).squeeze(-1)
        td_raw = (tile_base.unsqueeze(-1) + td_delta + self.td_geom_skip(slot_dir_geom).squeeze(-1)).reshape(B, T * 4)

        mask_td = mask_tile_all[b_idx, a_slot].unsqueeze(-1).expand(B, T, 4).reshape(B, T * 4)
        td_logits = masked_logits(td_raw, mask_td)
        if actions is None:
            if deterministic:
                a_td = td_logits.argmax(dim=-1)
            else:
                samp_td = torch.where(td_logits > -5e3, td_logits * inv_t, td_logits)
                a_td = Categorical(logits=samp_td).sample()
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
            log_prob, entropy, risk_logits,
            lp_act5, lp_slot, lp_td, act5_logits, slot_logits, td_logits,
        )

    def act_step(
        self,
        obs: dict,
        h_mem: torch.Tensor | None = None,
        deterministic: bool = False,
        temperature: float = 1.0,
        return_v_obs: bool = False,
    ):
        """Fast rollout / inference step (`run_aux=False` -> NEVER invokes any aux head!).

        When `obs` contains `priv_obs`, returns `v_priv` for GAE; otherwise falls back to `v_obs` mean.
        If `return_v_obs=True`, returns `(act, logp, val, next_mem, v_obs_mean, v_obs_std)`.
        """
        B = obs["grid"].shape[0]
        if h_mem is None:
            h_mem = self.init_memory(B, obs["grid"].device)
        stage_idx = obs.get("stage_idx")
        squad_tiles = obs.get("squad_tiles")
        fn = self._compiled_backbone_noaux if self._compiled_backbone_noaux is not None else self._backbone_tensors_noaux
        h_glob, h_squad, h_grid, h_ent, h_lat, grid_valid, core_valid, _ = fn(
            obs["grid"], obs["squad"], obs["global"],
            obs["entities"], obs["entity_tiles"], obs["events"], obs["event_tiles"],
            squad_tiles, stage_idx,
        )
        h_glob, h_squad, next_mem, mem_n = self._apply_memory_step(h_glob, h_squad, h_lat, h_mem)
        h_grid_out, h_squad_out = self._post_memory_grid_and_squad(
            h_glob, h_squad, h_grid, h_ent, mem_n, grid_valid, core_valid, obs["squad"], squad_tiles
        )
        act, logp, _, _, _, _, _, _, _, _ = self._actor_heads_tensors(
            h_glob, h_squad_out, h_grid_out,
            obs["mask_type"], obs["mask_slot"], obs["mask_tile"], obs["dir_bias"],
            actions=None, deterministic=deterministic, temperature=temperature,
        )

        nf = self.mem_gru.n_fast
        mem_fast_mean = mem_n[:, :nf].mean(dim=1)
        mem_slow_mean = mem_n[:, nf:].mean(dim=1)

        priv_obs = obs.get("priv_obs")
        if priv_obs is not None:
            val, _ = self.value_head.predict_v_priv(h_glob, mem_fast_mean, mem_slow_mean, priv_obs)
        else:
            v1, v2 = self.value_head.predict_v_obs(h_glob, mem_fast_mean, mem_slow_mean, detach_feat=True)
            val = 0.5 * (v1 + v2)

        if return_v_obs:
            v1, v2 = self.value_head.predict_v_obs(h_glob, mem_fast_mean, mem_slow_mean, detach_feat=True)
            v_mean = 0.5 * (v1 + v2)
            v_std = 0.5 * (v1 - v2).abs()
            return act, logp, val, next_mem, v_mean, v_std
        return act, logp, val, next_mem

    @torch.no_grad()
    def predict_v_obs_lcb(
        self,
        obs: dict,
        h_mem: torch.Tensor | None = None,
        beta: float = 1.0,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Observable-only Lower Confidence Bound (`mean, std, lcb = mean - beta * std`) for reranking.

        STRICTLY zero dependency on `priv_obs` and zero invocation of aux heads!
        """
        B = obs["grid"].shape[0]
        if h_mem is None:
            h_mem = self.init_memory(B, obs["grid"].device)
        stage_idx = obs.get("stage_idx")
        squad_tiles = obs.get("squad_tiles")
        fn = self._compiled_backbone_noaux if self._compiled_backbone_noaux is not None else self._backbone_tensors_noaux
        h_glob, h_squad, _, _, h_lat, _, _, _ = fn(
            obs["grid"], obs["squad"], obs["global"],
            obs["entities"], obs["entity_tiles"], obs["events"], obs["event_tiles"],
            squad_tiles, stage_idx,
        )
        h_glob, _, _, mem_n = self._apply_memory_step(h_glob, h_squad, h_lat, h_mem)
        nf = self.mem_gru.n_fast
        v1, v2 = self.value_head.predict_v_obs(
            h_glob, mem_n[:, :nf].mean(dim=1), mem_n[:, nf:].mean(dim=1), detach_feat=True
        )
        mean = 0.5 * (v1 + v2)
        std = 0.5 * (v1 - v2).abs()
        lcb = mean - float(beta) * std
        return mean, std, lcb

    def _eval_chunk_core(
        self,
        grid_seq: torch.Tensor,
        squad_seq: torch.Tensor,
        glob_seq: torch.Tensor,
        ent_seq: torch.Tensor,
        et_seq: torch.Tensor,
        ev_seq: torch.Tensor,
        evt_seq: torch.Tensor,
        sqt_seq: torch.Tensor | None,
        mt_seq: torch.Tensor,
        ms_seq: torch.Tensor,
        ml_seq: torch.Tensor,
        db_seq: torch.Tensor,
        priv_seq: torch.Tensor,
        stage_idx_seq: torch.Tensor | None,
        act_seq: torch.Tensor,
        done_seq: torch.Tensor,
        h_init: torch.Tensor,
    ):
        C, Bc = act_seq.shape[0], act_seq.shape[1]
        CB = C * Bc
        H, W = grid_seq.shape[-2], grid_seq.shape[-1]
        T_tiles = H * W

        si_flat = stage_idx_seq.reshape(CB) if stage_idx_seq is not None else None
        sqt_flat = sqt_seq.reshape(CB, self.n_slots) if sqt_seq is not None else None
        squad_flat = squad_seq.reshape(CB, self.n_slots, SQUAD_DIM)
        h_glob_f, h_squad_f, h_grid_f, h_ent_f, h_lat_f, grid_valid_f, core_valid_f, fw_logits_f, moe_counts = self._backbone_tensors(
            grid_seq.reshape(CB, GRID_CH, H, W),
            squad_flat,
            glob_seq.reshape(CB, GLOBAL_DIM),
            ent_seq.reshape(CB, self.n_entities, ENTITY_DIM),
            et_seq.reshape(CB, self.n_entities),
            ev_seq.reshape(CB, self.n_events, EVENT_DIM),
            evt_seq.reshape(CB, self.n_events),
            squad_tiles=sqt_flat,
            stage_idx=si_flat,
            pair_bias=None,
            run_aux=True,
        )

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

        h_glob_f, h_squad_f, mem_n = self._apply_memory_proj(h_glob_f, h_squad_f, all_mem)
        h_grid_out, h_squad_out = self._post_memory_grid_and_squad(
            h_glob_f, h_squad_f, h_grid_f, h_ent_f, mem_n, grid_valid_f, core_valid_f, squad_flat, sqt_flat
        )

        nf = self.mem_gru.n_fast
        mem_fast_mean = mem_n[:, :nf].mean(dim=1)
        mem_slow_mean = mem_n[:, nf:].mean(dim=1)

        v_priv_val, v_priv_logits, v_obs_1, v_obs_2 = self.value_head(
            h_glob_f, mem_fast_mean, mem_slow_mean, priv_seq.reshape(CB, self.priv_dim), detach_v_obs=True
        )

        aux_fast_logits = self.aux_fast_head(mem_fast_mean).float()
        aux_slow_logits = self.aux_slow_head(mem_slow_mean).float()
        tile_aux_logits = self.tile_aux_head(h_grid_out).float()
        op_aux_logits = self.op_aux_head(h_squad_out).float()

        _, logp, ent, risk_logits, lp_a5, lp_sl, lp_td, a5_l, sl_l, td_l = self._actor_heads_tensors(
            h_glob_f, h_squad_out, h_grid_out,
            mt_seq.reshape(CB, 4),
            ms_seq.reshape(CB, 4, self.n_slots),
            ml_seq.reshape(CB, self.n_slots, T_tiles),
            db_seq.reshape(CB, *db_seq.shape[2:]),
            actions=act_seq.reshape(CB, 4),
            deterministic=False,
        )
        return (
            logp.view(C, Bc),
            ent.view(C, Bc),
            v_priv_val.view(C, Bc),
            v_priv_logits.view(C, Bc, -1),
            v_obs_1.view(C, Bc),
            v_obs_2.view(C, Bc),
            risk_logits.view(C, Bc, 2),
            fw_logits_f.view(C, Bc, 6),
            aux_fast_logits.view(C, Bc, 2),
            aux_slow_logits.view(C, Bc, 3),
            tile_aux_logits.view(C, Bc, T_tiles, 2),
            op_aux_logits.view(C, Bc, self.n_slots, 3),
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
        sqt_seq: torch.Tensor | None,
        mt_seq: torch.Tensor,
        ms_seq: torch.Tensor,
        ml_seq: torch.Tensor,
        db_seq: torch.Tensor,
        stage_idx_seq: torch.Tensor | None,
        act_seq: torch.Tensor,
        done_seq: torch.Tensor,
        h_init: torch.Tensor,
    ):
        """Lightweight anchor pass (`run_aux=False`, skips critic & all aux heads)."""
        C, Bc = act_seq.shape[0], act_seq.shape[1]
        CB = C * Bc
        H, W = grid_seq.shape[-2], grid_seq.shape[-1]
        si_flat = stage_idx_seq.reshape(CB) if stage_idx_seq is not None else None
        sqt_flat = sqt_seq.reshape(CB, self.n_slots) if sqt_seq is not None else None
        squad_flat = squad_seq.reshape(CB, self.n_slots, SQUAD_DIM)
        h_glob_f, h_squad_f, h_grid_f, h_ent_f, h_lat_f, grid_valid_f, core_valid_f, _, _ = self._backbone_tensors(
            grid_seq.reshape(CB, GRID_CH, H, W),
            squad_flat,
            glob_seq.reshape(CB, GLOBAL_DIM),
            ent_seq.reshape(CB, self.n_entities, ENTITY_DIM),
            et_seq.reshape(CB, self.n_entities),
            ev_seq.reshape(CB, self.n_events, EVENT_DIM),
            evt_seq.reshape(CB, self.n_events),
            squad_tiles=sqt_flat,
            stage_idx=si_flat,
            pair_bias=None,
            run_aux=False,
        )
        L, D = self.n_latents, self.d_model
        h_lat_s = h_lat_f.view(C, Bc, L, D)
        h = h_init.float()
        mem_list = []
        with torch.amp.autocast(device_type=h_lat_f.device.type, enabled=False):
            for t in range(C):
                h_next = self.mem_gru(h_lat_s[t].float(), h)
                mem_list.append(h_next)
                h = h_next * (1.0 - done_seq[t].float()).view(Bc, 1, 1)
        all_mem = torch.stack(mem_list, dim=0).reshape(CB, L, D)
        h_glob_f, h_squad_f, mem_n = self._apply_memory_proj(h_glob_f, h_squad_f, all_mem)
        h_grid_out, h_squad_out = self._post_memory_grid_and_squad(
            h_glob_f, h_squad_f, h_grid_f, h_ent_f, mem_n, grid_valid_f, core_valid_f, squad_flat, sqt_flat
        )
        _, _, _, _, _, _, _, a5_l, sl_l, td_l = self._actor_heads_tensors(
            h_glob_f, h_squad_out, h_grid_out,
            mt_seq.reshape(CB, 4),
            ms_seq.reshape(CB, 4, self.n_slots),
            ml_seq.reshape(CB, self.n_slots, H * W),
            db_seq.reshape(CB, *db_seq.shape[2:]),
            actions=act_seq.reshape(CB, 4),
            deterministic=False,
        )
        return a5_l.view(C, Bc, 5), sl_l.view(C, Bc, self.n_slots), td_l.view(C, Bc, -1), h.detach()

    def eval_chunk(
        self,
        obs_seq: dict,
        act_seq: torch.Tensor,
        done_seq: torch.Tensor,
        h_init: torch.Tensor,
        return_h_pre: bool = False,
    ) -> dict[str, torch.Tensor]:
        """Evaluate a `[C, Bc]` chunk through backbone, GRU, post-mem grid_back, APC critic, aux, and actor heads."""
        C, Bc = act_seq.shape[0], act_seq.shape[1]
        priv_seq = obs_seq.get("priv_obs")
        if priv_seq is None:
            priv_seq = obs_seq["global"].new_zeros((C, Bc, self.priv_dim))
        fn = self._compiled_eval_chunk if self._compiled_eval_chunk is not None else self._eval_chunk_core
        res = fn(
            obs_seq["grid"], obs_seq["squad"], obs_seq["global"],
            obs_seq["entities"], obs_seq["entity_tiles"],
            obs_seq["events"], obs_seq["event_tiles"],
            obs_seq.get("squad_tiles"),
            obs_seq["mask_type"], obs_seq["mask_slot"], obs_seq["mask_tile"], obs_seq["dir_bias"],
            priv_seq,
            obs_seq.get("stage_idx"),
            act_seq, done_seq, h_init,
        )
        out = {
            "logp": res[0],
            "ent": res[1],
            "v_priv": res[2],
            "v_priv_logits": res[3],
            "v_obs_1": res[4],
            "v_obs_2": res[5],
            "risk_logits": res[6],
            "fw_logits": res[7],
            "aux_fast_logits": res[8],
            "aux_slow_logits": res[9],
            "tile_aux_logits": res[10],
            "op_aux_logits": res[11],
            "moe_counts": res[12],
            "lp_a5": res[13],
            "lp_sl": res[14],
            "lp_td": res[15],
            "a5_logits": res[16],
            "sl_logits": res[17],
            "td_logits": res[18],
            "h_next": res[19],
        }
        if return_h_pre:
            out["h_pre"] = res[20]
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
            obs_seq.get("squad_tiles"),
            obs_seq["mask_type"], obs_seq["mask_slot"], obs_seq["mask_tile"], obs_seq["dir_bias"],
            obs_seq.get("stage_idx"),
            act_seq, done_seq, h_init,
        )

    def draft_encode_with_skills(
        self,
        grid0: torch.Tensor,
        stage_preview: torch.Tensor,
        cand_feats: torch.Tensor,
        cand_valid: torch.Tensor,
        skill_feats: torch.Tensor,
        skill_mask: torch.Tensor,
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
        return self.draft_head.encode_context_with_skills(
            h_grid0=h_grid0,
            grid_valid=grid_valid,
            stage_preview=stage_preview,
            cand_feats=cand_feats,
            cand_valid=cand_valid,
            skill_feats=skill_feats,
            skill_mask=skill_mask,
            h_ev=h_ev,
            safe_ev_valid=safe_ev_valid,
            has_ev=has_ev,
        )


def build_v11_policy(preset: str = "full", **overrides) -> CommanderV11Policy:
    """Factory for `V11_MINI_CFG`, `V11_FULL_CFG` (~85M), or `V11_FULL_XL_CFG` (~101M) CommanderV11Policy."""
    if preset == "mini":
        cfg = dict(V11_MINI_CFG)
    elif preset == "full":
        cfg = dict(V11_FULL_CFG)
    elif preset == "full_xl":
        cfg = dict(V11_FULL_XL_CFG)
    else:
        raise ValueError(f"Unknown V11 preset: {preset!r} (expected 'mini', 'full', or 'full_xl')")
    cfg.update(overrides)
    return CommanderV11Policy(**cfg)


class CombatONNXWrapperV11(nn.Module):
    """Clean 14-input mobile ONNX combat exporter with MANDATORY 5D `dir_bias [B, 8, 140, 4, 12]` (uint8).

    - ALWAYS accepts 5D `dir_bias [B, 8, 140, 4, 12]` (uint8) and dynamically gathers `a_slot`
      via an ONNX-clean `Gather(axis=1)` (`torch.index_select` on B=1) — NO `if dir_bias.ndim == 5:`
      branch compiled out!
    - When `export_v_obs=False` (default): strictly strips `value_head` completely (ZERO `value_head|v_obs`
      nodes in graph) and returns `(act5_logits, slot_logits, td_logits, h_out)`.
    - When `export_v_obs=True`: also outputs `(v_obs_mean, v_obs_std)` (<0.2 ms tiny 2-MLP) for on-device
      LCB gating/reranking (still ZERO `priv_obs`, `priv_enc`, `v_priv`, or aux heads!).
    """

    def __init__(self, policy: CommanderV11Policy, export_v_obs: bool = False):
        super().__init__()
        self.policy = policy
        self.export_v_obs = bool(export_v_obs)

    def forward(
        self,
        grid: torch.Tensor,
        squad: torch.Tensor,
        glob: torch.Tensor,
        entities: torch.Tensor,
        entity_tiles: torch.Tensor,
        events: torch.Tensor,
        event_tiles: torch.Tensor,
        squad_tiles: torch.Tensor,
        mask_type: torch.Tensor,
        mask_slot: torch.Tensor,
        mask_tile: torch.Tensor,
        dir_bias: torch.Tensor,
        h_in: torch.Tensor,
        pair_bias: torch.Tensor,
    ):
        assert dir_bias.ndim == 5, (
            f"CombatONNXWrapperV11 strictly requires 5D dir_bias [B, {self.policy.n_slots}, T, 4, {self.policy.dir_dims}], "
            f"got shape {tuple(dir_bias.shape)}"
        )
        p = self.policy
        h_glob, h_squad, h_grid, h_ent, h_lat, grid_valid, core_valid, _, _ = p._backbone_tensors(
            grid, squad, glob, entities, entity_tiles, events, event_tiles,
            squad_tiles=squad_tiles, stage_idx=None, pair_bias=pair_bias, run_aux=False,
        )
        h_glob, h_squad, h_out, mem_n = p._apply_memory_step(h_glob, h_squad, h_lat, h_in)
        h_grid, h_squad = p._post_memory_grid_and_squad(
            h_glob, h_squad, h_grid, h_ent, mem_n, grid_valid, core_valid, squad, squad_tiles
        )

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

        a_slot = slot_logits.argmax(dim=-1)  # [B] int64
        chosen_squad = h_squad.gather(1, a_slot.view(B, 1, 1).expand(B, 1, p.d_model)).squeeze(1)

        # ONNX-clean Gather(axis=1) for B=1 (avoids huge GatherElements index tensor and never compiles out 5D!)
        if dir_bias.shape[0] == 1:
            slot_dir_raw = torch.index_select(dir_bias, 1, a_slot).squeeze(1)
        else:
            slot_dir_raw = dir_bias[torch.arange(B, device=grid.device), a_slot]
        slot_dir_geom = slot_dir_raw.to(h_glob.dtype) * (1.0 / 64.0)

        tile_base = torch.einsum("bd,btd->bt", p.tile_q(chosen_squad + h_glob), p.tile_k(h_grid)) / math.sqrt(p.d_model)
        gr_p = p.td_gr_proj(h_grid).view(B, T, 1, p.td_hidden)
        geom_p = p.td_geom_proj(slot_dir_geom)
        sq_gate = p.td_sq_gate(chosen_squad).view(B, 1, 1, p.td_hidden)
        h_td = F.silu(gr_p + p.td_dir_emb + geom_p * torch.sigmoid(sq_gate))
        td_delta = p.td_out(h_td).squeeze(-1)
        td_raw = (tile_base.unsqueeze(-1) + td_delta + p.td_geom_skip(slot_dir_geom).squeeze(-1)).reshape(B, T * 4)
        m_tile = mask_tile.gather(1, a_slot.view(B, 1, 1).expand(B, 1, T)).squeeze(1)
        td_logits = masked_logits(td_raw, m_tile.unsqueeze(-1).expand(B, T, 4).reshape(B, T * 4))

        if self.export_v_obs:
            nf = p.mem_gru.n_fast
            mem_fast_mean = mem_n[:, :nf].mean(dim=1)
            mem_slow_mean = mem_n[:, nf:].mean(dim=1)
            v1, v2 = p.value_head.predict_v_obs(h_glob, mem_fast_mean, mem_slow_mean, detach_feat=False)
            v_obs_mean = 0.5 * (v1 + v2)
            v_obs_std = 0.5 * torch.abs(v1 - v2)
            return act5_logits, slot_logits, td_logits, h_out, v_obs_mean, v_obs_std

        return act5_logits, slot_logits, td_logits, h_out
