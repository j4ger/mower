"""V12.0 Joint Operator + Skill Squad Drafter (`DraftSkillHeadV12`), `RangeGridEncoderV12` & Shared Primitives.

Upgrades V11's `DraftSkillHeadV11` for V12.0:
  - Frozen V12.0 feature dimensions:
      `H_PAD=10`, `W_PAD=14`, `TILES_PAD=140`, `N_SLOTS=12`, `GRID_CH=38`,
      `OP_STATIC_DIM=60` ([0..44] V11 + [45..59] compositional mechanic primitives),
      `SQUAD_DYN_DIM=14`, `SQUAD_DIM=74` (`SQ_DEPLOYED_IDX=61`),
      `RANGE_CH=2`, `RANGE_H=9`, `RANGE_W=11`, `RANGE_ORIGIN_Y=4`, `RANGE_ORIGIN_X=3`,
      `STAGE_PREVIEW_DIM=16`, `GLOBAL_DIM=36` (20 + 16, glob[19]=is_vision_coarse),
      `N_ENTITIES=16`, `ENTITY_DIM=18`, `N_EVENTS=64`, `EVENT_DIM=15`,
      `DIR_GEOM_DIMS=12`, `PRIV_DIM=36`, `DRAFT_PERF_DIM=4`,
      `MAX_SKILLS=3`, `SKILL_FEAT_DIM=32`, `ROLE_COV_DIM=10`.
  - `RangeGridEncoderV12`: lightweight 2-layer Conv2d spatial range-shape encoder (`[2, 9, 11] -> d_model`),
    100% ONNX opset-17 dynamic-`M` safe, instantiated independently in `CommanderV12Policy` and `DraftSkillHeadV12`
    so combat ONNX strictly has zero `draft_head` nodes/weights.
  - `DraftSkillHeadV12`:
      * Encodes `cand_range_grid [B, M, 3, 2, 9, 11]` via `RangeGridEncoderV12`, adds to `h_sk_raw`,
        and pools across valid skills into `h_cand`.
      * Adds slot-position embeddings (`nn.Embedding(12, d_model)`) to the autoregressive decoder query.
      * Maintains deterministic 10D running role-coverage vector (`extract_role_cov_vec(op_static_60)`,
        projected via `Linear(10, d_model)` on `role_cov / 4.0`).
      * Stateless dynamic-`M` ONNX wrappers (`DraftSkillEncodeONNXWrapper` with `cand_range_grid`,
        `DraftSkillStepONNXWrapper` with `step_idx` and `role_cov`).
"""
from __future__ import annotations

import json
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Categorical


# ---- Frozen V12.0 Observation & Action Contract ----
H_PAD = 10
W_PAD = 14
TILES_PAD = H_PAD * W_PAD                  # 140
N_SLOTS = 12
GRID_CH = 38
OP_STATIC_DIM = 60                         # [0..44] V11 + [45..59] compositional mechanic primitives
SQUAD_DYN_DIM = 14
SQUAD_DIM = OP_STATIC_DIM + SQUAD_DYN_DIM  # 74
SQ_DEPLOYED_IDX = OP_STATIC_DIM + 1        # 61

RANGE_CH = 2
RANGE_H = 9
RANGE_W = 11
RANGE_ORIGIN_Y = 4
RANGE_ORIGIN_X = 3
RANGE_CELLS = RANGE_CH * RANGE_H * RANGE_W  # 198
RANGE_GRID_U8 = N_SLOTS * RANGE_CELLS       # 2376

STAGE_PREVIEW_DIM = 16
GLOBAL_DIM = 20 + STAGE_PREVIEW_DIM         # 36 (glob[19] = is_vision_coarse)
N_ENTITIES = 16
ENTITY_DIM = 18
N_EVENTS = 64
EVENT_DIM = 15
DIR_GEOM_DIMS = 12
PRIV_DIM = 36
DRAFT_PERF_DIM = 4
MAX_SKILLS = 3
SKILL_FEAT_DIM = 32
ROLE_COV_DIM = 10


def masked_logits(logits: torch.Tensor, valid_mask: torch.Tensor) -> torch.Tensor:
    """Float-safe masking with -1e4 (never -inf so INT8 & reverse KL never produce NaN)."""
    m = valid_mask.to(dtype=logits.dtype)
    has_any = (m.sum(dim=-1, keepdim=True) > 0.5)
    safe_m = torch.where(has_any, m, torch.ones_like(m))
    return logits.float() + (1.0 - safe_m.float()) * (-1e4)


def extract_role_cov_vec(op_static_60: torch.Tensor) -> torch.Tensor:
    """Pure-tensor ONNX-safe 10D role coverage indicator extraction from `OP_STATIC_DIM=60`
    (exact index alignment with `obs_encoder_v12.mjs` `feats[0..59]`).

    Indices:
      [0] dp_gen:        idx 21 (isDpGenerator)
      [1] melee_blocker: is_melee[1] * (block[7] >= 2/3)
      [2] medic_or_heal: max(is_heal_pure[4], has_heal[19])
      [3] anti_air:      can_hit_air[16]
      [4] arts_or_true:  max(is_arts[3], is_true[45])
      [5] aoe_or_multi:  max(is_aoe[17], is_multi[53])
      [6] fast_redeploy: idx 6 (respawnTime <= 25)
      [7] cc_or_buff:    max(stun[47], slow[48], shred[50], buff[51])
      [8] low_cost:      (0 < cost[0] <= 12/35)
      [9] high_cost:     (cost[0] >= 20/35)
    """
    x = op_static_60.float()
    cost = x[..., 0]
    dp_gen = x[..., 21]
    melee_blocker = x[..., 1] * (x[..., 7] >= (2.0 / 3.0 - 1e-4)).float()
    medic_or_heal = torch.maximum(x[..., 4], x[..., 19])
    anti_air = x[..., 16]
    arts_or_true = torch.maximum(x[..., 3], x[..., 45])
    aoe_or_multi = torch.maximum(x[..., 17], x[..., 53])
    fast_redeploy = x[..., 6]
    cc_or_buff = torch.maximum(
        torch.maximum(x[..., 47], x[..., 48]),
        torch.maximum(x[..., 50], x[..., 51]),
    )
    low_cost = ((cost > 1e-5) & (cost <= (12.0 / 35.0 + 1e-4))).float()
    high_cost = (cost >= (20.0 / 35.0 - 1e-4)).float()
    return torch.stack(
        [
            dp_gen,
            melee_blocker,
            medic_or_heal,
            anti_air,
            arts_or_true,
            aoe_or_multi,
            fast_redeploy,
            cc_or_buff,
            low_cost,
            high_cost,
        ],
        dim=-1,
    )


class RangeGridEncoderV12(nn.Module):
    """Lightweight 2-layer ONNX-clean Conv2d spatial range-shape encoder (`[..., 2, 9, 11] -> [..., d_model]`).

    Works for arbitrary leading batch/slot/candidate dimensions and stays 100% dynamic-`M` safe in ONNX opset-17.
    """

    def __init__(self, d_model: int):
        super().__init__()
        self.d_model = int(d_model)
        self.conv1 = nn.Conv2d(RANGE_CH, 24, kernel_size=3, stride=1, padding=1)
        self.conv2 = nn.Conv2d(24, 48, kernel_size=3, stride=2, padding=1)
        self.fc = nn.Linear(48 * 5 * 6, self.d_model)
        self.norm = nn.LayerNorm(self.d_model)

    def forward(self, range_grid: torch.Tensor) -> torch.Tensor:
        lead_shape = range_grid.shape[:-3]
        x = range_grid.reshape(-1, RANGE_CH, RANGE_H, RANGE_W).to(dtype=self.conv1.weight.dtype)
        h = F.gelu(self.conv1(x))
        h = F.gelu(self.conv2(h))
        h = h.reshape(-1, 48 * 5 * 6)
        out = self.norm(self.fc(h))
        return out.reshape(*lead_shape, self.d_model)


class ExportSafeMHA(nn.Module):
    """Dual-path MHA with optional additive pairwise attention bias [B, n_heads, Lq, Lk]:
    - Training / GPU (mobile_export=False): Fused F.scaled_dot_product_attention.
    - ONNX Export (mobile_export=True): Explicit Q/K/V/O matmuls + float -1e4 mask (opset-17 INT8 safe).
    """

    def __init__(self, d_model: int, n_heads: int):
        super().__init__()
        assert d_model % n_heads == 0, f"d_model={d_model} must be divisible by n_heads={n_heads}"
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
        B = q_in.shape[0]
        D = self.d_model
        q = self.q_proj(q_in).reshape(B, -1, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(kv_in).reshape(B, -1, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(kv_in).reshape(B, -1, self.n_heads, self.head_dim).transpose(1, 2)

        if not self.mobile_export:
            attn_mask = None
            if kv_valid_mask is not None:
                attn_mask = (1.0 - kv_valid_mask.to(q.dtype)).unsqueeze(1).unsqueeze(2) * (-1e4)
            if attn_bias is not None:
                ab = attn_bias.to(q.dtype)
                attn_mask = ab if attn_mask is None else (attn_mask + ab)
            out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, scale=self.scale)
            out = out.transpose(1, 2).reshape(B, -1, D)
            return self.o_proj(out)

        scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale
        if attn_bias is not None:
            scores = scores + attn_bias.to(scores.dtype)
        if kv_valid_mask is not None:
            bias = (1.0 - kv_valid_mask.to(scores.dtype)).unsqueeze(1).unsqueeze(2) * (-1e4)
            scores = scores + bias
        attn = F.softmax(scores.float(), dim=-1).to(v.dtype)
        out = torch.matmul(attn, v).transpose(1, 2).reshape(B, -1, D)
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


class ISABBlockV12(nn.Module):
    """Single O(M * K) Induced Set Attention Block (ISAB) over M candidate operators."""

    def __init__(self, d_model: int, n_heads: int, k_latents: int):
        super().__init__()
        self.k_latents = k_latents
        self.roster_latents = nn.Parameter(torch.randn(1, k_latents, d_model) * 0.02)
        self.isab_pool_norm_kv = nn.LayerNorm(d_model)
        self.isab_pool_attn = ExportSafeMHA(d_model, n_heads)
        self.isab_ind_norm = nn.LayerNorm(d_model)
        self.isab_ind_ffn = DenseFFN(d_model, d_model * 2)
        self.isab_bcast_norm_q = nn.LayerNorm(d_model)
        self.isab_bcast_norm_kv = nn.LayerNorm(d_model)
        self.isab_bcast_attn = ExportSafeMHA(d_model, n_heads)

    def forward(self, hc: torch.Tensor, cand_valid: torch.Tensor) -> torch.Tensor:
        B = hc.shape[0]
        dt = hc.dtype
        ind = self.roster_latents.expand(B, -1, -1).to(dt)
        ind = ind + self.isab_pool_attn(ind, self.isab_pool_norm_kv(hc), cand_valid)
        f_ind, _ = self.isab_ind_ffn(self.isab_ind_norm(ind))
        ind = ind + f_ind
        hc = hc + self.isab_bcast_attn(self.isab_bcast_norm_q(hc), self.isab_bcast_norm_kv(ind), None)
        return hc * cand_valid.to(dt).unsqueeze(-1)


class DraftSkillHeadV12(nn.Module):
    """V12.0 O(M) ISAB Joint `(op_i, skill_j)` 12-Slot Autoregressive Drafter with RangeGrid + RoleCoverage.

    Supports:
      - Mini (`d_model=224, n_heads=4, k_latents=16, n_isab_layers=1`)
      - Full (`d_model=448, n_heads=7, k_latents=32, n_isab_layers=2`)
    with V12's 60-dim operator static features, 32-dim per-skill features, 16-dim stage preview,
    2x9x11 spatial range-grid encoder, 12-slot position embeddings, and 10D running role-coverage query.
    """

    def __init__(
        self,
        d_model: int = 448,
        n_heads: int = 7,
        k_latents: int = 32,
        n_isab_layers: int = 2,
        op_static_dim: int = OP_STATIC_DIM,
        draft_perf_dim: int = DRAFT_PERF_DIM,
        skill_feat_dim: int = SKILL_FEAT_DIM,
        stage_preview_dim: int = STAGE_PREVIEW_DIM,
        max_skills: int = MAX_SKILLS,
        n_slots: int = N_SLOTS,
        role_cov_dim: int = ROLE_COV_DIM,
    ):
        super().__init__()
        assert d_model % n_heads == 0
        assert n_isab_layers >= 1
        self.d_model = d_model
        self.n_heads = n_heads
        self.k_latents = k_latents
        self.n_isab_layers = n_isab_layers
        self.op_static_dim = op_static_dim
        self.draft_perf_dim = draft_perf_dim
        self.skill_feat_dim = skill_feat_dim
        self.stage_preview_dim = stage_preview_dim
        self.max_skills = max_skills
        self.n_slots = n_slots
        self.role_cov_dim = role_cov_dim

        # 1. Stage map / preview / Try-2 event context encoders
        self.map_pool_q = nn.Parameter(torch.randn(1, 16, d_model) * 0.02)
        self.map_pool_attn = ExportSafeMHA(d_model, n_heads)
        self.map_pool_norm = nn.LayerNorm(d_model)

        self.preview_enc = nn.Sequential(
            nn.Linear(stage_preview_dim, d_model),
            nn.LayerNorm(d_model),
            nn.SiLU(),
            nn.Linear(d_model, d_model),
        )

        self.ev_pool_q = nn.Parameter(torch.randn(1, 4, d_model) * 0.02)
        self.ev_pool_attn = ExportSafeMHA(d_model, n_heads)
        self.ev_pool_norm = nn.LayerNorm(d_model)

        # 2. Candidate operator + per-skill + independent range-grid encoders
        self.cand_enc = nn.Sequential(
            nn.Linear(op_static_dim + draft_perf_dim, d_model),
            nn.LayerNorm(d_model),
            nn.SiLU(),
            nn.Linear(d_model, d_model),
        )
        self.skill_enc = nn.Sequential(
            nn.Linear(skill_feat_dim, d_model),
            nn.LayerNorm(d_model),
            nn.SiLU(),
            nn.Linear(d_model, d_model),
        )
        self.skill_slot_emb = nn.Parameter(torch.randn(1, 1, max_skills, d_model) * 0.02)
        self.range_enc = RangeGridEncoderV12(d_model)

        # Small-gain kit summary residual (mean-pooled skill + range embeddings) into pre-ISAB op token
        self.op_skill_summary_proj = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, d_model),
        )
        nn.init.normal_(self.op_skill_summary_proj[-1].weight, mean=0.0, std=0.01)
        nn.init.zeros_(self.op_skill_summary_proj[-1].bias)

        # 3. Stacked O(M * K) ISAB layers over the M candidate operators (shape-agnostic in M)
        self.isab_layers = nn.ModuleList([
            ISABBlockV12(d_model=d_model, n_heads=n_heads, k_latents=k_latents)
            for _ in range(n_isab_layers)
        ])

        self.cand_ctx_norm_q = nn.LayerNorm(d_model)
        self.cand_ctx_norm_kv = nn.LayerNorm(d_model)
        self.cand_ctx_attn = ExportSafeMHA(d_model, n_heads)
        self.cand_ffn2_norm = nn.LayerNorm(d_model)
        self.cand_ffn2 = DenseFFN(d_model, d_model * 2)
        self.cand_out_norm = nn.LayerNorm(d_model)

        # Contextualize each (op_i, skill_j) token with post-ISAB operator token h_cand[op_i]
        self.skill_ctx_fuse = nn.Sequential(
            nn.Linear(d_model * 2, d_model),
            nn.LayerNorm(d_model),
            nn.SiLU(),
            nn.Linear(d_model, d_model),
        )
        self.skill_out_norm = nn.LayerNorm(d_model)

        # 4. Autoregressive 12-slot decoder: slot-pos + 10D role-coverage + Stage-1 op ptr + Stage-2 skill ptr
        self.draft_query = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        self.slot_pos_emb = nn.Embedding(n_slots, d_model)
        nn.init.normal_(self.slot_pos_emb.weight, mean=0.0, std=0.02)
        self.role_cov_proj = nn.Linear(role_cov_dim, d_model)
        nn.init.normal_(self.role_cov_proj.weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.role_cov_proj.bias)

        self.dec_sel_norm1 = nn.LayerNorm(d_model)
        self.dec_sel_attn1 = ExportSafeMHA(d_model, n_heads)
        self.dec_ctx_norm1 = nn.LayerNorm(d_model)
        self.dec_ctx_attn1 = ExportSafeMHA(d_model, n_heads)
        self.dec_ffn1_norm = nn.LayerNorm(d_model)
        self.dec_ffn1 = DenseFFN(d_model, d_model * 2)

        self.ptr_q = nn.Linear(d_model, d_model)
        self.ptr_k = nn.Linear(d_model, d_model)

        self.skill_q_fuse = nn.Sequential(
            nn.Linear(d_model * 2, d_model),
            nn.LayerNorm(d_model),
            nn.SiLU(),
            nn.Linear(d_model, d_model),
        )
        self.skill_ptr_q = nn.Linear(d_model, d_model)
        self.skill_ptr_k = nn.Linear(d_model, d_model)
        self.skill_direct_bias = nn.Linear(d_model, 1, bias=False)

    def set_mobile_export(self, enabled: bool):
        for m in self.modules():
            if isinstance(m, ExportSafeMHA):
                m.mobile_export = enabled

    def encode_context_with_skills(
        self,
        h_grid0: torch.Tensor,
        grid_valid: torch.Tensor,
        stage_preview: torch.Tensor,
        cand_feats: torch.Tensor,
        cand_valid: torch.Tensor,
        skill_feats: torch.Tensor,
        skill_mask: torch.Tensor,
        cand_range_grid: torch.Tensor | None = None,
        h_ev: torch.Tensor | None = None,
        safe_ev_valid: torch.Tensor | None = None,
        has_ev: torch.Tensor | None = None,
        draft_perf: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Encode stage (Route-DAG grid + 16D preview + optional Try-2 events) and M candidates with 3 skill slots.

        Args:
            h_grid0: [B, T, D]
            grid_valid: [B, T]
            stage_preview: [B, 16]
            cand_feats: [B, M, 64] (60 op static + 4 draft perf) OR [B, M, 60] paired with `draft_perf`
            cand_valid: [B, M]
            skill_feats: [B, M, 3, 32]
            skill_mask: [B, M, 3]
            cand_range_grid: Optional [B, M, 3, 2, 9, 11] uint8/float per-(op, skill) range mask
            h_ev: Optional [B, N_ev, D] Try-2 event tokens
            safe_ev_valid: Optional [B, N_ev]
            has_ev: Optional [B]
            draft_perf: Optional [B, M, 4] Try-2 per-operator performance summary

        Returns:
            h_cand: [B, M, D]
            h_skills: [B, M, 3, D]
            ctx: [B, 21, D]
        """
        B = h_grid0.shape[0]
        dt = h_grid0.dtype

        # 1. Stage / Route-DAG / Try-2 event context [B, 21, D]
        h_map = self.map_pool_norm(
            self.map_pool_attn(self.map_pool_q.expand(B, -1, -1).to(dt), h_grid0, grid_valid)
        )
        h_prev = self.preview_enc(stage_preview.to(dt)).unsqueeze(1)
        if h_ev is not None and safe_ev_valid is not None and has_ev is not None:
            h_ev_p = self.ev_pool_norm(
                self.ev_pool_attn(self.ev_pool_q.expand(B, -1, -1).to(dt), h_ev.to(dt), safe_ev_valid.to(dt))
            )
            h_ev_p = h_ev_p * has_ev.view(B, 1, 1).to(dt)
            ctx = torch.cat([h_prev, h_map, h_ev_p], dim=1)
            ev_on = has_ev.view(B, 1).to(dt).expand(B, 4)
        else:
            ctx = torch.cat([h_prev, h_map, h_map.new_zeros((B, 4, self.d_model))], dim=1)
            ev_on = h_map.new_zeros((B, 4))
        ctx_valid = torch.cat([h_map.new_ones((B, 17)), ev_on], dim=1)

        # 2. Encode per-skill slots + spatial range grids and pool valid kit into candidate operator representation
        sm = skill_mask.to(dt) * cand_valid.to(dt).unsqueeze(-1)  # [B, M, 3]
        h_sk_raw = self.skill_enc(skill_feats.to(dt)) + self.skill_slot_emb.to(dt)
        if cand_range_grid is not None:
            h_sk_raw = h_sk_raw + self.range_enc(cand_range_grid).to(dt)
        h_sk_raw = h_sk_raw * sm.unsqueeze(-1)

        sk_denom = sm.sum(dim=2, keepdim=True).clamp(min=1.0)
        sk_summary = h_sk_raw.sum(dim=2) / sk_denom  # [B, M, D]

        if cand_feats.shape[-1] == self.op_static_dim:
            dp = (
                draft_perf.to(dt)
                if draft_perf is not None
                else cand_feats.new_zeros((B, cand_feats.shape[1], self.draft_perf_dim), dtype=dt)
            )
            cand_in = torch.cat([cand_feats.to(dt), dp], dim=-1)
        elif draft_perf is not None:
            cand_in = torch.cat([cand_feats[..., : self.op_static_dim].to(dt), draft_perf.to(dt)], dim=-1)
        else:
            cand_in = cand_feats.to(dt)

        hc = self.cand_enc(cand_in) + self.op_skill_summary_proj(sk_summary)
        hc = hc * cand_valid.to(dt).unsqueeze(-1)

        # 3. Stacked O(M * K) ISAB layers over the M candidate operators (shape-agnostic in M)
        for isab in self.isab_layers:
            hc = isab(hc, cand_valid)

        # 4. Cross-attend candidates to stage Route-DAG + preview + event context
        hc = hc + self.cand_ctx_attn(self.cand_ctx_norm_q(hc), self.cand_ctx_norm_kv(ctx), ctx_valid)
        f2, _ = self.cand_ffn2(self.cand_ffn2_norm(hc))
        h_cand = self.cand_out_norm(hc + f2) * cand_valid.to(dt).unsqueeze(-1)

        # 5. Contextualize each (op_i, skill_j) token with h_cand[op_i]
        # CRITICAL ONNX DYNAMIC-M FIX: expand_as(h_sk_raw) avoids baking M into Expand shape!
        hc_exp = h_cand.unsqueeze(2).expand_as(h_sk_raw)
        h_skills = self.skill_out_norm(
            h_sk_raw + self.skill_ctx_fuse(torch.cat([hc_exp, h_sk_raw], dim=-1))
        ) * sm.unsqueeze(-1)
        return h_cand, h_skills, ctx

    def _decode_step_query(
        self,
        ctx_tokens: torch.Tensor,
        selected_embs: torch.Tensor,
        selected_valid: torch.Tensor,
        step_idx: torch.Tensor | None = None,
        role_cov: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Compute autoregressive slot query `q_step [B, D]` with slot-position + 10D running role coverage."""
        B = ctx_tokens.shape[0]
        dt = ctx_tokens.dtype
        q = self.draft_query.expand(B, -1, -1).to(dt)
        if step_idx is not None:
            s_pos = self.slot_pos_emb(step_idx.long().clamp(0, self.n_slots - 1)).to(dt).unsqueeze(1)
            q = q + s_pos
        if role_cov is not None:
            rc_emb = self.role_cov_proj((role_cov.to(dt) * 0.25)).unsqueeze(1)
            q = q + rc_emb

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
        return q.squeeze(1)

    def step_op_logits(
        self,
        h_cand: torch.Tensor,
        ctx_tokens: torch.Tensor,
        selected_embs: torch.Tensor,
        selected_valid: torch.Tensor,
        avail_op_mask: torch.Tensor,
        step_idx: torch.Tensor | None = None,
        role_cov: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Stage 1 of slot decoding: pointer logits over remaining operators + cached `q_step`."""
        q_step = self._decode_step_query(
            ctx_tokens, selected_embs, selected_valid, step_idx=step_idx, role_cov=role_cov
        )
        pq = self.ptr_q(q_step)                         # [B, D]
        pk = self.ptr_k(h_cand)                         # [B, M, D]
        raw_op = torch.matmul(pk, pq.unsqueeze(-1)).squeeze(-1) / math.sqrt(self.d_model)
        return masked_logits(raw_op, avail_op_mask), q_step

    def step_skill_logits(
        self,
        h_cand: torch.Tensor,
        h_skills: torch.Tensor,
        skill_mask: torch.Tensor,
        q_step: torch.Tensor,
        chosen_op_idx: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Stage 2 of slot decoding: pick `skill_j in {0, 1, 2}` for `chosen_op_idx`."""
        B = h_cand.shape[0]
        D = self.d_model
        S = self.max_skills

        op_idx_d = chosen_op_idx.long().view(B, 1, 1).expand(B, 1, D)
        h_op = h_cand.gather(1, op_idx_d).squeeze(1)  # [B, D]

        op_idx_sd = chosen_op_idx.long().view(B, 1, 1, 1).expand(B, 1, S, D)
        op_skill_embs = h_skills.gather(1, op_idx_sd).squeeze(1)  # [B, 3, D]

        op_idx_s = chosen_op_idx.long().view(B, 1, 1).expand(B, 1, S)
        op_skill_mask = skill_mask.gather(1, op_idx_s).squeeze(1)  # [B, 3]

        q_sk = self.skill_q_fuse(torch.cat([q_step, h_op], dim=-1))
        sq = self.skill_ptr_q(q_sk)  # [B, D]
        sk = self.skill_ptr_k(op_skill_embs)  # [B, 3, D]
        raw_sk = (
            torch.matmul(sk, sq.unsqueeze(-1)).squeeze(-1) / math.sqrt(D)
            + self.skill_direct_bias(op_skill_embs).squeeze(-1)
        )
        return masked_logits(raw_sk, op_skill_mask), op_skill_embs

    def draft_squad(
        self,
        h_cand: torch.Tensor,
        h_skills: torch.Tensor,
        ctx_tokens: torch.Tensor,
        cand_valid: torch.Tensor,
        skill_mask: torch.Tensor,
        n_slots: int = N_SLOTS,
        deterministic: bool = False,
        temperature: float = 1.0,
        target_ops: torch.Tensor | None = None,
        target_skills: torch.Tensor | None = None,
        cand_role_cov: torch.Tensor | None = None,
        cand_op_static: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Autoregressively draft (or teacher-force evaluate) `n_slots=12` `(op_i, skill_j)` pairs."""
        B, M, D = h_cand.shape
        device = h_cand.device
        dt = h_cand.dtype
        b_idx = torch.arange(B, device=device)

        has_valid_skill = (skill_mask.sum(dim=-1) > 0.5).to(cand_valid.dtype)
        avail_op = (cand_valid * has_valid_skill).clone()

        selected_embs = torch.zeros((B, n_slots, D), device=device, dtype=dt)
        selected_valid = torch.zeros((B, n_slots), device=device, dtype=dt)
        role_cov = torch.zeros((B, self.role_cov_dim), device=device, dtype=torch.float32)

        rc_table = cand_role_cov
        if rc_table is None and cand_op_static is not None:
            rc_table = extract_role_cov_vec(cand_op_static)
        if rc_table is not None:
            rc_table = rc_table.to(device=device, dtype=torch.float32)
            # Broadcast unbatched [M, 10] or [M, 3, 10] tables across B (including when B == M!)
            if rc_table.ndim == 2:
                rc_table = rc_table.unsqueeze(0).expand(B, -1, -1)
            elif rc_table.ndim == 3 and (
                (rc_table.shape[0] == M and rc_table.shape[1] == self.max_skills)
                or rc_table.shape[0] != B
            ):
                rc_table = rc_table.unsqueeze(0).expand(B, -1, -1, -1)

        op_indices = []
        skill_indices = []
        op_log_probs = []
        skill_log_probs = []
        op_entropies = []
        skill_entropies = []
        all_op_logits = []
        all_skill_logits = []

        inv_temp = 1.0 / max(1e-4, float(temperature))
        for t in range(n_slots):
            step_idx = torch.full((B,), min(t, self.n_slots - 1), device=device, dtype=torch.long)
            op_logits, q_step = self.step_op_logits(
                h_cand,
                ctx_tokens,
                selected_embs,
                selected_valid,
                avail_op,
                step_idx=step_idx,
                role_cov=role_cov,
            )
            lsm_op = F.log_softmax(op_logits, dim=-1)
            if target_ops is not None:
                a_op = target_ops[:, t].long()
            elif deterministic:
                a_op = op_logits.argmax(dim=-1)
            else:
                sample_op_logits = torch.where(op_logits > -5e3, op_logits * inv_temp, op_logits)
                a_op = Categorical(logits=sample_op_logits).sample()

            lp_op = lsm_op.gather(-1, a_op.unsqueeze(-1)).squeeze(-1)
            ent_op = -(lsm_op.exp() * lsm_op).sum(dim=-1)

            sk_logits, op_skill_embs = self.step_skill_logits(
                h_cand, h_skills, skill_mask, q_step, a_op
            )
            lsm_sk = F.log_softmax(sk_logits, dim=-1)
            if target_skills is not None:
                a_sk = target_skills[:, t].long()
            elif deterministic:
                a_sk = sk_logits.argmax(dim=-1)
            else:
                sample_sk_logits = torch.where(sk_logits > -5e3, sk_logits * inv_temp, sk_logits)
                a_sk = Categorical(logits=sample_sk_logits).sample()

            lp_sk = lsm_sk.gather(-1, a_sk.unsqueeze(-1)).squeeze(-1)
            ent_sk = -(lsm_sk.exp() * lsm_sk).sum(dim=-1)

            chosen_pair_emb = op_skill_embs[b_idx, a_sk]
            selected_embs = selected_embs.clone()
            selected_valid = selected_valid.clone()
            selected_embs[:, t, :] = chosen_pair_emb
            selected_valid[:, t] = 1.0

            if rc_table is not None:
                if rc_table.ndim == 4:
                    picked_rc = rc_table[b_idx, a_op, a_sk]
                else:
                    picked_rc = rc_table[b_idx, a_op]
                role_cov = role_cov + picked_rc

            avail_op = avail_op.clone()
            avail_op[b_idx, a_op] = 0.0

            op_indices.append(a_op)
            skill_indices.append(a_sk)
            op_log_probs.append(lp_op)
            skill_log_probs.append(lp_sk)
            op_entropies.append(ent_op)
            skill_entropies.append(ent_sk)
            all_op_logits.append(op_logits)
            all_skill_logits.append(sk_logits)

        op_idx_t = torch.stack(op_indices, dim=1)       # [B, 12]
        sk_idx_t = torch.stack(skill_indices, dim=1)    # [B, 12]
        op_lp_t = torch.stack(op_log_probs, dim=1)      # [B, 12]
        sk_lp_t = torch.stack(skill_log_probs, dim=1)   # [B, 12]
        op_ent_t = torch.stack(op_entropies, dim=1)     # [B, 12]
        sk_ent_t = torch.stack(skill_entropies, dim=1)  # [B, 12]

        return {
            "op_idx": op_idx_t,
            "skill_idx": sk_idx_t,
            "op_log_probs": op_lp_t,
            "skill_log_probs": sk_lp_t,
            "op_entropies": op_ent_t,
            "skill_entropies": sk_ent_t,
            "op_logp_sum": op_lp_t.sum(dim=-1),
            "skill_logp_sum": sk_lp_t.sum(dim=-1),
            "total_log_prob": (op_lp_t + sk_lp_t).sum(dim=-1),
            "op_entropy": op_ent_t.sum(dim=-1),
            "skill_entropy": sk_ent_t.sum(dim=-1),
            "total_entropy": (op_ent_t + sk_ent_t).sum(dim=-1),
            "op_logits": torch.stack(all_op_logits, dim=1),
            "skill_logits": torch.stack(all_skill_logits, dim=1),
            "final_role_cov": role_cov,
        }

    # Alias for callers expecting `sample_draft`
    sample_draft = draft_squad

    def eval_draft_logp_entropy(
        self,
        h_cand: torch.Tensor,
        h_skills: torch.Tensor,
        ctx_tokens: torch.Tensor,
        cand_valid: torch.Tensor,
        skill_mask: torch.Tensor,
        op_idx: torch.Tensor,
        skill_idx: torch.Tensor,
        return_logits: bool = False,
        cand_role_cov: torch.Tensor | None = None,
        cand_op_static: torch.Tensor | None = None,
    ):
        """Evaluate per-slot teacher-forced `(logp_op, logp_sk, ent_op, ent_sk)` each `[B, N_SLOTS]`.

        When `return_logits=True`, also returns `(op_logits [B, N_SLOTS, M], skill_logits [B, N_SLOTS, 3])`
        for exact categorical KL anchoring to `draft_bc`.
        """
        out = self.draft_squad(
            h_cand=h_cand,
            h_skills=h_skills,
            ctx_tokens=ctx_tokens,
            cand_valid=cand_valid,
            skill_mask=skill_mask,
            n_slots=op_idx.shape[1],
            deterministic=False,
            target_ops=op_idx,
            target_skills=skill_idx,
            cand_role_cov=cand_role_cov,
            cand_op_static=cand_op_static,
        )
        if return_logits:
            return (
                out["op_log_probs"],
                out["skill_log_probs"],
                out["op_entropies"],
                out["skill_entropies"],
                out["op_logits"],
                out["skill_logits"],
            )
        return out["op_log_probs"], out["skill_log_probs"], out["op_entropies"], out["skill_entropies"]


def _categorical_kl_from_logits(cur_logits: torch.Tensor, ref_logits: torch.Tensor) -> torch.Tensor:
    lp = F.log_softmax(cur_logits.float(), dim=-1)
    lq = F.log_softmax(ref_logits.float().detach(), dim=-1)
    p = lp.exp()
    return torch.where(p > 1e-8, p * (lp - lq), torch.zeros_like(p)).sum(dim=-1)


def grpo_draft_loss(
    logp_op: torch.Tensor,
    logp_sk: torch.Tensor,
    ent_op: torch.Tensor,
    ent_sk: torch.Tensor,
    old_logp_op: torch.Tensor,
    old_logp_sk: torch.Tensor,
    rewards: torch.Tensor,
    group_size: int,
    clip_coef: float = 0.2,
    op_ent_coef: float = 0.002,
    sk_ent_coef: float = 0.005,
    use_rloo: bool = True,
    kl_draft_bc: float = 0.03,
    op_logits: torch.Tensor | None = None,
    sk_logits: torch.Tensor | None = None,
    ref_op_logits: torch.Tensor | None = None,
    ref_sk_logits: torch.Tensor | None = None,
    ref_logp_op: torch.Tensor | None = None,
    ref_logp_sk: torch.Tensor | None = None,
) -> tuple[torch.Tensor, dict[str, float]]:
    """V12 Per-Slot Stage-2 GRPO / RLOO surrogate loss over `G` groups x `K=group_size` drafted squads."""
    B = rewards.shape[0]
    assert B % group_size == 0, f"Batch {B} must be divisible by group_size={group_size}"
    G = B // group_size
    r_g = rewards.float().view(G, group_size)

    if use_rloo and group_size > 1:
        r_sum = r_g.sum(dim=1, keepdim=True)
        baseline = (r_sum - r_g) / float(group_size - 1)
        adv_g = r_g - baseline
    else:
        adv_g = r_g - r_g.mean(dim=1, keepdim=True)

    adv_std = r_g.std(dim=1, keepdim=True, unbiased=False).clamp(min=0.25)
    adv = (adv_g / adv_std).reshape(B).detach()

    if logp_op.ndim == 1:
        logp_op = logp_op.unsqueeze(-1)
        logp_sk = logp_sk.unsqueeze(-1)
        ent_op = ent_op.unsqueeze(-1)
        ent_sk = ent_sk.unsqueeze(-1)
        old_logp_op = old_logp_op.unsqueeze(-1)
        old_logp_sk = old_logp_sk.unsqueeze(-1)

    adv_slot = adv.unsqueeze(-1)  # [B, 1]

    lr_op = (logp_op.float() - old_logp_op.float().detach()).clamp(-10.0, 10.0)
    lr_sk = (logp_sk.float() - old_logp_sk.float().detach()).clamp(-10.0, 10.0)
    ratio_op = lr_op.exp()
    ratio_sk = lr_sk.exp()

    pg_op = torch.max(
        -adv_slot * ratio_op,
        -adv_slot * torch.clamp(ratio_op, 1.0 - clip_coef, 1.0 + clip_coef),
    ).mean()
    pg_sk = torch.max(
        -adv_slot * ratio_sk,
        -adv_slot * torch.clamp(ratio_sk, 1.0 - clip_coef, 1.0 + clip_coef),
    ).mean()
    pg_loss = pg_op + pg_sk

    mean_ent_op = ent_op.float().mean()
    mean_ent_sk = ent_sk.float().mean()

    kl_bc_term = pg_loss.new_zeros(())
    if kl_draft_bc > 0.0:
        if (
            op_logits is not None
            and ref_op_logits is not None
            and sk_logits is not None
            and ref_sk_logits is not None
        ):
            kl_bc_op = _categorical_kl_from_logits(op_logits, ref_op_logits).mean()
            kl_bc_sk = _categorical_kl_from_logits(sk_logits, ref_sk_logits).mean()
            kl_bc_term = kl_bc_op + kl_bc_sk
        elif ref_logp_op is not None and ref_logp_sk is not None:
            r_op = ref_logp_op.float().detach()
            r_sk = ref_logp_sk.float().detach()
            if r_op.ndim == 1:
                r_op = r_op.unsqueeze(-1)
                r_sk = r_sk.unsqueeze(-1)
            d_op = (r_op - logp_op.float()).clamp(-10.0, 10.0)
            d_sk = (r_sk - logp_sk.float()).clamp(-10.0, 10.0)
            kl_bc_term = (d_op.exp() - d_op - 1.0).mean() + (d_sk.exp() - d_sk - 1.0).mean()

    loss = pg_loss - op_ent_coef * mean_ent_op - sk_ent_coef * mean_ent_sk + kl_draft_bc * kl_bc_term

    with torch.no_grad():
        kl_op = ((ratio_op - 1.0) - lr_op).mean()
        kl_sk = ((ratio_sk - 1.0) - lr_sk).mean()
        approx_kl = (0.5 * (kl_op + kl_sk)).item()
    metrics = {
        "pg_loss": float(pg_loss.detach().item()),
        "pg_op": float(pg_op.detach().item()),
        "pg_sk": float(pg_sk.detach().item()),
        "ent_op": float(mean_ent_op.detach().item()),
        "ent_sk": float(mean_ent_sk.detach().item()),
        "approx_kl": float(approx_kl),
        "kl_bc": float(kl_bc_term.detach().item()),
        "adv_abs_mean": float(adv.abs().mean().item()),
    }
    return loss, metrics


class DraftSkillEncodeONNXWrapper(nn.Module):
    """ONNX wrapper for Stage-1 DraftSkillV12 context encoding with `cand_range_grid` and dynamic roster `M`."""

    def __init__(self, policy):
        super().__init__()
        self.policy = policy

    def forward(
        self,
        grid0: torch.Tensor,
        stage_preview: torch.Tensor,
        cand_feats: torch.Tensor,
        cand_valid: torch.Tensor,
        skill_feats: torch.Tensor,
        skill_mask: torch.Tensor,
        cand_range_grid: torch.Tensor,
        events: torch.Tensor,
        event_tiles: torch.Tensor,
        pair_bias: torch.Tensor,
    ):
        h_grid0, grid_valid, tpos = self.policy.encode_grid_only(grid0, stage_idx=None, pair_bias=pair_bias)
        t_zero = torch.zeros((grid0.shape[0],), device=grid0.device, dtype=grid0.dtype)
        h_ev, safe_ev_valid, has_ev = self.policy.encode_events(events, event_tiles, t_zero, tpos)
        return self.policy.draft_head.encode_context_with_skills(
            h_grid0=h_grid0,
            grid_valid=grid_valid,
            stage_preview=stage_preview,
            cand_feats=cand_feats,
            cand_valid=cand_valid,
            skill_feats=skill_feats,
            skill_mask=skill_mask,
            cand_range_grid=cand_range_grid,
            h_ev=h_ev,
            safe_ev_valid=safe_ev_valid,
            has_ev=has_ev,
        )


class DraftSkillStepONNXWrapper(nn.Module):
    """Stateless ONNX wrapper for one autoregressive `(op_i, skill_j)` slot step with `step_idx` + `role_cov`."""

    def __init__(self, policy):
        super().__init__()
        self.policy = policy

    def forward(
        self,
        h_cand: torch.Tensor,
        h_skills: torch.Tensor,
        skill_mask: torch.Tensor,
        ctx_tokens: torch.Tensor,
        selected_embs: torch.Tensor,
        selected_valid: torch.Tensor,
        avail_op_mask: torch.Tensor,
        step_idx: torch.Tensor,
        role_cov: torch.Tensor,
    ):
        dh = self.policy.draft_head
        B = h_cand.shape[0]
        D = dh.d_model
        op_logits, q_step = dh.step_op_logits(
            h_cand,
            ctx_tokens,
            selected_embs,
            selected_valid,
            avail_op_mask,
            step_idx=step_idx,
            role_cov=role_cov,
        )
        chosen_op = op_logits.argmax(dim=-1)
        skill_logits, op_skill_embs = dh.step_skill_logits(
            h_cand, h_skills, skill_mask, q_step, chosen_op
        )
        chosen_sk = skill_logits.argmax(dim=-1)
        chosen_pair_emb = op_skill_embs.gather(1, chosen_sk.view(B, 1, 1).expand(B, 1, D)).squeeze(1)
        return op_logits, skill_logits, chosen_pair_emb


def populate_squad_static_features(
    op_static_by_skill: torch.Tensor,
    op_idx: torch.Tensor,
    skill_idx: torch.Tensor,
    squad_dyn: torch.Tensor | None = None,
) -> torch.Tensor:
    """Populate `squad[B, 12, 74]` from selected `(op_i, skill_j)` pairs for `CommanderV12Policy`."""
    B, K = op_idx.shape
    if op_static_by_skill.ndim == 3:
        static_f = op_static_by_skill[op_idx.long(), skill_idx.long()]
    elif op_static_by_skill.ndim == 4:
        b_idx = torch.arange(B, device=op_idx.device).unsqueeze(1).expand(B, K)
        static_f = op_static_by_skill[b_idx, op_idx.long(), skill_idx.long()]
    else:
        raise ValueError(f"Expected op_static_by_skill ndim 3 or 4, got {op_static_by_skill.ndim}")

    assert static_f.shape == (B, K, OP_STATIC_DIM), f"Unexpected static shape {static_f.shape}"
    if squad_dyn is None:
        dyn = torch.zeros((B, K, SQUAD_DYN_DIM), device=static_f.device, dtype=static_f.dtype)
    else:
        assert squad_dyn.shape == (B, K, SQUAD_DYN_DIM), f"Expected squad_dyn {(B, K, SQUAD_DYN_DIM)}, got {squad_dyn.shape}"
        dyn = squad_dyn.to(device=static_f.device, dtype=static_f.dtype)
    return torch.cat([static_f, dyn], dim=-1)


def _pad_or_trim(arr: list[float], target_dim: int) -> list[float]:
    n = len(arr)
    if n == target_dim:
        return arr
    if n < target_dim:
        return list(arr) + [0.0] * (target_dim - n)
    return list(arr[:target_dim])


def load_ops_skills_tensors_v12(
    json_path: str,
    op_split: str = "all",
    device: torch.device | str | None = None,
) -> dict:
    """Load `ops_skills_v12.json` into V12 tensors:
      `base_static [M, 60]`, `op_static_by_skill [M, 3, 60]`, `skill_feats [M, 3, 32]`,
      `skill_mask [M, 3]`, `range_grids [M, 3, 2, 9, 11]` uint8, `role_cov_by_skill [M, 3, 10]`, `default_skill [M]`.
    Gracefully zero-pads older static/skill arrays if a legacy JSON is supplied.
    """
    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    ops = data["operators"]
    if op_split == "train":
        ops = [o for o in ops if not o.get("unseen")]
    elif op_split == "unseen":
        ops = [o for o in ops if o.get("unseen")]
    elif op_split != "all":
        raise ValueError(f"Unknown op_split={op_split!r}")

    dev = torch.device(device) if device is not None else torch.device("cpu")
    base_key = None
    if ops:
        for cand_k in ("base_static_60", "base_static", "base_static_45", "base_static_43", "base_static_26"):
            if cand_k in ops[0]:
                base_key = cand_k
                break
    if base_key is not None:
        base_static = torch.tensor(
            [_pad_or_trim(o[base_key], OP_STATIC_DIM) for o in ops],
            dtype=torch.float32,
            device=dev,
        )
    else:
        base_static = torch.tensor(
            [_pad_or_trim(o["op_static_by_skill"][int(o.get("default_skill", 0))], OP_STATIC_DIM) for o in ops],
            dtype=torch.float32,
            device=dev,
        )
    op_static_by_skill = torch.tensor(
        [[_pad_or_trim(s, OP_STATIC_DIM) for s in o["op_static_by_skill"]] for o in ops],
        dtype=torch.float32,
        device=dev,
    )
    skill_feats = torch.tensor(
        [[_pad_or_trim(s, SKILL_FEAT_DIM) for s in o["skill_feats"]] for o in ops],
        dtype=torch.float32,
        device=dev,
    )
    skill_mask = torch.tensor([o["skill_mask"] for o in ops], dtype=torch.float32, device=dev)
    default_skill = torch.tensor([o["default_skill"] for o in ops], dtype=torch.long, device=dev)

    M = len(ops)
    if ops and ("range_grids" in ops[0] or "range_grid_by_skill" in ops[0]):
        rg_key = "range_grids" if "range_grids" in ops[0] else "range_grid_by_skill"
        range_grids = torch.tensor(
            [o[rg_key] for o in ops], dtype=torch.uint8, device=dev
        ).reshape(M, MAX_SKILLS, RANGE_CH, RANGE_H, RANGE_W)
    else:
        range_grids = torch.zeros((M, MAX_SKILLS, RANGE_CH, RANGE_H, RANGE_W), dtype=torch.uint8, device=dev)

    role_cov_by_skill = extract_role_cov_vec(op_static_by_skill)

    return {
        "op_ids": [o["id"] for o in ops],
        "op_names": [o.get("name", o["id"]) for o in ops],
        "rarities": [o.get("rarity", 0) for o in ops],
        "professions": [o.get("profession", "") for o in ops],
        "unlocked_skills": [o.get("unlocked_skills", []) for o in ops],
        "base_static": base_static,                # [M, 60]
        "op_static_by_skill": op_static_by_skill,  # [M, 3, 60]
        "skill_feats": skill_feats,                # [M, 3, 32]
        "skill_mask": skill_mask,                  # [M, 3]
        "range_grids": range_grids,                # [M, 3, 2, 9, 11] uint8
        "role_cov_by_skill": role_cov_by_skill,    # [M, 3, 10]
        "default_skill": default_skill,            # [M]
        "stats": data.get("stats", {}),
    }
