"""V10/V9b Micro-Ablation Model Variants on V9-Mini (~10-14M params).

All arms share the EXACT same combat backbone, Route-DAG pair_bias, 8F+8S Continuous Leaky GRU,
Frame-Gated Aux-Loss-Free MoE, and actor heads -> 100% identical ONNX mobile latency (0.0 ms overhead)!

Arms:
  - arm0_mse_baseline:   Scalar MSE Critic MLP (Linear(d, d//2) -> SiLU -> Linear(d//2, 1))
  - arm0b_v9a1_symlog2h: Exact V9a-1 SymlogTwoHotValueHead (129 bins, symlog [-4, 4])
  - arm1_hl_gauss:       51-bin HL-Gauss Categorical Distributional Critic (Farebrother et al. ICML 2024)
                         (v_min=-12.0, v_max=+12.0, n_bins=51, sigma=0.75 * bin_width)
  - arm2_hl_gauss_aux:   Arm 1 + Training-Only Tactical Auxiliary Heads on recurrent latent summary
                         (win BCE, leak-occurred BCE, final remaining-enemy MSE; weight 0.15)
"""
from __future__ import annotations

import math
import os
import sys

import torch
import torch.nn as nn
import torch.nn.functional as F

RL_LAB_V9_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "rl_lab_v9")
if RL_LAB_V9_DIR not in sys.path:
    sys.path.insert(0, RL_LAB_V9_DIR)

from model_v9 import (  # noqa: E402
    CommanderV9Policy,
    CombatONNXWrapperV9,
    SymlogTwoHotValueHead,
    GRID_CH,
    SQUAD_DIM,
    GLOBAL_DIM,
    ENTITY_DIM,
    EVENT_DIM,
    DIR_GEOM_DIMS,
)


V9_MINI_CFG = dict(
    d_model=256,
    n_heads=4,
    stem_ch=128,
    n_grid_sa=2,
    n_latents=16,
    n_layers=6,
    n_routed=8,
    d_ff_dense=512,
    d_ff_shared=256,
    d_ff_moe=384,
)


class ScalarMSEValueHead(nn.Module):
    """Standard scalar MSE Critic MLP matching the exact trunk capacity of distributional critics."""

    def __init__(self, d_model: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.SiLU(),
            nn.Linear(d_model // 2, 1),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, h: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        out = self.net(h).float()  # [B, 1]
        return out.squeeze(-1), out

    def _per_elem_loss(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        pred = logits.float().squeeze(-1)
        return (pred - target.float()).pow(2)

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


class HLGaussValueHead(nn.Module):
    """51-bin HL-Gauss Categorical Distributional Critic (Farebrother et al., ICML 2024 'Stop Regressing').

    - Uniform bin edges spanning [v_min, v_max] with `n_bins` bins (`bin_width = (v_max - v_min) / n_bins`).
    - Gaussian-smoothed target distribution via exact `torch.special.erf` CDF differences over bin edges,
      renormalized over the truncated support [v_min, v_max] so probabilities sum strictly to 1.0.
    - Expected value `sum(softmax(logits) * bin_centers)` used directly for GAE and explained variance.
    """

    def __init__(
        self,
        d_model: int,
        n_bins: int = 51,
        v_min: float = -12.0,
        v_max: float = 12.0,
        sigma_ratio: float = 0.75,
        final_orth_gain: float = 0.0,
    ):
        super().__init__()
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
            nn.Linear(d_model, d_model // 2),
            nn.SiLU(),
            nn.Linear(d_model // 2, self.n_bins),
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
        """Compute truncated Gaussian bin probabilities via exact erf CDF differences."""
        y = torch.clamp(target.float(), self.v_min, self.v_max).unsqueeze(-1)  # [..., 1]
        denom = math.sqrt(2.0) * self.sigma
        cdf_evals = torch.special.erf((self.edges.float() - y) / denom)       # [..., n_bins + 1]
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


class TacticalAuxHead(nn.Module):
    """Training-only tactical auxiliary heads on the 8F+8S recurrent latent summary (0.0 ms ONNX cost).

    Predicts from `[mem_fast_mean, mem_slow_mean]` ([B, 2 * d_model]):
      - ch0: episode final win logit (BCE)
      - ch1: episode leak-occurred logit (BCE)
      - ch2: final remaining enemy fraction logit -> sigmoid in [0, 1] (MSE)
    """

    def __init__(self, d_model: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(2 * d_model, d_model),
            nn.SiLU(),
            nn.Linear(d_model, 3),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, mem_n: torch.Tensor, n_fast: int = 8) -> torch.Tensor:
        # mem_n: [B, 16, d_model] post-(mem_norm + mem_sa) recurrent latent state
        fast_sum = mem_n[:, :n_fast].mean(dim=1)
        slow_sum = mem_n[:, n_fast:].mean(dim=1)
        feat = torch.cat([fast_sum, slow_sum], dim=-1)
        return self.net(feat).float()


class CommanderV9MiniAblation(CommanderV9Policy):
    """V9-Mini (~11M total / ~8.5M combat) with pluggable Critic & optional training-only Aux heads."""

    def __init__(
        self,
        critic_type: str = "hl_gauss",
        use_aux: bool = False,
        hl_bins: int = 51,
        hl_vmin: float = -12.0,
        hl_vmax: float = 12.0,
        hl_sigma_ratio: float = 0.75,
        critic_final_orth_gain: float = 0.0,
        **overrides,
    ):
        cfg = dict(V9_MINI_CFG)
        cfg.update(overrides)
        super().__init__(**cfg)
        self.critic_type = critic_type
        self.use_aux = bool(use_aux)

        if critic_type == "mse":
            self.value_head = ScalarMSEValueHead(self.d_model)
        elif critic_type == "hl_gauss":
            self.value_head = HLGaussValueHead(
                self.d_model,
                n_bins=hl_bins,
                v_min=hl_vmin,
                v_max=hl_vmax,
                sigma_ratio=hl_sigma_ratio,
                final_orth_gain=critic_final_orth_gain,
            )
        elif critic_type == "symlog_twohot":
            self.value_head = SymlogTwoHotValueHead(self.d_model, n_bins=129, v_min=-4.0, v_max=4.0)
        else:
            raise ValueError(f"Unknown critic_type: {critic_type}")

        self.aux_head = TacticalAuxHead(self.d_model) if self.use_aux else None

    def _apply_memory_proj_with_summary(
        self,
        h_glob: torch.Tensor,
        h_squad: torch.Tensor,
        mem_fp32: torch.Tensor,
    ):
        mem_n = self.mem_norm(mem_fp32).to(h_glob.dtype)
        mem_n = mem_n + self.mem_sa(mem_n, mem_n, None)
        h_glob = h_glob + torch.tanh(self.mem_glob_gate).to(h_glob.dtype) * self.mem_to_glob(mem_n.mean(dim=1))
        sq_mem = self.mem_squad_attn(h_squad, mem_n, None)
        h_squad = h_squad + torch.tanh(self.mem_squad_gate).to(h_squad.dtype) * sq_mem
        aux_logits = self.aux_head(mem_n, n_fast=self.mem_gru.n_fast) if self.aux_head is not None else None
        return h_glob, h_squad, aux_logits

    def eval_chunk_ablation(
        self,
        obs_seq: dict,
        act_seq: torch.Tensor,
        done_seq: torch.Tensor,
        h_init: torch.Tensor,
        return_h_pre: bool = False,
    ):
        """Identical to CommanderV9Policy.eval_chunk, also returning training-only aux_logits [C, Bc, 3] or None."""
        C, Bc = act_seq.shape[0], act_seq.shape[1]
        CB = C * Bc
        H, W = obs_seq["grid"].shape[-2], obs_seq["grid"].shape[-1]

        stage_idx_seq = obs_seq.get("stage_idx")
        si_flat = stage_idx_seq.reshape(CB) if stage_idx_seq is not None else None
        h_glob_f, h_squad_f, h_grid_f, h_lat_f, fw_logits_f, moe_counts = self._backbone_tensors(
            obs_seq["grid"].reshape(CB, GRID_CH, H, W),
            obs_seq["squad"].reshape(CB, self.n_slots, SQUAD_DIM),
            obs_seq["global"].reshape(CB, GLOBAL_DIM),
            obs_seq["entities"].reshape(CB, self.n_entities, ENTITY_DIM),
            obs_seq["entity_tiles"].reshape(CB, self.n_entities),
            obs_seq["events"].reshape(CB, self.n_events, EVENT_DIM),
            obs_seq["event_tiles"].reshape(CB, self.n_events),
            si_flat,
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

        h_glob_f, h_squad_f, aux_logits_f = self._apply_memory_proj_with_summary(h_glob_f, h_squad_f, all_mem)

        _, logp, ent, val, v_logits, risk_logits, lp_a5, lp_sl, lp_td, a5_l, sl_l, td_l = self._heads_tensors(
            h_glob_f, h_squad_f, h_grid_f,
            obs_seq["mask_type"].reshape(CB, 4),
            obs_seq["mask_slot"].reshape(CB, 4, self.n_slots),
            obs_seq["mask_tile"].reshape(CB, self.n_slots, H * W),
            obs_seq["dir_bias"].reshape(CB, *obs_seq["dir_bias"].shape[2:]),
            actions=act_seq.reshape(CB, 4),
            deterministic=False,
        )
        aux_seq = aux_logits_f.view(C, Bc, 3) if aux_logits_f is not None else None
        out = (
            logp.view(C, Bc),
            ent.view(C, Bc),
            val.view(C, Bc),
            v_logits.view(C, Bc, -1),
            risk_logits.view(C, Bc, 2),
            fw_logits_f.view(C, Bc, 6),
            moe_counts,
            (
                lp_a5.view(C, Bc),
                lp_sl.view(C, Bc),
                lp_td.view(C, Bc),
                a5_l.view(C, Bc, 5),
                sl_l.view(C, Bc, self.n_slots),
                td_l.view(C, Bc, -1),
            ),
            h.detach(),
            aux_seq,
        )
        if return_h_pre:
            return (*out, h_pre_all.detach())
        return out


def verify_ablation_models() -> dict:
    """Self-test HL-Gauss math, param counts, and exact 0.0 ms ONNX combat parity across all arms."""
    hl = HLGaussValueHead(256, n_bins=51, v_min=-12.0, v_max=12.0, sigma_ratio=0.75)
    ys = torch.linspace(-15.0, 15.0, 61)
    probs = hl.target_probs(ys)
    prob_sum_err = (probs.sum(dim=-1) - 1.0).abs().max().item()
    assert prob_sum_err < 1e-5, f"HL-Gauss probs do not sum to 1: err={prob_sum_err}"
    assert (probs >= 0.0).all(), "HL-Gauss negative prob!"

    # Interior targets should reconstruct their exact scalar value via expected value!
    ys_int = torch.linspace(-10.0, 10.0, 41)
    p_int = hl.target_probs(ys_int)
    ev_int = (p_int * hl.centers).sum(dim=-1)
    int_err = (ev_int - ys_int).abs().max().item()
    assert int_err < 1e-3, f"HL-Gauss interior expectation error too high: {int_err}"

    # Verify uniform init produces exact 0.0 value
    v0, l0 = hl(torch.randn(4, 256))
    assert v0.abs().max().item() < 1e-6, f"HL-Gauss init value != 0: {v0}"

    # Verify parameter counts & ONNX combat parity across arms
    arms = {
        "arm0_mse": CommanderV9MiniAblation(critic_type="mse", use_aux=False),
        "arm0b_symlog2h": CommanderV9MiniAblation(critic_type="symlog_twohot", use_aux=False),
        "arm1_hl_gauss": CommanderV9MiniAblation(critic_type="hl_gauss", use_aux=False),
        "arm2_hl_gauss_aux": CommanderV9MiniAblation(critic_type="hl_gauss", use_aux=True),
    }
    stats = {}
    onnx_param_counts = set()
    for name, m in arms.items():
        for p in m.draft_head.parameters():
            p.requires_grad_(False)
        n_total = sum(p.numel() for p in m.parameters())
        n_combat = sum(p.numel() for p in m.parameters() if p.requires_grad)
        n_critic = sum(p.numel() for p in m.value_head.parameters())
        n_aux = sum(p.numel() for p in m.aux_head.parameters()) if m.aux_head is not None else 0
        # ONNX exported combat parameters exclude draft_head, value_head, aux_head, future_wave_head
        n_onnx_combat = n_combat - n_critic - n_aux - sum(p.numel() for p in m.future_wave_head.parameters())
        onnx_param_counts.add(n_onnx_combat)
        stats[name] = {
            "total_M": round(n_total / 1e6, 3),
            "combat_train_M": round(n_combat / 1e6, 3),
            "onnx_combat_M": round(n_onnx_combat / 1e6, 3),
            "critic_K": round(n_critic / 1e3, 2),
            "aux_K": round(n_aux / 1e3, 2),
        }
    assert len(onnx_param_counts) == 1, f"ONNX combat param counts diverged: {onnx_param_counts}"

    # Verify CombatONNXWrapperV9 forward runs with zero reference to value_head or aux_head
    m_aux = arms["arm2_hl_gauss_aux"].eval()
    m_aux.set_mobile_export(True)
    wrap = CombatONNXWrapperV9(m_aux)
    with torch.no_grad():
        g = torch.zeros(1, GRID_CH, 10, 14); g[:, 0] = 1.0
        out = wrap(
            g, torch.zeros(1, 8, SQUAD_DIM), torch.zeros(1, GLOBAL_DIM),
            torch.zeros(1, 8, ENTITY_DIM), torch.zeros(1, 8, dtype=torch.int16),
            torch.zeros(1, 64, EVENT_DIM), torch.zeros(1, 64, dtype=torch.int16),
            torch.ones(1, 4), torch.ones(1, 4, 8), torch.ones(1, 8, 140),
            torch.zeros(1, 8, 140, 4, DIR_GEOM_DIMS),
            m_aux.init_memory(1, torch.device("cpu")),
            torch.zeros(1, 140, 140, 4),
        )
        assert len(out) == 4 and out[0].shape == (1, 5)
    return {
        "hl_prob_sum_err": prob_sum_err,
        "hl_interior_ev_err": int_err,
        "arms_params": stats,
    }


if __name__ == "__main__":
    import json
    print(json.dumps(verify_ablation_models(), indent=2))
