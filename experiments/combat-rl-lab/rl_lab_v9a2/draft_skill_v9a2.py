"""V9a-2 Joint Operator + Skill Squad Drafter (`DraftSkillHeadV9a2`).

Extends V9a-1's `DraftHeadV9ISAB` (O(M) ISAB-16) to autoregressively draft 8 pairs
`(op_i, skill_j)` via 2-stage factorized decoding per slot:
  Stage 1: Pick `op_i` from candidate roster (O(M) ISAB-16 over operator + skill-kit summaries).
  Stage 2: Pick `skill_j in {0, 1, 2}` conditioned on `op_i`, already-picked `(op, skill)` squad
           embeddings, and stage Route-DAG + preview + Try-2 event context.

Key invariants:
  - Strict `skill_mask [B, M, 3]` enforcement (never picks locked or non-existent skills:
    3★ has 1 skill, 4★/5★/E1-6★ have 2 skills, E2-6★ has 3 skills; masked logits = -1e4 -> prob = 0.0).
  - Seamless compatibility with `CommanderV9Policy`: `populate_squad_static_features` gathers the
    exact 26-dim skill-specific `op_static_26` into `squad[B, 8, 37]` (`[:, :, :26]`).
  - Weight-transferable from V9a-1 `DraftHeadV9ISAB` via `load_from_v9a1_draft_head()`.
  - Full `ExportSafeMHA` compatibility (`set_mobile_export(True/False)`).
"""
import json
import math
import os
import sys
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Categorical

# Allow importing V9a-1 primitives without modifying the git workspace or rl_lab_v9
_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_V9_DIR = os.path.abspath(os.path.join(_THIS_DIR, "..", "rl_lab_v9"))
if _V9_DIR not in sys.path:
    sys.path.insert(0, _V9_DIR)

from model_v9 import (  # noqa: E402
    CommanderV9Policy,
    DraftHeadV9ISAB,
    DenseFFN,
    ExportSafeMHA,
    masked_logits,
    OP_STATIC_DIM,
    SQUAD_DIM,
    STAGE_PREVIEW_DIM,
    DRAFT_PERF_DIM,
)

MAX_SKILLS = 3
SKILL_FEAT_DIM = 24
N_SLOTS = 8


class DraftSkillHeadV9a2(DraftHeadV9ISAB):
    """O(M) ISAB-16 Joint `(op_i, skill_j)` Autoregressive Drafter extending `DraftHeadV9ISAB`.

    Parameter budget: adds only lightweight per-skill encoder, operator-skill kit fusion,
    and Stage-2 skill pointer decoder on top of `DraftHeadV9ISAB`'s O(M) ISAB-16 backbone.
    """

    def __init__(
        self,
        d_model: int = 448,
        n_heads: int = 7,
        k_latents: int = 16,
        skill_feat_dim: int = SKILL_FEAT_DIM,
        max_skills: int = MAX_SKILLS,
    ):
        super().__init__(d_model=d_model, n_heads=n_heads, k_latents=k_latents)
        self.skill_feat_dim = skill_feat_dim
        self.max_skills = max_skills

        # Per-skill encoder: maps [B, M, 3, D_sk] -> [B, M, 3, D]
        self.skill_enc = nn.Sequential(
            nn.Linear(skill_feat_dim, d_model),
            nn.LayerNorm(d_model),
            nn.SiLU(),
            nn.Linear(d_model, d_model),
        )
        # Learnable skill-slot positional embedding (S1 / S2 / S3 identity prior)
        self.skill_slot_emb = nn.Parameter(torch.randn(1, 1, max_skills, d_model) * 0.02)

        # Fuse masked mean of an operator's unlocked skills into its pre-ISAB candidate token.
        # Small-gain residual projection so warm-starting from V9a-1 starts smoothly while keeping
        # immediate step-0 gradient flow through LayerNorm.
        self.op_skill_summary_proj = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, d_model),
        )
        nn.init.normal_(self.op_skill_summary_proj[-1].weight, mean=0.0, std=0.01)
        nn.init.zeros_(self.op_skill_summary_proj[-1].bias)

        # Contextualize each (op_i, skill_j) embedding with the post-ISAB, post-RouteDAG operator token hc
        self.skill_ctx_fuse = nn.Sequential(
            nn.Linear(d_model * 2, d_model),
            nn.LayerNorm(d_model),
            nn.SiLU(),
            nn.Linear(d_model, d_model),
        )
        self.skill_out_norm = nn.LayerNorm(d_model)

        # Stage-2 Skill Decoder: conditioned on (q_step [squad + Route-DAG ctx], chosen h_op)
        self.skill_q_fuse = nn.Sequential(
            nn.Linear(d_model * 2, d_model),
            nn.LayerNorm(d_model),
            nn.SiLU(),
            nn.Linear(d_model, d_model),
        )
        self.skill_ptr_q = nn.Linear(d_model, d_model)
        self.skill_ptr_k = nn.Linear(d_model, d_model)
        self.skill_direct_bias = nn.Linear(d_model, 1, bias=False)

    @torch.no_grad()
    def load_from_v9a1_draft_head(self, src: DraftHeadV9ISAB) -> tuple[list[str], list[str]]:
        """Warm-start all shared ISAB-16 / context / operator-pointer weights from a V9a-1 `DraftHeadV9ISAB`."""
        incompatible = self.load_state_dict(src.state_dict(), strict=False)
        return list(incompatible.missing_keys), list(incompatible.unexpected_keys)

    def encode_context_with_skills(
        self,
        h_grid0: torch.Tensor,
        grid_valid: torch.Tensor,
        stage_preview: torch.Tensor,
        cand_feats: torch.Tensor,
        cand_valid: torch.Tensor,
        skill_feats: torch.Tensor,
        skill_mask: torch.Tensor,
        h_ev: torch.Tensor | None = None,
        safe_ev_valid: torch.Tensor | None = None,
        has_ev: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Encode stage (Route-DAG grid + preview + optional Try-2 events) and M candidates with 3 skill slots.

        Args:
            h_grid0: [B, T, D] from `CommanderV9Policy.encode_grid_only(grid0, stage_idx, pair_bias)`
            grid_valid: [B, T]
            stage_preview: [B, 8]
            cand_feats: [B, M, 30] (26 base op static + 4 draft perf)
            cand_valid: [B, M] (1.0 valid op, 0.0 pad)
            skill_feats: [B, M, 3, 24]
            skill_mask: [B, M, 3] (1.0 unlocked skill, 0.0 invalid/locked)

        Returns:
            h_cand: [B, M, D] contextualized operator tokens
            h_skills: [B, M, 3, D] contextualized (op, skill) pair tokens (zeroed where skill_mask==0)
            ctx: [B, 21, D] stage + Route-DAG map + optional event context tokens
        """
        B, M, _ = cand_feats.shape
        dt = h_grid0.dtype

        # 1. Stage / Route-DAG / Try-2 Event Context (exact V9a-1 layout: [1 + 16 + 4 = 21, D])
        h_map = self.map_pool_norm(
            self.map_pool_attn(self.map_pool_q.expand(B, -1, -1).to(dt), h_grid0, grid_valid)
        )
        h_prev = self.preview_enc(stage_preview.to(dt)).unsqueeze(1)
        if h_ev is not None and safe_ev_valid is not None and has_ev is not None:
            h_ev_p = self.ev_pool_norm(
                self.ev_pool_attn(self.ev_pool_q.expand(B, -1, -1).to(dt), h_ev, safe_ev_valid)
            )
            h_ev_p = h_ev_p * has_ev.view(B, 1, 1).to(dt)
            ctx = torch.cat([h_prev, h_map, h_ev_p], dim=1)
            ev_on = has_ev.view(B, 1).to(dt).expand(B, 4)
        else:
            ctx = torch.cat([h_prev, h_map, h_map.new_zeros((B, 4, self.d_model))], dim=1)
            ev_on = h_map.new_zeros((B, 4))
        ctx_valid = torch.cat([h_map.new_ones((B, 17)), ev_on], dim=1)

        # 2. Encode per-skill slots and pool valid kit into candidate operator representation
        sm = (skill_mask.to(dt) * cand_valid.to(dt).unsqueeze(-1))  # [B, M, 3]
        h_sk_raw = (self.skill_enc(skill_feats.to(dt)) + self.skill_slot_emb.to(dt)) * sm.unsqueeze(-1)
        sk_denom = sm.sum(dim=2, keepdim=True).clamp(min=1.0)
        sk_summary = h_sk_raw.sum(dim=2) / sk_denom  # [B, M, D]

        hc = self.cand_enc(cand_feats.to(dt)) + self.op_skill_summary_proj(sk_summary)
        hc = hc * cand_valid.to(dt).unsqueeze(-1)

        # 3. O(M * K) ISAB-16 over the M candidate operators
        ind = self.roster_latents.expand(B, -1, -1).to(dt)
        ind = ind + self.isab_pool_attn(ind, self.isab_pool_norm_kv(hc), cand_valid)
        f_ind, _ = self.isab_ind_ffn(self.isab_ind_norm(ind))
        ind = ind + f_ind
        hc = hc + self.isab_bcast_attn(self.isab_bcast_norm_q(hc), self.isab_bcast_norm_kv(ind), None)

        # 4. Cross-attend candidates to stage Route-DAG + preview + event context
        hc = hc + self.cand_ctx_attn(self.cand_ctx_norm_q(hc), self.cand_ctx_norm_kv(ctx), ctx_valid)
        f2, _ = self.cand_ffn2(self.cand_ffn2_norm(hc))
        h_cand = self.cand_out_norm(hc + f2) * cand_valid.to(dt).unsqueeze(-1)

        # 5. Contextualize each (op_i, skill_j) token with h_cand[op_i]
        hc_exp = h_cand.unsqueeze(2).expand(B, M, self.max_skills, self.d_model)
        h_skills = self.skill_out_norm(
            h_sk_raw + self.skill_ctx_fuse(torch.cat([hc_exp, h_sk_raw], dim=-1))
        ) * sm.unsqueeze(-1)
        return h_cand, h_skills, ctx

    def _decode_step_query(
        self,
        ctx_tokens: torch.Tensor,
        selected_embs: torch.Tensor,
        selected_valid: torch.Tensor,
    ) -> torch.Tensor:
        """Compute autoregressive slot query `q_step [B, D]` from already-picked `(op, skill)` + `ctx`."""
        B = ctx_tokens.shape[0]
        dt = ctx_tokens.dtype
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
        return q.squeeze(1)

    def step_op_logits(
        self,
        h_cand: torch.Tensor,
        ctx_tokens: torch.Tensor,
        selected_embs: torch.Tensor,
        selected_valid: torch.Tensor,
        avail_op_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Stage 1 of slot decoding: pointer logits over remaining operators + cached `q_step`."""
        q_step = self._decode_step_query(ctx_tokens, selected_embs, selected_valid)
        pq = self.ptr_q(q_step)
        pk = self.ptr_k(h_cand)
        raw_op = torch.einsum("bd,bmd->bm", pq, pk) / math.sqrt(self.d_model)
        return masked_logits(raw_op, avail_op_mask), q_step

    def step_skill_logits(
        self,
        h_cand: torch.Tensor,
        h_skills: torch.Tensor,
        skill_mask: torch.Tensor,
        q_step: torch.Tensor,
        chosen_op_idx: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Stage 2 of slot decoding: pick `skill_j in {0, 1, 2}` for `chosen_op_idx`.

        Conditioned on:
          - `chosen_op_idx`'s contextual operator embedding `h_cand[b, op_i]`
          - `q_step` (which incorporates already-picked `(op, skill)` squad context + Route-DAG stage ctx)
          - `h_skills[b, op_i]` (contextualized 3 skill embeddings for that operator)
        Strictly masked by `skill_mask[b, op_i]`.

        Returns:
            skill_logits: [B, 3] (FP32, masked with -1e4 -> prob == 0.0 on invalid skills)
            op_skill_embs: [B, 3, D] gathered skill embeddings for `chosen_op_idx`
        """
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
        sq = self.skill_ptr_q(q_sk)
        sk = self.skill_ptr_k(op_skill_embs)
        raw_sk = (
            torch.einsum("bd,bsd->bs", sq, sk) / math.sqrt(D)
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
        target_ops: torch.Tensor | None = None,
        target_skills: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Autoregressively draft (or teacher-force evaluate) `n_slots=8` `(op_i, skill_j)` pairs.

        Enforces:
          1. No duplicate operators (each selected `op_i` is immediately masked out of `avail_op_mask`).
          2. Only operators with `cand_valid == 1` AND `skill_mask.sum(-1) > 0.5` can be picked.
          3. Strict `skill_mask` enforcement on every slot.
        """
        B, M, D = h_cand.shape
        device = h_cand.device
        dt = h_cand.dtype
        b_idx = torch.arange(B, device=device)

        has_valid_skill = (skill_mask.sum(dim=-1) > 0.5).to(cand_valid.dtype)
        avail_op = (cand_valid * has_valid_skill).clone()

        selected_embs = torch.zeros((B, n_slots, D), device=device, dtype=dt)
        selected_valid = torch.zeros((B, n_slots), device=device, dtype=dt)

        op_indices = []
        skill_indices = []
        op_log_probs = []
        skill_log_probs = []
        op_entropies = []
        skill_entropies = []
        all_op_logits = []
        all_skill_logits = []

        for t in range(n_slots):
            op_logits, q_step = self.step_op_logits(
                h_cand, ctx_tokens, selected_embs, selected_valid, avail_op
            )
            lsm_op = F.log_softmax(op_logits, dim=-1)
            if target_ops is not None:
                a_op = target_ops[:, t].long()
            elif deterministic:
                a_op = op_logits.argmax(dim=-1)
            else:
                a_op = Categorical(logits=op_logits).sample()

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
                a_sk = Categorical(logits=sk_logits).sample()

            lp_sk = lsm_sk.gather(-1, a_sk.unsqueeze(-1)).squeeze(-1)
            ent_sk = -(lsm_sk.exp() * lsm_sk).sum(dim=-1)

            # Update autoregressive squad memory with the chosen (op_i, skill_j) pair embedding!
            chosen_pair_emb = op_skill_embs[b_idx, a_sk]  # [B, D]
            selected_embs = selected_embs.clone()
            selected_valid = selected_valid.clone()
            selected_embs[:, t, :] = chosen_pair_emb
            selected_valid[:, t] = 1.0

            # Mask chosen operator out so it cannot be picked twice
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

        op_idx_t = torch.stack(op_indices, dim=1)          # [B, 8]
        sk_idx_t = torch.stack(skill_indices, dim=1)       # [B, 8]
        op_lp_t = torch.stack(op_log_probs, dim=1)         # [B, 8]
        sk_lp_t = torch.stack(skill_log_probs, dim=1)      # [B, 8]
        op_ent_t = torch.stack(op_entropies, dim=1)        # [B, 8]
        sk_ent_t = torch.stack(skill_entropies, dim=1)     # [B, 8]

        return {
            "op_idx": op_idx_t,
            "skill_idx": sk_idx_t,
            "op_log_probs": op_lp_t,
            "skill_log_probs": sk_lp_t,
            "total_log_prob": (op_lp_t + sk_lp_t).sum(dim=-1),
            "op_entropy": op_ent_t.sum(dim=-1),
            "skill_entropy": sk_ent_t.sum(dim=-1),
            "total_entropy": (op_ent_t + sk_ent_t).sum(dim=-1),
            "op_logits": torch.stack(all_op_logits, dim=1),        # [B, 8, M]
            "skill_logits": torch.stack(all_skill_logits, dim=1),  # [B, 8, 3]
        }

    def set_mobile_export(self, enabled: bool):
        for m in self.modules():
            if isinstance(m, ExportSafeMHA):
                m.mobile_export = enabled


def populate_squad_static_features(
    op_static_by_skill: torch.Tensor,
    op_idx: torch.Tensor,
    skill_idx: torch.Tensor,
    squad_dyn: torch.Tensor | None = None,
) -> torch.Tensor:
    """Populate `squad[B, 8, 37]` from selected `(op_i, skill_j)` pairs for `CommanderV9Policy`.

    Args:
        op_static_by_skill: `[M, 3, 26]` or `[B, M, 3, 26]` extracted from `ops_skills_v9a2.json`
        op_idx: `[B, 8]` long tensor of chosen operator indices
        skill_idx: `[B, 8]` long tensor of chosen skill indices in `{0, 1, 2}`
        squad_dyn: optional `[B, 8, 11]` dynamic battle features (defaults to zeros)

    Returns:
        squad: `[B, 8, 37]` ready for `CommanderV9Policy.act_step()` / `eval_chunk()`.
    """
    B, K = op_idx.shape
    if op_static_by_skill.ndim == 3:
        # [M, 3, 26] -> directly index with [B, 8]
        static_26 = op_static_by_skill[op_idx.long(), skill_idx.long()]  # [B, 8, 26]
    elif op_static_by_skill.ndim == 4:
        b_idx = torch.arange(B, device=op_idx.device).unsqueeze(1).expand(B, K)
        static_26 = op_static_by_skill[b_idx, op_idx.long(), skill_idx.long()]  # [B, 8, 26]
    else:
        raise ValueError(f"Expected op_static_by_skill ndim 3 or 4, got {op_static_by_skill.ndim}")

    assert static_26.shape == (B, K, OP_STATIC_DIM), f"Unexpected static shape {static_26.shape}"
    dyn_dim = SQUAD_DIM - OP_STATIC_DIM
    if squad_dyn is None:
        dyn = torch.zeros((B, K, dyn_dim), device=static_26.device, dtype=static_26.dtype)
    else:
        assert squad_dyn.shape == (B, K, dyn_dim), f"Expected squad_dyn {(B, K, dyn_dim)}, got {squad_dyn.shape}"
        dyn = squad_dyn.to(device=static_26.device, dtype=static_26.dtype)
    return torch.cat([static_26, dyn], dim=-1)


def draft_encode_with_policy(
    policy: CommanderV9Policy,
    draft_skill_head: DraftSkillHeadV9a2,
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
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Run `CommanderV9Policy`'s Route-DAG `encode_grid_only` + `encode_events` into `DraftSkillHeadV9a2`."""
    h_grid0, grid_valid, tpos = policy.encode_grid_only(grid0, stage_idx=stage_idx, pair_bias=pair_bias)
    h_ev = safe_ev_valid = has_ev = None
    if events is not None and event_tiles is not None:
        t_zero = torch.zeros((grid0.shape[0],), device=grid0.device, dtype=grid0.dtype)
        h_ev, safe_ev_valid, has_ev = policy.encode_events(events, event_tiles, t_zero, tpos)
    return draft_skill_head.encode_context_with_skills(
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


def load_ops_skills_tensors(
    json_path: str,
    op_split: str = "all",
    device: torch.device | str | None = None,
) -> dict:
    """Load `ops_skills_v9a2.json` directly into PyTorch tensors ready for `DraftSkillHeadV9a2`."""
    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    ops = data["operators"]
    if op_split == "train":
        ops = [o for o in ops if not o["unseen"]]
    elif op_split == "unseen":
        ops = [o for o in ops if o["unseen"]]
    elif op_split != "all":
        raise ValueError(f"Unknown op_split={op_split!r}")

    dev = torch.device(device) if device is not None else torch.device("cpu")
    base_static_26 = torch.tensor([o["base_static_26"] for o in ops], dtype=torch.float32, device=dev)
    op_static_by_skill = torch.tensor([o["op_static_by_skill"] for o in ops], dtype=torch.float32, device=dev)
    skill_feats = torch.tensor([o["skill_feats"] for o in ops], dtype=torch.float32, device=dev)
    skill_mask = torch.tensor([o["skill_mask"] for o in ops], dtype=torch.float32, device=dev)
    default_skill = torch.tensor([o["default_skill"] for o in ops], dtype=torch.long, device=dev)

    return {
        "op_ids": [o["id"] for o in ops],
        "op_names": [o["name"] for o in ops],
        "rarities": [o["rarity"] for o in ops],
        "unlocked_skills": [o["unlocked_skills"] for o in ops],
        "base_static_26": base_static_26,          # [M, 26]
        "op_static_by_skill": op_static_by_skill,  # [M, 3, 26]
        "skill_feats": skill_feats,                # [M, 3, 24]
        "skill_mask": skill_mask,                  # [M, 3]
        "default_skill": default_skill,            # [M]
        "stats": data["stats"],
    }
