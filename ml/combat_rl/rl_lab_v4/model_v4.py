"""V4 Scaling Law Models (3x2 Matrix): perceiver_dense, perceiver_condmoe, loop_condmoe across Small (~5M) & Large (~25-35M).
Includes 6-dim Range-Aware Geometry for BOTH Tile and Dir pointer heads (for zero-shot unseen operators like Ifrit!).
"""
import math
import random
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Categorical


def _masked_logits(logits: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    logits = logits.float()
    valid_any = mask.sum(dim=-1, keepdim=True) > 0.5
    safe_mask = torch.where(valid_any, mask > 0.5, torch.ones_like(mask, dtype=torch.bool))
    return logits.masked_fill(~safe_mask, -1e9)


def build_2d_sincos_pos(H: int, W: int, d: int) -> torch.Tensor:
    assert d % 4 == 0
    half, quarter = d // 2, d // 4
    omega = torch.exp(torch.arange(quarter, dtype=torch.float32) * (-math.log(10000.0) / quarter))
    ys = torch.arange(H, dtype=torch.float32).unsqueeze(1) * omega.unsqueeze(0)
    xs = torch.arange(W, dtype=torch.float32).unsqueeze(1) * omega.unsqueeze(0)
    pe_y = torch.cat([torch.sin(ys), torch.cos(ys)], dim=-1)
    pe_x = torch.cat([torch.sin(xs), torch.cos(xs)], dim=-1)
    grid = torch.cat([pe_y[:, None, :].expand(H, W, half), pe_x[None, :, :].expand(H, W, half)], dim=-1)
    return grid.reshape(1, H * W, d)


class ResBlock2d(nn.Module):
    def __init__(self, ch: int):
        super().__init__()
        self.c1 = nn.Conv2d(ch, ch, 3, padding=1, bias=False)
        self.g1 = nn.GroupNorm(8, ch)
        self.c2 = nn.Conv2d(ch, ch, 3, padding=1, bias=False)
        self.g2 = nn.GroupNorm(8, ch)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.silu(self.g1(self.c1(x)))
        h = self.g2(self.c2(h))
        return F.silu(x + h)


class StateCondMoEFFN(nn.Module):
    """State-Level Dynamic-Weight CondMoE: merges K experts into 1 dense matrix per sample (zero scatter/gather)."""
    def __init__(self, d_model: int, d_hidden: int, n_experts: int = 8, ctx_dim: int | None = None, rank_ratio: float = 0.5):
        super().__init__()
        c_dim = ctx_dim or d_model
        self.base_fc1 = nn.Linear(d_model, d_hidden)
        self.base_fc2 = nn.Linear(d_hidden, d_model)
        self.router = nn.Sequential(nn.Linear(c_dim, d_model // 2), nn.SiLU(), nn.Linear(d_model // 2, n_experts))
        self.r = max(32, int(d_model * rank_ratio))
        self.exp_u = nn.Parameter(torch.empty(n_experts, d_model, self.r))
        self.exp_v = nn.Parameter(torch.empty(n_experts, self.r, d_model))
        for e in range(n_experts):
            nn.init.kaiming_uniform_(self.exp_u[e], a=math.sqrt(5))
            nn.init.zeros_(self.exp_v[e])

    def forward(self, x: torch.Tensor, ctx: torch.Tensor):
        B, L, D = x.shape
        E = self.exp_u.shape[0]
        R = self.r
        alpha = F.softmax(self.router(ctx).float(), dim=-1).to(x.dtype)
        # Single BLAS GEMM + batched bmm (mathematically identical to einsum, avoids strided copies)
        u_eff = (alpha @ self.exp_u.reshape(E, D * R)).view(B, D, R)
        v_eff = (alpha @ self.exp_v.reshape(E, R * D)).view(B, R, D)
        base_out = self.base_fc2(F.gelu(self.base_fc1(x)))
        exp_out = torch.bmm(F.gelu(torch.bmm(x, u_eff)), v_eff)
        return base_out + exp_out, alpha.detach()


class PerceiverBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, use_condmoe: bool = False, n_experts: int = 8, ctx_dim: int | None = None, gated_res: bool = False):
        super().__init__()
        self.use_condmoe = use_condmoe
        self.gated_res = gated_res
        self.norm_q = nn.LayerNorm(d_model)
        self.norm_kv = nn.LayerNorm(d_model)
        self.cross_attn = nn.MultiheadAttention(d_model, n_heads, batch_first=True)
        self.norm_self = nn.LayerNorm(d_model)
        self.self_attn = nn.MultiheadAttention(d_model, n_heads, batch_first=True)
        self.norm_ffn = nn.LayerNorm(d_model)
        if use_condmoe:
            self.ffn = StateCondMoEFFN(d_model, d_hidden=d_model * 2, n_experts=n_experts, ctx_dim=ctx_dim or d_model, rank_ratio=0.5)
        else:
            self.ffn = nn.Sequential(nn.Linear(d_model, d_model * 3), nn.GELU(), nn.Linear(d_model * 3, d_model))
        if gated_res:
            self.res_scale = nn.Parameter(torch.full((3,), 0.25))

    def forward(self, core: torch.Tensor, grid_kv: torch.Tensor, grid_pad_mask: torch.Tensor, ctx: torch.Tensor):
        s0, s1, s2 = (self.res_scale[0], self.res_scale[1], self.res_scale[2]) if self.gated_res else (1.0, 1.0, 1.0)
        ca_out, _ = self.cross_attn(
            self.norm_q(core), self.norm_kv(grid_kv), self.norm_kv(grid_kv),
            key_padding_mask=grid_pad_mask, need_weights=False,
        )
        core = core + s0 * ca_out
        sa_in = self.norm_self(core)
        sa_out, _ = self.self_attn(sa_in, sa_in, sa_in, need_weights=False)
        core = core + s1 * sa_out
        if self.use_condmoe:
            ff_out, alpha = self.ffn(self.norm_ffn(core), ctx)
            return core + s2 * ff_out, alpha
        return core + s2 * self.ffn(self.norm_ffn(core)), None


SCALE_PRESETS = {
    "small": dict(d_model=192, n_heads=6, n_layers=4, n_experts=8, n_latents=8, loop_subblocks=1),
    "large": dict(d_model=384, n_heads=8, n_layers=6, n_experts=12, n_latents=12, loop_subblocks=2),
}


class ScalingGridSquadPolicy(nn.Module):
    def __init__(
        self,
        H: int = 10,
        W: int = 14,
        n_slots: int = 8,
        dir_dims: int = 6,
        arch: str = "perceiver_condmoe",
        scale: str = "small",
    ):
        super().__init__()
        cfg = SCALE_PRESETS[scale]
        d_model = cfg["d_model"]
        n_heads = cfg["n_heads"]
        n_layers = cfg["n_layers"]
        n_experts = cfg["n_experts"]
        n_latents = cfg["n_latents"]
        loop_subblocks = cfg["loop_subblocks"]

        self.H, self.W, self.TILES = H, W, H * W
        self.n_slots, self.n_latents, self.d_model = n_slots, n_latents, d_model
        self.dir_dims = dir_dims
        self.arch, self.scale = arch, scale
        self.is_loop = arch == "loop_condmoe"
        self.train_loops = (2, 3, 4)
        self.eval_loops = 4

        # Spatial stem (3 ResBlocks for small, 4 ResBlocks for large)
        n_res = 3 if scale == "small" else 4
        self.grid_in = nn.Sequential(
            nn.Conv2d(26, d_model, 3, padding=1, bias=False),
            nn.GroupNorm(8, d_model),
            nn.SiLU(),
            *[ResBlock2d(d_model) for _ in range(n_res)],
        )
        self.register_buffer("tile_pos", build_2d_sincos_pos(H, W, d_model))

        # Strictly permutation-invariant squad encoder
        self.squad_enc = nn.Sequential(nn.Linear(24, d_model), nn.LayerNorm(d_model), nn.SiLU(), nn.Linear(d_model, d_model))
        self.global_enc = nn.Sequential(nn.Linear(12, d_model), nn.LayerNorm(d_model), nn.SiLU(), nn.Linear(d_model, d_model))
        self.latents = nn.Parameter(torch.randn(1, n_latents, d_model) * 0.02)

        # Multiway grid FFN
        self.grid_ffn = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, d_model), nn.GELU(), nn.Linear(d_model, d_model))

        if arch == "perceiver_dense":
            self.blocks = nn.ModuleList([
                PerceiverBlock(d_model, n_heads, use_condmoe=False, gated_res=False)
                for _ in range(n_layers)
            ])
        elif arch == "perceiver_condmoe":
            # First 2 dense, remaining CondMoE
            self.blocks = nn.ModuleList([
                PerceiverBlock(d_model, n_heads, use_condmoe=(i >= 2), n_experts=n_experts, ctx_dim=d_model, gated_res=False)
                for i in range(n_layers)
            ])
        elif arch == "loop_condmoe":
            self.max_step_emb = 8
            self.step_emb = nn.Embedding(self.max_step_emb, d_model)
            self.inject_proj = nn.Linear(d_model * 2, d_model)
            # 1 subblock at Small (~3.5M), 2 subblocks at Large (~22M) so loop scales capacity fairly!
            self.loop_blocks = nn.ModuleList([
                PerceiverBlock(d_model, n_heads, use_condmoe=True, n_experts=n_experts, ctx_dim=d_model * 2, gated_res=True)
                for _ in range(loop_subblocks)
            ])
        else:
            raise ValueError(f"Unknown arch: {arch}")

        self.grid_back_norm_q = nn.LayerNorm(d_model)
        self.grid_back_norm_kv = nn.LayerNorm(d_model)
        self.grid_back_attn = nn.MultiheadAttention(d_model, n_heads, batch_first=True)
        self.out_norm = nn.LayerNorm(d_model)
        self.grid_out_norm = nn.LayerNorm(d_model)

        # Unified 5-way heads + 6-dim Range-Aware Geometry skips on BOTH Tile and Dir!
        self.risk_head = nn.Sequential(nn.Linear(d_model, d_model // 2), nn.SiLU(), nn.Linear(d_model // 2, 2))
        self.action_head = nn.Sequential(nn.Linear(d_model + 2, d_model // 2), nn.SiLU(), nn.Linear(d_model // 2, 5))
        self.type_emb = nn.Embedding(4, d_model)
        self.slot_q = nn.Linear(d_model, d_model)
        self.slot_k = nn.Linear(d_model, d_model)
        self.tile_q = nn.Linear(d_model, d_model)
        self.tile_k = nn.Linear(d_model, d_model)
        self.tile_geom_skip = nn.Linear(dir_dims, 1, bias=False)
        self.dir_head = nn.Sequential(nn.Linear(d_model * 2 + 4 * dir_dims, d_model // 2), nn.SiLU(), nn.Linear(d_model // 2, 4))
        self.dir_geom_skip = nn.Linear(dir_dims, 1, bias=False)
        self.value_head = nn.Sequential(nn.Linear(d_model, d_model // 2), nn.SiLU(), nn.Linear(d_model // 2, 1))
        self._init_weights()
        self._compiled_static_encode = None

    def compile_encoder(self):
        """Compile only the pure-tensor non-loop encoder so state_dict keys stay untouched and zero graph breaks occur."""
        if not self.is_loop and hasattr(torch, "compile"):
            self._compiled_static_encode = torch.compile(self._encode_static_tensors, dynamic=True)

    def _encode_static_tensors(self, grid: torch.Tensor, squad: torch.Tensor, glob: torch.Tensor):
        B = grid.shape[0]
        grid_pad_mask = ~(grid[:, 0].flatten(1) > 0.5)
        g_feat = self.grid_in(grid).flatten(2).transpose(1, 2) + self.tile_pos
        g_feat = g_feat + self.grid_ffn(g_feat)
        core = torch.cat([self.global_enc(glob).unsqueeze(1), self.squad_enc(squad), self.latents.expand(B, -1, -1)], dim=1)
        for blk in self.blocks:
            core, _ = blk(core, g_feat, grid_pad_mask, core[:, 0])
        core = self.out_norm(core)
        gb_out, _ = self.grid_back_attn(
            self.grid_back_norm_q(g_feat), self.grid_back_norm_kv(core), self.grid_back_norm_kv(core), need_weights=False
        )
        h_grid = self.grid_out_norm(g_feat + gb_out)
        return core[:, 0], core[:, 1 : 1 + self.n_slots], h_grid

    def _init_weights(self):
        for m in [self.action_head[-1], self.dir_head[-1]]:
            nn.init.orthogonal_(m.weight, gain=0.05)
            nn.init.zeros_(m.bias)
        with torch.no_grad():
            self.action_head[-1].bias.copy_(torch.tensor([0.2, 0.5, 0.5, -0.5, -2.5]))
            # [pathCov, groundFoes, airFoes, maxDef, maxRes, injuredAllies]
            self.dir_geom_skip.weight.copy_(torch.tensor([[1.0, 0.8, 0.8, 0.1, 0.0, 0.6]]))
            self.tile_geom_skip.weight.copy_(torch.tensor([[0.4, 0.3, 0.3, 0.0, 0.0, 0.3]]))
        nn.init.orthogonal_(self.value_head[-1].weight, gain=1.0)
        nn.init.zeros_(self.value_head[-1].bias)

    def encode(self, obs: dict, n_loops: int | None = None):
        grid, squad, glob = obs["grid"], obs["squad"], obs["global"]
        if not self.is_loop and self._compiled_static_encode is not None:
            h_glob, h_squad, h_grid = self._compiled_static_encode(grid, squad, glob)
            return h_glob, h_squad, h_grid, [], []
        B, device = grid.shape[0], grid.device
        grid_pad_mask = ~(grid[:, 0].flatten(1) > 0.5)

        g_feat = self.grid_in(grid).flatten(2).transpose(1, 2) + self.tile_pos
        g_feat = g_feat + self.grid_ffn(g_feat)

        core0 = torch.cat([self.global_enc(glob).unsqueeze(1), self.squad_enc(squad), self.latents.expand(B, -1, -1)], dim=1)
        core = core0
        alphas, inter_values = [], []

        if not self.is_loop:
            for blk in self.blocks:
                core, alpha = blk(core, g_feat, grid_pad_mask, core[:, 0])
                if alpha is not None:
                    alphas.append(alpha.mean(dim=0))
        else:
            K = n_loops if n_loops is not None else (random.choice(self.train_loops) if self.training else self.eval_loops)
            for step_i in range(K):
                s_idx = min(step_i, self.max_step_emb - 1)
                s_emb = self.step_emb(torch.full((B,), s_idx, dtype=torch.long, device=device))
                core = self.inject_proj(torch.cat([core, core0], dim=-1)) + s_emb.unsqueeze(1)
                ctx = torch.cat([core[:, 0], s_emb], dim=-1)
                for blk in self.loop_blocks:
                    core, alpha = blk(core, g_feat, grid_pad_mask, ctx)
                    if alpha is not None:
                        alphas.append(alpha.mean(dim=0))
                if step_i < K - 1:
                    inter_values.append(self.value_head(self.out_norm(core[:, 0])).squeeze(-1).float())

        core = self.out_norm(core)
        gb_out, _ = self.grid_back_attn(
            self.grid_back_norm_q(g_feat), self.grid_back_norm_kv(core), self.grid_back_norm_kv(core), need_weights=False
        )
        h_grid = self.grid_out_norm(g_feat + gb_out)
        return core[:, 0], core[:, 1 : 1 + self.n_slots], h_grid, inter_values, alphas

    def act_and_eval(self, obs: dict, actions: torch.Tensor = None, deterministic: bool = False, n_loops: int | None = None):
        h_glob, h_squad, h_grid, inter_values, alphas = self.encode(obs, n_loops=n_loops)
        B, device = h_glob.shape[0], h_glob.device
        b_idx = torch.arange(B, device=device)

        value = self.value_head(h_glob).squeeze(-1).float()
        risk_logits = self.risk_head(h_glob).float()
        risk_probs = torch.sigmoid(risk_logits)

        mask_type = obs["mask_type"]
        mask_slot_all = obs["mask_slot"]
        mask_tile_all = obs["mask_tile"]
        dir_bias_all = obs["dir_bias"]  # [B, S, TILES, 4, 6]

        mask_act5 = torch.cat([torch.ones((B, 1), device=device, dtype=mask_type.dtype), mask_type], dim=-1)
        act5_logits = _masked_logits(
            self.action_head(torch.cat([h_glob, risk_probs.detach().to(h_glob.dtype)], dim=-1)), mask_act5
        )
        dist_act5 = Categorical(logits=act5_logits)
        a_act5 = (act5_logits.argmax(dim=-1) if deterministic else dist_act5.sample()) if actions is None else actions[:, 0]
        a_type = (a_act5 - 1).clamp(min=0)

        q_slot = self.slot_q(h_glob + self.type_emb(a_type))
        slot_logits = _masked_logits(torch.einsum("bd,bsd->bs", q_slot, self.slot_k(h_squad)) / math.sqrt(self.d_model), mask_slot_all[b_idx, a_type])
        dist_slot = Categorical(logits=slot_logits)
        a_slot = (slot_logits.argmax(dim=-1) if deterministic else dist_slot.sample()) if actions is None else actions[:, 1]

        chosen_squad = h_squad[b_idx, a_slot]
        # Best-direction range summary per tile for chosen operator -> helps unseen-range ops (e.g. Ifrit)!
        slot_dir_geom = dir_bias_all[b_idx, a_slot]                       # [B, TILES, 4, 6]
        tile_geom_max = slot_dir_geom.max(dim=2).values                   # [B, TILES, 6]
        tile_raw = torch.einsum("bd,btd->bt", self.tile_q(chosen_squad), self.tile_k(h_grid)) / math.sqrt(self.d_model)
        tile_raw = tile_raw + self.tile_geom_skip(tile_geom_max).squeeze(-1)
        tile_logits = _masked_logits(tile_raw, mask_tile_all[b_idx, a_slot])
        dist_tile = Categorical(logits=tile_logits)
        a_tile = (tile_logits.argmax(dim=-1) if deterministic else dist_tile.sample()) if actions is None else actions[:, 2]

        chosen_tile = h_grid[b_idx, a_tile]
        geom = slot_dir_geom[b_idx, a_tile]                               # [B, 4, 6]
        dir_in = torch.cat([chosen_squad, chosen_tile, geom.reshape(B, 4 * self.dir_dims)], dim=-1)
        dir_logits = (self.dir_head(dir_in) + self.dir_geom_skip(geom).squeeze(-1)).float()
        dist_dir = Categorical(logits=dir_logits)
        a_dir = (dir_logits.argmax(dim=-1) if deterministic else dist_dir.sample()) if actions is None else actions[:, 3]

        is_act = (a_act5 > 0).float()
        is_deploy = (a_act5 == 1).float()
        log_prob = (
            dist_act5.log_prob(a_act5)
            + is_act * dist_slot.log_prob(a_slot)
            + is_deploy * (dist_tile.log_prob(a_tile) + dist_dir.log_prob(a_dir))
        )
        # Weight act5 entropy lightly (0.15x) so idle {WAIT, Retreat} frames never push P(Retreat) to 40%+
        # while keeping full spatial/tactical exploration on slot, tile, and direction heads!
        entropy = (
            0.15 * dist_act5.entropy()
            + is_act * dist_slot.entropy()
            + is_deploy * (dist_tile.entropy() + dist_dir.entropy())
        )
        return torch.stack([a_act5, a_slot, a_tile, a_dir], dim=-1), log_prob, entropy, value, risk_logits, inter_values, alphas
