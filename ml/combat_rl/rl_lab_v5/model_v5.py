"""V5 Perceiver-CondMoE Scaling Models (Large 31.5M, XL 60.2M, XL88 87.7M) for 4 FPS (250ms budget) Generalist Combat."""
import os
import sys

# Reuse V4's battle-tested modules cleanly and extend SCALE_PRESETS with XL & XL88
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "rl_lab_v4"))
from model_v4 import ScalingGridSquadPolicy, SCALE_PRESETS  # noqa: E402

SCALE_PRESETS.update({
    "xl":   dict(d_model=512, n_heads=8, n_layers=6, n_experts=16, n_latents=16, loop_subblocks=2),
    "xl88": dict(d_model=512, n_heads=8, n_layers=8, n_experts=24, n_latents=16, loop_subblocks=2),
})

__all__ = ["ScalingGridSquadPolicy", "SCALE_PRESETS"]
