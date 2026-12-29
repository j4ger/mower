"""A100-SXM4-80GB Orchestrator for Mower Combat AI V7.0-Final:
  - Stage 1: V7.0a Clean Combat Core (160 upd, ~40-50 min on A100)
  - Stage 2: V7.0b Multi-Trial Try-2 + Event Bank + Biased Squad + VisionCoarse Annealing (280 upd, warm-started from V7.0a)
"""
import os
import subprocess
import sys
import time


ROOT = "/content/v7"
PY = sys.executable


def run_cmd(name: str, cmd: list[str]):
    print(f"\n==================== {name} ====================", flush=True)
    t0 = time.time()
    rc = subprocess.call(cmd, cwd=ROOT)
    print(f"==================== {name} DONE rc={rc} in {(time.time()-t0)/60:.1f} min ====================", flush=True)
    if rc != 0:
        sys.exit(rc)


def main():
    stage = sys.argv[1] if len(sys.argv) > 1 else "v70a"
    common = [
        PY, "-u", f"{ROOT}/train_v7.py",
        "--aue", f"{ROOT}/aue",
        "--stages", f"{ROOT}/extracted_stages_v5.json",
        "--ops", f"{ROOT}/ops_64_v5.json",
        "--low-rarity-ops", f"{ROOT}/ops_low_rarity_13.json",
        "--verified-copilots", f"{ROOT}/verified_v65.json",
        "--workers", "12",
        "--envs-per-worker", "8",
        "--rollout-steps", "128",
        "--chunk-len", "16",
        "--mb-chunks", "32",
        "--bc-workers", "8",
        "--bc-eps-per-round", "64",
        "--eval-every", "40",
        "--compile",
    ]

    if stage in ("v70a", "all"):
        run_cmd("STAGE 1: V7.0a CLEAN COMBAT CORE (160 upd)", common + [
            "--tag", "v70a_clean",
            "--out", f"{ROOT}/out_v70a_clean",
            "--bc-rounds", "12",
            "--ev-aug-prob", "0.0",
            "--enable-try2", "0",
            "--biased-squad-prob", "0.0",
            "--vision-coarse-max", "0.0",
            "--updates", "160",
            "--start-diff", "0.85",
            "--resume",
        ])

    if stage in ("v70b", "all"):
        init_pt = f"{ROOT}/out_v70a_clean/best_policy.pt"
        extra = ["--init-from", init_pt] if os.path.exists(init_pt) else []
        run_cmd("STAGE 2: V7.0b ADAPTIVE TRY-2 + BIASED SQUAD + VISION_COARSE (280 upd)", common + extra + [
            "--tag", "v70b_adaptive",
            "--out", f"{ROOT}/out_v70b_adaptive",
            "--bc-rounds", "6",
            "--ev-aug-prob", "0.35",
            "--enable-try2", "1",
            "--biased-squad-prob", "0.30",
            "--vision-coarse-max", "0.40",
            "--vision-coarse-start", "100",
            "--vision-coarse-ramp", "80",
            "--updates", "280",
            "--start-diff", "0.90",
            "--resume",
        ])

    print("ALL V7 COMBAT STAGES COMPLETE!", flush=True)


if __name__ == "__main__":
    main()
