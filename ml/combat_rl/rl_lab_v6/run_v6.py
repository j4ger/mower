"""Sequential V6 AlphaStar-Style Commander Suite on Colab L4 (resume-safe, unbuffered)."""
import os
import subprocess
import sys
import time

BASE = "/content/v6"
COMMON = [
    "--aue", "/content/v5/aue",
    "--stages", "/content/v5/extracted_stages_v5.json",
    "--ops", "/content/v5/ops_64_v5.json",
    "--low-rarity-ops", "/content/v5/ops_low_rarity_13.json",
    "--verified-copilots", f"{BASE}/verified_132.json",
    "--workers", "12",
    "--envs-per-worker", "6",
    "--rollout-steps", "128",
    "--chunk-len", "16",
    "--mb-chunks", "16",
    "--bc-rounds", "10",
    "--bc-eps-per-round", "64",
    "--bc-workers", "8",
    "--critic-warmup", "5",
    "--updates", "200",
    "--epochs", "4",
    "--start-diff", "0.80",
    "--eval-every", "40",
    "--compile",
    "--resume",
]

RUNS = [
    ("v6_xl88_bc_mem_sil",   ["--scale", "xl88",   "--lr", "8.5e-5", "--seed", "42"]),
    ("v6_xxl130_bc_mem_sil", ["--scale", "xxl130", "--lr", "7.5e-5", "--seed", "42"]),
]

t_all = time.time()
for name, extra in RUNS:
    out_dir = f"{BASE}/out_{name}"
    if os.path.exists(f"{out_dir}/final_policy.pt"):
        print(f"=== SKIP {name} (already has final_policy.pt) ===", flush=True)
        continue
    print(f"\n==================== START {name} ====================", flush=True)
    cmd = ["python3", "-u", f"{BASE}/rl_lab_v6/train_v6.py", *COMMON, *extra, "--out", out_dir]
    t0 = time.time()
    rc = subprocess.call(cmd)
    print(f"==================== END {name} rc={rc} in {(time.time()-t0)/60:.1f}m ====================", flush=True)
    if rc != 0:
        sys.exit(rc)

print(f"\nALL V6 RUNS COMPLETE in {(time.time()-t_all)/60:.1f}m", flush=True)
