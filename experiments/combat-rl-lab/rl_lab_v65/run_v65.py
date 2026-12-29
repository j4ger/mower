"""V6.5 Pareto-Optimal Commander Suite (Deep 24.4M SwiGLU-FiLM vs MoE28 28.5M Top-2 Sparse MoE)."""
import os
import subprocess
import sys
import time

BASE = "/content/v65"
COMMON = [
    "--aue", f"{BASE}/aue",
    "--stages", f"{BASE}/extracted_stages_v5.json",
    "--ops", f"{BASE}/ops_64_v5.json",
    "--low-rarity-ops", f"{BASE}/ops_low_rarity_13.json",
    "--verified-copilots", f"{BASE}/verified_v65.json",
    "--workers", "12",
    "--envs-per-worker", "6",
    "--rollout-steps", "128",
    "--chunk-len", "16",
    "--mb-chunks", "16",
    "--bc-rounds", "12",
    "--bc-eps-per-round", "64",
    "--bc-workers", "8",
    "--critic-warmup-max", "8",
    "--updates", "240",
    "--epochs", "4",
    "--start-diff", "0.80",
    "--eval-every", "40",
    "--compile",
    "--resume",
]

RUNS = [
    ("v65b_deep_24m",  ["--preset", "deep",  "--lr", "1.5e-4", "--seed", "42"]),
    ("v65b_moe28_28m", ["--preset", "moe28", "--lr", "1.5e-4", "--seed", "42"]),
]

t_all = time.time()
for name, extra in RUNS:
    out_dir = f"{BASE}/out_{name}"
    if os.path.exists(f"{out_dir}/final_policy.pt"):
        print(f"=== SKIP {name} (already finished) ===", flush=True)
        continue
    print(f"\n==================== START {name} ====================", flush=True)
    cmd = ["python3", "-u", f"{BASE}/rl_lab_v65/train_v65.py", *COMMON, *extra, "--out", out_dir]
    t0 = time.time()
    rc = subprocess.call(cmd)
    print(f"==================== END {name} rc={rc} in {(time.time()-t0)/60:.1f}m ====================", flush=True)
    if rc != 0:
        sys.exit(rc)

print(f"\nALL V6.5 RUNS COMPLETE in {(time.time()-t_all)/60:.1f}m", flush=True)
