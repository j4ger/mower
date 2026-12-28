"""Sequential V5 Mega-Generalist Suite Runner on Colab L4 (resume-safe, unbuffered)."""
import os
import subprocess
import sys
import time

BASE = "/content/v5"
COMMON = [
    "--aue", f"{BASE}/aue",
    "--stages", f"{BASE}/extracted_stages_v5.json",
    "--ops", f"{BASE}/ops_64_v5.json",
    "--low-rarity-ops", f"{BASE}/ops_low_rarity_13.json",
    "--arch", "perceiver_condmoe",
    "--workers", "10",
    "--envs-per-worker", "4",
    "--rollout-steps", "128",
    "--updates", "300",
    "--epochs", "4",
    "--minibatch", "256",
    "--start-diff", "0.72",
    "--eval-every", "50",
    "--resume",
]

RUNS = [
    ("v5_perceiver_condmoe_large", ["--scale", "large", "--lr", "1.5e-4", "--seed", "42"]),
    ("v5_perceiver_condmoe_xl",    ["--scale", "xl",    "--lr", "1.2e-4", "--seed", "42"]),
]

t_all = time.time()
for name, extra in RUNS:
    out_dir = f"{BASE}/out_{name}"
    if os.path.exists(f"{out_dir}/final_policy.pt"):
        print(f"=== SKIP {name} (already has final_policy.pt) ===", flush=True)
        continue
    print(f"\n==================== START {name} ====================", flush=True)
    cmd = ["python3", "-u", f"{BASE}/rl_lab_v5/train_v5.py", *COMMON, *extra, "--out", out_dir]
    t0 = time.time()
    rc = subprocess.call(cmd)
    print(f"==================== END {name} rc={rc} in {(time.time()-t0)/60:.1f}m ====================", flush=True)
    if rc != 0:
        sys.exit(rc)

print(f"\nALL V5 RUNS COMPLETE in {(time.time()-t_all)/60:.1f}m", flush=True)
