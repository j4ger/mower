"""Detached sequential runner for the 3x2 Crossed Scaling Law Matrix on Colab.
Runs via `nohup python3 -u /content/v4/rl_lab_v4/run_matrix.py ... > /content/v4/run.log 2>&1 &`.
Supports seamless resume via train_v4.py --resume and tracks live state in /content/v4/matrix_status.json.
"""
import argparse
import json
import os
import subprocess
import sys
import time

MATRIX_RUNS = [
    ("perceiver_dense", "small"),
    ("perceiver_condmoe", "small"),
    ("loop_condmoe", "small"),
    ("perceiver_dense", "large"),
    ("perceiver_condmoe", "large"),
    ("loop_condmoe", "large"),
]


def save_status(path: str, status: dict):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(status, f, indent=2)
    os.replace(tmp, path)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", default="/content/v4")
    p.add_argument("--updates", type=int, default=200)
    p.add_argument("--eval-every", type=int, default=50)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--envs-per-worker", type=int, default=4)
    p.add_argument("--minibatch", type=int, default=512)
    p.add_argument("--phase", choices=["all", "small", "large"], default="all")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    runs = [r for r in MATRIX_RUNS if args.phase == "all" or r[1] == args.phase]
    status_path = os.path.join(args.root, "matrix_status.json")
    status = {
        "started_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "updates": args.updates,
        "phase": args.phase,
        "runs": {f"{a}_{s}": {"state": "pending"} for a, s in runs},
    }
    save_status(status_path, status)

    train_py = os.path.join(args.root, "rl_lab_v4", "train_v4.py")
    aue_dir = os.path.join(args.root, "aue")
    stages = os.path.join(args.root, "extracted_stages_42.json")
    ops = os.path.join(args.root, "ops_32_v44.json")
    low_ops = os.path.join(args.root, "ops_low_rarity_13.json")

    for arch, scale in runs:
        tag = f"{arch}_{scale}"
        out_dir = os.path.join(args.root, f"out_v44_{tag}")
        metrics_path = os.path.join(out_dir, "metrics.json")

        # Skip if already reached target updates
        if os.path.exists(metrics_path):
            try:
                hist = json.load(open(metrics_path))
                if hist and hist[-1].get("update", 0) >= args.updates:
                    print(f"=== SKIP {tag} (already at upd {hist[-1]['update']} >= {args.updates}) ===", flush=True)
                    status["runs"][tag] = {"state": "done", "update": hist[-1]["update"]}
                    save_status(status_path, status)
                    continue
            except Exception:
                pass

        print(f"\n============================================================", flush=True)
        print(f"=== START {tag} (updates={args.updates}, eval_every={args.eval_every}) ===", flush=True)
        print(f"============================================================", flush=True)
        t0 = time.time()
        status["runs"][tag] = {"state": "running", "started_at": time.strftime("%H:%M:%S")}
        save_status(status_path, status)

        cmd = [
            sys.executable, "-u", train_py,
            "--aue", aue_dir,
            "--stages", stages,
            "--ops", ops,
            "--low-rarity-ops", low_ops,
            "--arch", arch,
            "--scale", scale,
            "--out", out_dir,
            "--workers", str(args.workers),
            "--envs-per-worker", str(args.envs_per_worker),
            "--minibatch", str(args.minibatch),
            "--updates", str(args.updates),
            "--eval-every", str(args.eval_every),
            "--seed", str(args.seed),
            "--resume",
        ]
        rc = subprocess.call(cmd)
        elapsed = round(time.time() - t0, 1)
        if rc != 0:
            print(f"!!! FAILED {tag} with exit code {rc} after {elapsed}s !!!", flush=True)
            status["runs"][tag] = {"state": "failed", "rc": rc, "elapsed_s": elapsed}
            save_status(status_path, status)
            sys.exit(rc)

        status["runs"][tag] = {"state": "done", "elapsed_s": elapsed}
        save_status(status_path, status)
        print(f"=== FINISHED {tag} in {elapsed}s ===", flush=True)

    status["finished_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
    save_status(status_path, status)
    print("\n=== ALL MATRIX RUNS COMPLETE ===", flush=True)


if __name__ == "__main__":
    main()
