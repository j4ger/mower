"""V9a-1 Colab / Local Orchestrator (Auto A100/L4 Profile + Google Drive Auto-Sync + INT8 U8U8 Export)."""
import argparse
import os
import subprocess
import sys
import time


def run_cmd(name: str, cmd: list[str], cwd: str):
    print(f"\n==================== {name} ====================", flush=True)
    t0 = time.time()
    rc = subprocess.call(cmd, cwd=cwd)
    print(f"==================== {name} DONE rc={rc} in {(time.time()-t0)/60:.1f} min ====================", flush=True)
    if rc != 0:
        sys.exit(rc)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("mode", nargs="?", default="combat", choices=["combat", "export", "all"])
    p.add_argument("--root", default=os.environ.get("MOWER_V9_ROOT", "/content/v9"))
    p.add_argument("--gpu-profile", choices=["auto", "a100", "l4"], default="auto")
    p.add_argument("--gdrive-dir", default="/content/drive/MyDrive/mower_rl/v9a1")
    p.add_argument("--updates", type=int, default=300)
    p.add_argument("--save-every", type=int, default=20)
    args = p.parse_args()

    root = args.root
    py = sys.executable

    if args.mode in ("combat", "all"):
        cmd = [
            py, "-u", f"{root}/train_v9.py",
            "--aue", f"{root}/aue",
            "--stages", f"{root}/extracted_stages_v8_clean.json",
            "--ops", f"{root}/ops_v8_200.json",
            "--low-rarity-ops", f"{root}/ops_low_rarity_13.json",
            "--verified-copilots", f"{root}/verified_v8_master.json",
            "--tag", "v9a1_sweetspot",
            "--out", f"{root}/out_v9a1",
            "--gdrive-dir", args.gdrive_dir,
            "--gpu-profile", args.gpu_profile,
            "--save-every", str(args.save_every),
            "--rollout-steps", "128",
            "--chunk-len", "16",
            "--epochs", "3",
            "--sil-steps", "2",
            "--bc-rounds", "12",
            "--bc-eps-per-round", "64",
            "--bc-workers", "8",
            "--ev-aug-prob", "0.35",
            "--enable-try2", "1",
            "--multi-trial-k", "3",
            "--biased-squad-prob", "0.30",
            "--vision-coarse-max", "0.40",
            "--vision-coarse-start", "80",
            "--vision-coarse-ramp", "100",
            "--updates", str(args.updates),
            "--start-diff", "0.85",
            "--eval-every", "40",
            "--compile",
            "--resume",
        ]
        run_cmd(f"V9a-1 COMBAT ({args.gpu_profile}, {args.updates} upd)", cmd, cwd=root)

    if args.mode in ("export", "all"):
        ckpt = f"{root}/out_v9a1/best_policy.pt"
        if not os.path.exists(ckpt):
            ckpt = f"{root}/out_v9a1/latest_ckpt.pt"
        run_cmd("V9a-1 ARM64 TRUE-INT8 (U8U8) EXPORT + PARITY GATE", [
            py, "-u", f"{root}/export_v9_int8.py",
            "--ckpt", ckpt,
            "--out-dir", f"{root}/out_v9a1_onnx",
            "--parity-frames", "16",
        ], cwd=root)

    print("V9a-1 PIPELINE COMPLETE!", flush=True)


if __name__ == "__main__":
    main()
