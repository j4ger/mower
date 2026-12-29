"""A100-SXM4-80GB Single-Stream Orchestrator for Mower Combat AI V8 Turbo (1,200+ sps).

Default mode (`combat`):
 - Unified single-stream V8 Turbo training (300 updates, 12 BC rounds on 734 verified 3* demos, 158 train stages,
   200 train ops, GRID_CH=36, 10x12=120 envs, mb_chunks=120, epochs=3, sil_steps=2, enable_try2=1,
   biased_squad_prob=0.30, vision_coarse_max=0.40 ramping upd 80..180, vectorized B=8 evals).
Optional modes: `draft` (DraftHead Set-BC + G=4 RLOO), `export` (ONNX opset-17 + ORT verification), `all`.
"""
import os
import subprocess
import sys
import time


ROOT = os.environ.get("MOWER_V8_ROOT", "/content/v8")
PY = sys.executable


def run_cmd(name: str, cmd: list[str]):
    print(f"\n==================== {name} ====================", flush=True)
    t0 = time.time()
    rc = subprocess.call(cmd, cwd=ROOT)
    print(f"==================== {name} DONE rc={rc} in {(time.time()-t0)/60:.1f} min ====================", flush=True)
    if rc != 0:
        sys.exit(rc)


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else "combat"

    if mode in ("combat", "all"):
        cmd = [
            PY, "-u", f"{ROOT}/train_v8.py",
            "--aue", f"{ROOT}/aue",
            "--stages", f"{ROOT}/extracted_stages_v8_merged.json",
            "--ops", f"{ROOT}/ops_v8_200.json",
            "--low-rarity-ops", f"{ROOT}/ops_low_rarity_13.json",
            "--verified-copilots", f"{ROOT}/verified_v8_master.json",
            "--tag", "v8_turbo",
            "--out", f"{ROOT}/out_v8_turbo",
            "--workers", "10",
            "--envs-per-worker", "12",
            "--eval-workers", "2",
            "--eval-envs-per-worker", "4",
            "--rollout-steps", "128",
            "--chunk-len", "16",
            "--mb-chunks", "120",
            "--epochs", "3",
            "--sil-steps", "2",
            "--bc-rounds", "12",
            "--bc-eps-per-round", "64",
            "--bc-workers", "8",
            "--ev-aug-prob", "0.35",
            "--enable-try2", "1",
            "--biased-squad-prob", "0.30",
            "--vision-coarse-max", "0.40",
            "--vision-coarse-start", "80",
            "--vision-coarse-ramp", "100",
            "--updates", "300",
            "--start-diff", "0.85",
            "--eval-every", "40",
            "--compile",
            "--resume",
        ]
        run_cmd("V8 TURBO SINGLE-STREAM COMBAT (300 upd, 120 envs)", cmd)

    if mode in ("draft", "all"):
        ckpt = f"{ROOT}/out_v8_turbo/best_policy.pt"
        cmd = [
            PY, "-u", f"{ROOT}/train_draft_v8.py",
            "--aue", f"{ROOT}/aue",
            "--stages", f"{ROOT}/extracted_stages_v8_merged.json",
            "--ops", f"{ROOT}/ops_v8_200.json",
            "--low-rarity-ops", f"{ROOT}/ops_low_rarity_13.json",
            "--verified-copilots", f"{ROOT}/verified_v8_master.json",
            "--combat-ckpt", ckpt,
            "--out", f"{ROOT}/out_v8_draft",
            "--workers", "10",
            "--envs-per-worker", "8",
            "--setbc-epochs", "25",
            "--rloo-updates", "40",
            "--groups-per-upd", "40",
            "--eval-every", "20",
        ]
        run_cmd("V8 DRAFTER (Set-BC + G=4 RLOO)", cmd)

    if mode in ("export", "all"):
        ckpt = f"{ROOT}/out_v8_draft/best_v8_draft_policy.pt"
        if not os.path.exists(ckpt):
            ckpt = f"{ROOT}/out_v8_turbo/best_policy.pt"
        run_cmd("V8 ONNX OPSET-17 EXPORT + ORT PARITY", [
            PY, "-u", f"{ROOT}/export_v8_onnx.py",
            "--ckpt", ckpt,
            "--out-dir", f"{ROOT}/out_v8_onnx",
        ])

    print("V8 TURBO PIPELINE COMPLETE!", flush=True)


if __name__ == "__main__":
    main()
