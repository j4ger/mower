#!/usr/bin/env bash
set -euo pipefail
SESSION="${1:-scale-v44}"
OUT="/home/j4ger/.config/orca/agy-sessions/c0a037846b9e007019ad46209e0b3c46/brain/da1f4bb9-2dd7-441a-82b8-c3ed76d9c1d1/scratch/v44_results"
mkdir -p "$OUT"
export SSL_CERT_FILE=/etc/ssl/certs/ca-bundle.crt

# Pure HTTP download (never blocks on active keepalive Jupyter kernel!)
timeout 25 uvx --from google-colab-cli colab download -s "$SESSION" /content/v4/matrix_status.json "$OUT/matrix_status.json"
timeout 25 uvx --from google-colab-cli colab download -s "$SESSION" /content/v4/run.log "$OUT/run.log"

# Incrementally back up metrics.json + replays for every newly finished model
python3 - "$OUT" "$SESSION" <<'PYEOF'
import json, os, subprocess, sys
out_dir, sess = sys.argv[1], sys.argv[2]
st = json.load(open(os.path.join(out_dir, "matrix_status.json")))
for tag, info in st.get("runs", {}).items():
    if info.get("state") != "done":
        continue
    local_dir = os.path.join(out_dir, tag)
    if os.path.exists(os.path.join(local_dir, "metrics.json")):
        continue
    os.makedirs(local_dir, exist_ok=True)
    remote_base = f"/content/v4/out_v44_{tag}"
    files = [
        "metrics.json",
        "replay_double0shot_main_03-08.json",
        "replay_double0shot_wk_fly_5.json",
        "replay_double0shot_wk_melee_6.json",
        "replay_lowrarity_main_03-08.json",
        "replay_lowrarity_wk_fly_5.json",
        "replay_lowrarity_wk_melee_6.json",
    ]
    for fn in files:
        r = subprocess.run(
            ["timeout", "25", "uvx", "--from", "google-colab-cli", "colab", "download", "-s", sess, f"{remote_base}/{fn}", os.path.join(local_dir, fn)],
            capture_output=True, text=True
        )
        if r.returncode == 0:
            print(f"[SYNC] Backed up {tag}/{fn}")
PYEOF

echo "=== STATUS ==="
cat "$OUT/matrix_status.json"
echo ""
echo "=== LOG TAIL (35 lines) ==="
tail -n 35 "$OUT/run.log"
echo "=== USAGE ==="
timeout 20 uvx --from google-colab-cli colab usage || true
