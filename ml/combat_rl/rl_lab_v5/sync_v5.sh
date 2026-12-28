#!/usr/bin/env bash
# Pure-HTTP backup of V5 run.log + metrics.json + final replays from Colab L4 (never contends with keepalive kernel!).
SESSION="${1:-v5-l4}"
DEST="/home/j4ger/.config/orca/agy-sessions/c0a037846b9e007019ad46209e0b3c46/brain/da1f4bb9-2dd7-441a-82b8-c3ed76d9c1d1/scratch/v5_results"
export SSL_CERT_FILE=/etc/ssl/certs/ca-bundle.crt
mkdir -p "$DEST"

timeout 30 uvx --from google-colab-cli colab download -s "$SESSION" /content/v5/run.log "$DEST/run.log" 2>&1 || true

for run in v5_perceiver_condmoe_large v5_perceiver_condmoe_xl v5_perceiver_condmoe_xl88; do
  mkdir -p "$DEST/$run"
  timeout 25 uvx --from google-colab-cli colab download -s "$SESSION" "/content/v5/out_${run}/metrics.json" "$DEST/$run/metrics.json" 2>/dev/null || true
done
echo "Synced to $DEST at $(date '+%H:%M:%S')"
