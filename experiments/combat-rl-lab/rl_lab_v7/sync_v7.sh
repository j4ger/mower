#!/usr/bin/env bash
SESSION="${1:-v7-a100}"
DEST="/home/j4ger/.config/orca/agy-sessions/c0a037846b9e007019ad46209e0b3c46/brain/da1f4bb9-2dd7-441a-82b8-c3ed76d9c1d1/scratch/v7_results"
export SSL_CERT_FILE=/etc/ssl/certs/ca-bundle.crt
mkdir -p "$DEST"

timeout 30 uvx --from google-colab-cli colab download -s "$SESSION" /content/v7/run.log "$DEST/run.log" 2>&1 || true
timeout 30 uvx --from google-colab-cli colab download -s "$SESSION" /content/v7/run_v70b.log "$DEST/run_v70b.log" 2>&1 || true
for run in v70a_clean v70b_adaptive v71_draft; do
  mkdir -p "$DEST/$run"
  timeout 25 uvx --from google-colab-cli colab download -s "$SESSION" "/content/v7/out_${run}/metrics.json" "$DEST/$run/metrics.json" 2>/dev/null || true
done
echo "Synced V7 to $DEST at $(date '+%H:%M:%S')"
