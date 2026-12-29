#!/usr/bin/env bash
SESSION="${1:-v65-l4}"
DEST="/home/j4ger/.config/orca/agy-sessions/c0a037846b9e007019ad46209e0b3c46/brain/da1f4bb9-2dd7-441a-82b8-c3ed76d9c1d1/scratch/v65_results"
PULL_CKPTS="${2:-0}"
export SSL_CERT_FILE=/etc/ssl/certs/ca-bundle.crt
mkdir -p "$DEST"

timeout 30 uvx --from google-colab-cli colab download -s "$SESSION" /content/v65/run.log "$DEST/run.log" 2>&1 || true
for run in v65b_deep_24m v65b_moe28_28m v65b_med_42m; do
  mkdir -p "$DEST/$run"
  if timeout 25 uvx --from google-colab-cli colab download -s "$SESSION" "/content/v65/out_${run}/metrics.json" "$DEST/$run/metrics.json" 2>/dev/null; then
    if [ "$PULL_CKPTS" = "1" ]; then
      timeout 60 uvx --from google-colab-cli colab download -s "$SESSION" "/content/v65/out_${run}/best_policy.pt" "$DEST/$run/best_policy.pt" 2>/dev/null || true
      timeout 60 uvx --from google-colab-cli colab download -s "$SESSION" "/content/v65/out_${run}/final_policy.pt" "$DEST/$run/final_policy.pt" 2>/dev/null || true
      for rep in replay_best_umap_main_03-08.json replay_best_umap_wk_fly_5.json replay_best_umap_wk_melee_6.json replay_best_umap_main_07-04.json replay_best_2x0_main_03-08.json replay_best_low_main_03-08.json; do
        timeout 20 uvx --from google-colab-cli colab download -s "$SESSION" "/content/v65/out_${run}/${rep}" "$DEST/$run/${rep}" 2>/dev/null || true
      done
    fi
  fi
done
echo "Synced V6.5b ($SESSION, ckpts=$PULL_CKPTS) to $DEST at $(date '+%H:%M:%S')"
