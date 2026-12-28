#!/usr/bin/env bash
# Keep Colab L4 session alive by pinging the Jupyter kernel every 90s while /content/v5/run.log is running.
SESSION="${1:-v5-l4}"
LOG_LOCAL="${2:-/home/j4ger/.config/orca/agy-sessions/c0a037846b9e007019ad46209e0b3c46/brain/da1f4bb9-2dd7-441a-82b8-c3ed76d9c1d1/scratch/rl_lab_v5/keepalive_v5.log}"
export SSL_CERT_FILE=/etc/ssl/certs/ca-bundle.crt

echo "[$(date '+%H:%M:%S')] keepalive_v5 started for session=$SESSION" >> "$LOG_LOCAL"

while true; do
  OUT=$(timeout 35 uvx --from google-colab-cli colab exec -s "$SESSION" --timeout 20 <<'PY' 2>&1
import os, time
log = "/content/v5/run.log"
sz = os.path.getsize(log) if os.path.exists(log) else -1
tail = ""
done = False
if sz > 0:
    with open(log, "r", errors="replace") as f:
        lines = [l.strip() for l in f.readlines() if l.strip()]
    tail = lines[-1] if lines else ""
    done = any("ALL V5 RUNS COMPLETE" in l for l in lines[-10:])
print(f"ALIVE t={int(time.time())} sz={sz} done={done} | {tail[:140]}")
PY
)
  RC=$?
  echo "[$(date '+%H:%M:%S')] rc=$RC | $OUT" >> "$LOG_LOCAL"
  if echo "$OUT" | grep -q "done=True"; then
    echo "[$(date '+%H:%M:%S')] V5 runs finished! Exiting keepalive cleanly." >> "$LOG_LOCAL"
    exit 0
  fi
  if echo "$OUT" | grep -qE "Session .* not found|404 Not Found"; then
    echo "[$(date '+%H:%M:%S')] Session gone ($OUT). Exiting keepalive." >> "$LOG_LOCAL"
    exit 0
  fi
  sleep 90
done
