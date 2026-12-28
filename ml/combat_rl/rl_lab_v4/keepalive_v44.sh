#!/usr/bin/env bash
set -u
SESSION="${1:-scale-v44}"
export SSL_CERT_FILE=/etc/ssl/certs/ca-bundle.crt

while true; do
  out=$(timeout 95 uvx --from google-colab-cli colab exec -s "$SESSION" --timeout 70 <<'PYEOF' 2>&1 || true
import os, subprocess, time
for i in range(3):
    time.sleep(20)
    gpu = subprocess.run("nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader", shell=True, text=True, capture_output=True).stdout.strip()
    done = os.path.exists("/content/v4/run.log") and "ALL MATRIX RUNS COMPLETE" in open("/content/v4/run.log").read()
    print(f"HB {time.strftime('%H:%M:%S')} | GPU={gpu} | done={done}", flush=True)
    if done:
        print("MATRIX_FINISHED_STOP_HB", flush=True)
        break
PYEOF
  )
  echo "$out" | tail -n 3
  if echo "$out" | grep -q "MATRIX_FINISHED_STOP_HB"; then
    echo "All matrix runs complete; exiting keepalive."
    break
  fi
  if echo "$out" | grep -q "Session.*not found"; then
    echo "Session $SESSION gone; exiting keepalive."
    break
  fi
  sleep 5
done
