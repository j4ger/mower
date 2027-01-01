"""Colab L4/A100 Resilient Detached Keepalive Runner & Periodic Checkpoint Puller for V12 Training.

Designed to survive 5+ hours across Colab's 3600s proxy token expirations and 90-min idle reaper:
  1. Writes a self-contained remote bash launcher `<remote_out>/run_train_v12.sh` that:
     - Ensures `/content/v12/aue/node_modules/@aue/*` (or `--remote-aue-dir`) workspace symlinks exist;
     - Forwards SIGTERM/SIGINT cleanly to the training child process and records exit code to `train.exit`.
  2. Launches remote training detached:
     `nohup setsid bash <remote_script> >> <remote_out>/run_v12.log 2>&1 </dev/null & echo $! > <remote_out>/train.pid`
  3. Runs a local 60-second reconnect/polling loop executing short-lived `colab exec --timeout 120` calls
     (fresh token every call + keeps Colab frontend active against idle reaping!):
     - Checks `kill -0 $(cat train.pid)`, streams new lines from `run_v12.log`, prints `nvidia-smi` brief;
     - Automatically pulls `latest_ckpt.pt`, `best_policy.pt`, `ema_final_policy.pt`,
       `draft_grpo_policy.pt`, `stage3_policy.pt`, `metrics.json`, `run_v12.log` via
       `colab download` with `timeout=300` every `--pull-every-min` (default 20 min), logging any download
       error without crashing!
  4. On SIGINT/SIGTERM, sends remote `kill -TERM $(cat train.pid)`, waits up to 45s for graceful checkpoint
     save, streams remaining log tail, and performs a final checkpoint/log pull.
"""
from __future__ import annotations

import argparse
import datetime
import json
import os
import shlex
import signal
import subprocess
import sys
import time


POLL_MARKER = "__V12_POLL_JSON__:"


def _utc_now() -> str:
    return datetime.datetime.now(datetime.timezone.utc).strftime("%H:%M:%SZ")


def build_remote_bash_script(
    remote_dir: str,
    remote_out: str,
    remote_cmd: str,
    remote_aue_dir: str = "/content/v12/aue",
) -> str:
    r_out = remote_out.rstrip("/")
    r_dir = remote_dir.rstrip("/")
    r_aue = remote_aue_dir.rstrip("/")
    return f"""#!/usr/bin/env bash
set -uo pipefail
export PYTHONUNBUFFERED=1

mkdir -p {shlex.quote(r_out)}
rm -f {shlex.quote(r_out + '/train.exit')}

# Automatically ensure @aue workspace symlinks exist before running train_v12.py
AUE_DIR={shlex.quote(r_aue)}
if [ -d "${{AUE_DIR}}/packages" ]; then
  mkdir -p "${{AUE_DIR}}/node_modules/@aue"
  for pkg_dir in "${{AUE_DIR}}/packages"/*; do
    [ -d "$pkg_dir" ] || continue
    pkg_name="$(basename "$pkg_dir")"
    ln -sfn "../../packages/${{pkg_name}}" "${{AUE_DIR}}/node_modules/@aue/${{pkg_name}}"
  done
fi

cd {shlex.quote(r_dir)}

CHILD_PID=""
_fwd_term() {{
  echo "[COLAB-DETACH] Received termination signal; forwarding SIGTERM to children of ${{CHILD_PID}}..."
  if [ -n "$CHILD_PID" ]; then
    C_PIDS="$(pgrep -P "$CHILD_PID" 2>/dev/null || true)"
    if [ -n "$C_PIDS" ]; then
      kill -TERM $C_PIDS 2>/dev/null || true
    fi
    kill -TERM "$CHILD_PID" 2>/dev/null || true
    for p in $C_PIDS; do
      while kill -0 "$p" 2>/dev/null; do
        sleep 1
      done
    done
    wait "$CHILD_PID" 2>/dev/null || true
  fi
}}
trap _fwd_term TERM INT

( {remote_cmd}; _rc=$?; exit $_rc ) &
CHILD_PID=$!
wait "$CHILD_PID"
RC=$?
echo "$RC" > {shlex.quote(r_out + '/train.exit')}
echo "[COLAB-DETACH] Training process exited with code ${{RC}}"
exit "$RC"
"""


def build_launch_python_snippet(
    remote_script_path: str,
    remote_out: str,
    bash_script_content: str,
) -> str:
    r_out = remote_out.rstrip("/")
    log_path = f"{r_out}/run_v12.log"
    pid_path = f"{r_out}/train.pid"
    launch_shell = (
        f"nohup setsid bash {shlex.quote(remote_script_path)} "
        f">> {shlex.quote(log_path)} 2>&1 </dev/null & echo $! > {shlex.quote(pid_path)}"
    )
    return f"""import json, os, subprocess, time
os.makedirs({r_out!r}, exist_ok=True)
with open({remote_script_path!r}, "w") as f:
    f.write({bash_script_content!r})
os.chmod({remote_script_path!r}, 0o755)
log_path = {log_path!r}
start_offset = os.path.getsize(log_path) if os.path.exists(log_path) else 0
subprocess.run(["bash", "-lc", {launch_shell!r}], check=True, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, close_fds=True)
time.sleep(0.5)
pid = open({pid_path!r}).read().strip() if os.path.exists({pid_path!r}) else ""
print({POLL_MARKER!r} + json.dumps({{"pid": pid, "log_offset": start_offset}}), flush=True)
"""


def build_attach_python_snippet(remote_out: str, from_start: bool = False) -> str:
    r_out = remote_out.rstrip("/")
    log_path = f"{r_out}/run_v12.log"
    pid_path = f"{r_out}/train.pid"
    exit_path = f"{r_out}/train.exit"
    return f"""import json, os, subprocess
pid_path = {pid_path!r}
log_path = {log_path!r}
exit_path = {exit_path!r}
from_start = {bool(from_start)!r}

pid = None
alive = False
if os.path.exists(pid_path):
    raw = open(pid_path).read().strip()
    if raw.isdigit():
        pid = int(raw)
        res = subprocess.run(["bash", "-lc", f"kill -0 {{pid}} 2>/dev/null"], capture_output=True)
        alive = (res.returncode == 0)

exit_code = None
if os.path.exists(exit_path):
    raw_rc = open(exit_path).read().strip()
    if raw_rc.lstrip("-").isdigit():
        exit_code = int(raw_rc)

log_size = os.path.getsize(log_path) if os.path.exists(log_path) else 0
start_offset = 0 if from_start else log_size
print({POLL_MARKER!r} + json.dumps({{
    "pid": pid,
    "alive": alive,
    "exit_code": exit_code,
    "log_offset": start_offset,
    "log_size": log_size,
}}), flush=True)
"""


def build_poll_python_snippet(remote_out: str, log_offset: int, max_read_bytes: int = 131072) -> str:
    r_out = remote_out.rstrip("/")
    log_path = f"{r_out}/run_v12.log"
    pid_path = f"{r_out}/train.pid"
    exit_path = f"{r_out}/train.exit"
    return f"""import json, os, subprocess
pid_path = {pid_path!r}
log_path = {log_path!r}
exit_path = {exit_path!r}
offset = {int(log_offset)}

pid = None
alive = False
if os.path.exists(pid_path):
    raw = open(pid_path).read().strip()
    if raw.isdigit():
        pid = int(raw)
        res = subprocess.run(["bash", "-lc", f"kill -0 {{pid}} 2>/dev/null"], capture_output=True)
        alive = (res.returncode == 0)

exit_code = None
if os.path.exists(exit_path):
    raw_rc = open(exit_path).read().strip()
    if raw_rc.lstrip("-").isdigit():
        exit_code = int(raw_rc)

new_text = ""
new_offset = offset
if os.path.exists(log_path):
    sz = os.path.getsize(log_path)
    if sz < offset:
        offset = 0
    with open(log_path, "rb") as f:
        f.seek(offset)
        data = f.read({int(max_read_bytes)})
        new_offset = offset + len(data)
    new_text = data.decode("utf-8", errors="replace")

try:
    gpu = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=utilization.gpu,memory.used,memory.total", "--format=csv,noheader,nounits"],
        text=True,
        timeout=5,
    ).strip().replace("\\n", " | ")
except Exception:
    gpu = "n/a"

print({POLL_MARKER!r} + json.dumps({{
    "pid": pid,
    "alive": alive,
    "exit_code": exit_code,
    "log_offset": new_offset,
    "gpu": gpu,
    "text": new_text,
}}), flush=True)
"""


def build_stop_python_snippet(remote_out: str) -> str:
    r_out = remote_out.rstrip("/")
    pid_path = f"{r_out}/train.pid"
    return f"""import json, os, subprocess
pid_path = {pid_path!r}
sent = False
pid = None
if os.path.exists(pid_path):
    raw = open(pid_path).read().strip()
    if raw.isdigit():
        pid = int(raw)
        subprocess.run(["bash", "-lc", f"kill -TERM {{pid}} 2>/dev/null || true"])
        sent = True
print({POLL_MARKER!r} + json.dumps({{"pid": pid, "sent": sent}}), flush=True)
"""


def _colab_env() -> dict[str, str]:
    env = os.environ.copy()
    ca_bundle = "/etc/ssl/certs/ca-bundle.crt"
    if os.path.exists(ca_bundle):
        env.setdefault("SSL_CERT_FILE", ca_bundle)
    return env


def run_short_colab_exec(
    colab_bin: str,
    session: str,
    python_code: str,
    exec_timeout: int = 120,
) -> tuple[bool, dict | None, str]:
    """Run a short-lived `colab exec --timeout <exec_timeout>` via stdin (refreshes token every call)."""
    try:
        cmd = [
            colab_bin,
            "exec",
            "--session",
            session,
            "--timeout",
            str(exec_timeout),
        ]
        res = subprocess.run(
            cmd,
            input=python_code,
            capture_output=True,
            text=True,
            timeout=exec_timeout + 30,
            env=_colab_env(),
        )
        out = (res.stdout or "") + "\n" + (res.stderr or "")
        payload = None
        for line in (res.stdout or "").splitlines():
            idx = line.find(POLL_MARKER)
            if idx >= 0:
                try:
                    payload = json.loads(line[idx + len(POLL_MARKER) :])
                except json.JSONDecodeError:
                    payload = None
        if res.returncode != 0 or payload is None:
            return False, payload, out.strip()[-400:]
        return True, payload, ""
    except subprocess.TimeoutExpired:
        return False, None, f"local subprocess timeout after {exec_timeout + 30}s"
    except Exception as e:
        return False, None, str(e)


def pull_remote_files(
    colab_bin: str,
    session: str,
    remote_out: str,
    local_dir: str,
    filenames: list[str],
    download_timeout: int = 300,
    quiet: bool = False,
) -> list[str]:
    """Atomically download remote checkpoint/log files to `local_dir` via `colab download`.
    Never crashes on transient network/download errors; logs warnings and continues.
    """
    if not local_dir:
        return []
    os.makedirs(local_dir, exist_ok=True)
    pulled = []
    for fn in filenames:
        fn = fn.strip()
        if not fn:
            continue
        rpath = remote_out.rstrip("/") + "/" + fn
        lpath = os.path.join(local_dir, fn)
        tmp_path = lpath + ".tmp"
        cmd = [colab_bin, "download", "--session", session, rpath, tmp_path]
        try:
            res = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=max(30, int(download_timeout)),
                env=_colab_env(),
            )
            if res.returncode == 0 and os.path.exists(tmp_path) and os.path.getsize(tmp_path) > 0:
                os.replace(tmp_path, lpath)
                pulled.append(f"{fn}({os.path.getsize(lpath) / 1e6:.1f}MB)")
            else:
                err_msg = (res.stderr or res.stdout or f"rc={res.returncode}").strip().replace("\n", " ")[:180]
                if not quiet:
                    print(f"[LOCAL-PULL WARN {_utc_now()}] {fn} skipped: {err_msg}", flush=True)
                if os.path.exists(tmp_path):
                    try:
                        os.remove(tmp_path)
                    except OSError:
                        pass
        except subprocess.TimeoutExpired:
            print(f"[LOCAL-PULL WARN {_utc_now()}] {fn} timed out after {download_timeout}s; continuing.", flush=True)
            if os.path.exists(tmp_path):
                try:
                    os.remove(tmp_path)
                except OSError:
                    pass
        except Exception as e:
            print(f"[LOCAL-PULL WARN {_utc_now()}] {fn} error ({e}); continuing.", flush=True)
            if os.path.exists(tmp_path):
                try:
                    os.remove(tmp_path)
                except OSError:
                    pass

    if pulled and not quiet:
        print(f"[LOCAL-PULL {_utc_now()}] synced {', '.join(pulled)} -> {local_dir}", flush=True)
    return pulled


def main():
    p = argparse.ArgumentParser(
        description="Resilient detached Colab V12 training launcher (60s short-lived poll loop + periodic checkpoint puller)"
    )
    p.add_argument("--session", "-s", required=True, help="Colab CLI session name")
    p.add_argument("--remote-cmd", default="", help="Exact shell command to execute inside Colab (not required with --attach)")
    p.add_argument("--attach", action="store_true", help="Attach to existing <remote_out>/train.pid & run_v12.log without launching a new job")
    p.add_argument("--attach-from-start", action="store_true", help="When used with --attach, stream run_v12.log from byte offset 0 instead of current end")
    p.add_argument("--remote-dir", default="/content/v12/rl_lab_v12", help="Remote working directory")
    p.add_argument("--remote-out", default="/content/v12_out", help="Remote output directory for logs/pid/checkpoints")
    p.add_argument("--remote-aue-dir", default="/content/v12/aue", help="Remote AUE directory for @aue/* symlinks")
    p.add_argument("--local-backup-dir", default="", help="Optional local directory for periodic `colab download` backups")
    p.add_argument("--pull-every-min", type=float, default=20.0, help="Minutes between local checkpoint pulls (0=disable)")
    p.add_argument(
        "--pull-files",
        default="latest_ckpt.pt,bc_pretrained.pt,best_policy.pt,ema_final_policy.pt,draft_grpo_policy.pt,stage3_policy.pt,metrics.json,run_v12.log",
    )
    p.add_argument("--poll-sec", "--heartbeat-sec", dest="poll_sec", type=int, default=60, help="Seconds between reconnect polls")
    p.add_argument("--exec-timeout", type=int, default=120, help="Timeout (s) per short-lived `colab exec` poll")
    p.add_argument("--download-timeout", type=int, default=300, help="Timeout (s) per `colab download` call")
    p.add_argument("--colab-bin", default="colab")
    p.add_argument("--dry-run", action="store_true", help="Print detached launch/attach config & polling config without running")
    args = p.parse_args()

    if (not args.attach) and (not args.remote_cmd.strip()):
        p.error("--remote-cmd is required unless --attach is specified")

    remote_out_clean = args.remote_out.rstrip("/")
    remote_script_path = remote_out_clean + "/run_train_v12.sh"
    pull_list = [f.strip() for f in args.pull_files.split(",") if f.strip()]

    if args.attach:
        attach_py = build_attach_python_snippet(args.remote_out, from_start=args.attach_from_start)
        bash_script = ""
        launch_py = ""
    else:
        bash_script = build_remote_bash_script(
            remote_dir=args.remote_dir,
            remote_out=args.remote_out,
            remote_cmd=args.remote_cmd,
            remote_aue_dir=args.remote_aue_dir,
        )
        launch_py = build_launch_python_snippet(remote_script_path, args.remote_out, bash_script)
        attach_py = ""

    if args.dry_run:
        if args.attach:
            print("=== DRY RUN (RESILIENT ATTACH MODE V12) ===")
            print(f"session        : {args.session}")
            print(f"attach_pid     : {remote_out_clean}/train.pid")
            print(f"attach_log     : {remote_out_clean}/run_v12.log (from={'offset 0' if args.attach_from_start else 'current end'})")
        else:
            print("=== DRY RUN (RESILIENT DETACHED MODE V12) ===")
            print(f"session        : {args.session}")
            print(f"remote_script  : {remote_script_path}")
            print(
                f"detach_launch  : nohup setsid bash {shlex.quote(remote_script_path)} "
                f">> {shlex.quote(remote_out_clean + '/run_v12.log')} 2>&1 </dev/null "
                f"& echo $! > {shlex.quote(remote_out_clean + '/train.pid')}"
            )
        print(
            f"poll_loop      : every {args.poll_sec}s -> {args.colab_bin} exec --session {shlex.quote(args.session)} "
            f"--timeout {args.exec_timeout} (stdin)"
        )
        if args.local_backup_dir and args.pull_every_min > 0:
            print(
                f"periodic_pull  : every {args.pull_every_min}m (timeout={args.download_timeout}s) "
                f"-> {args.local_backup_dir} ({pull_list})"
            )
        else:
            print(f"periodic_pull  : disabled (local_backup_dir={args.local_backup_dir!r}, pull_every_min={args.pull_every_min})")
        print("sigint_handler : remote `kill -TERM $(cat train.pid)` + wait <=45s + final pull")
        if not args.attach:
            print("--- Generated Remote Bash Script ---")
            print(bash_script)
        return

    # 1. Either attach to an existing detached remote PID OR launch a new detached process
    if args.attach:
        print(
            f"[COLAB-RUNNER {_utc_now()}] Attaching to existing remote job in {remote_out_clean} "
            f"(session={args.session}, from={'start' if args.attach_from_start else 'end'})...",
            flush=True,
        )
        ok, attach_info, err = run_short_colab_exec(args.colab_bin, args.session, attach_py, exec_timeout=args.exec_timeout)
        if not ok or attach_info is None:
            print(f"[COLAB-RUNNER ERROR {_utc_now()}] Failed to attach to remote training: {err}", flush=True)
            sys.exit(1)
        pid = attach_info.get("pid")
        alive = bool(attach_info.get("alive", False))
        log_offset = int(attach_info.get("log_offset", 0))
        log_size = int(attach_info.get("log_size", 0))
        print(
            f"[COLAB-RUNNER {_utc_now()}] Attached to remote PID={pid} (alive={alive}, log_offset={log_offset}/{log_size})",
            flush=True,
        )
        if pid is None:
            print(f"[COLAB-RUNNER ERROR {_utc_now()}] No valid PID found in {remote_out_clean}/train.pid.", flush=True)
            sys.exit(1)
        immediate_first_poll = args.attach_from_start or (not alive)
    else:
        print(f"[COLAB-RUNNER {_utc_now()}] Launching detached V12 training in {args.remote_dir} (session={args.session})...", flush=True)
        ok, launch_info, err = run_short_colab_exec(args.colab_bin, args.session, launch_py, exec_timeout=args.exec_timeout)
        if not ok or launch_info is None:
            print(f"[COLAB-RUNNER ERROR {_utc_now()}] Failed to launch remote training: {err}", flush=True)
            sys.exit(1)

        pid = launch_info.get("pid", "?")
        log_offset = int(launch_info.get("log_offset", 0))
        print(f"[COLAB-RUNNER {_utc_now()}] Remote detached PID={pid} (log_offset={log_offset})", flush=True)
        immediate_first_poll = False

    stop_requested = False

    def _sig_handler(signum, _frame):
        nonlocal stop_requested
        if not stop_requested:
            stop_requested = True
            print(
                f"\n[COLAB-RUNNER {_utc_now()}] Caught signal {signum}; will send remote SIGTERM & wait up to 45s for graceful checkpoint...",
                flush=True,
            )

    signal.signal(signal.SIGINT, _sig_handler)
    signal.signal(signal.SIGTERM, _sig_handler)

    t0 = time.time()
    last_pull_t = t0
    pull_interval_s = max(60.0, args.pull_every_min * 60.0) if (args.local_backup_dir and args.pull_every_min > 0) else 0.0
    poll_sec = max(10, int(args.poll_sec))
    final_rc = 0
    consec_poll_fails = 0

    while not stop_requested:
        # Sleep in 1s increments so SIGINT is handled immediately!
        if immediate_first_poll:
            immediate_first_poll = False
        else:
            slept = 0
            while slept < poll_sec and not stop_requested:
                time.sleep(1.0)
                slept += 1
            if stop_requested:
                break

        poll_py = build_poll_python_snippet(args.remote_out, log_offset)
        ok, info, err = run_short_colab_exec(args.colab_bin, args.session, poll_py, exec_timeout=args.exec_timeout)
        elapsed_m = (time.time() - t0) / 60.0

        if not ok or info is None:
            consec_poll_fails += 1
            print(
                f"[POLL WARN {_utc_now()} | elapsed={elapsed_m:.1f}m | fail#{consec_poll_fails}] "
                f"colab exec failed ({err}); will reconnect next cycle.",
                flush=True,
            )
            continue

        consec_poll_fails = 0
        log_offset = int(info.get("log_offset", log_offset))
        new_text = info.get("text") or ""
        if new_text:
            sys.stdout.write(new_text)
            if not new_text.endswith("\n"):
                sys.stdout.write("\n")
            sys.stdout.flush()

        alive = bool(info.get("alive", False))
        r_pid = info.get("pid")
        gpu = info.get("gpu", "n/a")
        exit_code = info.get("exit_code")
        print(
            f"[POLL {_utc_now()} | elapsed={elapsed_m:.1f}m | pid={r_pid} | alive={alive} | gpu={gpu}]",
            flush=True,
        )

        if pull_interval_s > 0 and (time.time() - last_pull_t) >= pull_interval_s:
            pull_remote_files(
                args.colab_bin,
                args.session,
                args.remote_out,
                args.local_backup_dir,
                pull_list,
                download_timeout=args.download_timeout,
            )
            last_pull_t = time.time()

        if not alive:
            final_rc = int(exit_code) if exit_code is not None else 137
            print(
                f"[COLAB-RUNNER {_utc_now()}] Remote training exited (rc={final_rc}) after {elapsed_m:.1f}m.",
                flush=True,
            )
            break

    if stop_requested:
        # Send remote kill -TERM $(cat train.pid) and wait up to 45s for graceful checkpoint save!
        stop_py = build_stop_python_snippet(args.remote_out)
        ok_s, s_info, err_s = run_short_colab_exec(args.colab_bin, args.session, stop_py, exec_timeout=args.exec_timeout)
        print(
            f"[COLAB-RUNNER {_utc_now()}] Sent remote SIGTERM (ok={ok_s}, info={s_info}, err={err_s}); waiting up to 45s...",
            flush=True,
        )
        wait_deadline = time.time() + 45.0
        while time.time() < wait_deadline:
            time.sleep(3.0)
            poll_py = build_poll_python_snippet(args.remote_out, log_offset)
            ok_w, w_info, _ = run_short_colab_exec(args.colab_bin, args.session, poll_py, exec_timeout=args.exec_timeout)
            if ok_w and w_info is not None:
                log_offset = int(w_info.get("log_offset", log_offset))
                txt = w_info.get("text") or ""
                if txt:
                    sys.stdout.write(txt)
                    sys.stdout.flush()
                if not w_info.get("alive", False):
                    print(f"[COLAB-RUNNER {_utc_now()}] Remote process exited gracefully.", flush=True)
                    break
        final_rc = 130

    if args.local_backup_dir:
        print(f"[COLAB-RUNNER {_utc_now()}] Running final checkpoint/log pull -> {args.local_backup_dir}...", flush=True)
        pull_remote_files(
            args.colab_bin,
            args.session,
            args.remote_out,
            args.local_backup_dir,
            pull_list,
            download_timeout=args.download_timeout,
        )

    sys.exit(final_rc)


if __name__ == "__main__":
    main()
