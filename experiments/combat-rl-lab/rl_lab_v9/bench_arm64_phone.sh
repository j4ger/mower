#!/usr/bin/env bash
# ==============================================================================
# bench_arm64_phone.sh — ARM64-v8a Real-Device ORT & Mower Combat Telemetry Bench
#
# Zero-hardcoded-path benchmark script for an ADB-connected arm64-v8a Android phone:
#   1. Verifies Android 15+ 16 KB ELF page alignment (PT_LOAD >= 0x4000) via
#      `readelf -lW` on `libmower_core.so` and `libonnxruntime.so` (and all other
#      arm64-v8a .so files in the APK).
#   2. Pushes `combat_int8_u8u8.onnx` (and optional `stage.json`) over ADB.
#   3. Benchmarks `intra_op_num_threads = 2` vs `4` (`inter_op = 1`, `spinning = false`,
#      `Level3` — matching `core/src/combat/backend.rs`) directly on the phone's
#      arm64-v8a CPU using the APK's own `libonnxruntime.so`, measuring p50/p90/p95
#      latency (ms) and peak/resident RSS (MB) via `/proc/self/status`.
#   4. Optionally drives Mower `COMBAT_AI` DRY_RUN telemetry capture via ADB
#      broadcasts (`ControlReceiver`) and parses live `hud=...ms` latency +
#      `dumpsys meminfo dev.j4ger.mower`.
#
# Usage examples:
#   # Local 16 KB ELF alignment audit only (no phone required):
#   ./bench_arm64_phone.sh --mode elf-only --apk android/app/build/outputs/apk/debug/app-debug.apk
#
#   # Full arm64-v8a phone ORT benchmark (2T vs 4T) on V9 U8U8 model:
#   ./bench_arm64_phone.sh --model path/to/combat_int8_u8u8.onnx --out ./arm64_bench.json
#
#   # Standalone ORT bench + Mower COMBAT_AI dry-run telemetry capture:
#   ./bench_arm64_phone.sh --mode all --model path/to/combat_int8_u8u8.onnx \
#       --stage android/app/src/main/assets/combat/stages/1-7.json --duration 25
# ==============================================================================
set -euo pipefail

# ------------------------------------------------------------------------------
# Defaults & CLI Parsing (Zero Hardcoded Personal Paths)
# ------------------------------------------------------------------------------
MODE="auto"            # auto | elf-only | ort | mower-dryrun | all
MODEL_PATH=""
STAGE_JSON=""
APK_PATH=""
JNI_DIR=""
ORT_LIB_HOST=""
ORT_BENCH_BIN=""
REPO_ROOT=""
SERIAL="${DEV:-}"
THREADS_LIST="2 4"
WARMUP=10
ITERS=40
DRYRUN_DURATION=20
OUT_JSON=""
KEEP_DEVICE_TMP=0

PKG="dev.j4ger.mower"
CTRL="dev.j4ger.mower.CTRL"
RECV="$PKG/.input.ControlReceiver"
EXT_DIR="/sdcard/Android/data/$PKG/files"
DEV_TMP="/data/local/tmp/mower_bench"

usage() {
  cat <<'EOF'
Usage: bench_arm64_phone.sh [OPTIONS]

Options:
  --mode <mode>         auto (default: elf + ort) | elf-only | ort | mower-dryrun | all
  --model <path>        Path to combat_int8_u8u8.onnx (or any combat .onnx model)
  --stage <path>        Optional stage.json preset to push alongside model
  --apk <path>          APK containing lib/arm64-v8a/{libmower_core,libonnxruntime}.so
  --jni-dir <path>      Optional arm64-v8a jniLibs dir containing libmower_core.so
  --ort-lib <path>      Optional host arm64-v8a libonnxruntime.so (overrides APK extract)
  --ort-bench-bin <p>   Optional prebuilt aarch64-linux-android ORT bench binary
  --repo-root <path>    Optional Mower git repo root (auto-detected via git/PWD)
  --serial <id>         ADB device serial (default: $DEV or first online device)
  --threads "<list>"    Space-separated intra_op_num_threads list (default: "2 4")
  --warmup <N>          Warmup iterations per thread setting (default: 10)
  --iters <N>           Timed iterations per thread setting (default: 40)
  --duration <sec>      Duration in seconds for mower-dryrun telemetry (default: 20)
  --out <path>          Output JSON summary path (default: ./arm64_phone_bench.json)
  --keep-device-tmp     Do not remove /data/local/tmp/mower_bench on exit
  -h, --help            Show this help message
EOF
}

while [ $# -gt 0 ]; do
  case "$1" in
    --mode)           MODE="${2:?missing value for --mode}"; shift 2 ;;
    --model)          MODEL_PATH="${2:?missing value for --model}"; shift 2 ;;
    --stage)          STAGE_JSON="${2:?missing value for --stage}"; shift 2 ;;
    --apk)            APK_PATH="${2:?missing value for --apk}"; shift 2 ;;
    --jni-dir)        JNI_DIR="${2:?missing value for --jni-dir}"; shift 2 ;;
    --ort-lib)        ORT_LIB_HOST="${2:?missing value for --ort-lib}"; shift 2 ;;
    --ort-bench-bin)  ORT_BENCH_BIN="${2:?missing value for --ort-bench-bin}"; shift 2 ;;
    --repo-root)      REPO_ROOT="${2:?missing value for --repo-root}"; shift 2 ;;
    --serial)         SERIAL="${2:?missing value for --serial}"; shift 2 ;;
    --threads)        THREADS_LIST="${2:?missing value for --threads}"; shift 2 ;;
    --warmup)         WARMUP="${2:?missing value for --warmup}"; shift 2 ;;
    --iters)          ITERS="${2:?missing value for --iters}"; shift 2 ;;
    --duration)       DRYRUN_DURATION="${2:?missing value for --duration}"; shift 2 ;;
    --out)            OUT_JSON="${2:?missing value for --out}"; shift 2 ;;
    --keep-device-tmp) KEEP_DEVICE_TMP=1; shift ;;
    -h|--help)        usage; exit 0 ;;
    *) echo "[ERROR] Unknown option: $1" >&2; usage >&2; exit 2 ;;
  esac
done

case "$MODE" in
  auto|elf-only|ort|mower-dryrun|all) ;;
  *) echo "[ERROR] Invalid --mode '$MODE' (expected: auto|elf-only|ort|mower-dryrun|all)" >&2; exit 2 ;;
esac

# Auto-detect repo root if inside git tree
if [ -z "$REPO_ROOT" ]; then
  REPO_ROOT="$(git rev-parse --show-toplevel 2>/dev/null || pwd)"
fi

if [ -z "$APK_PATH" ]; then
  for cand in \
    "$REPO_ROOT/android/app/build/outputs/apk/release/app-release.apk" \
    "$REPO_ROOT/android/app/build/outputs/apk/debug/app-debug.apk"; do
    if [ -f "$cand" ]; then
      APK_PATH="$cand"
      break
    fi
  done
fi

if [ -z "$JNI_DIR" ] && [ -d "$REPO_ROOT/android/app/src/main/jniLibs/arm64-v8a" ]; then
  JNI_DIR="$REPO_ROOT/android/app/src/main/jniLibs/arm64-v8a"
fi

if [ -z "$OUT_JSON" ]; then
  OUT_JSON="$(pwd)/arm64_phone_bench.json"
fi

WORK_TMP="$(mktemp -d -t mower_arm64_bench.XXXXXX)"
cleanup() {
  rm -rf "$WORK_TMP"
  if [ "$KEEP_DEVICE_TMP" -eq 0 ] && [ -n "${ADB_CMD_READY:-}" ]; then
    "${A[@]}" shell "rm -rf '$DEV_TMP'" >/dev/null 2>&1 || true
  fi
}
trap cleanup EXIT

log() { echo "[bench-arm64] $*"; }
warn() { echo "[bench-arm64][WARN] $*" >&2; }
die() { echo "[bench-arm64][ERROR] $*" >&2; exit 1; }

# ------------------------------------------------------------------------------
# Step 1: 16 KB ELF Page Alignment Verification (PT_LOAD >= 0x4000)
# ------------------------------------------------------------------------------
ELF_REPORT_JSON="$WORK_TMP/elf_report.json"

check_elf_16k() {
  local readelf_bin
  readelf_bin="$(command -v readelf || command -v llvm-readelf || true)"
  [ -n "$readelf_bin" ] || die "readelf / llvm-readelf not found in PATH"

  local extract_dir="$WORK_TMP/apk_arm64_libs"
  mkdir -p "$extract_dir"

  if [ -n "$APK_PATH" ] && [ -f "$APK_PATH" ]; then
    command -v unzip >/dev/null 2>&1 || die "unzip not found in PATH (needed to inspect $APK_PATH)"
    log "Extracting arm64-v8a native libraries from APK: $APK_PATH"
    unzip -qo "$APK_PATH" "lib/arm64-v8a/*.so" -d "$extract_dir" || true
  fi

  local so_files=()
  if [ -d "$extract_dir/lib/arm64-v8a" ]; then
    while IFS= read -r -d '' f; do
      so_files+=("$f")
    done < <(find "$extract_dir/lib/arm64-v8a" -maxdepth 1 -name '*.so' -print0 | sort -z)
  fi

  # Include standalone JNI_DIR/libmower_core.so or --ort-lib if not already covered by APK
  if [ -n "$JNI_DIR" ] && [ -f "$JNI_DIR/libmower_core.so" ] && [ ! -f "$extract_dir/lib/arm64-v8a/libmower_core.so" ]; then
    so_files+=("$JNI_DIR/libmower_core.so")
  fi
  if [ -n "$ORT_LIB_HOST" ] && [ -f "$ORT_LIB_HOST" ] && [ ! -f "$extract_dir/lib/arm64-v8a/libonnxruntime.so" ]; then
    so_files+=("$ORT_LIB_HOST")
  fi

  # Remember extracted libonnxruntime.so for pushing to device if --ort-lib wasn't explicitly set
  if [ -z "$ORT_LIB_HOST" ] && [ -f "$extract_dir/lib/arm64-v8a/libonnxruntime.so" ]; then
    ORT_LIB_HOST="$extract_dir/lib/arm64-v8a/libonnxruntime.so"
  fi

  if [ "${#so_files[@]}" -eq 0 ]; then
    die "No arm64-v8a .so files found (pass --apk or --jni-dir/--ort-lib)"
  fi

  log "Checking Android 15+ 16 KB ELF page alignment (PT_LOAD Align >= 0x4000) via $readelf_bin:"
  local any_fail=0
  local found_mower=0
  local found_ort=0
  local entries_file="$WORK_TMP/elf_entries.jsonl"
  : > "$entries_file"

  for so in "${so_files[@]}"; do
    local base size_mb arch aligns min_align_dec pass_flag
    base="$(basename "$so")"
    [ "$base" = "libmower_core.so" ] && found_mower=1
    [ "$base" = "libonnxruntime.so" ] && found_ort=1
    size_mb="$(awk -v s="$(wc -c < "$so")" 'BEGIN{printf "%.2f", s/1048576.0}')"
    arch="$("$readelf_bin" -h "$so" 2>/dev/null | awk -F: '/Machine:/{gsub(/^[ \t]+/,"",$2); print $2; exit}')"

    # readelf -lW prints each LOAD segment on a single line; last field is Align (e.g. 0x4000 or 0x10000)
    aligns="$("$readelf_bin" -lW "$so" 2>/dev/null | awk '$1=="LOAD"{print $NF}')"
    [ -n "$aligns" ] || die "Failed to read PT_LOAD headers from $so"

    min_align_dec=""
    pass_flag="true"
    while IFS= read -r al; do
      [ -n "$al" ] || continue
      local dec
      dec=$((al))
      if [ -z "$min_align_dec" ] || [ "$dec" -lt "$min_align_dec" ]; then
        min_align_dec="$dec"
      fi
      if [ "$dec" -lt 16384 ]; then
        pass_flag="false"
        any_fail=1
      fi
    done <<< "$aligns"

    local min_hex
    min_hex="$(printf '0x%x' "$min_align_dec")"
    local status_str="PASS"
    [ "$pass_flag" = "true" ] || status_str="FAIL (<0x4000)"
    printf "  %-30s %7s MB | %-14s | min_PT_LOAD=%-8s | %s\n" \
      "$base" "$size_mb" "${arch:-unknown}" "$min_hex" "$status_str"

    printf '{"lib":"%s","size_mb":%s,"arch":"%s","min_pt_load_align":"%s","min_pt_load_bytes":%d,"aligned_16kb":%s}\n' \
      "$base" "$size_mb" "${arch:-unknown}" "$min_hex" "$min_align_dec" "$pass_flag" >> "$entries_file"
  done

  if [ "$found_mower" -eq 0 ]; then
    warn "libmower_core.so was not found in checked targets (run scripts/build-core.sh or pass --apk/--jni-dir)"
  fi
  if [ "$found_ort" -eq 0 ]; then
    warn "libonnxruntime.so was not found in checked targets (pass --apk or --ort-lib)"
  fi

  python3 - "$entries_file" "$ELF_REPORT_JSON" "$found_mower" "$found_ort" <<'PY'
import json, sys
entries = [json.loads(line) for line in open(sys.argv[1]) if line.strip()]
out = {
    "all_16kb_aligned": all(e["aligned_16kb"] for e in entries),
    "libmower_core_checked": bool(int(sys.argv[3])),
    "libonnxruntime_checked": bool(int(sys.argv[4])),
    "libraries": entries,
}
with open(sys.argv[2], "w") as f:
    json.dump(out, f, indent=2)
PY

  if [ "$any_fail" -ne 0 ]; then
    die "16 KB ELF page alignment FAILED! Android 15+ requires PT_LOAD Align >= 0x4000 on all arm64-v8a .so files."
  fi
  log "16 KB ELF alignment check PASSED for all ${#so_files[@]} arm64-v8a libraries."
}

check_elf_16k

if [ "$MODE" = "elf-only" ]; then
  cp "$ELF_REPORT_JSON" "$OUT_JSON"
  log "Mode 'elf-only' complete. Report written to: $OUT_JSON"
  exit 0
fi

# ------------------------------------------------------------------------------
# Step 2: ADB Device Discovery & arm64-v8a Capability Probe
# ------------------------------------------------------------------------------
ADB_BIN="${ADB_BIN:-$(command -v adb || true)}"
[ -n "$ADB_BIN" ] || ADB_BIN="${ANDROID_HOME:-}/platform-tools/adb"
[ -x "$ADB_BIN" ] || die "adb not found in PATH or ANDROID_HOME/platform-tools (enter nix develop .#android or set ADB_BIN)"

if [ -z "$SERIAL" ]; then
  SERIAL="$("$ADB_BIN" devices 2>/dev/null | awk '$2=="device"{print $1; exit}')"
fi
[ -n "$SERIAL" ] || die "No online ADB device detected (plug in arm64-v8a phone with USB debugging or pass --serial)"

A=("$ADB_BIN" -s "$SERIAL")
ADB_CMD_READY=1

DEV_ABI="$("${A[@]}" shell getprop ro.product.cpu.abi | tr -d '\r\n')"
DEV_MODEL="$("${A[@]}" shell getprop ro.product.model | tr -d '\r\n')"
DEV_SOC="$("${A[@]}" shell getprop ro.board.platform | tr -d '\r\n')"
DEV_SDK="$("${A[@]}" shell getprop ro.build.version.sdk | tr -d '\r\n')"
DEV_RELEASE="$("${A[@]}" shell getprop ro.build.version.release | tr -d '\r\n')"
DEV_CPUS="$("${A[@]}" shell nproc | tr -d '\r\n')"
DEV_MEM_KB="$("${A[@]}" shell awk '/MemTotal:/{print $2}' /proc/meminfo | tr -d '\r\n')"
DEV_CPU_FREQS="$("${A[@]}" shell 'for f in /sys/devices/system/cpu/cpu*/cpufreq/cpuinfo_max_freq; do [ -r "$f" ] && cat "$f"; done | sort -n | uniq -c' 2>/dev/null | tr '\r\n' '; ' || true)"

log "Connected device: serial=$SERIAL model='$DEV_MODEL' soc='$DEV_SOC' abi=$DEV_ABI Android=$DEV_RELEASE(SDK $DEV_SDK) cpus=$DEV_CPUS ram=$(( ${DEV_MEM_KB:-0} / 1024 ))MB"
[ -n "$DEV_CPU_FREQS" ] && log "CPU max freq clusters (count kHz): $DEV_CPU_FREQS"

if [ "$DEV_ABI" != "arm64-v8a" ]; then
  die "Connected device ABI is '$DEV_ABI', expected 'arm64-v8a' real phone!"
fi

[ -n "$MODEL_PATH" ] || die "--model <path/to/combat_int8_u8u8.onnx> is required for on-device benchmarking"
[ -f "$MODEL_PATH" ] || die "Model file not found: $MODEL_PATH"
if [ -n "$STAGE_JSON" ] && [ ! -f "$STAGE_JSON" ]; then
  die "Stage JSON file not found: $STAGE_JSON"
fi

# ------------------------------------------------------------------------------
# Step 3: Build/Locate Standalone aarch64-linux-android ORT Bench Runner
# ------------------------------------------------------------------------------
# Dynamically loads the APK's libonnxruntime.so (`ort` load-dynamic, api-20 — exact
# same crate & SessionOptions as core/src/combat/backend.rs), auto-reads all input
# tensor shapes & element types (works on BOTH V9 13-input U8U8 and V7 12-input!),
# benchmarks intra_op_num_threads=2 vs 4, and reports p50/p90/p95 ms + VmRSS/VmHWM.
build_standalone_ort_runner() {
  local cache_dir="${XDG_CACHE_HOME:-${TMPDIR:-/tmp}}/mower_arm64_ort_bench_runner"
  local bin_path="$cache_dir/target/aarch64-linux-android/release/mower_ort_bench"

  if [ -n "$ORT_BENCH_BIN" ]; then
    [ -x "$ORT_BENCH_BIN" ] || die "--ort-bench-bin is not executable: $ORT_BENCH_BIN"
    echo "$ORT_BENCH_BIN"
    return 0
  fi

  mkdir -p "$cache_dir/src"
  cat > "$cache_dir/Cargo.toml" <<'TOML'
[package]
name = "mower_ort_bench"
version = "0.1.0"
edition = "2021"

[dependencies]
ort = { version = "2.0.0-rc.15", default-features = false, features = ["load-dynamic", "std", "api-20"] }
TOML

  cat > "$cache_dir/src/main.rs" <<'RUST'
use ort::session::{builder::GraphOptimizationLevel, Session, SessionInputValue};
use ort::value::{Tensor, TensorElementType, ValueType};
use std::env;
use std::fs;
use std::time::Instant;

fn read_proc_rss_mb() -> (f64, f64) {
    let text = fs::read_to_string("/proc/self/status").unwrap_or_default();
    let mut rss_kb = 0.0f64;
    let mut hwm_kb = 0.0f64;
    for line in text.lines() {
        if let Some(rest) = line.strip_prefix("VmRSS:") {
            if let Some(v) = rest.split_whitespace().next().and_then(|s| s.parse::<f64>().ok()) {
                rss_kb = v;
            }
        } else if let Some(rest) = line.strip_prefix("VmHWM:") {
            if let Some(v) = rest.split_whitespace().next().and_then(|s| s.parse::<f64>().ok()) {
                hwm_kb = v;
            }
        }
    }
    (rss_kb / 1024.0, hwm_kb / 1024.0)
}

fn percentile(sorted: &[f64], p: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let idx = ((sorted.len() - 1) as f64 * p).round() as usize;
    sorted[idx.min(sorted.len() - 1)]
}

fn make_zero_inputs(session: &Session) -> Vec<SessionInputValue<'static>> {
    let mut out = Vec::with_capacity(session.inputs().len());
    for inp in session.inputs() {
        let name = inp.name().to_string();
        let (ety, dims): (TensorElementType, Vec<usize>) = match inp.dtype() {
            ValueType::Tensor { ty, shape, .. } => {
                let d = shape
                    .iter()
                    .map(|&v| if v > 0 { v as usize } else { 1usize })
                    .collect();
                (*ty, d)
            }
            other => panic!("Unsupported non-tensor input {name}: {other:?}"),
        };
        let n: usize = dims.iter().product::<usize>().max(1);
        let val: SessionInputValue<'static> = match ety {
            TensorElementType::Float32 => {
                let mut v = vec![0.0f32; n];
                // Keep grid valid_mask channel 0 = 1.0 and action masks = 1.0 for realistic routing
                if name.contains("mask") || name == "grid" || name == "grid0" || name == "cand_valid" {
                    for x in v.iter_mut().take(n.min(2048)) {
                        *x = 1.0;
                    }
                }
                Tensor::from_array((dims, v)).unwrap().into()
            }
            TensorElementType::Int16 => Tensor::from_array((dims, vec![0i16; n])).unwrap().into(),
            TensorElementType::Int32 => Tensor::from_array((dims, vec![0i32; n])).unwrap().into(),
            TensorElementType::Int64 => Tensor::from_array((dims, vec![0i64; n])).unwrap().into(),
            TensorElementType::Uint8 => Tensor::from_array((dims, vec![0u8; n])).unwrap().into(),
            TensorElementType::Bool => Tensor::from_array((dims, vec![true; n])).unwrap().into(),
            other => panic!("Unsupported element type for input {name}: {other:?}"),
        };
        out.push(val);
    }
    out
}

fn main() {
    let args: Vec<String> = env::args().collect();
    if args.len() < 6 {
        eprintln!("Usage: mower_ort_bench <libonnxruntime.so> <model.onnx> <intra_threads> <warmup> <iters>");
        std::process::exit(2);
    }
    let ort_lib = &args[1];
    let model_path = &args[2];
    let threads: usize = args[3].parse().expect("intra_threads");
    let warmup: usize = args[4].parse().expect("warmup");
    let iters: usize = args[5].parse().expect("iters");

    let t_load = Instant::now();
    let env = ort::init_from(ort_lib)
        .expect("ort::init_from")
        .build()
        .expect("Environment::build");
    let mut session = Session::builder(&env)
        .expect("Session::builder")
        .with_optimization_level(GraphOptimizationLevel::Level3)
        .expect("opt level")
        .with_intra_threads(threads)
        .expect("intra_threads")
        .with_inter_threads(1)
        .expect("inter_threads")
        .with_intra_op_spinning(false)
        .expect("intra_op_spinning")
        .commit_from_file(model_path)
        .expect("commit_from_file");
    let load_ms = t_load.elapsed().as_secs_f64() * 1000.0;

    let inputs = make_zero_inputs(&session);
    for _ in 0..warmup {
        let _ = session.run(inputs.as_slice()).expect("warmup run");
    }

    let mut times = Vec::with_capacity(iters);
    for _ in 0..iters {
        let t0 = Instant::now();
        let _ = session.run(inputs.as_slice()).expect("bench run");
        times.push(t0.elapsed().as_secs_f64() * 1000.0);
    }
    times.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let mean = times.iter().sum::<f64>() / (times.len().max(1) as f64);
    let p50 = percentile(&times, 0.50);
    let p90 = percentile(&times, 0.90);
    let p95 = percentile(&times, 0.95);
    let min = *times.first().unwrap_or(&0.0);
    let max = *times.last().unwrap_or(&0.0);
    let (rss_mb, hwm_mb) = read_proc_rss_mb();

    println!(
        "{{\"threads\":{threads},\"warmup\":{warmup},\"iters\":{iters},\"n_inputs\":{},\"n_outputs\":{},\"load_ms\":{load_ms:.2},\"mean_ms\":{mean:.2},\"p50_ms\":{p50:.2},\"p90_ms\":{p90:.2},\"p95_ms\":{p95:.2},\"min_ms\":{min:.2},\"max_ms\":{max:.2},\"vm_rss_mb\":{rss_mb:.2},\"vm_hwm_mb\":{hwm_mb:.2}}}",
        session.inputs().len(),
        session.outputs().len(),
    );
}
RUST

  # Build with cargo-ndk if available (matches scripts/build-core.sh; requires default nix devShell or NDK)
  if ! command -v cargo >/dev/null 2>&1 || ! command -v cargo-ndk >/dev/null 2>&1; then
    return 1
  fi
  [ -n "${ANDROID_NDK_HOME:-}" ] || return 1

  log "Cross-compiling standalone arm64-v8a ORT benchmark runner (cache: $cache_dir)..." >&2
  (
    cd "$cache_dir"
    RUSTFLAGS="-C link-arg=-Wl,-z,max-page-size=16384 ${RUSTFLAGS:-}" \
      cargo ndk -t arm64-v8a build --release >&2
  )
  [ -x "$bin_path" ] || return 1
  echo "$bin_path"
}

ORT_RESULTS_JSON="$WORK_TMP/ort_results.json"
echo "[]" > "$ORT_RESULTS_JSON"

run_standalone_ort_bench() {
  [ -n "$ORT_LIB_HOST" ] && [ -f "$ORT_LIB_HOST" ] || die "arm64-v8a libonnxruntime.so not found (pass --apk or --ort-lib)"

  local runner_bin=""
  if runner_bin="$(build_standalone_ort_runner)"; then
    log "Using standalone arm64-v8a ORT runner: $runner_bin"
  else
    die "Could not build arm64-v8a ORT runner (enter 'nix develop' so cargo + cargo-ndk + ANDROID_NDK_HOME are available, or pass --ort-bench-bin)"
  fi

  local model_base
  model_base="$(basename "$MODEL_PATH")"

  log "Pushing model, libonnxruntime.so, and bench runner to $DEV_TMP ..."
  "${A[@]}" shell "mkdir -p '$DEV_TMP'"
  "${A[@]}" push "$runner_bin" "$DEV_TMP/mower_ort_bench" >/dev/null
  "${A[@]}" push "$ORT_LIB_HOST" "$DEV_TMP/libonnxruntime.so" >/dev/null
  "${A[@]}" push "$MODEL_PATH" "$DEV_TMP/$model_base" >/dev/null
  if [ -n "$STAGE_JSON" ]; then
    "${A[@]}" push "$STAGE_JSON" "$DEV_TMP/stage.json" >/dev/null
  fi
  "${A[@]}" shell "chmod 755 '$DEV_TMP/mower_ort_bench'"

  local raw_lines="$WORK_TMP/ort_lines.jsonl"
  : > "$raw_lines"

  log "Running arm64-v8a ORT benchmark ($model_base | warmup=$WARMUP, iters=$ITERS | threads: $THREADS_LIST):"
  printf "  %-8s | %-8s | %-8s | %-8s | %-8s | %-9s | %-9s\n" \
    "Threads" "p50(ms)" "p90(ms)" "p95(ms)" "mean(ms)" "VmRSS(MB)" "VmHWM(MB)"
  printf "  %s\n" "----------------------------------------------------------------------------"

  for th in $THREADS_LIST; do
    local line
    line="$("${A[@]}" shell "LD_LIBRARY_PATH='$DEV_TMP' '$DEV_TMP/mower_ort_bench' '$DEV_TMP/libonnxruntime.so' '$DEV_TMP/$model_base' '$th' '$WARMUP' '$ITERS'" | tr -d '\r' | tail -n 1)"
    echo "$line" >> "$raw_lines"
    python3 - "$line" <<'PY'
import json, sys
d = json.loads(sys.argv[1])
print(f"  {d['threads']:<8} | {d['p50_ms']:<8.2f} | {d['p90_ms']:<8.2f} | {d['p95_ms']:<8.2f} | {d['mean_ms']:<8.2f} | {d['vm_rss_mb']:<9.2f} | {d['vm_hwm_mb']:<9.2f}")
PY
  done

  python3 - "$raw_lines" "$ORT_RESULTS_JSON" <<'PY'
import json, sys
rows = [json.loads(line) for line in open(sys.argv[1]) if line.strip()]
with open(sys.argv[2], "w") as f:
    json.dump(rows, f, indent=2)
PY
}

# ------------------------------------------------------------------------------
# Step 4: Optional Mower COMBAT_AI DRY_RUN Telemetry Capture (via ControlReceiver)
# ------------------------------------------------------------------------------
DRYRUN_RESULTS_JSON="$WORK_TMP/dryrun_results.json"
echo "null" > "$DRYRUN_RESULTS_JSON"

run_mower_dryrun_telemetry() {
  log "Pushing model to Mower external override dir ($EXT_DIR/models/combat_v7/)..."
  "${A[@]}" shell "mkdir -p '$EXT_DIR/models/combat_v7'"
  "${A[@]}" push "$MODEL_PATH" "$EXT_DIR/models/combat_v7/combat.onnx" >/dev/null
  if [ -n "$STAGE_JSON" ]; then
    "${A[@]}" push "$STAGE_JSON" "$EXT_DIR/models/combat_v7/stage.json" >/dev/null
  fi

  # Switch Mower into COMBAT_AI + DRY_RUN (zero-touch hard lock) and hot-reload model
  "${A[@]}" shell am broadcast -n "$RECV" -a "$CTRL" --es cmd combat_on >/dev/null
  "${A[@]}" shell am broadcast -n "$RECV" -a "$CTRL" --es cmd combat_dry_run >/dev/null
  "${A[@]}" shell am broadcast -n "$RECV" -a "$CTRL" --es cmd combat_reload >/dev/null
  sleep 1.5

  log "Sampling Mower COMBAT_AI DRY_RUN status telemetry for ${DRYRUN_DURATION}s..."
  local samples_file="$WORK_TMP/dryrun_status.txt"
  : > "$samples_file"
  local end_ts=$(( $(date +%s) + DRYRUN_DURATION ))
  while [ "$(date +%s)" -lt "$end_ts" ]; do
    "${A[@]}" shell am broadcast -n "$RECV" -a "$CTRL" --es cmd status >/dev/null
    sleep 1
    "${A[@]}" shell logcat -d -s Mower:I 2>/dev/null | grep "status:" | tail -n 1 | tr -d '\r' >> "$samples_file" || true
  done

  local meminfo_file="$WORK_TMP/meminfo.txt"
  "${A[@]}" shell dumpsys meminfo "$PKG" 2>/dev/null | tr -d '\r' > "$meminfo_file" || true
  local pid
  pid="$("${A[@]}" shell pidof "$PKG" 2>/dev/null | tr -d '\r\n' | awk '{print $1}' || true)"
  local proc_rss_kb="0"
  if [ -n "$pid" ]; then
    proc_rss_kb="$("${A[@]}" shell awk '/VmRSS:/{print $2}' "/proc/$pid/status" 2>/dev/null | tr -d '\r\n' || echo 0)"
  fi

  python3 - "$samples_file" "$meminfo_file" "$proc_rss_kb" "$DRYRUN_RESULTS_JSON" <<'PY'
import json, re, sys
lines = [l.strip() for l in open(sys.argv[1]) if l.strip()]
lats = []
fps_vals = []
for l in lines:
    m = re.search(r"hud=[^\s]*\(([0-9.]+)fps,([0-9.]+)ms,", l)
    if m:
        fps_vals.append(float(m.group(1)))
        lat = float(m.group(2))
        if lat > 0:
            lats.append(lat)

mem_text = open(sys.argv[2]).read()
total_pss_kb = None
native_heap_kb = None
m_pss = re.search(r"TOTAL PSS:\s*(\d+)", mem_text) or re.search(r"TOTAL\s+(\d+)", mem_text)
if m_pss:
    total_pss_kb = int(m_pss.group(1))
m_nh = re.search(r"Native Heap\s+(\d+)", mem_text)
if m_nh:
    native_heap_kb = int(m_nh.group(1))

def pct(arr, p):
    if not arr:
        return None
    s = sorted(arr)
    return round(s[min(len(s) - 1, int(round((len(s) - 1) * p)))], 2)

out = {
    "status_samples": len(lines),
    "nonzero_latency_samples": len(lats),
    "p50_ms": pct(lats, 0.50),
    "p95_ms": pct(lats, 0.95),
    "mean_fps": round(sum(fps_vals) / len(fps_vals), 2) if fps_vals else None,
    "total_pss_mb": round(total_pss_kb / 1024.0, 2) if total_pss_kb is not None else None,
    "native_heap_mb": round(native_heap_kb / 1024.0, 2) if native_heap_kb is not None else None,
    "vm_rss_mb": round(int(sys.argv[3] or 0) / 1024.0, 2),
    "last_status": lines[-1] if lines else None,
}
with open(sys.argv[4], "w") as f:
    json.dump(out, f, indent=2)
print("[bench-arm64] Mower DRY_RUN telemetry:", json.dumps(out))
PY
}

if [ "$MODE" = "auto" ] || [ "$MODE" = "ort" ] || [ "$MODE" = "all" ]; then
  run_standalone_ort_bench
fi
if [ "$MODE" = "mower-dryrun" ] || [ "$MODE" = "all" ]; then
  run_mower_dryrun_telemetry
fi

# ------------------------------------------------------------------------------
# Step 5: Assemble Final JSON Report
# ------------------------------------------------------------------------------
python3 - "$ELF_REPORT_JSON" "$ORT_RESULTS_JSON" "$DRYRUN_RESULTS_JSON" "$OUT_JSON" \
  "$SERIAL" "$DEV_MODEL" "$DEV_SOC" "$DEV_ABI" "$DEV_RELEASE" "$DEV_SDK" "$DEV_CPUS" "$DEV_MEM_KB" "$MODEL_PATH" <<'PY'
import json, os, sys
elf_rep = json.load(open(sys.argv[1]))
ort_rep = json.load(open(sys.argv[2]))
dry_rep = json.load(open(sys.argv[3]))
out_path = sys.argv[4]
model_path = sys.argv[13]

summary = {
    "device": {
        "serial": sys.argv[5],
        "model": sys.argv[6],
        "soc": sys.argv[7],
        "abi": sys.argv[8],
        "android_release": sys.argv[9],
        "android_sdk": int(sys.argv[10] or 0),
        "cpu_cores": int(sys.argv[11] or 0),
        "ram_mb": round(int(sys.argv[12] or 0) / 1024.0, 1),
    },
    "model": {
        "name": os.path.basename(model_path),
        "size_mb": round(os.path.getsize(model_path) / 1e6, 2) if os.path.isfile(model_path) else None,
    },
    "elf_16kb_check": elf_rep,
    "ort_bench_arm64": ort_rep,
    "mower_dryrun_telemetry": dry_rep,
}
with open(out_path, "w") as f:
    json.dump(summary, f, indent=2)
print(f"[bench-arm64] Saved full ARM64 phone benchmark report -> {out_path}")
PY
