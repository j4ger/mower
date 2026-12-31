#!/usr/bin/env bash
# 一键构建安装 + 广播就绪探测 + 自动恢复无障碍（绕过 MIUI 重装后需手动重开的问题）。
#
# 用法: scripts/deploy.sh [serial]
# 前置: 已进入 android devShell（或本机 PATH 已有 JDK17 + ANDROID_HOME + adb），
#       且已跑过 scripts/build-core.sh 生成 jniLibs 与 UniFFI 绑定。
# 流程: (cd android && ./gradlew assembleDebug) → adb install → 拉起 App 并等待广播就绪 → 恢复并核验无障碍与 PROJECT_MEDIA
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

ADB_BIN="${ADB_BIN:-$(command -v adb || true)}"
[ -n "$ADB_BIN" ] || ADB_BIN="${ANDROID_HOME:-}/platform-tools/adb"
[ -x "$ADB_BIN" ] || { echo "adb 未找到：请先进入 nix develop .#android 或设置 ADB_BIN" >&2; exit 1; }

TIMEOUT_BIN="$(command -v timeout || true)"
adb_t() {
  local secs="$1"; shift
  if [ -n "$TIMEOUT_BIN" ]; then
    "$TIMEOUT_BIN" "$secs" "$@"
  else
    "$@"
  fi
}

DEV="${1:-${DEV:-}}"
if [ -z "$DEV" ]; then
  DEV=$(adb_t 10 "$ADB_BIN" devices 2>/dev/null | awk '$2=="device"{print $1; exit}')
fi
[ -n "$DEV" ] || { echo "无在线设备（adb devices 为空），可传参或设置 DEV=serial" >&2; exit 1; }

PKG="dev.j4ger.mower"
CTRL="dev.j4ger.mower.CTRL"
RECV="$PKG/.input.ControlReceiver"
SELF="$PKG/dev.j4ger.mower.accessibility.MowerAccessibilityService"
APK="$ROOT/android/app/build/outputs/apk/debug/app-debug.apk"

echo "[1/4] 构建 APK (dev=$DEV)"
build_log=$(mktemp)
if ! (cd "$ROOT/android" && ./gradlew assembleDebug --console=plain) >"$build_log" 2>&1; then
  grep -E "^e: |error:|FAILURE" "$build_log" | head -20
  echo "构建失败（完整日志见 $build_log）" >&2
  exit 1
fi
grep -E "^e: |BUILD" "$build_log" | head -20
rm -f "$build_log"
[ -f "$APK" ] || { echo "构建产物缺失：$APK" >&2; exit 1; }

# 防「构建失败但仍装了旧包」：APK 必须比所有源码/资产新（排除生成物目录）。
newest_src=$(find android/app/src core/src -type f -newer "$APK" \
  -not -path 'android/app/src/main/java/uniffi/*' \
  -not -path 'android/app/src/main/jniLibs/*' \
  -print -quit 2>/dev/null || true)
[ -z "$newest_src" ] || {
  echo "APK 早于源文件（$newest_src），请确认已重跑 scripts/build-core.sh 与 gradlew" >&2
  exit 1
}

echo "[2/4] 安装"
adb_t 120 "$ADB_BIN" -s "$DEV" install -r "$APK" 2>&1 | tail -1

echo "[3/4] 拉起 App 并等待广播就绪"
adb_t 10 "$ADB_BIN" -s "$DEV" logcat -c || true
adb_t 15 "$ADB_BIN" -s "$DEV" shell "am force-stop $PKG && am start -n $PKG/.MainActivity" >/dev/null 2>&1
ready=0
for _ in $(seq 1 12); do
  out=$(adb_t 10 "$ADB_BIN" -s "$DEV" shell am broadcast --include-stopped-packages \
    -n "$RECV" -a "$CTRL" --es cmd status 2>/dev/null || true)
  if [[ "$out" == *"status:"* ]]; then
    ready=1
    break
  fi
  sleep 0.5
done
[ "$ready" -eq 1 ] || echo "警告：等待 ControlReceiver 响应超时，仍继续尝试恢复无障碍" >&2

# 必须先拉起 App 再写 a11y：刚装完包时服务记录尚未注册，settings put 会被丢弃；
# 且 MIUI 会吞掉「本服务:MIUI 服务」的组合写法，只写自己才生效。
echo "[4/4] 恢复并核验无障碍与 PROJECT_MEDIA"
adb_t 15 "$ADB_BIN" -s "$DEV" shell "
  settings put secure enabled_accessibility_services $SELF
  settings put secure accessibility_enabled 1
  appops set $PKG PROJECT_MEDIA allow >/dev/null 2>&1 || true
  svc power stayon usb
  settings put system screen_off_timeout 600000
" >/dev/null 2>&1 || true

after=$(adb_t 10 "$ADB_BIN" -s "$DEV" shell settings get secure enabled_accessibility_services 2>/dev/null | tr -d '\r' || true)
if [[ "$after" != *"$SELF"* ]]; then
  echo "警告：无障碍写入被系统还原（after: $after），请在系统设置手动勾选" >&2
fi

echo "部署完成：dev=$DEV"
