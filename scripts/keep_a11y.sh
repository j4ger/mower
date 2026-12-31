#!/usr/bin/env bash
# 真机无障碍保活脚本（宿主机侧）。
#
# 解决 MIUI / HyperOS「游戏加速」抢占无障碍的问题：App 无 WRITE_SECURE_SETTINGS 权限，
# 但 adb 有——由本脚本每 2s 检查并从外部恢复无障碍声明。
#
# 用法: scripts/keep_a11y.sh [serial]
#   Ctrl-C 退出
set -u
ADB_BIN="${ADB_BIN:-$(command -v adb || true)}"
[ -n "$ADB_BIN" ] || ADB_BIN="${ANDROID_HOME:-}/platform-tools/adb"
[ -x "$ADB_BIN" ] || { echo "adb 未找到：进入 nix devShell 或设置 ADB_BIN" >&2; exit 1; }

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
[ -n "$DEV" ] || DEV=$(adb_t 10 "$ADB_BIN" devices | awk '$2=="device"{print $1; exit}')
[ -n "$DEV" ] || { echo "无在线设备（adb devices 为空）" >&2; exit 1; }

SELF="dev.j4ger.mower/dev.j4ger.mower.accessibility.MowerAccessibilityService"
LOG=/tmp/mower_keep_a11y.log

log() { echo "$(date +%H:%M:%S) $*" | tee -a "$LOG"; }

log "启动无障碍保活 dev=$DEV"
adb_t 10 "$ADB_BIN" -s "$DEV" shell "svc power stayon usb; settings put system screen_off_timeout 600000" >/dev/null 2>&1

trap 'log "停止保活"; exit 0' INT TERM
RESTORED=0
while true; do
    CURRENT=$(adb_t 10 "$ADB_BIN" -s "$DEV" shell "settings get secure enabled_accessibility_services" 2>/dev/null | tr -d '\r')
    if [[ "$CURRENT" != *"$SELF"* ]]; then
        # 实测 MIUI 会吞掉「本服务:MIUI 服务」组合写法，只写本服务才稳定生效
        adb_t 10 "$ADB_BIN" -s "$DEV" shell "settings put secure enabled_accessibility_services \"$SELF\"" >/dev/null 2>&1
        adb_t 10 "$ADB_BIN" -s "$DEV" shell "settings put secure accessibility_enabled 1" >/dev/null 2>&1
        RESTORED=$((RESTORED+1))
        log "无障碍被移除 → 已恢复（第 $RESTORED 次）"
    fi
    sleep 2
done
