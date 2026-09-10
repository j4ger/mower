#!/usr/bin/env bash
# 真机调试一键流水线（宿主机侧）。
#
# 解决 MIUI「游戏加速」抢占无障碍的问题：App 无 WRITE_SECURE_SETTINGS 权限，
# 但 adb 有——故由本脚本每 2s 检查并从外部恢复无障碍声明。
#
# 用法: training/collect/debug_pipeline.sh [serial]
#   ctrl-c 退出（会同时停掉保活）
set -u
# adb 探测：PATH → ANDROID_HOME → 报错（devShell 内 adb 一定在 PATH）
ADB_BIN="${ADB_BIN:-$(command -v adb || true)}"
[ -n "$ADB_BIN" ] || ADB_BIN="${ANDROID_HOME:-}/platform-tools/adb"
[ -x "$ADB_BIN" ] || { echo "adb 未找到：进入 nix devShell 或设置 ADB_BIN" >&2; exit 1; }
# 设备：第一参数可指定；缺省取第一台在线设备
DEV="${1:-}"
[ -n "$DEV" ] || DEV=$("$ADB_BIN" devices | awk '$2=="device"{print $1; exit}')
[ -n "$DEV" ] || { echo "无在线设备（adb devices 为空）" >&2; exit 1; }
SELF="dev.j4ger.mower/dev.j4ger.mower.accessibility.MowerAccessibilityService"
MIUI="com.miui.securitycenter/com.miui.gamebooster.gbservices.AntiMsgAccessibilityService"
LOG=/tmp/mower_debug_pipeline.log

log() { echo "$(date +%H:%M:%S) $*" | tee -a "$LOG"; }

log "启动调试流水线 dev=$DEV"
# 压住息屏
"$ADB_BIN" -s "$DEV" shell "svc power stayon usb; settings put system screen_off_timeout 600000" >/dev/null 2>&1

trap 'log "停止保活"; exit 0' INT TERM
RESTORED=0
while true; do
    CURRENT=$("$ADB_BIN" -s "$DEV" shell "settings get secure enabled_accessibility_services" 2>/dev/null | tr -d '\r')
    if [[ "$CURRENT" != *"$SELF"* ]]; then
        "$ADB_BIN" -s "$DEV" shell "settings put secure enabled_accessibility_services \"$SELF:$MIUI\"" >/dev/null 2>&1
        "$ADB_BIN" -s "$DEV" shell "settings put secure accessibility_enabled 1" >/dev/null 2>&1
        RESTORED=$((RESTORED+1))
        log "无障碍被移除 → 已恢复（第 $RESTORED 次）"
    fi
    sleep 2
done
