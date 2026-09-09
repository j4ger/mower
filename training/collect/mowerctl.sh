#!/usr/bin/env bash
# 除草机 CLI 控制台（宿主机 ↔ App 直连，不依赖截图/模拟点击）。
#
# 用法:
#   mowerctl.sh farm_on              开启刷理智模式
#   mowerctl.sh farm_off             关闭刷理智模式
#   mowerctl.sh sanity 171           设置入场理智
#   mowerctl.sh status               打印 App 状态
#   mowerctl.sh logs [n]             最近 n 条 Mower 日志（默认 30）
#   mowerctl.sh tap x y              直接注入点击
#   mowerctl.sh stop                 停止捕获
#   mowerctl.sh a11y                 查看/恢复无障碍声明
set -u
DEV="${DEV:-e11d78a9}"
ADB_BIN="${ADB_BIN:-/nix/store/9y7nkwp96rr7aprcypvpxlkn1g4799cc-androidsdk/libexec/android-sdk/platform-tools/adb}"
A="\"$ADB_BIN\" -s $DEV"
CTRL="dev.j4ger.mower.CTRL"
SELF="dev.j4ger.mower/dev.j4ger.mower.accessibility.MowerAccessibilityService"
MIUI="com.miui.securitycenter/com.miui.gamebooster.gbservices.AntiMsgAccessibilityService"

cmd="${1:-status}"
shift || true

case "$cmd" in
  farm_on)  eval "$A shell am broadcast -n dev.j4ger.mower/.input.ControlReceiver -a $CTRL --es cmd farm_on" >/dev/null && echo "farm mode ON" ;;
  farm_off) eval "$A shell am broadcast -n dev.j4ger.mower/.input.ControlReceiver -a $CTRL --es cmd farm_off" >/dev/null && echo "farm mode OFF" ;;
  sanity)   eval "$A shell am broadcast -n dev.j4ger.mower/.input.ControlReceiver -a $CTRL --es cmd sanity --ei value ${1:-30}" >/dev/null && echo "sanity=${1:-30}" ;;
  status)   eval "$A shell am broadcast -n dev.j4ger.mower/.input.ControlReceiver -a $CTRL --es cmd status" >/dev/null; sleep 1
            eval "$A shell logcat -d -s Mower:I" | grep "status:" | tail -1 ;;
  stop)     eval "$A shell am broadcast -n dev.j4ger.mower/.input.ControlReceiver -a $CTRL --es cmd stop" >/dev/null && echo "stopped" ;;
  logs)     eval "$A shell logcat -d -s Mower:I" | tail -"${1:-30}" ;;
  tap)      eval "$A shell am broadcast -n dev.j4ger.mower/.input.InjectionReceiver -a dev.j4ger.mower.TAP --ei x ${1:-0} --ei y ${2:-0}" >/dev/null && echo "tap(${1:-0},${2:-0})" ;;
  a11y)
    cur=$(eval "$A shell settings get secure enabled_accessibility_services" | tr -d '\r')
    if [[ "$cur" != *"$SELF"* ]]; then
      eval "$A shell settings put secure enabled_accessibility_services \"$SELF:$MIUI\"" >/dev/null
      eval "$A shell settings put secure accessibility_enabled 1" >/dev/null
      echo "无障碍已恢复"
    else
      echo "无障碍正常"
    fi ;;
  *) echo "未知命令: $cmd" >&2; exit 1 ;;
esac
