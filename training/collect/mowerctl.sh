#!/usr/bin/env bash
# 除草机 CLI 控制台（宿主机 ↔ App 直连，不依赖截图/模拟点击）。
#
# 设备与 adb 自动探测：DEV / ADB_BIN 环境变量可覆盖。
#   DEV=e11d78a9 mowerctl.sh status
#
# 命令一览（机内落点 = ControlReceiver，见 docs/device/debugging.md）：
#   mowerctl.sh status                 状态快照（阶段/轮数/理智/识别屏/帧数/停机原因）
#   mowerctl.sh fail                   拉取最近一次停机现场（fail_*.txt + 几帧）
#   mowerctl.sh screen                 当前识别屏 + 转储路径
#   mowerctl.sh events [n]             机内事件流水（默认 20 条）
#   mowerctl.sh farm_on | farm_off     刷理智模式（下次启动生效）
#   mowerctl.sh sanity 171             入场理智
#   mowerctl.sh rounds 3               最大轮数
#   mowerctl.sh batch 3                连续作战批次次数（1=逐轮；需游戏内已开代理指挥）
#   mowerctl.sh pause | resume         INTERACTIVE 暂停 / 恢复
#   mowerctl.sh dump                   转储下一帧 PNG（adb pull 路径见 screen）
#   mowerctl.sh grab <标签> [目录]      转储一帧并按标签拉到宿主机（采素材主力）
#   mowerctl.sh reload                 就地重建农场（重读感知目标/屏幕规则/路由脚本）
#   mowerctl.sh sync                   推送输入到设备并重建（采集迭代主通道）
#   mowerctl.sh tap x y                立即注入点击
#   mowerctl.sh swipe x0 y0 x1 y1 ms   注入滑动
#   mowerctl.sh back                   系统返回键
#   mowerctl.sh ping                   无障碍真实可用性探测（probeBack）
#   mowerctl.sh capture                一键完成授权并开始「单应用」捕获（自动拉起游戏）
#   mowerctl.sh stop                   停止捕获
#   mowerctl.sh logs [n]               最近 n 条 Mower 日志（默认 30）
#   mowerctl.sh follow                 持续盯 logcat（Ctrl-C 退出）
#   mowerctl.sh a11y                   检查/恢复无障碍声明（MIUI 抢占自愈）
set -u

# adb 探测：PATH → ANDROID_HOME → 报错（devShell 内 adb 一定在 PATH）
ADB_BIN="${ADB_BIN:-$(command -v adb || true)}"
[ -n "$ADB_BIN" ] || ADB_BIN="${ANDROID_HOME:-}/platform-tools/adb"
[ -x "$ADB_BIN" ] || { echo "adb 未找到：进入 nix devShell 或设置 ADB_BIN" >&2; exit 1; }

# 设备探测：未设 DEV 时取第一台在线设备
DEV="${DEV:-}"
if [ -z "$DEV" ]; then
  DEV=$("$ADB_BIN" devices | awk '$2=="device"{print $1; exit}')
fi
[ -n "$DEV" ] || { echo "无在线设备（adb devices 为空）" >&2; exit 1; }

A=("$ADB_BIN" -s "$DEV")
PKG="dev.j4ger.mower"
CTRL="dev.j4ger.mower.CTRL"
RECV="$PKG/.input.ControlReceiver"
SELF="$PKG/dev.j4ger.mower.accessibility.MowerAccessibilityService"
MIUI="com.miui.securitycenter/com.miui.gamebooster.gbservices.AntiMsgAccessibilityService"
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
EXT="/sdcard/Android/data/$PKG/files"

bc() { "${A[@]}" shell am broadcast -n "$RECV" -a "$CTRL" "$@" >/dev/null; }

# 按 uiautomator 里的文本/描述点中心（弹窗与系统选单只能靠 UI 操作）
tap_node() {
  local attr="$1" val="$2" file=/sdcard/mowerctl_ui.xml
  "${A[@]}" shell uiautomator dump "$file" >/dev/null 2>&1
  local b
  b=$("${A[@]}" shell cat "$file" 2>/dev/null | tr '>' '\n' \
      | grep "$attr=\"$val\"" | grep -o 'bounds="\[[0-9]*,[0-9]*\]\[[0-9]*,[0-9]*\]"' | tail -1)
  [ -n "$b" ] || return 1
  local x1 y1 x2 y2
  x1=$(echo "$b" | grep -oE '[0-9]+' | sed -n 1p)
  y1=$(echo "$b" | grep -oE '[0-9]+' | sed -n 2p)
  x2=$(echo "$b" | grep -oE '[0-9]+' | sed -n 3p)
  y2=$(echo "$b" | grep -oE '[0-9]+' | sed -n 4p)
  "${A[@]}" shell input tap $(( (x1 + x2) / 2 )) $(( (y1 + y2) / 2 ))
}

cmd="${1:-status}"
shift || true

case "$cmd" in
  status)  bc --es cmd status; sleep 1
           "${A[@]}" shell logcat -d -s Mower:I | grep "status:" | tail -1 ;;
  screen)  bc --es cmd screen; sleep 1
           "${A[@]}" shell logcat -d -s Mower:I | grep "screen:" | tail -1 ;;
  events)  bc --es cmd events ${1:+--ei value "$1"}; sleep 1
           "${A[@]}" shell logcat -d -s Mower:I | grep "events:" | tail -"${1:-20}" ;;
  fail)
    # 拉取最近一次停机现场（fail_*.txt + 随附几帧）——排查停机原因的第一现场。
    # 停机时由 App 自动落盘（见 CaptureService.dumpFailureContext），不必再靠复现。
    local_dir="${TMPDIR:-/tmp}/mower-fail"
    mkdir -p "$local_dir"
    newest=$("${A[@]}" shell ls -t "$EXT/fail_"'*.txt' 2>/dev/null | head -1 | tr -d '\r')
    [ -n "$newest" ] || { echo "设备上没有失败现场（fail_*.txt）" >&2; exit 1; }
    base=$(basename "$newest" .txt)
    for f in "$EXT/$base.txt" "$EXT/${base}_"*.png; do
      "${A[@]}" pull "$f" "$local_dir/" >/dev/null 2>&1 || true
    done
    echo "失败现场 → $local_dir"
    cat "$local_dir/$base.txt" 2>/dev/null ;;
  farm_on)     bc --es cmd farm_on && echo "farm mode ON（下次启动生效）" ;;
  farm_off)    bc --es cmd farm_off && echo "farm mode OFF" ;;
  sanity)      bc --es cmd sanity --ei value "${1:-30}" && echo "sanity=${1:-30}" ;;
  rounds)      bc --es cmd rounds --ei value "${1:-10}" && echo "rounds=${1:-10}" ;;
  batch)       bc --es cmd batch --ei value "${1:-1}" && echo "batch=${1:-1}（1=逐轮；需游戏内已开代理指挥）" ;;
  pause)       bc --es cmd pause && echo "已暂停（INTERACTIVE：帧流关断）" ;;
  resume)      bc --es cmd resume && echo "已恢复（重同步）" ;;
  dump)        bc --es cmd dump && echo "已请求转储，路径见: $0 screen / events" ;;
  grab)
    # 采集一步：转储一帧 → 按标签拉到宿主机 → 删掉设备上的源帧。
    # 目标素材收集的主力命令（docs/device/debugging.md §感知素材 第 1 步）。
    label="${1:?用法: mowerctl.sh grab <标签> [输出目录]}"
    outdir="${2:-/tmp/mower-frames}"
    mkdir -p "$outdir"
    bc --es cmd dump
    sleep 1.5
    # 路径只有 screen 命令会回报（dump 本身不打日志），故转储后再问一次状态。
    "${A[@]}" shell logcat -c >/dev/null 2>&1
    bc --es cmd screen
    path=""
    for _ in $(seq 1 12); do
      sleep 0.4
      path=$("${A[@]}" shell logcat -d -s Mower:I 2>/dev/null \
             | grep -o 'lastDump=[^ ]*' | tail -1 | cut -d= -f2 | tr -d '\r')
      [ -n "$path" ] && [ "$path" != "null" ] && break
    done
    [ -n "$path" ] && [ "$path" != "null" ] || { echo "转储超时（capture 在跑吗？）" >&2; exit 1; }
    "${A[@]}" pull "$path" "$outdir/$label.png" >/dev/null 2>&1 || {
      echo "拉取失败：$path" >&2; exit 1; }
    "${A[@]}" shell rm -f "$path" >/dev/null 2>&1
    echo "$outdir/$label.png" ;;
  reload)      bc --es cmd reload && echo "农场已重建（感知目标/屏幕规则/路由脚本重新加载）" ;;
  sync)
    # 采集迭代主通道：把仓库里的输入推到设备外部目录并就地重建，
    # 换目标/改规则不必重装 APK（外部目录优先，见 CaptureService.readTargets 等）。
    if [ -f "$ROOT/app/src/main/assets/task_1_7.lua" ]; then
      "${A[@]}" push "$ROOT/app/src/main/assets/task_1_7.lua" "$EXT/task_1_7.lua" >/dev/null
      echo "已推送 task_1_7.lua"
    fi
    # 感知素材与规则（ADR-0004）：目标 .tgt + screens.rules。
    # 先清空设备侧目录，否则删掉的素材会残留在设备上继续生效，排查时极易误判。
    pdir="$ROOT/training/perception"
    if ls "$pdir"/targets/*.tgt >/dev/null 2>&1; then
      "${A[@]}" shell rm -rf "$EXT/perception" >/dev/null
      "${A[@]}" shell mkdir -p "$EXT/perception/targets" >/dev/null
      for f in "$pdir"/targets/*.tgt; do
        "${A[@]}" push "$f" "$EXT/perception/targets/" >/dev/null
      done
      echo "已推送 perception/targets（$(ls "$pdir"/targets/*.tgt | wc -l) 个目标）"
      if [ -f "$pdir/screens.rules" ]; then
        "${A[@]}" push "$pdir/screens.rules" "$EXT/perception/screens.rules" >/dev/null
        echo "已推送 perception/screens.rules"
      else
        echo "警告：$pdir/screens.rules 不存在，设备上会保留旧规则" >&2
      fi
    else
      echo "未找到感知素材（$pdir/targets），跳过推送" >&2
    fi
    bc --es cmd reload; sleep 1
    "${A[@]}" shell logcat -d -s Mower:I | grep -E "农场已重建|目标|规则|route=" | tail -3 ;;
  tap)         bc --es cmd tap --ei x "${1:-0}" --ei y "${2:-0}" && echo "tap(${1:-0},${2:-0})" ;;
  swipe)       bc --es cmd swipe --ei x0 "${1:-0}" --ei y0 "${2:-0}" --ei x1 "${3:-0}" \
                   --ei y1 "${4:-0}" --ei ms "${5:-300}" && echo "swipe($1,$2→$3,$4 ${5:-300}ms)" ;;
  back)        bc --es cmd back && echo "back dispatched" ;;
  ping)        bc --es cmd ping; sleep 1
               "${A[@]}" shell logcat -d -s Mower:I | grep "ping:" | tail -2 ;;
  capture)
    # 一条命令跑完「拉起面板 → 授权 → 选单应用捕获」，省掉每次重启的 5 步手工操作。
    # 单应用捕获的意义：我们的状态边框/面板是系统 overlay，整屏捕获会把它们一起录进
    # 帧里污染指纹（且边框颜色随 FSM 状态变），单应用捕获天然把它们排除在外。
    echo "[1/4] 拉起面板"
    "${A[@]}" shell am start -n "$PKG/.MainActivity" >/dev/null
    sleep 3
    echo "[2/4] 点开始（农场模式=开始除草）"
    tap_node text "开始除草" || tap_node text "开始捕获"
    sleep 3
    echo "[3/4] 授权弹窗：选「共享一个应用」→ 下一步"
    "${A[@]}" shell input tap 784 1844   # 展开「应用范围」下拉
    sleep 2
    tap_node text "共享一个应用"
    sleep 2
    tap_node resource-id "android:id/button1"
    sleep 3
    echo "[4/4] 选捕获目标：明日方舟"
    tap_node content-desc "明日方舟"
    sleep 8
    bc --es cmd status; sleep 1
    "${A[@]}" shell logcat -d -s Mower:I | grep "status:" | tail -1 ;;
  stop)        bc --es cmd stop && echo "stopped" ;;
  logs)        "${A[@]}" shell logcat -d -s Mower:I | tail -"${1:-30}" ;;
  follow)      "${A[@]}" shell logcat -s Mower:I ;;
  a11y)
    cur=$("${A[@]}" shell settings get secure enabled_accessibility_services | tr -d '\r')
    if [[ "$cur" != *"$SELF"* ]]; then
      # 实测 MIUI 会吞掉「本服务:MIUI 服务」的组合写法（只剩 MIUI），
      # 只写自己才生效；gamebooster 那条本就会抢 a11y，丢掉反而省事。
      "${A[@]}" shell settings put secure enabled_accessibility_services "$SELF" >/dev/null
      "${A[@]}" shell settings put secure accessibility_enabled 1 >/dev/null
      sleep 1
      after=$("${A[@]}" shell settings get secure enabled_accessibility_services | tr -d '\r')
      if [[ "$after" == *"$SELF"* ]]; then
        echo "无障碍已恢复（was: $cur）"
      else
        echo "无障碍写入被系统还原（after: $after）——需手动在设置里勾选" >&2
        exit 1
      fi
    else
      echo "无障碍正常（$cur）"
    fi ;;
  *) echo "未知命令: $cmd（见脚本头部注释）" >&2; exit 1 ;;
esac
