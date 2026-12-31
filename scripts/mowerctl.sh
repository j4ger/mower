#!/usr/bin/env bash
# 除草机 CLI 控制台（宿主机 ↔ App 直连，不依赖截图/模拟点击）。
#
# 设备与 adb 自动探测：DEV / ADB_BIN 环境变量可覆盖。
#   DEV=192.168.240.112:5555 scripts/mowerctl.sh status
#
# 命令一览（机内落点 = ControlReceiver，见 docs/device/debugging.md）：
#   mowerctl.sh status                 状态快照（后端/任务/阶段/理智/识别屏/待关注数/停机原因）
#   mowerctl.sh fail                   拉取最近一次停机现场（fail_*.txt + 最近几帧）
#   mowerctl.sh screen                 当前识别屏 + 最近转储路径
#   mowerctl.sh events [n]             机内事件流水（调试页同源，默认 20 条）
#   mowerctl.sh shadow_on | shadow_off 开关影子模式（热更新免重加载 ONNX，只识别不点屏）
#   mowerctl.sh combat_on | combat_off 切换实时作战 AI / 常规日常模式
#   mowerctl.sh combat_dry_run         作战切回只读预演（零触控硬锁）
#   mowerctl.sh combat_takeover        作战切入主动接管（仅战斗态生效，无模型安全拒绝）
#   mowerctl.sh combat_ghost_on | off  开关全屏战术幽灵覆层
#   mowerctl.sh combat_demo            启用内置 Rust DemoHeuristic 演示后端
#   mowerctl.sh combat_reload          重探测本地 ONNX 模型目录并热同步作战引擎
#   mowerctl.sh combat_stage <关卡>    切换作战关卡地形预设（1-7 / 0-1 / CE-6 / LS-6）
#   mowerctl.sh combat_push <onnx>     推送 v7 ONNX 模型到外部覆盖目录并热重载
#   mowerctl.sh plan [--stage 1-7]     热更新日常计划（支持 --stage / --no-recruit / --no-checkin / --no-farm）
#   mowerctl.sh farm_on | farm_off     开关日常引擎（下次启动生效）
#   mowerctl.sh sanity 135             入场理智初值（进关卡详情后由 PP-OCRv4 自动校准）
#   mowerctl.sh rounds 10              刷理智最大轮数
#   mowerctl.sh pause | resume         INTERACTIVE 暂停 / 恢复（恢复强制重同步）
#   mowerctl.sh dump                   转储下一帧 PNG（adb pull 路径见 screen）
#   mowerctl.sh grab <标签> [目录]      转储一帧并按标签拉到宿主机
#   mowerctl.sh reload                 热更新日常计划（不重加载 ONNX Session）
#   mowerctl.sh sync <overlay.json>    推送增量原型 overlay_prototypes.json 到设备外部覆盖目录
#   mowerctl.sh tap x y                立即注入点击（无随机延迟）
#   mowerctl.sh swipe x0 y0 x1 y1 ms   注入滑动
#   mowerctl.sh back                   系统返回键
#   mowerctl.sh ping                   无障碍真实可用性探测（probeBack）
#   mowerctl.sh capture                一键走完授权并开始「单应用」捕获（自动拉起游戏）
#   mowerctl.sh stop                   停止捕获
#   mowerctl.sh logs [n]               最近 n 条 Mower 日志（默认 30）
#   mowerctl.sh follow                 持续盯 logcat（Ctrl-C 退出）
#   mowerctl.sh a11y                   检查/恢复无障碍声明（MIUI 抢占自愈）
set -u

ADB_BIN="${ADB_BIN:-$(command -v adb || true)}"
[ -n "$ADB_BIN" ] || ADB_BIN="${ANDROID_HOME:-}/platform-tools/adb"
[ -x "$ADB_BIN" ] || { echo "adb 未找到：进入 nix devShell 或设置 ADB_BIN" >&2; exit 1; }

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
EXT="/sdcard/Android/data/$PKG/files"

bc() { "${A[@]}" shell am broadcast -n "$RECV" -a "$CTRL" "$@" >/dev/null; }

# 按 uiautomator 里的文本/描述点中心（支持子串匹配，兼容带 ▶ 前缀的粗野主义主按钮）
tap_node() {
  local attr="$1" val="$2" file=/sdcard/mowerctl_ui.xml
  "${A[@]}" shell uiautomator dump "$file" >/dev/null 2>&1
  local b
  b=$("${A[@]}" shell cat "$file" 2>/dev/null | tr '>' '\n' \
      | grep -E "$attr=\"[^\"]*$val[^\"]*\"" | grep -o 'bounds="\[[0-9]*,[0-9]*\]\[[0-9]*,[0-9]*\]"' | tail -1)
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
  status)  bc --es cmd status; sleep 0.6
           "${A[@]}" shell logcat -d -s Mower:I | grep "status:" | tail -1 ;;
  screen)  bc --es cmd screen; sleep 0.6
           "${A[@]}" shell logcat -d -s Mower:I | grep "screen:" | tail -1 ;;
  events)  bc --es cmd events ${1:+--ei value "$1"}; sleep 0.6
           "${A[@]}" shell logcat -d -s Mower:I | grep "events:" | tail -"${1:-20}" ;;
  fail)
    local_dir="${TMPDIR:-/tmp}/mower-fail"
    mkdir -p "$local_dir"
    newest=$("${A[@]}" shell ls -t "$EXT/fail_"'*.txt' 2>/dev/null | head -1 | tr -d '\r')
    [ -n "$newest" ] || { echo "设备上没有失败现场（fail_*.txt）" >&2; exit 1; }
    base=$(basename "$newest" .txt)
    for f in "$EXT/$base.txt" "$EXT/${base}_events.jsonl" "$EXT/${base}_"*.png; do
      "${A[@]}" pull "$f" "$local_dir/" >/dev/null 2>&1 || true
    done
    echo "失败现场 → $local_dir"
    cat "$local_dir/$base.txt" 2>/dev/null ;;
  shadow_on)   bc --es cmd shadow_on && echo "影子模式 ON（只识别不点屏，免重载热更）" ;;
  shadow_off)  bc --es cmd shadow_off && echo "影子模式 OFF（恢复自动执行，免重载热更）" ;;
  combat_on)        bc --es cmd combat_on && echo "工作模式 → COMBAT_AI（实时作战 AI）" ;;
  combat_off)       bc --es cmd combat_off && echo "工作模式 → DAILY（常规日常）" ;;
  combat_dry_run)   bc --es cmd combat_dry_run && echo "作战执行档位 → DRY_RUN（只读预演，已取消在途手势）" ;;
  combat_takeover)  bc --es cmd combat_takeover && echo "已请求切入 TAKEOVER（见 status/events 确认是否通过模型门控）" ;;
  combat_ghost_on)  bc --es cmd combat_ghost_on && echo "战术幽灵覆层 ON" ;;
  combat_ghost_off) bc --es cmd combat_ghost_off && echo "战术幽灵覆层 OFF" ;;
  combat_demo)      bc --es cmd combat_demo && echo "作战策略已切至内置演示后端（DemoHeuristic）" ;;
  combat_reload)    bc --es cmd combat_reload && echo "已重探测本地作战模型并热同步" ;;
  combat_stage)
    stage="${1:?用法: mowerctl.sh combat_stage <关卡代号，如 1-7/0-1/CE-6/LS-6>}"
    bc --es cmd combat_stage --es stage "$stage" && echo "作战关卡预设 → $stage" ;;
  combat_push)
    onnx="${1:?用法: mowerctl.sh combat_push <combat.onnx路径>}"
    [ -f "$onnx" ] || { echo "文件不存在：$onnx" >&2; exit 1; }
    "${A[@]}" shell mkdir -p "$EXT/models/combat_v7" >/dev/null
    "${A[@]}" push "$onnx" "$EXT/models/combat_v7/combat.onnx"
    bc --es cmd combat_reload && echo "已推送并热重载作战模型：$EXT/models/combat_v7/combat.onnx" ;;
  plan)
    args=(--es cmd plan)
    while [ $# -gt 0 ]; do
      case "$1" in
        --stage)      args+=(--es stage "${2:?缺少关卡号}"); shift 2 ;;
        --recruit)    args+=(--ez recruit true); shift ;;
        --no-recruit) args+=(--ez recruit false); shift ;;
        --base)       args+=(--ez base true); shift ;;
        --no-base)    args+=(--ez base false); shift ;;
        --checkin)    args+=(--ez checkin true); shift ;;
        --no-checkin) args+=(--ez checkin false); shift ;;
        --farm)       args+=(--ez farm true); shift ;;
        --no-farm)    args+=(--ez farm false); shift ;;
        *) echo "未知 plan 参数: $1" >&2; exit 1 ;;
      esac
    done
    bc "${args[@]}" && echo "日常计划已热更新" ;;
  farm_on)     bc --es cmd farm_on && echo "日常模式 ON（下次启动生效）" ;;
  farm_off)    bc --es cmd farm_off && echo "日常模式 OFF（切回 M1 帧回环）" ;;
  sanity)      bc --es cmd sanity --ei value "${1:-30}" && echo "sanity=${1:-30}" ;;
  rounds)      bc --es cmd rounds --ei value "${1:-10}" && echo "rounds=${1:-10}" ;;
  pause)       bc --es cmd pause && echo "已暂停（INTERACTIVE：帧流关断）" ;;
  resume)      bc --es cmd resume && echo "已恢复（强制重同步）" ;;
  dump)        bc --es cmd dump && echo "已请求转储，路径见: $0 screen / events" ;;
  grab)
    label="${1:?用法: mowerctl.sh grab <标签> [输出目录]}"
    outdir="${2:-/tmp/mower-frames}"
    mkdir -p "$outdir"
    bc --es cmd dump
    sleep 1.5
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
  reload)      bc --es cmd reload && echo "日常计划已热更新（免重加载 ONNX）" ;;
  sync)
    overlay="${1:?用法: mowerctl.sh sync <overlay_prototypes.json>}"
    [ -f "$overlay" ] || { echo "文件不存在：$overlay" >&2; exit 1; }
    "${A[@]}" shell mkdir -p "$EXT/models/ui_encoder" >/dev/null
    "${A[@]}" push "$overlay" "$EXT/models/ui_encoder/overlay_prototypes.json" >/dev/null
    echo "已推送 overlay_prototypes.json（下次建流加载外部模型目录时生效）" ;;
  tap)         bc --es cmd tap --ei x "${1:-0}" --ei y "${2:-0}" && echo "tap(${1:-0},${2:-0})" ;;
  swipe)       bc --es cmd swipe --ei x0 "${1:-0}" --ei y0 "${2:-0}" --ei x1 "${3:-0}" \
                   --ei y1 "${4:-0}" --ei ms "${5:-300}" && echo "swipe($1,$2→$3,$4 ${5:-300}ms)" ;;
  back)        bc --es cmd back && echo "back dispatched" ;;
  ping)        bc --es cmd ping; sleep 0.6
               "${A[@]}" shell logcat -d -s Mower:I | grep "ping:" | tail -2 ;;
  capture)
    echo "[1/4] 拉起面板"
    "${A[@]}" shell am start -n "$PKG/.MainActivity" >/dev/null
    sleep 3
    echo "[2/4] 点开始（日常/作战预演/作战接管主按钮）"
    tap_node text "开始除草" || tap_node text "启动预演" || tap_node text "启动接管" || tap_node text "开始预演（不点屏）" || tap_node text "接管作战" || tap_node text "开始捕获"
    sleep 3
    echo "[3/4] 授权弹窗：选「共享一个应用」→ 下一步（兼容横竖屏）"
    tap_node text "共享整个屏幕" || tap_node text "单个应用" || tap_node text "整个屏幕" || "${A[@]}" shell input tap 784 1844
    sleep 1.5
    tap_node text "共享一个应用" || true
    sleep 1.5
    tap_node resource-id "android:id/button1" || tap_node text "立即开始" || tap_node text "开始" || true
    sleep 3
    echo "[4/4] 选捕获目标：明日方舟"
    tap_node content-desc "明日方舟" || tap_node text "明日方舟" || true
    sleep 8
    bc --es cmd status; sleep 0.6
    "${A[@]}" shell logcat -d -s Mower:I | grep "status:" | tail -1 ;;
  stop)        bc --es cmd stop && echo "stopped" ;;
  logs)        "${A[@]}" shell logcat -d -s Mower:I | tail -"${1:-30}" ;;
  follow)      "${A[@]}" shell logcat -s Mower:I ;;
  a11y)
    cur=$("${A[@]}" shell settings get secure enabled_accessibility_services | tr -d '\r')
    if [[ "$cur" != *"$SELF"* ]]; then
      # 实测 MIUI 会吞掉「本服务:MIUI 服务」的组合写法，只写自己才生效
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
