#!/usr/bin/env bash
# 除草机 CLI 控制台（宿主机 ↔ App 纯有序广播直控，零 uiautomator / 零 input tap）。
#
# 设备与 adb 自动探测：DEV / ADB_BIN 环境变量可覆盖。
#   DEV=192.168.240.112:5555 scripts/mowerctl.sh status
#
# 命令一览（机内落点 = ControlReceiver，同步回传 result/data，见 docs/debugging.md）：
#   mowerctl.sh status                 同步查询状态快照（零 sleep / 零 logcat 抓取）
#   mowerctl.sh screen                 同步查询当前识别屏 + 最近转储路径
#   mowerctl.sh events [n]             同步查询机内事件流水（默认 20 条）
#   mowerctl.sh clear_events           清空机内事件流水
#   mowerctl.sh fail                   拉取最近一次停机现场（fail_*.txt + 最近几帧）
#   mowerctl.sh shadow_on | shadow_off 开关影子模式（热更新免重加载 ONNX，只识别不点屏）
#   mowerctl.sh set_mode <mode>        一步切模式：daily / combat_dry / combat_takeover
#   mowerctl.sh combat_on | combat_off 切换实时作战 AI / 常规日常模式
#   mowerctl.sh combat_dry_run         作战切回只读预演（零触控硬锁）
#   mowerctl.sh combat_takeover        作战切入主动接管（仅战斗态生效，无模型安全拒绝）
#   mowerctl.sh combat_ghost_on | off  开关全屏战术幽灵覆层
#   mowerctl.sh combat_demo            启用内置 Rust DemoHeuristic 演示后端
#   mowerctl.sh combat_reload          重探测本地 ONNX 模型目录并热同步作战引擎
#   mowerctl.sh combat_reload_catalog  清空并重载离线干员/关卡字典
#   mowerctl.sh combat_stage <关卡>    切换作战关卡地形预设（1-7 / 0-1 / CE-6 / LS-6）
#   mowerctl.sh combat_diag            同步查询一行作战实时诊断快照
#   mowerctl.sh combat_push <onnx>     推送策略 ONNX 模型到外部覆盖目录并热重载
#   mowerctl.sh combat_push_vision <onnx> 推送 CombatVision V2.x 视觉模型并热重载
#   mowerctl.sh resync [reset_mem]     强制重同步全部引擎（可选传 true 清空 GRU 记忆）
#   mowerctl.sh reset_trial            重置作战试次视觉基线
#   mowerctl.sh clear_fail_safe        解除作战熔断锁存并恢复预演态
#   mowerctl.sh launch_game [pkg]      经机内 GameLauncher 广播拉起明日方舟（覆盖 5 服）
#   mowerctl.sh plan [--stage 1-7]     热更新日常计划（支持 --stage / --[no-]recruit / --[no-]checkin / --[no-]base / --[no-]mall / --[no-]farm / --[no-]refill）
#   mowerctl.sh farm_on | farm_off     开关日常引擎（持久化）
#   mowerctl.sh sanity 135             入场理智初值（持久化并热更）
#   mowerctl.sh rounds 10              刷理智最大轮数（持久化并热更）
#   mowerctl.sh pause | resume         INTERACTIVE 暂停 / 恢复（恢复强制重同步）
#   mowerctl.sh dump                   请求转储下一帧 PNG
#   mowerctl.sh grab <标签> [目录]      同步转储一帧（dump --ez sync true）并拉取到宿主机
#   mowerctl.sh reload                 热更新日常计划（不重加载 ONNX Session）
#   mowerctl.sh sync <overlay.json>    推送增量原型 overlay_prototypes.json 到设备外部覆盖目录
#   mowerctl.sh tap x y                经无障碍广播立即注入点击（无随机延迟）
#   mowerctl.sh swipe x0 y0 x1 y1 ms   经无障碍广播注入滑动
#   mowerctl.sh back                   经无障碍广播触发系统返回键
#   mowerctl.sh ping                   同步探测无障碍真实可用性（probeBack）
#   mowerctl.sh capture [pkg]          纯广播幂等启动捕获（零 uiautomator / 零 input tap）
#   mowerctl.sh stop                   停止捕获
#   mowerctl.sh logs [n]               最近 n 条 Mower 日志（默认 30）
#   mowerctl.sh follow                 持续盯 logcat（Ctrl-C 退出）
#   mowerctl.sh a11y                   检查/恢复无障碍声明（MIUI 抢占自愈）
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

DEV="${DEV:-}"
if [ -z "$DEV" ]; then
  DEV=$(adb_t 10 "$ADB_BIN" devices | awk '$2=="device"{print $1; exit}')
fi
[ -n "$DEV" ] || { echo "无在线设备（adb devices 为空）" >&2; exit 1; }

A=("$ADB_BIN" -s "$DEV")
PKG="dev.j4ger.mower"
CTRL="dev.j4ger.mower.CTRL"
RECV="$PKG/.input.ControlReceiver"
SELF="$PKG/dev.j4ger.mower.accessibility.MowerAccessibilityService"
EXT="/sdcard/Android/data/$PKG/files"

# 发送显式有序广播并解析同步回传的 result 与 data="..."（写入 BC_CODE / BC_DATA）
BC_CODE=1
BC_DATA=""
bc() {
  local out
  out=$(adb_t 15 "${A[@]}" shell am broadcast --include-stopped-packages -n "$RECV" -a "$CTRL" "$@" 2>&1) || true
  BC_CODE=$(printf '%s\n' "$out" | sed -n 's/.*Broadcast completed: result=\(-\?[0-9][0-9]*\).*/\1/p' | tail -1)
  BC_DATA=$(printf '%s\n' "$out" | sed -n 's/.*Broadcast completed: result=-\?[0-9][0-9]*, data="\(.*\)".*/\1/p' | tail -1)
  [ -n "$BC_CODE" ] || { BC_CODE=1; BC_DATA="$out"; return 1; }
  if [ "$BC_CODE" != "-1" ] && [ "$BC_CODE" != "0" ]; then
    return 1
  fi
  case "$BC_DATA" in
    err:*) return 1 ;;
  esac
  return 0
}

ensure_a11y() {
  local cur after
  cur=$(adb_t 10 "${A[@]}" shell settings get secure enabled_accessibility_services 2>/dev/null | tr -d '\r')
  if [[ "$cur" != *"$SELF"* ]]; then
    # 实测 MIUI 会吞掉「本服务:MIUI 服务」的组合写法，只写自己才生效
    adb_t 10 "${A[@]}" shell settings put secure enabled_accessibility_services "$SELF" >/dev/null
    adb_t 10 "${A[@]}" shell settings put secure accessibility_enabled 1 >/dev/null
    sleep 1
    after=$(adb_t 10 "${A[@]}" shell settings get secure enabled_accessibility_services 2>/dev/null | tr -d '\r')
    if [[ "$after" == *"$SELF"* ]]; then
      echo "无障碍已恢复（was: $cur）"
      return 0
    else
      echo "无障碍写入被系统还原（after: $after）——需手动在设置里勾选" >&2
      return 1
    fi
  else
    echo "无障碍正常（$cur）"
    return 0
  fi
}

cmd="${1:-status}"
shift || true

case "$cmd" in
  status)
    bc --es cmd status || { echo "获取 status 失败: $BC_DATA" >&2; exit 1; }
    echo "$BC_DATA" ;;
  screen)
    bc --es cmd screen || { echo "获取 screen 失败: $BC_DATA" >&2; exit 1; }
    echo "$BC_DATA" ;;
  events)
    bc --es cmd events ${1:+--ei value "$1"} || { echo "获取 events 失败: $BC_DATA" >&2; exit 1; }
    printf '%b\n' "$BC_DATA" ;;
  clear_events)
    bc --es cmd clear_events && echo "$BC_DATA" ;;
  fail)
    local_dir="${TMPDIR:-/tmp}/mower-fail"
    mkdir -p "$local_dir"
    newest=$(adb_t 10 "${A[@]}" shell ls -t "$EXT/fail_"'*.txt' 2>/dev/null | head -1 | tr -d '\r')
    [ -n "$newest" ] || { echo "设备上没有失败现场（fail_*.txt）" >&2; exit 1; }
    base=$(basename "$newest" .txt)
    for f in "$EXT/$base.txt" "$EXT/${base}_events.jsonl" "$EXT/${base}_"*.png; do
      adb_t 20 "${A[@]}" pull "$f" "$local_dir/" >/dev/null 2>&1 || true
    done
    echo "失败现场 → $local_dir"
    cat "$local_dir/$base.txt" 2>/dev/null ;;
  shadow_on)        bc --es cmd shadow_on && echo "$BC_DATA" ;;
  shadow_off)       bc --es cmd shadow_off && echo "$BC_DATA" ;;
  set_mode)
    mode="${1:?用法: mowerctl.sh set_mode <daily|combat_dry|combat_takeover>}"
    bc --es cmd set_mode --es mode "$mode" && echo "$BC_DATA" || { echo "$BC_DATA" >&2; exit 1; } ;;
  combat_on)        bc --es cmd combat_on && echo "$BC_DATA" ;;
  combat_off)       bc --es cmd combat_off && echo "$BC_DATA" ;;
  combat_dry_run)   bc --es cmd combat_dry_run && echo "$BC_DATA" ;;
  combat_takeover)  bc --es cmd combat_takeover && echo "$BC_DATA" || { echo "$BC_DATA" >&2; exit 1; } ;;
  combat_ghost_on)  bc --es cmd combat_ghost_on && echo "$BC_DATA" ;;
  combat_ghost_off) bc --es cmd combat_ghost_off && echo "$BC_DATA" ;;
  combat_demo)      bc --es cmd combat_demo && echo "$BC_DATA" ;;
  combat_reload)    bc --es cmd combat_reload && echo "$BC_DATA" ;;
  combat_reload_catalog) bc --es cmd combat_reload_catalog && echo "$BC_DATA" ;;
  combat_diag)
    bc --es cmd combat_diag || { echo "combat_diag 失败: $BC_DATA" >&2; exit 1; }
    echo "$BC_DATA" ;;
  combat_stage)
    stage="${1:?用法: mowerctl.sh combat_stage <关卡代号，如 1-7/0-1/CE-6/LS-6>}"
    bc --es cmd combat_stage --es stage "$stage" && echo "$BC_DATA" ;;
  combat_push)
    onnx="${1:?用法: mowerctl.sh combat_push <combat.onnx路径>}"
    [ -f "$onnx" ] || { echo "文件不存在：$onnx" >&2; exit 1; }
    adb_t 10 "${A[@]}" shell mkdir -p "$EXT/models/combat_v7" >/dev/null
    adb_t 120 "${A[@]}" push "$onnx" "$EXT/models/combat_v7/combat.onnx"
    bc --es cmd combat_reload && echo "已推送并热重载：$BC_DATA" ;;
  combat_push_vision)
    onnx="${1:?用法: mowerctl.sh combat_push_vision <combat_vision.onnx路径>}"
    [ -f "$onnx" ] || { echo "文件不存在：$onnx" >&2; exit 1; }
    adb_t 10 "${A[@]}" shell mkdir -p "$EXT/models/combat_v7" >/dev/null
    adb_t 60 "${A[@]}" push "$onnx" "$EXT/models/combat_v7/combat_vision.onnx"
    bc --es cmd combat_reload && echo "已推送视觉模型并热重载：$BC_DATA" ;;
  resync)
    rmem="${1:-false}"
    bc --es cmd resync --ez reset_memory "$rmem" && echo "$BC_DATA" || { echo "$BC_DATA" >&2; exit 1; } ;;
  reset_trial)
    bc --es cmd reset_trial && echo "$BC_DATA" || { echo "$BC_DATA" >&2; exit 1; } ;;
  clear_fail_safe)
    bc --es cmd clear_fail_safe && echo "$BC_DATA" || { echo "$BC_DATA" >&2; exit 1; } ;;
  launch_game)
    if [ -n "${1:-}" ]; then
      bc --es cmd launch_game --es pkg "$1" && echo "$BC_DATA" || { echo "$BC_DATA" >&2; exit 1; }
    else
      bc --es cmd launch_game && echo "$BC_DATA" || { echo "$BC_DATA" >&2; exit 1; }
    fi ;;
  plan)
    args=(--es cmd plan)
    while [ $# -gt 0 ]; do
      case "$1" in
        --stage)              args+=(--es stage "${2:?缺少关卡号}"); shift 2 ;;
        --recruit)            args+=(--ez recruit true); shift ;;
        --no-recruit)         args+=(--ez recruit false); shift ;;
        --recruit-refresh)    args+=(--ez recruit_refresh true); shift ;;
        --no-recruit-refresh) args+=(--ez recruit_refresh false); shift ;;
        --base)               args+=(--ez base true); shift ;;
        --no-base)            args+=(--ez base false); shift ;;
        --mall)               args+=(--ez mall true); shift ;;
        --no-mall)            args+=(--ez mall false); shift ;;
        --checkin)            args+=(--ez checkin true); shift ;;
        --no-checkin)         args+=(--ez checkin false); shift ;;
        --farm)               args+=(--ez farm true); shift ;;
        --no-farm)            args+=(--ez farm false); shift ;;
        --refill)             args+=(--ez refill true); shift ;;
        --no-refill)          args+=(--ez refill false); shift ;;
        *) echo "未知 plan 参数: $1" >&2; exit 1 ;;
      esac
    done
    bc "${args[@]}" && echo "$BC_DATA" ;;
  farm_on)     bc --es cmd farm_on && echo "$BC_DATA" ;;
  farm_off)    bc --es cmd farm_off && echo "$BC_DATA" ;;
  sanity)      bc --es cmd sanity --ei value "${1:-30}" && echo "$BC_DATA" ;;
  rounds)      bc --es cmd rounds --ei value "${1:-10}" && echo "$BC_DATA" ;;
  pause)       bc --es cmd pause && echo "$BC_DATA" ;;
  resume)      bc --es cmd resume && echo "$BC_DATA" ;;
  dump)        bc --es cmd dump && echo "$BC_DATA" || { echo "$BC_DATA" >&2; exit 1; } ;;
  grab)
    label="${1:?用法: mowerctl.sh grab <标签> [输出目录]}"
    outdir="${2:-/tmp/mower-frames}"
    mkdir -p "$outdir"
    bc --es cmd dump --ez sync true --ei timeout_ms 3000 || {
      echo "同步转储失败（capture 在跑吗？）：$BC_DATA" >&2; exit 1; }
    path="$BC_DATA"
    adb_t 20 "${A[@]}" pull "$path" "$outdir/$label.png" >/dev/null 2>&1 || {
      echo "拉取失败：$path" >&2; exit 1; }
    adb_t 10 "${A[@]}" shell rm -f "$path" >/dev/null 2>&1
    echo "$outdir/$label.png" ;;
  reload)      bc --es cmd reload && echo "$BC_DATA" || { echo "$BC_DATA" >&2; exit 1; } ;;
  sync)
    overlay="${1:?用法: mowerctl.sh sync <overlay_prototypes.json>}"
    [ -f "$overlay" ] || { echo "文件不存在：$overlay" >&2; exit 1; }
    adb_t 10 "${A[@]}" shell mkdir -p "$EXT/models/ui_encoder" >/dev/null
    adb_t 30 "${A[@]}" push "$overlay" "$EXT/models/ui_encoder/overlay_prototypes.json" >/dev/null
    echo "已推送 overlay_prototypes.json（下次建流加载外部模型目录时生效）" ;;
  tap)         bc --es cmd tap --ei x "${1:-0}" --ei y "${2:-0}" && echo "$BC_DATA" || { echo "$BC_DATA" >&2; exit 1; } ;;
  swipe)       bc --es cmd swipe --ei x0 "${1:-0}" --ei y0 "${2:-0}" --ei x1 "${3:-0}" \
                   --ei y1 "${4:-0}" --ei ms "${5:-300}" && echo "$BC_DATA" || { echo "$BC_DATA" >&2; exit 1; } ;;
  back)        bc --es cmd back && echo "$BC_DATA" || { echo "$BC_DATA" >&2; exit 1; } ;;
  ping)
    bc --es cmd ping && echo "$BC_DATA" || { echo "$BC_DATA" >&2; exit 1; } ;;
  capture)
    ensure_a11y >/dev/null || true
    adb_t 10 "${A[@]}" shell appops set "$PKG" PROJECT_MEDIA allow >/dev/null 2>&1 || true
    if [ -n "${1:-}" ]; then
      bc --es cmd start_capture --es pkg "$1" || { echo "start_capture 失败: $BC_DATA" >&2; exit 1; }
    else
      bc --es cmd start_capture || { echo "start_capture 失败: $BC_DATA" >&2; exit 1; }
    fi
    if [ "$BC_DATA" = "ok:already_capturing" ]; then
      echo "捕获已在运行中（幂等）"
      bc --es cmd status && echo "$BC_DATA"
      exit 0
    fi
    for _ in $(seq 1 12); do
      sleep 0.5
      if bc --es cmd status && [[ "$BC_DATA" == *"capturing=true"* ]]; then
        echo "$BC_DATA"
        exit 0
      fi
    done
    echo "已下发 start_capture 广播（若首次弹出系统录屏确认框，请在设备端确认）：$BC_DATA" ;;
  stop)        bc --es cmd stop && echo "$BC_DATA" ;;
  logs)        adb_t 15 "${A[@]}" shell logcat -d -s Mower:I | tail -"${1:-30}" ;;
  follow)      "${A[@]}" shell logcat -s Mower:I ;;
  a11y)        ensure_a11y ;;
  *) echo "未知命令: $cmd（见脚本头部注释）" >&2; exit 1 ;;
esac
