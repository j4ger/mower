#!/usr/bin/env bash
# 从真机素材构建生产用 T1 指纹库（状态名对齐 FSM 期望）。
#
# 数据源：training/data/raw/tour_*.png（巡航 + 战斗流）
# 状态名：与 mower-core/src/farm.rs 的 NAV_1_7.expect 一致
#   home / terminal / maintheme / ep_intro / ep00_map / ep01_map
#   stage_detail / squad / battle / settlement
#
# 用法: training/packs/build_screen_db.sh [输出路径]
set -euo pipefail
cd "$(dirname "$0")/../.."

OUT="${1:-training/packs/screen_db.txt}"
RAW="training/data/raw"
TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT

# 映射表：素材文件名前缀 → FSM 状态名
# 只收录能稳定对应 FSM 期望屏的素材；未知/过渡态不入库（宁缺勿错）
# 注意：tour_bf_home_final / tour_bf_home_check 曾误标为 home，
# 实为导航浮层/中间态（2026-09-09 用 pHash 离群检测发现），故不收录。
# 真主页样本：tour_back_home*（8 张，彼此距离 ≤6/64）
declare -A MAP=(
  [tour_back_home]=home
  [tour_back_home2]=home
  [tour_back_home3]=home
  [tour_back_home4]=home
  [tour_back_home5]=home
  [tour_back_home6]=home
  [tour_back_home7]=home
  [diag_home]=home
  [tour_bf_terminal]=terminal
  [tour_bf_maintheme]=maintheme
  [tour_bf_maintheme_check]=maintheme
  [tour_bf_r3_ckpt_maintheme]=maintheme
  [tour_bf_mainstory]=maintheme   # 实为轮播另一位置（2026-09-10 修正）
  [tour_bf_ep01_map]=ep_intro     # 实为章节介绍页（2026-09-10 修正）
  [tour_bf_chapter_map]=ep00_map
  [tour_bf_ep01_progress]=ep01_map
  [tour_bf_map_pan1]=ep01_map
  [tour_bf_map_pan_back]=ep01_map
  [tour_bf_stage_1_7]=stage_detail
  [tour_bf_autodeploy_on]=stage_detail
  [tour_bf_autodeploy_on2]=stage_detail
  [tour_bf_squad_page]=squad
  [tour_bf_r2_squad]=squad
  [tour_bf_r3_squad]=squad
  [tour_bf_battle_start]=battle
  [tour_bf_battle_mid]=battle
  [tour_bf_r2_start]=battle
  [tour_bf_battle_settle]=settlement
  [tour_bf_r2_settle]=settlement
  [tour_bf_after_settle]=ep01_map
)

CSV="$TMP/manifest.csv"
echo "ts,state,tap,file" > "$CSV"
for prefix in "${!MAP[@]}"; do
  state="${MAP[$prefix]}"
  # 每个前缀可能有多张（时间戳后缀），全部收录为多变体
  for f in "$RAW/${prefix}"_*.png; do
    [ -e "$f" ] || continue
    echo "0,$state,tap(0,0),$(basename "$f")" >> "$CSV"
  done
done

echo "收录 $(($(wc -l < "$CSV") - 1)) 帧，覆盖状态："
tail -n +2 "$CSV" | cut -d, -f2 | sort | uniq -c | sort -rn

nix develop -c sh -c "cargo run -q --release -p mower-replay -- build --dir $RAW --log $CSV --out $OUT" 2>/dev/null \
  || cargo run -q --release -p mower-replay -- build --dir "$RAW" --log "$CSV" --out "$OUT"
echo "→ $OUT"
