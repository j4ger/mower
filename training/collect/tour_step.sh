#!/usr/bin/env bash
# 巡航步进：点击 → 等待 → 截屏验看（/tmp/tour_last.png）→ 按状态名归档。
# 用法: tour_step.sh <serial> <x> <y> <sleep_s> <state_label>
set -u
ADB_BIN="${ADB_BIN:-/nix/store/9y7nkwp96rr7aprcypvpxlkn1g4799cc-androidsdk/libexec/android-sdk/platform-tools/adb}"
DEV="$1"; X="$2"; Y="$3"; S="${4:-3}"; STATE="$5"
"$ADB_BIN" -s "$DEV" shell "input tap $X $Y"
sleep "$S"
# 此设备 screencap 会向 stdout 打多屏警告，exec-out 直取会污染 PNG，故走 设备文件+pull
"$ADB_BIN" -s "$DEV" shell "screencap -p /sdcard/mower_tour.png"
sleep 1
"$ADB_BIN" -s "$DEV" pull /sdcard/mower_tour.png /tmp/tour_last.png >/dev/null 2>&1
"$ADB_BIN" -s "$DEV" shell "rm -f /sdcard/mower_tour.png"
if [ ! -s /tmp/tour_last.png ]; then echo "CAPTURE_FAILED"; exit 1; fi
F="tour_${STATE}_$(date +%H%M%S).png"
cp /tmp/tour_last.png "training/data/raw/$F"
echo "$(date -Is),$STATE,tap($X,$Y),$F" >> training/data/raw/tour_log.csv
echo "SAVED $F"
