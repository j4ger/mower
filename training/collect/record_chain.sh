#!/usr/bin/env bash
# 录屏分段链（M2 回放工作台素材）：设备端 180s/段循环录屏，宿主机定期拉回并删除源文件。
# 用法: record_chain.sh <serial> <总小时数>
set -u
ADB_BIN="${ADB_BIN:-/nix/store/9y7nkwp96rr7aprcypvpxlkn1g4799cc-androidsdk/libexec/android-sdk/platform-tools/adb}"
DEV="${1:?device serial}"
MAX_H="${2:-8}"
END=$(( $(date +%s) + MAX_H * 3600 ))
echo "$(date -Is) record chain start" >> /tmp/mower_rec.log
while [ "$(date +%s)" -lt "$END" ]; do
    TS=$(date +%Y%m%d-%H%M%S)
    "$ADB_BIN" -s "$DEV" shell "screenrecord --bit-rate 4000000 --time-limit 180 /sdcard/mower_rec_$TS.mp4" >/dev/null 2>&1
    echo "$(date -Is) chunk $TS done" >> /tmp/mower_rec.log
done
echo "$(date -Is) record chain end" >> /tmp/mower_rec.log
