#!/usr/bin/env bash
# 整夜被动采集（M2 数据管线第一步）：每 TICK 秒截屏，md5 与上一帧去重后入库。
# 停止条件：超过 MAX_H 小时 / 电量 <15 / 出现 training/data/STOP 文件 / adb 彻底失联。
# 产物：OUT/*.png + manifest.csv（ts,file,md5），结尾写 harvest.log 摘要。
set -u
ADB_BIN="${ADB_BIN:-/nix/store/9y7nkwp96rr7aprcypvpxlkn1g4799cc-androidsdk/libexec/android-sdk/platform-tools/adb}"
DEV="${1:?device serial}"
OUT="${2:-training/data/raw}"
MAX_H="${3:-8}"
TICK="${TICK:-30}"
WIFI="192.168.1.162:5555"
mkdir -p "$OUT"
MANIFEST="$OUT/manifest.csv"
[ -f "$MANIFEST" ] || echo "ts,file,md5" > "$MANIFEST"
END=$(( $(date +%s) + MAX_H * 3600 ))
PREV_MD5=""
SAVED=0
echo "$(date -Is) harvest start dev=$DEV out=$OUT max=${MAX_H}h" >> "$OUT/harvest.log"

while [ "$(date +%s)" -lt "$END" ]; do
    [ -f training/data/STOP ] && { echo "$(date -Is) stop-file" >> "$OUT/harvest.log"; break; }

    BAT=$("$ADB_BIN" -s "$DEV" shell dumpsys battery 2>/dev/null | awk '/level/{print $2}' | tr -d '\r')
    if [ -n "$BAT" ] && [ "$BAT" -lt 15 ]; then
        echo "$(date -Is) battery-low($BAT)" >> "$OUT/harvest.log"; break
    fi

    TMP=$(mktemp /tmp/mower_frame_XXXXXX.png)
    # exec-out 会被多屏警告污染，走 设备文件+pull
    "$ADB_BIN" -s "$DEV" shell "screencap -p /sdcard/mower_harv.png" >/dev/null 2>&1
    "$ADB_BIN" -s "$DEV" pull /sdcard/mower_harv.png "$TMP" >/dev/null 2>&1
    "$ADB_BIN" -s "$DEV" shell "rm -f /sdcard/mower_harv.png" >/dev/null 2>&1
    if [ -s "$TMP" ]; then
        MD5=$(md5sum "$TMP" | cut -d' ' -f1)
        if [ "$MD5" != "$PREV_MD5" ]; then
            F="$(date +%Y%m%d-%H%M%S).png"
            mv "$TMP" "$OUT/$F"
            echo "$(date -Is),$F,$MD5" >> "$MANIFEST"
            PREV_MD5="$MD5"; SAVED=$((SAVED+1))
        else
            rm -f "$TMP"
        fi
    else
        rm -f "$TMP"
        # 断连自救：先试 WiFi 重连，连续 5 次（约 1 分钟）仍失败才判死
        "$ADB_BIN" connect "$WIFI" >/dev/null 2>&1 || true
        LOSE=0
        for try in 1 2 3 4 5; do
            sleep 10
            if "$ADB_BIN" devices | awk '{print $1}' | grep -qx "$DEV"; then
                LOSE=0; break
            fi
            "$ADB_BIN" connect "$WIFI" >/dev/null 2>&1 || true
            LOSE=$((LOSE+1))
        done
        if [ "$LOSE" -ge 5 ]; then
            echo "$(date -Is) device-lost" >> "$OUT/harvest.log"; break
        fi
        echo "$(date -Is) hiccup-recovered(try=$LOSE)" >> "$OUT/harvest.log"
    fi
    sleep "$TICK"
done
echo "$(date -Is) harvest end saved=$SAVED" >> "$OUT/harvest.log"
