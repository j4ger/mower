#!/usr/bin/env bash
# 一键构建安装 + 自动恢复无障碍（绕过 MIUI 重装后需手动重开的问题）。
#
# 用法: training/collect/deploy.sh [serial]
# 流程：gradlew assembleDebug → adb install → 恢复无障碍声明 → 拉起 App
set -euo pipefail
cd "$(dirname "$0")/../.."

# 设备探测：DEV 可覆盖；缺省取第一台在线设备
DEV="${DEV:-$(nix develop .#android -c adb devices 2>/dev/null | awk '$2=="device"{print $1; exit}')}"
[ -n "$DEV" ] || { echo "无在线设备（adb devices 为空），或设置 DEV=serial" >&2; exit 1; }
SELF="dev.j4ger.mower/dev.j4ger.mower.accessibility.MowerAccessibilityService"
MIUI="com.miui.securitycenter/com.miui.gamebooster.gbservices.AntiMsgAccessibilityService"
APK="app/build/outputs/apk/debug/app-debug.apk"

echo "[1/4] 构建 APK"
build_log=$(mktemp)
if ! nix develop .#android -c ./gradlew assembleDebug --console=plain >"$build_log" 2>&1; then
  grep -E "^e: |error:|FAILURE" "$build_log" | head -20
  echo "构建失败（完整日志见 $build_log）" >&2
  exit 1
fi
grep -E "^e: |BUILD" "$build_log" | head -20
rm -f "$build_log"
[ -f "$APK" ] || { echo "构建产物缺失：$APK" >&2; exit 1; }

# 防「构建失败但仍装了旧包」：APK 必须比所有源码/资产新。
# （真机上表现为改了代码、装完却还是旧行为，曾因此白排查一轮。）
# 排除生成物：build-android.sh 每次都会重写 uniffi 绑定与 jniLibs（内容相同也刷新 mtime），
# 会假报「APK 早于源文件」。这两处是 gradle 的输入，内容真变了 gradle 自己会重编。
newest_src=$(find app/src mower-core/src -type f -newer "$APK" \
  -not -path 'app/src/main/java/uniffi/*' \
  -not -path 'app/src/main/jniLibs/*' \
  -print -quit 2>/dev/null || true)
[ -z "$newest_src" ] || {
  echo "APK 早于源文件（$newest_src），构建未生效，拒绝安装" >&2
  exit 1
}

echo "[2/4] 安装"
nix develop .#android -c adb -s "$DEV" install -r "$APK" 2>&1 | tail -1

echo "[3/4] 拉起 App"
nix develop .#android -c sh -c "
  adb -s $DEV logcat -c
  adb -s $DEV shell 'am force-stop dev.j4ger.mower'
  adb -s $DEV shell 'am start -n dev.j4ger.mower/.MainActivity'
" >/dev/null 2>&1
sleep 3

# 必须先拉起 App 再写 a11y：刚装完包时服务记录尚未注册，settings put 会被丢弃
# （实测回读为 null）；且 MIUI 会吞掉「本服务:MIUI 服务」的组合写法，只写自己才生效。
echo "[4/4] 恢复无障碍（重装后系统会清除，需在 App 起来后重设）"
nix develop .#android -c sh -c "
  adb -s $DEV shell 'settings put secure enabled_accessibility_services $SELF'
  adb -s $DEV shell 'settings put secure accessibility_enabled 1'
  adb -s $DEV shell 'svc power stayon usb'
  adb -s $DEV shell 'settings put system screen_off_timeout 600000'
" >/dev/null 2>&1

sleep 2
echo "--- 无障碍状态 ---"
nix develop .#android -c adb -s "$DEV" shell "settings get secure enabled_accessibility_services" 2>/dev/null
echo "部署完成"
