#!/usr/bin/env bash
# Waydroid 本地开发/采集初始化助手（支持双显卡环境锁定核显，全部本机差异均通过环境变量覆盖）
#
# 用法：
#   scripts/setup-waydroid.sh init-gpu              # 1) 初始化 VANILLA 镜像并锁定 GPU 渲染节点
#   scripts/setup-waydroid.sh install-arm [libndk]  # 2) 用 uv 运行 waydroid_script 注入 libndk / libhoudini
#   scripts/setup-waydroid.sh install-apk <APK路径> # 3) 启动容器并通过 ADB 安装目标 APK
#   scripts/setup-waydroid.sh headless              # 4) 在无头 Weston (wayland-waydroid) 中启动 Waydroid
#
# 可选环境变量：
#   WAYDROID_DRM_RENDER   指定渲染节点路径（默认优先 /run/amd-igpu-render，否则自动选 /dev/dri/renderD128）
#   WAYDROID_DRM_CARD     指定对应 card 节点路径（留空则按同 PCI 设备或 /dev/dri/card0 自动探测）
#   ARKNIGHTS_APK         install-apk 的默认 APK 路径
#   ARKNIGHTS_WAYLAND_DISPLAY  headless 模式的 Wayland socket（默认 wayland-waydroid）
set -euo pipefail

WAYDROID_SCRIPT_DIR="${XDG_CACHE_HOME:-$HOME/.cache}/waydroid_script"

log() { printf '\n[setup-waydroid] %s\n' "$*"; }

detect_render_node() {
  if [[ -n "${WAYDROID_DRM_RENDER:-}" ]]; then
    readlink -f "$WAYDROID_DRM_RENDER"
    return
  fi
  if [[ -e /run/amd-igpu-render ]]; then
    readlink -f /run/amd-igpu-render
    return
  fi
  readlink -f /dev/dri/renderD128
}

detect_card_node() {
  local render_real="$1"
  if [[ -n "${WAYDROID_DRM_CARD:-}" ]]; then
    readlink -f "$WAYDROID_DRM_CARD"
    return
  fi
  local by_path
  for by_path in /dev/dri/by-path/*-render; do
    if [[ "$(readlink -f "$by_path")" == "$render_real" ]]; then
      local card_link="${by_path%-render}-card"
      if [[ -e "$card_link" ]]; then
        readlink -f "$card_link"
        return
      fi
    fi
  done
  readlink -f /dev/dri/card0
}

cmd_init_gpu() {
  log "1/4 加载 binder_linux 并启动 waydroid-container 服务"
  sudo modprobe binder_linux || true
  sudo systemctl enable --now waydroid-container

  if [[ ! -f /var/lib/waydroid/waydroid.cfg ]]; then
    log "2/4 初始化 Waydroid VANILLA 镜像（更轻量，B服不强依赖 GAPPS）"
    sudo waydroid init -s VANILLA -f
  else
    log "2/4 检测到 /var/lib/waydroid/waydroid.cfg 已存在，跳过 init"
  fi

  log "3/4 定位目标 DRM 渲染与显示节点"
  local render_real card_real render_minor card_minor
  render_real="$(detect_render_node)"
  card_real="$(detect_card_node "$render_real")"
  render_minor="$(stat -c '%T' "$render_real")"
  card_minor="$(stat -c '%T' "$card_real")"
  render_minor=$((16#$render_minor))
  card_minor=$((16#$card_minor))
  echo "  DRM card  : $card_real (major 226, minor $card_minor)"
  echo "  DRM render: $render_real (major 226, minor $render_minor)"

  log "4/4 写入 /var/lib/waydroid/waydroid.cfg 与 LXC 设备直通规则"
  sudo python3 - "$render_real" "$card_real" "$card_minor" "$render_minor" <<'PY'
import pathlib, re, sys

render_real, card_real, card_minor, render_minor = sys.argv[1:5]

cfg_path = pathlib.Path("/var/lib/waydroid/waydroid.cfg")
text = cfg_path.read_text(encoding="utf-8")
if re.search(r"^drm_device\s*=", text, flags=re.M):
    text = re.sub(r"^drm_device\s*=.*$", f"drm_device = {render_real}", text, flags=re.M)
else:
    text = re.sub(r"(\[waydroid\]\s*\n)", rf"\1drm_device = {render_real}\n", text, count=1)
cfg_path.write_text(text, encoding="utf-8")

lxc_nodes = pathlib.Path("/var/lib/waydroid/lxc/waydroid/config_nodes")
if lxc_nodes.exists():
    lines = lxc_nodes.read_text(encoding="utf-8").splitlines()
    filtered = [ln for ln in lines if "/dev/dri/" not in ln and "c 226:" not in ln]
    filtered.extend([
        f"lxc.mount.entry = {card_real} dev/dri/card0 none bind,create=file,optional 0 0",
        f"lxc.mount.entry = {render_real} dev/dri/renderD128 none bind,create=file,optional 0 0",
        f"lxc.cgroup2.devices.allow = c 226:{card_minor} rwm",
        f"lxc.cgroup2.devices.allow = c 226:{render_minor} rwm",
    ])
    lxc_nodes.write_text("\n".join(filtered) + "\n", encoding="utf-8")
    print(f"已更新 {lxc_nodes}")
else:
    print(f"提示：未找到 {lxc_nodes}，将在 upgrade --offline 后生效")
PY

  sudo waydroid upgrade --offline || true
  sudo systemctl restart waydroid-container
  log "完成！DRM 渲染节点已锁定为 $render_real"
}

cmd_install_arm() {
  local bridge="${1:-libndk}"
  if [[ "$bridge" != "libndk" && "$bridge" != "libhoudini" ]]; then
    echo "错误：参数必须是 libndk 或 libhoudini（严禁同时安装两个）" >&2
    exit 1
  fi

  log "停止 waydroid-container 以安全注入 $bridge"
  sudo systemctl stop waydroid-container || true

  if [[ ! -d "$WAYDROID_SCRIPT_DIR/.git" ]]; then
    git clone --depth 1 https://github.com/casualsnek/waydroid_script.git "$WAYDROID_SCRIPT_DIR"
  fi

  log "使用 uv 在隔离 venv 中准备 waydroid_script 依赖"
  (
    cd "$WAYDROID_SCRIPT_DIR"
    uv venv --allow-existing .venv
    uv pip install --python .venv/bin/python -r requirements.txt
  )

  local android_ver="13"
  if [[ -f /var/lib/waydroid/waydroid.cfg ]] && grep -q "lineage-18\.1" /var/lib/waydroid/waydroid.cfg; then
    android_ver="11"
  fi

  # 去掉缓存副本中套娃的 sudo 前缀，避免部分发行版 sudo secure_path 丢失 PATH
  python3 - "$WAYDROID_SCRIPT_DIR/tools/images.py" <<'PY'
import pathlib, sys
p = pathlib.Path(sys.argv[1])
if p.exists():
    txt = p.read_text(encoding="utf-8")
    new_txt = txt.replace('["sudo", "e2fsck"', '["e2fsck"').replace('["sudo", "resize2fs"', '["resize2fs"')
    if new_txt != txt:
        p.write_text(new_txt, encoding="utf-8")
PY

  # 若当前环境缺少 e2fsck/lzip/mountpoint，可通过 EXTRA_BIN_PATH 透传
  local full_path="${PATH}${EXTRA_BIN_PATH:+:$EXTRA_BIN_PATH}"
  log "开始注入 ARM 转译层：$bridge (Android $android_ver)"
  sudo env "PATH=${full_path}" \
    "$WAYDROID_SCRIPT_DIR/.venv/bin/python" "$WAYDROID_SCRIPT_DIR/main.py" \
    -a "$android_ver" install "$bridge"

  sudo systemctl start waydroid-container
  log "$bridge 注入完成并已重启 waydroid-container"
}

cmd_install_apk() {
  local apk="${1:-${ARKNIGHTS_APK:-}}"
  if [[ -z "$apk" || ! -f "$apk" ]]; then
    echo "用法：scripts/setup-waydroid.sh install-apk <APK路径>（或设置 ARKNIGHTS_APK）" >&2
    exit 1
  fi

  log "设置初始 16x9 分辨率（1920x1080）"
  waydroid prop set persist.waydroid.width 1920 || true
  waydroid prop set persist.waydroid.height 1080 || true

  local ip=""
  ip="$(waydroid status 2>/dev/null | awk '/IP address:/ {print $NF}' || true)"
  if [[ -z "$ip" ]]; then
    log "Waydroid session 尚未启动，请在当前 Wayland 终端先运行：waydroid show-full-ui"
    exit 1
  fi

  log "连接 ADB ($ip:5555) 并安装目标 APK：$apk"
  adb connect "$ip:5555"
  adb -s "$ip:5555" install -r "$apk"
  log "安装完成！启动游戏进行首次人工登录："
  local act
  act="$(adb -s "$ip:5555" shell cmd package resolve-activity --brief com.hypergryph.arknights.bilibili | tail -n 1 | tr -d '\r')"
  adb -s "$ip:5555" shell am start -n "$act"
}

cmd_headless() {
  local sock="${ARKNIGHTS_WAYLAND_DISPLAY:-wayland-waydroid}"
  log "启动无头 GL Weston 合成器（socket=$sock）与 Waydroid Full UI"
  if ! pgrep -f "weston.*--socket=${sock}" >/dev/null 2>&1; then
    local mesa_icd="/run/opengl-driver/share/glvnd/egl_vendor.d/50_mesa.json"
    if [[ -f "$mesa_icd" ]]; then
      __EGL_VENDOR_LIBRARY_FILENAMES="$mesa_icd" \
        weston --backend=headless --renderer=gl --socket="$sock" --width=2560 --height=1440 --idle-time=0 \
        >/tmp/weston-waydroid.log 2>&1 &
    else
      weston --backend=headless --renderer=gl --socket="$sock" --width=2560 --height=1440 --idle-time=0 \
        >/tmp/weston-waydroid.log 2>&1 &
    fi
    sleep 1.5
  fi
  WAYLAND_DISPLAY="$sock" waydroid show-full-ui >/tmp/waydroid-session.log 2>&1 &
  sleep 4
  waydroid status
  echo "后续使用采集工具时请设置：export ARKNIGHTS_WAYLAND_DISPLAY=$sock"
}

case "${1:-}" in
  init-gpu)    cmd_init_gpu ;;
  install-arm) cmd_install_arm "${2:-libndk}" ;;
  install-apk) cmd_install_apk "${2:-}" ;;
  headless)    cmd_headless ;;
  *)
    sed -n '2,15p' "$0"
    exit 1
    ;;
esac
