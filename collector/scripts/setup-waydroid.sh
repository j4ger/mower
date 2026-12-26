#!/usr/bin/env bash
# Waydroid 一键初始化助手（针对 v04-tx：AMD Radeon 890M 核显 + NVIDIA 独显双卡环境）
# 用法：
#   ./collector/scripts/setup-waydroid.sh init-gpu        # 1) 初始化 VANILLA 镜像并锁定 AMD 核显
#   ./collector/scripts/setup-waydroid.sh install-arm     # 2) 用 uv 运行 waydroid_script 注入 libndk（默认）或传 libhoudini
#   ./collector/scripts/setup-waydroid.sh install-apk [APK路径]  # 3) 启动容器并通过 ADB 安装 B服明日方舟
#   ./collector/scripts/setup-waydroid.sh headless        # 4) 在独立无头 Weston (wayland-waydroid) 中启动 Waydroid
set -euo pipefail

AMD_RENDER_BY_PATH="/dev/dri/by-path/pci-0000:65:00.0-render"
AMD_CARD_BY_PATH="/dev/dri/by-path/pci-0000:65:00.0-card"
DEFAULT_APK="/home/j4ger/Downloads/mrfz_2.8.01_24_20261124_111602_79cf6.apk"
WAYDROID_SCRIPT_DIR="${XDG_CACHE_HOME:-$HOME/.cache}/waydroid_script"

log() { printf '\n[setup-waydroid] %s\n' "$*"; }

cmd_init_gpu() {
  log "1/4 加载 binder_linux 并启动 waydroid-container 服务"
  sudo modprobe binder_linux || true
  sudo systemctl enable --now waydroid-container

  if [[ ! -f /var/lib/waydroid/waydroid.cfg ]]; then
    log "2/4 初始化 Waydroid VANILLA 镜像（更轻量，B服不强依赖 GAPPS）"
    sudo waydroid init -s VANILLA -f
  else
    log "2/4 检测到 /var/lib/waydroid/waydroid.cfg 已存在，跳过 init（如需重来请先 rm -rf /var/lib/waydroid）"
  fi

  log "3/4 定位 AMD Radeon 890M 核显节点（避开 NVIDIA card0）"
  local render_real card_real render_minor card_minor
  render_real="$(readlink -f "$AMD_RENDER_BY_PATH")"
  card_real="$(readlink -f "$AMD_CARD_BY_PATH")"
  render_minor="$(stat -c '%T' "$render_real")"
  card_minor="$(stat -c '%T' "$card_real")"
  # stat %T 返回十六进制 minor，转十进制供 LXC cgroup2 使用
  render_minor=$((16#$render_minor))
  card_minor=$((16#$card_minor))
  echo "  AMD card  : $card_real (major 226, minor $card_minor)"
  echo "  AMD render: $render_real (major 226, minor $render_minor)"

  log "4/4 写入 /var/lib/waydroid/waydroid.cfg 与 LXC 核显直通规则"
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

# 写入 LXC 节点文件，确保仅映射 AMD 核显而非 NVIDIA card0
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
  log "完成！AMD 核显已锁定为 $render_real"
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

  # 自动识别 Waydroid 当前镜像的 Android 版本（11 或 13）
  local android_ver="13"
  if [[ -f /var/lib/waydroid/waydroid.cfg ]] && grep -q "lineage-18\.1" /var/lib/waydroid/waydroid.cfg; then
    android_ver="11"
  fi

  # waydroid_script 以 root 运行时内部又套娃调了 sudo e2fsck/resize2fs，
  # 在 NixOS 的 sudo secure_path 下会丢失注入的 PATH；去掉缓存副本中的冗余 sudo 前缀
  python3 - "$WAYDROID_SCRIPT_DIR/tools/images.py" <<'PY'
import pathlib, sys
p = pathlib.Path(sys.argv[1])
if p.exists():
    txt = p.read_text(encoding="utf-8")
    new_txt = txt.replace('["sudo", "e2fsck"', '["e2fsck"').replace('["sudo", "resize2fs"', '["resize2fs"')
    if new_txt != txt:
        p.write_text(new_txt, encoding="utf-8")
PY

  # waydroid_script 内部会调用 e2fsck / resize2fs / lzip / mountpoint，通过 nix 补齐 PATH 并透传给 sudo
  local extra_bins=""
  local p
  while IFS= read -r p; do
    [[ -d "$p/bin" ]] && extra_bins="${extra_bins}:${p}/bin"
    [[ -d "$p/sbin" ]] && extra_bins="${extra_bins}:${p}/sbin"
  done < <(
    nix build --no-link --print-out-paths \
      /home/j4ger/nix-config#nixosConfigurations.v04-tx.pkgs.e2fsprogs.bin \
      /home/j4ger/nix-config#nixosConfigurations.v04-tx.pkgs.lzip \
      /home/j4ger/nix-config#nixosConfigurations.v04-tx.pkgs.util-linux.bin 2>/dev/null || true
  )

  log "开始注入 ARM 转译层：$bridge (Android $android_ver)"
  sudo env "PATH=${PATH}${extra_bins}" \
    "$WAYDROID_SCRIPT_DIR/.venv/bin/python" "$WAYDROID_SCRIPT_DIR/main.py" \
    -a "$android_ver" install "$bridge"

  sudo systemctl start waydroid-container
  log "$bridge 注入完成并已重启 waydroid-container"
}

cmd_install_apk() {
  local apk="${1:-$DEFAULT_APK}"
  if [[ ! -f "$apk" ]]; then
    echo "错误：未找到 APK 文件：$apk" >&2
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

  log "连接 ADB ($ip:5555) 并安装 B服明日方舟：$apk"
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
  install-apk) cmd_install_apk "${2:-$DEFAULT_APK}" ;;
  headless)    cmd_headless ;;
  *)
    sed -n '2,8p' "$0"
    exit 1
    ;;
esac
