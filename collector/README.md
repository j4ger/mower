# 明日方舟（B服）通用视觉数据采集器 & MCP Server

面向状态分类小模型 / 端侧 VLM / 检测器的数据采集底座，完全基于 ADB（同时兼容 **Waydroid** 与 **真机补录**），严格实现单帧复用、原子落盘、真值闭环校验与资源红线硬拦截。

## 1. 回到电脑后的 5 步快速启动

```bash
# 1) 切换已预构建好的 NixOS + Home Manager（无需重启）
nh os switch /home/j4ger/nix-config
nh home switch /home/j4ger/nix-config
sudo modprobe binder_linux

# 2) 初始化 Waydroid VANILLA 镜像，并把容器锁定在 AMD Radeon 890M 核显
./collector/scripts/setup-waydroid.sh init-gpu

# 3) 注入 ARM 转译层（AMD 优先 libndk；若解压/B服 SDK 闪退可换 libhoudini）
./collector/scripts/setup-waydroid.sh install-arm libndk

# 4) 在当前 Niri 会话下打开可视化窗口（已配置 floating 不拉伸），安装并人工登录一次 B服
waydroid show-full-ui &
./collector/scripts/setup-waydroid.sh install-apk

# 5) 登录完成进入主界面后，验收 ADB 连通性与 cutout overlay 列表
nix develop .#collector -c sh -c 'cd collector && uv run arknights-collector doctor'
```

登录态持久化后，后续挂机采集可切换到独立无头 Weston（不占桌面、分辨率 100% 锁死）：
```bash
waydroid session stop
./collector/scripts/setup-waydroid.sh headless
```

## 2. MCP Server 注册方式

```json
{
  "mcpServers": {
    "arknights-collector": {
      "command": "nix",
      "args": [
        "develop",
        "/home/j4ger/orca/workspaces/mower/sailfish#collector",
        "-c",
        "uv",
        "--directory",
        "/home/j4ger/orca/workspaces/mower/sailfish/collector",
        "run",
        "arknights-collector-mcp"
      ],
      "env": {
        "ARKNIGHTS_DATA_DIR": "/home/j4ger/orca/workspaces/mower/sailfish/training/data/arknights_data"
      }
    }
  }
}
```

可选环境变量：
- `ARKNIGHTS_ADB_SERIAL`：显式指定真机或 Waydroid ADB 序列号（不设则自动探测 Waydroid IP 或唯一在线设备）。
- `ARKNIGHTS_WAYLAND_DISPLAY`：切分辨率重启 Waydroid session 时使用的 Wayland socket（如无头模式的 `wayland-waydroid`）。
- `ARKNIGHTS_PACKAGE`：默认 `com.hypergryph.arknights.bilibili`。
- `ARKNIGHTS_OCR_GUARD`：默认 `1`（开启本地离线 RapidOCR 画面文字红线硬拦截，异常时 Fail-Safe 阻断点击）。
- `ARKNIGHTS_ALLOW_BATTLE`：默认 `0`（默认拦截点击「开始行动」避免误耗理智；需采战斗时设为 `1`）。
- `ARKNIGHTS_READONLY`：默认 `0`（设为 `1` 时物理禁止所有 `tap`/`swipe`，只保留截屏观察与返回）。

## 3. 四重大号安全防线（默认全开）

1. **本地离线 OCR 全屏红线硬拦截**：在发出 `adb tap` 前用 `rapidocr-onnxruntime` 扫当前原图，画面任意处出现 `注销账号 / 退出登录 / 寻访一次 / 寻访十次 / 是否消耗 / 购买源石 / 支付 / 恢复理智 / 加急许可 / 确认晋升 / 分解` 等高危词时直接一票否决，只放行 `back`。
2. **本地 OCR 点击点局部禁点**：即使在主页这类含入口文字的正常画面上，点「基建/干员/终端」放行，但只要点击坐标落到 `寻访 / 采购 / 商店 / 设置 / 购买 / 兑换 / 消耗 / 开始行动` 文字块附近，全分辨率自适应精准拦截。
3. **纯图标几何禁飞区**：主页左上角设置齿轮、顶部状态栏源石/理智 `+` 号横条直接禁点（二级界面左上角返回箭头自动放行）。
4. **Fail-Safe 宁停不乱点**：本地 OCR 异常时默认物理拒绝点击，绝不静默降级放行。

## 4. MCP 工具一览

- `observe(force_recapture?)`：稳态截屏（pHash < 2 或 3.5s 超时兜底），原图无损 PNG 落盘，返回 ≤960px JPEG 预览图。
- `act_and_record(...)`：回填上一步 `actual_next` → 硬安全拦截（抽卡/碎石/付费/理智药禁止 `tap`）→ 执行动作 → 等稳态截 `img_after` → 单帧复用。
- `finalize_episode(actual_state?)`：收尾当前轨迹并推进 `ep`。
- `switch_profile(profile_name)`：自动清理旧 cutout/DPI → 切换 `16x9` / `20x9_hole` / `4x3` / `21x9` / `real_phone` → 重启 session 重连 ADB 并拉起游戏。
- `recover(strategy)`：分级卡死恢复（`tap_safe_blank` → `keyevent_back` → `restart_game`）。
- `dataset_stats()` / `device_info()` / `set_pause(paused)`：查看进度分布、设备诊断与 `.pause` 软暂停。

## 5. 本地开发与测试

```bash
nix develop .#collector -c sh -c 'cd collector && uv sync --extra dev && uv run pytest -v'
```
