# 明日方舟（B服）通用视觉数据采集器 & MCP Server

面向端侧视觉状态分类模型的数据采集底座，完全基于 ADB（同时兼容 **Waydroid** 与 **真机补录**），严格实现单帧复用、原子落盘、真值闭环校验与资源红线硬拦截。

## 1. 快速启动（Waydroid）

```bash
# 1) 初始化 Waydroid VANILLA 镜像并锁定 GPU 渲染节点
scripts/setup-waydroid.sh init-gpu

# 2) 注入 ARM 转译层（AMD 优先 libndk；如 B服 SDK 闪退可换 libhoudini）
scripts/setup-waydroid.sh install-arm libndk

# 3) 打开可视化窗口，安装目标 APK 并完成一次人工登录
waydroid show-full-ui &
scripts/setup-waydroid.sh install-apk /path/to/arknights_bilibili.apk

# 4) 验收 ADB 连通性与 cutout overlay 列表
nix develop .#collector -c sh -c 'cd ml/collector && uv run arknights-collector doctor'
```

登录态持久化后，后续挂机采集可切换到无头 Weston（分辨率锁死且不占桌面）：

```bash
waydroid session stop
scripts/setup-waydroid.sh headless
```

## 2. MCP Server 注册示例

将 `<repo-root>` 替换为本仓库绝对路径：

```json
{
  "mcpServers": {
    "arknights-collector": {
      "command": "nix",
      "args": [
        "develop",
        "<repo-root>#collector",
        "-c",
        "uv",
        "--directory",
        "<repo-root>/ml/collector",
        "run",
        "arknights-collector-mcp"
      ],
      "env": {
        "ARKNIGHTS_DATA_DIR": "<repo-root>/ml/data/arknights_data"
      }
    }
  }
}
```

可选环境变量：
- `ARKNIGHTS_ADB_SERIAL`：显式指定真机或 Waydroid ADB 序列号（不设则自动探测）。
- `ARKNIGHTS_WAYLAND_DISPLAY`：切分辨率重启 Waydroid session 时使用的 Wayland socket（如 `wayland-waydroid`）。
- `ARKNIGHTS_PACKAGE`：默认 `com.hypergryph.arknights.bilibili`。
- `ARKNIGHTS_OCR_GUARD`：默认 `1`（开启本地离线 RapidOCR 画面文字红线硬拦截，异常时 Fail-Safe 阻断点击）。
- `ARKNIGHTS_ALLOW_BATTLE`：默认 `0`（默认拦截点击「开始行动」避免误耗理智；需采战斗时设为 `1`）。
- `ARKNIGHTS_READONLY`：默认 `0`（设为 `1` 时物理禁止所有 `tap`/`swipe`，只保留截屏观察与返回）。

## 3. 四重安全防线（默认全开）

1. **本地离线 OCR 全屏红线硬拦截**：发出 `adb tap` 前用 `rapidocr-onnxruntime` 扫描原图，命中注销/抽卡确认/付费/源石/理智药/晋升分解等高危词时直接一票否决，仅放行 `back`。
2. **本地 OCR 点击点局部禁点**：在正常主页上精准放行基建/干员/终端，拦截落到寻访/采购/商店/设置/开始行动等入口文字块附近的点击。
3. **纯图标几何禁飞区**：主页左上角设置齿轮、顶部状态栏源石/理智 `+` 条直接禁点。
4. **Fail-Safe 宁停不乱点**：本地 OCR 异常时物理拒绝点击，绝不静默放行。

## 4. MCP 工具一览

- `observe(force_recapture?)`：稳态截屏（pHash < 2 或 3.5 s 超时兜底），无损 PNG 落盘，返回 ≤960 px JPEG 预览图。
- `act_and_record(...)`：回填上一步 `actual_next` → 安全硬拦截 → 执行动作 → 等稳态截 `img_after` → 单帧复用。
- `finalize_episode(actual_state?)`：收尾当前轨迹并推进 `ep`。
- `switch_profile(profile_name)`：切换 `16x9` / `20x9_hole` / `4x3` / `21x9` / `real_phone`（先停 session 再重配）。
- `recover(strategy)` / `dataset_stats()` / `device_info()` / `set_pause(paused)`。

## 5. 本地单测

```bash
nix develop .#collector -c sh -c 'cd ml/collector && uv sync --extra dev && uv run pytest -v'
```
