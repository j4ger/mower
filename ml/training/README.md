# 离线视觉训练与模型导出管线（`ml/training/`）

配合 `nix develop .#training` 与本地 `uv venv` 使用，输出端侧 ONNX 模型与原型库到 `android/app/src/main/assets/models/`。

## 目录分工

- `ui_encoder/`：`MowerUIEncoder`（MobileNetV3-Small + 双头架构）训练、数据增强、无泄漏清单构建（`build_manifest.py`）、Colab 轻量打包（`pack_colab_bundle.py`）与发布包导出（`export_release_bundle.py`）。
- `ocr/`：`PP-OCRv4_mobile` 资产导出与逐框对拍验证（`export_ocr_v4.py`）、严格字段级基准评测（`ocr_benchmark.py`）。
- `tools/`：数据集审计清洗（`audit_dataset.py`）、国服公招表烘焙参考脚本（`bake_recruit.py`）。

## 常用流程

```bash
# 1. 初始化依赖（PyTorch/CUDA 按需加 --extra train）
nix develop .#training -c sh -c 'cd ml/training && uv sync'

# 2. 审计采集数据集并构建无泄漏训练清单（数据位于 ml/data/arknights_data）
nix develop .#training -c sh -c 'cd ml/training && uv run python tools/audit_dataset.py --check'
nix develop .#training -c sh -c 'cd ml/training && uv run python ui_encoder/build_manifest.py'

# 3. 打包 Colab 轻量上传包
nix develop .#training -c sh -c 'cd ml/training && uv run python ui_encoder/pack_colab_bundle.py'

# 4. 导出 PP-OCRv4_mobile 至 android/app/src/main/assets/models/ocr/
nix develop .#training -c sh -c 'cd ml/training && uv run python ocr/export_ocr_v4.py'
```
