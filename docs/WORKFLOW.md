# X-H1 Focus F0 + F1 工程工作流

本工具包参照 `xh1_ultimate` 的模块化组织（JSON 配置驱动 + `tools/` 核心模块 + `scripts/` 离线回归），覆盖 `README.md` 中的 **F0 原厂基线** 与 **F1 离线追踪原型**，不改动机身固件与镜头驱动，也不编造任何真机基线数据。

## 目录结构

- `xh1_focus_config.json`：F0 协议阈值与 F1 离线研究默认参数。
- `data/f0_baseline_trials.csv`：空 F0 样次记录表（前 14 列与 `docs/AF_BASELINE.md` 完全一致，0 条编造数据）。
- `tools/f0_schema.py`：F0 表头校验、`NR` 处理与分组汇总。
- `tools/fuji_exif.py`：本地原始富士 JPG 的 EXIF 与 MakerNote 对焦字段解析（支持剥离 EXIF 后的安全降级）。
- `tools/focus_plane.py`：主体 ROI vs 背景 ROI 清晰度（Laplacian 方差 / Tenengrad 梯度能量）对比，辅助区分跳焦与全局运动模糊。
- `tools/f1_tracker.py`：F1 三策略对比实现（`naive_top_score`、`simple_hold`、`conservative_reacquire`）。
- `f0_record.py`：F0 录入 / 校验 / 汇总 CLI。
- `f0_inspect.py`：扫描本地连拍目录输出 EXIF 与主/背焦平面清晰度对比表。
- `f1_eval.py`：在标注序列 JSON 上运行 F1 三策略对比评测。
- `scripts/verify_f0_protocol.py` / `scripts/verify_f1_tracker.py` / `scripts/verify_focus_all.py`：全量离线验收套件。

## 运行依赖

F0 记录和 F1 离线评测仅使用 Python 标准库；照片检查另需 NumPy 和 Pillow（`python -m pip install numpy Pillow`）。清晰度分数仅供辅助判读，真实 X-H1 的 MakerNote 字段仍需原片对照验证。

## 常用命令

```bash
# 1. 运行全量 F0 + F1 离线自检
python3 scripts/verify_focus_all.py

# 2. 检查本地一组连拍原图（保留 EXIF）的焦平面与对焦元数据
python3 f0_inspect.py /path/to/burst_folder \
  --subject-roi 0.45,0.45,0.85,0.85 \
  --background-roi 0.20,0.02,0.62,0.32

# 3. 示例：把下面参数替换为真实观测值，记录放在本地表
python3 f0_record.py --csv trials.local.csv init
python3 f0_record.py --csv trials.local.csv add --trial-id F0-001 --firmware 2.15 --lens "XF35mmF1.4" \
  --af-mode "AF-C Wide/Tracking" --af-preset "default" --scene "short_occlusion" \
  --frame-count 24 --scorable-frames 18 --sharp-frames 14 \
  --background-switches 1 --reacquire-frames 4
python3 f0_record.py --csv trials.local.csv summarize

# 4. 在标注视频序列上运行 F1 离线对比
python3 f1_eval.py /path/to/labeled_sequence.json
```
