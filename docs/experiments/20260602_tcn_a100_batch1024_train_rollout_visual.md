# 20260602_tcn_a100_batch1024_train_rollout_visual - train rollout visualization

## 1. 目标

- 任务类型：evaluation / visualization
- 本次目的：使用当前最优模型 `20260602_tcn_a100_batch1024_v1` 的 `best.pt`，在训练集抽取若干 segment，画连续自回归 `pred` 与 `true` 的时域对比图。
- 是否正式训练：否。本次不训练、不更新 checkpoint。

## 2. 代码与环境

- git commit：`037b4a8`
- git status 摘要：当前工作区有未提交的训练代码、skill、实验文档和本次可视化脚本变更；数据、cache、runs、logs、outputs 均按 `.gitignore` 不提交。
- uv 版本：`uv 0.11.5`
- Python 版本：`3.11.15`
- 关键依赖：`torch 2.4.1+cu121`, `numpy 2.4.6`, `matplotlib 3.10.9`
- GPU / CPU：CUDA available，本次脚本自动选择 `cuda`
- 随机种子：未重新采样训练窗口；segment 按可见 APC 覆盖和变化量排序选取。

## 3. 运行命令

```bash
UV_CACHE_DIR=/vepfs-mlp2/mlp-public/250259/lyh/uv-cache TMPDIR=/vepfs-mlp2/mlp-public/250259/lyh/uv-tmp uv run python scripts/04_visualize_rollout.py --run-dir runs/20260602_tcn_a100_batch1024_v1 --checkpoint best.pt --split train --num-segments 3 --max-steps 30000
```

## 4. 配置

- checkpoint：`runs/20260602_tcn_a100_batch1024_v1/checkpoints/best.pt`
- run config：`runs/20260602_tcn_a100_batch1024_v1/config.json`
- cache 路径：`cache/110ms_grid/v1`
- 输出目录：`outputs/eval/20260602_tcn_a100_batch1024_v1_train_rollout_visual`

关键参数：

| 参数 | 值 | 说明 |
|---|---:|---|
| split | train | 训练集 segment |
| selected segments | 3 | 自动选取 warmup 后 30,000 步内 APC 覆盖较高且变化较明显的 segment |
| warmup_steps | 128 | 每个 segment 只 warmup 一次 |
| rollout_steps/segment | 30000 | warmup 后连续自回归预测步数 |
| target_dim | 148 | 只评估前 148 个 sensor |
| excluded sensors | [19, 20, 21] | 19/20/21 原始数据异常，评估排除 |

## 5. 数据范围与数据量

- 数据源：`cache/110ms_grid/v1/train/*.npz`
- 训练集总 segment：37 个，本次抽取 3 个。
- 每个 grid step：110ms。
- 本次每段覆盖约 55 分钟的自回归预测。

样本数量：

| segment | evaluated_steps | livedata_steps | apc_steps | evaluated_points |
|---|---:|---:|---:|---:|
| `train_segment_000014.npz` | 30000 | 5198 | 24802 | 4350000 |
| `train_segment_000022.npz` | 30000 | 8584 | 21416 | 4350000 |
| `train_segment_000019.npz` | 30000 | 19652 | 10348 | 4350000 |


## 6. Target 与指标

- target 定义：每个 grid timestamp 的 normalized sensor 全量值。
- rollout 方式：每个 segment 起点只 warmup 一次，warmup 后将上一时刻预测 sensor 作为下一时刻输入，action_state / evt / source 使用当前 grid 的真实 exogenous 特征。
- 正确点定义：`pred` 和 `true` 同时小于 `0.005` 视为正确；否则 `abs(pred - true) / abs(true) < 0.2` 视为正确。
- source shading：图中蓝色背景为 livedata，橙色背景为 APC。

## 7. 评估结果

汇总：

| metric | value |
|---|---:|
| segments | 3 |
| evaluated_points | 13050000 |
| rollout_accuracy | 0.909435 |
| livedata_accuracy | 0.917839 |
| apc_accuracy | 0.904469 |

分 segment：

| segment | steps | live | apc | acc | live_acc | apc_acc |
|---|---:|---:|---:|---:|---:|---:|
| `train_segment_000014.npz` | 30000 | 5198 | 24802 | 0.911649 | 0.941817 | 0.905327 |
| `train_segment_000022.npz` | 30000 | 8584 | 21416 | 0.907067 | 0.912086 | 0.905055 |
| `train_segment_000019.npz` | 30000 | 19652 | 10348 | 0.909590 | 0.914009 | 0.901199 |

最差通道摘要：

| segment | lowest-accuracy sensors |
|---|---|
| `train_segment_000014.npz` | s30 acc=0.024 mae=0.1607, s8 acc=0.025 mae=0.1513, s41 acc=0.069 mae=0.0299, s144 acc=0.152 mae=0.0045, s51 acc=0.193 mae=0.1383, s50 acc=0.268 mae=0.1302, s67 acc=0.289 mae=0.0149, s53 acc=0.289 mae=0.0124 |
| `train_segment_000022.npz` | s51 acc=0.023 mae=0.1262, s144 acc=0.027 mae=0.0068, s50 acc=0.035 mae=0.1211, s52 acc=0.043 mae=0.1476, s8 acc=0.115 mae=0.1012, s30 acc=0.140 mae=0.0974, s41 acc=0.200 mae=0.0682, s68 acc=0.282 mae=0.0311 |
| `train_segment_000019.npz` | s144 acc=0.010 mae=0.0098, s51 acc=0.021 mae=0.1461, s50 acc=0.027 mae=0.1378, s41 acc=0.031 mae=0.0759, s52 acc=0.132 mae=0.1905, s68 acc=0.171 mae=0.0449, s30 acc=0.205 mae=0.0918, s8 acc=0.215 mae=0.0840 |

关键观察：

- 训练集抽样段的整体连续 rollout accuracy 为 `0.909435`，与验证集 best run 的 30,000-step rollout accuracy `0.906476` 接近，说明当前模型在训练抽样段没有出现明显训练集内发散。
- APC 区间 accuracy `0.904469` 略低于 livedata `0.917839`，符合 APC 快速变化更多、时间局部变化更尖锐的特点。
- 多个 segment 的低准确率通道集中在 `sensor8/30`、`sensor50/51/52`、`sensor41/42`、`sensor68`、`sensor144`；其中 `sensor8/30` 是 MFC 成对通道，后续建议重点看 action-state 到 MFC 稳态幅度的映射是否有系统性偏差。

## 8. 产物路径

- summary：`outputs/eval/20260602_tcn_a100_batch1024_v1_train_rollout_visual/summary.json`
- report：`outputs/eval/20260602_tcn_a100_batch1024_v1_train_rollout_visual/report.md`
- selected sensor plots：`outputs/eval/20260602_tcn_a100_batch1024_v1_train_rollout_visual/*_selected.png`
- worst sensor plots：`outputs/eval/20260602_tcn_a100_batch1024_v1_train_rollout_visual/*_worst.png`

主要图像：

| segment | selected sensors | worst sensors |
|---|---|---|
| `train_segment_000014.npz` | `outputs/eval/20260602_tcn_a100_batch1024_v1_train_rollout_visual/train_segment_000014_selected.png` | `outputs/eval/20260602_tcn_a100_batch1024_v1_train_rollout_visual/train_segment_000014_worst.png` |
| `train_segment_000022.npz` | `outputs/eval/20260602_tcn_a100_batch1024_v1_train_rollout_visual/train_segment_000022_selected.png` | `outputs/eval/20260602_tcn_a100_batch1024_v1_train_rollout_visual/train_segment_000022_worst.png` |
| `train_segment_000019.npz` | `outputs/eval/20260602_tcn_a100_batch1024_v1_train_rollout_visual/train_segment_000019_selected.png` | `outputs/eval/20260602_tcn_a100_batch1024_v1_train_rollout_visual/train_segment_000019_worst.png` |

## 9. 问题与下一步

- 当前图像查看需要在文件系统中打开 PNG；对话内图片查看工具受 sandbox namespace 限制，无法直接渲染本地图片。
- 下一步建议优先检查低准确率通道对应的 action 组合、source 分布和真实 sensor 是否存在极短尖峰或离散状态跳变。
- 之后可以扩展脚本，按 action event 附近自动截取局部窗口，生成更适合 APC 快速响应分析的 zoom-in 图。
