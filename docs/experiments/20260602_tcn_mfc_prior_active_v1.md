# 20260602_tcn_mfc_prior_active_v1 - MFC action prior + active-balanced loss

## 1. 目标

- 任务类型：formal training + continuous autoregressive rollout evaluation + MFC sparse signal debug。
- 本次目的：针对 MFC 稀疏 active 信号幅度预测不足的问题，引入 `MFC action prior` 和 `active-balanced loss`，验证是否能恢复 mapped MFC 通道的稳态幅度。
- 是否正式训练：是。

## 2. 代码与环境

- Python / torch：`Python 3.11`，`torch 2.4.1+cu121`。
- GPU：`NVIDIA A100-SXM4-80GB`。
- device：`cuda`。
- uv：使用默认下载源；命令只设置 `UV_CACHE_DIR` 和 `TMPDIR`，未修改 uv source / mirror / index。
- run_id：`20260602_tcn_mfc_prior_active_v1`
- run 目录：`runs/20260602_tcn_mfc_prior_active_v1`
- logs 目录：`logs/20260602_tcn_mfc_prior_active_v1`
- visualization：`outputs/eval/20260602_tcn_mfc_prior_active_v1_val_mfc_visual`

本轮新增或更新的关键文件：

- `configs/model/mfc_action_sensor_map.json`
- `configs/train/tcn_mfc_prior_active.json`
- `configs/train/tcn_mfc_prior_active_gated.json`
- `src/naura_tcn/training/prediction.py`
- `src/naura_tcn/training/losses.py`
- `src/naura_tcn/training/train_tcn.py`
- `src/naura_tcn/training/logging.py`
- `src/naura_tcn/evaluation/rollout.py`
- `src/naura_tcn/evaluation/visualization.py`
- `scripts/04_visualize_rollout.py`

## 3. 运行命令

正式训练：

```bash
UV_CACHE_DIR=/vepfs-mlp2/mlp-public/250259/lyh/uv-cache \
TMPDIR=/vepfs-mlp2/mlp-public/250259/lyh/uv-tmp \
uv run python scripts/02_train_tcn.py \
  --config configs/train/tcn_mfc_prior_active.json
```

MFC rollout 可视化：

```bash
UV_CACHE_DIR=/vepfs-mlp2/mlp-public/250259/lyh/uv-cache \
TMPDIR=/vepfs-mlp2/mlp-public/250259/lyh/uv-tmp \
uv run python scripts/04_visualize_rollout.py \
  --run-dir runs/20260602_tcn_mfc_prior_active_v1 \
  --split val \
  --segments val_segment_000001 \
  --max-steps 30000 \
  --sensor-ids 1,2,4,8,10,11,12,13,14,16,17,18,23,24,26,30,32,33,34,35,36,38,39,40 \
  --worst-count 12 \
  --output-dir outputs/eval/20260602_tcn_mfc_prior_active_v1_val_mfc_visual
```

## 4. 数据与采样

- cache：`cache/110ms_grid/v1`
- train segments：37
- val segments：3
- target sensors：前 148 个 sensor，排除 `sensor 19/20/21`。
- window：128 steps，约 14.08 秒。
- sampling_mode：`sequential`
- APC stride：1
- livedata stride：64
- batch source 采样比例：APC 0.75，livedata 0.25
- source loss 权重：APC 1.0，livedata 0.1

## 5. 模型与 loss

模型：causal gated TCN。

关键参数：

| 参数 | 值 |
|---|---:|
| target_dim | 148 |
| channels | 96 |
| kernel_size | 3 |
| dilations | 1,2,4,8,16,32 |
| dropout | 0.1 |
| batch_size | 1024 |
| validation_batch_size | 1024 |
| max_steps | 2000 |
| learning_rate | 0.001 |
| weight_decay | 0.0001 |
| AMP | true |

MFC action prior：

- 映射来自 `configs/model/mfc_action_sensor_map.json`。
- 对 `sensor1-18` 和 `sensor23-40` 中的 mapped MFC 通道，预测形式为：

```text
pred = action_state[action_id] + residual_scale * tanh(model_logits)
```

- `residual_scale=0.35`
- `clamp_min=0.0`
- `clamp_max=1.25`

active-balanced loss：

- MFC active 定义：`target > 0.005` 或 mapped `action_state > 0.005`。
- active / inactive 分开计算 MAE，避免 zero 状态支配稀疏通道。
- active_weight：0.7
- inactive_weight：0.3
- underprediction_weight：0.25
- 连续 sensor 仍按单通道 MAE 聚合。
- binary sensor 使用 BCE。
- MFC pair consistency 权重 0.05。

## 6. 训练结果

验证：

| step | val_loss | val_mae | val_bce | val_pair | val_mfc_active | val_mfc_amp_ratio | val_mfc_rel_ok |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 250 | 0.053377 | - | - | - | - | 0.4395 | 0.1821 |
| 500 | 0.030695 | - | - | - | - | 0.8130 | 0.4187 |
| 750 | 0.031152 | - | - | - | - | 0.7622 | 0.3809 |
| 1000 | 0.026725 | - | - | - | - | 0.7763 | 0.3812 |
| 1250 | 0.021860 | - | - | - | - | 0.8611 | 0.4695 |
| 1500 | 0.013342 | - | - | - | - | 0.7195 | 0.5661 |
| 1750 | 0.017500 | - | - | - | - | 0.6819 | 0.5574 |
| 2000 | 0.009110 | 0.008155 | 0.000819 | 0.002725 | 0.002961 | 0.4976 | 0.4063 |

best checkpoint：step 2000，`best_val_loss=0.00910980289336294`。

loss 日志：

- `logs/20260602_tcn_mfc_prior_active_v1/loss.csv`
- `logs/20260602_tcn_mfc_prior_active_v1/loss.jsonl`
- `logs/20260602_tcn_mfc_prior_active_v1/run_summary.jsonl`

## 7. 自回归 rollout

评估规则：每个 segment 只 warmup 一次，之后在 segment 内连续自回归预测；正确点定义为 `pred` 和 `true` 都小于 `0.005`，或 `abs(pred - true) / abs(true) < 0.2`。

- split：val
- segment：`cache/110ms_grid/v1/val/val_segment_000001.npz`
- segments：1
- warmup_steps：128
- rollout_steps：30000
- evaluated_points：4,350,000
- excluded_sensor_ids：`19,20,21`
- rollout_accuracy：0.904003
- segment_accuracy_mean：0.904003
- source_accuracy：livedata `0.887401`，APC `0.911910`

与当前 baseline `20260602_tcn_a100_batch1024_v1` 对比：

| run | best val_loss | rollout_accuracy | livedata acc | APC acc |
|---|---:|---:|---:|---:|
| baseline batch1024 | 0.022398 | 0.906476 | 0.932559 | 0.894054 |
| MFC prior + active loss | 0.009110 | 0.904003 | 0.887401 | 0.911910 |

结论：MFC prior + active-balanced loss 明显降低 validation loss，并提高 APC 区间 accuracy，但整体 rollout accuracy 没有超过 baseline，主要被 livedata 稳态区间和少数 MFC idle/false-positive 问题拖低。

## 8. MFC 分通道结果

可视化产物：

- `outputs/eval/20260602_tcn_mfc_prior_active_v1_val_mfc_visual/summary.json`
- `outputs/eval/20260602_tcn_mfc_prior_active_v1_val_mfc_visual/report.md`

validation segment 上 mapped MFC 的关键结果：

| action_id | sensor_ids | accuracy | mae |
|---:|---|---|---|
| 8 | 10,32 | 1.0000, 1.0000 | 0.002088, 0.002088 |
| 12 | 11,33 | 1.0000, 1.0000 | 0.000000, 0.000000 |
| 16 | 12,34 | 1.0000, 1.0000 | 0.000000, 0.000000 |
| 20 | 13,35 | 0.9509, 1.0000 | 0.001338, 0.000000 |
| 24 | 14,36 | 0.0000, 0.0000 | 0.006501, 0.006501 |
| 28 | 15,37 | 0.9997, 0.9997 | 0.000099, 0.000158 |
| 32 | 16,38 | 0.9906, 0.9906 | 0.001967, 0.002460 |
| 36 | 17,39 | 0.4881, 0.5600 | 0.010755, 0.006851 |
| 41 | 18,40 | 1.0000, 1.0000 | 0.000000, 0.000000 |
| 46 | 1,23 | 0.9999, 0.9999 | 0.000001, 0.000007 |
| 51 | 2,24 | 0.9996, 0.9996 | 0.000160, 0.000441 |
| 55 | 3,25 | 1.0000, 1.0000 | 0.001450, 0.001450 |
| 59 | 4,26 | 0.8287, 0.9985 | 0.010980, 0.003121 |
| 63 | 5,27 | 0.9997, 0.5866 | 0.000163, 0.006684 |
| 67 | 6,28 | 0.9988, 0.9990 | 0.000869, 0.001253 |
| 71 | 7,29 | 0.9777, 0.9993 | 0.006005, 0.005267 |
| 75 | 8,30 | 0.9487, 0.9487 | 0.002233, 0.002878 |
| 79 | 9,31 | 0.9994, 0.9994 | 0.000414, 0.001010 |

关键观察：

- 大多数 mapped MFC 通道已经从 baseline 的“active 幅度接近 0”恢复到接近 action_state 的幅度。
- `action_id=24 -> sensor14/36` 在验证片段中 `action_state=0`，但 true 稳定在约 `0.0065`，高于 near-zero 阈值 `0.005`，因此全部被判错。这不是 active action 没捕捉到，而是 no-action idle offset 问题。
- `action_id=36 -> sensor17/39` 在验证片段中 true/action 都接近 0，但模型出现 false positive，说明 active-balanced loss 会让部分 idle 通道产生过预测风险。

## 9. Gated prior 变体

额外尝试了 `configs/train/tcn_mfc_prior_active_gated.json`：

- run_id：`20260602_tcn_mfc_prior_active_gated_v1`
- 改动：只在 mapped `action_state > 0.005` 时启用 MFC action prior，否则回退到普通 sigmoid 预测。
- 先通过 20 steps smoke test。
- 正式训练观察到 validation 明显差于 v1，已手动中止，不作为推荐模型。

中止前验证：

| step | val_loss | val_mfc_amp_ratio | val_mfc_rel_ok |
|---:|---:|---:|---:|
| 250 | 0.064779 | 0.2126 | 0.0043 |
| 500 | 0.053367 | 0.2810 | 0.0030 |
| 750 | 0.051502 | 0.2731 | 0.0030 |
| 1000 | 0.047612 | 0.2913 | 0.0034 |
| 1250 | 0.056095 | 0.2813 | 0.0017 |

结论：从零训练时，简单 gated prior 会削弱 MFC active 学习，不能解决 idle offset 和 false positive，暂不继续。

## 10. 结论与下一步

本轮改动验证了一个重要判断：MFC action prior 能显著恢复大多数 mapped MFC 的幅度，active-balanced loss 也能让模型不再被 zero 状态完全支配。但它还不是最终最佳模型，因为全局 rollout accuracy 没超过 baseline。

下一步优先级：

1. 保留 v1 的 ungated MFC action prior，不使用 v2 gated 方案作为主线。
2. 针对 no-action idle offset 加入通道级处理，例如由 train 统计估计 MFC idle offset，或引入基于上一时刻 sensor 的 state-hold residual prior。
3. 针对 false positive 通道增强 inactive 约束，而不是简单关闭 prior。
4. 在验证中固定报告 MFC active-only accuracy、idle accuracy、amp_ratio 和 per-channel worst list，避免总体 accuracy 掩盖稀疏通道问题。
