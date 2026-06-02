# 20260602_tcn_baseline_v1 - Gated TCN baseline

## 1. 目标

- 任务类型：training + truncated autoregressive evaluation
- 本次目的：建立第一版可运行的 TCN baseline，验证 source-aware 采样、按通道 loss、MFC 重点权重和 segment 内连续自回归评估闭环。
- 是否正式训练：是，首轮 baseline。

## 2. 代码与环境

- git commit：`c8cb2c4`，当前工作区有未提交训练代码和 skill 更新。
- Python / torch：`Python 3.11.15`，`torch 2.4.1+cu121`。
- GPU：`NVIDIA A100-SXM4-80GB`。
- run_id：`20260602_tcn_baseline_v1`
- run 目录：`runs/20260602_tcn_baseline_v1`

## 3. 运行命令

```bash
UV_CACHE_DIR=/vepfs-mlp2/mlp-public/250259/lyh/uv-cache \
TMPDIR=/vepfs-mlp2/mlp-public/250259/lyh/uv-tmp \
uv run python scripts/02_train_tcn.py \
  --config configs/train/tcn_baseline.json \
  --run-id 20260602_tcn_baseline_v1 \
  --max-steps 500 \
  --validation-batches 5 \
  --rollout-max-steps 5000
```

## 4. 数据与采样

- cache：`cache/110ms_grid/v1`
- train segments：37
- val segments：3
- train APC candidates：1,608,451
- train livedata candidates：100,576
- val APC candidates：390,375
- val livedata candidates：27,309
- window：128 steps，约 14.08 秒。
- APC stride：1
- livedata stride：64
- batch source 采样比例：APC 0.75，livedata 0.25
- source loss 权重：APC 1.0，livedata 0.1

## 5. 模型与 loss

模型：causal gated TCN

关键参数：

| 参数 | 值 |
|---|---:|
| input_dim | 394 |
| target_dim | 148 |
| channels | 96 |
| kernel_size | 3 |
| dilations | 1,2,4,8,16,32 |
| dropout | 0.1 |
| batch_size | 64 |
| learning_rate | 0.001 |
| weight_decay | 0.0001 |
| max_steps | 500 |

激活与输出：

- TCN block 使用 `tanh * sigmoid` gated activation。
- readout 使用 `SiLU`。
- 输出 logits，连续 sensor 经 `sigmoid` 后使用 MAE，binary sensor 使用 `BCEWithLogitsLoss`。

loss：

- 连续 sensor：按单个 channel 分别计算 MAE 后聚合，避免稀疏通道被整体平均淹没。
- binary sensor：自动从 train cache 推断 50 个 0/1 通道并使用 BCE。
- MFC sensor：`1-18` 和 `23-40` 加权为 2.0。
- sparse sensor：非零率 `<0.05` 的通道加权为 2.0。
- MFC pair consistency：`sensor 1-18` 与 `sensor 23-40` 的预测一致性，权重 0.05。

## 6. 训练结果

| step | train_loss | train_mae | train_bce |
|---:|---:|---:|---:|
| 20 | 0.11333 | n/a | n/a |
| 240 | 0.02646 | 0.01519 | 0.01123 |
| 440 | 0.00797 | 0.00735 | 0.00061 |
| 500 | 0.03462 | 0.03442 | 0.00019 |

验证：

| step | val_loss | val_mae | val_bce | val_pair |
|---:|---:|---:|---:|---:|
| 250 | 0.03362 | 0.03050 | 0.00309 | 0.00050 |
| 500 | 0.05031 | 0.04640 | 0.00390 | 0.00017 |

best checkpoint：`runs/20260602_tcn_baseline_v1/checkpoints/best.pt`，来自 step 250。
last checkpoint：`runs/20260602_tcn_baseline_v1/checkpoints/last.pt`，来自 step 500。

## 7. 自回归 rollout

本次执行截断 rollout，用于确认闭环，不等同于三天完整 rollout。

- split：val
- segment：`cache/110ms_grid/v1/val/val_segment_000001.npz`
- warmup_steps：128
- rollout_steps：5000
- evaluated_points：740,000
- rollout_accuracy：0.897316
- segment_accuracy_mean：0.897316
- source_accuracy：livedata 0.897316，APC 未覆盖到

低准确率 sensor：

```text
14, 20, 21, 36, 41, 42, 50, 51, 52, 68, 90, 100, 101, 135, 142
```

中等准确率 sensor：

```text
67: 0.9334, 144: 0.9058
```

## 8. 观察

- 训练 loss 能快速下降，说明 one-step teacher-forcing 目标已经可学。
- step 500 的 val loss 高于 step 250，首轮训练可能已经开始对 sampled train window 过拟合或受 source/segment 抽样波动影响。
- 本次 rollout 只覆盖 livedata source，不能代表 APC 快速变化区间的自回归能力。
- 多个 sensor 在 rollout 中 accuracy 接近 0，需要单独检查这些通道的真实分布、是否稀疏、是否 binary 推断合理，以及是否需要更强 action/MFC 结构约束。

## 9. 下一步

- 增加 full validation rollout 入口，按 segment 分别覆盖 APC/livedata 区间。
- 对低准确率 sensor 做分布审计，确认是否因为近零规则、binary 推断或动作响应延迟导致。
- 继续训练时建议从 `best.pt` 或当前配置开始，增加 val rollout 中 APC 覆盖，并考虑 action-to-MFC residual head。
## 10. 后续修正

用户确认 `sensor 19/20/21` 原始通道有问题，后续训练和评估应排除这三个通道。当前记录中的首轮 baseline 是在修正前完成的，因此其 loss 和 rollout 指标仍包含这些通道。
