# 20260602_tcn_mfc_prior_active_extra_epoch_v1 - MFC prior extra epoch

## 1. 目标

- 任务类型：checkpoint fine-tuning + formal training + continuous autoregressive rollout + all-MFC debug。
- 本次目的：不是只修 `sensor14/36` 和 `sensor17/39`，而是把全部 mapped MFC 都按 `action_state -> MFC sensor` 的强先验进行 debug 和约束。
- 是否正式训练：是。

## 2. 关键判断

上一轮 `20260602_tcn_mfc_prior_active_v1` 的全 MFC debug 显示：多数 MFC 通道直接使用 mapped `action_state[action_id]` 作为预测已经很强，很多错误来自模型 residual 把 action baseline 拉坏。

因此本轮不再让 residual 有太大自由度，而是把 MFC 预测改成更接近：

```text
sensor_pred ~= action_state[action_id] + small_residual
```

这不是重新训练，而是从上一轮 best checkpoint 继续反向传播调参。

## 3. 代码与配置

新增或更新：

- `src/naura_tcn/training/train_tcn.py`：增加 `train.init_checkpoint`、`--init-checkpoint`、`--resume-optimizer`，支持从已有 checkpoint 初始化继续训练。
- `scripts/05_debug_mfc_action_prior.py`：新增全 MFC rollout debug，逐通道比较 `model prediction` 与 `action baseline`。
- `configs/train/tcn_mfc_prior_active_extra_epoch.json`：本轮 extra epoch 配置。

run：

- run_id：`20260602_tcn_mfc_prior_active_extra_epoch_v1`
- run 目录：`runs/20260602_tcn_mfc_prior_active_extra_epoch_v1`
- logs 目录：`logs/20260602_tcn_mfc_prior_active_extra_epoch_v1`
- init checkpoint：`runs/20260602_tcn_mfc_prior_active_v1/checkpoints/best.pt`

## 4. 运行命令

smoke test：

```bash
UV_CACHE_DIR=/vepfs-mlp2/mlp-public/250259/lyh/uv-cache \
TMPDIR=/vepfs-mlp2/mlp-public/250259/lyh/uv-tmp \
uv run python scripts/02_train_tcn.py \
  --config configs/train/tcn_mfc_prior_active_extra_epoch.json \
  --run-id 20260602_tcn_mfc_prior_active_extra_epoch_smoke \
  --max-steps 20 \
  --disable-rollout \
  --validation-batches 1
```

正式训练：

```bash
UV_CACHE_DIR=/vepfs-mlp2/mlp-public/250259/lyh/uv-cache \
TMPDIR=/vepfs-mlp2/mlp-public/250259/lyh/uv-tmp \
uv run python scripts/02_train_tcn.py \
  --config configs/train/tcn_mfc_prior_active_extra_epoch.json
```

全 MFC debug：

```bash
UV_CACHE_DIR=/vepfs-mlp2/mlp-public/250259/lyh/uv-cache \
TMPDIR=/vepfs-mlp2/mlp-public/250259/lyh/uv-tmp \
uv run python scripts/05_debug_mfc_action_prior.py \
  --run-dir runs/20260602_tcn_mfc_prior_active_extra_epoch_v1 \
  --checkpoint best.pt \
  --split val \
  --segments val_segment_000001 \
  --max-steps 30000 \
  --output-dir outputs/eval/20260602_tcn_mfc_prior_active_extra_epoch_v1_val_mfc_action_debug_best
```

uv 仍使用默认下载源；命令只设置 `UV_CACHE_DIR` 和 `TMPDIR`。

## 5. 数据与参数

数据与采样沿用上一轮：

- cache：`cache/110ms_grid/v1`
- train segments：37
- val segments：3
- target sensors：前 148 个 sensor，排除 `sensor 19/20/21`。
- window：128 steps，约 14.08 秒。
- APC stride：1
- livedata stride：64
- batch source 采样比例：APC 0.75，livedata 0.25
- source loss 权重：APC 1.0，livedata 0.1

本轮相对 v1 的关键变化：

| 参数 | v1 | extra epoch |
|---|---:|---:|
| init checkpoint | none | `v1/checkpoints/best.pt` |
| learning_rate | 0.001 | 0.0003 |
| mfc residual_scale | 0.35 | 0.15 |
| mfc_weight | 2.0 | 3.0 |
| active_weight | 0.7 | 0.6 |
| inactive_weight | 0.3 | 0.4 |
| max_steps | 2000 | 2000 |

说明：当前训练循环按 `max_steps` 控制，没有严格 epoch 边界。train cache 有约 `1,608,451` 个 APC candidates，batch size 1024，APC batch ratio 0.75，因此 2000 step 近似覆盖一轮 APC 主数据，可视为 extra epoch / extra pass。

## 6. 训练结果

验证 batch 指标：

| step | val_loss | val_mfc_rel_ok | val_mfc_amp_ratio | val_mfc_active | val_mfc_inactive |
|---:|---:|---:|---:|---:|---:|
| 250 | 0.008556 | 0.920244 | 0.988414 | 0.007220 | 0.000360 |
| 500 | 0.005830 | 0.222323 | 0.247571 | 0.001094 | 0.000512 |
| 750 | 0.007254 | 0.467985 | 0.497307 | 0.003537 | 0.000463 |
| 1000 | 0.008711 | 0.702380 | 0.748336 | 0.007201 | 0.000473 |
| 1250 | 0.006713 | 0.448267 | 0.492506 | 0.004449 | 0.000393 |
| 1500 | 0.006646 | 0.468280 | 0.497972 | 0.004096 | 0.000443 |
| 1750 | 0.007632 | 0.718375 | 0.746121 | 0.005226 | 0.000477 |
| 2000 | 0.007430 | 0.917696 | 1.002027 | 0.007267 | 0.000528 |

`best.pt` 按 `val_loss` 选在 step 500，`last.pt` 是 step 2000。batch-level MFC 指标波动很大，说明当前 validation sampler 没有按 MFC active 分层，不能只靠 4 个 validation batch 的 `val_mfc_rel_ok` 选模型。

## 7. 自回归 rollout

训练脚本自动使用 `best.pt` 做连续自回归 rollout：

- split：val
- segment：`cache/110ms_grid/v1/val/val_segment_000001.npz`
- warmup_steps：128
- evaluated_steps：30000
- evaluated_points：4,350,000
- rollout_accuracy：0.914274
- source_accuracy：livedata `0.894284`，APC `0.923795`

与之前结果对比：

| run | rollout_accuracy | livedata acc | APC acc |
|---|---:|---:|---:|
| baseline batch1024 | 0.906476 | 0.932559 | 0.894054 |
| MFC prior v1 | 0.904003 | 0.887401 | 0.911910 |
| MFC prior extra epoch | 0.914274 | 0.894284 | 0.923795 |

结论：本轮 extra epoch 明显提高整体 rollout 和 APC 区间表现，但 livedata 仍低于原 baseline。

## 8. 全 MFC debug

产物：

- `outputs/eval/20260602_tcn_mfc_prior_active_v1_val_mfc_action_debug`
- `outputs/eval/20260602_tcn_mfc_prior_active_extra_epoch_v1_val_mfc_action_debug_best`
- `outputs/eval/20260602_tcn_mfc_prior_active_extra_epoch_v1_val_mfc_action_debug_last`

全 MFC 汇总：

| checkpoint | MFC mean acc | MFC mean acc excl. 14/36 | idle mean acc | active mean acc | active amp ratio mean |
|---|---:|---:|---:|---:|---:|
| old v1 best | 0.896198 | 0.948916 | 0.951146 | 0.846122 | 0.899813 |
| extra best | 0.937257 | 0.992390 | 0.994896 | 0.867762 | 0.879355 |
| extra last | 0.906846 | 0.960190 | 0.956942 | 0.883716 | 0.894639 |

关键通道对比：

| sensor | action | old acc | extra best acc | 说明 |
|---:|---:|---:|---:|---|
| 14 | 24 | 0.0000 | 0.0000 | action=0 但 true 约 0.0065，action prior 本身无法解释 |
| 36 | 24 | 0.0000 | 0.0000 | 同上 |
| 17 | 36 | 0.4881 | 0.99997 | idle false positive 基本修复 |
| 39 | 36 | 0.5600 | 0.9253 | idle false positive 明显降低 |
| 4 | 59 | 0.8287 | 0.9955 | active/idle 都明显改善 |
| 27 | 63 | 0.5866 | 0.9997 | idle false positive 基本修复 |
| 8 | 75 | 0.9487 | 0.9567 | 小幅改善 |
| 30 | 75 | 0.9487 | 0.9080 | 略有下降，仍需关注 |

## 9. 结论

1. 多训练确实会继续反向传播调参，但必须让 loss 和 prior 给 MFC residual 正确梯度。只增加 step 不一定解决问题。
2. 本轮从 action baseline 出发，把 residual_scale 从 0.35 降到 0.15，并提高 MFC/idle 约束后，全 MFC 表现明显改善。
3. `extra_best` 是当前推荐 checkpoint。`extra_last` 出现更多 idle false positive，不建议作为主模型。
4. 剩余最明确的问题是 `action_id=24 -> sensor14/36`：在验证片段中 action 为 0，但 true 稳定约 0.0065，模型和 action baseline 都无法解释。这不是普通 MFC active 捕捉问题，而是通道级 no-action offset / idle baseline 问题。

## 10. 下一步

优先级：

1. 为 mapped MFC 增加通道级 idle offset / state-hold prior，尤其处理 `sensor14/36` 这类 action=0 但 sensor 稳定高于 0.005 的情况。
2. validation 增加 MFC-active 分层 batch 或固定全段 MFC rollout 选点，避免 `val_loss` 与 MFC 质量错位。
3. 对 `sensor8/30` 这类 active 幅度略低或下降的通道做 per-channel residual debug，判断是否需要通道级 residual_scale。

## 11. No-action idle offset 复评

用户确认：对于 mapped MFC sensor，如果没有 action，但真实值只是很小的 idle offset，可以修改判断标准并判为正确。

本次只改变评估口径，不重新训练模型。当前推荐模型仍为：

```text
runs/20260602_tcn_mfc_prior_active_extra_epoch_v1/checkpoints/best.pt
```

启用规则：

```text
mapped action_state <= 0.005
pred <= 0.005
true <= 0.01
=> correct
```

该规则只对 mapped MFC sensor 生效，不放宽普通 sensor。

复评命令：

```bash
UV_CACHE_DIR=/vepfs-mlp2/mlp-public/250259/lyh/uv-cache \
TMPDIR=/vepfs-mlp2/mlp-public/250259/lyh/uv-tmp \
uv run python scripts/04_visualize_rollout.py \
  --run-dir runs/20260602_tcn_mfc_prior_active_extra_epoch_v1 \
  --checkpoint best.pt \
  --split val \
  --segments val_segment_000001 \
  --max-steps 30000 \
  --sensor-ids 14,36,17,39,4,27,8,30 \
  --worst-count 12 \
  --output-dir outputs/eval/20260602_tcn_mfc_prior_active_extra_epoch_v1_val_idle_offset_metric_rollout
```

```bash
UV_CACHE_DIR=/vepfs-mlp2/mlp-public/250259/lyh/uv-cache \
TMPDIR=/vepfs-mlp2/mlp-public/250259/lyh/uv-tmp \
uv run python scripts/05_debug_mfc_action_prior.py \
  --run-dir runs/20260602_tcn_mfc_prior_active_extra_epoch_v1 \
  --checkpoint best.pt \
  --split val \
  --segments val_segment_000001 \
  --max-steps 30000 \
  --output-dir outputs/eval/20260602_tcn_mfc_prior_active_extra_epoch_v1_val_idle_offset_metric_mfc_debug
```

复评产物：

- `outputs/eval/20260602_tcn_mfc_prior_active_extra_epoch_v1_val_idle_offset_metric_rollout/summary.json`
- `outputs/eval/20260602_tcn_mfc_prior_active_extra_epoch_v1_val_idle_offset_metric_rollout/report.md`
- `outputs/eval/20260602_tcn_mfc_prior_active_extra_epoch_v1_val_idle_offset_metric_mfc_debug/summary.json`
- `outputs/eval/20260602_tcn_mfc_prior_active_extra_epoch_v1_val_idle_offset_metric_mfc_debug/report.md`

新标准下连续 rollout：

| metric | value |
|---|---:|
| rollout_accuracy | 0.928074 |
| livedata_accuracy | 0.908077 |
| APC_accuracy | 0.937598 |
| evaluated_points | 4,350,000 |
| evaluated_steps | 30,000 |
| warmup_steps | 128 |

新标准下全 MFC debug：

| metric | value |
|---|---:|
| MFC mean accuracy | 0.992841 |
| action baseline mean accuracy | 0.998902 |
| MFC idle mean accuracy | 0.994982 |
| MFC active mean accuracy | 0.974646 |
| active amp ratio mean | 0.980408 |

关键通道：

| sensor | action | model_acc | idle_acc | active_acc | idle_offset_count | 说明 |
|---:|---:|---:|---:|---:|---:|---|
| 14 | 24 | 1.0000 | 1.0000 | n/a | 30000 | no-action idle offset 已按新规则判正确 |
| 36 | 24 | 1.0000 | 1.0000 | n/a | 30000 | 同上 |
| 17 | 36 | 0.99997 | 0.99997 | n/a | 29999 | idle false positive 基本消除 |
| 39 | 36 | 0.9253 | 0.9253 | n/a | 27759 | 仍有少量 idle false positive |
| 4 | 59 | 0.9955 | 0.99945 | 0.98057 | 23707 | active/idle 均稳定 |
| 27 | 63 | 0.9997 | 0.99987 | 0.98020 | 29794 | active/idle 均稳定 |
| 8 | 75 | 0.9568 | 0.99918 | 0.87758 | 19528 | active 幅度略低 |
| 30 | 75 | 0.9080 | 0.92417 | 0.87787 | 18062 | 当前最弱 MFC 通道 |

当前结论：

- 新评估标准符合用户对 no-action idle offset 的要求，`sensor14/36` 不再被错误视为模型失败。
- 当前推荐模型仍是 `extra_epoch_v1/checkpoints/best.pt`。
- 当前主要 MFC 剩余问题从 `sensor14/36` 转移为 `sensor30/8` 的 active 幅度略低，以及 `sensor39` 少量 idle false positive。
- 对比旧标准，整体 rollout 从 `0.914274` 提升到 `0.928074`，这部分提升来自 mapped MFC idle-offset 评估规则，而不是重新训练。
