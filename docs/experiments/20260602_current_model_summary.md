# 20260602_current_model_summary - Current TCN model status

## 1. 当前推荐模型

当前推荐 checkpoint：

```text
runs/20260602_tcn_mfc_prior_active_extra_epoch_v1/checkpoints/best.pt
```

推荐原因：

- 从 `20260602_tcn_mfc_prior_active_v1/checkpoints/best.pt` 继续训练。
- MFC residual scale 从 `0.35` 降到 `0.15`，让 MFC 预测更贴近强 action baseline。
- 新标准下连续自回归 rollout accuracy 达到 `0.928074`。
- 全 MFC 平均 accuracy 达到 `0.992841`。

## 2. 当前评估标准

基础点级规则：

```text
pred < 0.005 and true < 0.005 => correct
abs(pred - true) / abs(true) < 0.2 => correct
```

mapped MFC no-action idle offset 例外：

```text
mapped action_state <= 0.005
pred <= 0.005
true <= 0.01
=> correct
```

该例外只对 mapped MFC sensor 生效。

## 3. 连续 rollout 结果

评估设置：

- split：`val`
- segment：`cache/110ms_grid/v1/val/val_segment_000001.npz`
- warmup_steps：128
- evaluated_steps：30000
- evaluated_points：4,350,000
- checkpoint：`best.pt`

| model/run | metric rule | rollout_accuracy | livedata acc | APC acc |
|---|---|---:|---:|---:|
| baseline batch1024 | original | 0.906476 | 0.932559 | 0.894054 |
| MFC prior v1 | original | 0.904003 | 0.887401 | 0.911910 |
| MFC extra epoch | original | 0.914274 | 0.894284 | 0.923795 |
| MFC extra epoch | MFC idle-offset enabled | 0.928074 | 0.908077 | 0.937598 |

## 4. 全 MFC 结果

新标准下全 MFC debug：

| metric | value |
|---|---:|
| MFC mean accuracy | 0.992841 |
| action baseline mean accuracy | 0.998902 |
| MFC idle mean accuracy | 0.994982 |
| MFC active mean accuracy | 0.974646 |
| active amp ratio mean | 0.980408 |

关键通道：

| sensor | action | model_acc | 说明 |
|---:|---:|---:|---|
| 14 | 24 | 1.0000 | no-action idle offset 已按新规则判正确 |
| 36 | 24 | 1.0000 | 同上 |
| 17 | 36 | 0.99997 | idle false positive 基本消除 |
| 39 | 36 | 0.9253 | 仍有少量 idle false positive |
| 4 | 59 | 0.9955 | active/idle 均稳定 |
| 27 | 63 | 0.9997 | active/idle 均稳定 |
| 8 | 75 | 0.9568 | active 幅度略低 |
| 30 | 75 | 0.9080 | 当前最弱 MFC 通道 |

## 5. 产物路径

训练：

- `runs/20260602_tcn_mfc_prior_active_extra_epoch_v1`
- `logs/20260602_tcn_mfc_prior_active_extra_epoch_v1`

新标准评估：

- `outputs/eval/20260602_tcn_mfc_prior_active_extra_epoch_v1_val_idle_offset_metric_rollout`
- `outputs/eval/20260602_tcn_mfc_prior_active_extra_epoch_v1_val_idle_offset_metric_mfc_debug`

相关记录：

- `docs/experiments/20260602_tcn_mfc_prior_active_extra_epoch_v1.md`
- `docs/experiments/20260602_tcn_mfc_prior_active_v1.md`
- `docs/experiments/20260602_mfc_sparse_signal_debug.md`

## 6. 下一步

优先级：

1. 继续优化 `sensor30/8` 的 active 幅度，重点检查 action 75 的 residual 是否偏低。
2. 继续压低 `sensor39` idle false positive。
3. validation 增加 MFC active 分层采样，避免 batch validation 与全段 rollout 指标错位。
4. 在后续正式评估中同时报告 original metric 和 MFC idle-offset metric，便于对比历史模型。
