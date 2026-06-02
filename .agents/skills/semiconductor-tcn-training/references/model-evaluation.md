# 模型评判标准

## 连续自回归 rollout

模型运行质量以 segment 内连续自回归检测为主。评估时不要只看 teacher-forcing 或单步预测结果。

评估流程：

1. 逐个 segment 独立评估，不在 segment 之间泄漏模型输入窗口、隐藏状态或预测结果。
2. 每个 segment 只在开头 warmup 一次，warmup 使用真实 sensor 值建立初始输入窗口。
3. warmup 结束后，在同一个 segment 内持续自回归预测直到 segment 结束。
4. 自回归阶段把上一步预测出的 target sensor 回灌到后续输入窗口；不要在中途重新使用真实 target sensor 做 teacher forcing。
5. `action_state`、`evt`、`sensor_source` 等已知网格特征继续使用 cache 中当前时间点的真实外生特征。
6. 如果一个 segment 同时包含 `apc` 和 `livedata` 区间，仍然作为一个连续 rollout 单元评估，但指标需要支持按 `sensor_source` 拆分统计。

`warmup_steps` 应来自评估配置。对 TCN，通常等于模型输入窗口长度；如果模型需要额外上下文，必须在评估记录中写清楚。

## 点级正确率

一个 evaluated point 定义为一个 grid timestamp 上的一个 target sensor 值。正式评估应在 target 的原始数值尺度上计算，若训练使用标准化或归一化，需要先 inverse transform。

点级判定：

```text
near_zero_correct = pred < 0.005 and true < 0.005
relative_correct = abs(pred - true) / abs(true) < 0.2
point_correct = near_zero_correct or relative_correct
```

实现细节：

- 先判断 `near_zero_correct`，通过则直接认为正确，避免近零值相对误差不稳定。
- 如果 `true` 为 0 或接近 0，但 `pred` 未同时小于 `0.005`，该点不应因为除法保护项被判为正确。
- 用户原始口径写作 `(pred - true) / true < 0.2`；实现时默认使用绝对相对误差，除非用户明确要求有符号误差。

## MFC no-action idle offset 例外

对 mapped MFC sensor，可以启用用户确认的 no-action idle offset 评估例外。该例外只用于评估是否正确，不改变训练 target 或 loss。

适用条件必须同时满足：

```text
mapped action_state <= 0.005
pred <= 0.005
true <= 0.01
```

满足时，该点可判为正确。这个规则用于处理 `action=0` 但 MFC sensor 存在很小稳定 idle offset 的情况，例如 `sensor14/36` 在验证片段中 true 约为 `0.0065`。

限制：

- 只对 `configs/model/mfc_action_sensor_map.json` 中的 mapped MFC sensor 生效。
- 不应用到普通连续 sensor 或 binary sensor。
- 每次正式评估必须记录该例外是否启用，以及 `true_max`、`action_threshold`、`pred_threshold`。

## 聚合指标

正式评估至少记录：

- `rollout_accuracy`：所有 evaluated points 中 `point_correct` 的比例。
- `segment_accuracy_mean`：各 segment accuracy 的简单平均。
- `evaluated_segments`：参与评估的 segment 数量。
- `evaluated_points`：参与点级判定的总点数。
- `warmup_steps`：每个 segment 开头使用真实值的步数。
- 按 `sensor_source` 拆分的 accuracy：至少区分 `apc` 与 `livedata`。
- 按 target sensor 拆分的 accuracy：用于定位不稳定传感器。

可以额外记录 MAE、RMSE、最大误差、发散时间等辅助指标，但这些不能替代连续自回归点级正确率。

## 实验记录要求

每次正式评估或训练后的验证记录都应写入 `docs/experiments/<run_id>.md`，并至少说明：

- 使用的 cache 和 split。
- 参与评估的 segment 范围。
- `warmup_steps` 和自回归方式。
- 是否全 segment 连续 rollout。
- 点级正确率公式和 `0.005` 近零规则。
- 总体 accuracy、segment 平均 accuracy、按 source/sensor 拆分 accuracy。
