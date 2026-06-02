# 20260602_mfc_sparse_signal_debug - MFC sparse signal debug

## 1. 目标

- 任务类型：debug / evaluation
- 本次目的：根据 `dataset/mfc-action-sensor对应表.xlsx` 核对 MFC action 与 sensor 的真实关系，并解释当前 best TCN 为什么大量稀疏 MFC 信号没有捕捉到或幅度明显偏低。
- 是否正式训练：否。

## 2. 输入与产物

- 对应表：`dataset/mfc-action-sensor对应表.xlsx`
- action 默认表：`dataset/action_default_0530.xlsx`
- cache：`cache/110ms_grid/v1/train`
- best checkpoint：`runs/20260602_tcn_a100_batch1024_v1/checkpoints/best.pt`
- MFC mapping debug：`outputs/eval/20260602_tcn_a100_batch1024_v1_train_rollout_visual/mfc_action_sensor_mapping_debug.json`
- sparse rollout debug：`outputs/eval/20260602_tcn_a100_batch1024_v1_train_rollout_visual/sparse_debug_summary.json`

## 3. MFC 对应表

对应表为 18 个 `action_id -> sensor_id` 映射。根据已确认的双路采集关系，`sensor1-18` 的每个 MFC 同时扩展到 `sensor23-40`。

示例：

| action_id | primary sensor | pair sensor |
|---:|---:|---:|
| 46 | 1 | 23 |
| 75 | 8 | 30 |
| 8 | 10 | 32 |
| 12 | 11 | 33 |

## 4. 关键核对结果

同时间点把 mapped `action_state` 直接当作 MFC sensor 的 baseline，训练集上大多数 MFC 的正确率接近 0.99，说明 action 与 sensor 的对应关系在 cache 中基本成立。

| action | sensor | label | action_as_pred_acc | action_corr | sensor_active_rate | active_true_mean | model_amp_ratio | model_active_rel_ok | model_pred_when_active |
|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 46 | 1 | primary | 0.9981 | 0.854 | 0.00572 | 0.9369 | 0.000 | 0.000 | 0.0001 |
| 59 | 4 | primary | 0.9951 | 0.942 | 0.03164 | 0.7063 | 0.001 | 0.000 | 0.0009 |
| 75 | 8 | primary | 0.9881 | 0.915 | 0.07691 | 0.4042 | 0.163 | 0.070 | 0.0821 |
| 8 | 10 | primary | 1.0000 | 0.841 | 0.00157 | 0.0661 | 0.000 | 0.000 | 0.0000 |
| 12 | 11 | primary | 0.9999 | 0.989 | 0.00394 | 0.5666 | 0.000 | 0.000 | 0.0000 |
| 32 | 16 | primary | 0.9960 | 0.935 | 0.03611 | 0.3860 | 0.000 | 0.000 | 0.0001 |
| 46 | 23 | pair | 0.9981 | 0.854 | 0.00572 | 0.9369 | 0.000 | 0.000 | 0.0000 |
| 59 | 26 | pair | 0.9951 | 0.942 | 0.03164 | 0.7063 | 0.001 | 0.000 | 0.0006 |
| 75 | 30 | pair | 0.9881 | 0.915 | 0.07691 | 0.4042 | 0.236 | 0.094 | 0.1192 |
| 8 | 32 | pair | 1.0000 | 0.841 | 0.00157 | 0.0661 | 0.000 | 0.000 | 0.0000 |
| 12 | 33 | pair | 0.9999 | 0.989 | 0.00394 | 0.5666 | 0.000 | 0.000 | 0.0000 |
| 32 | 38 | pair | 0.9960 | 0.935 | 0.03611 | 0.3860 | 0.000 | 0.000 | 0.0001 |


## 5. 根因判断

1. **不是 action 信息缺失。** `action_state` 与 MFC sensor 在 cache 中高度相关；很多通道直接使用 mapped action 作为预测就能达到接近 0.99 的点正确率。
2. **当前模型没有学到这个直接映射。** 在相同训练 segment 的连续 rollout 中，许多 MFC active 时 `pred_when_active_mean` 接近 0。例如 `sensor1/23` active true mean 接近 0.94，但模型 active 幅度比接近 0。
3. **主因是 loss 和采样目标被 zero 状态支配。** MFC active rate 很低，部分通道只有 0.1%-0.6%。当前 continuous MAE 是每个通道内部按所有时间点平均，预测 0 可以获得很低的整体 loss。
4. **`sparse_weight=2.0` 不够。** 代码里 MFC weight 和 sparse weight 是 `max()`，不是叠加；稀疏 MFC 实际没有获得足够强的 active 样本梯度。
5. **整体 rollout accuracy 会掩盖问题。** 大量 zero 点被判正确，稀疏 active miss 不会显著拉低总体 accuracy。
6. **部分通道还叠加自回归压低。** `sensor8/30` 在 teacher-forcing 下幅度好于 rollout，但 rollout 后仍明显不足，说明反馈预测值会进一步削弱后续输入状态。

## 6. 修正方案

优先级 1：加入 MFC action prior / residual head。

- 从 `mfc-action-sensor对应表.xlsx` 生成可提交配置，例如 `configs/model/mfc_action_sensor_map.json`。
- 在模型输出端为 `sensor1-18` 和 `sensor23-40` 加直接 action prior：mapped MFC sensor 的 baseline 来自当前 grid 的 `action_state[action_id]`。
- TCN 不再从零学习这些通道的绝对幅度，而是学习 residual/transient correction。
- 这样可以直接解决“action 已经给出幅度，但模型输出被压到 0”的问题。

优先级 2：改 loss 为 active-balanced / underprediction-aware。

- 对 MFC 和稀疏连续通道，不再只用全时段平均 MAE。
- 每个通道使用 `0.5 * active_mae + 0.5 * inactive_mae`，其中 active 可定义为 `target > 0.005` 或 mapped `action_state > 0.005`。
- active 区间额外加 underprediction penalty，例如 `relu(target - pred)` 权重大于 overprediction。
- 对非 MFC 稀疏通道也使用 capped inverse-frequency 权重，避免极稀疏通道被完全忽略。

优先级 3：改采样为 event/active-aware。

- 当前 sampler 只按 source 分 APC/livedata，没有按目标通道 active 状态采样。
- 新增 APC active candidate group：`source==APC` 且任一 mapped MFC target/action active，或者 mapped action evt 附近若干 step。
- batch 内混合：MFC active / APC background / livedata stable，而不是整 batch 只来自单一 source。
- 每个 MFC 通道轮流抽 active rows，避免高频 MFC 抢走低频 MFC 的梯度。

优先级 4：新增诊断指标。

- 训练和 rollout 日志中加入 `mfc_active_recall`、`mfc_active_amp_ratio`、`mfc_active_rel_ok`。
- 每次验证同时报告 mapped action baseline，确保模型至少超过或接近 action prior baseline。
- 总体 accuracy 继续保留，但不能作为稀疏 MFC 的唯一判断指标。

## 7. 下一步

建议下一步按优先级 1+2 同时改：先加入 MFC action prior/residual head，再改 active-balanced loss。这样可以最快验证稀疏 MFC 幅度是否恢复。
