# 20260602_mfc_strategy_and_non_mfc_optimization - MFC strategy and next sensor optimization

## 1. Current Recommendation

Current recommended checkpoint:

```text
runs/20260602_tcn_mfc_prior_active_extra_epoch_v1/checkpoints/best.pt
```

The current MFC strategy should be kept as the default direction:

```text
MFC sensor prediction ~= mapped action_state + small residual
```

Implementation:

- `configs/model/mfc_action_sensor_map.json` maps 18 MFC actions to 36 MFC sensors.
- `mfc_action_prior.enabled = true`.
- `residual_scale = 0.15`.
- MFC prediction is clamped to `[0.0, 1.25]`.
- MFC active-balanced loss is enabled.
- MFC no-action idle-offset metric is enabled only for mapped MFC sensors.

The MFC part is now good enough to serve as the stable baseline. The next major improvements should focus on non-MFC sensors and long autoregressive stability.

## 2. Current MFC Configuration

Model output rule for mapped MFC sensors:

```text
pred = action_state[action_id] + tanh(logit) * 0.15
pred = clamp(pred, 0.0, 1.25)
```

MFC loss settings:

```text
mfc_weight: 3.0
active_threshold: 0.005
active_weight: 0.6
inactive_weight: 0.4
underprediction_weight: 0.25
```

MFC active definition:

```text
target_mfc > 0.005 or mapped action_state > 0.005
```

MFC evaluation exception:

```text
mapped action_state <= 0.005
pred <= 0.005
true <= 0.01
=> correct
```

This exception is evaluation-only. It does not change the training target or loss.

## 3. Current Results

Single important validation segment with both livedata and APC:

```text
outputs/eval/20260602_tcn_mfc_prior_active_extra_epoch_v1_val_idle_offset_metric_rollout
```

| metric | value |
|---|---:|
| rollout_accuracy | 0.928074 |
| livedata_accuracy | 0.908077 |
| APC_accuracy | 0.937598 |
| evaluated_steps | 30000 |
| evaluated_points | 4,350,000 |

Validation visualization over all three validation segments:

```text
outputs/eval/20260602_current_model_val_rollout_visual
```

| metric | value |
|---|---:|
| segments | 3 |
| rollout_accuracy | 0.947137 |
| livedata_accuracy | 0.951901 |
| APC_accuracy | 0.937598 |
| evaluated_points | 8,846,305 |

MFC debug under the current metric:

| metric | value |
|---|---:|
| MFC mean accuracy | 0.992841 |
| action baseline mean accuracy | 0.998902 |
| MFC idle mean accuracy | 0.994982 |
| MFC active mean accuracy | 0.974646 |
| active amp ratio mean | 0.980408 |

Worst remaining MFC channels are no longer severe compared with non-MFC channels:

| sensor | type | val aggregate acc | note |
|---:|---|---:|---|
| 30 | MFC | 0.954777 | action 75, active amplitude still slightly weak |
| 39 | MFC | 0.963268 | action 36, small idle false positive remains |
| 8 | MFC | 0.978757 | action 75, paired with sensor30 |
| 29 | MFC | 0.989772 | action 71 |

## 4. Weak Non-MFC Sensors

The current non-MFC weak channels are concentrated in several groups. Values below are aggregated over the three validation visualization segments.

### 4.1 Severe Continuous Channels

| sensor | kind | acc | mae | nonzero_rate | mean | std | note |
|---:|---|---:|---:|---:|---:|---:|---|
| 42 | continuous | 0.010310 | 0.016346 | 0.9976 | 0.0379 | 0.0395 | almost always nonzero; very poor relative accuracy |
| 41 | continuous | 0.052320 | 0.089739 | 0.9972 | 0.0908 | 0.1760 | large dynamic range; poor tracking |
| 51 | continuous | 0.113655 | 0.150338 | 0.9977 | 0.2650 | 0.2742 | paired behavior with sensor50 likely |
| 50 | continuous | 0.113983 | 0.156987 | 0.9977 | 0.2650 | 0.2742 | paired behavior with sensor51 likely |
| 52 | continuous | 0.758527 | 0.025867 | 1.0000 | 0.1510 | 0.0238 | biased amplitude or lag |
| 53 | continuous | 0.764461 | 0.010151 | 0.9988 | 0.0312 | 0.0086 | low magnitude but stable nonzero |

These are not sparse MFC-style channels. They are mostly always-on continuous sensors. The problem is likely amplitude/lag/state tracking rather than missing sparse activations.

### 4.2 Low-Magnitude Stable Channels

| sensor | kind | acc | mae | nonzero_rate | mean | std | note |
|---:|---|---:|---:|---:|---:|---:|---|
| 144 | continuous | 0.460424 | 0.003367 | 1.0000 | 0.0142 | 0.0024 | low MAE but relative metric is harsh |
| 133 | continuous | 0.523562 | 0.005247 | 0.4764 | 0.0053 | 0.0047 | near threshold; metric-sensitive |
| 130 | continuous | 0.760052 | 0.001010 | 1.0000 | 0.0079 | 0.0000 | almost constant small value |
| 145 | continuous | 0.851415 | 0.012984 | 1.0000 | 0.0942 | 0.0033 | small variance; likely bias issue |

For these sensors, accuracy can look poor even when absolute MAE is small. They need separate analysis before changing loss or evaluation rules.

### 4.3 Binary Channels

| sensor | kind | acc | mae | nonzero_rate | note |
|---:|---|---:|---:|---:|---|
| 99 | binary | 0.835401 | 0.160987 | 0.0022 | highly imbalanced rare positive |
| 121 | binary | 0.835401 | 0.164786 | 0.9976 | mostly positive; likely inverse/transition issue |
| 124 | binary | 0.837647 | 0.001597 | 0.0000 | target always zero in sampled val but metric still imperfect |
| 101 | binary | 0.894852 | 0.104695 | 0.7329 | mixed state; needs transition accuracy check |
| 100 | binary | 0.895638 | 0.104722 | 0.2668 | paired/complement behavior possible |

Binary sensors should not be optimized with continuous MAE. They already use BCE, but the current BCE does not explicitly handle class imbalance, transition timing, or paired binary logic.

### 4.4 Long Livedata-Only Drift

The sampled train visualization shows one weak long segment:

```text
outputs/eval/20260602_current_model_train_rollout_visual/train_segment_000037_worst.png
```

| segment | source | rollout acc |
|---|---|---:|
| train_segment_000037 | livedata-only | 0.739080 |

This points to autoregressive drift in long livedata-only intervals. It is a model-running problem, not just a one-step validation loss problem.

## 5. Optimization Direction

### 5.1 Keep MFC As Prior-Based Prediction

Do not move MFC back to free-form sigmoid prediction. The current action-prior design is aligned with the data relationship:

```text
MFC target follows mapped action_state, residual only corrects small mismatch.
```

Future MFC changes should be narrow:

- Per-channel residual scale for `sensor8/30` if action 75 remains under-amplified.
- Continue reporting MFC active accuracy and active amp ratio.
- Keep no-action idle-offset exception evaluation-only unless a real idle baseline prior is explicitly added later.

### 5.2 Build Non-MFC Sensor Diagnostics First

Before changing the model, add a debug pass for all non-MFC weak sensors:

1. Per-sensor rollout plots for the worst non-MFC channels.
2. Source split metrics: livedata vs APC for each weak sensor.
3. Target distribution: nonzero rate, mean, std, min/max.
4. Lag analysis against `action_state` and `evt`.
5. Correlation/pair discovery between sensors, especially around `41-53`, `91/92`, `99-101`, `121/124`, `130/133/144/145`.

The goal is to decide whether each weak sensor is action-driven, state-hold driven, binary transition driven, or mostly metric-sensitive.

### 5.3 Generalize Pair/Group Consistency Beyond MFC

Current pair consistency only constrains MFC pairs:

```text
sensor 1-18 <-> sensor 23-40
```

Several weak non-MFC sensors appear paired or grouped:

```text
50/51
44/45
91/92
99/100/101
121/124
```

Next step: infer high-correlation or complement pairs from train cache, then add optional group consistency losses only for verified relationships.

### 5.4 Add Class-Imbalance-Aware Binary Loss

For binary sensors, add per-channel `pos_weight` or focal BCE:

```text
binary_loss = BCEWithLogitsLoss(pos_weight=per_channel_pos_weight)
```

Priority sensors:

```text
99, 100, 101, 121, 124
```

Also add transition-focused metrics:

- stable-state accuracy
- rising-edge accuracy
- falling-edge accuracy
- transition delay in steps

This is important because a binary sensor can have decent average BCE but still switch late or early in autoregressive rollout.

### 5.5 Add Continuous Sensor Active/Band-Balanced Loss

For non-MFC continuous sensors, generalize the MFC active-balanced idea, but do not use action mapping directly unless verified.

Possible rule:

```text
low band: true <= 0.005 or channel-specific idle threshold
mid/high band: true > threshold
loss = weighted low-band MAE + weighted active-band MAE
```

For severe channels such as `41/42/50/51`, use per-channel MAE instead of allowing their loss to be diluted by easy channels.

### 5.6 Add Short Autoregressive Training Loss

Current training is one-step teacher-forced window prediction, while final use is continuous autoregressive rollout. This mismatch is visible in long livedata-only segments.

Add a small rollout training branch:

```text
sample window
warm model state
roll forward K steps using predicted sensors
compute sensor loss over K rollout targets
```

Start conservatively:

```text
K = 8 or 16
apply to selected long livedata segments and weak-sensor batches
keep normal one-step loss as the main loss
```

This should directly reduce drift without making the normal APC learning unstable.

### 5.7 Use Rollout-Based Checkpoint Selection

Current `best.pt` is selected by small-batch validation loss. This is not fully aligned with the final objective.

Next formal training should save and rank checkpoints by:

1. fixed validation rollout accuracy on `val_segment_000001`;
2. MFC active accuracy and amp ratio;
3. worst non-MFC sensor group score;
4. batch validation loss only as a secondary signal.

This avoids selecting a checkpoint that has low random validation loss but worse long-horizon behavior.

## 6. Proposed Next Implementation Order

1. Add `scripts/06_debug_non_mfc_sensors.py` to produce per-sensor source split, target stats, binary transition stats, and worst-channel plots.
2. Add per-channel binary `pos_weight` or focal BCE for weak binary sensors.
3. Add non-MFC continuous group weights for `41/42/50/51/52/53/67/68/130/133/144/145`.
4. Add inferred pair/group consistency for verified non-MFC pairs.
5. Add short rollout loss for long livedata-only segments.
6. Change checkpoint selection to include fixed continuous autoregressive rollout metrics.

## 7. Current Artifacts

MFC summary:

- `docs/experiments/20260602_current_model_summary.md`
- `docs/experiments/20260602_tcn_mfc_prior_active_extra_epoch_v1.md`

Current visualization:

- `docs/experiments/20260602_current_model_rollout_visual.md`
- `outputs/eval/20260602_current_model_val_rollout_visual`
- `outputs/eval/20260602_current_model_train_rollout_visual`

Current weak-channel basis:

- `outputs/eval/20260602_tcn_mfc_prior_active_extra_epoch_v1_val_idle_offset_metric_rollout/summary.json`
- `outputs/eval/20260602_current_model_val_rollout_visual/summary.json`
