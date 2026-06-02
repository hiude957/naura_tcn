# 20260602_current_model_rollout_visual - Rollout visualization

## 1. Objective

Use the current recommended checkpoint to generate continuous autoregressive rollout plots for validation and training segments.

Checkpoint:

```text
runs/20260602_tcn_mfc_prior_active_extra_epoch_v1/checkpoints/best.pt
```

Evaluation rule:

- One warmup per segment.
- Continuous autoregressive rollout after warmup.
- MFC no-action idle-offset metric enabled.
- Excluded sensor ids: `19,20,21`.

Selected plot sensor ids:

```text
8,30,14,36,17,39,4,27,1,23,2,24,16,38
```

These include currently important MFC channels, paired MFC sensors, and channels used in previous sparse-signal debug.

## 2. Commands

Validation:

```bash
env UV_CACHE_DIR=/vepfs-mlp2/mlp-public/250259/lyh/uv-cache \
  TMPDIR=/vepfs-mlp2/mlp-public/250259/lyh/uv-tmp \
  uv run python scripts/04_visualize_rollout.py \
  --run-dir runs/20260602_tcn_mfc_prior_active_extra_epoch_v1 \
  --checkpoint best.pt \
  --split val \
  --segments val_segment_000001 val_segment_000002 val_segment_000003 \
  --max-steps 30000 \
  --sensor-ids 8,30,14,36,17,39,4,27,1,23,2,24,16,38 \
  --worst-count 12 \
  --max-plot-points 6000 \
  --output-dir outputs/eval/20260602_current_model_val_rollout_visual
```

Train:

```bash
env UV_CACHE_DIR=/vepfs-mlp2/mlp-public/250259/lyh/uv-cache \
  TMPDIR=/vepfs-mlp2/mlp-public/250259/lyh/uv-tmp \
  uv run python scripts/04_visualize_rollout.py \
  --run-dir runs/20260602_tcn_mfc_prior_active_extra_epoch_v1 \
  --checkpoint best.pt \
  --split train \
  --segments train_segment_000001 train_segment_000018 train_segment_000037 \
  --max-steps 30000 \
  --sensor-ids 8,30,14,36,17,39,4,27,1,23,2,24,16,38 \
  --worst-count 12 \
  --max-plot-points 6000 \
  --output-dir outputs/eval/20260602_current_model_train_rollout_visual
```

## 3. Validation Results

Output:

```text
outputs/eval/20260602_current_model_val_rollout_visual
```

| segment | steps | live steps | apc steps | rollout acc | live acc | apc acc |
|---|---:|---:|---:|---:|---:|---:|
| val_segment_000001 | 30000 | 9678 | 20322 | 0.928074 | 0.908077 | 0.937598 |
| val_segment_000002 | 1009 | 1009 | 0 | 0.966631 | 0.966631 | n/a |
| val_segment_000003 | 30000 | 30000 | 0 | 0.965544 | 0.965544 | n/a |

Aggregate:

| metric | value |
|---|---:|
| segments | 3 |
| evaluated_points | 8846305 |
| rollout_accuracy | 0.947137 |
| livedata_accuracy | 0.951901 |
| apc_accuracy | 0.937598 |

Generated plots:

- `val_segment_000001_selected.png`
- `val_segment_000001_worst.png`
- `val_segment_000002_selected.png`
- `val_segment_000002_worst.png`
- `val_segment_000003_selected.png`
- `val_segment_000003_worst.png`

## 4. Train Results

Output:

```text
outputs/eval/20260602_current_model_train_rollout_visual
```

| segment | steps | live steps | apc steps | rollout acc | live acc | apc acc |
|---|---:|---:|---:|---:|---:|---:|
| train_segment_000001 | 30000 | 21908 | 8092 | 0.918533 | 0.922726 | 0.907180 |
| train_segment_000018 | 14484 | 11660 | 2824 | 0.871025 | 0.869226 | 0.878453 |
| train_segment_000037 | 30000 | 30000 | 0 | 0.739080 | 0.739080 | n/a |

Aggregate:

| metric | value |
|---|---:|
| segments | 3 |
| evaluated_points | 10800180 |
| rollout_accuracy | 0.837016 |
| livedata_accuracy | 0.826244 |
| apc_accuracy | 0.899749 |

Generated plots:

- `train_segment_000001_selected.png`
- `train_segment_000001_worst.png`
- `train_segment_000018_selected.png`
- `train_segment_000018_worst.png`
- `train_segment_000037_selected.png`
- `train_segment_000037_worst.png`

## 5. Notes

- `val_segment_000001` is still the most important validation visualization because it contains both livedata and APC.
- `val_segment_000002/000003` are livedata-only and show stronger stability under the current metric.
- `train_segment_000037` is much weaker than the other sampled train segments. Its worst-channel plot should be prioritized when debugging long livedata-only rollout drift.
- PNG size check passed; generated figures are non-empty.
