# 20260602_tcn_a100_seq_smoke - A100 sequential window pipeline smoke test

## 1. 目标

- 任务类型：training pipeline smoke test。
- 本次目的：暂停 CPU-bound 的长训练后，补齐 `logs/` loss 记录，并验证 A100 训练输入管线是否能提高 GPU 利用率。
- 是否正式训练：否。30 step 仅用于工程验证，不能作为模型泛化结论。

## 2. 暂停的上一轮训练

上一轮 run：`20260602_tcn_exclude_bad_long_v1`。

- 暂停方式：按用户要求发送 `SIGINT` 停止训练。
- 暂停前最新记录：step 1180。
- 已观察验证点：step 750 `val_loss=0.0309238549`；step 1000 `val_loss=0.0327322931`。
- 当前 best checkpoint：step 750。
- 未执行最终 rollout，因为训练被主动暂停。
- 已补导出 loss 日志：`logs/20260602_tcn_exclude_bad_long_v1/loss.jsonl` 和 `logs/20260602_tcn_exclude_bad_long_v1/loss.csv`。

## 3. 代码与环境

- Python / torch：`Python 3.11`，`torch 2.4.1+cu121`。
- GPU：`NVIDIA A100-SXM4-80GB`。
- device：`cuda`。
- uv：使用默认下载源；命令只设置 `UV_CACHE_DIR` 和 `TMPDIR`。

## 4. 本次代码改动

日志：

- 新增 `src/naura_tcn/training/logging.py`。
- 每次训练固定写入 `logs/<run_id>/config.json`、`run_summary.jsonl`、`loss.jsonl`、`loss.csv`。
- `loss.csv` 增加 `step_seconds` 和 `samples_per_sec`，用于判断数据管线吞吐。
- 新增 `scripts/03_export_loss_logs.py`，可从 `runs/<run_id>/metrics.jsonl` 回补 `logs/<run_id>/loss.*`。

A100 输入管线：

- `WindowBatchSampler` 新增 `sampling_mode=sequential`。
- 同一 segment 内连续推进 target index，不再逐 batch 随机抽单点窗口。
- `build_windows` 使用 NumPy 向量化一次构造整个 batch 的 `(batch, window, features)`。
- CUDA batch 使用 pinned memory + non-blocking transfer。
- 训练开启 `torch.backends.cudnn.benchmark=True`。

## 5. 配置

config：`configs/train/tcn_baseline.json`

关键参数：

| 参数 | 值 | 说明 |
|---|---:|---|
| sampling_mode | sequential | 按 segment 连续滑窗 |
| batch_size | 512 | A100 smoke 配置 |
| validation_batch_size | 512 | 验证 batch 同步放大 |
| validation_batches | 4 | 正式配置值；smoke 覆盖为 1 |
| window_steps | 128 | 约 14.08s |
| apc_stride | 1 | APC 保留密集目标 |
| livedata_stride | 64 | 暂保留稳定区间稀疏取样策略 |
| lru_cache_size | 4 | 减少 segment 反复加载 |

## 6. Smoke 命令

```bash
UV_CACHE_DIR=/vepfs-mlp2/mlp-public/250259/lyh/uv-cache \
TMPDIR=/vepfs-mlp2/mlp-public/250259/lyh/uv-tmp \
uv run python scripts/02_train_tcn.py \
  --config configs/train/tcn_baseline.json \
  --run-id 20260602_tcn_a100_seq_smoke \
  --max-steps 30 \
  --validation-batches 1 \
  --disable-rollout
```

GPU 采样命令：

```bash
nvidia-smi dmon -s u -c 10
```

## 7. 结果

batch 检查：

- `x=(512, 128, 394)`
- `target=(512, 148)`
- `source=(512,)`
- 单 batch 构造和 CUDA transfer 约 `0.44s`，包含首次 segment 加载。

训练吞吐：

| step | train_loss | step_seconds | samples_per_sec |
|---:|---:|---:|---:|
| 10 | 0.44028 | 0.39450 | 1297.85 |
| 20 | 0.09410 | 0.12243 | 4182.04 |
| 30 | 0.12107 | 0.06795 | 7534.91 |

验证：

| step | val_loss | val_mae | val_bce | val_pair |
|---:|---:|---:|---:|---:|
| 30 | 0.15194 | 0.03469 | 0.11724 | 0.00029 |

GPU 利用率：

- `nvidia-smi dmon` 连续采样中观察到 SM 利用率达到 `100%`。
- 早期采样仍有 0%，原因是首次加载/构造 segment cache 时 GPU 等待 CPU；随后大 batch 训练阶段 GPU 被有效喂满。

## 8. 产物路径

- run：`runs/20260602_tcn_a100_seq_smoke`
- logs：`logs/20260602_tcn_a100_seq_smoke`
- loss csv：`logs/20260602_tcn_a100_seq_smoke/loss.csv`
- 历史暂停 run logs：`logs/20260602_tcn_exclude_bad_long_v1/loss.csv`

## 9. 结论与下一步

- 原低 GPU 利用率不是模型没有使用 CUDA，而是旧随机逐窗口采样导致 CPU-bound。
- 连续滑窗 + 向量化 batch + batch_size 512 可以把 A100 SM 利用率推到 100%。
- 下一步正式训练应使用 `20260602_tcn_a100_sequential_v1` 配置重新跑完整训练，并以 continuous autoregressive rollout 作为最终判断。
- 若正式训练仍出现首轮等待，应优先考虑把 `.npz` segment 转为 uncompressed/memmap 或预生成 torch shard，进一步减少首次加载开销。
