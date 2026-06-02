# 实验记录索引

每次正式训练、重要 smoke test、cache 构建或评估都应保留一篇 Markdown 记录，文件名建议使用：

```text
<run_id>.md
```

`run_id` 推荐格式：

```text
YYYYMMDD_HHMMSS_short-name
```

## 索引表

| run_id | 日期 | 类型 | 数据范围 | 切分 | 模型/流程 | 关键参数 | 关键指标 | 结论 | 记录 |
|---|---|---|---|---|---|---|---|---|---|
| `20260602_110ms_cache_v1` | 2026-06-02 | cache build | 20260318-20260427 train; 20260508-20260511 val | livedata gap >10s segments | 110ms mixed APC/livedata/action cache | APC tol 80ms; reset 20260508 | 40 segments; 10,187,299 steps | built | [record](20260602_110ms_cache_v1.md) |
| `20260602_torch_env_setup` | 2026-06-02 | environment smoke test | n/a | n/a | Python 3.11 + torch CUDA | torch 2.4.1+cu121 | CUDA matmul ok | ready | [record](20260602_torch_env_setup.md) |
| `20260602_tcn_baseline_v1` | 2026-06-02 | training | cache/110ms_grid/v1 train/val | train 37 seg; val 3 seg | Gated TCN | W128; ch96; APC/livedata weight 1/0.1 | best val_loss 0.03362; rollout acc 0.8973 | first baseline trained | [record](20260602_tcn_baseline_v1.md) |
| `20260602_tcn_a100_seq_smoke` | 2026-06-02 | smoke test | cache/110ms_grid/v1 train/val | train 37 seg; val 3 seg | A100 sequential TCN input pipeline | W128; batch512; sequential windows | GPU SM reached 100%; 7.5k samples/sec peak | logs and GPU pipeline verified | [record](20260602_tcn_a100_seq_smoke.md) |
| `20260602_tcn_a100_batch1024_v1` | 2026-06-02 | training | cache/110ms_grid/v1 train/val | train 37 seg; val 3 seg | Gated TCN | W128; batch1024; sequential windows | best val_loss 0.02240; rollout acc 0.9065 | current best formal run | [record](20260602_tcn_a100_batch1024_v1.md) |
| `20260602_tcn_a100_batch1024_long_v1` | 2026-06-02 | training | cache/110ms_grid/v1 train/val | train 37 seg; val 3 seg | Gated TCN | W128; batch1024; max4500; early stop 2500 | best val_loss 0.02300; rollout acc 0.9027 | did not beat current best | [record](20260602_tcn_a100_batch1024_long_v1.md) |
| `20260602_tcn_a100_batch1024_train_rollout_visual` | 2026-06-02 | evaluation/visualization | cache/110ms_grid/v1 train | train 3 sampled seg | best Gated TCN rollout plot | W128; 30000 rollout steps/seg | rollout acc 0.9094; APC 0.9045 | train rollout visualized | [record](20260602_tcn_a100_batch1024_train_rollout_visual.md) |
| `20260602_mfc_sparse_signal_debug` | 2026-06-02 | debug/evaluation | cache/110ms_grid/v1 train | MFC mapped train diagnostics | best Gated TCN + action baseline | mfc action map; sparse rollout debug | action baseline ~0.99 but model amp often ~0 | loss/sampling/prior issue identified | [record](20260602_mfc_sparse_signal_debug.md) |
| `20260602_tcn_mfc_prior_active_v1` | 2026-06-02 | training/debug | cache/110ms_grid/v1 train/val | train 37 seg; val 3 seg | Gated TCN + MFC action prior | W128; batch1024; active-balanced MFC loss | best val_loss 0.00911; rollout acc 0.9040 | MFC amplitudes improved; idle/false-positive remains | [record](20260602_tcn_mfc_prior_active_v1.md) |
| `20260602_tcn_mfc_prior_active_extra_epoch_v1` | 2026-06-02 | training/debug | cache/110ms_grid/v1 train/val | train 37 seg; val 3 seg | Gated TCN + smaller MFC residual | init v1 best; W128; batch1024; residual 0.15 | rollout 0.9143 original; 0.9281 idle-offset | current recommended checkpoint | [record](20260602_tcn_mfc_prior_active_extra_epoch_v1.md) |
| `20260602_current_model_summary` | 2026-06-02 | summary | cache/110ms_grid/v1 val | val segment 000001 | current recommended checkpoint | MFC idle-offset metric enabled | rollout acc 0.9281; MFC mean acc 0.9928 | current model status summarized | [record](20260602_current_model_summary.md) |
| `20260602_current_model_rollout_visual` | 2026-06-02 | visualization | cache/110ms_grid/v1 train/val | val 3 seg; train 3 seg | current recommended checkpoint | selected MFC sensors + worst sensors | val agg 0.9471; train sampled agg 0.8370 | generated rollout comparison plots | [record](20260602_current_model_rollout_visual.md) |
| `20260602_mfc_strategy_and_non_mfc_optimization` | 2026-06-02 | summary/plan | cache/110ms_grid/v1 train/val | val 3 seg; train sampled seg | current MFC prior model | residual 0.15; active-balanced MFC loss | MFC mean 0.9928; non-MFC weak groups identified | keep MFC strategy; optimize non-MFC next | [record](20260602_mfc_strategy_and_non_mfc_optimization.md) |

## 记录规则

- 不把大型 metrics dump、图片、checkpoint 或 cache 放进 Markdown。
- Markdown 中记录关键指标摘要，并链接到 `runs/` 或 `outputs/` 里的产物路径。
- 每次训练必须记录数据量、数据切分、参数、运行命令和结果。
- 如果当前代码未提交，记录 `git status --short` 的摘要。
- 如果复用了某个 cache，记录 cache 路径和 manifest 路径。
