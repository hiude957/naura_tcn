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

## 记录规则

- 不把大型 metrics dump、图片、checkpoint 或 cache 放进 Markdown。
- Markdown 中记录关键指标摘要，并链接到 `runs/` 或 `outputs/` 里的产物路径。
- 每次训练必须记录数据量、数据切分、参数、运行命令和结果。
- 如果当前代码未提交，记录 `git status --short` 的摘要。
- 如果复用了某个 cache，记录 cache 路径和 manifest 路径。
