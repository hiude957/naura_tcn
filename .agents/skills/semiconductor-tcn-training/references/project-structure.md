# 目录结构与训练记录

## 项目结构

当前项目采用 `src` 包 + `scripts` 入口 + `configs` 配置 + `docs` 记录的结构。

核心职责：

- `src/naura_tcn/data/`：raw reader、profiling、audit、cache builder
- `src/naura_tcn/features/`：sensor/action/time/mask/provenance 特征
- `src/naura_tcn/models/`：TCN 和后续可扩展模型
- `src/naura_tcn/training/`：dataset、loss、metrics、trainer、checkpoint
- `src/naura_tcn/evaluation/`：rollout、分组指标、误差分析
- `src/naura_tcn/utils/`：config、logging、manifest、seed、path
- `scripts/`：命令行入口，只调用 `src` 中的核心逻辑
- `configs/data/`、`configs/train/`、`configs/eval/`：可提交配置
- `docs/experiments/`：训练、cache、评估记录
- `docs/data/`：数据扫描和数据假设记录

大体积产物目录不提交 Git：

- `dataset/`
- `cache/`
- `outputs/`
- `runs/`
- `models/`
- `logs/`

## 训练记录规则

每次正式训练、重要 smoke test、cache 构建或评估后，都应补一篇：

```text
docs/experiments/<run_id>.md
```

`run_id` 推荐格式：

```text
YYYYMMDD_HHMMSS_short-name
```

训练记录至少包含：

- 运行目标
- git commit 或当前代码状态
- uv 环境和关键依赖
- 运行命令
- 配置文件路径和关键参数
- 数据日期范围和文件数量
- 样本量、窗口数量、有效 target 数量
- 训练/验证/测试切分
- target、mask、loss 和 metrics 定义
- 连续自回归评估设置，包括 `warmup_steps`、segment 数量、evaluated points 和点级正确率
- 训练结果、验证结果和异常现象
- 产物路径和下一步

优先使用 `docs/experiments/TEMPLATE.md`。
