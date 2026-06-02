# 目录管理规范

## 目标

当前项目即将进入训练阶段，目录结构需要把数据读取、特征构建、模型、训练、评估和实验记录解耦，避免训练过程中的配置、数据、结果和代码混在一起。

## 根目录职责

```text
TCN/
├── .agents/skills/                  # 项目本地 skill 和协作规则
├── configs/                         # 可提交的配置文件
│   ├── data/                        # 数据扫描、cache 构建配置
│   ├── train/                       # 训练配置
│   └── eval/                        # 评估配置
├── dataset/                         # 原始数据，不提交 Git
├── docs/
│   ├── data/                        # 数据扫描和数据假设记录
│   ├── experiments/                 # 每次训练/评估的 Markdown 记录
│   └── project/                     # 项目结构和流程规范
├── scripts/                         # 命令行入口
├── src/naura_tcn/                   # 可复用 Python 包
│   ├── data/                        # raw reader、profiling、audit、cache builder
│   ├── features/                    # sensor/action/time/mask/provenance 特征
│   ├── models/                      # TCN 和后续可扩展模型
│   ├── training/                    # dataset、loss、metrics、trainer、checkpoint
│   ├── evaluation/                  # rollout、分组指标、误差分析
│   └── utils/                       # config、logging、manifest、seed、path
├── cache/                           # 生成的训练 cache，不提交 Git
├── outputs/                         # profile、audit、eval 输出，不提交 Git
├── runs/                            # 训练 run 输出，不提交 Git
├── models/                          # 导出模型或 checkpoint，不提交 Git
└── logs/                            # 运行日志，不提交 Git
```

## 解耦规则

- `src/naura_tcn/` 放可复用逻辑，不直接依赖某一次实验的硬编码路径。
- `scripts/` 只做 CLI 参数解析、配置加载和调用核心逻辑。
- `configs/` 保存可提交的实验配置，训练时把解析后的配置快照复制到 `runs/<run_id>/`。
- `dataset/`、`cache/`、`outputs/`、`runs/`、`models/`、`logs/` 都是数据或产物目录，由 `.gitignore` 排除。
- 每个 cache、训练 run、评估 run 都应写 manifest 或 config snapshot，记录输入、日期范围、特征、target、mask、切分和代码版本。
- 不在代码里写死训练数据切分、sensor 维度、action 维度、target 或 loss mask；这些应来自 config 和数据扫描结果。

## 推荐运行产物

推荐 `run_id` 格式：

```text
YYYYMMDD_HHMMSS_short-name
```

推荐产物位置：

- 数据扫描：`outputs/profile/<run_id>/`
- audit 数据：`outputs/audit/<run_id>/`
- 训练 cache：`cache/<cache_name>/`
- 训练输出：`runs/<run_id>/`
- 评估输出：`outputs/eval/<run_id>/`
- 模型导出：`models/exported/<run_id>/`
- 日志：`logs/<run_id>.log`
- 实验记录：`docs/experiments/<run_id>.md`

## 训练记录要求

每次正式训练、重要 smoke test、数据 cache 构建或三天自回归评估后，都应补一篇 Markdown 记录。记录必须包含：

- 运行目标
- git commit 或当前代码状态
- uv 环境和关键依赖
- 运行命令
- 配置文件路径和关键参数
- 数据日期范围和文件数量
- 样本量、窗口数量、有效 target 数量
- 训练/验证/测试切分
- target、mask、loss 和 metrics 定义
- 训练结果、验证结果和异常现象
- 产物路径和下一步

使用 `docs/experiments/TEMPLATE.md` 作为模板。
