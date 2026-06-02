# 环境、uv 与 Git 管理

## 当前环境

当前项目运行在火山引擎开发机上。本地已确认：

- GPU：`NVIDIA A100-SXM4-80GB`
- GPU 显存：`81920 MiB`
- CPU：`Intel(R) Xeon(R) Platinum 8362 CPU @ 2.80GHz`
- `uv`：本地可用

这些信息用于估计训练规模、batch size、数据加载并行度和显存策略，不应写成所有部署环境都必须一致。

## uv 依赖管理

项目统一使用 `uv` 管理 Python 环境和依赖。

硬规则：

- 使用 `uv sync` 同步环境。
- 使用 `uv add <package>` 增加依赖。
- 使用 `uv run ...` 执行 Python 脚本和训练命令。
- 如果当前任务需要的 Python 依赖缺失，可以自行使用 `uv add <package>` 安装，不需要额外询问用户。
- 不把 `requirements.txt` 作为主依赖来源，除非用户明确要求兼容导出。
- `pyproject.toml` 和 `uv.lock` 应作为可复现环境的主要文件。

缺少依赖处理：

- 优先安装为项目依赖，让 `pyproject.toml` 和 `uv.lock` 记录环境变化。
- 安装、同步和运行命令必须继续使用统一的 `UV_CACHE_DIR` 和 `TMPDIR`。
- 如果 sandbox 或网络权限要求审批，按工具规则申请提权执行。
- 只为当前任务安装必要依赖；不要因为便利安装无关工具包。
- 安装依赖仍不得修改任何 `uv` 下载源、镜像、index 或 registry/source 配置。

下载源硬规则：

- 无论什么情况下，都不能修改用户的 `uv` 下载源。
- 不修改镜像源。
- 不修改 `index-url`。
- 不修改 `extra-index-url`。
- 不修改 registry/source 配置。
- 不写入任何会改变 `uv` 下载源的环境变量、配置文件或命令参数。
- 统一使用当前环境已经配置好的默认 `uv` 下载源。

## uv 缓存和临时目录

执行依赖安装、同步、构建、解压或可能下载依赖的命令时，必须使用统一 cache 和 tmp 目录：

```bash
mkdir -p /vepfs-mlp2/mlp-public/250259/lyh/uv-cache /vepfs-mlp2/mlp-public/250259/lyh/uv-tmp
UV_CACHE_DIR=/vepfs-mlp2/mlp-public/250259/lyh/uv-cache TMPDIR=/vepfs-mlp2/mlp-public/250259/lyh/uv-tmp uv sync
```

运行项目脚本时优先使用：

```bash
UV_CACHE_DIR=/vepfs-mlp2/mlp-public/250259/lyh/uv-cache TMPDIR=/vepfs-mlp2/mlp-public/250259/lyh/uv-tmp uv run python scripts/<script>.py
```

不要把 `uv-cache`、`uv-tmp` 或 `.venv/` 放进 Git 管理。

## 初始依赖口径

如果需要初始化 Python 项目，可参考相邻 `GRU_TCN` 的基础依赖口径：

- `python>=3.10`
- `numpy>=1.26`
- `torch>=2.2`
- `tqdm>=4.66`

这只是初始建议。真实依赖应根据当前 `TCN` 代码需要通过 `uv add` 写入 `pyproject.toml` 和 `uv.lock`。

## Git 状态与远程仓库

当前 `TCN` 仓库本地状态：

- 分支：`main`
- 状态：还没有 commit
- remote：`git@github.com:hiude957/naura_tcn.git`
- 当前 `dataset/` 是 untracked 大数据目录

在第一次提交前，必须先建立 `.gitignore`，避免误提交数据和训练产物。

## Git 管理规则

通常提交：

- 源代码
- 配置文件
- 文档
- `.gitignore`
- `pyproject.toml`
- `uv.lock`
- 项目本地 skill
- `docs/experiments/` 中的 Markdown 训练和评估记录
- 必要的小型示例或模板文件

通常不提交：

- `dataset/`
- 原始数据文件
- 对齐后的训练数据
- cache 目录
- 模型 checkpoint
- 训练日志
- `outputs/`
- `runs/`
- `models/`
- tensorboard / wandb 本地输出
- 临时文件
- `.venv/`
- `uv-cache`
- `uv-tmp`

不要默认执行 commit 或 push。只有用户明确要求提交、推送或同步 GitHub 时，才处理 GitHub 相关动作。

提交前应执行：

```bash
git status --short
```

避免无检查地使用 `git add .`。优先按路径 staging，例如：

```bash
git add .gitignore pyproject.toml uv.lock src scripts configs docs .agents
```
