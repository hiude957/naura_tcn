# 20260602_torch_env_setup - torch CUDA 环境配置

## 1. 目标

- 任务类型：environment smoke test
- 本次目的：为 TCN 训练配置稳定的 Python / PyTorch CUDA 环境。
- 是否正式训练：否

## 2. 代码与环境

- git commit：`c8cb2c4`
- git status 摘要：环境配置后工作区包含 `pyproject.toml`、`uv.lock`、`.python-version` 和本记录变更。
- uv 版本：`uv 0.11.5`
- Python 版本：`3.11.15`
- 关键依赖：`torch 2.4.1+cu121`、`numpy 2.4.6`、`tqdm 4.67.3`
- GPU / driver：`NVIDIA A100-SXM4-80GB`、driver `535.129.03`、81920 MiB
- `nvidia-smi` 暴露 CUDA：`12.2`
- PyTorch CUDA runtime：`12.1`
- 随机种子：未设置，本次只做环境验证。

## 3. 环境选择

- 当前项目原 `.venv` 为 Python `3.13.12`，对训练用 PyTorch 版本不够稳。
- 本地 uv 缓存中观察到 `torch 2.3.1+cu121`、`2.4.1+cu121`、`2.5.1+cu124` 以及 CUDA 13 相关版本。
- 当前驱动显示 CUDA `12.2`，因此选择 Python `3.11` + `torch 2.4.1+cu121`，避开 CUDA 13。
- `.python-version` 固定为 `3.11`。
- `pyproject.toml` 将 `requires-python` 固定为 `>=3.11,<3.12`。

## 4. uv 源策略

- 依赖安装和验证均设置：

```bash
UV_CACHE_DIR=/vepfs-mlp2/mlp-public/250259/lyh/uv-cache
TMPDIR=/vepfs-mlp2/mlp-public/250259/lyh/uv-tmp
```

- 未在 `pyproject.toml` 或 `.python-version` 中保留任何 `tool.uv`、`index-url`、`extra-index-url`、`find-links` 或 PyTorch index 配置。
- `uv.lock` 中的 registry 记录来自当前 uv 默认解析结果，不手动修改 uv 下载源。

## 5. 运行命令

```bash
UV_CACHE_DIR=/vepfs-mlp2/mlp-public/250259/lyh/uv-cache TMPDIR=/vepfs-mlp2/mlp-public/250259/lyh/uv-tmp uv sync
```

```bash
UV_CACHE_DIR=/vepfs-mlp2/mlp-public/250259/lyh/uv-cache TMPDIR=/vepfs-mlp2/mlp-public/250259/lyh/uv-tmp uv run python -c "import sys, torch, numpy, tqdm; ..."
```

## 6. 验证结果

```text
python 3.11.15
torch 2.4.1+cu121
torch_cuda 12.1
cuda_available True
device NVIDIA A100-SXM4-80GB
matmul_mean -0.011476496234536171
numpy 2.4.6
tqdm 4.67.3
```

## 7. 结论

- 当前 `.venv` 已可通过 `uv run` 使用 GPU 执行 PyTorch CUDA 运算。
- 后续 TCN 训练应继续使用该项目环境，不要切回 Python 3.13。
- 下一步可以开始补训练配置、模型结构和训练脚本。
