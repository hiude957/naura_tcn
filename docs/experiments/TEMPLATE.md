# <run_id> - <short_name>

## 1. 目标

- 任务类型：
- 本次目的：
- 是否正式训练：

## 2. 代码与环境

- git commit：
- git status 摘要：
- uv 版本：
- Python 版本：
- 关键依赖：
- GPU / CPU：
- 随机种子：

## 3. 运行命令

```bash
UV_CACHE_DIR=/vepfs-mlp2/mlp-public/250259/lyh/uv-cache TMPDIR=/vepfs-mlp2/mlp-public/250259/lyh/uv-tmp uv run python scripts/<script>.py --config configs/<path>.json
```

## 4. 配置

- config 路径：
- config snapshot：
- run_id：
- 输出目录：

关键参数：

| 参数 | 值 | 说明 |
|---|---:|---|
| batch_size |  |  |
| learning_rate |  |  |
| epochs |  |  |
| window_size |  |  |
| stride |  |  |
| horizon |  |  |
| seed |  |  |

## 5. 数据范围与数据量

- raw input root：
- 日期范围：
- 训练日期：
- 验证日期：
- 测试日期：
- 数据源：

文件数量：

| source | files | notes |
|---|---:|---|
| log |  |  |
| apc |  |  |
| livedata |  |  |

样本数量：

| split | samples/windows | valid targets | notes |
|---|---:|---:|---|
| train |  |  |  |
| val |  |  |  |
| test |  |  |  |

## 6. 数据处理与切分

- cache 路径：
- manifest 路径：
- timestamp 处理：
- 缺失处理：
- mask 规则：
- loss mask：
- 标准化：
- 泄漏防护：

## 7. Target 与指标

- target 定义：
- 输入模态：
- 输出维度：
- loss：
- metrics：
- 按 sensor / recipe / 时间段分组指标：

## 8. 模型结构

- 模型名称：
- 主要模块：
- 参数量：
- 输入窗口：
- 输出 horizon：
- autoregressive 设置：

## 9. 训练结果

训练摘要：

| metric | best | last | notes |
|---|---:|---:|---|
| train_loss |  |  |  |
| val_loss |  |  |  |
| val_mae |  |  |  |
| val_rmse |  |  |  |
| val_accuracy |  |  |  |

关键观察：

-

## 10. 评估结果

- 评估 config：
- 评估输出：
- 自回归窗口：
- 发散时间：
- 最差 sensor / recipe / 时间段：

结果摘要：

| metric | value | notes |
|---|---:|---|
| rollout_mae |  |  |
| rollout_rmse |  |  |
| stable_length |  |  |

## 11. 产物路径

- run 目录：
- checkpoint：
- metrics：
- logs：
- plots：
- exported model：

## 12. 问题与下一步

- 问题：
- 可疑数据：
- 需要复查的假设：
- 下一步：
