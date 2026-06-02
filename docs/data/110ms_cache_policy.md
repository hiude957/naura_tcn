# 110ms 数据建模与 segment 规则

## 目标

构建固定 `110ms` 时间网格 cache，用于后续 TCN 训练。一个 segment 是一个由 `livedata` 连续性支撑的训练单元；APC 只是在 segment 内覆盖更高置信度的 sensor 观测。

## Segment 定义

- 先将所有 `livedata` 按绝对时间排序。
- 相邻 `livedata` 时间间隔 `<=10s` 时保持在同一个 segment。
- 相邻 `livedata` 时间间隔 `>10s` 时切分新 segment。
- 没有 `livedata` 支撑的 APC 不进入 cache。
- APC 文件边界不切 segment。
- `recipe_id` 不参与切分。
- 滑动窗口训练只能在 segment 内滑动，不能跨 segment。

## Sensor 对齐

每个 segment 内生成固定 `110ms` grid。

APC 对齐：

- 若 grid 点落入 APC 文件覆盖范围，优先使用 APC。
- `80ms` 内有 APC 真实点时，取最近 APC 真实值。
- `80ms` 内无 APC 真实点，但左右 APC 点都在同一个 APC 文件内时：连续 sensor 线性插值，binary sensor 取最近 APC 值。
- APC 不向文件覆盖范围外延伸。

livedata 对齐：

- 没有 APC 覆盖的 grid 点使用最近 `livedata` 真实值。
- `livedata` 不做线性插值。
- 因为 segment 已由 `livedata gap <=10s` 保证连续性，所以 segment 内不会跨大缺口硬填。

## 特征字段

每个 segment cache 文件包含：

- `timestamp_ms`: `[T] int64`，绝对毫秒时间戳。
- `sensor`: `[T, 148] float32`，只保留 `sensor_1..sensor_148`。
- `sensor_source`: `[T] uint8`，`1=livedata`，`2=apc`。
- `action_state`: `[T, 122] float32`，整机 action state。
- `evt`: `[T, 122] uint8`，当前 110ms bin 内发生的 action 多热编码。

不写入 `step_idx`、`source_confidence` 或 `target_mask`。训练代码中固定：APC loss weight = `1.0`，livedata loss weight = `0.1`，target = `sensor_1..sensor_148`。

## Action 规则

- `action_state` 由 `action_default_0530.xlsx` 初始化。
- 按 log 时间顺序持续更新对应 `action_id` 的状态。
- `2026-03-18` 到 `2026-04-27` action state 连续继承，跨天不重置。
- `2026-05-08 00:00:00` action state 重置一次，然后继续继承。
- `evt_i=1` 表示 `(timestamp_ms - 110ms, timestamp_ms]` 内 action `i` 发生过。

## 数据切分

- train：`2026-03-18` 到 `2026-04-27`。
- val：`2026-05-08` 到 `2026-05-11`。
- `2026-05-08` 作为验证起点，同时执行 action state reset。
