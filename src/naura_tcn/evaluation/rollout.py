from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

from naura_tcn.training.prediction import (
    MFCActionPrior,
    build_mfc_action_prior,
    current_action_state_from_step_features,
    predict_sensors,
)
from naura_tcn.training.windows import source_one_hot


def step_features(
    prev_sensor: np.ndarray,
    segment: dict[str, np.ndarray],
    target_idx: int,
    excluded_sensor_indices: np.ndarray | None = None,
) -> np.ndarray:
    source = segment["sensor_source"][target_idx:target_idx + 1]
    sensor_input = prev_sensor.astype(np.float32, copy=True)
    if excluded_sensor_indices is not None and len(excluded_sensor_indices):
        sensor_input[excluded_sensor_indices] = 0.0
    return np.concatenate(
        [
            sensor_input,
            segment["action_state"][target_idx].astype(np.float32, copy=False),
            segment["evt"][target_idx].astype(np.float32, copy=False),
            source_one_hot(source)[0],
        ],
        axis=0,
    )


def point_correct(
    pred: np.ndarray,
    true: np.ndarray,
    near_zero_threshold: float = 0.005,
    rel_threshold: float = 0.2,
) -> np.ndarray:
    near_zero = (pred < float(near_zero_threshold)) & (true < float(near_zero_threshold))
    rel = np.full_like(pred, np.inf, dtype=np.float32)
    denom_ok = np.abs(true) > 0
    rel[denom_ok] = np.abs(pred[denom_ok] - true[denom_ok]) / np.abs(true[denom_ok])
    return near_zero | (rel < float(rel_threshold))


def apply_mfc_idle_offset_correct(
    ok: np.ndarray,
    pred: np.ndarray,
    true: np.ndarray,
    action_state: np.ndarray,
    sensor_indices: np.ndarray,
    action_indices: np.ndarray,
    enabled: bool = True,
    true_max: float = 0.01,
    action_threshold: float = 0.005,
    pred_threshold: float = 0.005,
) -> np.ndarray:
    if not enabled or sensor_indices.size == 0 or action_indices.size == 0:
        return ok
    out = ok.copy()
    action_values = action_state[action_indices]
    idle_offset = (
        (action_values <= float(action_threshold))
        & (pred[sensor_indices] <= float(pred_threshold))
        & (true[sensor_indices] <= float(true_max))
    )
    out[sensor_indices] |= idle_offset
    return out


@torch.no_grad()
def rollout_segment(
    model: nn.Module,
    path: Path,
    warmup_steps: int,
    device: torch.device,
    max_steps: int | None = None,
    excluded_sensor_indices: np.ndarray | None = None,
    mfc_prior: MFCActionPrior | None = None,
    mfc_idle_offset_enabled: bool = True,
    mfc_idle_true_max: float = 0.01,
    mfc_idle_action_threshold: float = 0.005,
    mfc_idle_pred_threshold: float = 0.005,
) -> dict[str, Any]:
    with np.load(path) as z:
        segment = {key: z[key] for key in z.files}
    sensor = segment["sensor"]
    source = segment["sensor_source"]
    if len(sensor) <= warmup_steps:
        return {"path": str(path), "evaluated_points": 0, "rollout_accuracy": None}
    eval_mask = np.ones(sensor.shape[1], dtype=bool)
    if excluded_sensor_indices is not None and len(excluded_sensor_indices):
        eval_mask[excluded_sensor_indices] = False
    if mfc_prior is not None and mfc_prior.has_entries:
        mfc_sensor_indices = mfc_prior.sensor_indices.detach().cpu().numpy().astype(np.int64, copy=False)
        mfc_action_indices = mfc_prior.action_indices.detach().cpu().numpy().astype(np.int64, copy=False)
    else:
        mfc_sensor_indices = np.asarray([], dtype=np.int64)
        mfc_action_indices = np.asarray([], dtype=np.int64)

    model.eval()
    buffers = model.init_stream(batch_size=1, device=device)
    for target_idx in range(1, warmup_steps):
        x_np = step_features(sensor[target_idx - 1], segment, target_idx, excluded_sensor_indices)
        x = torch.from_numpy(x_np).to(device=device).unsqueeze(0)
        _, buffers = model.step(x, buffers)

    correct_total = 0
    point_total = 0
    source_correct = {"1": 0, "2": 0}
    source_total = {"1": 0, "2": 0}
    sensor_correct = np.zeros(sensor.shape[1], dtype=np.int64)
    sensor_total = np.zeros(sensor.shape[1], dtype=np.int64)
    prev_sensor = sensor[warmup_steps - 1].astype(np.float32, copy=True)
    end = len(sensor) if max_steps is None else min(len(sensor), warmup_steps + int(max_steps))

    for target_idx in range(warmup_steps, end):
        x_np = step_features(prev_sensor, segment, target_idx, excluded_sensor_indices)
        x = torch.from_numpy(x_np).to(device=device).unsqueeze(0)
        logits, buffers = model.step(x, buffers)
        action_state = current_action_state_from_step_features(x)
        pred_tensor = predict_sensors(logits, action_state=action_state, mfc_prior=mfc_prior)
        pred = pred_tensor.squeeze(0).detach().cpu().numpy().astype(np.float32)
        action_np = action_state.squeeze(0).detach().cpu().numpy().astype(np.float32)
        true = sensor[target_idx]
        if excluded_sensor_indices is not None and len(excluded_sensor_indices):
            pred[excluded_sensor_indices] = 0.0
        ok = point_correct(pred, true)
        ok = apply_mfc_idle_offset_correct(
            ok,
            pred,
            true,
            action_np,
            mfc_sensor_indices,
            mfc_action_indices,
            enabled=mfc_idle_offset_enabled,
            true_max=mfc_idle_true_max,
            action_threshold=mfc_idle_action_threshold,
            pred_threshold=mfc_idle_pred_threshold,
        )
        ok_eval = ok[eval_mask]
        correct = int(ok_eval.sum())
        total = int(ok_eval.size)
        correct_total += correct
        point_total += total
        src_key = str(int(source[target_idx]))
        source_correct[src_key] = source_correct.get(src_key, 0) + correct
        source_total[src_key] = source_total.get(src_key, 0) + total
        sensor_correct[eval_mask] += ok[eval_mask].astype(np.int64)
        sensor_total[eval_mask] += 1
        prev_sensor = pred

    source_accuracy = {
        key: (source_correct.get(key, 0) / source_total[key] if source_total.get(key, 0) else None)
        for key in sorted(source_total)
    }
    sensor_accuracy_arr = np.divide(
        sensor_correct,
        np.maximum(sensor_total, 1),
        dtype=np.float64,
    )
    sensor_accuracy: list[float | None] = [
        (float(value) if sensor_total[idx] else None)
        for idx, value in enumerate(sensor_accuracy_arr)
    ]
    return {
        "path": str(path),
        "warmup_steps": int(warmup_steps),
        "evaluated_steps": int(end - warmup_steps),
        "evaluated_points": int(point_total),
        "rollout_accuracy": (correct_total / point_total if point_total else None),
        "source_accuracy": source_accuracy,
        "sensor_accuracy": sensor_accuracy,
    }


@torch.no_grad()
def rollout_split(model: nn.Module, config: dict[str, Any], device: torch.device) -> dict[str, Any]:
    eval_cfg = config.get("rollout_eval", {})
    split = eval_cfg.get("split", "val")
    cache_root = Path(config["cache_root"])
    paths = sorted((cache_root / split).glob("*.npz"))
    excluded_ids = config.get("exclude_sensor_ids", eval_cfg.get("exclude_sensor_ids", []))
    excluded_sensor_indices = np.asarray(
        [int(sensor_id) - 1 for sensor_id in excluded_ids if 1 <= int(sensor_id) <= 148],
        dtype=np.int64,
    )
    max_segments = eval_cfg.get("max_segments")
    if max_segments is not None:
        paths = paths[: int(max_segments)]
    max_steps = eval_cfg.get("max_steps_per_segment")
    idle_cfg = eval_cfg.get("mfc_idle_offset_correct", {})
    mfc_prior = build_mfc_action_prior(config, device, target_dim=int(config.get("model", {}).get("target_dim", 148)))
    results = [
        rollout_segment(
            model,
            path,
            int(config["data"]["window_steps"]),
            device,
            max_steps=max_steps,
            excluded_sensor_indices=excluded_sensor_indices,
            mfc_prior=mfc_prior,
            mfc_idle_offset_enabled=bool(idle_cfg.get("enabled", True)),
            mfc_idle_true_max=float(idle_cfg.get("true_max", 0.01)),
            mfc_idle_action_threshold=float(idle_cfg.get("action_threshold", 0.005)),
            mfc_idle_pred_threshold=float(idle_cfg.get("pred_threshold", 0.005)),
        )
        for path in paths
    ]
    total_points = sum(int(item.get("evaluated_points") or 0) for item in results)
    weighted_accuracy = None
    if total_points:
        weighted_accuracy = sum(
            (item["rollout_accuracy"] or 0.0) * int(item.get("evaluated_points") or 0)
            for item in results
        ) / total_points
    segment_values = [item["rollout_accuracy"] for item in results if item.get("rollout_accuracy") is not None]
    return {
        "split": split,
        "segments": len(results),
        "evaluated_points": int(total_points),
        "rollout_accuracy": weighted_accuracy,
        "segment_accuracy_mean": float(np.mean(segment_values)) if segment_values else None,
        "excluded_sensor_ids": [int(idx) + 1 for idx in excluded_sensor_indices.tolist()],
        "segments_detail": results,
    }
