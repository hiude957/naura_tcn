from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn

from naura_tcn.evaluation.rollout import apply_mfc_idle_offset_correct, point_correct, step_features
from naura_tcn.models.tcn import GatedTCN, TCNConfig
from naura_tcn.training.prediction import MFCActionPrior, current_action_state_from_step_features, predict_sensors


@dataclass(frozen=True)
class RolloutTrace:
    path: Path
    warmup_steps: int
    target_indices: np.ndarray
    timestamp_ms: np.ndarray
    source: np.ndarray
    true: np.ndarray
    pred: np.ndarray
    correct: np.ndarray

    @property
    def evaluated_steps(self) -> int:
        return int(self.true.shape[0])


def load_run_config(run_dir: Path) -> dict[str, Any]:
    with (run_dir / "config.json").open("r", encoding="utf-8") as fp:
        return json.load(fp)


def load_model_from_run(run_dir: Path, checkpoint_name: str, device: torch.device) -> tuple[GatedTCN, dict[str, Any]]:
    config = load_run_config(run_dir)
    model_cfg = config["model"]
    input_dim = 148 + 122 + 122 + 2
    model = GatedTCN(
        TCNConfig(
            input_dim=input_dim,
            target_dim=int(model_cfg.get("target_dim", 148)),
            channels=int(model_cfg["channels"]),
            kernel_size=int(model_cfg.get("kernel_size", 3)),
            dilations=tuple(int(x) for x in model_cfg["dilations"]),
            dropout=float(model_cfg.get("dropout", 0.1)),
        )
    ).to(device)
    ckpt_path = run_dir / "checkpoints" / checkpoint_name
    checkpoint = torch.load(ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model, config


@torch.no_grad()
def rollout_trace_segment(
    model: nn.Module,
    path: Path,
    warmup_steps: int,
    device: torch.device,
    max_steps: int | None,
    excluded_sensor_indices: np.ndarray | None = None,
    mfc_prior: MFCActionPrior | None = None,
    mfc_idle_offset_enabled: bool = True,
    mfc_idle_true_max: float = 0.01,
    mfc_idle_action_threshold: float = 0.005,
    mfc_idle_pred_threshold: float = 0.005,
) -> RolloutTrace:
    with np.load(path) as z:
        segment = {key: z[key] for key in z.files}
    sensor = segment["sensor"]
    if len(sensor) <= warmup_steps:
        raise ValueError(f"Segment is shorter than warmup_steps: {path}")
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

    end = len(sensor) if max_steps is None else min(len(sensor), warmup_steps + int(max_steps))
    pred_rows: list[np.ndarray] = []
    true_rows: list[np.ndarray] = []
    correct_rows: list[np.ndarray] = []
    prev_sensor = sensor[warmup_steps - 1].astype(np.float32, copy=True)

    for target_idx in range(warmup_steps, end):
        x_np = step_features(prev_sensor, segment, target_idx, excluded_sensor_indices)
        x = torch.from_numpy(x_np).to(device=device).unsqueeze(0)
        logits, buffers = model.step(x, buffers)
        action_state = current_action_state_from_step_features(x)
        pred_tensor = predict_sensors(logits, action_state=action_state, mfc_prior=mfc_prior)
        pred = pred_tensor.squeeze(0).detach().cpu().numpy().astype(np.float32)
        action_np = action_state.squeeze(0).detach().cpu().numpy().astype(np.float32)
        true = sensor[target_idx].astype(np.float32, copy=False)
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
        pred_rows.append(pred)
        true_rows.append(true)
        correct_rows.append(ok)
        prev_sensor = pred

    target_indices = np.arange(warmup_steps, end, dtype=np.int64)
    timestamp_ms = segment.get("timestamp_ms")
    if timestamp_ms is None:
        timestamp_ms = target_indices.astype(np.int64) * 110
    return RolloutTrace(
        path=Path(path),
        warmup_steps=int(warmup_steps),
        target_indices=target_indices,
        timestamp_ms=timestamp_ms[target_indices].astype(np.int64, copy=False),
        source=segment["sensor_source"][target_indices].astype(np.int64, copy=False),
        true=np.asarray(true_rows, dtype=np.float32),
        pred=np.asarray(pred_rows, dtype=np.float32),
        correct=np.asarray(correct_rows, dtype=bool),
    )


def summarize_trace(trace: RolloutTrace, excluded_sensor_indices: np.ndarray | None = None) -> dict[str, Any]:
    eval_mask = np.ones(trace.true.shape[1], dtype=bool)
    if excluded_sensor_indices is not None and len(excluded_sensor_indices):
        eval_mask[excluded_sensor_indices] = False
    correct_eval = trace.correct[:, eval_mask]
    per_sensor_accuracy = np.full(trace.true.shape[1], np.nan, dtype=np.float64)
    per_sensor_mae = np.full(trace.true.shape[1], np.nan, dtype=np.float64)
    per_sensor_accuracy[eval_mask] = trace.correct[:, eval_mask].mean(axis=0)
    per_sensor_mae[eval_mask] = np.abs(trace.pred[:, eval_mask] - trace.true[:, eval_mask]).mean(axis=0)
    source_accuracy: dict[str, float | None] = {}
    for source_value in (1, 2):
        mask = trace.source == source_value
        if mask.any():
            source_accuracy[str(source_value)] = float(trace.correct[mask][:, eval_mask].mean())
        else:
            source_accuracy[str(source_value)] = None
    return {
        "segment": trace.path.name,
        "path": str(trace.path),
        "warmup_steps": int(trace.warmup_steps),
        "evaluated_steps": int(trace.evaluated_steps),
        "evaluated_points": int(correct_eval.size),
        "rollout_accuracy": float(correct_eval.mean()) if correct_eval.size else None,
        "source_accuracy": source_accuracy,
        "apc_steps": int((trace.source == 2).sum()),
        "livedata_steps": int((trace.source == 1).sum()),
        "per_sensor_accuracy": [
            None if np.isnan(value) else float(value)
            for value in per_sensor_accuracy
        ],
        "per_sensor_mae": [
            None if np.isnan(value) else float(value)
            for value in per_sensor_mae
        ],
    }


def contiguous_spans(mask: np.ndarray) -> list[tuple[int, int]]:
    idx = np.flatnonzero(mask)
    if len(idx) == 0:
        return []
    breaks = np.flatnonzero(np.diff(idx) > 1)
    starts = np.r_[idx[0], idx[breaks + 1]]
    ends = np.r_[idx[breaks], idx[-1]]
    return [(int(start), int(end)) for start, end in zip(starts, ends)]


def plot_trace(
    trace: RolloutTrace,
    sensor_ids: Sequence[int],
    output_path: Path,
    title: str,
    max_points: int = 5000,
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if trace.evaluated_steps == 0:
        raise ValueError("Cannot plot an empty trace.")
    sample_stride = max(1, int(np.ceil(trace.evaluated_steps / max_points)))
    sample_idx = np.arange(0, trace.evaluated_steps, sample_stride, dtype=np.int64)
    x_minutes = (trace.timestamp_ms[sample_idx] - trace.timestamp_ms[0]) / 60000.0

    rows = len(sensor_ids)
    fig, axes = plt.subplots(rows, 1, figsize=(14, max(2.2, rows * 2.1)), sharex=True)
    if rows == 1:
        axes = np.asarray([axes])

    apc_spans = contiguous_spans(trace.source == 2)
    livedata_spans = contiguous_spans(trace.source == 1)
    for ax, sensor_id in zip(axes, sensor_ids):
        col = int(sensor_id) - 1
        for start, end in livedata_spans:
            if end < sample_idx[0] or start > sample_idx[-1]:
                continue
            x0 = (trace.timestamp_ms[start] - trace.timestamp_ms[0]) / 60000.0
            x1 = (trace.timestamp_ms[end] - trace.timestamp_ms[0]) / 60000.0
            ax.axvspan(x0, x1, color="#d9e8ff", alpha=0.22, linewidth=0)
        for start, end in apc_spans:
            if end < sample_idx[0] or start > sample_idx[-1]:
                continue
            x0 = (trace.timestamp_ms[start] - trace.timestamp_ms[0]) / 60000.0
            x1 = (trace.timestamp_ms[end] - trace.timestamp_ms[0]) / 60000.0
            ax.axvspan(x0, x1, color="#ffe0cc", alpha=0.35, linewidth=0)
        ax.plot(x_minutes, trace.true[sample_idx, col], label="true", color="#111827", linewidth=1.4)
        ax.plot(x_minutes, trace.pred[sample_idx, col], label="pred", color="#d62728", linewidth=1.1, alpha=0.9)
        acc = float(trace.correct[:, col].mean())
        mae = float(np.abs(trace.pred[:, col] - trace.true[:, col]).mean())
        ax.set_ylabel(f"s{sensor_id}\nacc {acc:.3f}\nmae {mae:.4f}", rotation=0, labelpad=42, va="center")
        ax.grid(True, color="#d0d7de", alpha=0.55, linewidth=0.6)
        ax.set_ylim(-0.05, 1.05)
    axes[0].legend(loc="upper right", ncol=2, frameon=False)
    axes[0].set_title(title)
    axes[-1].set_xlabel("elapsed minutes after warmup; blue=livedata, orange=APC")
    fig.tight_layout()
    fig.savefig(output_path, dpi=160)
    plt.close(fig)


def choose_default_segments(
    cache_root: Path,
    split: str,
    limit: int,
    warmup_steps: int,
    max_steps: int | None,
) -> list[Path]:
    candidates: list[tuple[int, float, Path]] = []
    for path in sorted((cache_root / split).glob("*.npz")):
        with np.load(path) as z:
            source = z["sensor_source"]
            sensor = z["sensor"]
        end = len(source) if max_steps is None else min(len(source), warmup_steps + int(max_steps))
        visible_source = source[warmup_steps:end]
        visible_sensor = sensor[warmup_steps:end, :148]
        apc_steps = int((visible_source == 2).sum())
        if len(visible_sensor) > 1:
            change = float(np.linalg.norm(visible_sensor[1:] - visible_sensor[:-1], axis=1).max())
        else:
            change = 0.0
        candidates.append((apc_steps, change, path))
    candidates.sort(key=lambda item: (-item[0], -item[1], item[2].name))
    return [path for _, _, path in candidates[:limit]]
