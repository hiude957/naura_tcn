from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import Tensor

LIVEDATA_SOURCE = 1
APC_SOURCE = 2


@dataclass(frozen=True)
class SegmentInfo:
    split: str
    path: Path
    steps: int
    apc_candidates: np.ndarray
    livedata_candidates: np.ndarray


@dataclass(frozen=True)
class Batch:
    x: Tensor
    target: Tensor
    source: Tensor


@dataclass
class SequentialCursor:
    order: np.ndarray
    item_pos: int = 0
    candidate_pos: int = 0
    epoch: int = 0


class SegmentCache:
    def __init__(self, max_items: int = 2) -> None:
        self.max_items = max_items
        self._items: OrderedDict[Path, dict[str, np.ndarray]] = OrderedDict()

    def load(self, path: Path) -> dict[str, np.ndarray]:
        path = Path(path)
        if path in self._items:
            self._items.move_to_end(path)
            return self._items[path]
        with np.load(path) as z:
            item = {key: z[key] for key in z.files}
        self._items[path] = item
        if len(self._items) > self.max_items:
            self._items.popitem(last=False)
        return item


def segment_paths(cache_root: Path, split: str) -> list[Path]:
    return sorted((cache_root / split).glob("*.npz"))


def source_one_hot(source: np.ndarray) -> np.ndarray:
    source_arr = np.asarray(source)
    out = np.zeros(source_arr.shape + (2,), dtype=np.float32)
    out[..., 0] = source_arr == LIVEDATA_SOURCE
    out[..., 1] = source_arr == APC_SOURCE
    return out


def build_windows(
    segment: dict[str, np.ndarray],
    target_indices: np.ndarray,
    window_steps: int,
    excluded_sensor_indices: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    target_indices = np.asarray(target_indices, dtype=np.int64)
    if target_indices.ndim != 1 or len(target_indices) == 0:
        raise ValueError("target_indices must be a non-empty 1D array")

    sensor = segment["sensor"]
    action_state = segment["action_state"]
    evt = segment["evt"]
    source = segment["sensor_source"]

    sensor_offsets = np.arange(-window_steps, 0, dtype=np.int64)
    exog_offsets = np.arange(-window_steps + 1, 1, dtype=np.int64)
    sensor_idx = target_indices[:, None] + sensor_offsets[None, :]
    exog_idx = target_indices[:, None] + exog_offsets[None, :]

    sensor_hist = sensor[sensor_idx]
    if excluded_sensor_indices is not None and len(excluded_sensor_indices):
        sensor_hist[:, :, excluded_sensor_indices] = 0.0

    features = np.concatenate(
        [
            sensor_hist,
            action_state[exog_idx],
            evt[exog_idx].astype(np.float32, copy=False),
            source_one_hot(source[exog_idx]),
        ],
        axis=2,
    ).astype(np.float32, copy=False)

    target = sensor[target_indices].astype(np.float32, copy=False)
    target_source = source[target_indices].astype(np.int64, copy=False)
    return np.ascontiguousarray(features), np.ascontiguousarray(target), np.ascontiguousarray(target_source)


def build_window(
    segment: dict[str, np.ndarray],
    target_idx: int,
    window_steps: int,
    excluded_sensor_indices: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, int]:
    x, y, source = build_windows(segment, np.asarray([target_idx], dtype=np.int64), window_steps, excluded_sensor_indices)
    return x[0], y[0], int(source[0])


def _to_device(array: np.ndarray, device: torch.device) -> Tensor:
    tensor = torch.from_numpy(np.ascontiguousarray(array))
    if device.type == "cuda":
        tensor = tensor.pin_memory()
    return tensor.to(device, non_blocking=True)


class WindowBatchSampler:
    def __init__(self, config: dict[str, Any], split: str) -> None:
        self.cache_root = Path(config["cache_root"])
        self.split = split
        data_cfg = config["data"]
        self.window_steps = int(data_cfg["window_steps"])
        self.apc_stride = int(data_cfg["apc_stride"])
        self.livedata_stride = int(data_cfg["livedata_stride"])
        self.apc_batch_fraction = float(data_cfg["apc_batch_fraction"])
        self.sampling_mode = str(data_cfg.get("sampling_mode", "random")).lower()
        self.batches_per_loaded_segment = int(data_cfg.get("batches_per_loaded_segment", 16))
        excluded_ids = config.get("exclude_sensor_ids", data_cfg.get("exclude_sensor_ids", []))
        self.excluded_sensor_indices = np.asarray(
            [int(sensor_id) - 1 for sensor_id in excluded_ids if 1 <= int(sensor_id) <= 148],
            dtype=np.int64,
        )
        self.rng = np.random.default_rng(int(config["seed"]) + (0 if split == "train" else 10007))
        self.cache = SegmentCache(int(data_cfg.get("lru_cache_size", 2)))
        self._active: dict[int, tuple[SegmentInfo, np.ndarray, int]] = {}
        self.segments = self._scan_segments()
        self.by_source = {
            APC_SOURCE: [seg for seg in self.segments if len(seg.apc_candidates)],
            LIVEDATA_SOURCE: [seg for seg in self.segments if len(seg.livedata_candidates)],
        }
        self.weights = {
            source: self._weights(items, source)
            for source, items in self.by_source.items()
        }
        self._seq = {
            source: self._new_cursor(source)
            for source in (APC_SOURCE, LIVEDATA_SOURCE)
        }

    @property
    def input_dim(self) -> int:
        return 148 + 122 + 122 + 2

    def _scan_segments(self) -> list[SegmentInfo]:
        out: list[SegmentInfo] = []
        for path in segment_paths(self.cache_root, self.split):
            with np.load(path) as z:
                source = z["sensor_source"]
                steps = int(len(source))
            valid = np.arange(self.window_steps, steps, dtype=np.int64)
            apc = valid[source[valid] == APC_SOURCE][:: self.apc_stride]
            livedata = valid[source[valid] == LIVEDATA_SOURCE][:: self.livedata_stride]
            out.append(SegmentInfo(self.split, path, steps, apc.astype(np.int64), livedata.astype(np.int64)))
        if not out:
            raise FileNotFoundError(f"No {self.split} cache segments found under {self.cache_root}")
        return out

    @staticmethod
    def _weights(items: list[SegmentInfo], source: int) -> np.ndarray:
        if not items:
            return np.asarray([], dtype=np.float64)
        counts = np.asarray(
            [len(item.apc_candidates if source == APC_SOURCE else item.livedata_candidates) for item in items],
            dtype=np.float64,
        )
        return counts / counts.sum()

    def _new_cursor(self, source: int) -> SequentialCursor:
        items = self.by_source.get(source, [])
        order = self.rng.permutation(len(items)) if items else np.asarray([], dtype=np.int64)
        return SequentialCursor(order=order.astype(np.int64, copy=False))

    def summary(self) -> dict[str, Any]:
        return {
            "segments": len(self.segments),
            "apc_candidates": int(sum(len(seg.apc_candidates) for seg in self.segments)),
            "livedata_candidates": int(sum(len(seg.livedata_candidates) for seg in self.segments)),
            "min_steps": int(min(seg.steps for seg in self.segments)),
            "max_steps": int(max(seg.steps for seg in self.segments)),
            "sampling_mode": self.sampling_mode,
        }

    def _choose_source(self) -> int:
        if self.by_source[APC_SOURCE] and self.by_source[LIVEDATA_SOURCE]:
            return APC_SOURCE if self.rng.random() < self.apc_batch_fraction else LIVEDATA_SOURCE
        if self.by_source[APC_SOURCE]:
            return APC_SOURCE
        return LIVEDATA_SOURCE

    def _candidates_for(self, info: SegmentInfo, source: int) -> np.ndarray:
        return info.apc_candidates if source == APC_SOURCE else info.livedata_candidates

    def _advance_cursor_item(self, source: int) -> None:
        cursor = self._seq[source]
        cursor.item_pos += 1
        cursor.candidate_pos = 0
        if cursor.item_pos >= len(cursor.order):
            items = self.by_source[source]
            cursor.order = self.rng.permutation(len(items)).astype(np.int64, copy=False)
            cursor.item_pos = 0
            cursor.epoch += 1

    def _sequential_parts(self, source: int, batch_size: int) -> list[tuple[SegmentInfo, np.ndarray]]:
        items = self.by_source[source]
        if not items:
            raise RuntimeError(f"No candidates for source={source} in split={self.split}")
        parts: list[tuple[SegmentInfo, np.ndarray]] = []
        remaining = batch_size
        while remaining > 0:
            cursor = self._seq[source]
            if len(cursor.order) == 0:
                self._seq[source] = self._new_cursor(source)
                cursor = self._seq[source]
            info = items[int(cursor.order[cursor.item_pos])]
            candidates = self._candidates_for(info, source)
            if cursor.candidate_pos >= len(candidates):
                self._advance_cursor_item(source)
                continue
            end = min(cursor.candidate_pos + remaining, len(candidates))
            target_indices = candidates[cursor.candidate_pos:end]
            cursor.candidate_pos = end
            remaining -= len(target_indices)
            parts.append((info, target_indices))
            if cursor.candidate_pos >= len(candidates):
                self._advance_cursor_item(source)
        return parts

    def _batch_from_parts(self, parts: list[tuple[SegmentInfo, np.ndarray]], device: torch.device) -> Batch:
        xs: list[np.ndarray] = []
        ys: list[np.ndarray] = []
        sources: list[np.ndarray] = []
        for info, target_indices in parts:
            segment = self.cache.load(info.path)
            x, y, source = build_windows(segment, target_indices, self.window_steps, self.excluded_sensor_indices)
            xs.append(x)
            ys.append(y)
            sources.append(source)
        x_np = xs[0] if len(xs) == 1 else np.concatenate(xs, axis=0)
        y_np = ys[0] if len(ys) == 1 else np.concatenate(ys, axis=0)
        source_np = sources[0] if len(sources) == 1 else np.concatenate(sources, axis=0)
        return Batch(
            x=_to_device(x_np, device),
            target=_to_device(y_np, device),
            source=_to_device(source_np, device).long(),
        )

    def _sample_random_batch(self, batch_size: int, device: torch.device) -> Batch:
        source_kind = self._choose_source()
        items = self.by_source[source_kind]
        if not items:
            raise RuntimeError(f"No candidates for source={source_kind} in split={self.split}")
        active = self._active.get(source_kind)
        if active is None or active[2] <= 0:
            item_idx = int(self.rng.choice(len(items), p=self.weights[source_kind]))
            info = items[item_idx]
            candidates = self._candidates_for(info, source_kind)
            active = (info, candidates, self.batches_per_loaded_segment)
        info, candidates, remaining = active
        self._active[source_kind] = (info, candidates, remaining - 1)
        target_indices = self.rng.choice(candidates, size=batch_size, replace=len(candidates) < batch_size)
        return self._batch_from_parts([(info, target_indices.astype(np.int64, copy=False))], device)

    def _sample_sequential_batch(self, batch_size: int, device: torch.device) -> Batch:
        source_kind = self._choose_source()
        return self._batch_from_parts(self._sequential_parts(source_kind, batch_size), device)

    def sample_batch(self, batch_size: int, device: torch.device) -> Batch:
        if self.sampling_mode in {"sequential", "continuous"}:
            return self._sample_sequential_batch(batch_size, device)
        return self._sample_random_batch(batch_size, device)


def infer_channel_metadata(cache_root: Path, split: str, sparse_threshold: float) -> dict[str, list[int]]:
    paths = segment_paths(cache_root, split)
    if not paths:
        raise FileNotFoundError(f"No {split} cache segments found under {cache_root}")
    binary_ok = np.ones(148, dtype=bool)
    nonzero_sum = np.zeros(148, dtype=np.float64)
    rows = 0
    for path in paths:
        with np.load(path) as z:
            sensor = z["sensor"]
        binary_ok &= np.all(np.minimum(np.abs(sensor), np.abs(sensor - 1.0)) <= 1e-6, axis=0)
        nonzero_sum += (sensor > 0.005).sum(axis=0)
        rows += sensor.shape[0]
    nonzero_rate = nonzero_sum / max(rows, 1)
    return {
        "binary_sensor_ids": (np.where(binary_ok)[0] + 1).astype(int).tolist(),
        "sparse_sensor_ids": (np.where(nonzero_rate < sparse_threshold)[0] + 1).astype(int).tolist(),
    }
