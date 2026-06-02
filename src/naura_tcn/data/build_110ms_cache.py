
from __future__ import annotations

import csv
import json
import zipfile
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
import xml.etree.ElementTree as ET

import numpy as np

MS_PER_STEP = 110
APC_SOURCE = np.uint8(2)
LIVEDATA_SOURCE = np.uint8(1)


@dataclass(frozen=True)
class ApcMeta:
    path: Path
    start_ms: int
    end_ms: int
    rows: int


@dataclass(frozen=True)
class LiveSegment:
    start_idx: int
    end_idx: int
    start_ms: int
    end_ms: int


@dataclass
class ActionCursor:
    times_ms: np.ndarray
    ids: np.ndarray
    values: np.ndarray
    defaults: np.ndarray
    reset_ms: int | None
    ptr: int = 0
    reset_done: bool = False

    def __post_init__(self) -> None:
        self.state = self.defaults.astype(np.float32, copy=True)

    def _maybe_reset(self, cutoff_ms: int) -> None:
        if self.reset_ms is not None and not self.reset_done and cutoff_ms >= self.reset_ms:
            self.state = self.defaults.astype(np.float32, copy=True)
            self.reset_done = True

    def advance_without_evt(self, cutoff_ms: int) -> None:
        while self.ptr < len(self.times_ms) and self.times_ms[self.ptr] <= cutoff_ms:
            self._maybe_reset(int(self.times_ms[self.ptr]))
            self.state[int(self.ids[self.ptr])] = float(self.values[self.ptr])
            self.ptr += 1
        self._maybe_reset(cutoff_ms)

    def advance_to_grid(self, grid_ms: int, evt_start_ms: int) -> np.ndarray:
        evt = np.zeros(122, dtype=np.uint8)
        while self.ptr < len(self.times_ms) and self.times_ms[self.ptr] <= grid_ms:
            event_ms = int(self.times_ms[self.ptr])
            self._maybe_reset(event_ms)
            action_id = int(self.ids[self.ptr])
            self.state[action_id] = float(self.values[self.ptr])
            if event_ms > evt_start_ms:
                evt[action_id] = 1
            self.ptr += 1
        self._maybe_reset(grid_ms)
        return evt


def datetime_to_epoch_ms(dt: datetime) -> int:
    # Raw timestamps are timezone-naive; treat them consistently as UTC-like wall time.
    return int(dt.replace(tzinfo=timezone.utc).timestamp() * 1000)


def parse_log_timestamp_ms(text: str) -> int:
    dt = datetime.strptime(text.strip(), "%Y/%m/%d %H:%M:%S.%f")
    return datetime_to_epoch_ms(dt)


def parse_livedata_timestamp_ms(text: str) -> int:
    date_part, time_part = text.strip().split(" ", 1)
    hour, minute, second, milli = time_part.split(":")
    year, month, day = map(int, date_part.split("/"))
    dt = datetime(year, month, day, int(hour), int(minute), int(second), int(milli) * 1000)
    return datetime_to_epoch_ms(dt)


def parse_apc_start_ms(text: str) -> int:
    dt = datetime.strptime(text.strip(), "%Y/%m/%d %H:%M:%S")
    return datetime_to_epoch_ms(dt)


def ms_to_iso(ms: int) -> str:
    return datetime.fromtimestamp(ms / 1000, tz=timezone.utc).replace(tzinfo=None).isoformat(sep=" ", timespec="milliseconds")


def parse_date_ms(text: str) -> int:
    if len(text) == 8 and text.isdigit():
        dt = datetime.strptime(text, "%Y%m%d")
    else:
        dt = datetime.fromisoformat(text)
    return datetime_to_epoch_ms(dt)


def xlsx_rows(path: Path) -> list[list[str]]:
    ns = {"m": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
    with zipfile.ZipFile(path) as zf:
        names = set(zf.namelist())
        shared: list[str] = []
        if "xl/sharedStrings.xml" in names:
            root = ET.fromstring(zf.read("xl/sharedStrings.xml"))
            for si in root.findall("m:si", ns):
                parts = [t.text or "" for t in si.iter("{http://schemas.openxmlformats.org/spreadsheetml/2006/main}t")]
                shared.append("".join(parts))
        wb = ET.fromstring(zf.read("xl/workbook.xml"))
        rels = ET.fromstring(zf.read("xl/_rels/workbook.xml.rels"))
        rid_to_target = {rel.attrib["Id"]: rel.attrib["Target"] for rel in rels}
        first_sheet = wb.findall("m:sheets/m:sheet", ns)[0]
        rid = first_sheet.attrib["{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id"]
        target = rid_to_target[rid]
        sheet_path = "xl/" + target.lstrip("/")
        if sheet_path not in names:
            sheet_path = "xl/worksheets/" + Path(target).name
        sheet = ET.fromstring(zf.read(sheet_path))
        out: list[list[str]] = []
        for row in sheet.findall("m:sheetData/m:row", ns):
            values: list[str] = []
            current = 0
            for cell in row.findall("m:c", ns):
                ref = cell.attrib.get("r", "A1")
                letters = "".join(ch for ch in ref if ch.isalpha())
                col = 0
                for ch in letters:
                    col = col * 26 + ord(ch.upper()) - 64
                col -= 1
                while current < col:
                    values.append("")
                    current += 1
                value_node = cell.find("m:v", ns)
                if value_node is None:
                    value = ""
                elif cell.attrib.get("t") == "s":
                    value = shared[int(value_node.text or "0")]
                else:
                    value = value_node.text or ""
                values.append(value)
                current += 1
            out.append(values)
        return out


def load_sensor_binary_indices(path: Path) -> np.ndarray:
    rows = xlsx_rows(path)
    binary: list[int] = []
    for row in rows[1:]:
        if len(row) < 2 or not row[0]:
            continue
        sensor_id = int(float(row[0]))
        if sensor_id <= 148 and row[1] == "二值类":
            binary.append(sensor_id - 1)
    return np.asarray(binary, dtype=np.int64)


def load_action_defaults(path: Path) -> np.ndarray:
    rows = xlsx_rows(path)
    defaults = np.zeros(122, dtype=np.float32)
    for row in rows[1:]:
        if len(row) < 3 or not row[0]:
            continue
        action_id = int(float(row[0]))
        if 1 <= action_id <= 122:
            defaults[action_id - 1] = np.float32(float(row[2] or 0.0))
    return defaults


def load_actions(dataset_root: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    records: list[tuple[int, int, float]] = []
    for path in sorted(dataset_root.glob("*/log/*_log_anonymized.txt")):
        with path.open("r", encoding="utf-8", newline="") as fp:
            reader = csv.DictReader(fp, delimiter="\t")
            for row in reader:
                action_id = int(row["io_id"])
                if 1 <= action_id <= 122:
                    records.append((parse_log_timestamp_ms(row["timestamp"]), action_id - 1, float(row["io_value"])))
    records.sort(key=lambda item: item[0])
    times = np.asarray([r[0] for r in records], dtype=np.int64)
    ids = np.asarray([r[1] for r in records], dtype=np.int16)
    values = np.asarray([r[2] for r in records], dtype=np.float32)
    return times, ids, values


def load_livedata(dataset_root: Path) -> tuple[np.ndarray, np.ndarray, list[str], int]:
    times: list[int] = []
    sensors: list[list[float]] = []
    source_paths: list[str] = []
    skipped_invalid_mask = 0
    for path in sorted(dataset_root.glob("*/sensor/livedata*.txt")):
        with path.open("r", encoding="utf-8", newline="") as fp:
            header = fp.readline().rstrip("\r\n").split("\t")
            mask_start = 1 + 150
            for line in fp:
                parts = line.rstrip("\r\n").split("\t")
                if len(parts) < 1 + 150 + 148:
                    continue
                if any(value != "1" for value in parts[mask_start:mask_start + 148]):
                    skipped_invalid_mask += 1
                    continue
                times.append(parse_livedata_timestamp_ms(parts[0]))
                sensors.append([float(value) for value in parts[1:149]])
                source_paths.append(str(path))
    order = np.argsort(np.asarray(times, dtype=np.int64), kind="stable")
    time_arr = np.asarray(times, dtype=np.int64)[order]
    sensor_arr = np.asarray(sensors, dtype=np.float32)[order]
    source_paths_sorted = [source_paths[int(i)] for i in order]
    return time_arr, sensor_arr, source_paths_sorted, skipped_invalid_mask


def build_livedata_segments(times_ms: np.ndarray, gap_ms: int) -> list[LiveSegment]:
    if len(times_ms) == 0:
        return []
    segments: list[LiveSegment] = []
    start = 0
    diffs = np.diff(times_ms)
    break_points = np.where(diffs > gap_ms)[0]
    for break_idx in break_points:
        end = int(break_idx) + 1
        segments.append(LiveSegment(start, end, int(times_ms[start]), int(times_ms[end - 1])))
        start = end
    segments.append(LiveSegment(start, len(times_ms), int(times_ms[start]), int(times_ms[-1])))
    return segments


def scan_apc_meta(dataset_root: Path) -> list[ApcMeta]:
    metas: list[ApcMeta] = []
    for path in sorted(dataset_root.glob("*/sensor/apc_*.txt")):
        with path.open("r", encoding="utf-8", newline="") as fp:
            first = fp.readline().rstrip("\r\n")
            fp.readline()
            fp.readline()
            start_ms = parse_apc_start_ms(first.split(": ", 1)[1])
            rows = 0
            first_row_ms: int | None = None
            last_row_ms: int | None = None
            for line in fp:
                rel_text = line.split("\t", 1)[0].strip()
                if not rel_text:
                    continue
                row_ms = start_ms + int(round(float(rel_text) * 1000))
                if first_row_ms is None:
                    first_row_ms = row_ms
                last_row_ms = row_ms
                rows += 1
            if rows and first_row_ms is not None and last_row_ms is not None:
                metas.append(ApcMeta(path=path, start_ms=first_row_ms, end_ms=last_row_ms, rows=rows))
    metas.sort(key=lambda meta: meta.start_ms)
    return metas


def load_apc_file(path: Path) -> tuple[np.ndarray, np.ndarray]:
    with path.open("r", encoding="utf-8", newline="") as fp:
        first = fp.readline().rstrip("\r\n")
        fp.readline()
        fp.readline()
        start_ms = parse_apc_start_ms(first.split(": ", 1)[1])
        times: list[int] = []
        sensors: list[list[float]] = []
        for line in fp:
            parts = line.rstrip("\r\n").split("\t")
            if len(parts) < 1 + 148:
                continue
            times.append(start_ms + int(round(float(parts[0]) * 1000)))
            sensors.append([float(value) for value in parts[1:149]])
    return np.asarray(times, dtype=np.int64), np.asarray(sensors, dtype=np.float32)


def nearest_values(query_ms: np.ndarray, times_ms: np.ndarray, values: np.ndarray) -> np.ndarray:
    positions = np.searchsorted(times_ms, query_ms, side="left")
    right = np.clip(positions, 0, len(times_ms) - 1)
    left = np.clip(positions - 1, 0, len(times_ms) - 1)
    choose_right = np.abs(times_ms[right] - query_ms) < np.abs(query_ms - times_ms[left])
    nearest = np.where(choose_right, right, left)
    return values[nearest]


def overlay_apc(
    grid_ms: np.ndarray,
    sensor: np.ndarray,
    sensor_source: np.ndarray,
    apc_meta: ApcMeta,
    binary_indices: np.ndarray,
    apc_tolerance_ms: int,
) -> int:
    start = int(np.searchsorted(grid_ms, apc_meta.start_ms, side="left"))
    end = int(np.searchsorted(grid_ms, apc_meta.end_ms, side="right"))
    if start >= end:
        return 0
    query = grid_ms[start:end]
    apc_times, apc_values = load_apc_file(apc_meta.path)
    if len(apc_times) == 0:
        return 0
    pos = np.searchsorted(apc_times, query, side="left")
    right = np.clip(pos, 0, len(apc_times) - 1)
    left = np.clip(pos - 1, 0, len(apc_times) - 1)
    dist_right = np.abs(apc_times[right] - query)
    dist_left = np.abs(query - apc_times[left])
    choose_right = dist_right < dist_left
    nearest = np.where(choose_right, right, left)
    nearest_dist = np.minimum(dist_left, dist_right)
    out = apc_values[nearest].copy()

    interpolate = nearest_dist > apc_tolerance_ms
    valid_interp = interpolate & (pos > 0) & (pos < len(apc_times))
    if np.any(valid_interp):
        interp_rows = np.where(valid_interp)[0]
        lidx = left[interp_rows]
        ridx = right[interp_rows]
        denom = (apc_times[ridx] - apc_times[lidx]).astype(np.float32)
        alpha = ((query[interp_rows] - apc_times[lidx]).astype(np.float32) / denom).reshape(-1, 1)
        interp_values = apc_values[lidx] * (1.0 - alpha) + apc_values[ridx] * alpha
        out[interp_rows] = interp_values
        if len(binary_indices):
            out[np.ix_(interp_rows, binary_indices)] = apc_values[nearest[interp_rows]][:, binary_indices]

    sensor[start:end] = out
    sensor_source[start:end] = APC_SOURCE
    return end - start


def segment_split(start_ms: int, end_ms: int, config: dict[str, Any]) -> str | None:
    for split_name, ranges in config["splits"].items():
        range_start = parse_date_ms(ranges["start"])
        range_end = parse_date_ms(ranges["end"])
        if start_ms < range_end and end_ms >= range_start:
            return split_name
    return None


def clip_segment_to_split(start_ms: int, end_ms: int, split: str, config: dict[str, Any]) -> tuple[int, int]:
    ranges = config["splits"][split]
    return max(start_ms, parse_date_ms(ranges["start"])), min(end_ms, parse_date_ms(ranges["end"]) - 1)


def build_cache(config: dict[str, Any]) -> dict[str, Any]:
    dataset_root = Path(config["dataset_root"])
    output_root = Path(config["output_root"])
    output_root.mkdir(parents=True, exist_ok=True)
    (output_root / "train").mkdir(parents=True, exist_ok=True)
    (output_root / "val").mkdir(parents=True, exist_ok=True)

    binary_indices = load_sensor_binary_indices(dataset_root / config["sensor_type_xlsx"])
    action_defaults = load_action_defaults(dataset_root / config["action_default_xlsx"])
    action_times, action_ids, action_values = load_actions(dataset_root)
    live_times, live_values, live_source_paths, skipped_live_invalid = load_livedata(dataset_root)
    live_segments = build_livedata_segments(live_times, int(config["livedata_gap_seconds"] * 1000))
    apc_metas = scan_apc_meta(dataset_root)

    reset_ms = parse_date_ms(config["action_state_reset_at"])
    cursor = ActionCursor(action_times, action_ids, action_values, action_defaults, reset_ms)

    segments_jsonl = output_root / "segments.jsonl"
    segment_records: list[dict[str, Any]] = []
    split_counts: dict[str, int] = {"train": 0, "val": 0}
    total_steps = 0
    total_apc_steps = 0
    total_livedata_steps = 0
    apc_ptr = 0

    with segments_jsonl.open("w", encoding="utf-8") as jsonl:
        for live_seg in live_segments:
            split = segment_split(live_seg.start_ms, live_seg.end_ms, config)
            if split is None:
                continue
            seg_start_ms, seg_end_ms = clip_segment_to_split(live_seg.start_ms, live_seg.end_ms, split, config)
            if seg_end_ms <= seg_start_ms:
                continue
            grid_ms = np.arange(seg_start_ms, seg_end_ms + 1, int(config["grid_ms"]), dtype=np.int64)
            if len(grid_ms) == 0:
                continue

            # Fill with nearest livedata inside the full livedata segment first.
            live_slice_times = live_times[live_seg.start_idx:live_seg.end_idx]
            live_slice_values = live_values[live_seg.start_idx:live_seg.end_idx]
            sensor = nearest_values(grid_ms, live_slice_times, live_slice_values).astype(np.float32, copy=False)
            sensor_source = np.full(len(grid_ms), LIVEDATA_SOURCE, dtype=np.uint8)

            # Find overlapping APC files and overlay APC values. APC without livedata segment support is never visited here.
            while apc_ptr < len(apc_metas) and apc_metas[apc_ptr].end_ms < seg_start_ms:
                apc_ptr += 1
            local_ptr = apc_ptr
            segment_apc_paths: list[str] = []
            apc_steps = 0
            while local_ptr < len(apc_metas) and apc_metas[local_ptr].start_ms <= seg_end_ms:
                meta = apc_metas[local_ptr]
                if meta.end_ms >= seg_start_ms:
                    changed = overlay_apc(grid_ms, sensor, sensor_source, meta, binary_indices, int(config["apc_nearest_tolerance_ms"]))
                    if changed:
                        apc_steps += changed
                        segment_apc_paths.append(str(meta.path))
                local_ptr += 1

            # Build action_state and evt. State is inherited across skipped/no-livedata periods.
            action_state = np.empty((len(grid_ms), 122), dtype=np.float32)
            evt = np.zeros((len(grid_ms), 122), dtype=np.uint8)
            cursor.advance_without_evt(int(grid_ms[0]) - int(config["grid_ms"]))
            for i, ts_ms in enumerate(grid_ms):
                evt[i] = cursor.advance_to_grid(int(ts_ms), int(ts_ms) - int(config["grid_ms"]))
                action_state[i] = cursor.state

            split_counts[split] += 1
            segment_id = f"{split}_segment_{split_counts[split]:06d}"
            out_path = output_root / split / f"{segment_id}.npz"
            np.savez(
                out_path,
                timestamp_ms=grid_ms,
                sensor=sensor,
                sensor_source=sensor_source,
                action_state=action_state,
                evt=evt,
            )
            live_sources = sorted(set(live_source_paths[live_seg.start_idx:live_seg.end_idx]))
            record = {
                "segment_id": segment_id,
                "split": split,
                "path": str(out_path),
                "start_timestamp_ms": int(grid_ms[0]),
                "end_timestamp_ms": int(grid_ms[-1]),
                "start_time": ms_to_iso(int(grid_ms[0])),
                "end_time": ms_to_iso(int(grid_ms[-1])),
                "n_steps": int(len(grid_ms)),
                "n_apc_steps": int(np.count_nonzero(sensor_source == APC_SOURCE)),
                "n_livedata_steps": int(np.count_nonzero(sensor_source == LIVEDATA_SOURCE)),
                "livedata_source_paths": live_sources,
                "apc_source_paths": segment_apc_paths,
            }
            jsonl.write(json.dumps(record, ensure_ascii=False) + "\n")
            segment_records.append(record)
            total_steps += record["n_steps"]
            total_apc_steps += record["n_apc_steps"]
            total_livedata_steps += record["n_livedata_steps"]

    manifest = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "config": config,
        "rules": {
            "segment_definition": "Segments are split by globally sorted livedata gaps > 10s. APC without livedata support is excluded from cache, but action_state is inherited through skipped time.",
            "grid_ms": int(config["grid_ms"]),
            "apc_alignment": "APC overlays livedata inside segment. Nearest APC is used within tolerance; otherwise continuous sensors are linearly interpolated inside the same APC file and binary sensors use nearest APC.",
            "livedata_alignment": "Nearest livedata only; no livedata linear interpolation.",
            "sensor_source": {"1": "livedata", "2": "apc"},
            "target": "sensor_1..sensor_148 only; target mask and source loss weights are fixed in training code.",
            "action_state": "122-dimensional state from action_default_0530.xlsx, inherited across 2026-03-18..2026-04-27 and reset at configured May 8 timestamp.",
            "evt": "122-dimensional multi-hot events in (timestamp_ms - 110ms, timestamp_ms].",
        },
        "input_counts": {
            "action_events": int(len(action_times)),
            "livedata_rows_valid": int(len(live_times)),
            "livedata_rows_skipped_invalid_mask_1_148": int(skipped_live_invalid),
            "livedata_segments_total": int(len(live_segments)),
            "apc_files": int(len(apc_metas)),
        },
        "output_counts": {
            "segments": int(len(segment_records)),
            "train_segments": int(split_counts["train"]),
            "val_segments": int(split_counts["val"]),
            "total_steps": int(total_steps),
            "total_apc_steps": int(total_apc_steps),
            "total_livedata_steps": int(total_livedata_steps),
        },
        "segments_jsonl": str(segments_jsonl),
    }
    (output_root / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return manifest


def load_config(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))
