from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any


LOSS_LOG_FIELDS = [
    "event",
    "step",
    "train_loss",
    "train_mae",
    "train_bce",
    "train_pair",
    "train_mfc_active",
    "train_mfc_inactive",
    "train_mfc_under",
    "train_mfc_amp_ratio",
    "train_mfc_rel_ok",
    "val_loss",
    "val_mae",
    "val_bce",
    "val_pair",
    "val_mfc_active",
    "val_mfc_inactive",
    "val_mfc_under",
    "val_mfc_amp_ratio",
    "val_mfc_rel_ok",
    "rollout_accuracy",
    "segment_accuracy_mean",
    "evaluated_points",
    "best_val_loss",
    "lr",
    "step_seconds",
    "samples_per_sec",
]

GENERATED_LOG_FILES = ("loss.jsonl", "loss.csv", "run_summary.jsonl")


def dump_jsonl(path: Path, record: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fp:
        fp.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")


def reset_training_logs(log_dir: Path) -> None:
    log_dir.mkdir(parents=True, exist_ok=True)
    for name in GENERATED_LOG_FILES:
        path = log_dir / name
        if path.exists():
            path.unlink()


def compact_loss_record(record: dict[str, Any]) -> dict[str, Any]:
    return {field: record.get(field) for field in LOSS_LOG_FIELDS if field in record}


def dump_loss_log(log_dir: Path, record: dict[str, Any]) -> None:
    log_dir.mkdir(parents=True, exist_ok=True)
    compact = compact_loss_record(record)
    dump_jsonl(log_dir / "loss.jsonl", compact)
    csv_path = log_dir / "loss.csv"
    write_header = not csv_path.exists()
    with csv_path.open("a", encoding="utf-8", newline="") as fp:
        writer = csv.DictWriter(fp, fieldnames=LOSS_LOG_FIELDS)
        if write_header:
            writer.writeheader()
        writer.writerow({field: compact.get(field, "") for field in LOSS_LOG_FIELDS})


def export_loss_logs(metrics_path: Path, log_dir: Path) -> int:
    reset_training_logs(log_dir)
    exported = 0
    best_val = float("inf")
    with metrics_path.open("r", encoding="utf-8") as fp:
        for line in fp:
            if not line.strip():
                continue
            record = json.loads(line)
            event = record.get("event")
            if event == "start":
                dump_jsonl(log_dir / "run_summary.jsonl", record)
                continue
            if event == "val" and "val_loss" in record:
                best_val = min(best_val, float(record["val_loss"]))
                record = {**record, "best_val_loss": best_val}
            if any(field in record for field in LOSS_LOG_FIELDS):
                dump_loss_log(log_dir, record)
                exported += 1
    return exported
