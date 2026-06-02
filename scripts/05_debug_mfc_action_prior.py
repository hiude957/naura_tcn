from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch

from naura_tcn.evaluation.visualization import (
    choose_default_segments,
    load_model_from_run,
    rollout_trace_segment,
)
from naura_tcn.training.prediction import build_mfc_action_prior


def parse_excluded_indices(config: dict[str, Any], cli_value: str | None) -> np.ndarray:
    if cli_value is None:
        excluded_ids = config.get('exclude_sensor_ids', config.get('rollout_eval', {}).get('exclude_sensor_ids', []))
    elif cli_value.strip() == '':
        excluded_ids = []
    else:
        excluded_ids = [int(item.strip()) for item in cli_value.split(',') if item.strip()]
    return np.asarray([sensor_id - 1 for sensor_id in excluded_ids if 1 <= sensor_id <= 148], dtype=np.int64)


def resolve_segment_paths(cache_root: Path, split: str, values: Sequence[str]) -> list[Path]:
    paths: list[Path] = []
    for value in values:
        candidate = Path(value)
        if candidate.exists():
            paths.append(candidate)
            continue
        if candidate.suffix != '.npz':
            candidate = candidate.with_suffix('.npz')
        candidate = cache_root / split / candidate.name
        if not candidate.exists():
            raise FileNotFoundError(f'Cannot find segment: {value}')
        paths.append(candidate)
    return paths


def load_mfc_map(config: dict[str, Any]) -> list[dict[str, Any]]:
    map_path = Path(config['mfc_action_prior']['map_path'])
    with map_path.open('r', encoding='utf-8') as fp:
        payload = json.load(fp)
    mappings: list[dict[str, Any]] = []
    for item in payload.get('mappings', []):
        action_id = int(item['action_id'])
        for sensor_id in item.get('sensor_ids', []):
            sensor_id = int(sensor_id)
            if 1 <= action_id <= 122 and 1 <= sensor_id <= 148:
                mappings.append({'action_id': action_id, 'sensor_id': sensor_id})
    return mappings


def point_correct_1d(
    pred: np.ndarray,
    true: np.ndarray,
    near_zero_threshold: float,
    rel_threshold: float,
    action: np.ndarray | None = None,
    no_action_idle_offset_correct: bool = True,
    action_threshold: float = 0.005,
    no_action_idle_true_max: float = 0.01,
) -> np.ndarray:
    pred = np.asarray(pred, dtype=np.float32)
    true = np.asarray(true, dtype=np.float32)
    near_zero = (pred < near_zero_threshold) & (true < near_zero_threshold)
    rel = np.full(pred.shape, np.inf, dtype=np.float32)
    denom_ok = np.abs(true) > 0
    rel[denom_ok] = np.abs(pred[denom_ok] - true[denom_ok]) / np.abs(true[denom_ok])
    ok = near_zero | (rel < rel_threshold)
    if no_action_idle_offset_correct and action is not None:
        action = np.asarray(action, dtype=np.float32)
        idle_offset = (action <= action_threshold) & (pred <= near_zero_threshold) & (true <= no_action_idle_true_max)
        ok = ok | idle_offset
    return ok


def mean_or_none(values: np.ndarray) -> float | None:
    if values.size == 0:
        return None
    return float(np.mean(values))


def sum_or_zero(values: np.ndarray) -> float:
    if values.size == 0:
        return 0.0
    return float(np.sum(values))


def change_mask(values: np.ndarray, threshold: float, radius: int) -> np.ndarray:
    changed = np.zeros(values.shape[0], dtype=bool)
    if values.shape[0] <= 1:
        return changed
    points = np.flatnonzero(np.abs(np.diff(values, prepend=values[0])) > threshold)
    for point in points:
        start = max(0, int(point) - radius)
        end = min(values.shape[0], int(point) + radius + 1)
        changed[start:end] = True
    return changed


def summarize_arrays(
    pred: np.ndarray,
    true: np.ndarray,
    action: np.ndarray,
    source: np.ndarray,
    near_zero_threshold: float,
    rel_threshold: float,
    action_threshold: float,
    change_radius: int,
    no_action_idle_offset_correct: bool,
    no_action_idle_true_max: float,
) -> dict[str, Any]:
    model_ok = point_correct_1d(
        pred,
        true,
        near_zero_threshold,
        rel_threshold,
        action=action,
        no_action_idle_offset_correct=no_action_idle_offset_correct,
        action_threshold=action_threshold,
        no_action_idle_true_max=no_action_idle_true_max,
    )
    action_ok = point_correct_1d(
        action,
        true,
        near_zero_threshold,
        rel_threshold,
        action=action,
        no_action_idle_offset_correct=no_action_idle_offset_correct,
        action_threshold=action_threshold,
        no_action_idle_true_max=no_action_idle_true_max,
    )
    idle_offset = (action <= action_threshold) & (pred <= near_zero_threshold) & (true <= no_action_idle_true_max)
    active = action > action_threshold
    idle = ~active
    changed = change_mask(action, action_threshold, change_radius)
    apc = source == 2
    livedata = source == 1
    abs_err = np.abs(pred - true)
    action_abs_err = np.abs(action - true)
    under = np.maximum(true - pred, 0.0)
    over = np.maximum(pred - true, 0.0)
    active_true_sum = sum_or_zero(true[active])
    active_pred_sum = sum_or_zero(pred[active])
    active_action_sum = sum_or_zero(action[active])
    return {
        'count': int(true.size),
        'active_count': int(active.sum()),
        'idle_count': int(idle.sum()),
        'change_count': int(changed.sum()),
        'action_active_count': int((action > action_threshold).sum()),
        'true_active_count': int((true > action_threshold).sum()),
        'idle_offset_count': int(idle_offset.sum()),
        'model_acc': mean_or_none(model_ok),
        'action_acc': mean_or_none(action_ok),
        'active_model_acc': mean_or_none(model_ok[active]),
        'active_action_acc': mean_or_none(action_ok[active]),
        'idle_model_acc': mean_or_none(model_ok[idle]),
        'idle_action_acc': mean_or_none(action_ok[idle]),
        'change_model_acc': mean_or_none(model_ok[changed]),
        'change_action_acc': mean_or_none(action_ok[changed]),
        'apc_model_acc': mean_or_none(model_ok[apc]),
        'apc_action_acc': mean_or_none(action_ok[apc]),
        'livedata_model_acc': mean_or_none(model_ok[livedata]),
        'livedata_action_acc': mean_or_none(action_ok[livedata]),
        'mae': mean_or_none(abs_err),
        'action_mae': mean_or_none(action_abs_err),
        'active_mae': mean_or_none(abs_err[active]),
        'idle_mae': mean_or_none(abs_err[idle]),
        'active_under_mean': mean_or_none(under[active]),
        'idle_over_mean': mean_or_none(over[idle]),
        'true_active_mean': mean_or_none(true[active]),
        'pred_active_mean': mean_or_none(pred[active]),
        'action_active_mean': mean_or_none(action[active]),
        'true_idle_mean': mean_or_none(true[idle]),
        'pred_idle_mean': mean_or_none(pred[idle]),
        'max_idle_pred': None if idle.sum() == 0 else float(np.max(pred[idle])),
        'active_amp_ratio': None if active_true_sum <= 1e-9 else float(active_pred_sum / active_true_sum),
        'action_amp_ratio': None if active_true_sum <= 1e-9 else float(active_action_sum / active_true_sum),
    }


def merge_metric_dicts(items: list[dict[str, Any]]) -> dict[str, Any]:
    if not items:
        return {}
    counts = np.asarray([item['count'] for item in items], dtype=np.float64)
    total = float(counts.sum())
    out: dict[str, Any] = {'segments': len(items), 'count': int(total)}
    for key in items[0]:
        if key in {'count', 'segments'}:
            continue
        values = []
        weights = []
        for item, weight in zip(items, counts):
            value = item.get(key)
            if value is not None:
                values.append(float(value))
                weights.append(float(weight))
        if not values:
            out[key] = None
        elif key.endswith('_count'):
            out[key] = int(sum(float(item.get(key) or 0.0) for item in items))
        else:
            w = np.asarray(weights, dtype=np.float64)
            v = np.asarray(values, dtype=np.float64)
            out[key] = float((v * w).sum() / max(w.sum(), 1e-9))
    return out


def format_value(value: Any) -> str:
    if value is None:
        return 'n/a'
    if isinstance(value, float):
        return f'{value:.6f}'
    return str(value)


def write_report(output_dir: Path, payload: dict[str, Any]) -> None:
    aggregate = payload['aggregate']
    rows = sorted(aggregate, key=lambda item: (item.get('model_acc') if item.get('model_acc') is not None else 2.0, item['sensor_id']))
    lines = [
        '# MFC Action Prior Debug Report',
        '',
        f"- run_id: `{payload['run_id']}`",
        f"- split: `{payload['split']}`",
        f"- checkpoint: `{payload['checkpoint']}`",
        f"- warmup_steps: `{payload['warmup_steps']}`",
        f"- max_steps_per_segment: `{payload['max_steps_per_segment']}`",
        f"- output_dir: `{output_dir}`",
        '',
        '## Worst MFC Sensors',
        '',
        '| action | sensor | model_acc | action_acc | active_acc | idle_acc | amp_ratio | idle_over | active_under | count |',
        '|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|',
    ]
    for item in rows[:20]:
        lines.append(
            '| {action} | {sensor} | {model_acc} | {action_acc} | {active_acc} | {idle_acc} | {amp_ratio} | {idle_over} | {active_under} | {count} |'.format(
                action=item['action_id'],
                sensor=item['sensor_id'],
                model_acc=format_value(item.get('model_acc')),
                action_acc=format_value(item.get('action_acc')),
                active_acc=format_value(item.get('active_model_acc')),
                idle_acc=format_value(item.get('idle_model_acc')),
                amp_ratio=format_value(item.get('active_amp_ratio')),
                idle_over=format_value(item.get('idle_over_mean')),
                active_under=format_value(item.get('active_under_mean')),
                count=item.get('count'),
            )
        )
    lines.extend([
        '',
        '## Notes',
        '',
        '- `action_acc` means directly using mapped `action_state[action_id]` as the sensor prediction.',
        '- `model_acc` is continuous autoregressive rollout prediction accuracy for the MFC sensor.',
        '- `active` means mapped `action_state > threshold`; `idle` is the complement.',
        '- With no-action idle-offset correction enabled, rows with `action_state <= threshold`, `pred <= near_zero_threshold`, and small `true` are treated as correct.',
        '- `idle_over_mean` measures false-positive tendency during idle rows.',
        '- `active_under_mean` measures underprediction during active rows.',
    ])
    (output_dir / 'report.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')


def main() -> None:
    parser = argparse.ArgumentParser(description='Debug all mapped MFC sensors against action prior during continuous rollout.')
    parser.add_argument('--run-dir', type=Path, required=True)
    parser.add_argument('--checkpoint', default='best.pt')
    parser.add_argument('--split', default='val')
    parser.add_argument('--cache-root', type=Path, default=None)
    parser.add_argument('--segments', nargs='*', default=None)
    parser.add_argument('--num-segments', type=int, default=1)
    parser.add_argument('--max-steps', type=int, default=30000)
    parser.add_argument('--exclude-sensor-ids', default=None)
    parser.add_argument('--near-zero-threshold', type=float, default=0.005)
    parser.add_argument('--rel-threshold', type=float, default=0.2)
    parser.add_argument('--action-threshold', type=float, default=0.005)
    parser.add_argument('--change-radius', type=int, default=5)
    parser.add_argument('--no-action-idle-true-max', type=float, default=0.01)
    parser.add_argument('--disable-no-action-idle-offset-correct', action='store_true')
    parser.add_argument('--output-dir', type=Path, default=None)
    parser.add_argument('--device', choices=('auto', 'cuda', 'cpu'), default='auto')
    args = parser.parse_args()

    if args.device == 'auto':
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    else:
        device = torch.device(args.device if args.device == 'cpu' or torch.cuda.is_available() else 'cpu')

    model, config = load_model_from_run(args.run_dir, args.checkpoint, device)
    warmup_steps = int(config['data']['window_steps'])
    cache_root = args.cache_root or Path(config['cache_root'])
    excluded_indices = parse_excluded_indices(config, args.exclude_sensor_ids)
    mfc_prior = build_mfc_action_prior(config, device, target_dim=int(config.get('model', {}).get('target_dim', 148)))
    mappings = load_mfc_map(config)

    if args.segments:
        segment_paths = resolve_segment_paths(cache_root, args.split, args.segments)
    else:
        segment_paths = choose_default_segments(cache_root, args.split, args.num_segments, warmup_steps, args.max_steps)
    if not segment_paths:
        raise FileNotFoundError(f'No segments found under {cache_root / args.split}')

    run_id = config.get('run_id', args.run_dir.name)
    output_dir = args.output_dir or Path('outputs/eval') / f'{run_id}_{args.split}_mfc_action_debug'
    output_dir.mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, Any]] = []
    grouped: dict[tuple[int, int], list[dict[str, Any]]] = defaultdict(list)
    for path in segment_paths:
        trace = rollout_trace_segment(
            model=model,
            path=path,
            warmup_steps=warmup_steps,
            device=device,
            max_steps=args.max_steps,
            excluded_sensor_indices=excluded_indices,
            mfc_prior=mfc_prior,
        )
        with np.load(path) as z:
            action_state = z['action_state'][trace.target_indices]
        for item in mappings:
            action_id = int(item['action_id'])
            sensor_id = int(item['sensor_id'])
            sensor_idx = sensor_id - 1
            action_idx = action_id - 1
            pred = trace.pred[:, sensor_idx]
            true = trace.true[:, sensor_idx]
            action = action_state[:, action_idx].astype(np.float32, copy=False)
            metrics = summarize_arrays(
                pred=pred,
                true=true,
                action=action,
                source=trace.source,
                near_zero_threshold=args.near_zero_threshold,
                rel_threshold=args.rel_threshold,
                action_threshold=args.action_threshold,
                change_radius=args.change_radius,
                no_action_idle_offset_correct=not args.disable_no_action_idle_offset_correct,
                no_action_idle_true_max=args.no_action_idle_true_max,
            )
            row = {
                'segment': path.name,
                'action_id': action_id,
                'sensor_id': sensor_id,
                **metrics,
            }
            rows.append(row)
            grouped[(action_id, sensor_id)].append(metrics)
        print(json.dumps({'event': 'segment_done', 'segment': path.name, 'evaluated_steps': trace.evaluated_steps}, ensure_ascii=False, sort_keys=True))

    aggregate: list[dict[str, Any]] = []
    for (action_id, sensor_id), items in sorted(grouped.items()):
        aggregate.append({'action_id': action_id, 'sensor_id': sensor_id, **merge_metric_dicts(items)})

    fieldnames = sorted({key for row in rows + aggregate for key in row.keys()})
    with (output_dir / 'per_segment_mfc.csv').open('w', newline='', encoding='utf-8') as fp:
        writer = csv.DictWriter(fp, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    with (output_dir / 'aggregate_mfc.csv').open('w', newline='', encoding='utf-8') as fp:
        writer = csv.DictWriter(fp, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(aggregate)

    payload = {
        'run_id': run_id,
        'run_dir': str(args.run_dir),
        'checkpoint': args.checkpoint,
        'split': args.split,
        'cache_root': str(cache_root),
        'device': str(device),
        'warmup_steps': warmup_steps,
        'max_steps_per_segment': args.max_steps,
        'segments': [str(path) for path in segment_paths],
        'near_zero_threshold': args.near_zero_threshold,
        'rel_threshold': args.rel_threshold,
        'action_threshold': args.action_threshold,
        'change_radius': args.change_radius,
        'no_action_idle_offset_correct': not args.disable_no_action_idle_offset_correct,
        'no_action_idle_true_max': args.no_action_idle_true_max,
        'aggregate': aggregate,
    }
    (output_dir / 'summary.json').write_text(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True), encoding='utf-8')
    write_report(output_dir, payload)
    worst = sorted(aggregate, key=lambda item: (item.get('model_acc') if item.get('model_acc') is not None else 2.0, item['sensor_id']))[:8]
    print(json.dumps({'event': 'done', 'output_dir': str(output_dir), 'worst': worst}, ensure_ascii=False, sort_keys=True))


if __name__ == '__main__':
    main()
