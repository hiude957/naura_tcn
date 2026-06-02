from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch

from naura_tcn.training.prediction import build_mfc_action_prior

from naura_tcn.evaluation.visualization import (
    choose_default_segments,
    load_model_from_run,
    plot_trace,
    rollout_trace_segment,
    summarize_trace,
)


DEFAULT_SENSOR_IDS = (1, 2, 4, 8, 14, 16, 23, 24, 26, 30, 36, 38)


def parse_sensor_ids(value: str | None) -> list[int]:
    if not value:
        return list(DEFAULT_SENSOR_IDS)
    out: list[int] = []
    for item in value.split(','):
        item = item.strip()
        if item:
            out.append(int(item))
    return out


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


def filtered_sensor_ids(sensor_ids: Sequence[int], excluded_indices: np.ndarray) -> list[int]:
    excluded = {int(idx) + 1 for idx in excluded_indices.tolist()}
    return [int(sensor_id) for sensor_id in sensor_ids if 1 <= int(sensor_id) <= 148 and int(sensor_id) not in excluded]


def worst_sensor_ids(summary: dict[str, Any], excluded_indices: np.ndarray, count: int) -> list[int]:
    excluded = {int(idx) + 1 for idx in excluded_indices.tolist()}
    ranked: list[tuple[float, int]] = []
    for idx, value in enumerate(summary['per_sensor_accuracy'], start=1):
        if idx in excluded or value is None:
            continue
        ranked.append((float(value), idx))
    ranked.sort(key=lambda item: (item[0], item[1]))
    return [sensor_id for _, sensor_id in ranked[:count]]


def aggregate_summary(items: list[dict[str, Any]]) -> dict[str, Any]:
    total_points = sum(int(item['evaluated_points']) for item in items)
    if total_points:
        rollout_accuracy = sum(float(item['rollout_accuracy']) * int(item['evaluated_points']) for item in items) / total_points
    else:
        rollout_accuracy = None
    source_totals = {'1': 0, '2': 0}
    source_weighted = {'1': 0.0, '2': 0.0}
    for item in items:
        eval_sensor_count = int(item['evaluated_points']) // max(int(item['evaluated_steps']), 1)
        for key, step_key in (('1', 'livedata_steps'), ('2', 'apc_steps')):
            steps = int(item[step_key])
            acc = item['source_accuracy'].get(key)
            if acc is not None and steps:
                points = steps * eval_sensor_count
                source_totals[key] += points
                source_weighted[key] += float(acc) * points
    source_accuracy = {
        key: (source_weighted[key] / source_totals[key] if source_totals[key] else None)
        for key in ('1', '2')
    }
    return {
        'segments': len(items),
        'evaluated_points': int(total_points),
        'rollout_accuracy': rollout_accuracy,
        'source_accuracy': source_accuracy,
    }


def write_report(output_dir: Path, payload: dict[str, Any]) -> None:
    lines = [
        '# Rollout Visualization Report',
        '',
        f"- run_id: `{payload['run_id']}`",
        f"- split: `{payload['split']}`",
        f"- checkpoint: `{payload['checkpoint']}`",
        f"- warmup_steps: `{payload['warmup_steps']}`",
        f"- max_steps_per_segment: `{payload['max_steps_per_segment']}`",
        f"- output_dir: `{output_dir}`",
        '',
        '## Aggregate',
        '',
        '| metric | value |',
        '|---|---:|',
        f"| segments | {payload['aggregate']['segments']} |",
        f"| evaluated_points | {payload['aggregate']['evaluated_points']} |",
        f"| rollout_accuracy | {payload['aggregate']['rollout_accuracy']:.6f} |" if payload['aggregate']['rollout_accuracy'] is not None else '| rollout_accuracy | n/a |',
        f"| livedata_accuracy | {payload['aggregate']['source_accuracy']['1']:.6f} |" if payload['aggregate']['source_accuracy']['1'] is not None else '| livedata_accuracy | n/a |',
        f"| apc_accuracy | {payload['aggregate']['source_accuracy']['2']:.6f} |" if payload['aggregate']['source_accuracy']['2'] is not None else '| apc_accuracy | n/a |',
        '',
        '## Segments',
        '',
        '| segment | steps | live | apc | acc | live_acc | apc_acc | selected plot | worst plot |',
        '|---|---:|---:|---:|---:|---:|---:|---|---|',
    ]
    for item in payload['segments_detail']:
        live_acc = item['source_accuracy'].get('1')
        apc_acc = item['source_accuracy'].get('2')
        lines.append(
            '| {segment} | {steps} | {live} | {apc} | {acc:.6f} | {live_acc} | {apc_acc} | {selected} | {worst} |'.format(
                segment=item['segment'],
                steps=item['evaluated_steps'],
                live=item['livedata_steps'],
                apc=item['apc_steps'],
                acc=float(item['rollout_accuracy']),
                live_acc='n/a' if live_acc is None else f'{float(live_acc):.6f}',
                apc_acc='n/a' if apc_acc is None else f'{float(apc_acc):.6f}',
                selected=f"[{Path(item['selected_plot']).name}]({Path(item['selected_plot']).name})",
                worst=f"[{Path(item['worst_plot']).name}]({Path(item['worst_plot']).name})",
            )
        )
    lines.extend(['', '## Notes', '', '- Curves are continuous autoregressive rollout traces.', '- Each segment is warmed up once at the beginning, then sensor input is fed back from model predictions.', '- Sensor source shading: blue is livedata, orange is APC.'])
    (output_dir / 'report.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')


def main() -> None:
    parser = argparse.ArgumentParser(description='Visualize continuous autoregressive rollout against true sensors.')
    parser.add_argument('--run-dir', type=Path, default=Path('runs/20260602_tcn_a100_batch1024_v1'))
    parser.add_argument('--checkpoint', default='best.pt')
    parser.add_argument('--split', default='train')
    parser.add_argument('--cache-root', type=Path, default=None)
    parser.add_argument('--segments', nargs='*', default=None)
    parser.add_argument('--num-segments', type=int, default=3)
    parser.add_argument('--max-steps', type=int, default=30000)
    parser.add_argument('--sensor-ids', default=None, help='Comma separated 1-based sensor ids for the selected plot.')
    parser.add_argument('--worst-count', type=int, default=8)
    parser.add_argument('--max-plot-points', type=int, default=5000)
    parser.add_argument('--exclude-sensor-ids', default=None, help='Comma separated 1-based ids; empty string disables exclusions.')
    parser.add_argument('--output-dir', type=Path, default=None)
    parser.add_argument('--device', choices=('auto', 'cuda', 'cpu'), default='auto')
    args = parser.parse_args()

    if args.device == 'auto':
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    else:
        device = torch.device(args.device if args.device == 'cpu' or torch.cuda.is_available() else 'cpu')

    model, config = load_model_from_run(args.run_dir, args.checkpoint, device)
    warmup_steps = int(config['data']['window_steps'])
    mfc_prior = build_mfc_action_prior(config, device, target_dim=int(config.get('model', {}).get('target_dim', 148)))
    cache_root = args.cache_root or Path(config['cache_root'])
    excluded_indices = parse_excluded_indices(config, args.exclude_sensor_ids)
    selected_sensor_ids = filtered_sensor_ids(parse_sensor_ids(args.sensor_ids), excluded_indices)

    if args.segments:
        segment_paths = resolve_segment_paths(cache_root, args.split, args.segments)
    else:
        segment_paths = choose_default_segments(cache_root, args.split, args.num_segments, warmup_steps, args.max_steps)
    if not segment_paths:
        raise FileNotFoundError(f'No segments found under {cache_root / args.split}')

    run_id = config.get('run_id', args.run_dir.name)
    output_dir = args.output_dir or Path('outputs/eval') / f'{run_id}_{args.split}_rollout_visual'
    output_dir.mkdir(parents=True, exist_ok=True)

    details: list[dict[str, Any]] = []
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
        summary = summarize_trace(trace, excluded_indices)
        selected_plot = output_dir / f'{path.stem}_selected.png'
        plot_trace(
            trace,
            selected_sensor_ids,
            selected_plot,
            title=f'{path.stem} selected sensors, continuous rollout',
            max_points=args.max_plot_points,
        )
        worst_ids = worst_sensor_ids(summary, excluded_indices, args.worst_count)
        worst_plot = output_dir / f'{path.stem}_worst.png'
        plot_trace(
            trace,
            worst_ids,
            worst_plot,
            title=f'{path.stem} worst sensors by rollout accuracy',
            max_points=args.max_plot_points,
        )
        summary['selected_sensor_ids'] = selected_sensor_ids
        summary['worst_sensor_ids'] = worst_ids
        summary['selected_plot'] = str(selected_plot)
        summary['worst_plot'] = str(worst_plot)
        details.append(summary)
        print(json.dumps({
            'segment': path.name,
            'evaluated_steps': summary['evaluated_steps'],
            'rollout_accuracy': summary['rollout_accuracy'],
            'source_accuracy': summary['source_accuracy'],
            'selected_plot': str(selected_plot),
            'worst_plot': str(worst_plot),
        }, ensure_ascii=False, sort_keys=True))

    payload = {
        'run_id': run_id,
        'run_dir': str(args.run_dir),
        'checkpoint': args.checkpoint,
        'split': args.split,
        'cache_root': str(cache_root),
        'device': str(device),
        'warmup_steps': warmup_steps,
        'max_steps_per_segment': args.max_steps,
        'excluded_sensor_ids': [int(idx) + 1 for idx in excluded_indices.tolist()],
        'aggregate': aggregate_summary(details),
        'segments_detail': details,
    }
    (output_dir / 'summary.json').write_text(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True), encoding='utf-8')
    write_report(output_dir, payload)
    print(json.dumps({'event': 'done', 'output_dir': str(output_dir), 'aggregate': payload['aggregate']}, ensure_ascii=False, sort_keys=True))


if __name__ == '__main__':
    main()
