from __future__ import annotations

import argparse
from pathlib import Path

from naura_tcn.training.logging import export_loss_logs


def main() -> None:
    parser = argparse.ArgumentParser(description="Export compact loss logs from a run metrics.jsonl file.")
    parser.add_argument("--run-id", default=None, help="Run id under runs/<run-id>.")
    parser.add_argument("--run-dir", default=None, type=Path, help="Explicit run directory containing metrics.jsonl.")
    parser.add_argument("--runs-root", default=Path("runs"), type=Path)
    parser.add_argument("--log-root", default=Path("logs"), type=Path)
    args = parser.parse_args()

    if args.run_dir is None and args.run_id is None:
        raise SystemExit("Provide --run-id or --run-dir")

    run_dir = args.run_dir or args.runs_root / str(args.run_id)
    run_id = run_dir.name
    metrics_path = run_dir / "metrics.jsonl"
    if not metrics_path.exists():
        raise FileNotFoundError(metrics_path)

    log_dir = args.log_root / run_id
    exported = export_loss_logs(metrics_path, log_dir)
    print(f"exported={exported} log_dir={log_dir}")


if __name__ == "__main__":
    main()
