from __future__ import annotations

import argparse
from pathlib import Path

from naura_tcn.data.build_110ms_cache import build_cache, load_config


def main() -> None:
    parser = argparse.ArgumentParser(description="Build 110ms mixed APC/livedata/action cache.")
    parser.add_argument("--config", required=True, help="Path to JSON config.")
    args = parser.parse_args()
    manifest = build_cache(load_config(Path(args.config)))
    print("cache built")
    print("segments", manifest["output_counts"]["segments"])
    print("train_segments", manifest["output_counts"]["train_segments"])
    print("val_segments", manifest["output_counts"]["val_segments"])
    print("total_steps", manifest["output_counts"]["total_steps"])
    print("total_apc_steps", manifest["output_counts"]["total_apc_steps"])
    print("total_livedata_steps", manifest["output_counts"]["total_livedata_steps"])
    print("manifest", manifest["segments_jsonl"])


if __name__ == "__main__":
    main()
