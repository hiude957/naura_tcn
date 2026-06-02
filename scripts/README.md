# Scripts

This directory contains command-line entry points. Keep reusable logic in `src/naura_tcn/`; scripts should parse arguments, load config, call package code, and write outputs.

Current scripts:

1. `01_build_110ms_cache.py` - build 110ms mixed APC/livedata/action cache from raw data and config.
2. `02_train_tcn.py` - train the gated TCN from cache and write run outputs plus `logs/<run_id>/loss.*`.
3. `03_export_loss_logs.py` - rebuild compact loss logs from an existing `runs/<run_id>/metrics.jsonl`.
4. `04_visualize_rollout.py` - visualize continuous autoregressive rollout traces against true sensor values.
5. `05_debug_mfc_action_prior.py` - debug all mapped MFC sensors against action baseline during continuous autoregressive rollout.

Recommended command pattern:

```bash
UV_CACHE_DIR=/vepfs-mlp2/mlp-public/250259/lyh/uv-cache \
TMPDIR=/vepfs-mlp2/mlp-public/250259/lyh/uv-tmp \
uv run python scripts/<script>.py --config configs/<path>.json
```

Do not modify the user's uv download source. Use the default source configuration already present in the environment.
