# Configs

Store committed experiment configs here. Runtime outputs should copy the resolved config into `runs/<run_id>/config.snapshot.*` so each run is reproducible.

Recommended layout:

- `configs/data/` - data profiling and cache-building configs.
- `configs/train/` - model and training configs.
- `configs/eval/` - autoregressive evaluation configs.

Do not store local secrets, host-specific paths, or one-off temporary settings in committed configs. Use `*.local.json`, `*.local.yaml`, or `*.local.yml` for local-only files; these are ignored by Git.
