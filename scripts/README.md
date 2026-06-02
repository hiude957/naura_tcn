# Scripts

This directory contains command-line entry points. Keep reusable logic in `src/naura_tcn/`; scripts should parse arguments, load config, call package code, and write outputs.

Recommended script order:

1. `01_profile_data.py` - scan `log`, `apc`, and `livedata` coverage, sampling gaps, masks, and action distribution.
2. `02_build_training_data.py` - build audit data, branch caches, and manifests from config.
3. `03_train_tcn.py` - train a TCN model from a cache and training config.
4. `04_eval_autoregressive.py` - run rollout evaluation and grouped metrics.
5. `05_new_experiment_note.py` - generate a Markdown experiment record from run artifacts.

Run scripts with `uv run`, using the project cache and temp directories documented in `.agents/skills/semiconductor-tcn-training/references/environment-and-git.md`.
