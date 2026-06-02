---
name: semiconductor-tcn-training
description: Project-local skill for the current TCN semiconductor time-series training project. Use it for project background, raw data semantics, uv environment management, dependency policy, Git/GitHub handling, training preparation, and continuous autoregressive model evaluation criteria in this workspace.
---

# Semiconductor TCN Training Project

Use this project-local skill only for the current `TCN` repository. Do not apply it to adjacent projects unless the user explicitly asks to compare or migrate context.

Use this skill when the user asks about project background, data sources, environment setup, uv dependency management, training preparation, TCN training/evaluation, continuous autoregressive rollout criteria, Git rules, GitHub synchronization, or how this project should be organized before model training.

Answer in Chinese by default. Keep source names, field names, commands, and package names in English.

Default response order:

1. State the current project goal and which facts are confirmed.
2. Explain the three data sources: `log`, `apc`, and `livedata`.
3. Explain environment and dependency management with `uv`.
4. Explain project directory ownership and experiment-record requirements when training workflow is involved.
5. Explain the continuous autoregressive evaluation standard when model training or evaluation is involved.
6. Explain Git/GitHub rules only when relevant.
7. Separate inherited background from `GRU_TCN` from decisions that must be revalidated in `TCN`.
8. Do not commit or push unless the user explicitly asks. Missing Python dependencies may be installed autonomously with `uv` when needed to complete the current task, following the hard environment rules.

Read references as needed:

- Project background and current data scope: [references/project-background.md](references/project-background.md)
- Environment, uv, dependencies, and Git rules: [references/environment-and-git.md](references/environment-and-git.md)
- Directory structure and training records: [references/project-structure.md](references/project-structure.md)
- Model rollout and evaluation criteria: [references/model-evaluation.md](references/model-evaluation.md)

Current confirmed facts:

- The current repository path is `/vepfs-mlp2/mlp-public/250259/TCN`.
- The current repo is a new `main` branch with no commits yet.
- The current remote is `git@github.com:hiude957/naura_tcn.git`.
- The current repo currently contains raw `dataset/` data and `.git/`.
- The dataset is organized by date, with `log/` and `sensor/` subdirectories.
- `sensor/` contains `apc_*` and `livedata_*` files.
- Data dates observed locally span `2026-03-18` through `2026-05-11`.
- The machine currently has an `NVIDIA A100-SXM4-80GB` GPU and `Intel(R) Xeon(R) Platinum 8362 CPU @ 2.80GHz`.
- `uv` is available locally.

Hard environment rules:

- Always use `uv` for Python dependency and command execution workflows when possible.
- If a required Python package is missing while working, install it autonomously with `uv` when needed for the current task. Use `uv add <package>` for project dependencies and keep `pyproject.toml`/`uv.lock` as the reproducible environment record.
- Never modify the user's `uv` download source, mirror, index, `index-url`, `extra-index-url`, registry, or source configuration under any circumstances.
- Use the default `uv` source configuration already present in the environment.
- For dependency install/sync/build commands, set:
  - `UV_CACHE_DIR=/vepfs-mlp2/mlp-public/250259/lyh/uv-cache`
  - `TMPDIR=/vepfs-mlp2/mlp-public/250259/lyh/uv-tmp`
- Do not put `uv-cache`, `uv-tmp`, `.venv/`, datasets, caches, checkpoints, logs, or generated run outputs into Git.
- Keep training workflows decoupled: reusable logic in `src/naura_tcn/`, CLI entry points in `scripts/`, committed configs in `configs/`, and experiment records in `docs/experiments/`.
- Every formal training, important smoke test, cache build, or evaluation should produce a Markdown record under `docs/experiments/`.

Hard model evaluation rules:

- Use continuous autoregressive rollout as the primary rule for judging model running quality.
- Evaluate every segment independently; each segment gets exactly one warmup at the beginning.
- After warmup, roll through the whole segment autoregressively. Do not teacher-force target sensor values or re-warmup inside the segment.
- Treat one evaluated point as one target sensor value at one grid timestamp.
- A point is correct when both `pred` and `true` are below `0.005`, or when the relative error is below `0.2`.
- Implement relative error as `abs(pred - true) / abs(true) < 0.2` after handling the near-zero rule, unless the user explicitly asks for signed error.
- For mapped MFC sensors only, apply the user-approved no-action idle-offset exception: if mapped `action_state <= 0.005`, `pred <= 0.005`, and `true <= 0.01`, treat the point as correct and record that this exception was enabled.
- Record rollout accuracy, warmup length, evaluated segments, evaluated point count, source/sensor breakdowns, and whether MFC idle-offset correction was enabled in `docs/experiments/` for every formal evaluation.

When answering:

- Do not assume `GRU_TCN` implementation details are mandatory for this `TCN` project.
- Do not fix action dimensions, sensor dimensions, merge grid, target definition, loss policy, validation protocol, or model architecture before local analysis supports it.
- Treat `GRU_TCN` as background and migration reference, not as a source of binding implementation decisions.
- If asked to prepare code management, first make sure `.gitignore` excludes large data and generated artifacts before staging files.
