---
name: semiconductor-tcn-training
description: Project-local skill for the current TCN semiconductor time-series training project. Use it for project background, raw data semantics, uv environment management, dependency policy, Git/GitHub handling, and early training preparation in this workspace.
---

# Semiconductor TCN Training Project

Use this project-local skill only for the current `TCN` repository. Do not apply it to adjacent projects unless the user explicitly asks to compare or migrate context.

Use this skill when the user asks about project background, data sources, environment setup, uv dependency management, training preparation, Git rules, GitHub synchronization, or how this project should be organized before model training.

Answer in Chinese by default. Keep source names, field names, commands, and package names in English.

Default response order:

1. State the current project goal and which facts are confirmed.
2. Explain the three data sources: `log`, `apc`, and `livedata`.
3. Explain environment and dependency management with `uv`.
4. Explain project directory ownership and experiment-record requirements when training workflow is involved.
5. Explain Git/GitHub rules only when relevant.
6. Separate inherited background from `GRU_TCN` from decisions that must be revalidated in `TCN`.
7. Do not install dependencies, commit, or push unless the user explicitly asks.

Read references as needed:

- Project background and current data scope: [references/project-background.md](references/project-background.md)
- Environment, uv, dependencies, and Git rules: [references/environment-and-git.md](references/environment-and-git.md)
- Directory structure and training records: [references/project-structure.md](references/project-structure.md)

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
- Never modify the user's `uv` download source, mirror, index, `index-url`, `extra-index-url`, registry, or source configuration under any circumstances.
- Use the default `uv` source configuration already present in the environment.
- For dependency install/sync/build commands, set:
  - `UV_CACHE_DIR=/vepfs-mlp2/mlp-public/250259/lyh/uv-cache`
  - `TMPDIR=/vepfs-mlp2/mlp-public/250259/lyh/uv-tmp`
- Do not put `uv-cache`, `uv-tmp`, `.venv/`, datasets, caches, checkpoints, logs, or generated run outputs into Git.
- Keep training workflows decoupled: reusable logic in `src/naura_tcn/`, CLI entry points in `scripts/`, committed configs in `configs/`, and experiment records in `docs/experiments/`.
- Every formal training, important smoke test, cache build, or evaluation should produce a Markdown record under `docs/experiments/`.

When answering:

- Do not assume `GRU_TCN` implementation details are mandatory for this `TCN` project.
- Do not fix action dimensions, sensor dimensions, merge grid, target definition, loss policy, validation protocol, or model architecture before local analysis supports it.
- Treat `GRU_TCN` as background and migration reference, not as a source of binding implementation decisions.
- If asked to prepare code management, first make sure `.gitignore` excludes large data and generated artifacts before staging files.
