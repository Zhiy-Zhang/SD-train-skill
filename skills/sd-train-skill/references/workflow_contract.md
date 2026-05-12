# Workflow Contract

The skill separates deterministic scripting from agent judgement.

## Deterministic Scripts

- `check_env.py`: records environment facts and warnings.
- `data_check.py`: validates dataset schemas.
- `convert_sharegpt.py`: converts raw ShareGPT rows to SpecForge conversations.
- `build_training_plan.py`: writes reproducible config and shell scripts.
- `orchestrate.py`: runs setup, launch, and finalization.
- `summarize.py`: renders `summary.md`.

## Agent Responsibilities

- Choose online/offline mode when the user is unsure.
- Explain warnings and propose safer parameters.
- Avoid launching expensive training unless the user explicitly asks.
- Recommend smoke tests before full training.
- Preserve generated artifacts for reproducibility.

## Artifact Requirements

Every setup run should produce `env.json`, `data_report.json`, `state.json`, `train_config.json`, `run_train.sh`, `recommendations.md`, and `summary.md`.
