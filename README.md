# SD Train Skill

End-to-end SpecForge Eagle3 training skill for environment checks, dataset validation, length-aware planning, launch orchestration, and evidence-based retries.

![SD Train Skill workflow](assets/sd_train_workflow-v4.png)

## What It Automates

- Checks CUDA, Python, PyTorch, `torchrun`, and SpecForge availability.
- Validates conversation and preformatted datasets, and converts raw ShareGPT when needed.
- Scans token lengths when `--max-length` is omitted and picks a coverage-based default.
- Builds `train_config.json`, `run_train.sh`, and optional `prepare_hidden_states.sh`.
- Runs online first, retries offline with the same `max_length` on OOM, and summarizes the run.
- Produces `recommendations.md`, `summary.md`, and a reproducible run directory.

## Inputs

Required:

- `target_model_path`
- `data_path`
- `output_dir`

Optional:

- `mode` default `online`
- `specforge_path` default `/ossfs/workspace/SpecForge`
- `num_gpus`
- `tp_size`
- `chat_template`
- `draft_model_config`
- `ttt_length`
- `max_length`
- `batch_size`
- `learning_rate`
- `target_model_backend`
- `attention_backend`
- `sglang_mem_fraction_static`
- `run_prepare_data`
- `dataset_name`
- `prepared_data_output`
- `hidden_batch_size`
- `hidden_num_samples`
- `max_num_steps`
- `trust_remote_code`

## Workflow

```mermaid
flowchart LR
  A[Inputs] --> B[Env check]
  B --> C[Dataset check]
  C --> D{ShareGPT raw?}
  D -->|yes| E[Convert]
  D -->|no| F[Ready data]
  E --> F
  F --> G{max_length set?}
  G -->|no| H[Scan lengths]
  G -->|yes| I[Build plan]
  H --> I
  I --> J[Online train]
  J --> K{Online OOM?}
  K -->|no| L[summary.md]
  K -->|yes| M[Offline retry]
  M --> N{Offline OOM?}
  N -->|no| L
  N -->|yes| O[Report evidence]
  O --> P[Tune data / mode / TP / max_length / TTT]
  P --> I
  L --> P
```

## Output Contract

```text
sd_train_run_YYYYMMDD_HHMMSS/
├── env.json
├── data_report.json
├── length_report.json       # when max_length is auto-selected
├── state.json
├── train_config.json
├── recommendations.md
├── run_train.sh
├── preflight_report.json    # before launch
├── prepare_hidden_states.sh   # offline mode only
├── logs/
└── summary.md
```

## Quick Start

Agent prompt:

```text
Use sd-train-skill to train Eagle3 with SpecForge.
Target model: /path/or/hf/model
Raw data: /path/to/data.jsonl
Output dir: /path/to/output
Mode: online
GPUs: 8
Chat template: llama3
```

Manual setup:

```bash
SKILL=/ossfs/workspace/SD-train-skill/skills/sd-train-skill

python $SKILL/scripts/orchestrate.py setup \
  --specforge-path /ossfs/workspace/SpecForge \
  --target-model-path meta-llama/Llama-3.1-8B-Instruct \
  --data-path /path/to/raw_or_sharegpt.jsonl \
  --output-dir /path/to/eagle3-output \
  --mode online \
  --num-gpus 8 \
  --tp-size 1 \
  --chat-template llama3
```

Launch only after confirmation:

```bash
python $SKILL/scripts/preflight.py --run-dir <run_dir>
python $SKILL/scripts/orchestrate.py launch --run-dir <run_dir>
```

## Repository Layout

```text
skills/sd-train-skill/
├── SKILL.md
├── examples/
│   └── minimal_online.md
├── references/
│   ├── eagle3_parameter_guide.md
│   ├── performance_validation.md
│   └── workflow_contract.md
├── scripts/
│   ├── build_training_plan.py
│   ├── check_env.py
│   ├── convert_sharegpt.py
│   ├── data_check.py
│   ├── length_scan.py
│   ├── orchestrate.py
│   ├── preflight.py
│   ├── run_prepare_data.py
│   ├── state.py
│   └── summarize.py
└── templates/
    ├── run_report.md
    └── train_config.schema.json
```

## Notes

- `online` is the default when disk is tight; `offline` is better for repeated experiments on the same data/model.
- If `max_length` is omitted, the selected value is data-driven.
- If online and offline both OOM, reduce `max_length`, lower `ttt_length`, or add GPUs/resources.
- Keep `tp_size <= num_gpus`.
- For two-GPU online large-model runs, `sglang_mem_fraction_static` around `0.75` is a safer starting point.
