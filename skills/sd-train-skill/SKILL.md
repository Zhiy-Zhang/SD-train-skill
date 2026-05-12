---
name: sd-train-skill
description: End-to-end SpecForge Eagle3 training skill. Use when the user wants to train, prepare, validate, launch, or tune an Eagle3 draft model with SpecForge, including online/offline training, TTT settings, ShareGPT data conversion, hidden-state preparation, torchrun command generation, and post-training validation planning.
---

# SpecForge Eagle3 Training Skill

## What This Skill Does

Given a target model, dataset path, output directory, and a small set of training preferences, this skill prepares a reproducible SpecForge Eagle3 training run.

It handles:
- Environment inspection.
- Dataset schema checks.
- Optional raw ShareGPT conversion.
- Optional SpecForge `prepare_data.py` processing.
- Online or offline Eagle3 training command generation.
- Parameter recommendations.
- Optional launch and summary generation.

## Required Inputs

Ask once, briefly, if any required value is missing:

1. `target_model_path` — local model path or Hugging Face model id.
2. `data_path` — JSONL/JSON dataset path.
3. `output_dir` — where Eagle3 checkpoints should be saved.
4. `mode` — `online` or `offline`. Default to `online` when the user is unsure.

Useful optional inputs:
- `specforge_path` — defaults to `/ossfs/workspace/SpecForge`.
- `num_gpus` — defaults to detected GPU count, then 1.
- `tp_size` — defaults to 1.
- `chat_template` — infer from model id when possible; otherwise default `llama3`.
- `draft_model_config` — infer from SpecForge `configs/` when possible.
- `ttt_length` — default 7.
- `max_length` — if omitted, scan dataset token lengths and auto-select a value from the distribution; use explicit value only when the user wants to override.
- `batch_size` — default 1.
- `learning_rate` — default `1e-4`.
- `target_model_backend` — default `sglang`.
- `attention_backend` — default `sdpa` for broad compatibility.
- `sglang_mem_fraction_static` — default `0.75` for online two-GPU large-model runs; lower only when training memory, not SGLang KV/memory-pool init, is the bottleneck.

## Workflow

```mermaid
flowchart TD
  A[Collect required inputs] --> B[check_env.py]
  B --> C[env.json]
  C --> D[data_check.py]
  D --> E[data_report.json]
  E --> F{Schema status}
  F -->|conversation/preformatted| H[Training data path]
  F -->|raw ShareGPT| G[convert_sharegpt.py]
  G --> H
  H --> I{Use SpecForge prepare_data?}
  I -->|yes| J[run_prepare_data.py]
  I -->|no| K{max_length specified?}
  J --> K
  K -->|no| L[length_scan.py]
  L --> M[length_report.json + selected max_length]
  K -->|yes| N[use provided max_length]
  M --> O[build_training_plan.py]
  N --> O
  O --> P[train_config.json + run_train.sh + recommendations.md]
  P --> Q{First launch mode}
  Q -->|online| R[online run_train.sh]
  Q -->|offline| S[prepare_hidden_states.sh]
  S --> T[offline run_train.sh]
  R --> U{Online OOM?}
  U -->|yes| V[retry offline with same max_length]
  V --> S
  U -->|no| W[summarize.py]
  T --> X{Offline OOM?}
  X -->|no| W
  X -->|yes| Y[report evidence: length distribution + failure points]
  Y --> Z{User decision}
  Z -->|reduce max_length / ttt_length| O
  Z -->|add GPUs/resources| O
  W --> AA[summary.md + validation evidence]
  AA --> AB{Need another iteration?}
  AB -->|yes: tune data / mode / TP / max length / TTT| O
  AB -->|no| AC[ready for release or deployment validation]
```

```text
0. check_env.py             -> env.json
1. data_check.py            -> data_report.json
2. optional convert         -> converted/<name>_sharegpt.jsonl
3. optional run_prepare_data.py -> SpecForge-prepared JSONL
4. length_scan.py if max_length omitted -> length_report.json
5. build_training_plan.py   -> train_config.json, run scripts, recommendations
6. preflight.py             -> preflight_report.json before launch
7. optional launch          -> logs/train.log, launch metadata
8. summarize.py             -> summary.md with warnings/log findings
```

## Iteration Principle

This skill is a closed-loop workflow, not a one-shot launcher. Every run should preserve enough evidence to inform the next run:

1. Prepare environment and data evidence.
2. Generate a conservative training plan.
3. Launch only after user confirmation.
4. Summarize logs, warnings, artifacts, and validation next steps.
5. If online training OOMs after the target model loads, generate an offline plan next before aggressively reducing quality-critical parameters.
6. If quality or performance is insufficient, adjust data, mode, `tp_size`, `max_length`, `ttt_length`, backend, or training budget, then regenerate the plan.

## Step 0 — Environment Check

```bash
python <skill>/scripts/check_env.py \
  --specforge-path /ossfs/workspace/SpecForge \
  --out ./env.json
```

Warn the user if:
- No CUDA GPU is detected.
- `torchrun` is missing.
- SpecForge scripts are missing.
- PyTorch is CPU-only.
- `sglang` is missing while backend is `sglang`.

## Step 1 — Dataset Check

```bash
python <skill>/scripts/data_check.py \
  --data-path ./data.jsonl \
  --out ./data_report.json
```

Supported schemas:
- SpecForge conversation: `{"id": ..., "conversations": [{"role": "user|assistant", "content": ...}]}`
- ShareGPT raw: `{"id": ..., "conversations": [{"from": "human|gpt|system", "value": ...}]}`
- Preformatted: `{"id": ..., "text": ...}`

If schema is raw ShareGPT, convert before training.

## Step 2 — Optional SpecForge Data Preparation

When the user wants the same flow as daily SpecForge usage, run:

```bash
python <skill>/scripts/run_prepare_data.py \
  --specforge-path /ossfs/workspace/SpecForge \
  --dataset sharegpt \
  --data-path ./converted.jsonl \
  --output-path ./prepared_data
```

`orchestrate.py setup --run-prepare-data` performs this automatically.

## Step 2.5 — Automatic Length Selection

When the user does not specify `max_length`, scan token lengths with the target tokenizer and choose the smallest standard length that covers the configured percentile of the sampled data.

```bash
python <skill>/scripts/length_scan.py \
  --data-path ./train.jsonl \
  --target-model-path <model> \
  --chat-template qwen \
  --target-coverage 95 \
  --max-cap 12288 \
  --out ./length_report.json
```

Default policy: target P95 coverage, cap at 12288, and record P50/P90/P95/P99/max plus expected truncated-sample count. The selected value is used for online first; if online OOMs, try offline at the same value before asking the user to reduce length or add resources.

## Step 3 — Build Training Plan

```bash
python <skill>/scripts/build_training_plan.py \
  --state ./state.json \
  --mode online \
  --target-model-path <model> \
  --data-path <prepared.jsonl> \
  --output-dir <output> \
  --num-gpus 8 \
  --tp-size 1 \
  --chat-template llama3
```

This creates:
- `train_config.json`
- `run_train.sh`
- `prepare_hidden_states.sh` for offline mode
- `recommendations.md`

## Step 4 — Launch Only After User Confirmation

Training can be expensive. Do not run `launch` unless the user explicitly asks.

```bash
python <skill>/scripts/preflight.py --run-dir <run_dir>
python <skill>/scripts/orchestrate.py launch --run-dir <run_dir>
```

For a closed-loop smoke run, allow automatic online-to-offline recovery on CUDA OOM:

```bash
python <skill>/scripts/orchestrate.py launch \
  --run-dir <online_run_dir> \
  --auto-offline-on-oom \
  --hidden-batch-size 1
```

This preserves the same selected `max_length` in the offline retry. If offline also fails, finalize both summaries and ask the user to choose between reducing `max_length`, lowering `ttt_length`, or adding GPUs/resources.

Preflight blocks hard failures and reports soft warnings for GPU count, `tp_size`, visible CUDA memory, dataset readiness, disk space, model-size estimate, and SGLang memory-pool sizing. For the merchant 57GiB Qwen example on 2xH20, `--sglang-mem-fraction-static 0.25` failed during SGLang memory initialization; `0.75` loaded the target model and reached dataset construction.

## Step 5 — Final Summary

```bash
python <skill>/scripts/orchestrate.py finalize --run-dir <run_dir>
```

If `summary.md` reports an online CUDA OOM, the next closed-loop action is to try offline with the same selected `max_length`:

```bash
python <skill>/scripts/orchestrate.py setup \
  --mode offline \
  --hidden-batch-size 1 \
  --max-num-steps 1 \
  ...same model/data/output parameters...
python <skill>/scripts/orchestrate.py launch --run-dir <offline_run_dir> --prepare-hidden-states
```

Offline is not a fallback after all other reductions; it is the first mode switch to evaluate when online OOMs because it removes target-model residency from the training step at the cost of hidden-state disk/precompute.

If offline also OOMs at the same `max_length`, stop and report the evidence: length distribution, chosen `max_length`, online failure point, offline hidden-state status, offline failure point, and options (`reduce max_length`, lower `ttt_length`, add GPUs/resources`, or change attention/training implementation`).

## Parameter Guidance

Read `references/eagle3_parameter_guide.md` before generating recommendations. Key defaults:

- Prefer `online` when disk is limited and enough GPUs are available.
- Prefer `offline` when repeated experiments share the same target model/data and disk is sufficient.
- Keep `batch_size=1` initially; scale with gradient accumulation if needed.
- Start with `ttt_length=7`; try 5 for speed or 9 for quality exploration.
- Use `tp_size <= num_gpus`; for online large models, increase `tp_size` before increasing batch size.
- For two-GPU online smoke tests on large Qwen-style models, use `tp_size=2`, `batch_size=1`, `ttt_length=5`, `max_length=4096`, `max_num_steps=1..20`, and `sglang_mem_fraction_static=0.75` before scaling context length or dataset size.
- Treat `max_length=12288` on 2xH20 as a long-context experiment, not the first smoke baseline; in the merchant example it loaded model/data but OOMed on the first draft forward pass.
- When that online long-context OOM happens, try offline with `hidden_batch_size=1` and a small sample/max-step smoke before deciding to lower `max_length`.
- If offline hidden-state preparation succeeds but offline training still OOMs, the target-model residency problem is solved and the draft training/backward path is the bottleneck; reduce `max_length` next, then consider lower `ttt_length`.
- Do not default blindly to 4096 when `max_length` is omitted; derive it from `length_report.json` so the initial plan preserves enough data coverage.

## Output Contract

Every run directory must contain:

```text
env.json
data_report.json
state.json
train_config.json
recommendations.md
run_train.sh
preflight_report.json before/after launch preflight
summary.md after finalize
```

Offline mode must also contain `prepare_hidden_states.sh`.
