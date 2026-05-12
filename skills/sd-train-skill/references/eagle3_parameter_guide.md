# Eagle3 Parameter Guide

## Mode Selection

| Mode | When to use | Trade-off |
| --- | --- | --- |
| `online` | Limited disk, enough GPUs, first experiment | Target model stays resident during training |
| `offline` | Repeated experiments, limited training GPUs, stable dataset | Hidden states can consume very large disk space |

## Recommended Starting Points

- `num_gpus`: use all intended training GPUs; smoke test with 1-2 GPUs first if the environment is new.
- `tp_size`: keep `tp_size <= num_gpus`; increase TP for large target models in online mode.
- `batch_size`: start at 1 for stability.
- `learning_rate`: start at `1e-4`.
- `max_length`: use 4096 for common instruction training; reduce to 2048 when OOM.
- `ttt_length`: start at 7; test 5 for speed and 9 for quality.
- `attention_backend`: start with `sdpa`; use `flex_attention` only when the environment supports it well.
- `target_model_backend`: use `sglang` for online throughput when installed; use `hf` for compatibility.

## OOM Response Order

1. Reduce `max_length`.
2. Reduce `sglang_mem_fraction_static` for online mode if target serving competes for memory.
3. Increase `tp_size` if GPUs are available.
4. Keep `batch_size=1`; use accumulation only after the run is stable.
5. Switch to offline mode if target model residency is the bottleneck.

## Data Recommendations

- Prefer SpecForge conversation JSONL: `id`, `conversations`, `role`, `content`.
- Use `--is-preformatted` only when text already includes the target chat template.
- Use `--train-only-last-turn` for thinking models or data where earlier assistant turns lack desired reasoning traces.
