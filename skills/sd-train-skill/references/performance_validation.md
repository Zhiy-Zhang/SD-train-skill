# Performance Validation

After training, validate both model quality and serving performance.

## Minimum Checks

- Confirm checkpoints exist under `output_dir`.
- Review `logs/train.log` for OOM, NaN loss, malformed samples, and distributed timeout.
- Compare train/eval loss if evaluation data is available.
- Run downstream speculative decoding benchmarks from SpecForge or the deployment stack.

## Useful Metrics

- Acceptance length / accepted tokens per step.
- End-to-end decoding throughput.
- Latency percentile at target batch sizes.
- Quality regression on domain-specific prompts.

## Suggested Loop

1. Smoke train for 20-100 steps.
2. Full train with conservative parameters.
3. Benchmark acceptance and throughput.
4. Tune `ttt_length`, `max_length`, data filtering, and checkpoint selection.
