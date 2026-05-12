#!/usr/bin/env python3
"""Render a Markdown summary for an SD Train Skill run."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def _read(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}


def _log_findings(path: Path, mode: str) -> list[str]:
    if not path.is_file():
        return []
    text = path.read_text(encoding="utf-8", errors="ignore")[-20000:]
    findings: list[str] = []
    patterns = {
        "RuntimeError": "runtime error detected; inspect the traceback near the end of the log",
        "CUDA out of memory": "CUDA OOM detected; reduce max_length, lower SGLang memory pressure, increase TP, or switch online training to offline mode",
        "Not enough memory": "SGLang memory pool was too small; increase --sglang-mem-fraction-static",
        "Traceback": "Python traceback detected; inspect failing rank and root exception",
        "nan": "possible NaN detected; inspect loss stability and learning rate",
    }
    lower = text.lower()
    for token, message in patterns.items():
        if token.lower() in lower:
            findings.append(message)
    if mode == "online" and "cuda out of memory" in lower:
        findings.append("online OOM follow-up: generate an offline plan and try hidden-state preparation before further reducing quality-critical parameters")
    if mode == "offline" and "cuda out of memory" in lower:
        findings.append("offline OOM follow-up: if hidden-state preparation succeeded, reduce max_length or TTT length because draft training/backward is now the bottleneck")
    if mode == "offline" and "train_hidden_states_path" in text and "cuda out of memory" not in lower:
        findings.append("offline training consumed prepared hidden states")
    if "Loading safetensors checkpoint shards" in text and "Generating train split" in text and not findings:
        findings.append("target model loaded and dataset construction started")
    if "max_steps" in lower or "max_num_steps" in lower:
        findings.append("smoke-step limit was configured for this run")
    return findings


def render(run_dir: str, out: str | None = None) -> str:
    root = Path(run_dir).resolve()
    state = _read(root / "state.json")
    config = _read(root / "train_config.json")
    data_report = _read(root / "data_report.json")
    length_report = _read(root / "length_report.json")
    env = _read(root / "env.json")
    preflight = _read(root / "preflight_report.json")
    artifacts = state.get("artifacts", {})
    lines = [
        "# SD Train Skill Summary",
        "",
        "## Run",
        f"- Run dir: `{root}`",
        f"- Status: `{state.get('status', 'unknown')}`",
        f"- Mode: `{config.get('mode', state.get('mode', 'unknown'))}`",
        f"- Target model: `{state.get('target_model_path', config.get('target_model_path', ''))}`",
        f"- Data: `{config.get('train_data_path', state.get('prepared_data_path') or state.get('original_data_path', ''))}`",
        f"- Output: `{config.get('output_dir', state.get('output_dir', ''))}`",
        "",
        "## Training Command",
        f"- Run: `{artifacts.get('run_train', root / 'run_train.sh')}`",
    ]
    if artifacts.get("prepare_hidden_states"):
        lines.append(f"- Prepare hidden states first: `{artifacts['prepare_hidden_states']}`")
    lines.extend([
        "",
        "## Key Parameters",
        f"- GPUs / TP: `{config.get('num_gpus')}` / `{config.get('tp_size')}`",
        f"- Max length: `{config.get('max_length')}`",
        f"- Batch size: `{config.get('batch_size')}`",
        f"- Learning rate: `{config.get('learning_rate')}`",
        f"- TTT length: `{config.get('ttt_length')}`",
        f"- Chat template: `{config.get('chat_template')}`",
        f"- Target backend: `{config.get('target_model_backend')}`",
    ])
    if length_report:
        stats = length_report.get("stats", {})
        lines.extend([
            "",
            "## Length Scan",
            f"- Auto max length: `{length_report.get('recommended_max_length')}`",
            f"- Coverage target / estimated: `{length_report.get('target_coverage')}` / `{length_report.get('estimated_coverage')}`",
            f"- Rows measured: `{length_report.get('rows_measured')}`",
            f"- P50/P90/P95/P99/Max: `{stats.get('p50')}` / `{stats.get('p90')}` / `{stats.get('p95')}` / `{stats.get('p99')}` / `{stats.get('max')}`",
            f"- Expected truncated samples: `{length_report.get('truncated_samples')}`",
        ])
    lines.extend([
        "",
        "## Data Check",
        f"- Detected schema: `{data_report.get('detected_schema', 'unknown')}`",
        f"- Rows sampled: `{data_report.get('rows_sampled', 0)}`",
        f"- Recommended action: `{data_report.get('recommended_action', 'unknown')}`",
        "",
        "## Environment",
        f"- Torch CUDA: `{env.get('modules', {}).get('torch', {}).get('cuda_available')}`",
        f"- GPU count: `{env.get('modules', {}).get('torch', {}).get('gpu_count')}`",
        f"- torchrun: `{env.get('commands', {}).get('torchrun')}`",
    ])
    warnings = list(state.get("warnings", [])) + list(env.get("warnings", [])) + list(data_report.get("warnings", []))
    if warnings:
        lines.extend(["", "## Warnings"])
        lines.extend(f"- {warning}" for warning in warnings)
    if preflight:
        lines.extend(["", "## Preflight"])
        lines.append(f"- OK: `{preflight.get('ok')}`")
        for error in preflight.get("errors", []):
            lines.append(f"- Error: {error}")
        for warning in preflight.get("warnings", []):
            lines.append(f"- Warning: {warning}")
        for suggestion in preflight.get("suggestions", []):
            lines.append(f"- Suggestion: {suggestion}")
    findings = _log_findings(root / "logs" / "train.log", config.get("mode", state.get("mode", "unknown")))
    if findings:
        lines.extend(["", "## Log Findings"])
        lines.extend(f"- {finding}" for finding in findings)
    lines.extend([
        "",
        "## Validation Next Steps",
        "- Start with a short smoke run using `--max-num-steps 20` if this is a new model/data pair.",
        "- If online mode OOMs after loading the target model, try offline mode next; it trades disk/precompute for lower training-time GPU residency.",
        "- If online and offline both OOM at the selected max_length, report the length distribution and ask whether to reduce max_length or add GPUs/resources.",
        "- Inspect `logs/train.log` for OOM, data span, and loss stability issues.",
        "- After training, run SpecForge benchmark scripts or your serving stack to measure acceptance length and throughput.",
    ])
    text = "\n".join(lines) + "\n"
    out_path = Path(out) if out else root / "summary.md"
    out_path.write_text(text, encoding="utf-8")
    return str(out_path)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--out", default="")
    args = parser.parse_args()
    print(json.dumps({"summary": render(args.run_dir, args.out or None)}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
