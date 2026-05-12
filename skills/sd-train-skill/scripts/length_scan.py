#!/usr/bin/env python3
"""Scan token length distribution and recommend max_length for SpecForge Eagle3."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

ROLE_MAP = {"human": "user", "gpt": "assistant", "assistant": "assistant", "user": "user", "system": "system"}
CANDIDATES = [1024, 2048, 4096, 8192, 12288, 16384, 32768]


def _iter_rows(path: Path, limit: int | None):
    count = 0
    if path.suffix.lower() == ".jsonl":
        with path.open("r", encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                yield json.loads(line)
                count += 1
                if limit and count >= limit:
                    return
    else:
        data = json.loads(path.read_text(encoding="utf-8"))
        rows = data if isinstance(data, list) else [data]
        for row in rows[:limit]:
            yield row


def _row_text(row: dict[str, Any], tokenizer, chat_template: str) -> str:
    if isinstance(row.get("text"), str):
        return row["text"]
    conversations = row.get("conversations") or []
    messages = []
    for msg in conversations:
        if not isinstance(msg, dict):
            continue
        role = msg.get("role") or ROLE_MAP.get(msg.get("from"))
        content = msg.get("content") if "content" in msg else msg.get("value")
        if role and isinstance(content, str):
            messages.append({"role": role, "content": content})
    if not messages:
        return ""
    try:
        return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
    except Exception:
        parts = []
        for msg in messages:
            parts.append(f"<{msg['role']}>\n{msg['content']}\n")
        return "".join(parts)


def _percentile(values: list[int], pct: float) -> int:
    if not values:
        return 0
    ordered = sorted(values)
    index = min(len(ordered) - 1, math.ceil((pct / 100.0) * len(ordered)) - 1)
    return ordered[index]


def _candidate_at_least(value: int, cap: int) -> int:
    for candidate in CANDIDATES:
        if candidate >= value:
            return min(candidate, cap)
    return cap


def recommend(lengths: list[int], target_coverage: float, cap: int) -> dict:
    p50 = _percentile(lengths, 50)
    p90 = _percentile(lengths, 90)
    p95 = _percentile(lengths, 95)
    p99 = _percentile(lengths, 99)
    max_seen = max(lengths) if lengths else 0
    target_pct = max(50.0, min(99.0, target_coverage))
    target_len = _percentile(lengths, target_pct)
    chosen = _candidate_at_least(target_len, cap)
    truncated = sum(1 for length in lengths if length > chosen)
    coverage = 1.0 - (truncated / len(lengths) if lengths else 0.0)
    return {
        "recommended_max_length": chosen,
        "target_coverage": target_coverage,
        "estimated_coverage": round(coverage, 4),
        "truncated_samples": truncated,
        "stats": {"p50": p50, "p90": p90, "p95": p95, "p99": p99, "max": max_seen},
        "reason": f"selected smallest standard length >= p{int(target_pct)} ({target_len}) with cap {cap}",
    }


def scan(args: argparse.Namespace) -> dict:
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.target_model_path, trust_remote_code=args.trust_remote_code)
    lengths = []
    skipped = 0
    for row in _iter_rows(Path(args.data_path).resolve(), args.sample_size):
        if not isinstance(row, dict):
            skipped += 1
            continue
        text = _row_text(row, tokenizer, args.chat_template)
        if not text:
            skipped += 1
            continue
        token_ids = tokenizer(text, add_special_tokens=False, truncation=False).input_ids
        lengths.append(len(token_ids))
    payload = {
        "data_path": str(Path(args.data_path).resolve()),
        "target_model_path": args.target_model_path,
        "chat_template": args.chat_template,
        "sample_size": args.sample_size,
        "rows_measured": len(lengths),
        "rows_skipped": skipped,
    }
    payload.update(recommend(lengths, args.target_coverage, args.max_cap))
    if payload["rows_measured"] == 0:
        payload["recommended_max_length"] = args.default_max_length
        payload["reason"] = "no measurable rows; fell back to default"
    return payload


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-path", required=True)
    parser.add_argument("--target-model-path", required=True)
    parser.add_argument("--chat-template", default="")
    parser.add_argument("--sample-size", type=int, default=2048)
    parser.add_argument("--target-coverage", type=float, default=95.0)
    parser.add_argument("--max-cap", type=int, default=12288)
    parser.add_argument("--default-max-length", type=int, default=4096)
    parser.add_argument("--trust-remote-code", action="store_true")
    parser.add_argument("--out", default="")
    args = parser.parse_args()
    report = scan(args)
    payload = json.dumps(report, indent=2, ensure_ascii=False)
    print(payload)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(payload, encoding="utf-8")


if __name__ == "__main__":
    main()
