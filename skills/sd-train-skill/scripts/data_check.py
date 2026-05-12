#!/usr/bin/env python3
"""Validate JSON/JSONL datasets for SpecForge Eagle3 training."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

VALID_ROLES = {"system", "user", "assistant"}
SHAREGPT_ROLES = {"system", "human", "gpt", "assistant", "user"}


def _iter_rows(path: Path, limit: int | None = None):
    count = 0
    if path.suffix.lower() == ".jsonl":
        with path.open("r", encoding="utf-8") as handle:
            for line_no, line in enumerate(handle, 1):
                text = line.strip()
                if not text:
                    continue
                try:
                    yield line_no, json.loads(text)
                except json.JSONDecodeError as exc:
                    yield line_no, {"__parse_error__": str(exc)}
                count += 1
                if limit and count >= limit:
                    break
    else:
        data = json.loads(path.read_text(encoding="utf-8"))
        rows = data if isinstance(data, list) else [data]
        for index, row in enumerate(rows, 1):
            yield index, row
            if limit and index >= limit:
                break


def _classify_row(row: dict[str, Any]) -> tuple[str, list[str]]:
    errors: list[str] = []
    if "__parse_error__" in row:
        return "invalid", [f"json parse error: {row['__parse_error__']}"]
    if "text" in row and isinstance(row["text"], str):
        return "preformatted", []
    conversations = row.get("conversations")
    if not isinstance(conversations, list) or not conversations:
        return "invalid", ["missing non-empty conversations list or text field"]
    first = conversations[0]
    if not isinstance(first, dict):
        return "invalid", ["conversation messages must be objects"]
    if "role" in first and "content" in first:
        for idx, msg in enumerate(conversations):
            role = msg.get("role")
            content = msg.get("content")
            if role not in VALID_ROLES:
                errors.append(f"message {idx}: invalid role {role!r}")
            if not isinstance(content, str):
                errors.append(f"message {idx}: content must be string")
        return "conversation", errors
    if "from" in first and "value" in first:
        for idx, msg in enumerate(conversations):
            role = msg.get("from")
            value = msg.get("value")
            if role not in SHAREGPT_ROLES:
                errors.append(f"message {idx}: invalid from {role!r}")
            if not isinstance(value, str):
                errors.append(f"message {idx}: value must be string")
        return "sharegpt_raw", errors
    return "invalid", ["unknown conversation schema"]


def inspect(path: str, sample_size: int = 200) -> dict:
    data_path = Path(path).resolve()
    report = {
        "path": str(data_path),
        "exists": data_path.is_file(),
        "sample_size": sample_size,
        "rows_sampled": 0,
        "schema_counts": {},
        "errors": [],
        "warnings": [],
        "recommended_action": None,
        "ok_for_training": False,
    }
    if not data_path.is_file():
        report["errors"].append(f"dataset not found: {data_path}")
        return report
    for line_no, row in _iter_rows(data_path, sample_size):
        report["rows_sampled"] += 1
        if not isinstance(row, dict):
            schema, errors = "invalid", ["row must be object"]
        else:
            schema, errors = _classify_row(row)
        report["schema_counts"][schema] = report["schema_counts"].get(schema, 0) + 1
        for error in errors[:5]:
            report["errors"].append(f"row {line_no}: {error}")
    if report["rows_sampled"] == 0:
        report["errors"].append("dataset is empty")
    schemas = sorted(report["schema_counts"], key=report["schema_counts"].get, reverse=True)
    primary = schemas[0] if schemas else "invalid"
    report["detected_schema"] = primary
    if len(schemas) > 1:
        report["warnings"].append(f"mixed schemas detected: {report['schema_counts']}")
    if primary in {"conversation", "preformatted"} and not report["errors"]:
        report["ok_for_training"] = True
        report["recommended_action"] = "use_directly"
    elif primary == "sharegpt_raw" and not any("parse error" in e for e in report["errors"]):
        report["recommended_action"] = "convert_sharegpt"
    else:
        report["recommended_action"] = "fix_dataset"
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-path", required=True)
    parser.add_argument("--out", default="")
    parser.add_argument("--sample-size", type=int, default=200)
    args = parser.parse_args()
    report = inspect(args.data_path, args.sample_size)
    payload = json.dumps(report, indent=2, ensure_ascii=False)
    print(payload)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(payload, encoding="utf-8")
    raise SystemExit(0 if report["recommended_action"] in {"use_directly", "convert_sharegpt"} else 1)


if __name__ == "__main__":
    main()
