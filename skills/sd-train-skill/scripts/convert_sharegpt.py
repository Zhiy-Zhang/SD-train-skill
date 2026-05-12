#!/usr/bin/env python3
"""Convert ShareGPT-style rows into SpecForge conversation JSONL."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

ROLE_MAPPING = {"human": "user", "gpt": "assistant", "assistant": "assistant", "user": "user", "system": "system"}


def _rows(path: Path):
    if path.suffix.lower() == ".jsonl":
        with path.open("r", encoding="utf-8") as handle:
            for line in handle:
                if line.strip():
                    yield json.loads(line)
    else:
        data = json.loads(path.read_text(encoding="utf-8"))
        yield from data if isinstance(data, list) else [data]


def convert(input_path: str, output_path: str) -> dict:
    src = Path(input_path).resolve()
    dst = Path(output_path).resolve()
    dst.parent.mkdir(parents=True, exist_ok=True)
    total = 0
    written = 0
    skipped_messages = 0
    skipped_rows = 0
    with dst.open("w", encoding="utf-8") as out:
        for total, row in enumerate(_rows(src), 1):
            conversations = row.get("conversations") if isinstance(row, dict) else None
            if not isinstance(conversations, list):
                skipped_rows += 1
                continue
            formatted = []
            for msg in conversations:
                role = ROLE_MAPPING.get(msg.get("from"))
                value = msg.get("value")
                if role is None or not isinstance(value, str):
                    skipped_messages += 1
                    continue
                formatted.append({"role": role, "content": value})
            if not formatted:
                skipped_rows += 1
                continue
            out.write(json.dumps({"id": row.get("id", str(total)), "conversations": formatted}, ensure_ascii=False) + "\n")
            written += 1
    return {"input": str(src), "output": str(dst), "rows_seen": total, "rows_written": written, "skipped_rows": skipped_rows, "skipped_messages": skipped_messages}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    print(json.dumps(convert(args.input, args.output), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
