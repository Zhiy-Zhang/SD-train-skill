#!/usr/bin/env python3
"""Run SpecForge scripts/prepare_data.py and report produced files."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path


def run(specforge_path: str, dataset: str, data_path: str, output_path: str) -> dict:
    specforge = Path(specforge_path).resolve()
    out = Path(output_path).resolve()
    out.mkdir(parents=True, exist_ok=True)
    script = specforge / "scripts" / "prepare_data.py"
    cmd = [sys.executable, str(script), "--dataset", dataset, "--data-path", str(Path(data_path).resolve()), "--output-path", str(out)]
    result = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="ignore")
    produced = sorted(str(path) for path in out.glob("*.jsonl"))
    preferred = out / f"{dataset}_train.jsonl"
    return {
        "command": cmd,
        "returncode": result.returncode,
        "stdout_tail": result.stdout[-4000:],
        "stderr_tail": result.stderr[-4000:],
        "output_path": str(out),
        "produced_jsonl": produced,
        "train_data_path": str(preferred) if preferred.is_file() else (produced[0] if produced else None),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--specforge-path", default="/ossfs/workspace/SpecForge")
    parser.add_argument("--dataset", default="sharegpt")
    parser.add_argument("--data-path", required=True)
    parser.add_argument("--output-path", required=True)
    parser.add_argument("--out", default="")
    args = parser.parse_args()
    report = run(args.specforge_path, args.dataset, args.data_path, args.output_path)
    payload = json.dumps(report, indent=2, ensure_ascii=False)
    print(payload)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(payload, encoding="utf-8")
    raise SystemExit(report["returncode"])


if __name__ == "__main__":
    main()
