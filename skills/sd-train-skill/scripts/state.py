#!/usr/bin/env python3
"""State helpers for SD Train Skill runs."""

from __future__ import annotations

import argparse
import json
import shutil
from datetime import datetime
from pathlib import Path


def read(path: str) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write(path: str, payload: dict) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def cmd_init(args: argparse.Namespace) -> None:
    output_dir = Path(args.output_dir).resolve()
    parent = output_dir.parent if output_dir.parent != Path("") else Path.cwd()
    run_dir = Path(args.run_dir).resolve() if args.run_dir else parent / f"sd_train_run_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    run_dir.mkdir(parents=True, exist_ok=True)
    state = {
        "run_dir": str(run_dir),
        "specforge_path": str(Path(args.specforge_path).resolve()),
        "target_model_path": args.target_model_path,
        "original_data_path": str(Path(args.data_path).resolve()),
        "prepared_data_path": None,
        "output_dir": str(output_dir),
        "mode": args.mode,
        "status": "initialized",
        "artifacts": {},
        "warnings": [],
        "history": [],
    }
    if args.env and Path(args.env).is_file():
        dst = run_dir / "env.json"
        shutil.copy2(args.env, dst)
        state["artifacts"]["env"] = str(dst)
    if args.data_report and Path(args.data_report).is_file():
        dst = run_dir / "data_report.json"
        shutil.copy2(args.data_report, dst)
        state["artifacts"]["data_report"] = str(dst)
    state_path = run_dir / "state.json"
    write(str(state_path), state)
    print(json.dumps({"run_dir": str(run_dir), "state": str(state_path)}, indent=2, ensure_ascii=False))


def cmd_update(args: argparse.Namespace) -> None:
    state = read(args.state)
    for item in args.set or []:
        key, value = item.split("=", 1)
        state[key] = value
    if args.artifact:
        state.setdefault("artifacts", {})[args.artifact_name] = str(Path(args.artifact).resolve())
    if args.warning:
        state.setdefault("warnings", []).append(args.warning)
    if args.event:
        state.setdefault("history", []).append({"event": args.event})
    write(args.state, state)
    print(json.dumps({"state": args.state, "status": state.get("status")}, indent=2, ensure_ascii=False))


def cmd_show(args: argparse.Namespace) -> None:
    print(json.dumps(read(args.state), indent=2, ensure_ascii=False))


def main() -> None:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)
    init = sub.add_parser("init")
    init.add_argument("--specforge-path", required=True)
    init.add_argument("--target-model-path", required=True)
    init.add_argument("--data-path", required=True)
    init.add_argument("--output-dir", required=True)
    init.add_argument("--mode", choices=["online", "offline"], required=True)
    init.add_argument("--env", default="")
    init.add_argument("--data-report", default="")
    init.add_argument("--run-dir", default="")
    init.set_defaults(func=cmd_init)
    update = sub.add_parser("update")
    update.add_argument("--state", required=True)
    update.add_argument("--set", action="append")
    update.add_argument("--artifact", default="")
    update.add_argument("--artifact-name", default="artifact")
    update.add_argument("--warning", default="")
    update.add_argument("--event", default="")
    update.set_defaults(func=cmd_update)
    show = sub.add_parser("show")
    show.add_argument("--state", required=True)
    show.set_defaults(func=cmd_show)
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
