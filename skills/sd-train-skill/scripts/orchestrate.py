#!/usr/bin/env python3
"""End-to-end orchestrator for SD Train Skill."""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent


def _run(cmd: list[str], **kwargs) -> subprocess.CompletedProcess:
    print(f"[run] {' '.join(str(c) for c in cmd)}", file=sys.stderr)
    return subprocess.run(cmd, text=True, **kwargs)


def _read(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _parse_json_from_stdout(stdout: str) -> dict:
    try:
        return json.loads(stdout)
    except json.JSONDecodeError:
        for line in reversed(stdout.splitlines()):
            line = line.strip()
            if line.startswith("{") and line.endswith("}"):
                return json.loads(line)
    return {}


def cmd_setup(args: argparse.Namespace) -> None:
    tmp_root = Path(args.run_dir).resolve() if args.run_dir else Path(args.output_dir).resolve().parent
    tmp_root.mkdir(parents=True, exist_ok=True)
    env_tmp = tmp_root / "sd_train_env_probe.json"
    data_tmp = tmp_root / "sd_train_data_probe.json"

    _run([sys.executable, str(SCRIPT_DIR / "check_env.py"), "--specforge-path", args.specforge_path, "--out", str(env_tmp)], check=False)
    data_rc = _run([sys.executable, str(SCRIPT_DIR / "data_check.py"), "--data-path", args.data_path, "--out", str(data_tmp)], check=False).returncode
    if data_rc not in (0,):
        print("[warn] dataset check reported errors; inspect data_report.json", file=sys.stderr)

    state_cmd = [
        sys.executable, str(SCRIPT_DIR / "state.py"), "init",
        "--specforge-path", args.specforge_path,
        "--target-model-path", args.target_model_path,
        "--data-path", args.data_path,
        "--output-dir", args.output_dir,
        "--mode", args.mode,
        "--env", str(env_tmp),
        "--data-report", str(data_tmp),
    ]
    if args.run_dir:
        state_cmd.extend(["--run-dir", args.run_dir])
    init = _run(state_cmd, capture_output=True)
    if init.returncode != 0:
        sys.stderr.write(init.stderr or "")
        raise SystemExit("state init failed")
    info = _parse_json_from_stdout(init.stdout)
    run_dir = Path(info["run_dir"])
    state_path = Path(info["state"])

    data_report = _read(run_dir / "data_report.json")
    train_data_path = args.data_path
    if data_report.get("recommended_action") == "convert_sharegpt":
        converted = run_dir / "converted" / f"{Path(args.data_path).stem}_sharegpt.jsonl"
        _run([sys.executable, str(SCRIPT_DIR / "convert_sharegpt.py"), "--input", args.data_path, "--output", str(converted)], check=True)
        train_data_path = str(converted)
        _run([sys.executable, str(SCRIPT_DIR / "state.py"), "update", "--state", str(state_path), "--set", f"prepared_data_path={train_data_path}", "--event", "converted_sharegpt"], check=True)

    if args.run_prepare_data:
        prepared_dir = Path(args.prepared_data_output or (run_dir / "prepared_data"))
        prepare_report = run_dir / "prepare_data_report.json"
        prep = _run([
            sys.executable, str(SCRIPT_DIR / "run_prepare_data.py"),
            "--specforge-path", args.specforge_path,
            "--dataset", args.dataset_name,
            "--data-path", train_data_path,
            "--output-path", str(prepared_dir),
            "--out", str(prepare_report),
        ], capture_output=True)
        sys.stdout.write(prep.stdout or "")
        if prep.returncode != 0:
            sys.stderr.write(prep.stderr or "")
            raise SystemExit("SpecForge prepare_data failed")
        prep_info = _read(prepare_report)
        if prep_info.get("train_data_path"):
            train_data_path = prep_info["train_data_path"]
            _run([sys.executable, str(SCRIPT_DIR / "state.py"), "update", "--state", str(state_path), "--set", f"prepared_data_path={train_data_path}", "--artifact", str(prepare_report), "--artifact-name", "prepare_data_report", "--event", "ran_specforge_prepare_data"], check=True)

    max_length = args.max_length
    length_report = None
    if max_length is None:
        length_report = run_dir / "length_report.json"
        scan_cmd = [
            sys.executable, str(SCRIPT_DIR / "length_scan.py"),
            "--data-path", train_data_path,
            "--target-model-path", args.target_model_path,
            "--chat-template", args.chat_template,
            "--sample-size", str(args.length_sample_size),
            "--target-coverage", str(args.length_target_coverage),
            "--max-cap", str(args.length_max_cap),
            "--default-max-length", str(args.default_max_length),
            "--out", str(length_report),
        ]
        if args.trust_remote_code:
            scan_cmd.append("--trust-remote-code")
        scan = _run(scan_cmd, capture_output=True)
        sys.stdout.write(scan.stdout or "")
        if scan.returncode != 0:
            sys.stderr.write(scan.stderr or "")
            raise SystemExit("length scan failed; specify --max-length to bypass auto selection")
        scan_info = _read(length_report)
        max_length = int(scan_info["recommended_max_length"])
        _run([sys.executable, str(SCRIPT_DIR / "state.py"), "update", "--state", str(state_path), "--set", f"auto_max_length={max_length}", "--artifact", str(length_report), "--artifact-name", "length_report", "--event", "auto_selected_max_length"], check=True)

    plan_cmd = [
        sys.executable, str(SCRIPT_DIR / "build_training_plan.py"),
        "--state", str(state_path),
        "--mode", args.mode,
        "--target-model-path", args.target_model_path,
        "--data-path", train_data_path,
        "--output-dir", args.output_dir,
        "--num-gpus", str(args.num_gpus),
        "--tp-size", str(args.tp_size),
        "--chat-template", args.chat_template,
        "--num-epochs", str(args.num_epochs),
        "--batch-size", str(args.batch_size),
        "--learning-rate", str(args.learning_rate),
        "--max-length", str(max_length),
        "--ttt-length", str(args.ttt_length),
        "--target-model-backend", args.target_model_backend,
        "--attention-backend", args.attention_backend,
        "--build-dataset-num-proc", str(args.build_dataset_num_proc),
        "--dataloader-num-workers", str(args.dataloader_num_workers),
        "--save-interval", str(args.save_interval),
        "--eval-interval", str(args.eval_interval),
        "--log-interval", str(args.log_interval),
        "--report-to", args.report_to,
        "--sglang-mem-fraction-static", str(args.sglang_mem_fraction_static),
    ]
    optional_pairs = [("--draft-model-config", args.draft_model_config), ("--cache-dir", args.cache_dir), ("--hidden-states-path", args.hidden_states_path), ("--model-download-dir", args.model_download_dir)]
    for flag, value in optional_pairs:
        if value:
            plan_cmd.extend([flag, value])
    if args.max_num_steps:
        plan_cmd.extend(["--max-num-steps", str(args.max_num_steps)])
    if args.hidden_num_samples:
        plan_cmd.extend(["--hidden-num-samples", str(args.hidden_num_samples)])
    plan_cmd.extend(["--hidden-batch-size", str(args.hidden_batch_size)])
    for flag, enabled in [("--is-preformatted", args.is_preformatted), ("--train-only-last-turn", args.train_only_last_turn), ("--trust-remote-code", args.trust_remote_code)]:
        if enabled:
            plan_cmd.append(flag)
    if args.resume:
        plan_cmd.append("--resume")
    _run(plan_cmd, check=True)
    _run([sys.executable, str(SCRIPT_DIR / "summarize.py"), "--run-dir", str(run_dir)], check=True)

    print(json.dumps({"run_dir": str(run_dir), "state": str(state_path), "next_step": f"Review {run_dir / 'summary.md'} then run {run_dir / 'run_train.sh'} when ready."}, indent=2, ensure_ascii=False))


def cmd_launch(args: argparse.Namespace) -> None:
    run_dir = Path(args.run_dir).resolve()
    script = run_dir / "run_train.sh"
    if not script.is_file():
        raise SystemExit(f"missing script: {script}")
    if not args.skip_preflight:
        _run([sys.executable, str(SCRIPT_DIR / "preflight.py"), "--run-dir", str(run_dir)], check=True)
    if args.prepare_hidden_states:
        prep = run_dir / "prepare_hidden_states.sh"
        if prep.is_file():
            _run(["bash", str(prep)], check=True)
    result = _run(["bash", str(script)], check=False)
    if result.returncode == 0:
        return
    log_text = (run_dir / "logs" / "train.log").read_text(encoding="utf-8", errors="ignore") if (run_dir / "logs" / "train.log").is_file() else ""
    config = _read(run_dir / "train_config.json")
    if not (args.auto_offline_on_oom and config.get("mode") == "online" and "out of memory" in log_text.lower()):
        raise SystemExit(result.returncode)

    offline_run_dir = Path(args.offline_run_dir).resolve() if args.offline_run_dir else run_dir.with_name(f"{run_dir.name}_offline")
    offline_output_dir = Path(args.offline_output_dir).resolve() if args.offline_output_dir else Path(f"{config['output_dir']}_offline")
    offline_cache_dir = offline_output_dir / "cache"
    offline_hidden_dir = offline_output_dir / "hidden_states"
    setup_cmd = [
        sys.executable, str(Path(__file__).resolve()), "setup",
        "--specforge-path", config["specforge_path"],
        "--target-model-path", config["target_model_path"],
        "--data-path", config["train_data_path"],
        "--output-dir", str(offline_output_dir),
        "--run-dir", str(offline_run_dir),
        "--mode", "offline",
        "--num-gpus", str(config["num_gpus"]),
        "--tp-size", str(config["tp_size"]),
        "--chat-template", str(config.get("chat_template") or ""),
        "--max-length", str(config["max_length"]),
        "--ttt-length", str(config["ttt_length"]),
        "--batch-size", str(config["batch_size"]),
        "--learning-rate", str(config["learning_rate"]),
        "--save-interval", str(config["save_interval"]),
        "--eval-interval", str(config["eval_interval"]),
        "--log-interval", str(config["log_interval"]),
        "--target-model-backend", str(config["target_model_backend"]),
        "--attention-backend", str(config["attention_backend"]),
        "--build-dataset-num-proc", str(config["build_dataset_num_proc"]),
        "--dataloader-num-workers", str(config["dataloader_num_workers"]),
        "--report-to", str(config["report_to"]),
        "--sglang-mem-fraction-static", str(config.get("sglang_mem_fraction_static") or "0.75"),
        "--cache-dir", str(offline_cache_dir),
        "--hidden-states-path", str(offline_hidden_dir),
        "--hidden-batch-size", str(args.hidden_batch_size),
    ]
    if config.get("draft_model_config"):
        setup_cmd.extend(["--draft-model-config", config["draft_model_config"]])
    if config.get("max_num_steps"):
        setup_cmd.extend(["--max-num-steps", str(config["max_num_steps"])])
    if args.hidden_num_samples:
        setup_cmd.extend(["--hidden-num-samples", str(args.hidden_num_samples)])
    for flag, key in [("--is-preformatted", "is_preformatted"), ("--train-only-last-turn", "train_only_last_turn"), ("--trust-remote-code", "trust_remote_code")]:
        if config.get(key):
            setup_cmd.append(flag)
    print(f"[recover] online OOM detected; creating offline run at {offline_run_dir}", file=sys.stderr)
    _run(setup_cmd, check=True)
    parent_length_report = run_dir / "length_report.json"
    if parent_length_report.is_file():
        shutil.copy2(parent_length_report, offline_run_dir / "length_report.json")
    offline_result = _run([sys.executable, str(Path(__file__).resolve()), "launch", "--run-dir", str(offline_run_dir), "--prepare-hidden-states", "--skip-preflight"], check=False)
    if offline_result.returncode != 0:
        _run([sys.executable, str(Path(__file__).resolve()), "finalize", "--run-dir", str(run_dir)], check=False)
        _run([sys.executable, str(Path(__file__).resolve()), "finalize", "--run-dir", str(offline_run_dir)], check=False)
        raise SystemExit("online OOM fallback to offline also failed; inspect both summary.md files before reducing max_length or adding resources")


def cmd_finalize(args: argparse.Namespace) -> None:
    summary = _run([sys.executable, str(SCRIPT_DIR / "summarize.py"), "--run-dir", args.run_dir], capture_output=True, check=True)
    sys.stdout.write(summary.stdout)


def main() -> None:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)
    setup = sub.add_parser("setup")
    setup.add_argument("--specforge-path", default="/ossfs/workspace/SpecForge")
    setup.add_argument("--target-model-path", required=True)
    setup.add_argument("--data-path", required=True)
    setup.add_argument("--output-dir", required=True)
    setup.add_argument("--mode", choices=["online", "offline"], default="online")
    setup.add_argument("--run-dir", default="")
    setup.add_argument("--run-prepare-data", action="store_true", help="Run SpecForge scripts/prepare_data.py before planning")
    setup.add_argument("--dataset-name", default="sharegpt", help="Dataset name passed to SpecForge prepare_data.py")
    setup.add_argument("--prepared-data-output", default="", help="Output directory for SpecForge prepare_data.py")
    setup.add_argument("--num-gpus", type=int, default=1)
    setup.add_argument("--tp-size", type=int, default=1)
    setup.add_argument("--chat-template", default="")
    setup.add_argument("--draft-model-config", default="")
    setup.add_argument("--cache-dir", default="")
    setup.add_argument("--hidden-states-path", default="")
    setup.add_argument("--hidden-batch-size", type=int, default=32)
    setup.add_argument("--hidden-num-samples", type=int, default=None)
    setup.add_argument("--num-epochs", type=int, default=10)
    setup.add_argument("--max-num-steps", type=int, default=None)
    setup.add_argument("--batch-size", type=int, default=1)
    setup.add_argument("--learning-rate", type=float, default=1e-4)
    setup.add_argument("--max-length", type=int, default=None, help="If omitted, scan token length distribution and auto-select a value")
    setup.add_argument("--default-max-length", type=int, default=4096)
    setup.add_argument("--length-sample-size", type=int, default=2048)
    setup.add_argument("--length-target-coverage", type=float, default=95.0)
    setup.add_argument("--length-max-cap", type=int, default=12288)
    setup.add_argument("--ttt-length", type=int, default=7)
    setup.add_argument("--target-model-backend", choices=["sglang", "hf", "custom"], default="sglang")
    setup.add_argument("--attention-backend", default="sdpa")
    setup.add_argument("--build-dataset-num-proc", type=int, default=8)
    setup.add_argument("--dataloader-num-workers", type=int, default=4)
    setup.add_argument("--save-interval", type=int, default=5000)
    setup.add_argument("--eval-interval", type=int, default=5000)
    setup.add_argument("--log-interval", type=int, default=50)
    setup.add_argument("--report-to", default="none")
    setup.add_argument("--sglang-mem-fraction-static", default="0.75")
    setup.add_argument("--model-download-dir", default="")
    setup.add_argument("--is-preformatted", action="store_true")
    setup.add_argument("--train-only-last-turn", action="store_true")
    setup.add_argument("--trust-remote-code", action="store_true")
    setup.add_argument("--resume", action="store_true")
    setup.set_defaults(func=cmd_setup)

    launch = sub.add_parser("launch")
    launch.add_argument("--run-dir", required=True)
    launch.add_argument("--prepare-hidden-states", action="store_true")
    launch.add_argument("--skip-preflight", action="store_true")
    launch.add_argument("--auto-offline-on-oom", action="store_true", help="If online launch OOMs, create and launch an offline run with the same max_length")
    launch.add_argument("--offline-run-dir", default="")
    launch.add_argument("--offline-output-dir", default="")
    launch.add_argument("--hidden-batch-size", type=int, default=1)
    launch.add_argument("--hidden-num-samples", type=int, default=None)
    launch.set_defaults(func=cmd_launch)

    finalize = sub.add_parser("finalize")
    finalize.add_argument("--run-dir", required=True)
    finalize.set_defaults(func=cmd_finalize)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
