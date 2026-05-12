#!/usr/bin/env python3
"""Generate SpecForge Eagle3 training config and launch scripts."""

from __future__ import annotations

import argparse
import json
import shlex
from pathlib import Path


def _load(path: str) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _infer_chat_template(model: str, fallback: str) -> str:
    lower = model.lower()
    if fallback:
        return fallback
    if "qwen" in lower:
        return "qwen"
    if "llama" in lower:
        return "llama3"
    if "gemma" in lower:
        return "gemma"
    return "llama3"


def _infer_config(specforge_path: Path, model: str) -> str | None:
    lower = model.lower()
    configs = sorted((specforge_path / "configs").glob("*.json"))
    tokens = [t for t in lower.replace("_", "-").replace("/", "-").split("-") if t]
    best = None
    best_score = 0
    for cfg in configs:
        name = cfg.stem.lower()
        score = sum(1 for token in tokens if token in name)
        if "eagle3" in name:
            score += 3
        if "dflash" in name:
            score -= 3
        if score > best_score:
            best = cfg
            best_score = score
    return str(best) if best_score >= 2 and best else None


def _shell_join(parts: list[str]) -> str:
    return " ".join(shlex.quote(str(part)) for part in parts if part not in [None, ""])


def _append_flag(cmd: list[str], flag: str, value):
    if value is None or value == "":
        return
    if isinstance(value, bool):
        if value:
            cmd.append(flag)
    else:
        cmd.extend([flag, str(value)])


def build(args: argparse.Namespace) -> dict:
    state = _load(args.state)
    run_dir = Path(state["run_dir"])
    specforge = Path(state["specforge_path"])
    target_model = args.target_model_path or state["target_model_path"]
    data_path = str(Path(args.data_path or state.get("prepared_data_path") or state["original_data_path"]).resolve())
    output_dir = str(Path(args.output_dir or state["output_dir"]).resolve())
    mode = args.mode or state["mode"]
    chat_template = _infer_chat_template(target_model, args.chat_template)
    draft_config = args.draft_model_config or _infer_config(specforge, target_model)
    cache_dir = str(Path(args.cache_dir or (specforge / "cache")).resolve())
    hidden_dir = str(Path(args.hidden_states_path or (Path(cache_dir) / "hidden_states" / f"{Path(data_path).stem}_{Path(target_model).name}")).resolve())

    config = {
        "mode": mode,
        "specforge_path": str(specforge),
        "target_model_path": target_model,
        "draft_model_config": draft_config,
        "train_data_path": data_path,
        "output_dir": output_dir,
        "cache_dir": cache_dir,
        "hidden_states_path": hidden_dir if mode == "offline" else None,
        "num_gpus": args.num_gpus,
        "tp_size": args.tp_size,
        "chat_template": chat_template,
        "is_preformatted": args.is_preformatted,
        "train_only_last_turn": args.train_only_last_turn,
        "num_epochs": args.num_epochs,
        "max_num_steps": args.max_num_steps,
        "batch_size": args.batch_size,
        "learning_rate": args.learning_rate,
        "max_length": args.max_length,
        "ttt_length": args.ttt_length,
        "target_model_backend": args.target_model_backend,
        "attention_backend": args.attention_backend,
        "build_dataset_num_proc": args.build_dataset_num_proc,
        "dataloader_num_workers": args.dataloader_num_workers,
        "save_interval": args.save_interval,
        "eval_interval": args.eval_interval,
        "log_interval": args.log_interval,
        "report_to": args.report_to,
        "trust_remote_code": args.trust_remote_code,
        "resume": args.resume,
        "sglang_mem_fraction_static": args.sglang_mem_fraction_static,
        "model_download_dir": args.model_download_dir,
        "hidden_batch_size": args.hidden_batch_size,
        "hidden_num_samples": args.hidden_num_samples,
    }

    train_cmd = [
        "torchrun", "--standalone", "--nproc_per_node", args.num_gpus,
        str(specforge / "scripts" / "train_eagle3.py"),
        "--target-model-path", target_model,
        "--train-data-path", data_path,
        "--output-dir", output_dir,
        "--num-epochs", args.num_epochs,
        "--batch-size", args.batch_size,
        "--learning-rate", args.learning_rate,
        "--max-length", args.max_length,
        "--chat-template", chat_template,
        "--cache-dir", cache_dir,
        "--tp-size", args.tp_size,
        "--target-model-backend", args.target_model_backend,
        "--attention-backend", args.attention_backend,
        "--build-dataset-num-proc", args.build_dataset_num_proc,
        "--dataloader-num-workers", args.dataloader_num_workers,
        "--ttt-length", args.ttt_length,
        "--save-interval", args.save_interval,
        "--eval-interval", args.eval_interval,
        "--log-interval", args.log_interval,
        "--report-to", args.report_to,
    ]
    if draft_config:
        train_cmd.extend(["--draft-model-config", draft_config])
    if mode == "offline":
        train_cmd.extend(["--train-hidden-states-path", hidden_dir])
    if args.max_num_steps:
        train_cmd.extend(["--max-num-steps", args.max_num_steps])
    _append_flag(train_cmd, "--is-preformatted", args.is_preformatted)
    _append_flag(train_cmd, "--train-only-last-turn", args.train_only_last_turn)
    _append_flag(train_cmd, "--trust-remote-code", args.trust_remote_code)
    _append_flag(train_cmd, "--resume", args.resume)
    _append_flag(train_cmd, "--model-download-dir", args.model_download_dir)
    if args.target_model_backend == "sglang":
        train_cmd.extend(["--sglang-mem-fraction-static", args.sglang_mem_fraction_static])

    run_script = run_dir / "run_train.sh"
    run_script.write_text(
        "#!/usr/bin/env bash\nset -euo pipefail\n"
        f"cd {shlex.quote(str(specforge))}\n"
        f"export TORCHINDUCTOR_CACHE_DIR={shlex.quote(str(Path(cache_dir) / 'compiled_kernels'))}\n"
        f"mkdir -p {shlex.quote(output_dir)} {shlex.quote(str(run_dir / 'logs'))}\n"
        f"{_shell_join(train_cmd)} 2>&1 | tee {shlex.quote(str(run_dir / 'logs' / 'train.log'))}\n",
        encoding="utf-8",
    )
    run_script.chmod(0o755)

    prepare_script = None
    if mode == "offline":
        prep_cmd = [
            "torchrun", "--standalone", "--nproc_per_node", args.num_gpus,
            str(specforge / "scripts" / "prepare_hidden_states.py"),
            "--target-model-path", target_model,
            "--enable-aux-hidden-states",
            "--data-path", data_path,
            "--output-path", hidden_dir,
            "--chat-template", chat_template,
            "--max-length", args.max_length,
            "--tp-size", args.tp_size,
            "--batch-size", args.hidden_batch_size,
            "--cache-dir", cache_dir,
            "--sglang-mem-fraction-static", args.sglang_mem_fraction_static,
        ]
        if args.hidden_num_samples:
            prep_cmd.extend(["--num-samples", args.hidden_num_samples])
        _append_flag(prep_cmd, "--is-preformatted", args.is_preformatted)
        _append_flag(prep_cmd, "--trust-remote-code", args.trust_remote_code)
        _append_flag(prep_cmd, "--model-download-dir", args.model_download_dir)
        prepare_script = run_dir / "prepare_hidden_states.sh"
        prepare_script.write_text(
            "#!/usr/bin/env bash\nset -euo pipefail\n"
            f"cd {shlex.quote(str(specforge))}\n"
            f"mkdir -p {shlex.quote(hidden_dir)} {shlex.quote(str(run_dir / 'logs'))}\n"
            f"{_shell_join(prep_cmd)} 2>&1 | tee {shlex.quote(str(run_dir / 'logs' / 'prepare_hidden_states.log'))}\n",
            encoding="utf-8",
        )
        prepare_script.chmod(0o755)

    warnings = []
    if args.tp_size > args.num_gpus:
        warnings.append("tp_size is larger than num_gpus; torchrun will likely fail")
    if mode == "offline":
        warnings.append("offline mode can require very large disk space for hidden states")
    if draft_config is None:
        warnings.append("draft_model_config was not inferred; SpecForge will auto-generate from target model")
    try:
        mem_fraction = float(args.sglang_mem_fraction_static)
    except ValueError:
        mem_fraction = 0.0
    if args.target_model_backend == "sglang" and args.num_gpus <= 2 and mem_fraction < 0.70:
        warnings.append("two-GPU online SGLang runs with large target models often need --sglang-mem-fraction-static around 0.75")

    recommendations = [
        "# Training Recommendations",
        "",
        f"- Mode: `{mode}`. Use online for low disk usage; use offline for repeated experiments on the same data/model.",
        f"- GPUs/TP: `{args.num_gpus}` GPUs with `tp_size={args.tp_size}`. Keep `tp_size <= num_gpus`.",
        f"- TTT: start with `ttt_length={args.ttt_length}`; try 5 for faster experiments and 9 for quality exploration.",
        f"- Batch: start with `batch_size={args.batch_size}` and scale only after memory is stable.",
        f"- Max length: `{args.max_length}`. If auto-selected, review `length_report.json`; if online and offline both OOM, reduce it or add GPUs/resources.",
        f"- Backend: `{args.target_model_backend}` target backend and `{args.attention_backend}` draft attention backend.",
        "- Preflight: run `python scripts/preflight.py --run-dir <run_dir>` before launch to catch GPU, disk, data, and SGLang memory issues.",
    ]
    if mode == "offline":
        recommendations.append(f"- Offline prep: start hidden-state generation with `hidden_batch_size={args.hidden_batch_size}`; reduce it if preparation OOMs.")
    if args.target_model_backend == "sglang" and args.num_gpus <= 2:
        recommendations.append("- Two-GPU online note: for the 57GiB merchant model on H20, `--sglang-mem-fraction-static 0.75` loaded successfully while `0.25` failed.")
    if warnings:
        recommendations.extend(["", "## Warnings", *[f"- {warning}" for warning in warnings]])
    (run_dir / "recommendations.md").write_text("\n".join(recommendations) + "\n", encoding="utf-8")
    (run_dir / "train_config.json").write_text(json.dumps(config, indent=2, ensure_ascii=False), encoding="utf-8")

    state.update({"status": "planned", "prepared_data_path": data_path, "train_config": config})
    state.setdefault("artifacts", {}).update({
        "train_config": str(run_dir / "train_config.json"),
        "run_train": str(run_script),
        "recommendations": str(run_dir / "recommendations.md"),
    })
    if prepare_script:
        state["artifacts"]["prepare_hidden_states"] = str(prepare_script)
    state.setdefault("warnings", []).extend(warnings)
    (run_dir / "state.json").write_text(json.dumps(state, indent=2, ensure_ascii=False), encoding="utf-8")

    return {"run_dir": str(run_dir), "train_config": str(run_dir / "train_config.json"), "run_train": str(run_script), "prepare_hidden_states": str(prepare_script) if prepare_script else None, "warnings": warnings}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--state", required=True)
    parser.add_argument("--mode", choices=["online", "offline"], default=None)
    parser.add_argument("--target-model-path", default="")
    parser.add_argument("--data-path", default="")
    parser.add_argument("--output-dir", default="")
    parser.add_argument("--num-gpus", type=int, default=1)
    parser.add_argument("--tp-size", type=int, default=1)
    parser.add_argument("--chat-template", default="")
    parser.add_argument("--draft-model-config", default="")
    parser.add_argument("--cache-dir", default="")
    parser.add_argument("--hidden-states-path", default="")
    parser.add_argument("--hidden-batch-size", type=int, default=32)
    parser.add_argument("--hidden-num-samples", type=int, default=None)
    parser.add_argument("--num-epochs", type=int, default=10)
    parser.add_argument("--max-num-steps", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--max-length", type=int, default=4096)
    parser.add_argument("--ttt-length", type=int, default=7)
    parser.add_argument("--target-model-backend", choices=["sglang", "hf", "custom"], default="sglang")
    parser.add_argument("--attention-backend", default="sdpa")
    parser.add_argument("--build-dataset-num-proc", type=int, default=8)
    parser.add_argument("--dataloader-num-workers", type=int, default=4)
    parser.add_argument("--save-interval", type=int, default=5000)
    parser.add_argument("--eval-interval", type=int, default=5000)
    parser.add_argument("--log-interval", type=int, default=50)
    parser.add_argument("--report-to", default="none")
    parser.add_argument("--sglang-mem-fraction-static", default="0.75")
    parser.add_argument("--model-download-dir", default=None)
    parser.add_argument("--is-preformatted", action="store_true")
    parser.add_argument("--train-only-last-turn", action="store_true")
    parser.add_argument("--trust-remote-code", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    print(json.dumps(build(args), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
