#!/usr/bin/env python3
"""Preflight checks before launching a SpecForge Eagle3 training run."""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
from pathlib import Path


def _read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _model_size_gb(path: str) -> float | None:
    model = Path(path)
    if not model.exists():
        return None
    if model.is_file():
        return round(model.stat().st_size / 1024**3, 2)
    total = 0
    for pattern in ("*.safetensors", "*.bin", "*.pt"):
        total += sum(file.stat().st_size for file in model.glob(pattern))
    return round(total / 1024**3, 2) if total else None


def _nvidia_smi() -> list[dict]:
    if not shutil.which("nvidia-smi"):
        return []
    result = subprocess.run(
        [
            "nvidia-smi",
            "--query-gpu=index,name,memory.total,memory.used",
            "--format=csv,noheader,nounits",
        ],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="ignore",
        timeout=10,
    )
    if result.returncode != 0:
        return []
    gpus = []
    for line in result.stdout.splitlines():
        parts = [part.strip() for part in line.split(",")]
        if len(parts) != 4:
            continue
        index, name, total, used = parts
        gpus.append({"index": int(index), "name": name, "total_mb": int(total), "used_mb": int(used)})
    return gpus


def check(run_dir: str) -> dict:
    root = Path(run_dir).resolve()
    config = _read_json(root / "train_config.json")
    env_path = root / "env.json"
    data_path = root / "data_report.json"
    env = _read_json(env_path) if env_path.is_file() else {}
    data_report = _read_json(data_path) if data_path.is_file() else {}
    gpu_count = env.get("modules", {}).get("torch", {}).get("gpu_count") or len(_nvidia_smi())
    requested_gpus = int(config.get("num_gpus") or 1)
    tp_size = int(config.get("tp_size") or 1)
    output_dir = Path(config["output_dir"]).resolve()
    cache_dir = Path(config["cache_dir"]).resolve()
    target_model = str(config.get("target_model_path", ""))
    model_size_gb = _model_size_gb(target_model)
    disk_target = output_dir if output_dir.exists() else output_dir.parent
    disk_target.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)
    disk = shutil.disk_usage(disk_target)
    gpus = _nvidia_smi()

    errors: list[str] = []
    warnings: list[str] = []
    suggestions: list[str] = []

    if requested_gpus > gpu_count:
        errors.append(f"requested {requested_gpus} GPUs but only {gpu_count} are visible")
    if tp_size > requested_gpus:
        errors.append(f"tp_size={tp_size} is larger than num_gpus={requested_gpus}")
    if requested_gpus % tp_size != 0:
        warnings.append(f"num_gpus={requested_gpus} is not divisible by tp_size={tp_size}; DP layout may be unexpected")
    if data_report and not data_report.get("ok_for_training"):
        action = data_report.get("recommended_action")
        if action != "convert_sharegpt":
            errors.append(f"dataset is not ready for training; recommended_action={action}")
    if model_size_gb is not None and gpus:
        per_gpu_weight_gb = model_size_gb / max(tp_size, 1)
        min_total_gb = min(gpu["total_mb"] for gpu in gpus[:requested_gpus]) / 1024
        max_used_gb = max(gpu["used_mb"] for gpu in gpus[:requested_gpus]) / 1024
        if max_used_gb > 2:
            warnings.append(f"GPU memory is not clean before launch; max used={max_used_gb:.1f}GiB")
        if per_gpu_weight_gb > min_total_gb * 0.70:
            warnings.append(f"target weights estimate {per_gpu_weight_gb:.1f}GiB/GPU is high for {min_total_gb:.1f}GiB GPUs")
    if model_size_gb is not None and disk.free < model_size_gb * 1024**3:
        warnings.append("free disk is smaller than target model size; checkpoints/cache may fail")
    if config.get("target_model_backend") == "sglang":
        try:
            mem_fraction = float(config.get("sglang_mem_fraction_static") or 0)
        except (TypeError, ValueError):
            mem_fraction = 0
        if model_size_gb and model_size_gb >= 40 and mem_fraction < 0.70:
            warnings.append("large online SGLang target model with mem_fraction_static < 0.70 often fails during memory pool init")
            suggestions.append("For the 57GiB merchant Qwen model on 2xH20, use --sglang-mem-fraction-static 0.75 as the smoke baseline.")
    max_length = int(config.get("max_length") or 0)
    if requested_gpus <= 2 and model_size_gb and model_size_gb >= 40 and max_length >= 8192:
        warnings.append("large model plus max_length>=8192 may leave too little memory for draft attention/backward on two GPUs")
        if config.get("mode") == "online":
            suggestions.append("If this online run OOMs after target loading, try offline mode before reducing max_length.")
        else:
            suggestions.append("If offline hidden-state preparation succeeds but training OOMs, reduce max_length next.")
    elif max_length >= 8192:
        suggestions.append("For new long-context runs, first smoke test with --max-num-steps 1..20 before full training.")
    if config.get("mode") == "offline":
        suggestions.append("Offline mode is the preferred next attempt after online OOM once disk headroom is available.")
        suggestions.append("If hidden-state preparation OOMs, reduce hidden_batch_size before reducing max_length.")

    report = {
        "run_dir": str(root),
        "ok": not errors,
        "errors": errors,
        "warnings": warnings,
        "suggestions": suggestions,
        "facts": {
            "requested_gpus": requested_gpus,
            "visible_gpus": gpu_count,
            "tp_size": tp_size,
            "model_size_gb": model_size_gb,
            "output_free_gb": round(disk.free / 1024**3, 2),
            "gpus": gpus,
        },
    }
    out = root / "preflight_report.json"
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--allow-warnings", action="store_true")
    args = parser.parse_args()
    report = check(args.run_dir)
    print(json.dumps(report, indent=2, ensure_ascii=False))
    raise SystemExit(0 if report["ok"] else 1)


if __name__ == "__main__":
    main()
