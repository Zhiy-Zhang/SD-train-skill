#!/usr/bin/env python3
"""Collect environment information for SpecForge Eagle3 training."""

from __future__ import annotations

import argparse
import importlib.metadata
import importlib.util
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path


def _run(cmd: list[str], timeout: int = 10) -> dict:
    try:
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=timeout,
            encoding="utf-8",
            errors="ignore",
        )
        return {"ok": result.returncode == 0, "rc": result.returncode, "stdout": result.stdout.strip(), "stderr": result.stderr.strip()}
    except Exception as exc:  # noqa: BLE001
        return {"ok": False, "rc": None, "stdout": "", "stderr": f"{exc.__class__.__name__}: {exc}"}


def _python_module(name: str) -> dict:
    spec = importlib.util.find_spec(name)
    info = {"available": spec is not None, "version": None}
    if spec is None:
        return info
    candidates = {name, name.replace("_", "-")}
    if name == "specforge":
        candidates.add("specforge")
    for candidate in candidates:
        try:
            info["version"] = importlib.metadata.version(candidate)
            break
        except importlib.metadata.PackageNotFoundError:
            continue
    return info


def _torch_info() -> dict:
    info = _python_module("torch")
    if not info["available"]:
        return info
    try:
        import torch

        info.update(
            {
                "cuda_available": bool(torch.cuda.is_available()),
                "cuda_version": getattr(torch.version, "cuda", None),
                "gpu_count": torch.cuda.device_count() if torch.cuda.is_available() else 0,
                "gpus": [],
            }
        )
        if torch.cuda.is_available():
            for index in range(torch.cuda.device_count()):
                props = torch.cuda.get_device_properties(index)
                info["gpus"].append(
                    {
                        "index": index,
                        "name": props.name,
                        "total_memory_gb": round(props.total_memory / 1024**3, 2),
                        "capability": f"{props.major}.{props.minor}",
                    }
                )
    except Exception as exc:  # noqa: BLE001
        info["probe_error"] = f"{exc.__class__.__name__}: {exc}"
    return info


def collect(specforge_path: str) -> dict:
    specforge = Path(specforge_path).resolve()
    scripts = specforge / "scripts"
    env = {
        "python": {"executable": sys.executable, "version": sys.version.split()[0]},
        "paths": {
            "specforge_path": str(specforge),
            "specforge_exists": specforge.is_dir(),
            "train_eagle3": str(scripts / "train_eagle3.py"),
            "prepare_data": str(scripts / "prepare_data.py"),
            "prepare_hidden_states": str(scripts / "prepare_hidden_states.py"),
        },
        "commands": {
            "torchrun": shutil.which("torchrun"),
            "nvidia_smi": shutil.which("nvidia-smi"),
        },
        "modules": {
            "torch": _torch_info(),
            "transformers": _python_module("transformers"),
            "datasets": _python_module("datasets"),
            "accelerate": _python_module("accelerate"),
            "sglang": _python_module("sglang"),
            "specforge": _python_module("specforge"),
        },
        "nvidia_smi": None,
        "warnings": [],
    }

    if env["commands"]["nvidia_smi"]:
        env["nvidia_smi"] = _run([env["commands"]["nvidia_smi"], "--query-gpu=name,memory.total", "--format=csv,noheader"], timeout=10)

    required_scripts = ["train_eagle3", "prepare_data", "prepare_hidden_states"]
    for key in required_scripts:
        if not Path(env["paths"][key]).is_file():
            env["warnings"].append(f"SpecForge script missing: {env['paths'][key]}")
    if not env["commands"]["torchrun"]:
        env["warnings"].append("torchrun not found in PATH")
    torch_info = env["modules"]["torch"]
    if not torch_info.get("cuda_available"):
        env["warnings"].append("PyTorch CUDA is not available; training may fail or run on CPU")
    if not env["modules"]["sglang"].get("available"):
        env["warnings"].append("sglang is not importable; use --target-model-backend hf/custom or install sglang")
    return env


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--specforge-path", default="/ossfs/workspace/SpecForge")
    parser.add_argument("--out", default="./env.json")
    args = parser.parse_args()

    env = collect(args.specforge_path)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(env, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(env, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

