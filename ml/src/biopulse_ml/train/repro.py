"""复现 manifest（FR-PROD-04 / FR-TRAIN-02 / SPEC §8.5）。"""

from __future__ import annotations

import hashlib
import importlib
import json
import os
import platform
import subprocess
from pathlib import Path

import yaml


def _git(*args: str, cwd: str | None = None) -> str | None:
    try:
        return subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True, text=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def _version(mod: str) -> str | None:
    try:
        version = getattr(importlib.import_module(mod), "__version__", None)
        # torch returns a TorchVersion (a str subclass) that PyYAML cannot serialize.
        return str(version) if version is not None else None
    except Exception:  # noqa: BLE001
        return None


def gpu_info() -> dict:
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version,memory.total",
                              "--format=csv,noheader"], check=True, capture_output=True, text=True).stdout
        rows = [r.split(", ") for r in out.strip().splitlines()]
        return {"gpu": rows[0][0], "count": len(rows), "driver": rows[0][1], "memory": rows[0][2]}
    except (OSError, subprocess.CalledProcessError, IndexError):
        return {"gpu": None, "count": 0}


def config_hash(config: dict) -> str:
    return hashlib.sha256(json.dumps(config, sort_keys=True, default=str).encode()).hexdigest()


def build_manifest(*, run_id: str, dataset: dict, hyperparams: dict, seed: int, image_digest: str = "",
                   preprocess: dict | None = None, repo_dir: str | None = None) -> dict:
    try:
        torch = importlib.import_module("torch")
    except ImportError:
        torch = None
    dirty = _git("status", "--porcelain", cwd=repo_dir)
    return {
        "run_id": run_id,
        "code": {"git_sha": _git("rev-parse", "HEAD", cwd=repo_dir) or os.environ.get("GIT_SHA") or None,
                 "git_dirty": bool(dirty), "image_digest": image_digest},
        "data": dataset,
        "preprocess": preprocess or {"package": "biopulse-chem-ops", "version": _version("biopulse_chem_ops")},
        "env": {"python": platform.python_version(), "torch": _version("torch"),
                "cuda": getattr(getattr(torch, "version", None), "cuda", None) if torch else None,
                "cudnn": (torch.backends.cudnn.version() if torch and torch.backends.cudnn.is_available() else None),
                "numpy": _version("numpy"), "rdkit": _version("rdkit")},
        "hardware": gpu_info(),
        "seed": seed,
        "determinism": "best_effort",
        "hyperparams": hyperparams,
        "config_hash": config_hash(hyperparams),
    }


def write_manifest(manifest: dict, out_dir: str | Path) -> Path:
    p = Path(out_dir) / "repro_manifest.yaml"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(yaml.safe_dump(manifest, sort_keys=False, allow_unicode=True), encoding="utf-8")
    return p


def mlflow_run_name(manifest: dict) -> str:
    """SPEC §8.5：Run 命名 `{git_sha[:7]}-{config_hash}`。"""
    sha = (manifest["code"].get("git_sha") or "nogit")[:7]
    return f"{sha}-{manifest['config_hash'][:8]}"
