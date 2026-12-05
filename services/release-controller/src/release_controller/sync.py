"""把制品同步进 Triton 模型仓库（SPEC §9.5）。

硬约束：版本目录是数字；config.pbtxt 模型级、不随版本变化；仓库是共享 PVC；
sync 与 Triton 同节点。生产由 K8s sync Job 执行（deploy/k8s/model-sync-job.yaml）。
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Protocol

from .artifact import sha256_file


class ModelSync(Protocol):
    def sync(self, art_root: Path, models: list[dict], runtime: str) -> None: ...
    def remove(self, models: list[dict]) -> None: ...


class SyncError(RuntimeError):
    pass


class LocalRepoSync:
    def __init__(self, repo_root: str | Path, target_arch: str = "sm_75", require_config: bool = True) -> None:
        self.repo = Path(repo_root)
        self.arch = target_arch
        self.require_config = require_config

    def _files_for(self, stage_dir: Path, runtime: str) -> dict[str, Path]:
        files: dict[str, Path] = {}
        plan = stage_dir / "arch" / self.arch / "model_fp16.plan"
        for p in stage_dir.rglob("*"):
            if p.is_file() and "arch" not in p.relative_to(stage_dir).parts:
                files[str(p.relative_to(stage_dir))] = p
        if runtime == "trt" and plan.exists():
            files.pop("model.onnx", None)
            files["model.plan"] = plan
        return files

    def sync(self, art_root, models, runtime):
        for m in models:
            model_dir = self.repo / m["triton_name"]
            if self.require_config and not (model_dir / "config.pbtxt").exists():
                raise SyncError(f"{model_dir}/config.pbtxt missing: seed the repository first (SPEC §9.5)")
            dst = model_dir / str(int(m["triton_version"]))
            files = self._files_for(art_root / m["stage"], runtime)
            marker = {k: sha256_file(v) for k, v in sorted(files.items())}
            synced = dst / ".synced.json"
            if synced.exists() and json.loads(synced.read_text(encoding="utf-8")) == marker:
                continue                                       # 幂等：已同步
            tmp = model_dir / f".{dst.name}.tmp"
            if tmp.exists():
                shutil.rmtree(tmp)
            tmp.mkdir(parents=True)
            for rel_path, src in files.items():
                (tmp / rel_path).parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src, tmp / rel_path)
            (tmp / ".synced.json").write_text(json.dumps(marker), encoding="utf-8")
            if dst.exists():
                shutil.rmtree(dst)
            tmp.rename(dst)                                    # 原子出现：Triton 不会看到半个版本

    def remove(self, models):
        for m in models:
            dst = self.repo / m["triton_name"] / str(int(m["triton_version"]))
            if dst.exists():
                shutil.rmtree(dst)


class NoopSync:
    """MOCK 模式：没有真实 Triton 仓库。"""

    def sync(self, art_root, models, runtime):
        return None

    def remove(self, models):
        return None
