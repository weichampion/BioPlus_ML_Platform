"""TaskSpec 仓库（FR-TASK-04：存储在 K8s CRD 或 PG；发布、训练、门禁、前端都从它读取）。

读取优先级：PG `task_specs` 最新版本 > `TASKSPEC_DIR` 下的 YAML（GitOps 种子）。
写入只追加新版本，不覆盖旧版本（训练任务引用 task_spec_version）。
"""

from __future__ import annotations

import threading
import time
from pathlib import Path

from biopulse_core.schema import task_specs
from sqlalchemy import func, insert, select
from sqlalchemy.engine import Engine

from .registry import get_plugin
from .spec import TaskSpec, load_taskspec_dir


class TaskSpecRepository:
    def __init__(self, engine: Engine | None, seed_dir: str | Path | None = None, ttl_s: float = 5.0) -> None:
        self.engine = engine
        self.seed = load_taskspec_dir(seed_dir) if seed_dir else {}
        self.ttl_s = ttl_s
        self._cache: dict[str, tuple[float, TaskSpec, int]] = {}
        self._lock = threading.Lock()

    def _from_db(self, name: str) -> tuple[TaskSpec, int] | None:
        if self.engine is None:
            return None
        with self.engine.connect() as conn:
            row = conn.execute(select(task_specs).where(task_specs.c.name == name)
                               .order_by(task_specs.c.version.desc()).limit(1)).mappings().first()
        if row is None:
            return None
        return TaskSpec.model_validate(row["spec"]), int(row["version"])

    def get_versioned(self, name: str) -> tuple[TaskSpec, int]:
        now = time.monotonic()
        with self._lock:
            hit = self._cache.get(name)
            if hit and now - hit[0] < self.ttl_s:
                return hit[1], hit[2]
        found = self._from_db(name)
        if found is None:
            if name not in self.seed:
                raise KeyError(f"unknown task {name}")
            found = (self.seed[name], 0)
        with self._lock:
            self._cache[name] = (now, found[0], found[1])
        return found

    def get(self, name: str) -> TaskSpec:
        return self.get_versioned(name)[0]

    def list(self) -> list[tuple[TaskSpec, int]]:
        names = set(self.seed)
        if self.engine is not None:
            with self.engine.connect() as conn:
                names |= {r[0] for r in conn.execute(select(task_specs.c.name).distinct())}
        return [self.get_versioned(n) for n in sorted(names)]

    def create(self, doc: dict, actor: str) -> tuple[TaskSpec, int]:
        if self.engine is None:
            raise RuntimeError("TaskSpec repository is read-only without a database")
        spec = TaskSpec.from_document(doc)
        get_plugin(spec.task_type)      # FR-TASK-06：没有插件的任务类型不允许注册
        with self.engine.begin() as conn:
            current = conn.execute(select(func.max(task_specs.c.version)).where(
                task_specs.c.name == spec.name)).scalar()
            version = int(current or 0) + 1
            conn.execute(insert(task_specs).values(
                name=spec.name, version=version, task_type=spec.task_type.value, spec=spec.to_spec_dict(),
                spec_sha256=spec.sha256(), created_by=actor))
        with self._lock:
            self._cache.pop(spec.name, None)
        return spec, version
