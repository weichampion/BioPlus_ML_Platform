"""插件注册表（FR-TASK-06 第 5 步）。

发现顺序：内置插件 → `biopulse.tasks` entry points（第三方任务包 pip install 即可接入）。
发布控制器 / ocsr-api 只通过本注册表拿插件，不出现 `if task == ...`（FR-TASK-01）。
"""

from __future__ import annotations

import importlib
import logging
import threading
from importlib.metadata import entry_points
from typing import Any

from .protocols import DataBuilder, Evaluator, Exporter, GateSuite, Postprocessor, ServingPipeline, UIRenderer
from .spec import TaskSpec

log = logging.getLogger(__name__)

_BUILTINS = {
    "ocsr": "biopulse_tasks.plugins.ocsr:plugin",
    "image_classification": "biopulse_tasks.plugins.classification:plugin",
}


class TaskPlugin:
    """一个任务类型的全部差异实现。子类覆盖各工厂方法。"""

    task_type: str = ""

    def data_builder(self, spec: TaskSpec) -> DataBuilder: raise NotImplementedError
    def evaluator(self, spec: TaskSpec) -> Evaluator: raise NotImplementedError
    def exporter(self, spec: TaskSpec) -> Exporter: raise NotImplementedError
    def gate_suite(self, spec: TaskSpec) -> GateSuite: raise NotImplementedError
    def postprocessor(self, spec: TaskSpec) -> Postprocessor: raise NotImplementedError
    def ui_renderer(self, spec: TaskSpec) -> UIRenderer: raise NotImplementedError
    def serving(self, spec: TaskSpec) -> ServingPipeline: raise NotImplementedError

    def label_schema(self, spec: TaskSpec) -> dict:
        """FR-DATA-04：TaskSpec 未声明时的默认标签 JSON Schema。"""
        return spec.output.label_schema or {"type": "object"}

    def mock_infer(self, spec: TaskSpec, triton_name: str, inputs: dict[str, Any]) -> dict[str, Any]:
        """MOCK_INFERENCE=1 时代替 Triton 返回确定性输出（联调/前端开发用）。"""
        raise NotImplementedError

    # ---- 数据管线钩子（SPEC §7.3；默认实现对任何任务都成立）----
    def dataset_enrich(self, spec: TaskSpec, record: dict) -> dict:
        """为样本补充分组键 / 泄漏键（如 OCSR 的 scaffold_hash、inchikey）。"""
        return record

    def label_key(self, spec: TaskSpec, payload: dict) -> str:
        """可比较的标签值：用于标签冲突率与去重（SPEC §7.6）。"""
        import json  # noqa: PLC0415

        return json.dumps(payload, sort_keys=True, ensure_ascii=False)

    def data_checks(self) -> list:
        """任务特定数据门禁（SPEC §7.6 表二）。"""
        return []

    def export_formats(self) -> list[str]:
        return ["jsonl", "csv"]

    def export_rows(self, rows: list[dict], fmt: str) -> tuple[bytes, str]:
        raise NotImplementedError


_registry: dict[str, TaskPlugin] = {}
_lock = threading.Lock()
_discovered = False


def register_plugin(plugin: TaskPlugin) -> None:
    with _lock:
        _registry[plugin.task_type] = plugin


def _load_ref(ref: str) -> TaskPlugin:
    module, _, attr = ref.partition(":")
    return getattr(importlib.import_module(module), attr)


def _discover() -> None:
    global _discovered
    if _discovered:
        return
    for task_type, ref in _BUILTINS.items():
        if task_type not in _registry:
            register_plugin(_load_ref(ref))
    try:
        for ep in entry_points(group="biopulse.tasks"):
            if ep.name not in _registry:
                try:
                    register_plugin(ep.load())
                except Exception:  # noqa: BLE001
                    log.exception("failed to load task plugin %s", ep.name)
    except Exception:  # noqa: BLE001
        log.debug("entry point discovery unavailable", exc_info=True)
    _discovered = True


def get_plugin(task_type: str) -> TaskPlugin:
    _discover()
    try:
        return _registry[str(task_type)]
    except KeyError as exc:
        raise KeyError(f"no plugin registered for task_type={task_type}") from exc


def list_plugins() -> list[str]:
    _discover()
    return sorted(_registry)
