"""插件协议（FR-TASK-05）。

六个接口与 SPEC §3.2 一致；另加两个**可选**扩展点（不改变六接口契约）：
- `ServingPipeline`：在线编排（ADR-06 分阶段调用 Triton），让 ocsr-api 不随任务类型改路由代码（FR-TASK-06 验收）；
- `InferenceContext`：编排器提供给插件的受控能力（按路由版本调用 Triton、deadline、CPU 池）。
"""

from __future__ import annotations

from typing import Any, Protocol, runtime_checkable


@runtime_checkable
class DataBuilder(Protocol):
    def build(self, spec: dict, snapshot: int) -> tuple[Any, dict]: ...   # (pd.DataFrame | list[dict], stats)


@runtime_checkable
class Evaluator(Protocol):
    def evaluate(self, predictions: list[dict], labels: list[dict]) -> dict: ...
    def slices(self) -> list[str]: ...


@runtime_checkable
class Exporter(Protocol):
    def export(self, checkpoint: str, out_dir: str) -> dict: ...


@runtime_checkable
class GateSuite(Protocol):
    def gates(self) -> list[str]: ...
    def run(self, artifact: str, golden: str) -> dict: ...


@runtime_checkable
class Postprocessor(Protocol):
    def decode(self, raw: Any) -> dict: ...


@runtime_checkable
class UIRenderer(Protocol):
    name: str

    def schema(self) -> dict: ...


class InferenceContext(Protocol):
    priority: str                 # interactive | batch
    options: dict
    timings_ms: dict[str, int]

    async def infer(self, triton_name: str, inputs: dict[str, Any]) -> dict[str, Any]: ...
    async def run_cpu(self, fn, *args) -> Any: ...
    def remaining_s(self) -> float: ...


class ServingPipeline(Protocol):
    async def run(self, ctx: InferenceContext, image: Any) -> list[dict]: ...
