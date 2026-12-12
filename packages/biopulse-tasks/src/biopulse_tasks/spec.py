"""TaskSpec 模型（SPEC §3.1）。

接受两种形态：
1. K8s CRD 形态：`{apiVersion, kind: TaskSpec, metadata: {name, namespace}, spec: {...}}`；
2. 扁平形态：`{name, ...spec 字段}`（PG 存储 / API 提交）。

字段名与 SPEC 保持 camelCase；Python 侧用 snake_case 属性访问。
"""

from __future__ import annotations

import hashlib
import json
from enum import StrEnum
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from .gates_expr import parse_gate


class TaskType(StrEnum):
    OCSR = "ocsr"
    IMAGE_CLASSIFICATION = "image_classification"
    OBJECT_DETECTION = "object_detection"
    SEGMENTATION = "segmentation"
    EMBEDDING = "embedding"
    TABULAR = "tabular"


class _Model(BaseModel):
    model_config = ConfigDict(populate_by_name=True, extra="forbid")


class InputSpec(_Model):
    modality: Literal["image", "text", "tabular"]
    shape: list[int]
    preprocess: str


class OutputSpec(_Model):
    type: str
    canonicalize: bool = False
    derive: list[str] = Field(default_factory=list)
    classes: list[str] | None = None
    # FR-DATA-04：labels.payload 的 JSON Schema 由 TaskSpec 定义；缺省时由插件提供默认 schema
    label_schema: dict[str, Any] | None = Field(default=None, alias="labelSchema")


class DataBuildSpec(_Model):
    """数据集构建的任务级参数；未填的项用平台默认值（SPEC §7.5 / §7.6）。"""
    min_laplacian_var: float | None = Field(default=None, alias="minLaplacianVar", ge=0)
    min_side_px: int | None = Field(default=None, alias="minSidePx", ge=1)
    max_phash_hamming: int | None = Field(default=None, alias="maxPhashHamming", ge=0)
    min_per_split: int | None = Field(default=None, alias="minPerSplit", ge=1)
    min_per_class: int | None = Field(default=None, alias="minPerClass", ge=1)


class DataSpec(_Model):
    split: str
    group_key: str = Field(alias="groupKey")
    leakage_keys: list[str] = Field(default_factory=list, alias="leakageKeys")
    ratios: dict[str, float] = Field(default_factory=lambda: {"train": 0.8, "val": 0.1, "test": 0.1})
    build: DataBuildSpec | None = None


class RuntimeSpec(_Model):
    backend: str
    precision: Literal["fp32", "fp16", "bf16", "int8"] = "fp16"
    max_batch: int = Field(alias="maxBatch", ge=1)
    triton_models: list[str] = Field(alias="tritonModels", min_length=1)
    # 每个 triton 模型对应的 stage 名（默认取 triton 名去掉任务前缀）
    stages: dict[str, str] | None = None

    def runtime_kind(self) -> Literal["onnx", "trt"]:
        """FR-REL-19：发布声明的运行时。"""
        b = self.backend.lower()
        return "trt" if ("tensorrt" in b or b.startswith("trt")) else "onnx"

    def stage_of(self, triton_name: str) -> str:
        if self.stages and triton_name in self.stages:
            return self.stages[triton_name]
        return triton_name.split("_", 1)[1] if "_" in triton_name else triton_name


class MetricsSpec(_Model):
    primary: str
    slices: list[str] = Field(default_factory=list)
    gates: list[str] = Field(default_factory=list)

    @field_validator("gates")
    @classmethod
    def _valid_gates(cls, v: list[str]) -> list[str]:
        for expr in v:
            parse_gate(expr)
        return v


class SloSpec(_Model):
    p99_ms: float = Field(alias="p99Ms", gt=0)
    min_rps: float = Field(alias="minRps", gt=0)


class ReleaseSpec(_Model):
    strategy: Literal["canary", "direct"] = "canary"
    steps: list[int] = Field(default_factory=lambda: [5, 25, 100])
    guardrails: list[str] = Field(default_factory=list)
    step_minutes: float = Field(default=10.0, alias="stepMinutes", gt=0)
    auto_promote: bool = Field(default=False, alias="autoPromote")

    @field_validator("steps")
    @classmethod
    def _valid_steps(cls, v: list[int]) -> list[int]:
        if not v or any(not 0 < s <= 100 for s in v) or v != sorted(set(v)) or v[-1] != 100:
            raise ValueError("release.steps must be strictly increasing, within (0,100], ending at 100")
        return v


class UiSpec(_Model):
    renderer: str
    editor: str = "none"


class ReviewSpec(_Model):
    """SPEC §7.7 队列来源 1/6：低置信度阈值与审计抽样率。"""
    confidence_threshold: float = Field(default=0.85, alias="confidenceThreshold", ge=0, le=1)
    audit_sample_rate: float = Field(default=0.01, alias="auditSampleRate", ge=0, le=1)


class TrainingTemplate(_Model):
    """训练模板（SPEC §17.7 C-23）：前端「快速 / 标准 / 高精度」，用户不必手填配置路径。"""
    id: str = Field(pattern=r"^[a-z0-9][a-z0-9-]{0,31}$")
    label: str
    description: str = ""
    config_uri: str = Field(alias="configUri", min_length=1)
    est_gpu_hours: float | None = Field(default=None, alias="estGpuHours", ge=0)
    default: bool = False


class TrainingSpec(_Model):
    templates: list[TrainingTemplate] = Field(default_factory=list)

    @field_validator("templates")
    @classmethod
    def _unique(cls, v: list[TrainingTemplate]) -> list[TrainingTemplate]:
        ids = [t.id for t in v]
        if len(ids) != len(set(ids)):
            raise ValueError("training.templates ids must be unique")
        if sum(t.default for t in v) > 1:
            raise ValueError("at most one training template can be default")
        return v

    def template(self, template_id: str) -> TrainingTemplate | None:
        return next((t for t in self.templates if t.id == template_id), None)


class TaskSpec(_Model):
    name: str = Field(pattern=r"^[a-z0-9][a-z0-9-]{1,62}$")
    namespace: str | None = None
    task_type: TaskType = Field(alias="taskType")
    input: InputSpec
    output: OutputSpec
    data: DataSpec
    runtime: RuntimeSpec
    metrics: MetricsSpec
    slo: SloSpec
    release: ReleaseSpec
    ui: UiSpec
    review: ReviewSpec = Field(default_factory=ReviewSpec)
    training: TrainingSpec | None = None

    @model_validator(mode="after")
    def _classification_needs_classes(self) -> TaskSpec:
        if self.task_type == TaskType.IMAGE_CLASSIFICATION and not self.output.classes:
            raise ValueError("image_classification requires output.classes")
        return self

    # ---- 序列化 ----
    def to_spec_dict(self) -> dict:
        return self.model_dump(by_alias=True, exclude_none=True, mode="json")

    def sha256(self) -> str:
        raw = json.dumps(self.to_spec_dict(), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(raw.encode()).hexdigest()

    @property
    def model_key(self) -> str:
        """路由/发布使用的模型键（Redis `route:{model}`）。"""
        return self.name

    @classmethod
    def from_document(cls, doc: dict) -> TaskSpec:
        if doc.get("kind") == "TaskSpec":
            meta = doc.get("metadata") or {}
            body = dict(doc.get("spec") or {})
            body.setdefault("name", meta.get("name"))
            if meta.get("namespace"):
                body.setdefault("namespace", meta["namespace"])
            return cls.model_validate(body)
        return cls.model_validate(doc)


def load_taskspec(path: str | Path) -> list[TaskSpec]:
    """读取 YAML（支持多文档，跳过 CRD 定义等非 TaskSpec 文档）。"""
    out = []
    for doc in yaml.safe_load_all(Path(path).read_text(encoding="utf-8")):
        if not doc:
            continue
        if doc.get("kind") not in (None, "TaskSpec"):
            continue
        out.append(TaskSpec.from_document(doc))
    return out


def load_taskspec_dir(directory: str | Path) -> dict[str, TaskSpec]:
    specs: dict[str, TaskSpec] = {}
    d = Path(directory)
    if not d.exists():
        return specs
    for p in sorted(d.glob("*.y*ml")):
        for spec in load_taskspec(p):
            if spec.name in specs:
                raise ValueError(f"duplicate TaskSpec name {spec.name} in {p}")
            specs[spec.name] = spec
    return specs
