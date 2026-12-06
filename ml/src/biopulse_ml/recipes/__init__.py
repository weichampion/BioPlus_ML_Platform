"""训练 recipe 注册表（SPEC §8.3 / §8.4）。

recipe 由训练配置（config_uri 指向的 YAML）的 `recipe` 字段选择：
    recipe: linear_softmax        # CPU 可跑的分类基线（numpy → ONNX），用于全链路验证
    recipe: ocsr_swin             # Swin-B + Transformer decoder（需要 torch / timm / GPU）
"""

from __future__ import annotations

import importlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

from biopulse_tasks import TaskSpec

_RECIPES = {
    "linear_softmax": "biopulse_ml.recipes.linear:LinearSoftmaxRecipe",
    "ocsr_swin": "biopulse_ml.recipes.ocsr_swin:OcsrSwinRecipe",
    "resnet18": "biopulse_ml.recipes.resnet18:ResNet18Recipe",
}


@dataclass
class RunContext:
    run_id: str
    run_dir: Path
    spec: TaskSpec
    hyperparams: dict
    seed: int
    runner: Any                    # biopulse_ml.train.runner.TrainingRunner
    tracker: Any
    extra: dict = field(default_factory=dict)


class Recipe(Protocol):
    name: str

    def fit(self, data, ctx: RunContext) -> dict: ...
    def predict(self, run_dir: Path, spec: TaskSpec, samples) -> list[dict]: ...
    def export(self, run_dir: Path, spec: TaskSpec, out_dir: Path, golden_samples: list) -> dict: ...


def get_recipe(name: str) -> Recipe:
    try:
        module, _, cls = _RECIPES[name].partition(":")
    except KeyError as exc:
        raise KeyError(f"unknown recipe {name}; known: {sorted(_RECIPES)}") from exc
    return getattr(importlib.import_module(module), cls)()
