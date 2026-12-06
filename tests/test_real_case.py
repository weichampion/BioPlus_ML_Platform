"""真实案例（CIFAR-10 / ResNet18）的静态契约与 recipe 小测试。"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("torch")
pytest.importorskip("torchvision")

from biopulse_ml.recipes import get_recipe  # noqa: E402
from biopulse_ml.recipes.resnet18 import ResNet18Recipe  # noqa: E402
from biopulse_tasks import load_taskspec_dir  # noqa: E402
from biopulse_tasks.plugins.classification import preprocess_config  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
TASK = "cifar10-classification"


def test_cifar10_taskspec_and_triton_config():
    spec = load_taskspec_dir(ROOT / "tasks")[TASK]
    assert spec.task_type.value == "image_classification"
    assert len(spec.output.classes or []) == 10
    assert spec.runtime.precision == "fp32" and spec.runtime.triton_models == ["cifar10_resnet18"]
    cfg = (ROOT / "deploy/triton/model_repository/cifar10_resnet18/config.pbtxt").read_text(encoding="utf-8")
    assert 'name: "cifar10_resnet18"' in cfg and "TYPE_FP32" in cfg and "priority_levels: 2" in cfg


def test_preprocess_dtype_follows_runtime_precision():
    specs = load_taskspec_dir(ROOT / "tasks")
    assert preprocess_config(specs[TASK]).dtype == "float32"
    assert preprocess_config(specs["pathology-classification"]).dtype == "float16"


def test_resnet18_registered_and_metrics():
    assert isinstance(get_recipe("resnet18"), ResNet18Recipe)
    logits = np.array([[8.0, 0.0, 0.0], [0.0, 8.0, 0.0], [0.0, 0.0, 8.0], [8.0, 0.0, 0.0]], dtype=np.float32)
    labels = np.array([0, 1, 2, 0])
    m = ResNet18Recipe._metrics(logits, labels)
    assert m["top1"] == 1.0 and m["macro_f1"] == 1.0 and m["ece"] < 0.01


def test_cifar10_importer_classes():
    spec = importlib.util.spec_from_file_location("import_cifar10", ROOT / "scripts" / "import_cifar10.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert len(mod.CLASSES) == 10 and mod._label(3) == (3, "cat")
