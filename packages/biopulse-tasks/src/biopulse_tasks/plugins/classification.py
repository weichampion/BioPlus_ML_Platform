"""图像分类插件（SPEC §3.3 / §8.4）。"""

from __future__ import annotations

import hashlib
import shutil
from pathlib import Path
from typing import Any

import numpy as np
from biopulse_chem_ops.image import PreprocessConfig, preprocess

from ..builders import GroupSplitDataBuilder
from ..common import ExpressionGateSuite, rows_to_csv, rows_to_jsonl
from ..metrics import confusion_matrix, expected_calibration_error, macro_f1, sliced, softmax
from ..registry import TaskPlugin
from ..spec import TaskSpec


class ClassificationPostprocessor:
    def __init__(self, spec: TaskSpec, top_k: int = 5) -> None:
        self.classes = list(spec.output.classes or [])
        self.top_k = min(top_k, len(self.classes))
        self.threshold = spec.review.confidence_threshold

    def decode(self, raw: Any) -> dict:
        if "probs" in raw:
            probs = np.asarray(raw["probs"], dtype=float).reshape(-1)
        else:
            probs = softmax(np.asarray(raw["logits"], dtype=float).reshape(-1))
        order = np.argsort(-probs)[: self.top_k]
        best = int(order[0])
        conf = float(probs[best])
        warnings = ["low_confidence"] if conf < self.threshold else []
        return {
            "label": self.classes[best],
            "confidence": round(conf, 6),
            "top_k": [{"label": self.classes[int(i)], "prob": round(float(probs[int(i)]), 6)} for i in order],
            "warnings": warnings,
        }


class ClassificationEvaluator:
    def __init__(self, spec: TaskSpec) -> None:
        self.classes = list(spec.output.classes or [])
        self._slices = list(spec.metrics.slices)

    def slices(self) -> list[str]:
        return self._slices

    def _compute(self, pairs: list[dict]) -> dict:
        idx = {c: i for i, c in enumerate(self.classes)}
        pairs = [p for p in pairs if p["label"] in idx and p["pred"] in idx]
        if not pairs:
            return {"top1": 0.0, "macro_f1": 0.0, "ece": 1.0}
        y = [idx[p["label"]] for p in pairs]
        yh = [idx[p["pred"]] for p in pairs]
        cm = confusion_matrix(y, yh, len(self.classes))
        correct = np.array([a == b for a, b in zip(y, yh, strict=True)], dtype=float)
        conf = np.array([float(p.get("confidence", 0.0)) for p in pairs])
        return {"top1": float(correct.mean()), "macro_f1": macro_f1(cm),
                "ece": expected_calibration_error(conf, correct)}

    def evaluate(self, predictions: list[dict], labels: list[dict]) -> dict:
        lab = {r["item_id"]: r for r in labels}
        pairs = []
        for p in predictions:
            gt = lab.get(p["item_id"])
            if gt is None:
                continue
            pairs.append({**gt, "label": gt["label"], "pred": p["label"], "confidence": p.get("confidence", 0.0)})
        out = self._compute(pairs)
        idx = {c: i for i, c in enumerate(self.classes)}
        valid = [p for p in pairs if p["label"] in idx and p["pred"] in idx]
        if valid:
            cm = confusion_matrix([idx[p["label"]] for p in valid], [idx[p["pred"]] for p in valid],
                                  len(self.classes))
            out["confusion_matrix"] = cm.tolist()
        out["n"] = len(pairs)
        out["coverage"] = len(pairs) / max(len(labels), 1)
        out["slices"] = sliced(pairs, ["label", *self._slices], self._compute)
        return out


class ClassificationExporter:
    """单模型导出：已是 ONNX 直接收口；PyTorch checkpoint 需要 torch（训练镜像内执行）。"""

    def __init__(self, spec: TaskSpec) -> None:
        self.spec = spec

    def export(self, checkpoint: str, out_dir: str) -> dict:
        name = self.spec.runtime.triton_models[0]
        stage = self.spec.runtime.stage_of(name)
        dst = Path(out_dir) / stage
        dst.mkdir(parents=True, exist_ok=True)
        if checkpoint.endswith(".onnx"):
            shutil.copy2(checkpoint, dst / "model.onnx")
        else:  # pragma: no cover - 需要 torch
            import torch  # noqa: PLC0415

            model = torch.jit.load(checkpoint, map_location="cpu").eval()
            dummy = torch.zeros(1, *self.spec.input.shape)
            torch.onnx.export(model, dummy, (dst / "model.onnx").as_posix(), input_names=["image"],
                              output_names=["logits"], dynamic_axes={"image": {0: "b"}, "logits": {0: "b"}},
                              opset_version=17)
        (Path(out_dir) / "preprocess.yaml").write_text(preprocess_config(self.spec).to_yaml(), encoding="utf-8")
        return {"models": [{"stage": stage, "triton_name": name, "files": [f"{stage}/model.onnx"]}]}


class ClassificationRenderer:
    name = "classification"

    def __init__(self, spec: TaskSpec) -> None:
        self.classes = list(spec.output.classes or [])

    def schema(self) -> dict:
        return {
            "renderer": self.name,
            "result": {
                "type": "object",
                "properties": {
                    "label": {"enum": self.classes},
                    "confidence": {"type": "number"},
                    "top_k": {"type": "array", "items": {"type": "object"}},
                },
            },
            "editor": {"type": "select", "options": self.classes},
        }


def preprocess_config(spec: TaskSpec) -> PreprocessConfig:
    _, h, w = spec.input.shape
    # 在线预处理 dtype 必须与运行时精度一致（FP16/FP32）；否则 Triton/ORT 输入类型不匹配。
    dtype = "float32" if spec.runtime.precision == "fp32" else "float16"
    return PreprocessConfig(size=(w, h), keep_aspect=False, dtype=dtype, version=spec.input.preprocess)


class ClassificationServing:
    def __init__(self, spec: TaskSpec) -> None:
        self.spec = spec
        self.cfg = preprocess_config(spec)
        self.model = spec.runtime.triton_models[0]
        self.post = ClassificationPostprocessor(spec)

    async def run(self, ctx, image) -> list[dict]:
        tensor = await ctx.run_cpu(preprocess, image.image, self.cfg)
        out = await ctx.infer(self.model, {"image": tensor[None, ...]})
        result = self.post.decode({"logits": np.asarray(out["logits"])[0]})
        return [{**result, "bbox": [0.0, 0.0, 1.0, 1.0]}]


def _classification_data_checks(records: list[dict], min_per_class: int = 200) -> list[dict]:
    """分类特定门禁（SPEC §7.6）：每类样本 ≥ 200（阈值可由管线参数覆盖）。"""
    from collections import Counter  # noqa: PLC0415

    counts = Counter(r.get("label") for r in records)
    low = {k: v for k, v in counts.items() if v < min_per_class}
    return [{"rule": "min_per_class", "detail": low, "severity": "hard"}] if low else []


class ClassificationPlugin(TaskPlugin):
    task_type = "image_classification"

    def data_builder(self, spec, loader=None):
        return GroupSplitDataBuilder(spec.data.group_key, spec.data.ratios, loader=loader)

    def evaluator(self, spec):
        return ClassificationEvaluator(spec)

    def exporter(self, spec):
        return ClassificationExporter(spec)

    def gate_suite(self, spec):
        return ExpressionGateSuite(spec, self.evaluator(spec), extra_layers=["G5_classification"])

    def postprocessor(self, spec):
        return ClassificationPostprocessor(spec)

    def ui_renderer(self, spec):
        return ClassificationRenderer(spec)

    def serving(self, spec):
        return ClassificationServing(spec)

    def dataset_enrich(self, spec, record):
        record["label"] = str((record.get("payload") or {}).get("label", ""))
        return record

    def label_key(self, spec, payload):
        return str(payload.get("label", ""))

    def data_checks(self):
        return [_classification_data_checks]

    def label_schema(self, spec):
        return spec.output.label_schema or {
            "type": "object", "required": ["label"], "additionalProperties": False,
            "properties": {"label": {"enum": list(spec.output.classes or [])}, "note": {"type": "string"}},
        }

    def mock_infer(self, spec, triton_name, inputs):
        arr = np.ascontiguousarray(inputs["image"])
        n = arr.shape[0]
        k = len(spec.output.classes or [])
        logits = np.zeros((n, k), dtype=np.float32)
        for i in range(n):
            seed = int.from_bytes(hashlib.sha256(arr[i].tobytes()).digest()[:4], "big")
            rng = np.random.default_rng(seed)
            logits[i] = rng.normal(0, 1, size=k)
            logits[i, seed % k] += rng.uniform(1.0, 5.0)
        return {"logits": logits}

    def export_rows(self, rows, fmt):
        if fmt == "jsonl":
            return rows_to_jsonl(rows), "application/x-ndjson"
        if fmt == "csv":
            cols = ["item_id", "job_id", "page_no", "label", "confidence", "model_version", "warnings"]
            return rows_to_csv(rows, cols), "text/csv"
        raise ValueError(f"unsupported export format {fmt}")


plugin = ClassificationPlugin()
