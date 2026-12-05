#!/usr/bin/env python3
"""
export_onnx.py —— PyTorch -> ONNX 导出 + 第一层门禁（spec §6.3 / §6.6）

用法:
  python export_onnx.py --model encoder --checkpoint best.pt --out artifacts/1.7.3/encoder
  python export_onnx.py --model detector --checkpoint best.pt --out artifacts/1.7.3/detector

产出:
  model.onnx
  signature.json          # 输入输出名/形状/dtype/dynamic axes
  export_report.json      # 余弦相似度/最大误差/各 batch 一致性
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import torch


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_model(model_name: str, checkpoint: Path, device: torch.device) -> torch.nn.Module:
    ckpt = torch.load(checkpoint, map_location="cpu")
    if model_name == "encoder":
        from biopulse.models.encoder import SwinEncoder  # noqa: PLC0415
        model = SwinEncoder(**ckpt["config"])
    elif model_name == "detector":
        from biopulse.models.detector import YoloMol  # noqa: PLC0415
        model = YoloMol(**ckpt["config"])
    else:
        raise ValueError(f"unsupported model: {model_name}")
    model.load_state_dict(ckpt["state_dict"])
    # 导出统一走 FP32；FP16 由 TensorRT 构建阶段完成
    return model.float().to(device).eval()


def export(model: torch.nn.Module, model_name: str, out_dir: Path, opset: int) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    onnx_path = out_dir / "model.onnx"

    if model_name == "encoder":
        dummy = torch.randn(2, 3, 384, 384, device="cuda", dtype=torch.float32)
        input_names, output_names = ["image"], ["features", "pooled"]
        dynamic_axes = {
            "image": {0: "batch"},
            "features": {0: "batch"},
            "pooled": {0: "batch"},
        }
    else:  # detector
        dummy = torch.randn(2, 3, 1024, 1024, device="cuda", dtype=torch.float32)
        input_names, output_names = ["image"], ["boxes", "scores", "classes"]
        dynamic_axes = {
            "image": {0: "batch"},
            "boxes": {0: "batch"},
            "scores": {0: "batch"},
            "classes": {0: "batch"},
        }

    torch.onnx.export(
        model,
        dummy,
        onnx_path.as_posix(),
        opset_version=opset,
        input_names=input_names,
        output_names=output_names,
        dynamic_axes=dynamic_axes,
        do_constant_folding=True,
        fp16=False,  # 导出保持 FP32，由 TRT 做 FP16
    )
    return onnx_path


def verify(model: torch.nn.Module, onnx_path: Path, model_name: str) -> dict:
    import onnxruntime as ort  # noqa: PLC0415

    sess = ort.InferenceSession(
        onnx_path.as_posix(), providers=["CUDAExecutionProvider", "CPUExecutionProvider"]
    )
    input_name = sess.get_inputs()[0].name
    report: dict = {"batches": {}, "cosine": 1.0, "max_abs": 0.0, "passed": True}

    for bsz in (1, 2, 8):
        if model_name == "encoder":
            x = torch.randn(bsz, 3, 384, 384, device="cuda", dtype=torch.float32)
        else:
            x = torch.randn(bsz, 3, 1024, 1024, device="cuda", dtype=torch.float32)

        with torch.inference_mode():
            ref = model(x)
        if not isinstance(ref, (tuple, list)):
            ref = (ref,)
        ref = [t.float().cpu().numpy() for t in ref]

        got = sess.run(None, {input_name: x.float().cpu().numpy()})
        cos = min(float(np.dot(a.ravel(), b.ravel()) /
                        (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))
                  for a, b in zip(ref, got))
        max_abs = max(float(np.abs(a - b).max()) for a, b in zip(ref, got))

        report["batches"][str(bsz)] = {"cosine": cos, "max_abs": max_abs}
        report["cosine"] = min(report["cosine"], cos)
        report["max_abs"] = max(report["max_abs"], max_abs)

    report["passed"] = report["cosine"] >= 0.9995 and report["max_abs"] <= 1e-4
    return report


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["encoder", "detector"], required=True)
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--opset", type=int, default=17)
    args = ap.parse_args()

    if not torch.cuda.is_available():
        raise SystemExit("CUDA required for export (FP16 graph)")

    model = load_model(args.model, args.checkpoint, torch.device("cuda"))
    onnx_path = export(model, args.model, args.out, args.opset)
    report = verify(model, onnx_path, args.model)

    signature = {
        "model": args.model,
        "opset": args.opset,
        "inputs": [{"name": "image", "dtype": "float16", "dynamic": ["batch"]}],
        "outputs": (
            [{"name": "features", "shape": [-1, 144, 1024]}, {"name": "pooled", "shape": [-1, 1024]}]
            if args.model == "encoder"
            else [
                {"name": "boxes", "shape": [-1, 100, 4]},
                {"name": "scores", "shape": [-1, 100]},
                {"name": "classes", "shape": [-1, 100]},
            ]
        ),
        "sha256": sha256(onnx_path),
        "source_checkpoint": str(args.checkpoint),
    }

    (args.out / "signature.json").write_text(json.dumps(signature, indent=2))
    report["onnx_sha256"] = signature["sha256"]
    (args.out / "export_report.json").write_text(json.dumps(report, indent=2))

    print(json.dumps(report, indent=2))
    if not report["passed"]:
        print("L1 GATE FAILED: ONNX 与 PyTorch 不一致")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
