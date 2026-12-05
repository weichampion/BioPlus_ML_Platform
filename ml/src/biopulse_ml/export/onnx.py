"""ONNX 导出（训练镜像内执行，需要 torch）。ADR-07：encoder → ONNX；decoder（自回归 + beam）保留 TorchScript。"""

from __future__ import annotations

import shutil
from pathlib import Path


def export_module(module, dummy, path: str | Path, input_names: list[str], output_names: list[str],
                  dynamic_batch: bool = True, opset: int = 17) -> Path:  # pragma: no cover - 需要 torch
    import torch  # noqa: PLC0415

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    axes = {n: {0: "batch"} for n in [*input_names, *output_names]} if dynamic_batch else None
    module.eval()
    with torch.inference_mode():
        torch.onnx.export(module, dummy, path.as_posix(), input_names=input_names, output_names=output_names,
                          dynamic_axes=axes, opset_version=opset, do_constant_folding=True)
    return path


def export_ocsr(checkpoint: str, out_dir: str, spec) -> list[str]:  # pragma: no cover - 需要 torch
    """checkpoint 目录约定：encoder.ts（TorchScript）、decoder.ts（TorchScript，带 init_state/step/reorder_kv）。"""
    import torch  # noqa: PLC0415

    ckpt, out = Path(checkpoint), Path(out_dir)
    _, h, w = spec.input.shape
    encoder = torch.jit.load(str(ckpt / "encoder.ts"), map_location="cpu")
    export_module(encoder, torch.zeros(1, 3, h, w), out / "encoder" / "model.onnx", ["image"], ["features"])
    (out / "decoder").mkdir(parents=True, exist_ok=True)
    shutil.copy2(ckpt / "decoder.ts", out / "decoder" / "model.pt")
    return ["encoder/model.onnx", "decoder/model.pt"]
