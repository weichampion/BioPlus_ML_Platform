"""生成"训练产物"演示目录，用于本地走通 训练产物 → 打包 → 门禁 → 发布 → 灰度 全链路（无需 GPU）。

    python -m biopulse_ml.demo make-artifact --task ocsr --out .data/train-out/run-1 [--quality bad]

产物中的模型文件是占位字节；parity / perf / eval 数据按 quality 构造，
`good` 能通过 G1–G5，`bad` 会被 G1/G2/G4 拦截（用于演示 AC-REL-03）。
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np
import yaml
from biopulse_chem_ops.image import PreprocessConfig
from biopulse_tasks import TaskSpec, load_taskspec_dir

SMILES = ["CCO", "CC(=O)Oc1ccccc1C(=O)O", "c1ccccc1", "CC(=O)Nc1ccc(O)cc1", "CC(C)Cc1ccc(cc1)C(C)C(=O)O",
          "Cn1cnc2c1c(=O)n(C)c(=O)n2C", "OC(=O)CCC(=O)O", "CCN(CC)CC", "c1ccncc1", "C1CCCCC1", "CC(C)O",
          "OCC(O)CO", "CC#N", "ClCCl", "c1ccc2ccccc2c1", "CC(=O)C", "NCC(=O)O", "C=CC=C", "O=C=O", "CS(C)=O"]
WRONG = {"CCO": "CCC", "c1ccccc1": "c1ccncc1"}


def _golden(spec: TaskSpec, n: int, rng: random.Random) -> list[dict]:
    rows = []
    for i in range(n):
        if spec.task_type.value == "ocsr":
            rows.append({"item_id": f"g{i:05d}", "smiles": SMILES[i % len(SMILES)],
                         "source": rng.choice(["patent", "paper"]), "quality": rng.choice(["hi", "lo"])})
        else:
            rows.append({"item_id": f"g{i:05d}", "label": spec.output.classes[i % len(spec.output.classes)],
                         "scanner": rng.choice(["A", "B"]), "magnification": rng.choice(["20x", "40x"])})
    return rows


def _predict(spec: TaskSpec, golden: list[dict], error_rate: float, rng: random.Random, good: bool) -> list[dict]:
    out = []
    for g in golden:
        wrong = rng.random() < error_rate   # noqa: S311 - 合成数据
        if spec.task_type.value == "ocsr":
            # good 模型的错误是"合法但不同的分子"；bad 模型会输出非法 SMILES
            smi = (WRONG.get(g["smiles"], "CCCC") if good else "C1CC") if wrong else g["smiles"]
            out.append({"item_id": g["item_id"], "smiles": smi, "confidence": 0.6 if wrong else 0.97})
        else:
            classes = spec.output.classes
            label = classes[(classes.index(g["label"]) + 1) % len(classes)] if wrong else g["label"]
            out.append({"item_id": g["item_id"], "label": label, "confidence": 0.55 if wrong else 0.96})
    return out


def make_artifact(spec: TaskSpec, out: Path, quality: str = "good", n: int = 600, seed: int = 7) -> Path:
    rng = random.Random(seed)  # noqa: S311 - 合成数据
    nrng = np.random.default_rng(seed)
    good = quality == "good"
    out.mkdir(parents=True, exist_ok=True)
    stages = [spec.runtime.stage_of(m) for m in spec.runtime.triton_models]
    for st in stages:
        d = out / st
        d.mkdir(exist_ok=True)
        if st == "decoder":
            (d / "model.py").write_text("# Triton Python backend: see deploy/triton/model_repository/ocsr_decoder\n",
                encoding="utf-8")
            (d / "model.pt").write_bytes(nrng.bytes(256))
            (d / "decode_config.yaml").write_text("max_len: 256\nbeam: 3\nbeam_max: 5\ntimeout_s: 1.5\n",
                encoding="utf-8")
        else:
            (d / "model.onnx").write_bytes(nrng.bytes(512))
    _, h, w = spec.input.shape
    (out / "preprocess.yaml").write_text(PreprocessConfig(size=(w, h), version=spec.input.preprocess).to_yaml(),
        encoding="utf-8")
    (out / "postprocess.yaml").write_text(yaml.safe_dump({"task_type": spec.task_type.value}), encoding="utf-8")
    mem = {"detector": 1400, "encoder": 2100, "decoder": 3200}
    (out / "resources.yaml").write_text(yaml.safe_dump({"gpu_mem_mb": {s: mem.get(s, 1800) for s in stages}}),
        encoding="utf-8")
    (out / "model_card.md").write_text(f"# {spec.name} demo model\n\nquality={quality}; synthetic weights.\n",
        encoding="utf-8")
    if spec.task_type.value == "ocsr":
        from biopulse_tasks.plugins.ocsr import DEFAULT_VOCAB  # noqa: PLC0415

        (out / "tokenizer").mkdir(exist_ok=True)
        (out / "tokenizer" / "vocab.json").write_text(json.dumps(DEFAULT_VOCAB), encoding="utf-8")

    # G1/G2 parity
    (out / "parity").mkdir(exist_ok=True)
    ref = {"features": nrng.normal(size=(8, 16, 32)).astype(np.float32)}
    noise = 1e-6 if good else 5e-2
    np.savez(out / "parity" / "reference.npz", **ref)
    np.savez(out / "parity" / "onnx.npz", **{k: v + nrng.normal(scale=noise, size=v.shape) for k, v in ref.items()})
    np.savez(out / "parity" / "runtime.npz", **{k: v + nrng.normal(scale=noise, size=v.shape) for k, v in ref.items()})
    golden = _golden(spec, n, rng)
    key = "smiles" if spec.task_type.value == "ocsr" else "label"
    e2e = [{"item_id": g["item_id"], "reference": g[key],
            "runtime": g[key] if good or rng.random() > 0.2 else (WRONG.get(g[key], "C1CC") if key == "smiles"
                                                                  else spec.output.classes[0])} for g in golden]
    (out / "parity" / "e2e.jsonl").write_text("".join(json.dumps(r) + "\n" for r in e2e), encoding="utf-8")

    # G3 perf（perf_analyzer -f 格式，延迟单位 usec）
    (out / "perf").mkdir(exist_ok=True)
    lines = ["Concurrency,Inferences/Second,Client Send,p50 latency,p90 latency,p95 latency,p99 latency"]
    for c in (1, 2, 4, 8, 16):
        p99 = (18 + 3 * c) * 1000 * (1 if good else 4)
        lines.append(f"{c},{60 * c},10,{p99 * 0.6:.0f},{p99 * 0.8:.0f},{p99 * 0.9:.0f},{p99:.0f}")
    (out / "perf" / "perf_analyzer.csv").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # G4 eval
    (out / "eval").mkdir(exist_ok=True)
    (out / "eval" / "golden.jsonl").write_text("".join(json.dumps(r) + "\n" for r in golden), encoding="utf-8")
    preds = _predict(spec, golden, 0.01 if good else 0.3, rng, good)
    (out / "eval" / "predictions.jsonl").write_text("".join(json.dumps(r) + "\n" for r in preds), encoding="utf-8")
    # warmup 样本（FR-REL-17；MOCK/FakeModelServer 下只用于演示格式）
    for st in stages:
        (out / st / "warmup.json").write_text(json.dumps({"request": {"inputs": []}}), encoding="utf-8")
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="biopulse_ml.demo")
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("make-artifact")
    m.add_argument("--task", default="ocsr")
    m.add_argument("--out", required=True, type=Path)
    m.add_argument("--quality", choices=["good", "bad"], default="good")
    m.add_argument("--taskspec-dir", default="./tasks")
    args = ap.parse_args(argv)
    spec = load_taskspec_dir(args.taskspec_dir)[args.task]
    out = make_artifact(spec, args.out, args.quality)
    print(json.dumps({"source_uri": str(out.resolve()), "task": spec.name}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
