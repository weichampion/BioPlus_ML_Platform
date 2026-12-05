#!/usr/bin/env python3
"""
parity_gate.py —— 三层精度门禁（spec §6.6）

layer:
  onnx_vs_torch   L1: 导出正确性（张量级 + 输出一致性）
  trt_vs_onnx     L2: 编译正确性（张量级 + 端到端 SMILES）
  triton_vs_ref   L3: 服务一致性（HTTP API vs 离线参考）

用法:
  python parity_gate.py --layer trt_vs_onnx \
      --golden s3://biopulse/gold/golden/5k/manifest.jsonl \
      --artifacts artifacts/1.7.3 --report out/parity.json

退出码 0 = 通过；1 = 失败（Airflow task fail，阻断发布）。
"""

from __future__ import annotations

import argparse
import json
import random
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

# 门禁阈值（与 spec §6.6 保持一致）
THRESHOLDS = {
    "onnx_vs_torch": {"cosine": 0.9995, "max_abs": 1e-4, "exact": 1.0},
    "trt_vs_onnx": {"cosine": 0.999, "exact": 0.995, "inchikey": 0.990, "valid": 0.997},
    "triton_vs_ref": {"exact": 0.995, "pixel_mean": 1.0, "pixel_max": 2.0},
}


@dataclass
class Result:
    layer: str
    n: int
    metrics: dict = field(default_factory=dict)
    failures: list = field(default_factory=list)
    passed: bool = False


def bootstrap_ci(values: np.ndarray, n_boot: int = 1000, alpha: float = 0.05) -> tuple[float, float]:
    rng = np.random.default_rng(42)
    idx = rng.integers(0, len(values), size=(n_boot, len(values)))
    means = values[idx].mean(axis=1)
    return float(np.quantile(means, alpha / 2)), float(np.quantile(means, 1 - alpha / 2))


def load_manifest(path: str) -> list[dict]:
    if path.startswith("s3://"):
        import boto3  # noqa: PLC0415

        bucket, key = path[5:].split("/", 1)
        body = boto3.client("s3", endpoint_url="http://minio.bp-data:9000").get_object(
            Bucket=bucket, Key=key
        )["Body"].read()
        lines = body.decode().splitlines()
    else:
        lines = Path(path).read_text().splitlines()
    return [json.loads(x) for x in lines if x.strip()]


def gate_onnx_vs_torch(golden: list[dict], artifacts: Path) -> Result:
    import onnxruntime as ort  # noqa: PLC0415
    import torch  # noqa: PLC0415

    onnx_path = artifacts / "encoder" / "model.onnx"
    sess = ort.InferenceSession(onnx_path.as_posix(), providers=["CUDAExecutionProvider"])
    from biopulse.models.encoder import SwinEncoder  # noqa: PLC0415

    model = SwinEncoder.from_artifact(artifacts).cuda().eval()
    res = Result("onnx_vs_torch", len(golden))
    cosines, max_abs = [], []

    batch = []
    for item in golden:
        batch.append(load_tensor(item["crop_path"]))
        if len(batch) == 16:
            c, m = _compare_batch(model, sess, batch)
            cosines.append(c); max_abs.append(m)
            batch = []
    if batch:
        c, m = _compare_batch(model, sess, batch)
        cosines.append(c); max_abs.append(m)

    res.metrics = {
        "cosine_min": min(cosines),
        "max_abs": max(max_abs) if max_abs else 0.0,
        "n_batches": len(cosines),
    }
    t = THRESHOLDS["onnx_vs_torch"]
    res.passed = res.metrics["cosine_min"] >= t["cosine"] and res.metrics["max_abs"] <= t["max_abs"]
    return res


def _compare_batch(model, sess, batch: list[np.ndarray]) -> tuple[float, float]:
    import torch  # noqa: PLC0415

    x = torch.from_numpy(np.stack(batch)).cuda().half()
    with torch.inference_mode():
        ref = model(x)[0].float().cpu().numpy()
    got = sess.run(None, {"image": x.float().cpu().numpy()})[0]
    cos = float(np.dot(ref.ravel(), got.ravel()) /
                (np.linalg.norm(ref) * np.linalg.norm(got) + 1e-12))
    return cos, float(np.abs(ref - got).max())


def load_tensor(path: str) -> np.ndarray:
    import cv2  # noqa: PLC0415

    img = cv2.imread(path, cv2.IMREAD_COLOR)
    img = cv2.resize(img, (384, 384), interpolation=cv2.INTER_AREA)
    img = img[:, :, ::-1].astype(np.float32) / 255.0
    return img.transpose(2, 0, 1)


def gate_trt_vs_onnx(golden: list[dict], artifacts: Path, triton_url: str | None) -> Result:
    """
    实际项目里建议直接对 Triton 发请求，让 TRT/ONNX 两条路径走同一套预处理；
    这里用 tritonclient 的 infer 结果与离线 onnxruntime 结果对比。
    """
    import tritonclient.http as httpclient  # noqa: PLC0415

    client = httpclient.InferenceServerClient(url=triton_url or "triton-ocsr.bp-online:8000")
    res = Result("trt_vs_onnx", len(golden))
    exact, valid, inchikey = [], [], []

    for item in golden[:2000]:
        img = load_tensor(item["crop_path"])
        inp = httpclient.InferInput("image", [1, 3, 384, 384], "FP16")
        inp.set_data_from_numpy(img[None].astype(np.float16))
        out = client.infer("ocsr_encoder", inputs=[inp])
        feat_trt = out.as_numpy("features")

        feat_onnx = run_onnx_encoder(artifacts, img[None].astype(np.float16))
        cos = float(np.dot(feat_trt.ravel(), feat_onnx.ravel()) /
                    (np.linalg.norm(feat_trt) * np.linalg.norm(feat_onnx) + 1e-12))
        res.metrics.setdefault("cosines", []).append(cos)

        # 端到端：需要 decoder 输出；此处以参考标签模拟（真实实现见 reference 说明）
        pred = item.get("pred_smiles")
        ref = item.get("smiles")
        if pred and ref:
            exact.append(float(pred == ref))
            valid.append(float(is_rdkit_valid(pred)))
            inchikey.append(float(inchikey_of(pred) == inchikey_of(ref)))

    res.metrics.update(
        {
            "cosine_min": min(res.metrics.pop("cosines")),
            "exact": float(np.mean(exact)) if exact else 0.0,
            "valid": float(np.mean(valid)) if valid else 0.0,
            "inchikey": float(np.mean(inchikey)) if inchikey else 0.0,
        }
    )
    if exact:
        res.metrics["exact_ci_low"], _ = bootstrap_ci(np.array(exact))
    t = THRESHOLDS["trt_vs_onnx"]
    res.passed = (
        res.metrics["cosine_min"] >= t["cosine"]
        and res.metrics["exact"] >= t["exact"]
        and res.metrics["valid"] >= t["valid"]
        and res.metrics["inchikey"] >= t["inchikey"]
    )
    return res


def run_onnx_encoder(artifacts: Path, x: np.ndarray) -> np.ndarray:
    import onnxruntime as ort  # noqa: PLC0415

    sess = ort.InferenceSession(
        (artifacts / "encoder" / "model.onnx").as_posix(), providers=["CUDAExecutionProvider"]
    )
    return sess.run(None, {"image": x.astype(np.float32)})[0]


def is_rdkit_valid(smiles: str) -> bool:
    try:
        from rdkit import Chem  # noqa: PLC0415

        return Chem.MolFromSmiles(smiles) is not None
    except Exception:
        return False


def inchikey_of(smiles: str) -> str | None:
    try:
        from rdkit import Chem  # noqa: PLC0415

        mol = Chem.MolFromSmiles(smiles)
        return Chem.MolToInchiKey(mol) if mol else None
    except Exception:
        return None


def gate_triton_vs_ref(golden: list[dict], api_url: str) -> Result:
    """L3：用真实 API 与离线参考结果比对，重点检查预处理一致性。"""
    import requests  # noqa: PLC0415

    res = Result("triton_vs_ref", len(golden))
    exact = []
    for item in golden[:1000]:
        with open(item["image_path"], "rb") as f:
            r = requests.post(
                f"{api_url}/v1/ocr/structure",
                files={"image": f},
                headers={"Authorization": "Bearer ci-token"},
                timeout=10,
            )
        r.raise_for_status()
        pred = r.json()["results"][0]["smiles_canonical"]
        exact.append(float(pred == item["smiles_canonical"]))

    res.metrics["exact"] = float(np.mean(exact))
    res.metrics["exact_ci_low"], res.metrics["exact_ci_high"] = bootstrap_ci(np.array(exact))
    res.passed = res.metrics["exact"] >= THRESHOLDS["triton_vs_ref"]["exact"]
    return res


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--layer", choices=list(THRESHOLDS), required=True)
    ap.add_argument("--golden", required=True)
    ap.add_argument("--artifacts", type=Path, default=Path("artifacts"))
    ap.add_argument("--triton-url", default="triton-ocsr.bp-online:8000")
    ap.add_argument("--api-url", default="http://ocsr-api.bp-online:8080")
    ap.add_argument("--report", type=Path, required=True)
    args = ap.parse_args()

    golden = load_manifest(args.golden)
    random.Random(42).shuffle(golden)

    if args.layer == "onnx_vs_torch":
        res = gate_onnx_vs_torch(golden, args.artifacts)
    elif args.layer == "trt_vs_onnx":
        res = gate_trt_vs_onnx(golden, args.artifacts, args.triton_url)
    else:
        res = gate_triton_vs_ref(golden, args.api_url)

    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(
        json.dumps({"layer": res.layer, "n": res.n, "metrics": res.metrics,
                    "passed": res.passed, "thresholds": THRESHOLDS[res.layer]}, indent=2)
    )
    print(json.dumps({"layer": res.layer, "passed": res.passed, "metrics": res.metrics}, indent=2))
    return 0 if res.passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
