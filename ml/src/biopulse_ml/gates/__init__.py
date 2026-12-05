"""发布门禁（SPEC §9.4），在独立 Job 中运行（FR-REL-14），报告绑定 manifest hash（FR-REL-13）。

| 层 | 输入（制品目录内） | 阈值 |
- G1_export：parity/reference.npz vs parity/onnx.npz —— cosine ≥ 0.9995，max_abs ≤ 1e-4
- G2_runtime：parity/onnx.npz vs parity/runtime.npz + parity/e2e.jsonl —— exact ≥ 99.5%，InChIKey ≥ 99.0%，valid ≥ 99.7%
- G3_perf：perf/perf_analyzer.csv + resources.yaml —— P99 ≤ 100ms(ONNX)/80ms(TRT)，≥ minRps，显存 ≤ 18GB
- G4_quality：eval/predictions.jsonl vs golden（+ champion 对比）—— TaskSpec 表达式；切片下降 ≤ 1pp；FR-TRAIN-08
- G5_classification：G4 指标 —— Macro-F1 ≥ 0.90，ECE ≤ 0.05
"""

from __future__ import annotations

import csv
import datetime as dt
import hashlib
import json
from pathlib import Path

import numpy as np
import yaml
from biopulse_tasks import TaskSpec, get_plugin
from biopulse_tasks.common import read_jsonl

from ..eval.bootstrap import paired_bootstrap, release_decision

THRESHOLDS = {
    "G1_export": {"cosine": 0.9995, "max_abs": 1e-4},
    "G2_runtime": {"exact": 0.995, "inchikey": 0.990, "valid": 0.997, "cosine": 0.999},
    "G3_perf": {"p99_ms_onnx": 100.0, "p99_ms_trt": 80.0, "gpu_mem_mb": 18 * 1024},
    "G4_quality": {"max_slice_drop_pp": 1.0},
    "G5_classification": {"macro_f1": 0.90, "ece": 0.05},
}


def manifest_sha256(artifact: Path) -> str:
    return hashlib.sha256((artifact / "manifest.yaml").read_bytes()).hexdigest()


def _report(layer: str, artifact: Path, metrics: dict, failures: list[str], **extra) -> dict:
    return {"layer": layer, "artifact_manifest_sha256": manifest_sha256(artifact), "passed": not failures,
            "metrics": metrics, "failures": failures, "thresholds": THRESHOLDS.get(layer, {}),
            "created_at": dt.datetime.now(dt.UTC).isoformat(), **extra}


def tensor_parity(a: dict, b: dict) -> dict:
    """逐输出张量：余弦相似度最小值与最大绝对误差。"""
    cos, mx = [], 0.0
    for k in a:
        if k not in b or np.shape(a[k]) != np.shape(b[k]):
            return {"cosine_min": 0.0, "max_abs": float("inf"), "shape_mismatch": k}
        x, y = np.asarray(a[k], dtype=np.float64).ravel(), np.asarray(b[k], dtype=np.float64).ravel()
        denom = np.linalg.norm(x) * np.linalg.norm(y)
        cos.append(float(x @ y / denom) if denom else float(np.allclose(x, y)))
        mx = max(mx, float(np.max(np.abs(x - y))) if x.size else 0.0)
    return {"cosine_min": min(cos) if cos else 0.0, "max_abs": mx}


def _load_npz(p: Path) -> dict:
    with np.load(p) as z:
        return {k: z[k] for k in z.files}


def gate_g1(artifact: Path, spec: TaskSpec) -> dict:
    ref, onnx = artifact / "parity" / "reference.npz", artifact / "parity" / "onnx.npz"
    if not (ref.exists() and onnx.exists()):
        return _report("G1_export", artifact, {}, ["missing parity/reference.npz or parity/onnx.npz"])
    m = tensor_parity(_load_npz(ref), _load_npz(onnx))
    th = THRESHOLDS["G1_export"]
    fails = []
    if m["cosine_min"] < th["cosine"]:
        fails.append(f"cosine {m['cosine_min']:.6f} < {th['cosine']}")
    if m["max_abs"] > th["max_abs"]:
        fails.append(f"max_abs {m['max_abs']:.2e} > {th['max_abs']}")
    return _report("G1_export", artifact, m, fails)


def gate_g2(artifact: Path, spec: TaskSpec) -> dict:
    th = THRESHOLDS["G2_runtime"]
    fails, metrics = [], {}
    onnx, rt = artifact / "parity" / "onnx.npz", artifact / "parity" / "runtime.npz"
    if onnx.exists() and rt.exists():
        m = tensor_parity(_load_npz(onnx), _load_npz(rt))
        metrics.update(m)
        if m["cosine_min"] < th["cosine"]:
            fails.append(f"tensor cosine {m['cosine_min']:.6f} < {th['cosine']}")
    e2e = read_jsonl(artifact / "parity" / "e2e.jsonl")
    if not e2e:
        fails.append("missing parity/e2e.jsonl")
    else:
        post = get_plugin(spec.task_type).postprocessor(spec)
        exact = np.mean([r["reference"] == r["runtime"] for r in e2e])
        metrics["exact"] = float(exact)
        if exact < th["exact"]:
            fails.append(f"exact {exact:.4f} < {th['exact']}")
        if spec.task_type.value == "ocsr":
            pr = [(post.decode({"smiles": r["reference"], "score": 1.0}), post.decode({"smiles": r["runtime"],
                                                                                         "score": 1.0})) for r in e2e]
            ik = float(np.mean([a["inchikey"] is not None and a["inchikey"] == b["inchikey"] for a, b in pr]))
            valid = float(np.mean([b["valid"] for _, b in pr]))
            metrics.update(inchikey=ik, valid=valid)
            if ik < th["inchikey"]:
                fails.append(f"inchikey {ik:.4f} < {th['inchikey']}")
            if valid < th["valid"]:
                fails.append(f"valid {valid:.4f} < {th['valid']}")
    return _report("G2_runtime", artifact, metrics, fails)


def parse_perf_csv(path: Path) -> list[dict]:
    """perf_analyzer `-f` 输出：Concurrency, Inferences/Second, ..., p99 latency(usec)。"""
    rows = []
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            rows.append({"concurrency": int(float(r["Concurrency"])),
                         "throughput": float(r["Inferences/Second"]),
                         "p99_ms": float(r["p99 latency"]) / 1000.0})
    return rows


def gate_g3(artifact: Path, spec: TaskSpec, runtime: str) -> dict:
    th = THRESHOLDS["G3_perf"]
    p99_limit = min(th["p99_ms_trt" if runtime == "trt" else "p99_ms_onnx"], spec.slo.p99_ms)
    csv_path = artifact / "perf" / "perf_analyzer.csv"
    if not csv_path.exists():
        return _report("G3_perf", artifact, {}, ["missing perf/perf_analyzer.csv"])
    rows = parse_perf_csv(csv_path)
    ok_rows = [r for r in rows if r["p99_ms"] <= p99_limit]
    best = max(ok_rows, key=lambda r: r["throughput"]) if ok_rows else None
    res_file = artifact / "resources.yaml"
    res = yaml.safe_load(res_file.read_text(encoding="utf-8")) if res_file.exists() else {}
    mem = sum(int(v) for v in (res or {}).get("gpu_mem_mb", {}).values())
    metrics = {"p99_ms": min(r["p99_ms"] for r in rows), "max_rps_within_slo": best["throughput"] if best else 0.0,
               "p99_limit_ms": p99_limit, "gpu_mem_mb": mem, "curve": rows}
    fails = []
    if best is None:
        fails.append(f"no concurrency level meets p99 ≤ {p99_limit}ms")
    elif best["throughput"] < spec.slo.min_rps:
        fails.append(f"throughput {best['throughput']:.1f}/s < {spec.slo.min_rps}/s at p99 ≤ {p99_limit}ms")
    if mem > th["gpu_mem_mb"]:
        fails.append(f"gpu memory {mem}MB > {th['gpu_mem_mb']}MB")
    # 写在 gates/ 下：该目录不进 manifest，不会破坏已签名制品的 hash（FR-REL-07）
    (artifact / "gates" / "metrics").mkdir(parents=True, exist_ok=True)
    (artifact / "gates" / "metrics" / "perf.json").write_text(json.dumps(
        {"p99_ms": metrics["p99_ms"], "max_rps": metrics["max_rps_within_slo"]}), encoding="utf-8")
    return _report("G3_perf", artifact, metrics, fails)


def _per_item_primary(spec: TaskSpec, preds: list[dict], labels: dict[str, dict]) -> dict[str, float]:
    ev = get_plugin(spec.task_type).evaluator(spec)
    return {p["item_id"]: ev.evaluate([p], [labels[p["item_id"]]])[spec.metrics.primary]
            for p in preds if p["item_id"] in labels}


def gate_g4(artifact: Path, spec: TaskSpec, golden: Path) -> dict:
    suite = get_plugin(spec.task_type).gate_suite(spec)
    rep = suite.run(str(artifact), str(golden))
    fails = [f"{g['gate']} (value={g.get('value')})" for g in rep["gates"] if not g["passed"]]
    if rep["n"] == 0:
        fails.append("no predictions on golden set")
    extra = {}
    champ = read_jsonl(artifact / "eval" / "champion_predictions.jsonl")
    if champ:
        labels = {r["item_id"]: r for r in read_jsonl(golden)}
        new = _per_item_primary(spec, read_jsonl(artifact / "eval" / "predictions.jsonl"), labels)
        old = _per_item_primary(spec, champ, labels)
        common = sorted(set(new) & set(old))
        decision = release_decision(paired_bootstrap(np.array([new[i] for i in common]),
                                                     np.array([old[i] for i in common])))
        extra["champion_comparison"] = decision
        if not decision["passed"]:
            fails.append(f"FR-TRAIN-08 not met: delta={decision['delta']:.4f} ci_low={decision['ci_low']:.4f}")
        ev = get_plugin(spec.task_type).evaluator(spec)
        champ_slices = ev.evaluate(champ, list(labels.values())).get("slices", {})
        drop = THRESHOLDS["G4_quality"]["max_slice_drop_pp"] / 100
        for key, vals in rep["metrics"].get("slices", {}).items():
            for v, m in vals.items():
                old_v = champ_slices.get(key, {}).get(v, {}).get(spec.metrics.primary)
                if old_v is not None and m.get(spec.metrics.primary, 0) < old_v - drop:
                    fails.append(f"slice {key}={v} dropped {(old_v - m[spec.metrics.primary]) * 100:.2f}pp")
    return _report("G4_quality", artifact, rep["metrics"], fails, gates=rep["gates"], **extra)


def gate_g5(artifact: Path, spec: TaskSpec, golden: Path) -> dict:
    th = THRESHOLDS["G5_classification"]
    m = get_plugin(spec.task_type).evaluator(spec).evaluate(read_jsonl(artifact / "eval" / "predictions.jsonl"),
                                                            read_jsonl(golden))
    fails = []
    if m.get("macro_f1", 0) < th["macro_f1"]:
        fails.append(f"macro_f1 {m.get('macro_f1', 0):.4f} < {th['macro_f1']}")
    if m.get("ece", 1) > th["ece"]:
        fails.append(f"ece {m.get('ece', 1):.4f} > {th['ece']}")
    return _report("G5_classification", artifact, {k: m[k] for k in ("macro_f1", "top1", "ece") if k in m}, fails)


def run_layers(artifact: Path, spec: TaskSpec, layers: list[str], golden: Path | None) -> dict[str, dict]:
    manifest = yaml.safe_load((artifact / "manifest.yaml").read_text(encoding="utf-8"))
    runtime = manifest.get("runtime", spec.runtime.runtime_kind())
    golden = golden or artifact / "eval" / "golden.jsonl"
    out = {}
    order = ["G1_export", "G2_runtime", "G3_perf", "G4_quality", "G5_classification"]   # G3 先于 G4（perf 指标）
    for layer in sorted(layers, key=order.index):
        if layer == "G1_export":
            rep = gate_g1(artifact, spec)
        elif layer == "G2_runtime":
            rep = gate_g2(artifact, spec)
        elif layer == "G3_perf":
            rep = gate_g3(artifact, spec, runtime)
        elif layer == "G4_quality":
            rep = gate_g4(artifact, spec, golden)
        elif layer == "G5_classification":
            rep = gate_g5(artifact, spec, golden)
        else:
            raise ValueError(f"unknown gate layer {layer}")
        out[layer] = rep
        (artifact / "gates").mkdir(exist_ok=True)
        (artifact / "gates" / f"{layer}.json").write_text(json.dumps(rep, indent=2, default=float), encoding="utf-8")
    return out
