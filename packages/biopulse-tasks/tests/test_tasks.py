from __future__ import annotations

import copy
import json
from pathlib import Path

import numpy as np
import pytest
from biopulse_tasks import get_plugin, list_plugins, load_taskspec_dir
from biopulse_tasks.datagates import run_data_gates
from biopulse_tasks.gates_expr import evaluate_gates, parse_gate
from biopulse_tasks.metrics import expected_calibration_error, macro_f1
from biopulse_tasks.plugins.ocsr import decode_tokens, encode_smiles, tokenize
from biopulse_tasks.spec import TaskSpec
from biopulse_tasks.splits import group_split, leakage_report
from biopulse_tasks.validation import validate
from pydantic import ValidationError

ROOT = Path(__file__).resolve().parents[3]
SPECS = load_taskspec_dir(ROOT / "tasks")


def test_taskspecs_load_and_plugins_cover_six_protocols():
    assert set(SPECS) >= {"ocsr", "pathology-classification", "cifar10-classification"}
    assert set(list_plugins()) >= {"ocsr", "image_classification"}
    for spec in SPECS.values():
        p = get_plugin(spec.task_type)
        assert p.evaluator(spec).slices() is not None
        assert p.gate_suite(spec).gates()[:4] == ["G1_export", "G2_runtime", "G3_perf", "G4_quality"]
        assert p.ui_renderer(spec).schema()["renderer"] == spec.ui.renderer
        assert p.postprocessor(spec) and p.exporter(spec) and p.data_builder(spec)


def test_taskspec_validation():
    doc = copy.deepcopy(SPECS["ocsr"].to_spec_dict())
    doc["release"]["steps"] = [50, 5]
    with pytest.raises(ValidationError):
        TaskSpec.model_validate(doc)
    doc = copy.deepcopy(SPECS["ocsr"].to_spec_dict())
    doc["metrics"]["gates"] = ["__import__('os') > 1"]
    with pytest.raises(ValidationError):
        TaskSpec.model_validate(doc)
    doc = copy.deepcopy(SPECS["pathology-classification"].to_spec_dict())
    doc["output"].pop("classes")
    with pytest.raises(ValidationError):
        TaskSpec.model_validate(doc)
    assert SPECS["ocsr"].sha256() == TaskSpec.model_validate(SPECS["ocsr"].to_spec_dict()).sha256()


def test_gate_expressions():
    assert parse_gate("p99_ms <= 80").threshold == 80
    r = evaluate_gates(["inchikey_match >= 0.96", "p99_ms <= 80"], {"inchikey_match": 0.97})
    assert not r["passed"] and r["results"][1]["reason"] == "metric_missing"


def test_group_split_is_deterministic_and_leak_free():
    recs = [{"item_id": str(i), "g": f"g{i % 50}", "k": f"k{i % 50}"} for i in range(1000)]
    a = group_split(recs, "g", {"train": 0.8, "val": 0.1, "test": 0.1}, seed="s1")
    b = group_split(list(reversed(recs)), "g", {"train": 0.8, "val": 0.1, "test": 0.1}, seed="s1")
    assert {r["item_id"]: r["split"] for r in a} == {r["item_id"]: r["split"] for r in b}
    assert leakage_report(a, ["g", "k"])["passed"]
    bad = [dict(r) for r in a]
    bad[0]["split"] = "test" if bad[0]["split"] != "test" else "train"
    assert not leakage_report(bad, ["g"])["passed"]


def test_data_gates():
    recs = [{"item_id": str(i), "split": ["train", "val", "test"][i % 3], "group": f"g{i}", "label": "C",
             "phash": f"p{i}"} for i in range(30)]
    rep = run_data_gates(recs, group_key="group", leakage_keys=[], manifest_sha256="abc", dedupe_key="phash",
                         thresholds={"min_per_split": 10})
    assert rep["passed"] and rep["manifest_sha256"] == "abc"
    recs.append(dict(recs[0]))
    rep = run_data_gates(recs, group_key="group", leakage_keys=[], manifest_sha256="abc", dedupe_key="phash",
                         thresholds={"min_per_split": 10})
    assert {f["rule"] for f in rep["hard_failures"]} >= {"item_id_unique", "group_leakage"} or not rep["passed"]
    ocsr_checks = get_plugin("ocsr").data_checks()
    assert ocsr_checks[0]([{"label": "C1CC"}] * 10)[0]["rule"] == "rdkit_valid_rate"


def test_smiles_tokenizer_roundtrip():
    s = "CC(=O)Oc1ccccc1C(=O)O"
    assert "".join(tokenize(s)) == s
    assert decode_tokens(encode_smiles(s)) == (s, True)
    assert decode_tokens(encode_smiles(s)[:-1])[1] is False


def test_ocsr_postprocess_and_evaluator():
    spec = SPECS["ocsr"]
    p = get_plugin("ocsr")
    out = p.postprocessor(spec).decode({"tokens": encode_smiles("c1ccccc1"), "score": np.log(0.5)})
    assert out["valid"] and out["inchikey"] == "UHOVQNZJYSORNB-UHFFFAOYSA-N" and "low_confidence" in out["warnings"]
    bad = p.postprocessor(spec).decode({"smiles": "C1CC", "score": 0.99})
    assert not bad["valid"] and "rdkit_invalid" in bad["warnings"]
    ev = p.evaluator(spec).evaluate(
        [{"item_id": "1", "smiles": "OCC"}, {"item_id": "2", "smiles": "C1CC"}],
        [{"item_id": "1", "smiles": "CCO", "source": "patent"}, {"item_id": "2", "smiles": "CCN", "source": "paper"}])
    assert ev["inchikey_match"] == 0.5 and ev["rdkit_valid"] == 0.5 and ev["slices"]["source"]["patent"]["n"] == 1


def test_classification_metrics_and_gates(tmp_path):
    spec = SPECS["pathology-classification"]
    p = get_plugin("image_classification")
    post = p.postprocessor(spec).decode({"logits": [0.1, 3.0, 0.2, 0.0]})
    assert post["label"] == "normal" and abs(sum(t["prob"] for t in post["top_k"]) - 1) < 1e-3
    labels = [{"item_id": str(i), "label": c, "scanner": "A"} for i, c in enumerate(["tumor", "normal"] * 50)]
    preds = [{"item_id": r["item_id"], "label": r["label"], "confidence": 0.97} for r in labels]
    (tmp_path / "eval").mkdir()
    (tmp_path / "eval" / "predictions.jsonl").write_text("".join(json.dumps(x) + "\n" for x in preds), encoding="utf-8")
    (tmp_path / "metrics").mkdir()
    (tmp_path / "metrics" / "perf.json").write_text(json.dumps({"p99_ms": 12.0}), encoding="utf-8")
    golden = tmp_path / "golden.jsonl"
    golden.write_text("".join(json.dumps(x) + "\n" for x in labels), encoding="utf-8")
    rep = p.gate_suite(spec).run(str(tmp_path), str(golden))
    assert rep["passed"] and rep["metrics"]["macro_f1"] == 1.0
    assert macro_f1(np.array([[5, 0], [5, 0]])) == pytest.approx(1 / 3)
    assert expected_calibration_error(np.array([0.9, 0.9]), np.array([1, 0])) == pytest.approx(0.4)


def test_label_schema_validation():
    schema = get_plugin("ocsr").label_schema(SPECS["ocsr"])
    assert validate({"smiles": "CCO"}, schema) == []
    assert validate({"smiles": ""}, schema) and validate({"x": 1}, schema)
    cls = get_plugin("image_classification").label_schema(SPECS["pathology-classification"])
    assert validate({"label": "tumor"}, cls) == [] and validate({"label": "cat"}, cls)
