"""数据集构建（SPEC §7.3–§7.6）：用本地引擎跑与 Spark 相同的阶段代码。"""

from __future__ import annotations

import json
import uuid
from pathlib import Path

import pytest
import yaml
from biopulse_core.config import Settings
from biopulse_core.datasets import DatasetCatalog
from biopulse_core.db import make_engine
from biopulse_core.storage import parse_uri
from biopulse_core.webdataset import read_shard
from biopulse_pipelines.dataset import cli
from biopulse_pipelines.dataset.build import BuildRequest, build_dataset, histogram, psi_against
from biopulse_pipelines.dataset.engine import LocalEngine
from biopulse_pipelines.dataset.quality import hamming, phash, phash_bands
from biopulse_pipelines.dataset.stages import Filters, settings_dict
from biopulse_pipelines.dataset.synthetic import classification_sources, ocsr_sources
from biopulse_tasks.repo import TaskSpecRepository
from biopulse_tasks.splits import component_split, leakage_report
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
CLASSES = ["tumor", "normal", "stroma", "necrosis"]


@pytest.fixture()
def env(tmp_path):
    settings = Settings(pg_dsn=f"sqlite:///{tmp_path}/ds.db", object_store="local",
                        object_store_root=str(tmp_path / "objects"), taskspec_dir=str(ROOT / "tasks"))
    db = make_engine(settings.pg_dsn, create_schema=True)

    class E:
        pass

    e = E()
    e.tmp, e.settings, e.db = tmp_path, settings, db
    e.catalog = DatasetCatalog(db)
    e.specs = TaskSpecRepository(db, ROOT / "tasks")

    def build(task, version, sources, **kw):
        th = kw.pop("thresholds", {"min_per_split": 3, "min_per_class": 3})
        req = BuildRequest(task=task, version=version, source_manifest=str(sources), thresholds=th, dpi=72,
                           shard_size=kw.pop("shard_size", 16), **kw)
        return build_dataset(req, engine=LocalEngine(partitions=3), settings=settings_dict(settings),
                             catalog=e.catalog, specs=e.specs)
    e.build = build
    from biopulse_core.storage import make_object_store
    e.store = make_object_store(settings)
    return e


def test_classification_dataset_published_with_lineage(env):
    src = classification_sources(env.tmp / "cls", CLASSES, per_class=24)
    res = env.build("pathology-classification", "path-v0.1", src)
    assert res.passed, res.gate_report["hard_failures"]
    row = env.catalog.get("image_classification", "path-v0.1")
    assert row and row["manifest_sha256"] == res.manifest_sha256
    assert row["gate_report"]["manifest_sha256"] == res.manifest_sha256            # FR-DATA-14
    bucket, key = parse_uri(res.manifest_uri)
    manifest = yaml.safe_load(env.store.get_bytes(bucket, key))
    assert sum(manifest["counts"].values()) == 96 and manifest["task_spec"]["name"] == "pathology-classification"
    # 分片可读、计数与 manifest 一致、标签随样本保存
    total = 0
    for sh in manifest["shards"]:
        samples = list(read_shard(env.store.get_bytes("gold-datasets", sh["key"])))
        assert len(samples) == sh["count"]
        total += len(samples)
        item_id, png, meta = samples[0]
        assert meta["label"]["label"] in CLASSES and Image.open(__import__("io").BytesIO(png)).size == (96, 96)
    assert total == 96
    # 切分按 slide/patient 连通分量：零泄漏
    items = env.catalog.items(row["dataset_id"], limit=500)
    assert len(items) == 96 and {i["split"] for i in items} == {"train", "val", "test"}
    # 同版本重跑：幂等；同版本不同内容：拒绝（版本不可变）
    assert env.build("pathology-classification", "path-v0.1", src).manifest_sha256 == res.manifest_sha256
    other = classification_sources(env.tmp / "cls2", CLASSES, per_class=25, seed=3)
    with pytest.raises(Exception, match="already exists"):
        env.build("pathology-classification", "path-v0.1", other)


def test_ocsr_dedupe_quarantine_reject_and_leakage(env):
    src = ocsr_sources(env.tmp / "ocsr")
    res = env.build("ocsr", "ocsr-v0.1", src)
    assert res.passed, res.gate_report["hard_failures"]
    c = res.counts
    assert c["status_duplicate"] == 1                      # single-dup.png 与原图完全相同：剔除一份、保留一份
    assert c["status_quarantine"] >= 1                     # blurred.png（Laplacian 方差低）
    assert c["status_rejected"] == 1                       # 空 SMILES 不满足 label schema（FR-DATA-04）
    row = env.catalog.get("ocsr", "ocsr-v0.1")
    items = env.catalog.items(row["dataset_id"], limit=500)
    recs = [{**i["meta"], "split": i["split"], "group_key": i["group_key"]} for i in items]
    assert leakage_report(recs, ["group_key", "inchikey", "family_id"])["passed"]     # 三重零交集
    assert all(i["meta"]["label_key"] for i in items)


def test_reviewed_labels_override_and_exact_duplicates_survive(env):
    """C-28：复核回流的同图样本覆盖原标签、保留原泄漏键；完全相同的两份文档保留一份而不是都丢。"""
    src = Path(classification_sources(env.tmp / "fb", CLASSES, per_class=24))
    rows = [json.loads(x) for x in src.read_text().splitlines()]
    first, exact = rows[0], rows[1]
    old = first["annotations"][0]["label"]["label"]
    new = next(c for c in CLASSES if c != old)
    fb = env.tmp / "feedback.jsonl"
    fb.write_text("\n".join(json.dumps(r) for r in [
        {"source_uri": first["source_uri"], "source": "online-review", "license": "internal",
         "meta": {"label_source": "human", "review_item_id": "it-9", "reviewed_at": "2026-12-12"},
         "annotations": [{"page_no": 0, "bbox": None, "label": {"label": new}}]},
        exact]) + "\n")
    res = env.build("pathology-classification", "path-fb", f"{src},{fb}")
    assert res.passed, res.gate_report["hard_failures"]
    row = env.catalog.get("image_classification", "path-fb")
    items = {i["source_uri"]: i for i in env.catalog.items(row["dataset_id"], limit=500)}
    assert len(items) == 96 and res.counts["status_duplicate"] == 2     # 没有多，也没有少
    got = items[first["source_uri"]]
    assert got["meta"]["label_key"] == new and got["meta"]["label_source"] == "human"
    assert got["meta"]["review_item_id"] == "it-9" and got["group_key"] == first["meta"]["slide_id"]
    assert exact["source_uri"] in items


def test_hard_gate_failure_blocks_publish(env):
    src = classification_sources(env.tmp / "cls", CLASSES, per_class=6)
    res = env.build("pathology-classification", "path-small", src,
                    thresholds={"min_per_split": 1000, "min_per_class": 200})
    assert not res.passed and res.report_uri and res.manifest_uri is None
    assert {f["rule"] for f in res.gate_report["hard_failures"]} >= {"min_size:train", "min_per_class"}
    assert env.catalog.get("image_classification", "path-small") is None            # FR-DATA-13


def test_incremental_rebuild_and_psi(env):
    src = classification_sources(env.tmp / "cls", CLASSES, per_class=24)
    env.build("pathology-classification", "path-v1", src)
    before = {p for p in (env.tmp / "objects").rglob("*") if p.is_file()}
    res2 = env.build("pathology-classification", "path-v2", src)
    assert res2.passed, res2.gate_report["hard_failures"]
    after = {p for p in (env.tmp / "objects").rglob("*") if p.is_file()}
    new = {str(p.relative_to(env.tmp / "objects")).split("/")[0] for p in after - before}
    assert new <= {"gold-datasets"}                         # FR-DATA-05：ingest/render/crop 全部命中跳过
    assert "psi_laplacian_var" in res2.gate_report["stats"]
    assert env.catalog.previous("image_classification", "path-v3")["version"] == "path-v2"


def test_cli_exit_codes(env, monkeypatch, tmp_path):
    src = classification_sources(env.tmp / "cls", CLASSES, per_class=24)
    args = ["--task", "pathology-classification", "--version", "cli-v1", "--sources", str(src),
            "--min-per-split", "3", "--min-per-class", "3", "--dpi", "72"]
    code, out = cli.run(cli.parse(args), env.settings)
    assert code == 0 and out["passed"]
    code, _ = cli.run(cli.parse([*args[:3], "cli-v2", *args[4:6], "--min-per-split", "100000"]), env.settings)
    assert code == 1


def test_component_split_merges_leakage_keys():
    recs = [{"item_id": "a", "g": "s1", "fam": "f1"}, {"item_id": "b", "g": "s2", "fam": "f1"},
            {"item_id": "c", "g": "s3", "fam": "f2"}, {"item_id": "d", "g": "s2", "fam": None}]
    out = {r["item_id"]: r for r in component_split(recs, "g", ["fam"], {"train": .5, "val": .25, "test": .25})}
    assert out["a"]["split_group"] == out["b"]["split_group"] == out["d"]["split_group"]
    assert out["a"]["split"] == out["b"]["split"] == out["d"]["split"]


def test_quality_features():
    img = Image.new("RGB", (64, 64), "white")
    h = phash(img)
    assert len(h) == 16 and hamming(h, h) == 0 and len(phash_bands(h)) == 4
    hist = histogram([1, 2, 3, 4, 5, 6, 7, 8, 9, 10])
    assert psi_against(hist, [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]) == pytest.approx(0, abs=1e-6)
    assert psi_against(hist, [10] * 10) > 0.2
    assert Filters().max_phash_hamming == 6 and json.dumps(str(uuid.uuid4()))


def test_build_params_precedence():
    """命令行 > TaskSpec data.build > 平台默认；CIFAR-10 原图 32×32，用平台默认会被全部隔离。"""
    from biopulse_pipelines.dataset import cli
    from biopulse_tasks import load_taskspec_dir

    specs = load_taskspec_dir(Path(__file__).resolve().parents[2] / "tasks")
    base = ["--task", "t", "--version", "v", "--sources", "s"]
    cifar = cli.build_params(cli.parse(base), specs["cifar10-classification"])
    assert cifar["min_side_px"] == 32 and cifar["min_laplacian_var"] == 0 and cifar["min_per_split"] == 1000
    assert cli.build_params(cli.parse(base), specs["ocsr"]) == cli.BUILD_DEFAULTS
    args = cli.parse([*base, "--min-side-px", "16"])
    assert cli.build_params(args, specs["cifar10-classification"])["min_side_px"] == 16
