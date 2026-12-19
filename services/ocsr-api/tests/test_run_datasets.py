"""代码运行用的数据集（C-39）：分片上传 → 触发 Airflow → 处理（真实的处理脚本）→ 入库 → 提交运行时解析。"""

from __future__ import annotations

import json

import httpx
import pytest
from api_testkit import Api
from biopulse_core import run_datasets as RD
from biopulse_core.schema import code_runs, run_datasets
from biopulse_pipelines import run_dataset as prep
from ocsr_api.airflow import AirflowClient
from ocsr_api.routers.run_datasets import resolve
from sqlalchemy import insert, select, update
from test_orchestration import FakeAirflow


@pytest.fixture()
def ds(tmp_path, monkeypatch):
    monkeypatch.setattr(RD, "PART_BYTES", 16)
    fake = FakeAirflow()
    api = Api(tmp_path)
    api.state.airflow = AirflowClient("http://airflow", client=httpx.Client(
        base_url="http://airflow", transport=httpx.MockTransport(fake.handler)))
    yield api, fake, tmp_path
    api.close()


def _airflow_runs(api, tmp_path, monkeypatch, did):
    """代替 Airflow：plan → 处理脚本 → register，与 DAG 的三步相同"""
    store = api.state.store
    path = store._path  # noqa: SLF001
    monkeypatch.setattr(store, "presign_get", lambda b, k, expires=0: path(b, k).as_uri())
    conf = RD.plan(api.state.engine, store, did)
    conf["manifest_put"] = None
    monkeypatch.setattr(prep, "ROOT", tmp_path / "datasets")
    m = prep.prepare(conf)
    store.put_bytes(RD.BUCKET, RD.manifest_key(did), json.dumps(m).encode(), overwrite=True)
    return RD.register(api.state.engine, store, did)


def test_upload_process_and_use(ds, monkeypatch):
    api, fake, tmp = ds
    h = api.token()
    rows = [json.dumps({"text": f"第{i}句"}, ensure_ascii=False) for i in range(5)]
    body = "\n".join([*rows, '{"text": "第0句"}']) + "\n"
    data = body.encode()
    r = api.client.post("/v1/run-datasets", headers=h, json={
        "name": "corpus", "files": [{"path": "train/a.jsonl", "size": len(data)}], "options": {"val_ratio": 0}})
    assert r.status_code == 201, r.text
    d = r.json()
    did, n = d["dataset_id"], -(-len(data) // 16)
    assert d["version"] == 1 and d["status"] == "uploading" and d["mount"] == "/data/datasets/corpus"
    # 没传完不能处理
    assert api.client.post(f"/v1/run-datasets/{did}/process", headers=h).status_code == 422
    for i in range(1, n + 1):
        chunk = data[(i - 1) * 16:i * 16]
        assert api.client.put(f"/v1/run-datasets/{did}/parts/{i}", params={"path": "train/a.jsonl"},
                              content=chunk, headers=h).status_code == 200
    # 大小不对、别人上传都拒绝
    assert api.client.put(f"/v1/run-datasets/{did}/parts/1", params={"path": "train/a.jsonl"},
                          content=b"x", headers=h).status_code == 422
    assert api.client.put(f"/v1/run-datasets/{did}/parts/1", params={"path": "train/a.jsonl"}, content=data[:16],
                          headers=api.token(sub="bob")).status_code == 403
    uploaded = api.client.get(f"/v1/run-datasets/{did}", headers=h).json()["uploaded"]
    assert uploaded == {"train/a.jsonl": list(range(1, n + 1))}
    r = api.client.post(f"/v1/run-datasets/{did}/process", headers=h)
    assert r.status_code == 202 and r.json()["status"] == "processing"
    assert ("prepare_run_dataset", did) in fake.runs
    # 还没处理完：提交运行时不能用
    with pytest.raises(Exception, match="dataset not ready"):
        resolve(api.state, _p(), did)
    out = _airflow_runs(api, tmp, monkeypatch, did)
    assert out["rows_out"] == 5
    got = api.client.get(f"/v1/run-datasets/{did}", headers=h).json()
    assert got["status"] == "ready" and got["stats"]["duplicates"] == 1 and got["manifest"]["samples"]
    assert (tmp / "datasets" / did / "train" / "a.jsonl").read_text().count("\n") == 5
    assert api.state.store.list_prefix(RD.BUCKET, RD.raw_prefix(did)) == []            # 原始分片已清掉
    # 提交运行时：按 ID、按名称、按名称:版本
    assert resolve(api.state, _p(), did)["dir"] == "/data/datasets/corpus"
    assert resolve(api.state, _p(), None, "corpus")["id"] == did
    assert resolve(api.state, _p(), None, "corpus:v1")["version"] == 1
    with pytest.raises(Exception, match="dataset not ready"):
        resolve(api.state, _p(), None, "corpus:v2")
    # 同名再建一次是 v2
    r = api.client.post("/v1/run-datasets", headers=h, json={"name": "corpus", "files": [{"path": "b.txt", "size": 3}]})
    assert r.json()["version"] == 2
    # 正在被运行使用时不能删；之后删除会触发 Airflow 清理 17 号机上的文件
    with api.state.engine.begin() as conn:
        conn.execute(insert(code_runs).values(
            run_id="run-x", name="x", tenant="acme", source_dir="", image="i", command="c", cpu=1, memory_gb=2,
            gpumem_mb=0, max_hours=1, code={}, status="running", created_by="alice", dataset_id=did))
    assert api.client.delete(f"/v1/run-datasets/{did}", headers=h).status_code == 409
    with api.state.engine.begin() as conn:
        conn.execute(update(code_runs).values(status="succeeded"))
    assert api.client.delete(f"/v1/run-datasets/{did}", headers=api.token(sub="bob", roles=("ml-engineer",))
                             ).status_code == 403
    assert api.client.delete(f"/v1/run-datasets/{did}", headers=h).status_code == 200
    assert ("delete_run_dataset", f"del-{did}") in fake.runs
    assert [x["version"] for x in api.client.get("/v1/run-datasets", headers=h).json()["items"]] == [2]


def test_server_source_failure_and_retry(ds, monkeypatch):
    api, fake, tmp = ds
    h = api.token()
    assert api.client.post("/v1/run-datasets", headers=h, json={
        "name": "bad", "source": "server", "source_path": "../etc"}).status_code == 422
    r = api.client.post("/v1/run-datasets", headers=h, json={
        "name": "big", "source": "server", "source_path": "/data/models/datasets/minimind"})
    assert r.status_code == 201, r.text
    d = r.json()
    assert d["status"] == "processing" and d["source_path"] == "datasets/minimind"
    # Airflow 里失败了（回调没写上）：读的时候以 Airflow 为准
    fake.runs[("prepare_run_dataset", d["dataset_id"])]["state"] = "failed"
    got = api.client.get(f"/v1/run-datasets/{d['dataset_id']}", headers=h).json()
    assert got["status"] == "failed" and "Airflow" in got["reason"]
    r = api.client.post(f"/v1/run-datasets/{d['dataset_id']}/process", headers=h)
    assert r.status_code == 202 and ("prepare_run_dataset", f"{d['dataset_id']}-r2") in fake.runs
    with api.state.engine.connect() as conn:
        assert conn.execute(select(run_datasets.c.status)).scalar() == "processing"


def test_airflow_missing(tmp_path):
    api = Api(tmp_path)
    try:
        r = api.client.post("/v1/run-datasets", headers=api.token(), json={
            "name": "x", "source": "server", "source_path": "a"})
        assert r.status_code == 503
    finally:
        api.close()


def _p():
    from ocsr_api.auth import Principal
    return Principal(sub="alice", tenant="acme", roles=frozenset({"ml-engineer"}))


def test_run_pod_mounts_dataset():
    import httpx as hx
    from ocsr_api.workspace_runtime import WorkspaceRuntime
    rt = WorkspaceRuntime("bp-dev", "http://arb", "node-b", "10.0.0.9",
                          k8s=hx.Client(base_url="http://k8s", trust_env=False),
                          arbiter=hx.Client(base_url="http://arb", trust_env=False))
    run = {"run_id": "run-1", "cpu": 2, "memory_gb": 4, "gpumem_mb": 0, "max_hours": 1, "command": "python t.py",
           "smoke_command": None, "image": "img", "workspace_id": None,
           "code": {"dataset": {"id": "rds-abc123", "name": "corpus", "version": 2, "dir": "/data/datasets/corpus"}}}
    spec = rt.run_template(run)["spec"]
    c = spec["containers"][0]
    m = next(x for x in c["volumeMounts"] if x["name"] == "datasets")
    assert m == {"name": "datasets", "mountPath": "/data/datasets/corpus", "readOnly": True, "subPath": "rds-abc123"}
    assert {"name": "DATASET_DIR", "value": "/data/datasets/corpus"} in c["env"]
    v = next(x for x in spec["volumes"] if x["name"] == "datasets")
    assert v["persistentVolumeClaim"] == {"claimName": "workspace-datasets", "readOnly": True}
    run["code"] = {}
    assert "datasets" not in str(rt.run_template(run)["spec"]["volumes"])


def test_huggingface_source(ds):
    api, fake, tmp = ds
    h = api.token()
    for bad in ("https://huggingface.co/bert-base-chinese", "imdb", "org/ds/x"):
        r = api.client.post("/v1/run-datasets", headers=h, json={"name": "hf", "source": "hf", "source_path": bad})
        assert r.status_code == 422, bad
    r = api.client.post("/v1/run-datasets", headers=h, json={
        "name": "hf", "source": "hf", "options": {"to_jsonl": True},
        "source_path": "https://hf-mirror.com/datasets/org/ds/tree/v1.0/data/zh"})
    assert r.status_code == 201, r.text
    d = r.json()
    assert d["status"] == "processing" and d["source_path"] == "org/ds"
    assert d["options"]["revision"] == "v1.0" and d["options"]["include"] == ["data/zh"] and d["options"]["to_jsonl"]
    assert ("prepare_run_dataset", d["dataset_id"]) in fake.runs
    conf = RD.plan(api.state.engine, api.state.store, d["dataset_id"])
    assert conf["hf"] == {"repo": "org/ds", "revision": "v1.0", "include": ["data/zh"]} and "files" not in conf
    r = api.client.post("/v1/run-datasets", headers=h, json={"name": "hf", "source": "hf", "source_path": "org/ds",
                                                              "options": {"include": ["../x"]}})
    assert r.status_code == 422
    r = api.client.post("/v1/run-datasets", headers=h, json={"name": "hf", "source": "hf", "source_path": "org/ds"})
    assert r.json()["version"] == 2 and r.json()["options"].get("revision") is None


def test_cpu_pods_hide_gpu():
    """不要 GPU 的 Pod 屏蔽显卡（镜像或用户 env 里的 NVIDIA_VISIBLE_DEVICES=all 盖不掉），要 GPU 的不动"""
    import httpx as hx
    from ocsr_api.workspace_runtime import WorkspaceRuntime
    rt = WorkspaceRuntime("bp-dev", "http://arb", "node-b", "10.0.0.9",
                          k8s=hx.Client(base_url="http://k8s", trust_env=False),
                          arbiter=hx.Client(base_url="http://arb", trust_env=False))
    run = {"run_id": "run-1", "cpu": 2, "memory_gb": 4, "gpumem_mb": 0, "max_hours": 1, "command": "python t.py",
           "smoke_command": None, "image": "img", "workspace_id": None, "code": {},
           "env": {"NVIDIA_VISIBLE_DEVICES": "all"}}

    def visible(r):
        env = rt.run_template(r)["spec"]["containers"][0]["env"]
        return [e["value"] for e in env if e["name"] == "NVIDIA_VISIBLE_DEVICES"]

    assert visible(run) == ["void"]
    assert visible({**run, "gpumem_mb": 4096, "env": {}}) == []
