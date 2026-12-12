"""API ↔ Airflow：训练任务触发 / 状态同步；数据集接口。"""

from __future__ import annotations

import json

import httpx
import pytest
from api_testkit import Api
from biopulse_core.datasets import DatasetCatalog
from biopulse_core.schema import labels, review_items
from biopulse_core.storage import parse_uri
from ocsr_api.airflow import AirflowClient
from sqlalchemy import insert


class FakeAirflow:
    def __init__(self):
        self.runs: dict[tuple[str, str], dict] = {}
        self.requests = []

    def handler(self, req: httpx.Request) -> httpx.Response:
        self.requests.append(req)
        parts = req.url.path.split("/")             # /api/v1/dags/{dag}/dagRuns[/{run}]
        dag = parts[4]
        if req.method == "POST":
            body = json.loads(req.content)
            key = (dag, body["dag_run_id"])
            if key in self.runs:
                return httpx.Response(409, json={"detail": "exists"})
            self.runs[key] = {"dag_run_id": body["dag_run_id"], "state": "queued", "conf": body["conf"]}
            return httpx.Response(200, json=self.runs[key])
        run = self.runs.get((dag, parts[6]))
        return httpx.Response(200, json=run) if run else httpx.Response(404)


@pytest.fixture()
def orch(tmp_path):
    fake = FakeAirflow()
    api = Api(tmp_path)
    api.state.airflow = AirflowClient("http://airflow", client=httpx.Client(
        base_url="http://airflow", transport=httpx.MockTransport(fake.handler)))
    yield api, fake
    api.close()


def test_training_job_triggers_dag_and_syncs_status(orch):
    api, fake = orch
    r = api.client.post("/v1/training-jobs", json={"task": "pathology-classification", "dataset_version": "path-v1",
                                                   "config_uri": "s3://cfg/linear.yaml"}, headers=api.token())
    assert r.status_code == 202, r.text
    out = r.json()
    tj = out["training_job_id"]
    assert out["orchestrator"]["triggered"] and ("train_to_serve", tj) in fake.runs
    conf = fake.runs[("train_to_serve", tj)]["conf"]
    assert conf["semantic_version"] == "0.1.0" and conf["tenant"] == "acme" and conf["namespace"] == "bp-training-path"
    # Airflow 侧运行成功 → GET 时同步为 succeeded
    fake.runs[("train_to_serve", tj)]["state"] = "running"
    assert api.client.get(f"/v1/training-jobs/{tj}", headers=api.token()).json()["status"] == "running"
    fake.runs[("train_to_serve", tj)]["state"] = "success"
    got = api.client.get(f"/v1/training-jobs/{tj}", headers=api.token()).json()
    assert got["status"] == "succeeded" and got["orchestrator_ref"] == f"airflow:train_to_serve/{tj}"
    # 再触发同一 dag_run_id：409 → 返回已有 run（幂等）
    assert api.state.airflow.trigger("train_to_serve", tj, {})["dag_run_id"] == tj


def test_training_job_when_airflow_down(tmp_path):
    api = Api(tmp_path)
    api.state.airflow = AirflowClient("http://airflow", client=httpx.Client(
        base_url="http://airflow", transport=httpx.MockTransport(lambda r: httpx.Response(503))))
    try:
        r = api.client.post("/v1/training-jobs", json={"task": "ocsr", "dataset_version": "v1", "config_uri": "c"},
                            headers=api.token())
        assert r.status_code == 202 and r.json()["orchestrator"]["triggered"] is False
    finally:
        api.close()


def test_dataset_endpoints(orch):
    api, fake = orch
    cat = DatasetCatalog(api.state.engine)
    cat.register(task_type="ocsr", task_spec="ocsr@0", version="ocsr-v1", snapshot=7, split_version="v1",
                 manifest_uri="local://gold-datasets/ocsr/ocsr-v1/manifest.yaml", manifest_sha256="m",
                 stats={"counts": {"train": 1}}, gate_report={"passed": True, "manifest_sha256": "m"},
                 item_rows=[{"item_id": "it1", "source_uri": "s3://raw/a.pdf", "source_sha256": "s", "group_key": "g",
                             "split": "train", "meta": {}, "status": "ok"}])
    h = api.token()
    assert api.client.get("/v1/datasets", headers=h).json()["items"][0]["gate_passed"] is True
    detail = api.client.get("/v1/datasets/ocsr-v1", headers=h).json()
    assert detail["iceberg_snapshot"] == 7 and detail["gate_report"]["passed"]
    items = api.client.get("/v1/datasets/ocsr-v1/items", headers=h).json()["items"]
    assert items[0]["source_uri"] == "s3://raw/a.pdf"                                   # FR-DATA-11
    assert api.client.get("/v1/datasets/ocsr-v1/lineage", headers=h).json()["releases"] == []
    assert api.client.post("/v1/datasets", json={"task": "ocsr", "version": "ocsr-v1", "sources": "s3://x"},
                           headers=h).status_code == 409                                   # 版本不可变
    r = api.client.post("/v1/datasets", json={"task": "ocsr", "version": "ocsr-v2", "sources": "s3://x",
                                              "train_after": True}, headers=h)
    assert r.status_code == 202 and ("build_dataset", "ds-ocsr-v2") in fake.runs
    assert api.client.get("/v1/datasets", headers=api.token(roles=["viewer"])).status_code == 403


def test_dataset_build_includes_reviewed_items(orch):
    """C-28：include_feedback 只带上本租户已接受 / 修正的最新标签。"""
    api, fake = orch
    h = api.token()
    body = {"task": "ocsr", "version": "ocsr-fb1", "sources": "s3://bronze/base.jsonl", "include_feedback": True}
    assert api.client.post("/v1/datasets", json=body, headers=h).status_code == 400          # 还没有复核结果
    with api.state.engine.begin() as conn:
        for i, (tenant, verdict) in enumerate([("acme", "corrected"), ("acme", "rejected"), ("other", "accepted"),
                                               ("acme", "accepted")]):
            conn.execute(insert(review_items).values(
                item_id=f"fb-{i}", tenant=tenant, task_type="ocsr", task_name="ocsr", source="audit", status=verdict,
                prediction={}, image_uri=f"local://bronze/images/{i}"))
            conn.execute(insert(labels).values(item_id=f"fb-{i}", label_version=1, task_type="ocsr", tenant=tenant,
                                               payload={"smiles": "CCO"}, source="human", review_status=verdict))
        conn.execute(insert(labels).values(item_id="fb-3", label_version=2, task_type="ocsr", tenant="acme",
                                           payload={}, source="human", review_status="rejected"))   # 后来改为拒绝
    r = api.client.post("/v1/datasets", json=body, headers=h)
    assert r.status_code == 202 and r.json()["feedback_items"] == 1
    base, uri = r.json()["conf"]["sources"].split(",")
    assert base == "s3://bronze/base.jsonl"
    bucket, key = parse_uri(uri)
    rows = [json.loads(x) for x in api.state.store.get_bytes(bucket, key).splitlines()]
    assert [x["meta"]["review_item_id"] for x in rows] == ["fb-0"]
    assert rows[0]["annotations"][0]["label"] == {"smiles": "CCO"}
