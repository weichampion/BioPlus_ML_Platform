"""工作台 / 运维控制台需要的后端（SPEC §17.7 C-23）：训练模板、训练详情、模型版本、排队预估、租户配额、平台总览。"""

from __future__ import annotations

import dataclasses
import datetime as dt

import pytest
from biopulse_core.resources import StaticGpuSource
from biopulse_core.schema import jobs, releases, tenants, training_runs
from ocsr_api import metrics
from ocsr_api.slo import PromSlo, _quantile, collect_slo


def test_training_templates_resolve_config(api):
    h = api.token()
    spec = api.client.get("/v1/tasks/cifar10-classification", headers=h).json()["spec"]
    assert [t["id"] for t in spec["training"]["templates"]] == ["quick", "standard", "accurate"]

    def submit(**kw):
        return api.client.post("/v1/training-jobs", headers=h,
                               json={"task": "cifar10-classification", "dataset_version": "cifar-v1", **kw})

    quick = submit(template="quick")
    assert quick.status_code == 202 and quick.json()["conf"]["config_uri"] == "configs/cifar10-resnet18-quick.yaml"
    default = submit()                                                       # 不传：用 default 模板
    assert default.json()["conf"]["config_uri"] == "configs/cifar10-resnet18.yaml"
    custom = submit(template="quick", config_uri="s3://configs/custom.yaml")   # 高级模式优先
    assert custom.json()["conf"]["config_uri"] == "s3://configs/custom.yaml"
    bad = submit(template="nope")
    assert bad.status_code == 422 and bad.json()["details"]["templates"] == ["quick", "standard", "accurate"]
    # ocsr 没有模板：必须给 config_uri
    r = api.client.post("/v1/training-jobs", headers=h, json={"task": "ocsr", "dataset_version": "ocsr-v1"})
    assert r.status_code == 422
    got = api.client.get(f"/v1/training-jobs/{quick.json()['training_job_id']}", headers=h).json()
    assert got["template"] == "quick" and got["runs"] == [] and got["releases"] == []


def _release(conn, rid, version, run_id, state="SUCCEEDED", model="cifar10-classification"):
    conn.execute(releases.insert().values(
        release_id=rid, task_name=model, task_type="image_classification", model=model, semantic_version=version,
        training_run_id=run_id, mlflow_run_id=f"ml-{run_id}", dataset_version="cifar-v1", git_sha="abc",
        source_uri="s3://x", models=[], state=state))


def test_training_detail_and_model_versions(api):
    h = api.token()
    tj = api.client.post("/v1/training-jobs", headers=h, json={"task": "cifar10-classification",
                                                                "dataset_version": "cifar-v1"}).json()
    tid = tj["training_job_id"]
    with api.state.engine.begin() as conn:
        conn.execute(training_runs.insert().values(
            training_run_id="run1", training_job_id=tid, task_type="image_classification", mlflow_run_id="ml1",
            status="succeeded", metrics={"macro_f1": 0.91, "ece": 0.04}, repro_manifest={"seed": 42}))
        _release(conn, "rel1", "1.0.0", "run1")
        _release(conn, "rel0", "0.9.0", "run0", state="ROLLED_BACK")
    got = api.client.get(f"/v1/training-jobs/{tid}", headers=h).json()
    assert got["runs"][0]["metrics"]["macro_f1"] == 0.91 and got["runs"][0]["repro_manifest"] == {"seed": 42}
    assert [r["release_id"] for r in got["releases"]] == ["rel1"]
    v = api.client.get("/v1/models/cifar10-classification/versions", headers=api.token(roles=["viewer"])).json()
    assert v["primary_metric"] == "macro_f1" and "macro_f1 >= 0.85" in v["gates"]
    by_id = {x["release_id"]: x for x in v["versions"]}
    assert by_id["rel1"]["metrics"]["ece"] == 0.04 and by_id["rel1"]["training_job_id"] == tid
    assert by_id["rel0"]["metrics"] is None
    assert api.client.get("/v1/models/nope/versions", headers=h).status_code == 404


def test_queue_estimate_and_usage(api):
    h = api.token(tenant="acme", roles=["viewer"])
    q = api.client.get("/v1/queue", headers=h).json()
    assert q["estimate"]["starts_now"] is True and q["estimate"]["next_eta_s"] == 0
    assert q["usage"] == {"gpu_hours_month": 0.0, "gpu_hours_quota": 200.0}
    api.state.scheduler.cfg = dataclasses.replace(api.state.scheduler.cfg, capacity=0)   # 集群满：新任务要排队
    now = dt.datetime.now(dt.UTC)
    with api.state.engine.begin() as conn:
        for i, secs in enumerate((60, 100, 300)):
            conn.execute(jobs.insert().values(
                job_id=f"j{i}", tenant="other", task_name="ocsr", task_type="ocsr", status="succeeded",
                input_uri="s3://x", input_sha256="0", input_kind="image", options={},
                started_at=now - dt.timedelta(seconds=secs + 5), finished_at=now - dt.timedelta(seconds=5)))
    q = api.client.get("/v1/queue", headers=h).json()
    assert q["estimate"]["starts_now"] is False and q["estimate"]["median_run_s"] == pytest.approx(100, abs=1)
    assert q["estimate"]["next_position"] == 1


def test_tenants_and_quota_patch(api):
    with api.state.engine.begin() as conn:
        conn.execute(tenants.insert().values(tenant_id="lab", name="Lab"))
    admin = api.token(sub="root", tenant="platform", roles=["admin"])
    sre = api.token(sub="sre", tenant="platform", roles=["sre"])
    assert api.client.get("/v1/admin/tenants", headers=api.token(roles=["ml-engineer"])).status_code == 403
    items = {t["tenant_id"]: t for t in api.client.get("/v1/admin/tenants", headers=sre).json()["items"]}
    assert items["lab"]["quota"]["max_concurrent_jobs"] is None                # 没有配额行：用默认
    assert api.client.patch("/v1/admin/tenants/lab/quota", json={"max_concurrent_jobs": 4},
                            headers=sre).status_code == 403                    # 改配额只有 admin
    assert api.client.patch("/v1/admin/tenants/lab/quota", json={}, headers=admin).status_code == 422
    assert api.client.patch("/v1/admin/tenants/zzz/quota", json={"daily_pages": 1}, headers=admin).status_code == 404
    assert api.state.quota.quota("lab").max_concurrent_jobs == 2              # 先进缓存
    r = api.client.patch("/v1/admin/tenants/lab/quota", json={"max_concurrent_jobs": 4, "gpu_hours_month": 50},
                         headers=admin).json()
    assert r["quota"]["max_concurrent_jobs"] == 4 and r["quota"]["gpu_hours_month"] == 50
    assert api.state.quota.quota("lab").max_concurrent_jobs == 4              # 缓存已失效，立即生效
    r = api.client.patch("/v1/admin/tenants/lab/quota", json={"max_queued_jobs": 9}, headers=admin).json()
    assert r["quota"]["max_concurrent_jobs"] == 4 and r["quota"]["max_queued_jobs"] == 9


def test_admin_overview_local_slo_and_alerts(api):
    api.state.gpu_sources = [StaticGpuSource([{"node": "gpu-a", "index": "0", "model": "RTX 3090",
                                               "util_pct": 99, "temp_c": 88}])]
    metrics.REQUESTS.labels(route="infer", status="200", task_type="image_classification",
                            model="cifar10-classification", model_version="1.0.0", tenant="acme", arm="stable").inc()
    metrics.LATENCY.labels("infer", "image_classification", "cifar10-classification", "1.0.0", "stable").observe(0.05)
    assert api.client.get("/v1/admin/overview", headers=api.token(roles=["ml-engineer"])).status_code == 403
    o = api.client.get("/v1/admin/overview", headers=api.token(roles=["sre"])).json()
    assert o["slo"]["source"] == "local" and o["slo"]["requests"] >= 1 and o["slo"]["p99_ms"] is not None
    svc = {s["task"]: s for s in o["services"]}
    assert svc["cifar10-classification"]["slo"]["p99_ms"] == 100
    assert any(a["kind"] == "gpu_temp" for a in o["alerts"])
    assert [a["level"] for a in o["alerts"]] == sorted((a["level"] for a in o["alerts"]),
                                                       key={"critical": 0, "warning": 1, "info": 2}.get)


def test_quantile_matches_promql_interpolation():
    assert _quantile([(0.1, 50), (0.2, 100), (float("inf"), 100)], 0.5) == pytest.approx(0.1)
    assert _quantile([(0.1, 0), (0.2, 100), (float("inf"), 100)], 0.99) == pytest.approx(0.199)
    assert _quantile([(0.1, 10), (float("inf"), 20)], 0.99) == pytest.approx(0.1)   # 落在 +Inf 桶：取上一个边界
    assert _quantile([], 0.99) is None


class _FakeProm:
    def __init__(self, answers):
        self.answers = answers

    def get(self, url, params):
        q = params["query"]
        key = next(k for k in self.answers if k in q)
        return _Resp(self.answers[key])


class _Resp:
    def __init__(self, result):
        self.result = result

    def raise_for_status(self):
        pass

    def json(self):
        return {"data": {"result": self.result}}


def test_prometheus_slo_and_fallback():
    v = lambda x, **m: {"metric": m, "value": [0, str(x)]}                    # noqa: E731
    prom = PromSlo("http://prom", client=_FakeProm({
        "or sum": [v(10.0)],
        "histogram_quantile(0.99, sum by (le, model)": [v(0.05, model="ocsr")],
        "histogram_quantile(0.99, sum by (le)": [v(0.08)],
        "sum by (model) (rate(ocsr_requests_total{status": [v(0.1, model="ocsr")],
        "sum by (model)": [v(9.9, model="ocsr")],
        "sum(rate(ocsr_requests_total{status": [v(0.1)],
    }))
    out = collect_slo(prom)
    assert out["source"] == "prometheus" and out["rps"] == 10.0 and out["p99_ms"] == 80.0
    assert out["error_rate"] == pytest.approx(0.01)
    assert out["models"] == [{"model": "ocsr", "requests": None, "rps": 9.9, "p99_ms": 50.0, "error_rate": 0.01}]

    class Broken:
        def get(self, *a, **k):
            raise RuntimeError("down")
    out = collect_slo(PromSlo("http://prom", client=Broken()))
    assert out["source"] == "local" and out["error"].startswith("prometheus")
    assert metrics.REQUESTS is not None
