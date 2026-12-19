"""job-worker 验收：断点续跑 / 部分失败 / 取消 / webhook / HardExampleMiner（SPEC §6.2）。"""

from __future__ import annotations

import asyncio
import json

import httpx
import pymupdf as fitz
import pytest
from api_testkit import Api
from biopulse_core.schema import job_pages, jobs, predictions, review_items
from job_worker.inferencer import LocalPageInferencer, PageError
from job_worker.miner import HardExampleMiner, selection_score
from job_worker.webhook import sign, verify
from job_worker.worker import JobWorker, WorkerConfig
from sqlalchemy import insert, select, update


def make_pdf(pages: int = 3) -> bytes:
    doc = fitz.open()
    for i in range(pages):
        page = doc.new_page(width=400, height=500)
        page.draw_circle((150 + 20 * i, 200), 60 + 5 * i, color=(0, 0, 0), width=2)
        page.draw_line((50, 50 + 10 * i), (300, 400), color=(0, 0, 0), width=3)
    return doc.tobytes()


@pytest.fixture()
def rig(tmp_path):
    api = Api(tmp_path)
    calls = []
    base = LocalPageInferencer(api.state.orchestrator)

    async def inferencer(**kw):
        calls.append(kw["page_no"])
        if kw["page_no"] in rig_fail:
            raise PageError("model_unavailable", "boom", True)
        return await base(**kw)

    rig_fail: set[int] = set()
    sent = []

    def handler(request: httpx.Request) -> httpx.Response:
        sent.append(request)
        return httpx.Response(500 if len(sent) <= getattr(handler, "fail_first", 0) else 200)

    worker = JobWorker(engine=api.state.engine, store=api.state.store, redis_client=api.state.redis,
                       bus=api.state.bus, inferencer=inferencer,
                       config=WorkerConfig(owner="w1", retry_base_s=0.0),
                       http_client=httpx.Client(transport=httpx.MockTransport(handler)), sleep=lambda s: None)

    class R:
        pass

    r = R()
    r.api, r.worker, r.calls, r.fail, r.sent, r.handler = api, worker, calls, rig_fail, sent, handler
    yield r
    api.close()


def submit(rig, pages=3, key=None) -> str:
    h = rig.api.token()
    if key:
        h["Idempotency-Key"] = key
    r = rig.api.client.post("/v1/jobs", files={"file": ("doc.pdf", make_pdf(pages), "application/pdf")},
                            data={"task": "ocsr"}, headers=h)
    assert r.status_code == 202, r.text
    return r.json()["job_id"]


def job(rig, jid):
    return rig.api.client.get(f"/v1/jobs/{jid}", headers=rig.api.token()).json()


def test_pdf_job_end_to_end_with_exports(rig):
    jid = submit(rig)
    assert asyncio.run(rig.worker.run_once())
    j = job(rig, jid)
    assert j["status"] == "succeeded" and j["partial"] is False
    assert j["progress"]["pages_total"] == 3 and j["progress"]["pages_done"] == 3
    lines = rig.api.client.get(j["results_url"], headers=rig.api.token()).text.strip().splitlines()
    rows = [json.loads(x) for x in lines]
    assert rows and {r["page_no"] for r in rows} == {0, 1, 2} and all(r["job_id"] == jid for r in rows)
    csv = rig.api.client.get(f"{j['results_url']}?format=csv", headers=rig.api.token())
    assert csv.headers["content-type"].startswith("text/csv") and "inchikey" in csv.text.splitlines()[0]
    sdf = rig.api.client.get(f"{j['results_url']}?format=sdf", headers=rig.api.token())
    assert "$$$$" in sdf.text


def test_resume_skips_done_pages(rig):
    """FR-JOB-01：已处理页不重复。"""
    jid = submit(rig)
    with rig.api.state.engine.begin() as conn:
        conn.execute(insert(job_pages).values(job_id=jid, page_no=0, status="done", attempt=1,
                                              result={"items": [], "model": {"version": "x"}}))
        conn.execute(update(jobs).where(jobs.c.job_id == jid).values(pages_done=1))
    asyncio.run(rig.worker.run_once())
    assert sorted(rig.calls) == [1, 2]
    assert job(rig, jid)["progress"]["pages_done"] == 3


def test_page_failure_is_partial_and_dlq(rig):
    """FR-JOB-02：单页失败不阻塞整份任务；失败页 3 次重试后进 DLQ。"""
    rig.fail.add(1)
    jid = submit(rig)
    asyncio.run(rig.worker.run_once())
    j = job(rig, jid)
    assert j["status"] == "succeeded" and j["partial"] is True and j["progress"]["pages_failed"] == 1
    assert rig.calls.count(1) == 3
    dlq = rig.api.state.bus.consume("biopulse.dlq.v1", "t", "c", block_ms=0)
    assert any(e.payload.get("page_no") == 1 for _, e in dlq)
    # 修复后续跑：失败页重试成功，计数被修正
    rig.fail.clear()
    with rig.api.state.engine.begin() as conn:
        conn.execute(update(jobs).where(jobs.c.job_id == jid).values(status="queued"))
    asyncio.run(rig.worker.run_once())
    j = job(rig, jid)
    assert j["partial"] is False and j["progress"]["pages_failed"] == 0 and j["progress"]["pages_done"] == 3


def test_cancel_stops_scheduling(rig):
    jid = submit(rig, pages=5)
    with rig.api.state.engine.begin() as conn:
        conn.execute(update(jobs).where(jobs.c.job_id == jid).values(cancel_requested=True))
    asyncio.run(rig.worker.run_once())
    assert job(rig, jid)["status"] == "canceled" and rig.calls == []


def test_webhook_signed_and_retried(rig):
    rig.handler.fail_first = 2
    r = rig.api.client.post("/v1/webhooks", json={"url": "http://hooks.example/cb", "secret": "x" * 32},
                            headers=rig.api.token())
    assert r.status_code == 201
    jid = submit(rig, pages=1)
    asyncio.run(rig.worker.run_once())
    assert len(rig.sent) == 3                                   # 2 次失败 + 1 次成功（FR-API-02）
    req = rig.sent[-1]
    assert verify("x" * 32, req.content, req.headers["X-BioPulse-Signature"])
    assert json.loads(req.content)["job_id"] == jid
    assert not verify("y" * 32, req.content, req.headers["X-BioPulse-Signature"])
    assert sign("k", b"{}", 1).startswith("t=1,v1=")


def test_miner_builds_review_queue(rig):
    submit(rig)
    asyncio.run(rig.worker.run_once())
    rig.api.state.publisher.flush()
    miner = HardExampleMiner(engine=rig.api.state.engine, bus=rig.api.state.bus, store=rig.api.state.store)
    miner.run_once(block_ms=0)
    with rig.api.state.engine.connect() as conn:
        preds = conn.execute(select(predictions)).mappings().all()
        items = conn.execute(select(review_items)).mappings().all()
    assert preds and items
    for it in items:
        assert it["image_uri"].startswith("local://silver-pages/") and it["job_id"]
        assert it["source"] in {"low_confidence", "invalid", "audit"}
    queue = rig.api.client.get("/v1/review/items", headers=rig.api.token()).json()["items"]
    assert len(queue) == len(items)
    if queue:
        detail = rig.api.client.get(f"/v1/review/items/{queue[0]['item_id']}", headers=rig.api.token()).json()
        assert "image_url" in detail
    # 幂等：重复消费不重复入队
    dup = {"item_id": items[0]["item_id"], "tenant": "acme", "task": "ocsr", "task_type": "ocsr", "model": "ocsr",
           "model_version": "v", "prediction": {}, "review_reason": "low_confidence"}
    assert miner.handle(dup) is False


def test_selection_score():
    assert selection_score({"confidence": 0.2, "prediction": {"valid": False}}) == pytest.approx(0.7)
    assert selection_score({"confidence": 0.9, "prediction": {}, "review_reason": "audit"}) == pytest.approx(0.25)


def test_pages_wait_for_an_inference_service_that_is_starting(rig):
    """按需推理服务冷启动（C-40）：503 starting 不消耗重试次数，等它起来后页面照常完成"""
    base = rig.worker.infer
    left = {"n": 5}                                      # 多于 page_attempts（3）

    async def starting_then_ok(**kw):
        if left["n"] > 0:
            left["n"] -= 1
            raise PageError("model_unavailable", "inference service is starting", True, starting=0.01)
        return await base(**kw)

    rig.worker.infer = starting_then_ok
    jid = submit(rig, pages=1)
    assert asyncio.run(rig.worker.run_once())
    assert left["n"] == 0 and job(rig, jid)["status"] == "succeeded"
