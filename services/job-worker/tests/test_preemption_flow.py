"""审批式抢占的执行面（C-21）：资源不足 → 低优任务页间暂停 → 加急任务执行 → 低优任务续跑（不重复已完成页）。"""

from __future__ import annotations

import asyncio
import datetime as dt

from api_testkit import Api
from biopulse_core.db import utcnow
from biopulse_core.scheduling import JobScheduler, SchedulerConfig
from biopulse_core.schema import job_pages, jobs
from job_worker.inferencer import LocalPageInferencer
from job_worker.worker import JobWorker, WorkerConfig
from sqlalchemy import select, update
from test_worker import make_pdf


def test_approved_expedite_pauses_and_resumes(tmp_path):
    api = Api(tmp_path)
    try:
        st = api.state
        st.scheduler.cfg = SchedulerConfig(capacity=1)            # 只有 1 个批处理槽位：资源不足
        user = api.token(sub="chemist", roles=["viewer"])
        admin = api.token(sub="sre-1", roles=["sre"])

        low = api.client.post("/v1/jobs", files={"file": ("a.pdf", make_pdf(4), "application/pdf")},
                              data={"task": "ocsr", "priority": "low"}, headers=user).json()["job_id"]
        calls: list[tuple[str, int]] = []
        base = LocalPageInferencer(st.orchestrator)
        state: dict = {"approved": False}

        async def inferencer(**kw):
            calls.append((kw["job_id"], kw["page_no"]))
            if kw["job_id"] == low and kw["page_no"] == 0 and not state["approved"]:
                # 低优任务占着唯一槽位时：用户提交新任务（排队），申请加急，SRE 审批 → 暂停低优任务
                created = api.client.post("/v1/jobs", files={"file": ("b.pdf", make_pdf(1), "application/pdf")},
                                          data={"task": "ocsr"}, headers=user).json()
                assert created["queue"]["blocked_by"] == "capacity"
                state["mine"] = mine = created["job_id"]
                req = api.client.post("/v1/preemptions", json={"target_kind": "job", "target_id": mine,
                                                               "reason": "客户今天要结果"}, headers=user).json()
                assert api.client.post(f"/v1/preemptions/{req['request_id']}/approve", json={},
                                       headers=user).status_code == 403          # 申请人无权审批
                ok = api.client.post(f"/v1/preemptions/{req['request_id']}/approve", json={"note": "批准"},
                                     headers=admin).json()
                assert ok["status"] == "executed" and ok["victims"][0]["id"] == low
                state["approved"] = True
            return await base(**kw)

        worker = JobWorker(engine=st.engine, store=st.store, redis_client=st.redis, bus=st.bus,
                           inferencer=inferencer, config=WorkerConfig(owner="w1", max_inflight_pages=1,
                                                                      retry_base_s=0.0),
                           scheduler=JobScheduler(st.engine, SchedulerConfig(capacity=1)))
        assert asyncio.run(worker.run_once())                       # 低优任务第 1 页后被暂停
        mine = state["mine"]
        view = api.client.get(f"/v1/jobs/{low}", headers=user).json()
        assert view["status"] == "queued" and view["scheduling"]["paused_count"] == 1
        assert "让位于加急任务" in view["scheduling"]["pause_reason"]
        assert view["progress"]["pages_done"] == 1

        assert asyncio.run(worker.run_once())                       # 加急任务优先
        assert api.client.get(f"/v1/jobs/{mine}", headers=user).json()["status"] == "succeeded"
        assert asyncio.run(worker.run_once())                       # 低优任务续跑
        final = api.client.get(f"/v1/jobs/{low}", headers=user).json()
        assert final["status"] == "succeeded" and final["progress"]["pages_done"] == 4
        assert [p for j, p in calls if j == low] == [0, 1, 2, 3]   # 第 0 页不重复处理
        with st.engine.connect() as conn:
            assert conn.execute(select(jobs.c.priority).where(jobs.c.job_id == mine)).scalar() == "urgent"
            assert len(conn.execute(select(job_pages).where(job_pages.c.job_id == low)).all()) == 4
    finally:
        api.close()


def test_order_without_preemption_respects_priority(tmp_path):
    api = Api(tmp_path)
    try:
        st = api.state
        h = api.token()
        ids = {}
        for name, prio in (("low", "low"), ("normal", "normal"), ("high", "high")):
            ids[name] = api.client.post("/v1/jobs", files={"file": (f"{name}.pdf", make_pdf(1), "application/pdf")},
                                        data={"task": "ocsr", "priority": prio}, headers=h).json()["job_id"]
        with st.engine.begin() as conn:      # 让 low 最早提交，验证优先级压过 FIFO
            conn.execute(update(jobs).where(jobs.c.job_id == ids["low"]).values(
                created_at=utcnow() - dt.timedelta(hours=1)))
        order = []
        worker = JobWorker(engine=st.engine, store=st.store, redis_client=st.redis, bus=st.bus,
                           inferencer=LocalPageInferencer(st.orchestrator),
                           config=WorkerConfig(owner="w", retry_base_s=0.0),
                           scheduler=JobScheduler(st.engine, SchedulerConfig(capacity=1, default_tenant_limit=1)))
        for _ in range(3):
            job = worker.claim()
            order.append(job["job_id"])
            asyncio.run(worker.process(job))
        assert order == [ids["high"], ids["normal"], ids["low"]]
    finally:
        api.close()
