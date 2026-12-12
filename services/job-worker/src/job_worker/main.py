"""job-worker 入口：`job-worker run`（异步任务）/ `job-worker miner`（HardExampleMiner）。"""

from __future__ import annotations

import argparse
import asyncio
import os
import socket
import time

from biopulse_core.config import Settings
from biopulse_core.db import make_engine
from biopulse_core.events import make_event_bus
from biopulse_core.logjson import setup_logging
from biopulse_core.redisx import make_redis
from biopulse_core.storage import make_object_store

from .inferencer import HttpPageInferencer
from .miner import HardExampleMiner
from .worker import JobWorker, WorkerConfig


def worker_credentials(settings: Settings) -> dict[str, str]:
    """生产：平台服务账号 API Key（tenant="*"，role=service）；dev：用 AUTH_DEV_SECRET 自签短期 JWT。"""
    key = os.environ.get("WORKER_API_KEY")
    if key:
        return {"X-API-Key": key}
    if settings.auth_mode != "dev":
        raise SystemExit("WORKER_API_KEY is required outside AUTH_MODE=dev")
    import jwt  # noqa: PLC0415

    now = int(time.time())
    token = jwt.encode({"iss": "biopulse-dev", "sub": "job-worker", "tenant": "platform", "tenants": ["*"],
                        "roles": ["service"], "iat": now, "exp": now + 30 * 86400}, settings.auth_dev_secret,
                       algorithm="HS256")
    return {"Authorization": f"Bearer {token}"}


def main() -> None:  # pragma: no cover - 进程入口
    ap = argparse.ArgumentParser(prog="job-worker")
    ap.add_argument("mode", choices=["run", "miner"])
    args = ap.parse_args()
    setup_logging(f"job-worker-{args.mode}")
    settings = Settings.from_env("job-worker")
    engine = make_engine(settings.pg_dsn, create_schema=True)
    redis_client = make_redis(settings.redis_url)
    bus = make_event_bus(settings.event_bus, redis_client=redis_client, kafka_bootstrap=settings.kafka_bootstrap)
    store = make_object_store(settings)
    owner = os.environ.get("WORKER_ID", socket.gethostname())

    if args.mode == "miner":
        miner = HardExampleMiner(engine=engine, bus=bus, store=store, consumer=owner)
        while True:
            miner.run_once()

    inferencer = HttpPageInferencer(
        os.environ.get("OCSR_API_URL", "http://ocsr-api:8080"),
        worker_credentials(settings),
        timeout_s=float(os.environ.get("WORKER_PAGE_TIMEOUT_S", "30.0")),
    )
    worker = JobWorker(
        engine=engine,
        store=store,
        redis_client=redis_client,
        bus=bus,
        inferencer=inferencer,
        config=WorkerConfig(
            owner=owner,
            max_inflight_pages=int(os.environ.get("MAX_INFLIGHT_PAGES", "4")),
            gpu_tokens=int(os.environ.get("GPU_QUEUE_TOKENS", "16")),
            capacity=int(os.environ.get("JOB_MAX_RUNNING", "8")),
            worker_concurrency=int(os.environ.get("WORKER_CONCURRENCY", "4")),
            aging_s=float(os.environ.get("JOB_AGING_SECONDS", "0")),
        ),
    )

    asyncio.run(worker.run_pool())


if __name__ == "__main__":  # pragma: no cover
    main()
