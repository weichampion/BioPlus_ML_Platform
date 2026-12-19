"""应用依赖容器：所有有状态的客户端在启动时创建一次（FR-API-06：连接复用）。"""

from __future__ import annotations

import os
import threading
from dataclasses import dataclass, field

from biopulse_core.config import Settings, env_int
from biopulse_core.db import make_engine
from biopulse_core.events import TOPIC_SCHEDULING, AsyncPublisher, EventBus, make_event_bus
from biopulse_core.lease import GpuLeaseManager
from biopulse_core.preemption import PreemptionService
from biopulse_core.redisx import make_redis
from biopulse_core.resources import cluster_sources_from_env, sources_from_env
from biopulse_core.scheduling import JobScheduler, SchedulerConfig
from biopulse_core.storage import ObjectStore, make_object_store
from biopulse_tasks import get_plugin
from biopulse_tasks.repo import TaskSpecRepository
from sqlalchemy.engine import Engine

from .airflow import make_airflow_client
from .auth import Authenticator
from .backend import (
    DecimerHttpBackend,
    HybridBackend,
    MockBackend,
    OnnxLocalBackend,
    RemoteOnnxBackend,
    TritonGrpcBackend,
)
from .cache import ResultCache
from .idempotency import IdempotencyStore
from .on_demand import OnDemand
from .orchestrator import Orchestrator
from .quota import QuotaService
from .routes_cache import RouteCache
from .spool import ImageSpool
from .workspace_runtime import runtime_from_env

_UNSET = object()


@dataclass
class AppState:
    settings: Settings
    engine: Engine
    redis: object
    bus: EventBus
    publisher: AsyncPublisher
    store: ObjectStore
    specs: TaskSpecRepository
    auth: Authenticator
    quota: QuotaService
    idem: IdempotencyStore
    cache: ResultCache
    routes: RouteCache
    orchestrator: Orchestrator
    spool: ImageSpool
    leases: GpuLeaseManager
    controller_client: object | None = None
    airflow: object | None = None             # AirflowClient；未配置 AIRFLOW_URL 时为 None（只发事件）
    scheduler: JobScheduler | None = None     # 异步任务排队（C-20）
    preemptions: PreemptionService | None = None   # 加急 / 抢占审批（C-21）
    gpu_sources: list = field(default_factory=list)   # 管理端 GPU 可见性数据源
    cluster_sources: list = field(default_factory=list)  # 管理端 K8s 集群资源总览数据源
    workspace_runtime: object | None = None   # 开发环境（C-32）；未配置 WORKSPACE_NAMESPACE 时为 None
    on_demand_stops: list[threading.Event] = field(default_factory=list)   # 按需 GPU 服务的后台循环（C-40）

    def close(self) -> None:
        for stop in self.on_demand_stops:
            stop.set()
        self.routes.stop()
        self.publisher.close()


def on_demand_from_env(var: str, redis_client) -> OnDemand | None:
    """`<Deployment 名>:<节点>:<显存 MB>`，如 ocsr-infer:llm1:1100；不设 = 常驻部署，不管启停（C-40）"""
    raw = os.environ.get(var, "").strip()
    if not raw:
        return None
    name, node, mb = raw.split(":")
    return OnDemand(name, namespace=os.environ.get("ON_DEMAND_NAMESPACE", "bp-online"), node=node,
                    gpumem_mb=int(mb), arbiter_url=os.environ["GPU_ARBITER_URL"], redis=redis_client,
                    idle_s=env_int("ON_DEMAND_IDLE_S", 600), priority=env_int("ON_DEMAND_PRIORITY", 6000))


def build_state(settings: Settings, *, backend=None, engine=None, redis_client=None, start_background: bool = True,
                controller_client=None, airflow=_UNSET) -> AppState:
    engine = engine or make_engine(settings.pg_dsn, create_schema=True)
    redis_client = redis_client or make_redis(settings.redis_url)
    bus = make_event_bus(settings.event_bus, redis_client=redis_client, kafka_bootstrap=settings.kafka_bootstrap)
    publisher = AsyncPublisher(bus)
    store = make_object_store(settings, public_base_url=os.environ.get("PUBLIC_BASE_URL", "http://localhost:8080"))
    specs = TaskSpecRepository(engine, settings.taskspec_dir)
    for spec, _ in specs.list():          # 启动时加载插件（RDKit 等），避免首个请求承担导入开销
        get_plugin(spec.task_type)
    external_engines: dict[str, str] = {}
    controllers: list[OnDemand | None] = []
    if backend is None:
        kind = os.environ.get("INFERENCE_BACKEND", "mock" if settings.mock_inference else "triton")
        decimer_url = os.environ.get("OCSR_DECIMER_URL", "").strip()
        decimer_ctrl = on_demand_from_env("OCSR_DECIMER_ON_DEMAND", redis_client) if decimer_url else None
        ocsr_be = (DecimerHttpBackend(decimer_url, max_concurrency=env_int("OCSR_DECIMER_CONCURRENCY", 8),
                                      ctrl=decimer_ctrl) if decimer_url else None)
        if ocsr_be is not None:
            external_engines["ocsr"] = "decimer-v2"
        if kind in ("onnx-local", "hybrid"):
            onnx_be = OnnxLocalBackend(os.environ.get("MODEL_REPOSITORY", "./.data/model_repository"))
            backend = HybridBackend(onnx_be, ocsr_be) if ocsr_be is not None else onnx_be
        elif kind == "remote":                       # GPU 推理在独立服务里（C-40），API 只用 CPU
            infer_ctrl = on_demand_from_env("INFER_ON_DEMAND", redis_client)
            remote_be = RemoteOnnxBackend(os.environ["INFER_URL"], infer_ctrl)
            controllers.append(infer_ctrl)
            backend = HybridBackend(remote_be, ocsr_be) if ocsr_be is not None else remote_be
        elif kind == "decimer":
            if ocsr_be is None:
                raise RuntimeError("OCSR_DECIMER_URL is required when INFERENCE_BACKEND=decimer")
            backend = ocsr_be
        elif kind == "mock":
            backend = MockBackend(float(os.environ.get("MOCK_LATENCY_MS", "0")))
        else:
            triton_be = TritonGrpcBackend(settings.triton_url)
            backend = HybridBackend(triton_be, ocsr_be) if ocsr_be is not None else triton_be
        controllers.append(decimer_ctrl)
    routes = RouteCache(redis_client, prepare=getattr(backend, "prewarm", None))
    if start_background:
        for spec, _ in specs.list():      # 启动时同步加载已发布模型：完成前不监听端口，readiness 不通过
            routes.refresh(spec.model_key)
        routes.start()
    cache = ResultCache(redis_client)
    spool = ImageSpool(store)
    # 准入上限 MUST 按实测容量设置（docs/REAL_CASE_CIFAR10.md §5.2）：超过上限快速 429，而不是排队到 P99 超 SLO。
    limits = {"interactive": env_int("MAX_INFLIGHT_INTERACTIVE", 128),
              "batch": env_int("MAX_INFLIGHT_BATCH", 32)}
    orch = Orchestrator(specs=specs, backend=backend, routes=routes, cache=cache, publisher=publisher, spool=spool,
                        mock=settings.mock_inference, limits=limits,
                        external_engines=external_engines)
    leases = GpuLeaseManager(engine)
    scheduler = JobScheduler(engine, SchedulerConfig.from_env())
    preemptions = PreemptionService(engine, scheduler, leases,
                                    publish=lambda key, payload: publisher.publish_nowait(TOPIC_SCHEDULING, key,
                                                                                          payload))
    return AppState(settings=settings, engine=engine, redis=redis_client, bus=bus, publisher=publisher, store=store,
                    specs=specs, auth=Authenticator(settings, engine), quota=QuotaService(redis_client, engine),
                    idem=IdempotencyStore(redis_client), cache=cache, routes=routes, orchestrator=orch, spool=spool,
                    leases=leases, controller_client=controller_client,
                    airflow=make_airflow_client() if airflow is _UNSET else airflow,
                    scheduler=scheduler, preemptions=preemptions, gpu_sources=sources_from_env(),
                    cluster_sources=cluster_sources_from_env(), workspace_runtime=runtime_from_env(),
                    on_demand_stops=[c.start() for c in controllers if c is not None and start_background])
