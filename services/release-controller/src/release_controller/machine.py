"""发布状态机执行器（SPEC §9.2）。

设计要点
- 每个状态一个 handler；handler 必须幂等（FR-REL-01），因为崩溃后另一个副本会从同一状态重跑；
- 迁移一律 CAS（`WHERE state = src`），并写 `release_events` 审计；
- 失败补偿：LOADING/LOADED 失败反序卸载新版本（FR-REL-03），任何失败都不改 stable 路由（FR-REL-11）；
- 控制器与任务类型无关（FR-TASK-02）：模型列表、门禁层、guardrail、灰度阶梯全部来自 TaskSpec + 插件。
"""

from __future__ import annotations

import datetime as dt
import logging
import threading
import time
from collections.abc import Callable
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path

from biopulse_core.db import as_utc, utcnow
from biopulse_core.routing import ReleaseRef, RouteConflict, RouteWriter, StageRef
from biopulse_tasks import TaskSpec, get_plugin

from . import guardrail, metrics
from .artifact import ArtifactBuilder, ArtifactError, load_manifest
from .gates import GateRunner, judge
from .model_server import ModelRef, ModelServer, check_memory_budget, load_group, unload_group
from .states import MUST_COMPLETE, TERMINAL, TIMEOUTS, S
from .store import ReleaseStore
from .sync import ModelSync
from .warmup import run_warmup

log = logging.getLogger(__name__)


class ReleaseConflict(RuntimeError):
    """手动操作与当前状态不符（API 返回 409）。"""


@dataclass
class ControllerConfig:
    owner: str = "controller-0"
    lease_ttl_s: int = 60
    max_attempts: int = 5
    warmup_n: int = 200
    require_warmup_samples: bool = True
    gpu_headroom_mb: int = 2048
    guardrail_windows: int = 3
    guardrail_interval_s: float = 30.0
    global_dry_run: bool = False


@dataclass
class Deps:
    store: ReleaseStore
    specs: Callable[[str], TaskSpec]
    builder: ArtifactBuilder
    gates: GateRunner
    server: ModelServer
    sync: ModelSync
    routes: RouteWriter
    sli: guardrail.SliSource
    publish: Callable[[str, dict], None] = lambda key, payload: None
    clock: Callable[[], dt.datetime] = utcnow
    config: ControllerConfig = field(default_factory=ControllerConfig)


def to_ref(rel: dict) -> ReleaseRef:
    return ReleaseRef(
        release_id=rel["release_id"], semantic_version=rel["semantic_version"], runtime=rel["runtime"],
        models=tuple(StageRef(stage=m["stage"], name=m["triton_name"], version=int(m["triton_version"]))
                     for m in rel["models"]))


def model_refs(rel: dict) -> list[ModelRef]:
    return [ModelRef(m["stage"], m["triton_name"], int(m["triton_version"])) for m in rel["models"]]


class Reconciler:
    def __init__(self, deps: Deps) -> None:
        self.d = deps
        self.cfg = deps.config
        self._last_guardrail: dict[str, float] = {}
        self._not_ready: dict[str, int] = {}                 # 连续未就绪窗口数

    # ================================================================== 驱动
    def tick(self) -> bool:
        """领取一个 release 并推进到需要等待为止。返回是否领取到工作。"""
        rel = self.d.store.claim(self.cfg.owner, self.cfg.lease_ttl_s)
        if rel is None:
            return False
        rid = rel["release_id"]
        try:
            with self._lease_keeper(rid):
                for _ in range(20):          # 单次领取最多连续推进 20 步
                    if not self.advance(rel):
                        break
                    rel = self.d.store.get(rid)
                    if S(rel["state"]) in TERMINAL:
                        break
        finally:
            self.d.store.unlock(rid, self.cfg.owner)
        return True

    def run_until_idle(self, max_ticks: int = 200) -> None:
        """测试/CLI：反复 tick，直到所有活跃 release 都在等待外部条件。"""
        for _ in range(max_ticks):
            before = {r["release_id"]: r["state"] for r in self.d.store.list(limit=200)}
            worked = self.tick()
            after = {r["release_id"]: r["state"] for r in self.d.store.list(limit=200)}
            if not worked or before == after:
                return

    @contextmanager
    def _lease_keeper(self, release_id: str):
        """长步骤（LOADING 可达 5min）期间持续续租，避免被误接管。"""
        stop = threading.Event()

        def keep():
            while not stop.wait(self.cfg.lease_ttl_s / 3):
                self.d.store.renew(release_id, self.cfg.owner, self.cfg.lease_ttl_s)

        t = threading.Thread(target=keep, daemon=True)
        t.start()
        try:
            yield
        finally:
            stop.set()
            t.join(timeout=1)

    # ================================================================== 单步
    def advance(self, rel: dict) -> bool:
        state = S(rel["state"])
        rid = rel["release_id"]
        if self._timed_out(rel):
            if state in MUST_COMPLETE:
                self.d.store.add_event(rid, "step_timeout_incident", {"state": state.value})
                metrics.RELEASE_INCIDENTS.labels(kind="timeout").inc()
            else:
                self._fail(rel, "STEP_TIMEOUT", f"{state} exceeded {TIMEOUTS[state]}")
                return True
        handler = getattr(self, f"_on_{state.value.lower()}", None)
        if handler is None:
            return False
        self.d.store.mark_step(rid, state.value, "RUNNING")
        try:
            changed = handler(rel)
            self.d.store.mark_step(rid, state.value, "SUCCEEDED" if changed else "RUNNING")
            return changed
        except ArtifactError as exc:
            self.d.store.mark_step(rid, state.value, "FAILED", error=str(exc))
            self._fail(rel, exc.code, str(exc))
            return True
        except Exception as exc:  # noqa: BLE001 - 未知异常：计数重试，超限失败并补偿
            log.exception("release %s state %s failed", rid, state)
            self.d.store.mark_step(rid, state.value, "FAILED", error=repr(exc)[:2000])
            attempt = int(rel["attempt"]) + 1
            self.d.store.update_fields(rid, state.value, attempt=attempt)
            if attempt >= self.cfg.max_attempts and state not in MUST_COMPLETE:
                self._fail(self.d.store.get(rid), "MAX_ATTEMPTS", repr(exc)[:2000])
                return True
            return False

    def _timed_out(self, rel: dict) -> bool:
        limit = TIMEOUTS.get(S(rel["state"]))
        entered = as_utc(rel["state_entered_at"])
        return bool(limit and entered and self.d.clock() - entered > limit)

    def _go(self, rel: dict, dst: S, **fields) -> bool:
        ok = self.d.store.transition(rel["release_id"], rel["state"], dst.value, **fields)
        if ok:
            metrics.RELEASE_TOTAL.labels(state=dst.value).inc()
            entered = as_utc(rel["state_entered_at"])
            if entered:
                metrics.STAGE_DURATION.labels(state=rel["state"]).observe(
                    max(0.0, (self.d.clock() - entered).total_seconds()))
            self.d.publish(rel["release_id"], {"release_id": rel["release_id"], "state": dst.value,
                                               "model": rel["model"]})
        return ok

    def _fail(self, rel: dict, code: str, detail: str, terminal: S = S.FAILED) -> None:
        if S(rel["state"]) in (S.LOADING, S.LOADED, S.WARMING):
            self._compensate_unload(rel)
        self._go(rel, terminal, error_code=code, error_detail=detail[:2000])

    def _compensate_unload(self, rel: dict) -> None:
        """FR-REL-03：反序卸载本 release 新加载的版本；stable 路由不动。"""
        try:
            self.d.sync.remove(rel["models"])
            unload_group(self.d.server, model_refs(rel))
        except Exception:  # noqa: BLE001
            log.exception("compensation unload failed for %s", rel["release_id"])

    def spec(self, rel: dict) -> TaskSpec:
        return self.d.specs(rel["task_name"])

    def art_root(self, rel: dict) -> Path:
        return self.d.builder.artifact_root(rel)

    # ================================================================== handlers
    def _on_requested(self, rel: dict) -> bool:
        try:
            spec = self.spec(rel)
            get_plugin(spec.task_type)
        except KeyError as exc:
            return self._go(rel, S.REJECTED, error_code="UNKNOWN_TASK", error_detail=str(exc))
        if not rel["mlflow_run_id"] or not rel["models"]:
            return self._go(rel, S.REJECTED, error_code="INVALID_REQUEST", error_detail="missing run or models")
        return self._go(rel, S.PACKAGING)

    def _on_packaging(self, rel: dict) -> bool:
        art = self.d.builder.package(rel)
        problems = self.d.builder.verify(art.root, art.manifest_sha256)
        if problems:
            raise ArtifactError("ARTIFACT_VERIFY_FAILED", ",".join(problems))
        uri = self.d.builder.upload(art)
        return self._go(rel, S.PACKAGED, artifact_uri=uri, manifest_sha256=art.manifest_sha256)

    def _required_gates(self, rel: dict) -> list[str]:
        spec = self.spec(rel)
        return get_plugin(spec.task_type).gate_suite(spec).gates()

    def _on_packaged(self, rel: dict) -> bool:
        info = self.d.gates.submit(rel, self.art_root(rel), self._required_gates(rel))
        self.d.store.add_event(rel["release_id"], "gates_submitted", info)
        return self._go(rel, S.GATING)

    def _on_gating(self, rel: dict) -> bool:
        required = self._required_gates(rel)
        reports = self.d.gates.collect(rel, self.art_root(rel), required)
        if reports is None:
            return False                                   # 等待 Gate Job
        passed, failures = judge(reports, required, rel["manifest_sha256"])
        self.d.store.mark_step(rel["release_id"], "GATE_REPORT", "SUCCEEDED" if passed else "FAILED",
                               output={"reports": reports, "failures": failures})
        if not passed:
            return self._go(rel, S.GATE_FAILED, error_code="GATE_FAILED",
                            error_detail=str(failures)[:2000], event_payload={"failures": failures})
        return self._go(rel, S.GATED)

    def _on_gated(self, rel: dict) -> bool:
        manifest = load_manifest(self.art_root(rel))
        required = sum(int(v) for v in manifest.get("resources", {}).get("gpu_mem_mb", {}).values())
        mem = self.d.server.memory()                          # dry-run 同样会 load，必须做预算（FR-REL-15）
        ok, why = check_memory_budget(required, mem, self.cfg.gpu_headroom_mb)
        self.d.store.add_event(rel["release_id"], "memory_budget", {"ok": ok, "detail": why})
        if not ok:
            return self._go(rel, S.FAILED, error_code="INSUFFICIENT_GPU_MEMORY", error_detail=why)
        # 模型注册（MLflow alias 等）属于元数据，不作为运行时依赖（FR-TRAIN-05）
        return self._go(rel, S.LOADING)

    def _on_loading(self, rel: dict) -> bool:
        root = self.art_root(rel)
        problems = self.d.builder.verify(root, rel["manifest_sha256"])   # FR-REL-07/08：部署前再校验
        if problems:
            self._compensate_unload(rel)
            return self._go(rel, S.LOAD_FAILED, error_code="ARTIFACT_VERIFY_FAILED", error_detail=",".join(problems))
        try:
            self.d.sync.sync(root, rel["models"], rel["runtime"])
            load_group(self.d.server, model_refs(rel))
        except Exception as exc:  # noqa: BLE001
            self._compensate_unload(rel)
            return self._go(rel, S.LOAD_FAILED, error_code="LOAD_FAILED", error_detail=str(exc)[:2000])
        return self._go(rel, S.LOADED)

    def _on_loaded(self, rel: dict) -> bool:
        spec = self.spec(rel)
        result = run_warmup(self.d.server, model_refs(rel), self.art_root(rel), n=self.cfg.warmup_n,
                            require_samples=self.cfg.require_warmup_samples)
        budget = 0.8 * spec.slo.p99_ms                       # NFR-PERF-02：保留 20% 余量
        if result.get("passed") and result["model_p99_ms"] > budget:
            result = {**result, "passed": False, "reason": f"p99 {result['model_p99_ms']:.1f}ms > {budget:.1f}ms"}
        self.d.store.mark_step(rel["release_id"], "WARMUP_REPORT", "SUCCEEDED" if result["passed"] else "FAILED",
                               output=result)
        if not result["passed"]:
            self._compensate_unload(rel)
            return self._go(rel, S.WARMUP_FAILED, error_code="WARMUP_FAILED",
                            error_detail=str(result.get("reason") or result)[:2000])
        return self._go(rel, S.WARMING)

    def _all_ready(self, ref: ReleaseRef) -> bool:
        return all(self.d.server.ready(ModelRef(m.stage, m.name, m.version)) for m in ref.models)

    def _on_warming(self, rel: dict) -> bool:
        ref = to_ref(rel)
        if not self._all_ready(ref):                         # FR-REL-21
            self._compensate_unload(rel)
            return self._go(rel, S.FAILED, error_code="NOT_READY", error_detail="models not ready before switch")
        if rel["dry_run"] or self.cfg.global_dry_run:        # FR-REL-05/10：只 load/warmup，不切流
            self._compensate_unload(rel)
            self.d.store.add_event(rel["release_id"], "dry_run_completed", {})
            return self._go(rel, S.SUCCEEDED)
        route = self.d.routes.get(rel["model"])
        if route is None:                                    # 首个版本：直接成为 stable
            cfg = self.d.routes.init_stable(rel["model"], ref)
            self.d.store.save_route_copy(rel["model"], cfg.generation, cfg.to_dict())
            self.d.store.add_event(rel["release_id"], "bootstrap_stable", {"generation": cfg.generation})
            return self._go(rel, S.SUCCEEDED)
        if route.canary is not None and route.canary.release_id != rel["release_id"]:
            return False                                     # 已有别的 canary：排队等待（单 canary 原则）
        spec = self.spec(rel)
        weight = int(rel["canary_weight"]) or spec.release.steps[0]
        if spec.release.strategy == "direct":
            weight = 100
        cfg = self.d.routes.set_canary(rel["model"], ref, weight)
        self.d.store.save_route_copy(rel["model"], cfg.generation, cfg.to_dict())
        metrics.CANARY_WEIGHT.labels(model=rel["model"]).set(weight)
        step_idx = max([i for i, s in enumerate(spec.release.steps) if s <= weight] or [0])
        return self._go(rel, S.CANARY, canary_weight=weight, canary_step=step_idx,
                        canary_step_started_at=self.d.clock(), previous_release_id=route.stable.release_id,
                        guardrail_streak=0)

    def _on_canary(self, rel: dict) -> bool:
        rid = rel["release_id"]
        now_mono = time.monotonic()
        if now_mono - self._last_guardrail.get(rid, -1e9) < self.cfg.guardrail_interval_s:
            return False
        self._last_guardrail[rid] = now_mono
        spec = self.spec(rel)
        if not self._all_ready(to_ref(rel)):
            # 滚动更新 / 重启推理服务时会短暂未就绪：连续 N 个窗口才判定故障，期间不升权重
            misses = self._not_ready[rid] = self._not_ready.get(rid, 0) + 1
            self.d.store.add_event(rid, "canary_not_ready", {"streak": misses})
            if misses < self.cfg.guardrail_windows:
                return False
            self._not_ready.pop(rid, None)
            self.rollback(rid, actor="guardrail", reason=f"canary models not ready {misses}x")
            return True
        self._not_ready.pop(rid, None)
        bad = guardrail.evaluate(self.d.sli, rel["model"], spec.release.guardrails)
        if bad:
            streak = int(rel["guardrail_streak"]) + 1
            self.d.store.update_fields(rid, S.CANARY.value, guardrail_streak=streak)
            self.d.store.add_event(rid, "guardrail_violation", {"streak": streak, "violations": bad})
            if streak >= self.cfg.guardrail_windows:
                self.rollback(rid, actor="guardrail", reason=f"guardrail violated {streak}x: {bad}")
                return True
            return False
        if int(rel["guardrail_streak"]):
            self.d.store.update_fields(rid, S.CANARY.value, guardrail_streak=0)
        if getattr(self.d.sli, "blind", False):              # 没有指标不自动放量，等人工调权重 / 转正 / 回滚
            return False
        started = as_utc(rel["canary_step_started_at"]) or self.d.clock()
        if self.d.clock() - started < dt.timedelta(minutes=spec.release.step_minutes):
            return False
        steps = spec.release.steps
        idx = int(rel["canary_step"])
        if idx + 1 < len(steps):
            self._set_weight(rel, steps[idx + 1], idx + 1, actor="controller")
            return False
        if rel["auto_promote"]:
            self.promote(rid, actor="controller")
            return True
        return False

    def _on_promoting(self, rel: dict) -> bool:
        cfg = self.d.routes.promote(rel["model"], rel["release_id"])
        self.d.store.save_route_copy(rel["model"], cfg.generation, cfg.to_dict())
        metrics.CANARY_WEIGHT.labels(model=rel["model"]).set(0)
        created = as_utc(rel["created_at"])
        if created:
            metrics.TIME_TO_SERVE.observe(max(0.0, (self.d.clock() - created).total_seconds()))
        return self._go(rel, S.SUCCEEDED)

    def _on_rolling_back(self, rel: dict) -> bool:
        t0 = time.monotonic()
        route = self.d.routes.get(rel["model"])
        previous = None
        if route is not None and route.stable.release_id == rel["release_id"]:
            prev_ref = route.previous
            if prev_ref is None and rel["previous_release_id"]:
                prev_ref = to_ref(self.d.store.get(rel["previous_release_id"]))
            if prev_ref is None:
                raise ReleaseConflict("no previous release to roll back to")
            if not self._all_ready(prev_ref):                # SPEC §9.8：旧版本已卸载 → 先 load 再切（降级）
                prev_rel = self.d.store.get(prev_ref.release_id)
                self.d.sync.sync(self.art_root(prev_rel), prev_rel["models"], prev_rel["runtime"])
                load_group(self.d.server, model_refs(prev_rel))
            previous = prev_ref
        if route is not None:
            try:
                cfg = self.d.routes.rollback(rel["model"], rel["release_id"], previous)
                self.d.store.save_route_copy(rel["model"], cfg.generation, cfg.to_dict())
            except RouteConflict:
                return False                                 # 重读重试
        metrics.CANARY_WEIGHT.labels(model=rel["model"]).set(0)
        metrics.ROLLBACK_SECONDS.observe(time.monotonic() - t0)
        ok = self._go(rel, S.ROLLED_BACK)
        if ok:                                               # 切流完成后再释放显存（不影响 10s 指标）
            self._compensate_unload(rel)
        return ok

    # ================================================================== 手动操作（API）
    def _set_weight(self, rel: dict, weight: int, step_idx: int, actor: str) -> None:
        cfg = self.d.routes.set_weight(rel["model"], rel["release_id"], weight)
        self.d.store.save_route_copy(rel["model"], cfg.generation, cfg.to_dict())
        self.d.store.update_fields(rel["release_id"], S.CANARY.value, canary_weight=weight, canary_step=step_idx,
                                   canary_step_started_at=self.d.clock())
        self.d.store.add_event(rel["release_id"], "canary_weight", {"weight": weight}, actor=actor)
        metrics.CANARY_WEIGHT.labels(model=rel["model"]).set(weight)

    def set_weight(self, release_id: str, weight: int, actor: str) -> dict:
        if not 0 <= weight <= 100:
            raise ValueError("weight must be within 0..100")
        rel = self.d.store.get(release_id)
        if rel["state"] != S.CANARY.value:
            raise ReleaseConflict(f"state={rel['state']} is not CANARY")
        steps = self.spec(rel).release.steps
        idx = max([i for i, s in enumerate(steps) if s <= weight] or [0])
        self._set_weight(rel, weight, idx, actor)
        return self.d.store.get(release_id)

    def promote(self, release_id: str, actor: str) -> dict:
        rel = self.d.store.get(release_id)
        if rel["state"] != S.CANARY.value:
            raise ReleaseConflict(f"state={rel['state']} is not CANARY")
        if not self._all_ready(to_ref(rel)):
            raise ReleaseConflict("canary models not ready")  # FR-REL-21
        if not self.d.store.transition(release_id, S.CANARY.value, S.PROMOTING.value, actor=actor):
            raise ReleaseConflict("state changed concurrently")
        self._on_promoting(self.d.store.get(release_id))
        return self.d.store.get(release_id)

    def rollback(self, release_id: str, actor: str, reason: str = "") -> dict:
        """FR-REL-04/22：只写 Redis 路由，目标 ≤ 10s。"""
        rel = self.d.store.get(release_id)
        if rel["state"] not in (S.CANARY.value, S.SUCCEEDED.value, S.ROLLING_BACK.value):
            raise ReleaseConflict(f"state={rel['state']} cannot roll back")
        if rel["state"] == S.SUCCEEDED.value:
            route = self.d.routes.get(rel["model"])
            if route is None or route.stable.release_id != release_id:
                raise ReleaseConflict("release is not the current stable")
            if route.previous is None and not rel["previous_release_id"]:
                raise ReleaseConflict("no previous release to roll back to")
        if rel["state"] != S.ROLLING_BACK.value:
            if not self.d.store.transition(release_id, rel["state"], S.ROLLING_BACK.value, actor=actor,
                                           event_payload={"reason": reason}):
                raise ReleaseConflict("state changed concurrently")
        self._on_rolling_back(self.d.store.get(release_id))
        return self.d.store.get(release_id)
