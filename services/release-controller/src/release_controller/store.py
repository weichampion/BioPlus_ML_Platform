"""发布状态持久化（FR-REL-09）+ 租约（FR-REL-02）+ 审计事件（SPEC §6.3）。"""

from __future__ import annotations

import datetime as dt
from typing import Any

from biopulse_core.db import utcnow
from biopulse_core.schema import model_routes, release_events, release_steps, releases, triton_versions
from sqlalchemy import and_, insert, or_, select, update
from sqlalchemy.engine import Engine
from sqlalchemy.exc import IntegrityError

from .states import ACTIVE, S, can_transition


class InvalidTransition(RuntimeError):
    pass


class ReleaseStore:
    def __init__(self, engine: Engine) -> None:
        self.engine = engine

    # ------------------------------------------------------------------ 版本号
    def allocate_triton_version(self, triton_name: str, now: dt.datetime | None = None) -> int:
        """FR-REL-06：单调递增整数，形如 YYYYMMDDNN（同日递增，跨日跳到新日期基数）。"""
        now = now or utcnow()
        base = int(now.strftime("%Y%m%d")) * 100
        with self.engine.begin() as conn:
            q = select(triton_versions.c.last_version).where(triton_versions.c.triton_name == triton_name)
            if conn.dialect.name != "sqlite":
                q = q.with_for_update()
            last = conn.execute(q).scalar()
            nxt = max(base + 1, (last or 0) + 1)
            if last is None:
                conn.execute(insert(triton_versions).values(triton_name=triton_name, last_version=nxt))
            else:
                conn.execute(update(triton_versions).where(triton_versions.c.triton_name == triton_name)
                             .values(last_version=nxt))
            return nxt

    # ------------------------------------------------------------------ CRUD
    def create(self, values: dict, actor: str) -> tuple[dict, bool]:
        """幂等创建（FR-REL-12：training_run_id 唯一）。返回 (row, created)。"""
        try:
            with self.engine.begin() as conn:
                conn.execute(insert(releases).values(**values, state=S.REQUESTED.value))
                conn.execute(insert(release_events).values(
                    release_id=values["release_id"], event="created", actor=actor,
                    payload={"training_run_id": values["training_run_id"]}))
            return self.get(values["release_id"]), True
        except IntegrityError:
            with self.engine.connect() as conn:
                row = conn.execute(select(releases).where(
                    releases.c.training_run_id == values["training_run_id"])).mappings().first()
            if row is None:
                raise
            return dict(row), False

    def get(self, release_id: str) -> dict:
        with self.engine.connect() as conn:
            row = conn.execute(select(releases).where(releases.c.release_id == release_id)).mappings().first()
        if row is None:
            raise KeyError(release_id)
        return dict(row)

    def find_by_run(self, training_run_id: str) -> dict | None:
        with self.engine.connect() as conn:
            row = conn.execute(select(releases).where(
                releases.c.training_run_id == training_run_id)).mappings().first()
        return dict(row) if row else None

    def list(self, *, model: str | None = None, state: str | None = None, limit: int = 20,
             cursor: str | None = None) -> list[dict]:
        q = select(releases).order_by(releases.c.release_id.desc()).limit(limit)
        if model:
            q = q.where(releases.c.model == model)
        if state:
            q = q.where(releases.c.state == state)
        if cursor:
            q = q.where(releases.c.release_id < cursor)
        with self.engine.connect() as conn:
            return [dict(r) for r in conn.execute(q).mappings()]

    # ------------------------------------------------------------------ 租约
    def claim(self, owner: str, ttl_s: int = 60, release_id: str | None = None) -> dict | None:
        """抢占一个未被锁定的活跃 release（FR-REL-02：崩溃后租约过期即可被接管）。"""
        now = utcnow()
        until = now + dt.timedelta(seconds=ttl_s)
        free = or_(releases.c.locked_until.is_(None), releases.c.locked_until < now, releases.c.locked_by == owner)
        with self.engine.begin() as conn:
            q = select(releases.c.release_id).where(
                releases.c.state.in_([s.value for s in ACTIVE]), free).order_by(releases.c.updated_at).limit(1)
            if release_id:
                q = q.where(releases.c.release_id == release_id)
            if conn.dialect.name != "sqlite":
                q = q.with_for_update(skip_locked=True)
            rid = conn.execute(q).scalar()
            if rid is None:
                return None
            res = conn.execute(update(releases).where(releases.c.release_id == rid, free)
                               .values(locked_by=owner, locked_until=until))
            if res.rowcount != 1:
                return None
        return self.get(rid)

    def renew(self, release_id: str, owner: str, ttl_s: int = 60) -> bool:
        with self.engine.begin() as conn:
            res = conn.execute(update(releases).where(
                releases.c.release_id == release_id, releases.c.locked_by == owner
            ).values(locked_until=utcnow() + dt.timedelta(seconds=ttl_s)))
            return res.rowcount == 1

    def unlock(self, release_id: str, owner: str) -> None:
        with self.engine.begin() as conn:
            conn.execute(update(releases).where(releases.c.release_id == release_id, releases.c.locked_by == owner)
                         .values(locked_by=None, locked_until=None))

    # ------------------------------------------------------------------ 状态
    def transition(self, release_id: str, src: str, dst: str, *, actor: str = "controller",
                   event_payload: dict | None = None, **fields: Any) -> bool:
        """CAS 迁移：只有当前状态 == src 才生效；非法迁移直接抛错。"""
        if not can_transition(src, dst):
            raise InvalidTransition(f"{src} -> {dst}")
        now = utcnow()
        with self.engine.begin() as conn:
            res = conn.execute(update(releases).where(
                and_(releases.c.release_id == release_id, releases.c.state == src)
            ).values(state=dst, state_entered_at=now, updated_at=now, **fields))
            if res.rowcount != 1:
                return False
            conn.execute(insert(release_events).values(
                release_id=release_id, event=f"state:{src}->{dst}", actor=actor,
                payload={**(event_payload or {}), **{k: v for k, v in fields.items()
                                                    if isinstance(v, (str, int, float, bool, type(None)))}}))
        return True

    def update_fields(self, release_id: str, expected_state: str, **fields: Any) -> bool:
        with self.engine.begin() as conn:
            res = conn.execute(update(releases).where(
                releases.c.release_id == release_id, releases.c.state == expected_state
            ).values(updated_at=utcnow(), **fields))
            return res.rowcount == 1

    # ------------------------------------------------------------------ step / 事件
    def mark_step(self, release_id: str, step: str, status: str, output: dict | None = None,
                  error: str | None = None) -> None:
        now = utcnow()
        with self.engine.begin() as conn:
            exists = conn.execute(select(release_steps.c.attempt).where(
                release_steps.c.release_id == release_id, release_steps.c.step == step)).first()
            values = dict(status=status, output=output or {}, error=error,
                          finished_at=None if status == "RUNNING" else now)
            if exists is None:
                conn.execute(insert(release_steps).values(release_id=release_id, step=step, attempt=1,
                                                          started_at=now, **values))
            else:
                if status == "RUNNING":
                    values.update(attempt=exists.attempt + 1, started_at=now)
                conn.execute(update(release_steps).where(
                    release_steps.c.release_id == release_id, release_steps.c.step == step).values(**values))

    def step(self, release_id: str, step: str) -> dict | None:
        with self.engine.connect() as conn:
            row = conn.execute(select(release_steps).where(
                release_steps.c.release_id == release_id, release_steps.c.step == step)).mappings().first()
        return dict(row) if row else None

    def steps(self, release_id: str) -> list[dict]:
        with self.engine.connect() as conn:
            return [dict(r) for r in conn.execute(select(release_steps).where(
                release_steps.c.release_id == release_id).order_by(release_steps.c.started_at)).mappings()]

    def add_event(self, release_id: str, event: str, payload: dict | None = None, actor: str = "controller") -> None:
        with self.engine.begin() as conn:
            conn.execute(insert(release_events).values(release_id=release_id, event=event, actor=actor,
                                                       payload=payload or {}))

    def events(self, release_id: str) -> list[dict]:
        with self.engine.connect() as conn:
            return [dict(r) for r in conn.execute(select(release_events).where(
                release_events.c.release_id == release_id).order_by(release_events.c.id)).mappings()]

    def save_route_copy(self, model: str, generation: int, config: dict) -> None:
        """路由的 PG 副本：审计与 Redis 丢失时恢复（Redis 是在线读取源）。"""
        with self.engine.begin() as conn:
            exists = conn.execute(select(model_routes.c.model).where(model_routes.c.model == model)).first()
            if exists:
                conn.execute(update(model_routes).where(model_routes.c.model == model).values(
                    generation=generation, config=config, updated_at=utcnow()))
            else:
                conn.execute(insert(model_routes).values(model=model, generation=generation, config=config))
