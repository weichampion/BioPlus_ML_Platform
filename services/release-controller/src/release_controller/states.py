"""发布状态机定义（SPEC §9.2）。"""

from __future__ import annotations

import datetime as dt
from enum import StrEnum


class S(StrEnum):
    REQUESTED = "REQUESTED"
    PACKAGING = "PACKAGING"
    PACKAGED = "PACKAGED"
    GATING = "GATING"
    GATED = "GATED"
    LOADING = "LOADING"
    LOADED = "LOADED"
    WARMING = "WARMING"
    CANARY = "CANARY"
    PROMOTING = "PROMOTING"
    SUCCEEDED = "SUCCEEDED"
    ROLLING_BACK = "ROLLING_BACK"
    ROLLED_BACK = "ROLLED_BACK"
    # 失败终态
    REJECTED = "REJECTED"
    GATE_FAILED = "GATE_FAILED"
    LOAD_FAILED = "LOAD_FAILED"
    WARMUP_FAILED = "WARMUP_FAILED"
    FAILED = "FAILED"


TERMINAL = {S.SUCCEEDED, S.ROLLED_BACK, S.REJECTED, S.GATE_FAILED, S.LOAD_FAILED, S.WARMUP_FAILED, S.FAILED}
ACTIVE = [s for s in S if s not in TERMINAL]

# 合法迁移（任何非终态都可以 → FAILED）
TRANSITIONS: dict[S, set[S]] = {
    S.REQUESTED: {S.PACKAGING, S.REJECTED},
    S.PACKAGING: {S.PACKAGED},
    S.PACKAGED: {S.GATING},
    S.GATING: {S.GATED, S.GATE_FAILED},
    S.GATED: {S.LOADING},
    S.LOADING: {S.LOADED, S.LOAD_FAILED},
    S.LOADED: {S.WARMING, S.WARMUP_FAILED},
    S.WARMING: {S.CANARY, S.SUCCEEDED},          # SUCCEEDED：dry-run 或首个版本直接成为 stable
    S.CANARY: {S.PROMOTING, S.ROLLING_BACK},
    S.PROMOTING: {S.SUCCEEDED},
    S.SUCCEEDED: {S.ROLLING_BACK},               # 已 promote 的回滚：stable=previous
    S.ROLLING_BACK: {S.ROLLED_BACK},
}

# SPEC §9.2 超时列
TIMEOUTS: dict[S, dt.timedelta] = {
    S.REQUESTED: dt.timedelta(minutes=2),
    S.PACKAGING: dt.timedelta(minutes=30),
    S.PACKAGED: dt.timedelta(minutes=2),
    S.GATING: dt.timedelta(minutes=30),
    S.GATED: dt.timedelta(minutes=5),
    S.LOADING: dt.timedelta(minutes=5),
    S.LOADED: dt.timedelta(minutes=5),
    S.WARMING: dt.timedelta(minutes=2),
    S.PROMOTING: dt.timedelta(minutes=2),
    S.ROLLING_BACK: dt.timedelta(minutes=1),
}

# 这些状态超时不能"失败了事"：继续重试并按事故告警（FR-REL-22）
MUST_COMPLETE = {S.PROMOTING, S.ROLLING_BACK}


def can_transition(src: str, dst: str) -> bool:
    s, d = S(src), S(dst)
    if d == S.FAILED:
        return s not in TERMINAL
    return d in TRANSITIONS.get(s, set())
