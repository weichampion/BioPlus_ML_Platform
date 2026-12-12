"""发布状态机验收（SPEC §9.9 AC-REL-*，FR-REL-*）。"""

from __future__ import annotations

import datetime as dt
import time

from biopulse_core.db import utcnow
from biopulse_core.schema import releases
from rc_testkit import create, make_source
from release_controller.guardrail import NoSli
from sqlalchemy import update


def state(env, rid):
    return env.store.get(rid)["state"]


def bootstrap(env, run="run-1"):
    rel = create(env, run, version="1.0.0")
    env.rec.run_until_idle()
    assert state(env, rel["release_id"]) == "SUCCEEDED"
    return rel


def test_first_release_becomes_stable(env):
    rel = bootstrap(env)
    route = env.rec.d.routes.get("ocsr")
    assert route.stable.release_id == rel["release_id"]
    assert route.canary is None
    # 三模型按 detector → encoder → decoder 顺序加载（SPEC §9.5 saga）
    assert [c.split(":")[0] for c in env.server.load_calls] == ["ocsr_detector", "ocsr_encoder", "ocsr_decoder"]
    steps = {s["step"] for s in env.store.steps(rel["release_id"])}
    assert {"REQUESTED", "PACKAGING", "GATING", "LOADING", "WARMUP_REPORT"} <= steps


def test_training_to_canary_promote_and_rollback(env):
    """AC-REL-01（0 人工步骤到 canary）+ AC-WEB-04（5%→100%→回滚，无 kubectl）。"""
    stable = bootstrap(env)
    rel = create(env, "run-2", version="1.1.0")
    env.rec.run_until_idle()
    rid = rel["release_id"]
    assert state(env, rid) == "CANARY"
    route = env.rec.d.routes.get("ocsr")
    assert route.canary.release_id == rid and route.canary_weight == 1   # TaskSpec.release.steps[0]

    env.rec.set_weight(rid, 100, actor="alice")
    assert env.rec.d.routes.get("ocsr").canary_weight == 100
    env.rec.promote(rid, actor="alice")
    route = env.rec.d.routes.get("ocsr")
    assert state(env, rid) == "SUCCEEDED"
    assert route.stable.release_id == rid and route.previous.release_id == stable["release_id"]

    t0 = time.monotonic()
    env.rec.rollback(rid, actor="sre", reason="drill")
    assert time.monotonic() - t0 < 10                                     # FR-REL-22
    route = env.rec.d.routes.get("ocsr")
    assert state(env, rid) == "ROLLED_BACK"
    assert route.stable.release_id == stable["release_id"]
    events = [e["event"] for e in env.store.events(rid)]
    assert "canary_weight" in events and any(e.startswith("state:SUCCEEDED->ROLLING_BACK") for e in events)


def test_bad_model_is_gated_and_stable_unchanged(env):
    """AC-REL-03：坏模型注入 → GATE_FAILED，stable 不变。"""
    stable = bootstrap(env)
    env.gates.fail_layers = {"G2_runtime"}
    rel = create(env, "run-bad", version="1.2.0")
    env.rec.run_until_idle()
    assert state(env, rel["release_id"]) == "GATE_FAILED"
    assert env.rec.d.routes.get("ocsr").stable.release_id == stable["release_id"]
    assert env.rec.d.routes.get("ocsr").canary is None


def test_gate_report_must_bind_manifest(env):
    """FR-REL-13：复用旧报告（hash 不匹配）即失败。"""
    bootstrap(env)
    env.gates.bind_override = "0" * 64
    rel = create(env, "run-stale", version="1.2.1")
    env.rec.run_until_idle()
    assert state(env, rel["release_id"]) == "GATE_FAILED"


def test_load_failure_compensates(env):
    """FR-REL-03：第 3 个模型 load 失败 → 反序卸载已加载版本，线上 stable 不变。"""
    stable = bootstrap(env)
    env.server.fail_load = {"ocsr_decoder"}
    rel = create(env, "run-loadfail", version="1.3.0")
    env.rec.run_until_idle()
    row = env.store.get(rel["release_id"])
    assert row["state"] == "LOAD_FAILED"
    new_versions = {(m["triton_name"], m["triton_version"]) for m in row["models"]}
    assert not (new_versions & env.server.loaded)
    assert env.rec.d.routes.get("ocsr").stable.release_id == stable["release_id"]


def test_insufficient_gpu_memory(env):
    bootstrap(env)
    env.server.used_mb = env.server.total_mb - 1000
    rel = create(env, "run-oom", version="1.3.1")
    env.rec.run_until_idle()
    row = env.store.get(rel["release_id"])
    assert row["state"] == "FAILED" and row["error_code"] == "INSUFFICIENT_GPU_MEMORY"


def test_guardrail_auto_rollback(env):
    """AC-REL-04：canary 恶化 → 连续 3 个窗口违规后自动回滚。"""
    stable = bootstrap(env)
    rel = create(env, "run-canary", version="1.4.0")
    env.rec.run_until_idle()
    rid = rel["release_id"]
    assert state(env, rid) == "CANARY"
    env.sli.values = {("error_rate", "canary"): 0.08, ("error_rate", "stable"): 0.001}
    for _ in range(3):
        env.rec.tick()
    assert state(env, rid) == "ROLLED_BACK"
    route = env.rec.d.routes.get("ocsr")
    assert route.canary is None and route.stable.release_id == stable["release_id"]


def test_canary_survives_brief_unreadiness(env):
    """C-27：推理服务滚动更新造成的短暂未就绪不回滚；持续未就绪才回滚。"""
    stable = bootstrap(env)
    rel = create(env, "run-roll", version="1.4.1")
    env.rec.run_until_idle()
    rid = rel["release_id"]
    assert state(env, rid) == "CANARY"
    for _ in range(2):                                   # 两轮「未就绪 → 恢复」，计数必须清零
        env.server.fail_ready = {"ocsr_decoder"}
        env.rec.tick()
        env.rec.tick()
        assert state(env, rid) == "CANARY"
        env.server.fail_ready = set()
        env.rec.tick()
    assert env.rec.d.routes.get("ocsr").canary.release_id == rid
    env.server.fail_ready = {"ocsr_decoder"}
    for _ in range(3):
        env.rec.tick()
    assert env.rec.d.routes.get("ocsr").canary is None
    assert env.rec.d.routes.get("ocsr").stable.release_id == stable["release_id"]


def test_canary_holds_without_metrics_source(env):
    """C-27：没有指标源时不自动放量，人工仍可调整并转正。"""
    bootstrap(env)
    env.rec.d.sli = NoSli()
    rel = create(env, "run-blind", version="1.4.2", auto_promote=True)
    env.rec.run_until_idle()
    rid = rel["release_id"]
    with env.engine.begin() as conn:
        conn.execute(update(releases).where(releases.c.release_id == rid).values(
            canary_step_started_at=utcnow() - dt.timedelta(hours=5)))
    env.rec.tick()
    assert state(env, rid) == "CANARY" and env.rec.d.routes.get("ocsr").canary_weight == 1
    env.rec.set_weight(rid, 100, actor="alice")
    env.rec.promote(rid, actor="alice")
    assert state(env, rid) == "SUCCEEDED"


def test_canary_auto_advances_steps(env):
    bootstrap(env)
    rel = create(env, "run-steps", version="1.5.0", auto_promote=True)
    env.rec.run_until_idle()
    rid = rel["release_id"]
    for expected in (5, 25, 100):
        with env.engine.begin() as conn:   # 模拟时间流逝：把阶梯起点拨回 11 分钟前
            conn.execute(update(releases).where(releases.c.release_id == rid).values(
                canary_step_started_at=utcnow() - dt.timedelta(minutes=11)))
        env.rec.tick()
        assert env.rec.d.routes.get("ocsr").canary_weight == expected
    with env.engine.begin() as conn:
        conn.execute(update(releases).where(releases.c.release_id == rid).values(
            canary_step_started_at=utcnow() - dt.timedelta(minutes=11)))
    env.rec.tick()
    assert state(env, rid) == "SUCCEEDED"
    assert env.rec.d.routes.get("ocsr").stable.release_id == rid


def test_controller_crash_during_loading_is_taken_over(env):
    """AC-REL-05：Controller 在 LOADING 被杀 → 租约过期后被接管，不重复 load。"""
    bootstrap(env)
    rel = create(env, "run-crash", version="1.6.0")
    rid = rel["release_id"]
    # 推进到 LOADING 前（GATED）
    for _ in range(10):
        r = env.store.get(rid)
        if r["state"] == "LOADING":
            break
        env.rec.advance(r)
    assert state(env, rid) == "LOADING"
    # 旧副本已 load 了前两个模型后崩溃，且仍持有（已过期的）租约
    for m in env.store.get(rid)["models"][:2]:
        env.server.loaded.add((m["triton_name"], m["triton_version"]))
    with env.engine.begin() as conn:
        conn.execute(update(releases).where(releases.c.release_id == rid).values(
            locked_by="dead-controller", locked_until=utcnow() - dt.timedelta(seconds=1)))
    env.server.load_calls.clear()
    env.rec.run_until_idle()
    assert state(env, rid) == "CANARY"
    assert [c.split(":")[0] for c in env.server.load_calls] == ["ocsr_decoder"]


def test_dry_run_does_not_switch_traffic(env):
    stable = bootstrap(env)
    rel = create(env, "run-dry", version="1.7.0", dry_run=True)
    env.rec.run_until_idle()
    row = env.store.get(rel["release_id"])
    assert row["state"] == "SUCCEEDED"
    route = env.rec.d.routes.get("ocsr")
    assert route.stable.release_id == stable["release_id"] and route.canary is None
    assert not ({(m["triton_name"], m["triton_version"]) for m in row["models"]} & env.server.loaded)


def test_tampered_artifact_rejected_before_load(env):
    """FR-REL-07/08：门禁之后制品被篡改 → 部署前校验失败。"""
    bootstrap(env)
    rel = create(env, "run-tamper", version="1.8.0")
    rid = rel["release_id"]
    for _ in range(10):
        r = env.store.get(rid)
        if r["state"] == "GATED":
            break
        env.rec.advance(r)
    root = env.rec.art_root(env.store.get(rid))
    (root / "encoder" / "model.onnx").write_bytes(b"evil")
    env.rec.run_until_idle()
    row = env.store.get(rid)
    assert row["state"] == "LOAD_FAILED" and "hash:encoder/model.onnx" in row["error_detail"]


def test_trt_single_arch_rejected(env):
    bootstrap(env)
    src = make_source(env.tmp, ["detector", "encoder", "decoder"], trt_arches=("sm_75",))
    rel = create(env, "run-trt", version="1.9.0", runtime="trt", source=src)
    env.rec.run_until_idle()
    row = env.store.get(rel["release_id"])
    assert row["state"] == "FAILED" and row["error_code"] == "ARTIFACT_INCOMPLETE"


def test_classification_uses_same_pipeline(env):
    """FR-TASK-02：新任务类型不改控制器即可发布。"""
    rel = create(env, "run-cls", task="pathology-classification", version="0.1.0")
    env.rec.run_until_idle()
    assert state(env, rel["release_id"]) == "SUCCEEDED"
    route = env.rec.d.routes.get("pathology-classification")
    assert [m.name for m in route.stable.models] == ["pathology_vit"]
    gates = env.read_reports(env.rec.art_root(env.store.get(rel["release_id"])))
    assert "G5_classification" in gates


def test_triton_versions_monotonic(env):
    a = env.store.allocate_triton_version("x")
    b = env.store.allocate_triton_version("x")
    old = env.store.allocate_triton_version("y", now=utcnow() - dt.timedelta(days=3))
    newer = env.store.allocate_triton_version("y")
    assert b == a + 1 and newer > old
