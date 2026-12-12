"""TrainingRunner × gpu-arbiter：排队→授予、抢占→checkpoint+退出码 3+释放、managed 接管（FR-TEN-09/11）。"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "pipelines" / "tests"))
from fake_arbiter import FakeArbiter  # noqa: E402

from biopulse_ml.train.arbiter_lease import ArbiterLeases, holder_label  # noqa: E402
from biopulse_ml.train.runner import EXIT_PREEMPTED, TrainingRunner  # noqa: E402


@pytest.fixture()
def arb():
    a = FakeArbiter()
    yield a
    a.close()


def _runner(tmp_path, leases, **kw):
    saved = []

    def save(p: Path, step: int):
        p.write_text(str(step))
        saved.append(step)

    r = TrainingRunner(job_id="run-7", tenant="team-ocsr", leases=leases, ckpt_dir=tmp_path / "ckpt",
                       save_fn=save, load_fn=lambda p: int(p.read_text()), gpu_id="arbiter", priority=5000,
                       ttl_s=0.3, poll_s=0.02, wait_s=5, install_signal_handlers=False, **kw)
    return r, saved


def test_external_queue_then_grant_then_release(tmp_path, arb, monkeypatch):
    monkeypatch.delenv("GPU_ARBITER_LEASE_ID", raising=False)
    polls = {"n": 0}

    def on_poll(lease):
        polls["n"] += 1
        if polls["n"] >= 2:
            lease["state"] = "HELD"

    arb.on_poll = on_poll
    r, saved = _runner(tmp_path, ArbiterLeases(arb.url, gpumem_mb=6000))
    assert list(r.steps(5)) == [0, 1, 2, 3, 4]
    body = next(iter(arb.leases.values()))["body"]
    assert body["holder"] == "run-7" and body["gpumem_mb"] == 6000 and body["priority"] == 5000
    assert body["resubmit_on_preempt"] is False
    assert polls["n"] >= 2                                     # 排队期间轮询（= 续命）
    assert ("DELETE", "/v1/leases/ls-1") in arb.calls           # 结束后主动释放
    assert saved[-1] == 4


def test_preempting_heartbeat_checkpoints_and_exits_3(tmp_path, arb, monkeypatch):
    monkeypatch.delenv("GPU_ARBITER_LEASE_ID", raising=False)
    arb.on_poll = lambda lease: lease.update(state="HELD")
    r, saved = _runner(tmp_path, ArbiterLeases(arb.url, gpumem_mb=4000))
    arb.heartbeat_state = "preempting"
    with pytest.raises(SystemExit) as ei:
        for _ in r.steps(10_000):
            time.sleep(0.01)
    assert ei.value.code == EXIT_PREEMPTED
    assert saved and r.latest_checkpoint() is not None         # 让出前写了 checkpoint
    assert any(m == "DELETE" for m, _ in arb.calls)            # 释放租约，仲裁器立即把显存交给抢占者
    # 续训：新的 Runner 从 checkpoint 之后的 step 开始
    arb.heartbeat_state = "ok"
    r2, _ = _runner(tmp_path, ArbiterLeases(arb.url, gpumem_mb=4000))
    assert next(iter(r2.steps(10_000))) == saved[-1] + 1


def test_managed_mode_adopts_lease_and_does_not_delete_job(tmp_path, arb, monkeypatch):
    lease = arb.create({"holder": "bp-train-run-7"}, state="HELD")
    monkeypatch.setenv("GPU_ARBITER_LEASE_ID", lease["lease_id"])
    leases = ArbiterLeases(arb.url)
    assert leases.managed
    r, _ = _runner(tmp_path, leases)
    assert list(r.steps(3)) == [0, 1, 2]
    assert not any(m == "DELETE" for m, _ in arb.calls)        # 释放 = Job 结束，不能主动删（会杀掉收尾中的进程）
    assert not any(p == "/v1/leases" for m, p in arb.calls if m == "POST")   # 不重复申请


def test_unreachable_arbiter_is_treated_as_waiting(tmp_path, monkeypatch):
    monkeypatch.delenv("GPU_ARBITER_LEASE_ID", raising=False)
    leases = ArbiterLeases("http://127.0.0.1:9", gpumem_mb=1000, timeout=0.2)
    res = leases.acquire("arbiter", tenant="t", job_id="j", priority=5000)
    assert not res.granted and res.state == "error"
    assert leases.heartbeat("arbiter", "j") == "lost"           # 没拿到过租约


def test_gpumem_defaults_to_hami_limit(monkeypatch):
    monkeypatch.delenv("GPU_ARBITER_GPUMEM_MB", raising=False)
    monkeypatch.setenv("CUDA_DEVICE_MEMORY_LIMIT_0", "7256m")
    assert ArbiterLeases("http://x").gpumem_mb == 7256
    assert holder_label("BP_Train:Run+1") == "bp-train-run-1"


def test_external_lease_is_pinned_to_own_node(tmp_path, arb, monkeypatch):
    monkeypatch.delenv("GPU_ARBITER_LEASE_ID", raising=False)
    monkeypatch.setenv("NODE_NAME", "llmsever")
    arb.on_poll = lambda lease: lease.update(state="HELD")
    r, _ = _runner(tmp_path, ArbiterLeases(arb.url, gpumem_mb=2000))
    assert list(r.steps(2)) == [0, 1]
    assert next(iter(arb.leases.values()))["body"]["node"] == "llmsever"
