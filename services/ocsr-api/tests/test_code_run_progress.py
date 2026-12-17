"""正式运行的进度百分比和预计结束时间（C-35）。"""
from ocsr_api.routers.code_runs import _progress


def test_progress_from_step_and_total_steps():
    pts = [{"t": 1000.0, "step": 100, "total_steps": 1000, "loss": 2.0},
           {"t": 1100.0, "step": 150, "val_loss": 2.1},            # 验证行不带 total_steps，沿用前面的
           {"t": 1200.0, "step": 200, "total_steps": 1000, "loss": 1.9}]
    p = _progress(None, pts)
    assert p["percent"] == 20.0 and p["done"] == 200 and p["total"] == 1000
    assert p["end_at"] == 1200 + 800 * 2                           # 每 100 步 200 秒


def test_progress_key_and_finished():
    p = _progress(None, [{"t": 0.0, "progress": 0.1}, {"t": 100.0, "progress": 50}])
    assert p["percent"] == 50.0 and p["done"] is None and p["end_at"] == 225   # 100 秒走了 40%
    assert _progress(None, [{"t": 5.0, "step": 10, "max_steps": 10}])["end_at"] == 5.0


def test_progress_falls_back_to_tqdm_and_none():
    assert _progress(None, [{"t": 1.0, "step": 3, "loss": 1.0}]) is None
    p = _progress({"done": 25, "total": 100, "eta_s": 60, "t": 1000.0}, [{"t": 1.0, "step": 3, "loss": 1.0}])
    assert p == {"percent": 25.0, "done": 25, "total": 100, "end_at": 1060}
    assert _progress({"done": 1, "total": 4}, [])["end_at"] is None      # 旧版 runjob 没有剩余时间
