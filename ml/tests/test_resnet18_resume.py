"""resnet18 续训等价性：中断 + 续训必须与一次跑完得到相同的权重（FR-TRAIN-01）。需要 torch（训练镜像内运行）。"""

from __future__ import annotations

import io
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torchvision")

from biopulse_ml.recipes import RunContext  # noqa: E402
from biopulse_ml.recipes.resnet18 import ResNet18Recipe, _ResumableSampler  # noqa: E402
from biopulse_ml.train.runner import NoLease, TrainingRunner  # noqa: E402
from biopulse_tasks import load_taskspec_dir  # noqa: E402
from PIL import Image  # noqa: E402

SPEC = load_taskspec_dir(Path(__file__).resolve().parents[2] / "tasks")["cifar10-classification"]


class _Data:
    manifest = {"counts": {"val": 4}}

    def samples(self, split):
        rng = np.random.default_rng({"train": 0, "val": 1}[split])
        for i in range(20 if split == "train" else 4):
            buf = io.BytesIO()
            Image.fromarray(rng.integers(0, 255, (32, 32, 3), dtype=np.uint8)).save(buf, "PNG")
            yield f"{split}-{i}", buf.getvalue(), {"label": {"label": SPEC.output.classes[i % 10]}}


def _fit(run_dir: Path, stop_at: int | None = None) -> dict:
    runner = TrainingRunner(job_id="r", tenant="t", leases=NoLease(), ckpt_dir=run_dir / "ckpt",
                            save_fn=lambda p, s: None, load_fn=lambda p: 0, install_signal_handlers=False)
    if stop_at is not None:
        steps = runner.steps

        def interrupted(total):
            for s in steps(total):
                if s == stop_at:
                    runner.request_stop()                # 当前 step 做完后 checkpoint 并以退出码 3 结束
                yield s
        runner.steps = interrupted
    run_dir.mkdir(parents=True, exist_ok=True)
    ctx = RunContext(run_id="r", run_dir=run_dir, spec=SPEC, seed=7, runner=runner,
                     hyperparams={"epochs": 2, "batch_size": 4, "workers": 0, "pretrained": False, "lr": 1e-3},
                     tracker=SimpleNamespace(log_metrics=lambda *a, **k: None))
    return ResNet18Recipe().fit(_Data(), ctx)


@pytest.mark.parametrize("stop_at", [2, 4, 6])           # epoch 中间 / epoch 边界 / 第二个 epoch
def test_resume_equals_uninterrupted(tmp_path, stop_at):
    torch.use_deterministic_algorithms(True, warn_only=True)
    _fit(tmp_path / "a")
    with pytest.raises(SystemExit) as e:
        _fit(tmp_path / "b", stop_at)
    assert e.value.code == 3
    m = _fit(tmp_path / "b")
    assert m["resumed_at_step"] == stop_at + 1 and m["total_steps"] == 10
    a, b = (torch.load(tmp_path / d / "model.pt", weights_only=False)["state_dict"] for d in "ab")
    for k in a:
        assert torch.allclose(a[k].float(), b[k].float(), atol=1e-4), k


def test_sampler_resumes_mid_epoch():
    s = _ResumableSampler(10, 3)
    full = list(s)
    s.start = 6
    assert list(s) == full[6:] and len(s) == 4
    s.epoch, s.start = 1, 0
    assert sorted(s) == list(range(10)) and list(s) != full
