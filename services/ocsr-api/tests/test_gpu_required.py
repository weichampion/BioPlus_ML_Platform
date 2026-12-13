"""C-30：指定 GPU 时不可用必须启动失败，不得悄悄用 CPU。"""
import pytest

pytest.importorskip("onnxruntime")
from ocsr_api.backend import OnnxLocalBackend, create_ort_session  # noqa: E402


def test_cuda_required_but_missing_fails_at_startup(monkeypatch, tmp_path):
    import onnxruntime as ort

    class CpuOnly:
        def __init__(self, *_a, **_k): ...
        def get_providers(self): return ["CPUExecutionProvider"]

    monkeypatch.setenv("ORT_PROVIDERS", "cuda")
    monkeypatch.setattr(ort, "InferenceSession", CpuOnly)
    with pytest.raises(RuntimeError, match="CUDA"):
        OnnxLocalBackend(str(tmp_path))
    monkeypatch.setattr(ort, "get_available_providers", lambda: ["CUDAExecutionProvider", "CPUExecutionProvider"])
    with pytest.raises(RuntimeError, match="CUDA"):
        create_ort_session(tmp_path / "m.onnx")


def test_cpu_mode_does_not_need_gpu(monkeypatch, tmp_path):
    monkeypatch.setenv("ORT_PROVIDERS", "cpu")
    OnnxLocalBackend(str(tmp_path))
