"""
triton_admin.py —— Triton Repository API 客户端（发布管道专用）

只做四件事：load / unload / ready / infer。
关键点（见 docs/03_train_to_serve_pipeline.md §7）：
  - 版本必须是数字；
  - 先 load 新版本，再等 ready，再 warmup，最后才切流；
  - 三模型 load 用 saga：任一失败，反序 unload 已加载的版本。
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import requests


class TritonError(RuntimeError):
    pass


@dataclass(frozen=True)
class ModelRef:
    stage: str          # detector / encoder / decoder
    triton_name: str    # ocsr_detector / ocsr_encoder / ocsr_decoder
    version: int        # 必须是数字，来自 manifest.triton_versions

    def __str__(self) -> str:
        return f"{self.triton_name}:{self.version}"


class TritonAdmin:
    def __init__(self, base_url: str, timeout: float = 30.0, session: requests.Session | None = None):
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.session = session or requests.Session()

    # ---------- 基础 API ----------
    def _post(self, path: str, body: dict | None = None) -> requests.Response:
        r = self.session.post(f"{self.base_url}{path}", json=body or {}, timeout=self.timeout)
        if r.status_code >= 400:
            raise TritonError(f"POST {path} -> {r.status_code}: {r.text[:500]}")
        return r

    def _get(self, path: str) -> requests.Response:
        return self.session.get(f"{self.base_url}{path}", timeout=self.timeout)

    def ready(self, ref: ModelRef) -> bool:
        r = self._get(f"/v2/models/{ref.triton_name}/versions/{ref.version}/ready")
        return r.status_code == 200

    def load(self, ref: ModelRef) -> None:
        # 幂等：已 ready 直接返回
        if self.ready(ref):
            return
        self._post(f"/v2/repository/models/{ref.triton_name}/versions/{ref.version}/load")

    def unload(self, ref: ModelRef, ignore_missing: bool = True) -> None:
        r = self.session.post(
            f"{self.base_url}/v2/repository/models/{ref.triton_name}/versions/{ref.version}/unload",
            json={},
            timeout=self.timeout,
        )
        if r.status_code == 404 and ignore_missing:
            return
        if r.status_code >= 400:
            raise TritonError(f"unload {ref} -> {r.status_code}: {r.text[:500]}")

    def index(self) -> list[dict]:
        r = self._post("/v2/repository/index", {"ready": True})
        return r.json()

    def wait_ready(self, ref: ModelRef, timeout: float = 120.0, interval: float = 1.0) -> None:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if self.ready(ref):
                return
            time.sleep(interval)
        raise TritonError(f"timeout waiting ready: {ref}")

    # ---------- 三模型 saga ----------
    def load_group(self, refs: list[ModelRef], ready_timeout: float = 120.0) -> None:
        """
        顺序：detector -> encoder -> decoder（轻到重，decoder 最容易失败/最慢）。
        任一失败：反序 unload 已加载的版本，线上 stable 不受影响。
        """
        loaded: list[ModelRef] = []
        try:
            for ref in refs:
                self.load(ref)
                loaded.append(ref)
            for ref in refs:
                self.wait_ready(ref, timeout=ready_timeout)
        except Exception as exc:
            for ref in reversed(loaded):
                try:
                    self.unload(ref, ignore_missing=True)
                except Exception:
                    # 卸载失败不能掩盖原始错误；记录后继续
                    pass
            raise TritonError(f"load_group failed: {exc}") from exc

    def unload_group(self, refs: list[ModelRef]) -> None:
        for ref in reversed(refs):
            try:
                self.unload(ref)
            except TritonError:
                pass

    # ---------- warmup 用 ----------
    def infer(self, ref: ModelRef, inputs: list[dict], outputs: list[str] | None = None) -> dict:
        body: dict = {"inputs": inputs}
        if outputs:
            body["outputs"] = [{"name": n} for n in outputs]
        r = self._post(f"/v2/models/{ref.triton_name}/versions/{ref.version}/infer", body)
        return r.json()


# ---------- 显存预算 ----------
def check_memory_budget(
    required_mb: int,
    used_mb: int,
    total_mb: int,
    headroom_mb: int = 2048,
) -> tuple[bool, str]:
    """
    required_mb: manifest.resources.gpu_mem_mb 之和
    used_mb:     DCGM_FI_DEV_FB_USED（当前整卡已用）
    total_mb:    DCGM_FI_DEV_FB_TOTAL
    """
    free_mb = total_mb - used_mb
    if required_mb + headroom_mb <= free_mb:
        return True, f"ok free={free_mb}MB required={required_mb}MB headroom={headroom_mb}MB"
    return False, f"insufficient: free={free_mb}MB required={required_mb}MB headroom={headroom_mb}MB"
