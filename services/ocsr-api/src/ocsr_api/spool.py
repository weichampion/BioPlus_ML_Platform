"""待复核原图的异步落盘（bronze，内容寻址）。有界队列 + 后台线程，满了就丢并计数。"""

from __future__ import annotations

import logging
import queue
import threading

from biopulse_core.storage import ObjectStore, content_key

log = logging.getLogger(__name__)


def review_image_key(image_sha: str) -> str:
    return content_key(image_sha, "", prefix="images")


class ImageSpool:
    def __init__(self, store: ObjectStore, maxsize: int = 1000) -> None:
        self.store = store
        self.q: queue.Queue[tuple[str, bytes]] = queue.Queue(maxsize=maxsize)
        self.dropped = 0
        self._t = threading.Thread(target=self._run, name="image-spool", daemon=True)
        self._t.start()

    def submit(self, image_sha: str, data: bytes) -> None:
        try:
            self.q.put_nowait((image_sha, data))
        except queue.Full:
            self.dropped += 1

    def _run(self) -> None:
        while True:
            sha, data = self.q.get()
            try:
                key = review_image_key(sha)
                if not self.store.exists("bronze", key):
                    self.store.put_bytes("bronze", key, data)
            except Exception:  # noqa: BLE001
                log.warning("image spool write failed", exc_info=True)
            finally:
                self.q.task_done()

    def flush(self, timeout: float = 5.0) -> None:
        import time  # noqa: PLC0415

        deadline = time.monotonic() + timeout
        while self.q.unfinished_tasks and time.monotonic() < deadline:
            time.sleep(0.01)
