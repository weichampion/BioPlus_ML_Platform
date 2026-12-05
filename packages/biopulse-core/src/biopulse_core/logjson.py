"""JSON 结构化日志（SPEC §12.2）。

约束：不记录原图、SMILES 全文、token、内网地址；只记录 extra 白名单字段。
"""

from __future__ import annotations

import json
import logging
import sys
import time

ALLOWED_EXTRA = {
    "trace_id", "request_id", "tenant", "task_type", "status", "elapsed_ms", "model_version",
    "cached", "degraded", "error_code", "release_id", "state", "job_id", "event", "arm",
}


class JsonFormatter(logging.Formatter):
    def __init__(self, service: str):
        super().__init__()
        self.service = service

    def format(self, record: logging.LogRecord) -> str:
        payload = {
            "ts": time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime(record.created))
            + f".{int(record.msecs):03d}Z",
            "level": record.levelname,
            "service": self.service,
            "logger": record.name,
            "msg": record.getMessage(),
        }
        for key in ALLOWED_EXTRA:
            if key in record.__dict__:
                payload[key] = record.__dict__[key]
        if record.exc_info:
            payload["exc"] = self.formatException(record.exc_info)
        return json.dumps(payload, ensure_ascii=False, default=str)


def setup_logging(service: str, level: str = "INFO") -> None:
    root = logging.getLogger()
    root.handlers[:] = []
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(JsonFormatter(service))
    root.addHandler(handler)
    root.setLevel(level)
