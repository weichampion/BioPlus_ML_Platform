"""统一错误结构（SPEC §5.1 / §5.5）。

所有服务对外错误一律为 `{code, message, request_id, retryable, details}`。
前端按 `code` 映射文案，不直接展示 message（SPEC §4.3）。
"""

from __future__ import annotations

from dataclasses import dataclass, field

# code -> (HTTP status, retryable)
ERROR_CODES: dict[str, tuple[int, bool]] = {
    "invalid_image": (400, False),
    "invalid_request": (400, False),
    "unauthenticated": (401, False),
    "forbidden": (403, False),
    "not_found": (404, False),
    "conflict": (409, False),
    "payload_too_large": (413, False),
    "image_too_small": (422, False),
    "validation_failed": (422, False),
    "rate_limited": (429, True),
    "quota_exceeded": (429, True),
    "internal_error": (500, True),
    "model_unavailable": (503, True),
    "dependency_unavailable": (503, True),
    "inference_timeout": (504, True),
}


@dataclass
class ApiError(Exception):
    code: str
    message: str = ""
    details: dict = field(default_factory=dict)
    retry_after: int | None = None
    headers: dict[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.code not in ERROR_CODES:
            raise ValueError(f"unknown error code: {self.code}")
        super().__init__(self.message or self.code)

    @property
    def status(self) -> int:
        return ERROR_CODES[self.code][0]

    @property
    def retryable(self) -> bool:
        return ERROR_CODES[self.code][1]

    def body(self, request_id: str) -> dict:
        return {
            "code": self.code,
            "message": self.message or self.code,
            "request_id": request_id,
            "retryable": self.retryable,
            "details": self.details,
        }
