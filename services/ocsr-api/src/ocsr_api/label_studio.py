"""K8s 集群 Label Studio（`ptp/label-studio`）协同标注适配器（SPEC §17.7 C-25）。

将 BioPulse `HardExampleMiner` 挖掘出的待复核样本（`review_items` + 对象存储预签名图像 URL + 模型预测预填）
推送至集群内 Label Studio 项目，并将已完成的标注拉回写入 BioPulse `labels` 与 `biopulse.feedback.v1` 闭环。
"""

from __future__ import annotations

import os
from typing import Any

import httpx


class LabelStudioError(RuntimeError):
    pass


class LabelStudioBridge:
    def __init__(self, base_url: str, token: str, client: httpx.Client | None = None) -> None:
        self.base = base_url.rstrip("/")
        self.token = token
        self.client = client or httpx.Client(
            base_url=self.base,
            timeout=10.0,
            headers={"Authorization": f"Token {token}"},
        )

    @classmethod
    def from_env(cls) -> LabelStudioBridge | None:
        url = os.environ.get("LABEL_STUDIO_URL", "").strip()
        token = os.environ.get("LABEL_STUDIO_TOKEN", "").strip()
        if not url or not token:
            return None
        return cls(url, token)

    def _req(self, method: str, path: str, **kw) -> Any:
        try:
            r = self.client.request(method, path, **kw)
        except httpx.HTTPError as exc:
            raise LabelStudioError(f"Label Studio unreachable: {exc}") from exc
        if r.status_code >= 400:
            raise LabelStudioError(f"Label Studio {r.status_code}: {r.text[:240]}")
        return r.json() if r.content else {}

    def ensure_project(self, title: str, task_type: str, classes: list[str] | None = None) -> int:
        data = self._req("GET", "/api/projects", params={"page_size": 100})
        results = data.get("results", data) if isinstance(data, dict) else data
        for proj in results or []:
            if proj.get("title") == title:
                return int(proj["id"])
        if task_type == "ocsr":
            label_config = (
                '<View><Image name="image" value="$image_url"/>'
                '<TextArea name="smiles" toName="image" maxSubmissions="1" editable="true" required="true"/>'
                "</View>"
            )
        else:
            opts = "".join(f'<Choice value="{c}"/>' for c in (classes or ["unknown"]))
            label_config = (
                f'<View><Image name="image" value="$image_url"/>'
                f'<Choices name="label" toName="image" choice="single">{opts}</Choices></View>'
            )
        created = self._req("POST", "/api/projects", json={"title": title, "label_config": label_config})
        return int(created["id"])

    def push_items(self, project_id: int, items: list[dict]) -> int:
        if not items:
            return 0
        tasks = [
            {
                "data": {
                    "biopulse_item_id": it["item_id"],
                    "task_name": it["task_name"],
                    "task_type": it["task_type"],
                    "image_url": it.get("image_url", ""),
                    "model_prediction": it.get("prediction") or {},
                    "confidence": it.get("confidence"),
                }
            }
            for it in items
        ]
        res = self._req("POST", f"/api/projects/{project_id}/import", json=tasks)
        return int(res.get("task_count", len(tasks))) if isinstance(res, dict) else len(tasks)
