"""Airflow REST API 客户端（Airflow 2.x stable API：/api/v1）。

- trigger：以业务 ID 作为 `dag_run_id`（训练任务 ID / 数据集版本），重复触发返回已有 run（幂等）；
- get_run：读取 DAG run 状态，用于 GET /v1/training-jobs/{id} 的状态同步。
API 层只"发起与查询"，不在请求路径里等待 DAG 执行（SPEC §2.1：在线请求不经过 Airflow）。
"""

from __future__ import annotations

import os

import httpx

STATE_MAP = {"queued": "queued", "running": "running", "success": "succeeded", "failed": "failed"}


class AirflowError(RuntimeError):
    pass


class AirflowClient:
    def __init__(self, base_url: str, username: str = "", password: str = "", token: str = "",
                 timeout: float = 10.0, client: httpx.Client | None = None) -> None:
        headers = {"Authorization": f"Bearer {token}"} if token else {}
        auth = (username, password) if username and not token else None
        self.client = client or httpx.Client(base_url=base_url.rstrip("/"), timeout=timeout, auth=auth,
                                             headers=headers)

    def trigger(self, dag_id: str, run_id: str, conf: dict) -> dict:
        try:
            r = self.client.post(f"/api/v1/dags/{dag_id}/dagRuns", json={"dag_run_id": run_id, "conf": conf})
        except httpx.HTTPError as exc:
            raise AirflowError(f"airflow unreachable: {exc.__class__.__name__}") from exc
        if r.status_code == 409:                       # 已存在：幂等返回
            existing = self.get_run(dag_id, run_id)
            if existing is None:
                raise AirflowError("dag run conflict but not found")
            return existing
        if r.status_code >= 400:
            raise AirflowError(f"trigger {dag_id} -> {r.status_code}: {r.text[:300]}")
        return r.json()

    def get_run(self, dag_id: str, run_id: str) -> dict | None:
        try:
            r = self.client.get(f"/api/v1/dags/{dag_id}/dagRuns/{run_id}")
        except httpx.HTTPError as exc:
            raise AirflowError(f"airflow unreachable: {exc.__class__.__name__}") from exc
        if r.status_code == 404:
            return None
        if r.status_code >= 400:
            raise AirflowError(f"get run -> {r.status_code}")
        return r.json()


def make_airflow_client() -> AirflowClient | None:
    url = os.environ.get("AIRFLOW_URL")
    if not url:
        return None
    return AirflowClient(url, os.environ.get("AIRFLOW_USERNAME", ""), os.environ.get("AIRFLOW_PASSWORD", ""),
                         os.environ.get("AIRFLOW_TOKEN", ""))
