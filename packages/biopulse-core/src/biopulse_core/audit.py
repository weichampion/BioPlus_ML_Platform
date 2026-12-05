"""审计日志（SPEC §14.5 / FR-WEB-06 / FR-SEC-02）。"""

from __future__ import annotations

from sqlalchemy.engine import Connection

from .schema import audit_logs


def write_audit(conn: Connection, *, actor: str, action: str, resource: str,
                tenant: str | None = None, detail: dict | None = None) -> None:
    conn.execute(audit_logs.insert().values(
        actor=actor, tenant=tenant, action=action, resource=resource, detail=detail or {}))
