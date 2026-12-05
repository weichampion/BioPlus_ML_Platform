#!/usr/bin/env python3
"""
gpu_lease.py —— 2 卡现状下的"工作负载级"互斥与抢占（docs/04 §4.2）

为什么不用裸 K8s 抢占：
  PriorityClass 抢的是 Pod，长训练被删后只能从头再来；
  lease 抢的是"训练作业"，可以先通知、等 checkpoint、再释放。

用法:
  python gpu_lease.py --dsn "$PG_DSN" init
  python gpu_lease.py --dsn "$PG_DSN" acquire --gpu 3090 --tenant team-ocsr \
      --job tr-01HQ --priority 5000 --ttl 180 --wait 3600
  python gpu_lease.py --dsn "$PG_DSN" heartbeat --gpu 3090 --job tr-01HQ --ttl 180
  python gpu_lease.py --dsn "$PG_DSN" release --gpu 3090 --job tr-01HQ
  python gpu_lease.py --dsn "$PG_DSN" status

退出码:
  0 acquired / renewed / released
  2 busy（等待超时）
  3 PREEMPTING（heartbeat 返回：请保存 checkpoint 后 release）
  4 参数/权限错误
"""

from __future__ import annotations

import argparse
import sys
import time
from datetime import datetime, timezone

import psycopg
from psycopg.rows import dict_row


DDL = """
CREATE TABLE IF NOT EXISTS gpu_leases (
  gpu_id        TEXT PRIMARY KEY,
  tenant        TEXT NOT NULL,
  job_id        TEXT NOT NULL,
  priority      INT  NOT NULL,
  state         TEXT NOT NULL DEFAULT 'held',
  preemptible   BOOLEAN NOT NULL DEFAULT TRUE,
  acquired_at   TIMESTAMPTZ NOT NULL DEFAULT now(),
  heartbeat_at  TIMESTAMPTZ NOT NULL DEFAULT now(),
  expires_at    TIMESTAMPTZ NOT NULL,
  preempted_by  TEXT
);

CREATE TABLE IF NOT EXISTS gpu_lease_history (
  id           BIGSERIAL PRIMARY KEY,
  gpu_id       TEXT NOT NULL,
  tenant       TEXT NOT NULL,
  job_id       TEXT NOT NULL,
  priority     INT  NOT NULL,
  acquired_at  TIMESTAMPTZ NOT NULL DEFAULT now(),
  released_at  TIMESTAMPTZ,
  preempted    BOOLEAN NOT NULL DEFAULT FALSE
);

CREATE INDEX IF NOT EXISTS idx_lease_history_tenant_time
  ON gpu_lease_history (tenant, acquired_at);
"""


def connect(dsn: str):
    return psycopg.connect(dsn, row_factory=dict_row, autocommit=False)


def _insert_history(conn, gpu: str, tenant: str, job: str, priority: int) -> None:
    conn.execute(
        "INSERT INTO gpu_lease_history (gpu_id, tenant, job_id, priority) VALUES (%s,%s,%s,%s)",
        (gpu, tenant, job, priority),
    )


def _close_history(conn, gpu: str, job: str, preempted: bool) -> None:
    conn.execute(
        """UPDATE gpu_lease_history
           SET released_at = now(), preempted = %s
           WHERE id = (
             SELECT id FROM gpu_lease_history
             WHERE gpu_id=%s AND job_id=%s AND released_at IS NULL
             ORDER BY id DESC LIMIT 1
           )""",
        (preempted, gpu, job),
    )


def _acquire_once(conn, args) -> str:
    with conn.transaction():
        row = conn.execute(
            "SELECT * FROM gpu_leases WHERE gpu_id=%s FOR UPDATE", (args.gpu,)
        ).fetchone()

        if row is None:
            conn.execute(
                """INSERT INTO gpu_leases
                   (gpu_id, tenant, job_id, priority, state, preemptible, expires_at)
                   VALUES (%s,%s,%s,%s,'held',%s, now() + (%s || ' seconds')::interval)""",
                (args.gpu, args.tenant, args.job, args.priority, not args.no_preempt, args.ttl),
            )
            _insert_history(conn, args.gpu, args.tenant, args.job, args.priority)
            return "acquired"

        if row["tenant"] == args.tenant and row["job_id"] == args.job:
            conn.execute(
                """UPDATE gpu_leases SET heartbeat_at=now(),
                   expires_at=now() + (%s || ' seconds')::interval
                   WHERE gpu_id=%s""",
                (args.ttl, args.gpu),
            )
            return "renewed"

        expired = row["expires_at"] < datetime.now(timezone.utc)
        if expired:
            _close_history(conn, args.gpu, row["job_id"], preempted=True)
            conn.execute(
                """UPDATE gpu_leases
                   SET tenant=%s, job_id=%s, priority=%s, state='held',
                       preemptible=%s, acquired_at=now(), heartbeat_at=now(),
                       expires_at=now() + (%s || ' seconds')::interval, preempted_by=NULL
                   WHERE gpu_id=%s""",
                (args.tenant, args.job, args.priority, not args.no_preempt,
                 args.ttl, args.gpu),
            )
            _insert_history(conn, args.gpu, args.tenant, args.job, args.priority)
            return "acquired"

        if row["preemptible"] and row["priority"] < args.priority:
            conn.execute(
                "UPDATE gpu_leases SET state='preempting', preempted_by=%s WHERE gpu_id=%s",
                (args.job, args.gpu),
            )
            return "preempting"

        return "busy"


def acquire(args) -> int:
    deadline = time.monotonic() + args.wait
    last = ""
    while True:
        with connect(args.dsn) as conn:
            state = _acquire_once(conn, args)
        if state in ("acquired", "renewed"):
            print(f"{state} gpu={args.gpu} tenant={args.tenant} job={args.job}")
            return 0
        if state != last:
            print(f"{state} gpu={args.gpu} job={args.job}", file=sys.stderr)
            last = state
        if time.monotonic() >= deadline:
            print(f"busy after {args.wait}s: gpu={args.gpu}", file=sys.stderr)
            return 2
        time.sleep(args.poll)


def heartbeat(args) -> int:
    with connect(args.dsn) as conn:
        with conn.transaction():
            row = conn.execute(
                "SELECT * FROM gpu_leases WHERE gpu_id=%s FOR UPDATE", (args.gpu,)
            ).fetchone()
            if not row or row["job_id"] != args.job:
                print("lease lost", file=sys.stderr)
                return 4
            if row["state"] == "preempting":
                print(f"PREEMPTING by {row['preempted_by']} — save checkpoint and release", file=sys.stderr)
                return 3
            conn.execute(
                """UPDATE gpu_leases SET heartbeat_at=now(),
                   expires_at=now() + (%s || ' seconds')::interval
                   WHERE gpu_id=%s""",
                (args.ttl, args.gpu),
            )
    print("ok")
    return 0


def release(args) -> int:
    with connect(args.dsn) as conn:
        with conn.transaction():
            row = conn.execute(
                "SELECT * FROM gpu_leases WHERE gpu_id=%s FOR UPDATE", (args.gpu,)
            ).fetchone()
            if not row:
                print("already released")
                return 0
            if row["job_id"] != args.job:
                print("not owner; refuse to release", file=sys.stderr)
                return 4
            _close_history(conn, args.gpu, row["job_id"], preempted=row["state"] == "preempting")
            conn.execute("DELETE FROM gpu_leases WHERE gpu_id=%s", (args.gpu,))
    print(f"released gpu={args.gpu} job={args.job}")
    return 0


def status(args) -> int:
    with connect(args.dsn) as conn:
        rows = conn.execute("SELECT * FROM gpu_leases ORDER BY gpu_id").fetchall()
    if not rows:
        print("no leases")
        return 0
    print(f"{'gpu':10} {'tenant':16} {'job':20} {'prio':>6} {'state':12} {'expires':20}")
    for r in rows:
        print(f"{r['gpu_id']:10} {r['tenant']:16} {r['job_id']:20} {r['priority']:>6} "
              f"{r['state']:12} {r['expires_at'].isoformat()[:19]:20}")
    return 0


def init(args) -> int:
    with connect(args.dsn) as conn:
        with conn.transaction():
            conn.execute(DDL)
    print("schema ready")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dsn", required=True)
    sub = ap.add_subparsers(dest="cmd", required=True)

    sub.add_parser("init").set_defaults(func=init)
    sub.add_parser("status").set_defaults(func=status)

    for name, fn in (("acquire", acquire), ("heartbeat", heartbeat), ("release", release)):
        p = sub.add_parser(name)
        p.add_argument("--gpu", required=True, choices=["3090", "2080ti"])
        p.add_argument("--tenant", default="")
        p.add_argument("--job", required=True)
        p.add_argument("--priority", type=int, default=5000)
        p.add_argument("--ttl", type=int, default=180)
        p.add_argument("--wait", type=int, default=0)
        p.add_argument("--poll", type=int, default=15)
        p.add_argument("--no-preempt", action="store_true", help="该 lease 不可被抢占（在线/平台）")
        p.set_defaults(func=fn)

    args = ap.parse_args()
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
