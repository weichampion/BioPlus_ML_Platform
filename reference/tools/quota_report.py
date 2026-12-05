#!/usr/bin/env python3
"""
quota_report.py —— 团队 GPU-Hour / 抢占 / 配额利用率报表（docs/04 §5）

数据来源：gpu_lease_history（整卡 lease 的持有区间）。
推理侧用量请从 Prometheus（ocsr_requests_total by tenant）另行汇总。

用法:
  python quota_report.py --dsn "$PG_DSN" --days 30 --format markdown
  python quota_report.py --dsn "$PG_DSN" --days 7  --format csv > quota.csv
"""

from __future__ import annotations

import argparse

import psycopg
from psycopg.rows import dict_row


SQL = """
SELECT
  h.tenant,
  count(*) FILTER (WHERE h.released_at IS NOT NULL)                    AS completed,
  round(sum(EXTRACT(EPOCH FROM (COALESCE(h.released_at, now()) - h.acquired_at))/3600)::numeric, 2) AS gpu_hours,
  count(*) FILTER (WHERE h.preempted)                                  AS preemptions,
  round(avg(EXTRACT(EPOCH FROM (COALESCE(h.released_at, now()) - h.acquired_at))/60)::numeric, 1) AS avg_minutes
FROM gpu_lease_history h
WHERE h.acquired_at >= now() - (%s || ' days')::interval
GROUP BY h.tenant
ORDER BY gpu_hours DESC
"""


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dsn", required=True)
    ap.add_argument("--days", type=int, default=30)
    ap.add_argument("--format", choices=["markdown", "csv"], default="markdown")
    ap.add_argument("--gpu-price", type=float, default=0.96, help="¥/GPU-H（见 spec §13）")
    args = ap.parse_args()

    with psycopg.connect(args.dsn, row_factory=dict_row) as conn:
        rows = conn.execute(SQL, (args.days,)).fetchall()

    if args.format == "csv":
        print("tenant,completed,gpu_hours,preemptions,avg_minutes,cost_cny")
        for r in rows:
            print(f"{r['tenant']},{r['completed']},{r['gpu_hours']},{r['preemptions']},"
                  f"{r['avg_minutes']},{round(float(r['gpu_hours'] or 0) * args.gpu_price, 2)}")
        return 0

    total = sum(float(r["gpu_hours"] or 0) for r in rows)
    print(f"# GPU 配额报表（最近 {args.days} 天）\n")
    print("| 团队 | 完成 lease | GPU-H | 占比 | 抢占次数 | 平均时长(min) | 成本(¥) |")
    print("| :--- | ---: | ---: | ---: | ---: | ---: | ---: |")
    for r in rows:
        hours = float(r["gpu_hours"] or 0)
        share = hours / total if total else 0
        print(f"| {r['tenant']} | {r['completed']} | {hours:.2f} | {share:.1%} | "
              f"{r['preemptions']} | {r['avg_minutes']} | {hours * args.gpu_price:.2f} |")
    print(f"\n合计：{total:.2f} GPU-H，成本 ¥{total * args.gpu_price:.2f}（单价 ¥{args.gpu_price}/GPU-H）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
