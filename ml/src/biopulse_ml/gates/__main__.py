"""门禁 Job 入口：

    python -m biopulse_ml.gates run --artifact models/ocsr/ocsr/1.7.3 --task ocsr \
        --layers G1_export,G2_runtime,G3_perf,G4_quality [--golden gold/golden.jsonl]

退出码 0 = 全部通过；1 = 有失败层（报告已写入 {artifact}/gates/）。
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from biopulse_tasks import load_taskspec_dir

from . import run_layers


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="biopulse_ml.gates")
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--artifact", required=True, type=Path)
    r.add_argument("--task", required=True)
    r.add_argument("--taskspec-dir", default="./tasks")
    r.add_argument("--layers", required=True)
    r.add_argument("--golden", type=Path)
    args = ap.parse_args(argv)
    spec = load_taskspec_dir(args.taskspec_dir)[args.task]
    reports = run_layers(args.artifact, spec, [x for x in args.layers.split(",") if x], args.golden)
    summary = {k: {"passed": v["passed"], "failures": v["failures"]} for k, v in reports.items()}
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0 if all(v["passed"] for v in reports.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
