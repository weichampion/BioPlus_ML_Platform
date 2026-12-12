"""数据集构建入口（本地 / spark-submit 共用）。

    # 本地（开发 / 小数据）
    python -m biopulse_pipelines.dataset.cli --task ocsr --version ocsr-v0.1 --sources sources.jsonl --engine local
    # Spark（生产，Airflow build_dataset DAG 通过 spark-submit 调用 pipelines/spark/jobs/build_dataset.py）
    spark-submit pipelines/spark/jobs/build_dataset.py --task ocsr --version ocsr-v1.3 --sources s3://raw/ocsr.jsonl

退出码：0 发布成功；1 硬门禁失败（未发布）；2 版本冲突 / 参数错误。
结果 JSON 打印到 stdout，并在 /airflow/xcom 存在时写 return.json。
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from biopulse_core.config import Settings
from biopulse_core.datasets import DatasetCatalog, DatasetExists
from biopulse_core.db import make_engine
from biopulse_tasks.repo import TaskSpecRepository

from .build import BuildRequest, build_dataset
from .engine import LocalEngine
from .stages import Filters, settings_dict


def parse(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(prog="biopulse-build-dataset")
    ap.add_argument("--task", required=True)
    ap.add_argument("--version", required=True, help="数据集版本，如 ocsr-v1.3（不可复用）")
    ap.add_argument("--sources", required=True, help="源清单 JSONL（本地路径 / s3:// / local://）")
    ap.add_argument("--split-version", default="v1")
    ap.add_argument("--engine", choices=["local", "spark"], default="local")
    ap.add_argument("--spark-master", default=None)
    ap.add_argument("--iceberg-catalog", default=os.environ.get("ICEBERG_CATALOG"))
    ap.add_argument("--partitions", type=int, default=64)
    ap.add_argument("--dpi", type=int, default=300)
    ap.add_argument("--margin", type=float, default=0.02)
    ap.add_argument("--min-laplacian-var", type=float, default=None, help="缺省依次取 TaskSpec data.build、平台默认")
    ap.add_argument("--min-side-px", type=int, default=None)
    ap.add_argument("--max-phash-hamming", type=int, default=None)
    ap.add_argument("--min-per-split", type=int, default=None)
    ap.add_argument("--min-per-class", type=int, default=None)
    ap.add_argument("--shard-size", type=int, default=1000)
    ap.add_argument("--git-sha", default=os.environ.get("GIT_SHA", ""))
    ap.add_argument("--image-digest", default=os.environ.get("IMAGE_DIGEST", ""))
    return ap.parse_args(argv)


BUILD_DEFAULTS = {"min_laplacian_var": 80.0, "min_side_px": 48, "max_phash_hamming": 6,
                  "min_per_split": 1000, "min_per_class": 200}


def build_params(args: argparse.Namespace, spec) -> dict:
    """命令行 > TaskSpec data.build > 平台默认。Airflow 只传任务名，任务差异由 TaskSpec 承载。"""
    task = spec.data.build.model_dump(exclude_none=True) if spec.data.build else {}
    return {k: next(v for v in (getattr(args, k), task.get(k), d) if v is not None) for k, d in BUILD_DEFAULTS.items()}


def run(args: argparse.Namespace, settings: Settings | None = None) -> tuple[int, dict]:
    settings = settings or Settings.from_env("dataset-builder")
    db = make_engine(settings.pg_dsn, create_schema=True)
    specs = TaskSpecRepository(db, settings.taskspec_dir)
    bp = build_params(args, specs.get(args.task))
    if args.engine == "spark":  # pragma: no cover - 真机验证
        from .engine import SparkEngine  # noqa: PLC0415

        engine = SparkEngine(master=args.spark_master, iceberg_catalog=args.iceberg_catalog,
                             partitions=args.partitions)
    else:
        engine = LocalEngine()
    req = BuildRequest(
        task=args.task, version=args.version, source_manifest=args.sources, split_version=args.split_version,
        dpi=args.dpi, margin=args.margin,
        filters=Filters(bp["min_laplacian_var"], bp["min_side_px"], bp["max_phash_hamming"]),
        thresholds={k: bp[k] for k in ("min_per_split", "min_per_class")},
        shard_size=args.shard_size, git_sha=args.git_sha, image_digest=args.image_digest)
    try:
        result = build_dataset(req, engine=engine, settings=settings_dict(settings), catalog=DatasetCatalog(db),
                               specs=specs)
    except DatasetExists as exc:
        return 2, {"passed": False, "error": "version_exists", "detail": str(exc)}
    finally:
        engine.stop()
    out = result.to_dict()
    return (0 if result.passed else 1), out


def main(argv: list[str] | None = None) -> int:
    code, out = run(parse(argv))
    text = json.dumps(out, ensure_ascii=False, default=str)
    print(text)
    xcom = Path("/airflow/xcom")
    if xcom.is_dir():  # pragma: no cover - KubernetesPodOperator do_xcom_push
        (xcom / "return.json").write_text(json.dumps({k: out.get(k) for k in
                                                      ("passed", "version", "manifest_uri", "manifest_sha256")}),
                                                          encoding="utf-8")
    return code


if __name__ == "__main__":
    sys.exit(main())
