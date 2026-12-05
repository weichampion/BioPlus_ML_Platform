"""执行引擎：本地（list）与 Spark（RDD）。只暴露管线需要的少数算子，阶段代码不感知引擎。"""

from __future__ import annotations

import json
import logging
from collections import defaultdict
from collections.abc import Callable, Iterable
from itertools import chain
from typing import Any, Protocol

log = logging.getLogger(__name__)

# FR-DATA-06：AQE + 动态分区裁剪；executor 2–4GB 防 OOM
SPARK_CONF = {
    "spark.sql.adaptive.enabled": "true",
    "spark.sql.adaptive.coalescePartitions.enabled": "true",
    "spark.sql.adaptive.skewJoin.enabled": "true",
    "spark.sql.optimizer.dynamicPartitionPruning.enabled": "true",
    "spark.executor.memory": "3g",
    "spark.executor.memoryOverhead": "1g",
    "spark.task.maxFailures": "4",
}


class Dataset(Protocol):
    def map_partitions(self, fn: Callable[[Iterable[dict], Any], Iterable[Any]], ctx: Any) -> Dataset: ...
    def flat_map(self, fn: Callable[[Any], Iterable[Any]]) -> Dataset: ...
    def filter(self, pred: Callable[[Any], bool]) -> Dataset: ...
    def group_by_key(self) -> Dataset: ...            # (k, v) → (k, [v...])
    def map(self, fn: Callable[[Any], Any]) -> Dataset: ...
    def collect(self) -> list: ...
    def cache(self) -> Dataset: ...


class Engine(Protocol):
    name: str

    def read_jsonl(self, path: str) -> Dataset: ...
    def parallelize(self, rows: list, partitions: int | None = None) -> Dataset: ...
    def snapshot(self, table_rows: list[dict], task_type: str, version: str) -> int | None: ...
    def stop(self) -> None: ...


# ----------------------------------------------------------------------------- local
class LocalDataset:
    def __init__(self, rows: list, partitions: int = 4) -> None:
        self.rows = rows
        self.partitions = max(1, partitions)

    def _chunks(self):
        n = self.partitions
        size = max(1, -(-len(self.rows) // n))
        return [self.rows[i:i + size] for i in range(0, len(self.rows), size)] or [[]]

    def map_partitions(self, fn, ctx):
        return LocalDataset(list(chain.from_iterable(fn(iter(c), ctx) for c in self._chunks())), self.partitions)

    def flat_map(self, fn):
        return LocalDataset([y for x in self.rows for y in fn(x)], self.partitions)

    def filter(self, pred):
        return LocalDataset([x for x in self.rows if pred(x)], self.partitions)

    def group_by_key(self):
        groups: dict = defaultdict(list)
        for k, v in self.rows:
            groups[k].append(v)
        return LocalDataset(list(groups.items()), self.partitions)

    def map(self, fn):
        return LocalDataset([fn(x) for x in self.rows], self.partitions)

    def collect(self):
        return list(self.rows)

    def cache(self):
        return self


class LocalEngine:
    name = "local"

    def __init__(self, partitions: int = 4) -> None:
        self.partitions = partitions

    def read_jsonl(self, path: str) -> LocalDataset:
        with open(path, encoding="utf-8") as f:
            return LocalDataset([json.loads(line) for line in f if line.strip()], self.partitions)

    def parallelize(self, rows, partitions=None):
        return LocalDataset(list(rows), partitions or self.partitions)

    def snapshot(self, table_rows, task_type, version):
        return None          # 本地引擎没有 Iceberg：由调用方用内容哈希派生快照号

    def stop(self):
        return None


# ----------------------------------------------------------------------------- spark
class SparkDataset:  # pragma: no cover - 需要 pyspark + Java（真机验证）
    def __init__(self, rdd) -> None:
        self.rdd = rdd

    def map_partitions(self, fn, ctx):
        return SparkDataset(self.rdd.mapPartitions(lambda it: fn(it, ctx)))

    def flat_map(self, fn):
        return SparkDataset(self.rdd.flatMap(fn))

    def filter(self, pred):
        return SparkDataset(self.rdd.filter(pred))

    def group_by_key(self):
        return SparkDataset(self.rdd.groupByKey().mapValues(list))

    def map(self, fn):
        return SparkDataset(self.rdd.map(fn))

    def collect(self):
        return self.rdd.collect()

    def cache(self):
        return SparkDataset(self.rdd.cache())


class SparkEngine:  # pragma: no cover - 需要 pyspark + Java（真机验证）
    """生产引擎。Iceberg 可选：配置 `iceberg_catalog` 时把样本元数据写入 Iceberg 表并打 tag（ADR-03）。"""

    name = "spark"

    def __init__(self, app_name: str = "biopulse-build-dataset", master: str | None = None,
                 conf: dict | None = None, iceberg_catalog: str | None = None, partitions: int = 64) -> None:
        from pyspark.sql import SparkSession  # noqa: PLC0415

        builder = SparkSession.builder.appName(app_name)
        if master:
            builder = builder.master(master)
        for k, v in {**SPARK_CONF, **(conf or {})}.items():
            builder = builder.config(k, v)
        self.spark = builder.getOrCreate()
        self.sc = self.spark.sparkContext
        self.iceberg_catalog = iceberg_catalog
        self.partitions = partitions

    def read_jsonl(self, path: str) -> SparkDataset:
        return SparkDataset(self.sc.textFile(path, minPartitions=self.partitions)
                            .filter(lambda s: s.strip()).map(json.loads))

    def parallelize(self, rows, partitions=None):
        return SparkDataset(self.sc.parallelize(list(rows), partitions or self.partitions))

    def snapshot(self, table_rows, task_type, version):
        """追加写入 Iceberg `{catalog}.biopulse.items_{task}`，返回快照号并打 tag = 数据集版本。"""
        if not self.iceberg_catalog or not table_rows:
            return None
        from pyspark.sql import Row  # noqa: PLC0415

        table = f"{self.iceberg_catalog}.biopulse.items_{task_type}"
        cols = ("item_id", "split", "group_key", "source_uri", "crop_uri", "label_key", "phash", "status")
        df = self.spark.createDataFrame([Row(dataset_version=version, **{c: str(r.get(c)) for c in cols})
                                         for r in table_rows])
        self.spark.sql(f"CREATE NAMESPACE IF NOT EXISTS {self.iceberg_catalog}.biopulse")
        if not self.spark.catalog.tableExists(table):
            df.writeTo(table).using("iceberg").partitionedBy("dataset_version").create()
        else:
            df.writeTo(table).append()
        query = f"SELECT snapshot_id FROM {table}.snapshots ORDER BY committed_at DESC LIMIT 1"  # noqa: S608 - 表名来自部署配置
        snap = self.spark.sql(query).collect()[0][0]
        self.spark.sql(f"ALTER TABLE {table} CREATE OR REPLACE TAG `{version}` AS OF VERSION {snap}")
        return int(snap)

    def stop(self):
        self.spark.stop()
