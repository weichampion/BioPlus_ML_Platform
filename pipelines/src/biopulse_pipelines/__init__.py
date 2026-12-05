"""biopulse-pipelines：数据集构建管线 + Airflow 任务库。

阶段逻辑（stages.py）是纯 Python 函数，按分区处理行；执行引擎可替换：
- LocalEngine：单进程（测试、小数据、开发）；
- SparkEngine：mapPartitions 分布式执行（生产，ADR-01 / FR-DATA-06）。
两种引擎跑的是同一份阶段代码，所以本地测试覆盖的就是生产逻辑。
"""
