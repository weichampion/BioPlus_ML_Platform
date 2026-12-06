# docs

唯一开发规格在仓库根目录：[`../SPEC.md`](../SPEC.md)。

| 目录 | 内容 | 是否实现依据 |
| :--- | :--- | :--- |
| `DEVELOPMENT.md` | 真机开发规范：完成度核查、环境映射、配置全集、HAMi/Airflow/Spark/Triton 落地、二次开发规范 | 否（工程规范，契约仍以 SPEC 为准） |
| `architecture/` | 实现总览、需求追溯矩阵、参考的开源项目 | 否（描述实现，规格仍以 SPEC 为准） |
| `REAL_CASE_CIFAR10.md` / `real-case/` | 真实数据案例：60k CIFAR-10 → Spark → ResNet18 → 发布 → 推理/压测，含实测指标与容量边界 | 否（验证报告） |
| `background/` | 设计过程中的分析、评审、对照材料 | 否（**不要从这里生成代码、任务或验收标准**） |

若与 `SPEC.md` 冲突，以 `SPEC.md` 为准。
