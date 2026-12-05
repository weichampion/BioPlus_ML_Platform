# 参考实现（骨架，非生产代码）

**STATUS: skeleton** — 这些文件用于说明契约和调用方式，不是可直接上线的实现。
接口、状态机、表结构、SLO 以仓库根目录 [`SPEC.md`](../SPEC.md) 为准。

## 目录

| 路径 | 内容 | 主要 TODO |
| :--- | :--- | :--- |
| `api/openapi.yaml` | 同步/异步 API 契约 | 与服务实现保持同步 |
| `release/controller.py` | 发布状态机 + 租约 + API | 接 K8s Gate Job、MinIO 上传、warmup 比对 |
| `release/triton_admin.py` | Triton load/unload/ready/saga | 生产级重试、超时、指标 |
| `release/route.py` | Redis 路由 CAS 切换 | 与 orchestrator 的 pub/sub 联调 |
| `release/artifact.py` | 制品/manifest/校验 | ONNX 导出、cosign 签名 |
| `release/schema.sql` | 发布/步骤/事件/路由/训练 run 表 | 迁移工具 |
| `tasks/taskspec.yaml` | TaskSpec CRD + OCSR/分类示例 | 增加校验 webhook |
| `contracts/dataset_contract.py` | Pandera + 泄漏/PSI | 按 TaskSpec 插件化 |
| `dags/ocsr_train_to_serve.py` | Airflow 编排 | 改 Job/JobSet 以支持队列 |
| `k8s/` | Triton/Controller/租户/抢占/同步 Job | 按 SPEC 调整资源与策略 |
| `triton/model_repository/` | 三模型配置 + 批量解码骨架 | 接真实模型 |
| `tools/` | 门禁/TRT/训练校准/Lease/报表 | 补测试与错误处理 |
| `runbooks/` | 故障处理 | 按实际环境补命令 |

## 运行前提

- Python 3.11+
- `fastapi`, `psycopg[binary]`, `redis`, `pyyaml`, `requests`, `tritonclient`
- Triton 24.05+、PostgreSQL、Redis、MinIO
- GPU 节点：Triton 独占；训练节点：3090

> 这些脚本没有在生产验证过；使用前先读 `SPEC.md` 对应章节。
