# 需求追溯矩阵（v0.1）

> 只列**已有代码与测试覆盖**的需求。"测试"列为 pytest 用例（路径相对仓库根）。
> 未列出的需求见 [overview.md §4 已知差距](overview.md#4-已知差距诚实清单)。

## 多任务（SPEC §3）

| ID | 实现 | 测试 |
| :--- | :--- | :--- |
| FR-TASK-01/04 | `biopulse_tasks/spec.py`、`repo.py`（PG 版本化 + YAML 种子） | `packages/biopulse-tasks/tests/test_tasks.py::test_taskspecs_load_and_plugins_cover_six_protocols` |
| FR-TASK-02/06 | 控制器只读 TaskSpec + 插件；`/v1/tasks/{task}/infer` 通用端点 | `services/release-controller/tests/test_machine.py::test_classification_uses_same_pipeline`、`services/ocsr-api/tests/test_infer.py::test_classification_generic_endpoint` |
| FR-TASK-05 | `biopulse_tasks/protocols.py`、`plugins/ocsr.py`、`plugins/classification.py` | `test_tasks.py` |

## API 与在线服务（SPEC §5 / §6 / §10）

| ID | 实现 | 测试 |
| :--- | :--- | :--- |
| §5.1 错误结构 / X-Request-Id | `ocsr_api/app.py` 异常处理 | `test_infer.py::test_requires_auth_and_uses_error_envelope` |
| §5.1 幂等 | `ocsr_api/idempotency.py` | `test_infer.py::test_idempotency_replay_and_conflict` |
| §5.6 限流头 / Retry-After | `ocsr_api/quota.py` | `test_infer.py::test_rate_limit_headers` |
| FR-API-01 | `routers/jobs.py`（PG 唯一键） | `services/ocsr-api/tests/test_jobs_review.py::test_job_create_idempotent_get_cancel` |
| FR-API-02 | `job_worker/webhook.py` | `services/job-worker/tests/test_worker.py::test_webhook_signed_and_retried` |
| FR-API-03 | 插件 `export_rows`（jsonl/csv/sdf） | `test_worker.py::test_pdf_job_end_to_end_with_exports` |
| FR-API-05 / FR-SERVE-10 | `orchestrator.py` deadline | `test_infer.py::test_deadline_returns_504_without_partial` |
| FR-SERVE-01 | 预测事件经 `AsyncPublisher`；原图 `ImageSpool` 旁路 | `test_infer.py::test_low_confidence_prediction_events` |
| FR-SERVE-07 | `biopulse_chem_ops/pool.py` | `packages/biopulse-chem-ops/tests/test_chem_ops.py::test_isolated_pool` |
| FR-SERVE-08 | `ResultCache.key` 含 `ReleaseRef.cache_tag()` | `test_infer.py::test_routes_canary_and_cache_isolation` |
| FR-SERVE-09/11 | `Orchestrator._admit`、`CircuitBreaker` | `test_infer.py::test_backend_failure_maps_to_503` |
| §6.4 租户交叉校验 / RBAC | `ocsr_api/auth.py` | `test_infer.py::test_tenant_cross_check`、`test_platform_service_account_can_act_for_tenant`、`test_jobs_review.py::test_rbac` |
| FR-JOB-01/02/03 | `job_worker/worker.py` | `test_worker.py::test_resume_skips_done_pages`、`test_page_failure_is_partial_and_dlq`、`test_cancel_stops_scheduling` |
| FR-ARCH-03 | `RedisSemaphore`（GPU 队列令牌）+ `MAX_INFLIGHT_PAGES` | `test_worker.py`（间接） |

## 数据 / 标注（SPEC §7）

| ID | 实现 | 测试 |
| :--- | :--- | :--- |
| FR-DATA-01 | `biopulse_core/storage.py`（内容寻址、拒绝同名覆盖、路径穿越防护） | `packages/biopulse-core/tests/test_core.py::test_object_store_content_addressing` |
| FR-DATA-03 / §7.6 | `biopulse_tasks/splits.py`、`datagates.py` | `test_tasks.py::test_group_split_is_deterministic_and_leak_free`、`test_data_gates` |
| FR-DATA-04 | `biopulse_tasks/validation.py` + 插件 `label_schema` | `test_jobs_review.py::test_review_claim_and_feedback`、`test_tasks.py::test_label_schema_validation` |
| FR-DATA-14 | 数据门禁报告绑定 `manifest_sha256` | `test_tasks.py::test_data_gates` |
| FR-DATA-15/16、FR-PROD-03 | `routers/review.py`、`job_worker/miner.py` | `tests/test_e2e.py::test_feedback_closes_the_loop`、`test_worker.py::test_miner_builds_review_queue` |

## 数据集管线（SPEC §7.3–§7.6，ADR-01/03）

| ID | 实现 | 测试 |
| :--- | :--- | :--- |
| §7.3 九个阶段 | `pipelines/src/biopulse_pipelines/dataset/{stages,build}.py`（LocalEngine / SparkEngine 共用） | `pipelines/tests/test_dataset_build.py` |
| FR-DATA-02 版本不可变 | manifest 同名不同内容拒绝；目录 `DatasetExists` | `test_classification_dataset_published_with_lineage` |
| FR-DATA-03 / §7.6 零交集 | `biopulse_tasks.splits.component_split`（groupKey ∪ leakageKeys 连通分量） | `test_ocsr_dedupe_quarantine_reject_and_leakage`、`test_component_split_merges_leakage_keys` |
| FR-DATA-05 增量 | 确定性对象 key + 存在即跳过 | `test_incremental_rebuild_and_psi` |
| FR-DATA-06 | `engine.SPARK_CONF`（AQE、DPP、executor 3g） | 静态（真机验证） |
| FR-DATA-07 | fan-out 在 Spark mapPartitions 内；Airflow 只编排阶段 | `pipelines/tests/test_airflow.py` |
| FR-DATA-13 | 硬门禁失败不打包不发布，报告落 silver-items/reports | `test_hard_gate_failure_blocks_publish`、`test_cli_exit_codes` |
| FR-DATA-14 | 报告 `manifest_sha256`；训练 data-gate 校验 | `ml/tests/test_training_cli.py::test_data_gate` |
| FR-DATA-11/12 血缘 | `biopulse_core/datasets.py`；`/v1/datasets/{v}/items`、`/lineage` | `services/ocsr-api/tests/test_orchestration.py::test_dataset_endpoints`、`tests/test_data_to_serve_e2e.py` |
| §7.5 软门禁 PSI | `build.histogram / psi_against`（沿用上一版本分箱） | `test_incremental_rebuild_and_psi`、`test_quality_features` |

## 编排（Airflow，SPEC §8.2 / §9.3）

| 项 | 实现 | 测试 |
| :--- | :--- | :--- |
| API → DAG 触发（幂等）/ 状态同步 | `ocsr_api/airflow.py`、`routers/admin.py`、`routers/datasets.py` | `test_orchestration.py` |
| DAG 引用的入口真实存在 | `pipelines/airflow/dags/*.py` | `test_airflow.py::test_dag_files_reference_real_entrypoints` |
| DAG 业务逻辑（verify / 回调 / request_release） | `biopulse_pipelines/airflow_tasks.py` | `test_airflow.py` |
| DagBag 加载 | — | `test_dagbag_imports`（装了 airflow 时运行） |

## 训练（SPEC §8）

| ID | 实现 | 测试 |
| :--- | :--- | :--- |
| FR-TRAIN-01、FR-TEN-06 | `biopulse_ml/train/runner.py` | `ml/tests/test_ml.py::test_runner_sigterm_checkpoint_and_resume` |
| FR-TRAIN-02 / FR-PROD-04 | `biopulse_ml/train/repro.py` | `test_ml.py::test_repro_manifest` |
| FR-TRAIN-07/08 | `biopulse_ml/eval/bootstrap.py`、G4 champion 对比 | `test_ml.py::test_bootstrap_decision`、`test_champion_comparison_fr_train_08` |
| §8.2 data-gate→train→evaluate→export | `biopulse_ml/cli.py` + `recipes/linear.py` | `ml/tests/test_training_cli.py`（真实训练 + ONNX parity + G1–G5） |
| FR-TRAIN-01 续训（CLI 级） | `TrainingRunner` + recipe save/load | `test_training_cli.py::test_resume_from_checkpoint` |
| FR-TRAIN-03 | export 上传 `mlflow` 桶，控制器按前缀下载打包 | `tests/test_data_to_serve_e2e.py` |
| FR-TRAIN-05 | `tracking.py`（MLflow 可选，本地 tracking.json） | `test_training_cli.py` |
| FR-TRAIN-06 | 分片带切片字段，evaluate 输出 slices | `test_training_cli.py` |

## 发布（SPEC §9）

| ID | 实现 | 测试 |
| :--- | :--- | :--- |
| FR-REL-01/09 | `machine.py`（幂等 handler）、`store.py`（release_steps） | `test_machine.py::test_first_release_becomes_stable` |
| FR-REL-02 / AC-REL-05 | `store.claim/renew`、`Reconciler._lease_keeper` | `test_machine.py::test_controller_crash_during_loading_is_taken_over` |
| FR-REL-03 | `model_server.load_group` saga | `test_machine.py::test_load_failure_compensates` |
| FR-REL-04/22 | `Reconciler.rollback`（只写路由） | `test_machine.py::test_training_to_canary_promote_and_rollback`、`tests/test_e2e.py` |
| FR-REL-05/10 | dry-run 分支 | `test_machine.py::test_dry_run_does_not_switch_traffic` |
| FR-REL-06 | `store.allocate_triton_version` | `test_machine.py::test_triton_versions_monotonic` |
| FR-REL-07/08 | `artifact.py`（manifest sha256、签名、部署前复验） | `test_machine.py::test_tampered_artifact_rejected_before_load` |
| FR-REL-12 / AC-REL-06 | `training_run_id` 唯一 | `test_api.py::test_create_is_idempotent_by_training_run`、`tests/test_e2e.py` |
| FR-REL-13 | `gates.judge` | `test_machine.py::test_gate_report_must_bind_manifest`、`ml/tests/test_ml.py` |
| FR-REL-14 | `SubprocessGateRunner` / `K8sJobGateRunner` | `tests/test_e2e.py::test_train_to_serve_canary_rollback` |
| FR-REL-15 | `check_memory_budget` | `test_machine.py::test_insufficient_gpu_memory` |
| FR-REL-17 / NFR-PERF-02 | `warmup.py`（P99 ≤ 0.8×SLO） | `test_machine.py`（warmup 步骤） |
| FR-REL-21 | `_all_ready` 切流前检查 | `test_machine.py` |
| §9.8 单架构 engine | `_check_layout` | `test_machine.py::test_trt_single_arch_rejected` |
| AC-REL-01 | 训练产物 → canary 全自动 | `tests/test_e2e.py` |
| AC-REL-03 | 坏模型 → GATE_FAILED，stable 不变 | `test_machine.py::test_bad_model_is_gated_and_stable_unchanged`、`tests/test_e2e.py` |
| AC-REL-04 | guardrail 连续违规自动回滚 | `test_machine.py::test_guardrail_auto_rollback` |
| §9.4 G1–G5 | `biopulse_ml/gates` | `ml/tests/test_ml.py::test_good_model_passes_all_layers`、`test_bad_model_is_blocked` |

## 多租户（SPEC §11）

| ID | 实现 | 测试 |
| :--- | :--- | :--- |
| FR-TEN-01/02 | `deploy/k8s/base/00-02*.yaml`、各 Deployment 标签 | `tests/test_manifests.py` |
| §11.3 PriorityClass | `02-priorityclasses.yaml` | `tests/test_manifests.py::test_priority_classes_match_spec` |
| FR-TEN-07/09/10/11/12 | `biopulse_core/lease.py` | `test_core.py::test_lease_*`、`test_preemption_*`、`ml/tests/test_ml.py::test_runner_waits_for_lease` |
| FR-TEN-13 | `GpuLeaseManager.gpu_hours`、`GET /v1/usage` | `test_core.py::test_preemption_protocol`、`test_jobs_review.py::test_usage_and_api_keys` |

## 前端（SPEC §4）

| ID | 实现 | 验证 |
| :--- | :--- | :--- |
| FR-WEB-01 | `pages/Workspace.tsx`（拖入即识别） | `tsc` + `vite build` 通过；未做浏览器 E2E |
| FR-WEB-02 / AC-WEB-02 | `pages/Review.tsx`（键盘流、sessionStorage 队列） | 同上 |
| FR-WEB-04/06 | `pages/Releases.tsx`（权重滑块、转正/回滚二次确认、审计时间线） | 同上 |
| FR-WEB-05 | `components/Molecule.tsx`（RDKit.js WASM） | 同上 |
| FR-WEB-07 | `npm run gen:api` → `src/api/schema.d.ts`；`tests/test_manifests.py::test_openapi_in_sync` | pytest |
| AC-WEB-03 | `components/JobProgress.tsx`（SSE 断线指数退避重连） | 未做浏览器 E2E |
| AC-WEB-05 | `components/QuotaBanner.tsx` | 未做浏览器 E2E |
