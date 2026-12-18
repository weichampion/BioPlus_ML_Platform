// 响应视图类型。说明：当前后端多数端点返回 dict（OpenAPI 中响应为 any），请求体类型已由 schema.d.ts 生成；
// 待后端补 response_model 后，这里的接口应替换为生成类型（见 docs/architecture/overview.md「已知差距」）。
export interface ModelRef { name: string; version: string; runtime?: string }
export interface MoleculeResult {
  item_id: string; smiles: string; smiles_canonical: string; inchikey: string | null;
  confidence: number; valid: boolean; bbox: number[]; warnings: string[];
}
export interface ClassResult {
  item_id: string; label: string; confidence: number; top_k: { label: string; prob: number }[];
  bbox: number[]; warnings: string[];
}
export type AnyResult = (MoleculeResult | ClassResult) & { page_no?: number; job_id?: string; model_version?: string };
export interface InferResponse {
  request_id: string; task_type: string; model: ModelRef; cached: boolean; degraded: string | null;
  results: AnyResult[]; timings_ms: Record<string, number>;
}
export interface Job {
  job_id: string; task: string; task_type: string; status: string; partial: boolean; cancel_requested: boolean;
  progress: { pages_total: number | null; pages_done: number; pages_failed: number; items_found: number };
  created_at: string; started_at: string | null; finished_at: string | null;
  error: { code: string; message: string } | null; results_url: string | null;
}
export interface TaskInfo {
  name: string; version: number; task_type: string; spec: Record<string, any>;
  ui: { renderer: string; editor: Record<string, any> }; label_schema: Record<string, any>; export_formats: string[];
}
export interface ReviewItem {
  item_id: string; task_name: string; task_type: string; source: string; status: string; confidence: number | null;
  prediction: Record<string, any>; model_version: string | null; image_url?: string; job_id?: string | null;
  page_no?: number | null; created_at: string; labels?: Record<string, any>[]; ui?: TaskInfo["ui"];
  label_schema?: Record<string, any>;
}
export interface Release {
  release_id: string; task_name: string; model: string; semantic_version: string; state: string; runtime: string;
  canary_weight: number; canary_step: number; dry_run: boolean; previous_release_id: string | null;
  manifest_sha256: string | null; created_at: string; updated_at: string; requested_by: string | null;
  models: { stage: string; triton_name: string; triton_version: number }[];
  error: { code: string; detail: string } | null;
  steps?: { step: string; status: string; attempt: number; output: any; error: string | null; started_at: string; finished_at: string | null }[];
  events?: { id: number; event: string; actor: string; payload: any; created_at: string }[];
}

// ---- 调度 / 加急 / 资源（C-20/21/22）
export type Priority = "low" | "normal" | "high" | "urgent";
export interface QueueInfo {
  capacity: number; running: number; tenant_running: number; tenant_limit: number;
  position: number | null; ahead: number; blocked_by?: "capacity" | "tenant_limit" | null;
}
export interface JobScheduling { paused_count: number; pause_reason: string | null; last_paused_at: string | null; pausing: boolean }
export interface JobWithQueue extends Job { priority: Priority; scheduling: JobScheduling; queue?: QueueInfo | null }
export interface MyQueue {
  tenant: string; limits: { max_concurrent_jobs: number; max_queued_jobs: number };
  cluster: { capacity: number; running: number; queued: number };
  jobs: { job_id: string; status: string; priority: Priority; task_name: string; created_at: string; paused_count: number;
          pages_done: number; pages_total: number | null; queue?: QueueInfo }[];
  training_jobs: { training_job_id: string; status: string; task_name: string;
                   waiting_gpu?: { gpu_id: string; position: number; holder: string }; holding_gpu?: string }[];
}
export interface PreemptionRequest {
  request_id: string; tenant: string; target_kind: "job" | "training_job"; target_id: string; reason: string;
  status: "pending" | "approved" | "executed" | "rejected" | "cancelled"; requested_by: string;
  decided_by: string | null; decision_note: string | null; victims: { kind: string; id: string; tenant?: string; priority?: string; gpu?: string }[] | null;
  assessment: Record<string, any> | null; created_at: string; decided_at: string | null; executed_at: string | null;
}
export interface GpuDevice { node: string; index: string; model: string; uuid: string; util_pct: number | null;
  mem_used_mb: number | null; mem_total_mb: number | null; temp_c: number | null; power_w: number | null; source: string }
export interface GpuNode { node: string; model: string; gpus: number; allocatable_gpus: number; role: string; allocated: Record<string, number> }
export interface GpuAllocation { node: string; namespace: string; pod: string; phase: string; priority_class: string;
  tenant: string; workload: string; gpu: number; gpumem_mb: number | null; gpumem_pct: number | null; gpucores: number | null;
  exclusive: boolean; devices: string[];
  mem_used_mb?: number | null; util_pct?: number | null;   // HAMi 监控的实际使用
  code_run?: string; app?: string }
/** 正在运行的代码运行 / 在线接口（管理员资源页） */
export interface Workload { kind: "run" | "service"; id: string; name: string; created_by: string; status: string; phase: string | null;
  started_at: string | null; cpu: number; memory_gb: number; gpumem_mb: number; max_hours: number | null;
  latest: Record<string, number>; pods: { pod: string; cpu: number; memory_mb: number }[];
  cpu_used: number | null; memory_used_mb: number | null; progress?: RunProgress | null }
export interface Lease { gpu_id: string; tenant: string; job_id: string; priority: number; state: string; preemptible: boolean;
  heartbeat_at: string; acquired_at: string; preempted_by: string | null;
  waiters: { job_id: string; tenant: string; priority: number; enqueued_at: string }[] }
export interface SchedulerSnapshot { capacity: number; running: number; queued: number; utilization: number | null;
  running_by_priority: Record<string, number>; queued_by_priority: Record<string, number>; oldest_wait_s: number; pausing: number;
  tenants: { tenant: string; running: number; queued: number; paused: number; limit: number }[];
  running_jobs: { job_id: string; tenant: string; priority: Priority; started_at: string; preempt_requested: boolean;
                  pages_done: number; pages_total: number | null; task_name: string }[] }
export interface ClusterNode {
  name: string; ready: boolean; roles: string[]; unschedulable: boolean; internal_ip: string | null;
  os_image: string; kernel: string; container_runtime: string; age_s: number | null;
  cpu: { capacity: number; allocatable: number; requested: number; used: number | null };
  memory_mb: { capacity: number; allocatable: number; requested: number; used: number | null };
  pods: { capacity: number; allocatable: number; count: number };
  gpu: { product: string; physical: number; slots: number; allocatable: number; requested: number; memory_mb: number | null };
  taints: { key: string; value: string; effect: string }[];
}
export interface ClusterNamespace {
  name: string; pods: number; running: number; pending: number; failed: number; succeeded: number;
  cpu_requested: number; memory_mb_requested: number; gpu_requested: number;
}
export interface ClusterQuota { namespace: string; name: string; hard: Record<string, string>; used: Record<string, string> }
export interface ClusterProblem {
  namespace: string; pod: string; phase: string; reason: string; restarts: number; node: string | null;
  message: string; age_s: number | null;
}
export interface VolcanoQueue {
  name: string; state: string; weight: number; reclaimable: boolean;
  capability: Record<string, string>; allocated: Record<string, string>;
  running: number; pending: number; inqueue: number;
}
export interface ClusterServiceRow {
  namespace: string; name: string; role: string; type: string;
  cluster_ip: string | null; ports: number[]; node_ports: number[];
}
export interface Cluster {
  sources: string[]; errors: { source: string; error: string }[];
  nodes: ClusterNode[]; namespaces: ClusterNamespace[]; quotas: ClusterQuota[];
  volcano?: { queues: VolcanoQueue[]; podgroups: { total: number; by_phase: Record<string, number> } };
  services?: ClusterServiceRow[];
  pods: { total: number; running: number; pending: number; failed: number; succeeded: number; restarts: number; problems: ClusterProblem[] };
  totals: { nodes: number; ready: number; cpu_cores: number; cpu_requested: number; cpu_used: number | null;
            memory_mb: number; memory_requested: number; memory_used: number | null;
            pods: number; pods_running: number; pods_pending: number; pods_failed: number; pods_problem: number;
            restarts: number; gpu_physical: number; gpu_slots: number; gpu_requested: number };
}
export interface Resources {
  as_of: string;
  gpu: { devices: GpuDevice[]; nodes: GpuNode[]; allocations: GpuAllocation[]; sources: string[]; errors: { source: string; error: string }[] };
  workloads?: Workload[];
  cluster: Cluster;
  leases: Lease[]; scheduler: SchedulerSnapshot & { aging_s?: number; aged_boosted?: number };
  jobs_24h: { finished: number; by_status: Record<string, number>; wait_p50_s: number | null; wait_p95_s: number | null };
  training_jobs: Record<string, number>;
  inference: {
    inflight: Record<string, number>; limits: Record<string, number>;
    queued?: Record<string, number>; queue_limits?: Record<string, number>;
    stats?: { admitted: number; queued_waits: number; shed_429: number; coalesced_hits: number };
    backend?: { batches?: number; items?: number; max_observed_batch?: number; providers?: Record<string, string> };
  };
  preemptions: { pending: number };
}

// ---- 工作台 / 运维控制台（C-23）
export interface QueueEta extends QueueInfo { eta_s?: number }
export interface MyQueueV2 extends Omit<MyQueue, "jobs"> {
  estimate: { median_run_s: number; starts_now: boolean; next_position: number | null; next_eta_s: number };
  usage: { gpu_hours_month: number; gpu_hours_quota: number };
  jobs: (MyQueue["jobs"][number] & { queue?: QueueEta })[];
}
export interface TrainingTemplate { id: string; label: string; description?: string; configUri: string; estGpuHours?: number; default?: boolean }
export interface TrainingProgress {
  model: string; epochs: number | null; step: number; total: number | null; eta_s: number | null; updated_at?: string;
  resumes: { step: number; at: string }[]; curve: ({ step: number } & Record<string, number>)[];
}
export interface TrainingRun {
  progress?: TrainingProgress | null;
  training_run_id: string; mlflow_run_id: string; status: string; metrics: Record<string, number> | null;
  repro_manifest: Record<string, any> | null; artifact_uri: string | null; created_at: string; finished_at: string | null;
}
export interface TrainingJob {
  training_job_id: string; tenant: string; task_name: string; task_type: string; dataset_version: string; config_uri: string;
  priority: string; auto_release: boolean; status: string; requested_by: string; orchestrator_ref: string | null;
  created_at: string; finished_at: string | null; template?: string | null; runs?: TrainingRun[];
  releases?: { release_id: string; semantic_version: string; state: string; canary_weight: number; created_at: string }[];
}
export interface DatasetRow {
  dataset_id: string; version: string; task_type: string; task_spec: string; iceberg_snapshot: number; split_version: string;
  manifest_sha256: string; counts: Record<string, number>; gate_passed: boolean; soft_warnings: number; created_at: string; gate_report?: any;
}
export interface RouteRef { release_id: string; semantic_version: string; runtime?: string }
export interface ModelRoute {
  task: string; task_type: string; model: string; runtime: string; canary_weight: number; stable: RouteRef | null; canary: RouteRef | null;
  external?: string | null;   // 无自研发布时由外部引擎应答（如 decimer-v2）
}
/** 能力当前能否推理：有线上版本，或由外部引擎应答。 */
export const isServing = (m?: { stable: unknown; external?: string | null }) => !!(m?.stable || m?.external);
export interface ModelVersion {
  release_id: string; semantic_version: string; state: string; canary_weight: number; dataset_version: string; runtime: string;
  created_at: string; requested_by: string | null; training_run_id: string; training_job_id: string | null;
  metrics: Record<string, number> | null; route: "stable" | "canary" | null;
}
export interface ModelVersions {
  task: string; task_type: string; primary_metric: string; gates: string[]; slo: { p99Ms: number; minRps: number };
  canary_weight: number; versions: ModelVersion[];
}
export interface Slo {
  source: "prometheus" | "local"; window: string; requests: number | null; rps: number | null; p99_ms: number | null;
  error_rate: number | null; targets: { error_rate: number; p99_ms: number }; error?: string;
  models: { model: string; requests: number | null; rps: number | null; p99_ms: number | null; error_rate: number | null }[];
}
export interface ServiceRow {
  task: string; task_type: string; model: string; stable: string | null; canary: string | null; canary_weight: number; external?: string | null;
  slo: { p99_ms: number; min_rps: number }; rps: number | null; requests: number | null; p99_ms: number | null; error_rate: number | null;
}
export interface PlatformAlert { level: "critical" | "warning" | "info"; kind: string; message: string; hint?: string }
export interface Overview { as_of: string; slo: Slo; services: ServiceRow[]; alerts: PlatformAlert[] }
export const QUOTA_FIELDS = ["max_concurrent_jobs", "max_queued_jobs", "gpu_hours_month", "daily_pages",
  "interactive_rps", "interactive_burst", "batch_rps"] as const;
export type QuotaField = (typeof QUOTA_FIELDS)[number];
export interface TenantRow {
  tenant_id: string; name: string; quota: Record<QuotaField, number | null>;
  usage: { gpu_hours_month: number; cost_cny_month: number; pages_today: number; running: number; queued: number };
}

// 开发环境（C-32）
export type WorkspaceKind = "python" | "java";
export interface WorkspaceImage { image_id: string; name: string; kind: WorkspaceKind; image: string; description: string;
  components: string[]; enabled: boolean; created_by: string; created_at: string }
export interface Workspace { workspace_id: string; name: string; image_name: string; kind: WorkspaceKind;
  cpu: number; memory_gb: number; gpumem_mb: number; created_at: string; started_at: string | null;
  state: "running" | "starting" | "queued" | "stopping" | "stopped" | "failed" | "unknown"; detail: string }

// 正式运行（C-35）
export type CodeRunStatus = "queued" | "running" | "succeeded" | "failed" | "canceled";
export interface CodeRun { run_id: string; name: string; workspace_id: string | null; workspace_name: string | null; package_name: string | null; build: string | null; model_id: string | null; model_name: string | null; model_path: string | null; from_run: string | null; source_dir: string; image: string;
  command: string; smoke_command: string | null; cpu: number; memory_gb: number; gpumem_mb: number; max_hours: number; status: CodeRunStatus; reason: string | null;
  code: { sha256: string; files: number; bytes: number; skipped: string[]; skipped_links: string[]; build?: { mode: string; dockerfile: string | null }; infer?: string; input?: string;
    dataset?: { id: string; name: string; version: number; dir: string } }; metrics: Record<string, number> | null; dataset_id?: string | null;
  created_by: string; created_at: string; started_at: string | null; finished_at: string | null;
  phase?: string; phase_detail?: string; progress?: RunProgress | null }
/** 进度：percent 0~100；end_at 为预计结束的秒级时间戳 */
export interface RunProgress { percent: number; done: number | null; total: number | null; end_at: number | null }
export interface CodeRunDetail extends CodeRun { points: Record<string, number>[]; files: { path: string; size: number; mtime: number }[]; files_total: number; failed_at: string | null; store_ok: boolean;
  found_model: string | null; saved_models: { model_id: string; name: string; version: number }[]; used_model: { name: string; version: number } | null }
export interface RunPreview { files: number; bytes: number; max_bytes: number; skipped: string[]; skipped_links: string[]; entries: string[]; requirements: boolean;
  config: { dataset?: string; command?: string; smoke?: string; gpumem_gb?: number; cpu?: number; memory_gb?: number; max_hours?: number; infer?: string; model?: { name?: string; path?: string } } }
/** 正式运行产出的模型（C-37） */
/** 代码运行用的数据集（C-39）：上传或从服务器目录导入，经 Airflow 处理后挂载到 /data/datasets/<name> */
export interface RunDataset { dataset_id: string; name: string; version: number; description: string | null; source: "upload" | "server" | "hf"; source_path: string | null;
  options: { dedupe: boolean; val_ratio: number; to_jsonl?: boolean; revision?: string; include?: string[] }; status: "uploading" | "processing" | "ready" | "failed"; reason: string | null;
  stats: Record<string, number | Record<string, number>> | null; created_by: string; created_at: string; started_at: string | null; finished_at: string | null;
  files: { path: string; size: number }[]; bytes: number; mount: string }
export interface RunDatasetDetail extends RunDataset { dag_run_id: string | null; part_bytes: number; uploaded?: Record<string, number[]>;
  manifest: { layout: string; files: { path: string; bytes?: number; rows?: number; count?: number }[]; files_total: number; samples: { path: string; lines: string[] }[]; seconds: number } | null }
export interface TrainedModel { model_id: string; name: string; version: number; run_id: string; run_name: string; path: string; infer_command: string | null;
  serve: { command: string; port?: number; health?: string } | null;
  info: { source_path: string; files: number; bytes: number; sha256: string; main_file: string | null }; metrics: Record<string, number> | null;
  cpu: number; memory_gb: number; gpumem_mb: number; created_by: string; created_at: string }
/** 训练产出的模型部署成的在线接口（C-38） */
export interface ModelService { service_id: string; name: string; model_id: string; model_name: string; model_version: number; command: string; port: number; health: string;
  cpu: number; memory_gb: number; gpumem_mb: number; idle_minutes: number; state: "ready" | "starting" | "stuck" | "queued" | "asleep" | "off" | "failed" | "updating" | "unknown"; detail: string;
  last_used_at: string | null; created_by: string; created_at: string }
/** 本地上传的代码包（C-36）；deploy.reason 不为空 = 不能在 Pod 里运行 */
export interface CodePackage extends RunPreview { package_id: string; name: string;
  deploy: { mode: "direct" | "dockerfile" | "compose"; dockerfile: string | null; kind: WorkspaceKind; reason: string | null } }
