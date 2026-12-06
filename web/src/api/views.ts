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
  exclusive: boolean; devices: string[] }
export interface Lease { gpu_id: string; tenant: string; job_id: string; priority: number; state: string; preemptible: boolean;
  heartbeat_at: string; acquired_at: string; preempted_by: string | null;
  waiters: { job_id: string; tenant: string; priority: number; enqueued_at: string }[] }
export interface SchedulerSnapshot { capacity: number; running: number; queued: number; utilization: number | null;
  running_by_priority: Record<string, number>; queued_by_priority: Record<string, number>; oldest_wait_s: number; pausing: number;
  tenants: { tenant: string; running: number; queued: number; paused: number; limit: number }[];
  running_jobs: { job_id: string; tenant: string; priority: Priority; started_at: string; preempt_requested: boolean;
                  pages_done: number; pages_total: number | null; task_name: string }[] }
export interface Resources {
  as_of: string;
  gpu: { devices: GpuDevice[]; nodes: GpuNode[]; allocations: GpuAllocation[]; sources: string[]; errors: { source: string; error: string }[] };
  leases: Lease[]; scheduler: SchedulerSnapshot;
  jobs_24h: { finished: number; by_status: Record<string, number>; wait_p50_s: number | null; wait_p95_s: number | null };
  training_jobs: Record<string, number>; inference: { inflight: Record<string, number>; limits: Record<string, number> };
  preemptions: { pending: number };
}
