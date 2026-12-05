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
