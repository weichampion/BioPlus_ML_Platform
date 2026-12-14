// API 客户端（FR-WEB-07：类型来自 OpenAPI 生成的 schema.d.ts）
// 统一注入 Authorization / X-Tenant / Idempotency-Key / traceparent（SPEC §4.3）
import createClient, { type Middleware } from "openapi-fetch";
import type { components, paths } from "./schema";
import { ApiError } from "./errors";
import { authStore } from "../auth";
import { uuid } from "../uuid";

export type Schemas = components["schemas"];

function hex(bytes: number): string {
  const a = new Uint8Array(bytes);
  crypto.getRandomValues(a);
  return Array.from(a, (b) => b.toString(16).padStart(2, "0")).join("");
}

export const traceparent = () => `00-${hex(16)}-${hex(8)}-01`;
export const idempotencyKey = uuid;

export function authHeaders(extra: Record<string, string> = {}): Record<string, string> {
  const h: Record<string, string> = { traceparent: traceparent(), ...extra };
  const s = authStore.get();
  if (s.token) h.Authorization = `Bearer ${s.token}`;
  if (s.activeTenant) h["X-Tenant"] = s.activeTenant;
  return h;
}

async function toError(res: Response): Promise<ApiError> {
  let body: { code?: string; details?: Record<string, unknown> } = {};
  try {
    body = await res.clone().json();
  } catch {
    /* 非 JSON */
  }
  const ra = res.headers.get("Retry-After");
  if (res.status === 401) authStore.logout();
  return new ApiError(body.code ?? "internal_error", res.status, res.headers.get("X-Request-Id"),
    ra ? Number(ra) : null, body.details ?? {});
}

const middleware: Middleware = {
  async onRequest({ request }) {
    for (const [k, v] of Object.entries(authHeaders())) request.headers.set(k, v);
    if (request.method !== "GET" && !request.headers.has("Idempotency-Key")) {
      request.headers.set("Idempotency-Key", idempotencyKey());
    }
    return request;
  },
  async onResponse({ response }) {
    if (!response.ok) throw await toError(response);
    return response;
  },
};

export const api = createClient<paths>({ baseUrl: "" });
api.use(middleware);

/** multipart / 下载 / SSE 等 openapi-fetch 不便覆盖的场景：同样的头与错误处理。 */
export async function rawFetch(path: string, init: RequestInit = {}): Promise<Response> {
  const headers = new Headers(init.headers);
  for (const [k, v] of Object.entries(authHeaders())) if (!headers.has(k)) headers.set(k, v);
  const res = await fetch(path, { ...init, headers });
  if (!res.ok) throw await toError(res);
  return res;
}

/** 上传大文件，带进度；请求体就是文件本身 */
export function uploadBinary(path: string, file: Blob, onProgress: (percent: number) => void, signal: AbortSignal): Promise<unknown> {
  return new Promise((resolve, reject) => {
    const x = new XMLHttpRequest();
    x.open("POST", path);
    for (const [k, v] of Object.entries(authHeaders({ "Content-Type": "application/octet-stream" }))) x.setRequestHeader(k, v);
    x.upload.onprogress = (e) => onProgress(e.lengthComputable ? Math.floor((e.loaded / e.total) * 100) : 0);
    const fail = () => reject(new ApiError("dependency_unavailable", 0, null, null, { reason: "上传中断，请检查网络后重试" }));
    x.onerror = fail; x.onabort = fail;
    x.onload = async () => {
      const res = new Response(x.responseText, { status: x.status });
      if (res.ok) resolve(JSON.parse(x.responseText)); else reject(await toError(res));
    };
    signal.addEventListener("abort", () => x.abort());
    x.send(file);
  });
}

export async function downloadFile(path: string, filename: string): Promise<void> {
  const res = await rawFetch(path);
  const url = URL.createObjectURL(await res.blob());
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  a.click();
  URL.revokeObjectURL(url);
}
