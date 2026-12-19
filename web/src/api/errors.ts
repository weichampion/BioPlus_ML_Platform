// 统一错误：按 code 映射 UI 文案，不直接展示后端 message（SPEC §4.3）
export class ApiError extends Error {
  constructor(
    public code: string,
    public status: number,
    public requestId: string | null,
    public retryAfter: number | null,
    public details: Record<string, unknown> = {},
  ) {
    super(code);
  }
}

const MESSAGES: Record<string, string> = {
  invalid_image: "图片无法解析，请上传 PNG / JPEG / TIFF",
  invalid_request: "请求参数有误",
  unauthenticated: "登录已过期，请重新登录",
  forbidden: "没有权限执行该操作",
  not_found: "资源不存在或已被删除",
  conflict: "状态已变化或操作重复，请刷新后重试",
  payload_too_large: "文件过大（单图 ≤ 20MB，PDF ≤ 200MB）",
  image_too_small: "图片尺寸过小",
  validation_failed: "内容未通过校验",
  rate_limited: "请求过于频繁，已触发限流",
  quota_exceeded: "今日额度已用完",
  model_unavailable: "模型暂不可用，请稍后重试",
  dependency_unavailable: "依赖服务暂不可用，请稍后重试",
  inference_timeout: "识别超时，请重试或改用异步任务",
  internal_error: "服务内部错误",
};

export function describeError(err: unknown): string {
  if (err instanceof ApiError) {
    // 按需启动的推理服务正在启动（C-40）：后端给的说明已经带了等待时间
    const starting = err.details.starting === true && typeof err.details.reason === "string";
    const base = starting ? (err.details.reason as string) : MESSAGES[err.code] ?? "请求失败";
    const wait = err.retryAfter && !starting ? `（${err.retryAfter}s 后可重试）` : "";
    const rid = err.requestId ? ` · 请求号 ${err.requestId}` : "";
    return `${base}${wait}${rid}`;
  }
  // fetch 连不上时抛 TypeError，各浏览器文案不同；其余是页面自身的错误，不能说成网络问题
  if (err instanceof TypeError && /fetch|network|load failed/i.test(err.message)) return "网络异常，请检查连接";
  console.error(err);
  return `页面内部错误：${err instanceof Error ? err.message : String(err)}`;
}
