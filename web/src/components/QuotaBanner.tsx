// AC-WEB-05：配额用尽时显示明确提示与 Retry-After，不白屏
import { Alert } from "antd";
import { ApiError, describeError } from "../api/errors";

export function ErrorBanner({ error }: { error: unknown }) {
  if (!error) return null;
  const quota = error instanceof ApiError && (error.code === "rate_limited" || error.code === "quota_exceeded");
  return (
    <Alert showIcon type={quota ? "warning" : "error"} style={{ marginBottom: 16 }}
      message={quota ? "额度提示" : "请求失败"}
      description={<>
        {describeError(error)}
        {quota && error instanceof ApiError && error.details?.use_async ? "，建议改用异步任务（上传 PDF）" : null}
        {quota && " · 如需更高额度请联系管理员"}
      </>} />
  );
}
