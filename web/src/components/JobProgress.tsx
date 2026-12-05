// SSE 进度（fetch 流式读取以便携带 Authorization）；断线指数退避重连（AC-WEB-03：断网恢复后继续，不重复提交）
import { useEffect, useState } from "react";
import { Progress, Space, Tag, Typography } from "antd";
import { rawFetch } from "../api/client";
import type { Job } from "../api/views";

const TERMINAL = new Set(["succeeded", "failed", "canceled"]);
const COLOR: Record<string, string> = { queued: "default", running: "processing", succeeded: "success", failed: "error", canceled: "warning" };

export function useJobStream(jobId: string, initial?: Job): { job: Job | undefined; connected: boolean } {
  const [job, setJob] = useState<Job | undefined>(initial);
  const [connected, setConnected] = useState(false);
  useEffect(() => {
    let stop = false;
    let ctrl: AbortController | null = null;
    let backoff = 500;
    async function run() {
      while (!stop) {
        ctrl = new AbortController();
        try {
          const res = await rawFetch(`/v1/jobs/${jobId}/events`, { signal: ctrl.signal });
          setConnected(true);
          backoff = 500;
          const reader = res.body!.getReader();
          const dec = new TextDecoder();
          let buf = "";
          for (;;) {
            const { value, done } = await reader.read();
            if (done) break;
            buf += dec.decode(value, { stream: true });
            let idx;
            while ((idx = buf.indexOf("\n\n")) >= 0) {
              const chunk = buf.slice(0, idx);
              buf = buf.slice(idx + 2);
              const data = chunk.split("\n").find((l) => l.startsWith("data: "));
              if (data) {
                const j = JSON.parse(data.slice(6)) as Job;
                setJob(j);
                if (TERMINAL.has(j.status)) return;
              }
            }
          }
        } catch {
          if (stop) return;
        }
        setConnected(false);
        await new Promise((r) => setTimeout(r, backoff));
        backoff = Math.min(backoff * 2, 10_000);
      }
    }
    run();
    return () => {
      stop = true;
      ctrl?.abort();
    };
  }, [jobId]);
  return { job, connected };
}

export function JobProgress({ job, connected }: { job: Job; connected?: boolean }) {
  const p = job.progress;
  const pct = p.pages_total ? Math.round(((p.pages_done + p.pages_failed) / p.pages_total) * 100) : 0;
  return (
    <Space direction="vertical" style={{ width: "100%" }}>
      <Space>
        <Tag color={COLOR[job.status]}>{job.status}</Tag>
        {job.partial && <Tag color="warning">部分页失败</Tag>}
        {connected === false && !TERMINAL.has(job.status) && <Tag>重连中…</Tag>}
      </Space>
      <Progress percent={pct} status={job.status === "failed" ? "exception" : undefined} />
      <Typography.Text type="secondary">
        页 {p.pages_done}/{p.pages_total ?? "?"}，失败 {p.pages_failed}，识别出 {p.items_found} 项
      </Typography.Text>
    </Space>
  );
}

export { COLOR as JOB_COLORS };
