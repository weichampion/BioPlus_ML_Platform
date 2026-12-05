import { Button, Card, Space, Spin } from "antd";
import { useQuery } from "@tanstack/react-query";
import { useNavigate, useParams } from "react-router-dom";
import { api, downloadFile, rawFetch } from "../api/client";
import { ApiError } from "../api/errors";
import type { AnyResult, Job } from "../api/views";
import { JobProgress, useJobStream } from "../components/JobProgress";
import { ErrorBanner } from "../components/QuotaBanner";
import { ResultList } from "../components/Results";
import { useTask } from "../hooks";

export default function JobDetail() {
  const { id = "" } = useParams();
  const nav = useNavigate();
  const initial = useQuery({ queryKey: ["job", id], queryFn: async () => (await api.GET("/v1/jobs/{job_id}", { params: { path: { job_id: id } } })).data as Job });
  const { job, connected } = useJobStream(id, initial.data);
  const current = job ?? initial.data;
  const task = useTask(current?.task);
  const results = useQuery({
    enabled: current?.status === "succeeded",
    queryKey: ["job-results", id],
    queryFn: async () => (await (await rawFetch(`/v1/jobs/${id}/results`)).text())
      .split("\n").filter(Boolean).map((l) => JSON.parse(l) as AnyResult),
  });
  if (!current) return initial.error ? <ErrorBanner error={initial.error} /> : <Spin />;
  return (
    <Space direction="vertical" style={{ width: "100%" }} size="large">
      <Card title={`任务 ${id}`} extra={current.status === "succeeded" && (
        <Space>{(task.data?.export_formats ?? ["jsonl"]).map((f) => (
          <Button key={f} onClick={() => downloadFile(`/v1/jobs/${id}/results?format=${f}`, `${id}.${f}`)}>导出 {f.toUpperCase()}</Button>
        ))}</Space>)}>
        <JobProgress job={current} connected={connected} />
        {current.error && <ErrorBanner error={new ApiError(current.error.code, 0, null, null)} />}
      </Card>
      {current.status === "succeeded" && task.data && (
        <Card title={`结果（${results.data?.length ?? 0}）`} loading={results.isLoading}>
          <ResultList renderer={task.data.ui.renderer} results={results.data ?? []}
            onReview={(r) => nav(`/review/${r.item_id}?task=${current.task}`, { state: { prediction: r } })} />
        </Card>
      )}
    </Space>
  );
}
