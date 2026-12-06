import { Alert, Button, Card, Col, Descriptions, Row, Space, Spin, Steps } from "antd";
import { useQuery } from "@tanstack/react-query";
import { useNavigate, useParams } from "react-router-dom";
import { api, downloadFile, rawFetch } from "../api/client";
import { ApiError } from "../api/errors";
import type { AnyResult, JobWithQueue } from "../api/views";
import { ExpediteButton } from "../components/Expedite";
import { JobProgress, useJobStream } from "../components/JobProgress";
import { ErrorBanner } from "../components/QuotaBanner";
import { ResultList } from "../components/Results";
import { blockedText, JobStatusTag, PageHeader, PriorityTag } from "../components/ui";
import { useTask } from "../hooks";

const STEP = { queued: 0, running: 1, succeeded: 2, failed: 2, canceled: 2 } as Record<string, number>;

export default function JobDetail() {
  const { id = "" } = useParams();
  const nav = useNavigate();
  const initial = useQuery({ queryKey: ["job", id], refetchInterval: 5000,
    queryFn: async () => (await api.GET("/v1/jobs/{job_id}", { params: { path: { job_id: id } } })).data as JobWithQueue });
  const { job, connected } = useJobStream(id, initial.data);
  const current = (job ? { ...initial.data, ...job } : initial.data) as JobWithQueue | undefined;
  const task = useTask(current?.task);
  const results = useQuery({
    enabled: current?.status === "succeeded",
    queryKey: ["job-results", id],
    queryFn: async () => (await (await rawFetch(`/v1/jobs/${id}/results`)).text())
      .split("\n").filter(Boolean).map((l) => JSON.parse(l) as AnyResult),
  });
  if (!current) return initial.error ? <ErrorBanner error={initial.error} /> : <Spin />;
  const sched = initial.data?.scheduling;
  const queue = initial.data?.queue;
  const active = ["queued", "running"].includes(current.status);
  return (
    <>
      <PageHeader title={<Space>任务 {id.slice(-14)}<PriorityTag priority={initial.data?.priority} /></Space>}
        subtitle={`${current.task} · 提交于 ${new Date(current.created_at).toLocaleString()}`}
        extra={<>
          {active && initial.data?.priority !== "urgent" && <ExpediteButton kind="job" id={id} type="default" size="middle" />}
          {current.status === "succeeded" && (task.data?.export_formats ?? ["jsonl"]).map((f) => (
            <Button key={f} onClick={() => downloadFile(`/v1/jobs/${id}/results?format=${f}`, `${id}.${f}`)}>导出 {f.toUpperCase()}</Button>))}
        </>} />
      <Row gutter={16}>
        <Col xs={24} lg={16}>
          <Card>
            <Steps size="small" current={STEP[current.status] ?? 0} status={current.status === "failed" ? "error" : undefined} style={{ marginBottom: 20 }}
              items={[{ title: "排队" }, { title: "处理中" }, { title: current.status === "failed" ? "失败" : current.status === "canceled" ? "已取消" : "完成" }]} />
            <JobProgress job={current} connected={connected} />
            {current.error && <ErrorBanner error={new ApiError(current.error.code, 0, null, null)} />}
          </Card>
        </Col>
        <Col xs={24} lg={8}>
          <Card title="调度">
            <Descriptions size="small" column={1}>
              <Descriptions.Item label="状态"><JobStatusTag status={current.status} paused={sched?.paused_count} pausing={sched?.pausing} /></Descriptions.Item>
              {current.status === "queued" && queue && <>
                <Descriptions.Item label="排队位置">第 {queue.position} 位（前面 {queue.ahead} 个）</Descriptions.Item>
                <Descriptions.Item label="等待原因">{blockedText(queue.blocked_by)}</Descriptions.Item>
              </>}
              {queue && <Descriptions.Item label="本租户并发">{queue.tenant_running}/{queue.tenant_limit}</Descriptions.Item>}
              {queue && <Descriptions.Item label="集群槽位">{queue.running}/{queue.capacity}</Descriptions.Item>}
            </Descriptions>
            {!!sched?.paused_count && <Alert type="warning" showIcon message={`曾暂停 ${sched.paused_count} 次`}
              description={<>{sched.pause_reason}<br />已完成的页已保存，恢复后从断点继续。</>} />}
          </Card>
        </Col>
      </Row>
      {current.status === "succeeded" && task.data && (
        <Card title={`结果（${results.data?.length ?? 0}）`} loading={results.isLoading} style={{ marginTop: 16 }}>
          <ResultList renderer={task.data.ui.renderer} results={results.data ?? []}
            onReview={(r) => nav(`/review/${r.item_id}?task=${current.task}`, { state: { prediction: r } })} />
        </Card>
      )}
    </>
  );
}
