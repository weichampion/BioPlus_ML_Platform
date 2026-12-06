// 我的任务：状态 / 优先级筛选、排队位置、暂停记录、申请加急、取消
import { useState } from "react";
import { Alert, Button, Card, Modal, Progress, Segmented, Space, Table, Tooltip, Typography, message } from "antd";
import { ReloadOutlined } from "@ant-design/icons";
import { useInfiniteQuery, useQuery, useQueryClient } from "@tanstack/react-query";
import { Link } from "react-router-dom";
import { api } from "../api/client";
import { describeError } from "../api/errors";
import type { JobWithQueue, MyQueue } from "../api/views";
import { ExpediteButton } from "../components/Expedite";
import { blockedText, JobStatusTag, PageHeader, PriorityTag } from "../components/ui";

export default function Jobs() {
  const [status, setStatus] = useState<string>("all");
  const qc = useQueryClient();
  const q = useInfiniteQuery({
    queryKey: ["jobs", status],
    initialPageParam: undefined as string | undefined,
    queryFn: async ({ pageParam }) => (await api.GET("/v1/jobs", { params: { query: {
      limit: 20, cursor: pageParam, status: status === "all" ? undefined : status } } })).data as { items: JobWithQueue[]; next_cursor: string | null },
    getNextPageParam: (last) => last.next_cursor ?? undefined,
    refetchInterval: 5000,
  });
  const queue = useQuery({ queryKey: ["my-queue"], refetchInterval: 5000,
    queryFn: async () => (await api.GET("/v1/queue")).data as MyQueue });
  const pos = new Map((queue.data?.jobs ?? []).map((j) => [j.job_id, j.queue]));
  const rows = q.data?.pages.flatMap((p) => p.items) ?? [];

  function cancel(j: JobWithQueue) {
    Modal.confirm({
      title: `取消任务 ${j.job_id.slice(-12)}？`, content: "已处理的页会保留，未开始的页不再调度。", okButtonProps: { danger: true },
      onOk: async () => {
        try {
          await api.DELETE("/v1/jobs/{job_id}", { params: { path: { job_id: j.job_id } } });
          qc.invalidateQueries({ queryKey: ["jobs"] });
        } catch (e) { message.error(describeError(e)); }
      },
    });
  }

  const qd = queue.data;
  return (
    <>
      <PageHeader title="我的任务" subtitle="异步任务按 优先级 → 租户公平 → 提交时间 调度"
        extra={<><Segmented value={status} onChange={(v) => setStatus(String(v))} options={[
          { value: "all", label: "全部" }, { value: "queued", label: "排队" }, { value: "running", label: "运行" },
          { value: "succeeded", label: "完成" }, { value: "failed", label: "失败" }, { value: "canceled", label: "取消" }]} />
          <Button icon={<ReloadOutlined />} onClick={() => q.refetch()} /></>} />
      {qd && (
        <Alert type="info" showIcon style={{ marginBottom: 16 }} message={
          <Space wrap size="large">
            <span>本租户运行 <b>{qd.jobs.filter((j) => j.status === "running").length}</b> / 上限 {qd.limits.max_concurrent_jobs}</span>
            <span>排队 <b>{qd.jobs.filter((j) => j.status === "queued").length}</b> / 上限 {qd.limits.max_queued_jobs}</span>
            <span>集群槽位 {qd.cluster.running}/{qd.cluster.capacity}，全平台排队 {qd.cluster.queued}</span>
            <Typography.Text type="secondary">急需结果？对排队中的任务「申请加急」，审批后优先处理</Typography.Text>
          </Space>} />
      )}
      <Card styles={{ body: { padding: 0 } }}>
        <Table rowKey="job_id" dataSource={rows} loading={q.isLoading} pagination={false} columns={[
          { title: "任务", dataIndex: "job_id", render: (id: string) => <Link to={`/jobs/${id}`}>{id.slice(-14)}</Link> },
          { title: "类型", dataIndex: "task" },
          { title: "优先级", dataIndex: "priority", render: (p: string) => <PriorityTag priority={p} /> },
          { title: "状态", render: (_: unknown, j: JobWithQueue) => <JobStatusTag status={j.status} paused={j.scheduling?.paused_count} pausing={j.scheduling?.pausing} /> },
          { title: "进度 / 排队", width: 240, render: (_: unknown, j: JobWithQueue) => {
            if (j.status === "queued") {
              const p = pos.get(j.job_id);
              return p ? <Tooltip title={blockedText(p.blocked_by)}>第 <b>{p.position}</b> 位 · 前面 {p.ahead} 个</Tooltip> : "排队中";
            }
            const pct = j.progress.pages_total ? Math.round(((j.progress.pages_done + j.progress.pages_failed) / j.progress.pages_total) * 100) : 0;
            return <Progress percent={pct} size="small" status={j.status === "failed" ? "exception" : j.status === "running" ? "active" : undefined} />;
          } },
          { title: "识别项", render: (_: unknown, j: JobWithQueue) => j.progress.items_found },
          { title: "提交", dataIndex: "created_at", render: (t: string) => new Date(t).toLocaleString() },
          { title: "操作", render: (_: unknown, j: JobWithQueue) => ["queued", "running"].includes(j.status) && (
            <Space size={0}>
              {j.priority !== "urgent" && <ExpediteButton kind="job" id={j.job_id} />}
              <Button size="small" type="link" danger onClick={() => cancel(j)}>取消</Button>
            </Space>) },
        ]} />
      </Card>
      {q.hasNextPage && <Button block style={{ marginTop: 12 }} onClick={() => q.fetchNextPage()} loading={q.isFetchingNextPage}>加载更多</Button>}
    </>
  );
}
