// 我的任务（C-23）：推理 / 训练 / 数据集 / 加急申请 分页签；统一状态、优先级、排队位置
import { useState } from "react";
import { Alert, Button, Card, Modal, Progress, Segmented, Space, Table, Tabs, Tag, Tooltip, Typography, message } from "antd";
import { PlusOutlined, ReloadOutlined } from "@ant-design/icons";
import { useInfiniteQuery, useQueryClient } from "@tanstack/react-query";
import { Link, useNavigate, useSearchParams } from "react-router-dom";
import { api } from "../api/client";
import { describeError } from "../api/errors";
import type { JobWithQueue, TrainingJob } from "../api/views";
import { useAuth } from "../auth";
import { ExpediteButton } from "../components/Expedite";
import { useTaskLabel } from "../components/UnifiedTasks";
import { blockedText, fmtWait, JobStatusTag, PageHeader, PriorityTag } from "../components/ui";
import { useDatasets, useMyQueue, useTrainingJobs } from "../hooks";
import { canTrain } from "../roles";
import { ExpediteRequests } from "./Approvals";

function InferenceJobs() {
  const [status, setStatus] = useState<string>("all");
  const qc = useQueryClient();
  const label = useTaskLabel();
  const q = useInfiniteQuery({
    queryKey: ["jobs", status],
    initialPageParam: undefined as string | undefined,
    queryFn: async ({ pageParam }) => (await api.GET("/v1/jobs", { params: { query: {
      limit: 20, cursor: pageParam, status: status === "all" ? undefined : status } } })).data as { items: JobWithQueue[]; next_cursor: string | null },
    getNextPageParam: (last) => last.next_cursor ?? undefined,
    refetchInterval: 5000,
  });
  const queue = useMyQueue();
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
      <Space style={{ marginBottom: 12, width: "100%", justifyContent: "space-between" }} wrap>
        <Segmented value={status} onChange={(v) => setStatus(String(v))} options={[
          { value: "all", label: "全部" }, { value: "queued", label: "排队" }, { value: "running", label: "运行" },
          { value: "succeeded", label: "完成" }, { value: "failed", label: "失败" }, { value: "canceled", label: "取消" }]} />
        <Button icon={<ReloadOutlined />} aria-label="刷新" onClick={() => q.refetch()} />
      </Space>
      {qd && (
        <Alert type="info" showIcon style={{ marginBottom: 12 }} message={
          <Space wrap size="large">
            <span>同时运行 <b>{qd.jobs.filter((j) => j.status === "running").length}</b> / 上限 {qd.limits.max_concurrent_jobs}</span>
            <span>排队 <b>{qd.jobs.filter((j) => j.status === "queued").length}</b> / 上限 {qd.limits.max_queued_jobs}</span>
            <Typography.Text type="secondary">按 优先级 → 租户公平 → 提交时间 调度；急需结果可「申请加急」</Typography.Text>
          </Space>} />
      )}
      <Table rowKey="job_id" dataSource={rows} loading={q.isLoading} pagination={false} scroll={{ x: 900 }} columns={[
        { title: "任务", dataIndex: "job_id", render: (id: string) => <Link to={`/jobs/${id}`}>{id.slice(-14)}</Link> },
        { title: "能力", dataIndex: "task", render: (t: string) => label(t) },
        { title: "优先级", dataIndex: "priority", render: (p: string) => <PriorityTag priority={p} /> },
        { title: "状态", render: (_: unknown, j: JobWithQueue) => <JobStatusTag status={j.status} paused={j.scheduling?.paused_count} pausing={j.scheduling?.pausing} /> },
        { title: "进度 / 排队", width: 240, render: (_: unknown, j: JobWithQueue) => {
          if (j.status === "queued") {
            const p = pos.get(j.job_id);
            return p?.position ? <Tooltip title={blockedText(p.blocked_by)}>第 <b>{p.position}</b> 位{p.eta_s != null ? ` · 约 ${fmtWait(p.eta_s)}` : ""}</Tooltip> : "排队中";
          }
          const pct = j.progress.pages_total ? Math.round(((j.progress.pages_done + j.progress.pages_failed) / j.progress.pages_total) * 100) : 0;
          return <Progress percent={pct} size="small" status={j.status === "failed" ? "exception" : j.status === "running" ? "active" : undefined} />;
        } },
        { title: "结果数", render: (_: unknown, j: JobWithQueue) => j.progress.items_found },
        { title: "提交", dataIndex: "created_at", render: (t: string) => new Date(t).toLocaleString() },
        { title: "", render: (_: unknown, j: JobWithQueue) => ["queued", "running"].includes(j.status) && (
          <Space size={0}>
            {j.priority !== "urgent" && <ExpediteButton kind="job" id={j.job_id} />}
            <Button size="small" type="link" danger onClick={() => cancel(j)}>取消</Button>
          </Space>) },
      ]} />
      {q.hasNextPage && <Button block style={{ marginTop: 12 }} onClick={() => q.fetchNextPage()} loading={q.isFetchingNextPage}>加载更多</Button>}
    </>
  );
}

function TrainingJobs() {
  const list = useTrainingJobs();
  const queue = useMyQueue();
  const label = useTaskLabel();
  const gpu = new Map((queue.data?.training_jobs ?? []).map((t) => [t.training_job_id, t]));
  return (
    <Table rowKey="training_job_id" loading={list.isLoading} dataSource={list.data ?? []} pagination={false} scroll={{ x: 900 }}
      locale={{ emptyText: <Link to="/new?kind=train">还没有训练任务，去新建一个</Link> }} columns={[
        { title: "训练", dataIndex: "training_job_id", render: (id: string) => <Link to={`/trainings/${id}`}>{id.slice(-14)}</Link> },
        { title: "能力", dataIndex: "task_name", render: (t: string) => label(t) },
        { title: "数据集", dataIndex: "dataset_version" },
        { title: "状态", render: (_: unknown, t: TrainingJob) => {
          const g = gpu.get(t.training_job_id);
          return <Space direction="vertical" size={2}><JobStatusTag status={t.status} />
            {g?.waiting_gpu && <Typography.Text type="secondary" style={{ fontSize: 12 }}>等待资源 · 第 {g.waiting_gpu.position} 位</Typography.Text>}</Space>;
        } },
        { title: "自动发布", dataIndex: "auto_release", render: (a: boolean) => (a ? <Tag color="blue">是</Tag> : <Tag>否</Tag>) },
        { title: "提交", dataIndex: "created_at", render: (t: string) => new Date(t).toLocaleString() },
        { title: "", render: (_: unknown, t: TrainingJob) => ["queued", "running"].includes(t.status) && <ExpediteButton kind="training_job" id={t.training_job_id} /> },
      ]} />
  );
}

function DatasetBuilds() {
  const list = useDatasets();
  const label = useTaskLabel();
  return (
    <Table rowKey="dataset_id" loading={list.isLoading} dataSource={list.data ?? []} pagination={false}
      locale={{ emptyText: <Link to="/new?kind=data">还没有数据集，去构建一个</Link> }} columns={[
        { title: "版本", dataIndex: "version", render: (v: string) => <Link to={`/datasets?version=${encodeURIComponent(v)}`}>{v}</Link> },
        { title: "能力", dataIndex: "task_spec", render: (t: string) => label(t) },
        { title: "门禁", dataIndex: "gate_passed", render: (p: boolean, r) => <>{p ? <Tag color="green">通过</Tag> : <Tag color="red">失败</Tag>}{r.soft_warnings > 0 && <Tag color="orange">{r.soft_warnings} 告警</Tag>}</> },
        { title: "train / val / test", render: (_: unknown, r) => `${r.counts.train ?? 0} / ${r.counts.val ?? 0} / ${r.counts.test ?? 0}` },
        { title: "时间", dataIndex: "created_at", render: (t: string) => new Date(t).toLocaleString() },
        { title: "", render: (_: unknown, r) => r.gate_passed && <Link to={`/new?kind=train&task=${encodeURIComponent(r.task_spec.split("@")[0])}&dataset=${encodeURIComponent(r.version)}`}>用它训练</Link> },
      ]} />
  );
}

export default function MyTasks() {
  const { claims } = useAuth();
  const ml = canTrain(claims);
  const nav = useNavigate();
  const [params, setParams] = useSearchParams();
  const tab = params.get("tab") ?? "infer";
  const items = [
    { key: "infer", label: "推理任务", children: <InferenceJobs /> },
    ...(ml ? [{ key: "train", label: "训练任务", children: <TrainingJobs /> },
              { key: "data", label: "数据集", children: <DatasetBuilds /> }] : []),
    { key: "expedite", label: "加急申请", children: <ExpediteRequests /> },
  ];
  return (
    <>
      <PageHeader title="我的任务" subtitle="推理、训练、数据集都在这里；排队中的任务可以申请加急"
        extra={<Button type="primary" icon={<PlusOutlined />} onClick={() => nav(`/new${tab === "train" || tab === "data" ? `?kind=${tab}` : ""}`)}>新建任务</Button>} />
      <Card styles={{ body: { paddingTop: 4 } }}>
        <Tabs activeKey={tab} onChange={(k) => { params.set("tab", k); setParams(params, { replace: true }); }} items={items} />
      </Card>
    </>
  );
}
