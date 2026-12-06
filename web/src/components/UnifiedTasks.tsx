// 推理 / 训练 / 数据集放在一张表里（C-23）：统一的状态、优先级、排队位置
import type { ReactNode } from "react";
import { Space, Table, Tag, Typography } from "antd";
import { useQuery } from "@tanstack/react-query";
import { Link } from "react-router-dom";
import { api } from "../api/client";
import type { JobWithQueue } from "../api/views";
import { useAuth } from "../auth";
import { useDatasets, useMyQueue, useTasks, useTrainingJobs } from "../hooks";
import { canTrain, taskTypeLabel } from "../roles";
import { ExpediteButton } from "./Expedite";
import { fmtWait, JobStatusTag, PriorityTag } from "./ui";

export type TaskKind = "infer" | "train" | "data";
export const KIND: Record<TaskKind, { label: string; color: string }> = {
  infer: { label: "推理", color: "blue" }, train: { label: "训练", color: "green" }, data: { label: "数据集", color: "orange" },
};

export interface UnifiedRow {
  key: string; kind: TaskKind; title: ReactNode; task: string; status: ReactNode; detail: ReactNode;
  priority: ReactNode; created_at: string; action: ReactNode;
}

export function useTaskLabel() {
  const tasks = useTasks();
  return (name: string) => {
    const t = tasks.data?.find((x) => x.name === name || name.startsWith(`${x.name}@`));
    return t ? taskTypeLabel(t.task_type) : name;
  };
}

export function useUnifiedRows(limit = 8) {
  const { claims } = useAuth();
  const ml = canTrain(claims);
  const queue = useMyQueue();
  const jobs = useQuery({ queryKey: ["jobs", "recent", limit], refetchInterval: 5000,
    queryFn: async () => ((await api.GET("/v1/jobs", { params: { query: { limit } } })).data as { items: JobWithQueue[] }).items });
  const trainings = useTrainingJobs(ml);
  const datasets = useDatasets(ml);
  const qpos = new Map((queue.data?.jobs ?? []).map((j) => [j.job_id, j.queue]));
  const tgpu = new Map((queue.data?.training_jobs ?? []).map((t) => [t.training_job_id, t]));

  const rows: UnifiedRow[] = [];
  for (const j of jobs.data ?? []) {
    const q = qpos.get(j.job_id);
    const p = j.progress;
    rows.push({
      key: `j-${j.job_id}`, kind: "infer", task: j.task, created_at: j.created_at,
      title: <Link to={`/jobs/${j.job_id}`}>{j.job_id.slice(-12)}</Link>,
      status: <JobStatusTag status={j.status} paused={j.scheduling?.paused_count} pausing={j.scheduling?.pausing} />,
      detail: j.status === "queued" && q?.position
        ? <span>第 {q.position} 位{q.eta_s != null ? ` · 约 ${fmtWait(q.eta_s)}` : ""}</span>
        : j.status === "running" ? <span>第 {p.pages_done} / {p.pages_total ?? "?"} 页</span>
        : j.status === "succeeded" ? <span>{p.items_found} 个结果</span> : null,
      priority: <PriorityTag priority={j.priority} />,
      action: ["queued", "running"].includes(j.status) && j.priority !== "urgent"
        ? <ExpediteButton kind="job" id={j.job_id} /> : <Link to={`/jobs/${j.job_id}`}>查看</Link>,
    });
  }
  for (const t of trainings.data ?? []) {
    const g = tgpu.get(t.training_job_id);
    rows.push({
      key: `t-${t.training_job_id}`, kind: "train", task: t.task_name, created_at: t.created_at,
      title: <Link to={`/trainings/${t.training_job_id}`}>{t.training_job_id.slice(-12)}</Link>,
      status: <JobStatusTag status={t.status} />,
      detail: g?.waiting_gpu ? <span>等待资源 · 第 {g.waiting_gpu.position} 位</span>
        : g?.holding_gpu ? <span>训练中</span> : <span>数据集 {t.dataset_version}</span>,
      priority: <Tag style={{ marginInlineEnd: 0 }}>{t.priority === "training-hpo" ? "调参" : t.priority === "batch" ? "批量" : "标准"}</Tag>,
      action: ["queued", "running"].includes(t.status)
        ? <ExpediteButton kind="training_job" id={t.training_job_id} /> : <Link to={`/trainings/${t.training_job_id}`}>查看</Link>,
    });
  }
  for (const d of datasets.data ?? []) {
    rows.push({
      key: `d-${d.dataset_id}`, kind: "data", task: d.task_spec, created_at: d.created_at,
      title: <Link to={`/datasets?version=${encodeURIComponent(d.version)}`}>{d.version}</Link>,
      status: d.gate_passed ? <Tag color="success">门禁通过</Tag> : <Tag color="error">门禁失败</Tag>,
      detail: <span>{(d.counts.train ?? 0) + (d.counts.val ?? 0) + (d.counts.test ?? 0)} 条</span>,
      priority: <Typography.Text type="secondary">—</Typography.Text>,
      action: d.gate_passed
        ? <Link to={`/new?kind=train&task=${encodeURIComponent(d.task_spec.split("@")[0])}&dataset=${encodeURIComponent(d.version)}`}>用它训练</Link>
        : null,
    });
  }
  rows.sort((a, b) => b.created_at.localeCompare(a.created_at));
  return { rows: rows.slice(0, limit), loading: jobs.isLoading || queue.isLoading, queue: queue.data, ml };
}

export function UnifiedTaskTable({ rows, loading }: { rows: UnifiedRow[]; loading?: boolean }) {
  const label = useTaskLabel();
  return (
    <Table rowKey="key" size="middle" loading={loading} dataSource={rows} pagination={false} scroll={{ x: 720 }}
      locale={{ emptyText: "还没有任务，点左上角「新建任务」开始" }} columns={[
        { title: "类型", dataIndex: "kind", width: 80, render: (k: TaskKind) => <Tag color={KIND[k].color}>{KIND[k].label}</Tag> },
        { title: "任务", dataIndex: "title" },
        { title: "能力", dataIndex: "task", render: (t: string) => <Space direction="vertical" size={0}>
          <span>{label(t)}</span><Typography.Text type="secondary" style={{ fontSize: 12 }}>{t.split("@")[0]}</Typography.Text></Space> },
        { title: "状态", render: (_: unknown, r: UnifiedRow) => <Space direction="vertical" size={2}>{r.status}
          {r.detail && <Typography.Text type="secondary" style={{ fontSize: 12 }}>{r.detail}</Typography.Text>}</Space> },
        { title: "优先级", dataIndex: "priority", width: 90 },
        { title: "提交", dataIndex: "created_at", width: 170, render: (t: string) => new Date(t).toLocaleString() },
        { title: "", dataIndex: "action", width: 110 },
      ]} />
  );
}
