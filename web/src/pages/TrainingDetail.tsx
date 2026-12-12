// 训练任务详情（C-23）：进度、指标对门禁（与线上版本对比）、复现信息、产生的发布。
// 不展示 GPU 编号：等卡时只显示「等待资源 · 第几位」。
import { Alert, Button, Card, Col, Descriptions, Empty, Row, Space, Spin, Steps, Table, Tag, Typography } from "antd";
import { useQuery } from "@tanstack/react-query";
import { Link, useParams } from "react-router-dom";
import { api } from "../api/client";
import type { ModelVersions, TrainingJob } from "../api/views";
import { ExpediteButton } from "../components/Expedite";
import { ErrorBanner } from "../components/QuotaBanner";
import { TrainingProgressCard } from "../components/TrainingProgress";
import { JobStatusTag, PageHeader } from "../components/ui";
import { useMyQueue, useTask } from "../hooks";
import { taskTypeLabel } from "../roles";

const MLFLOW = import.meta.env.VITE_MLFLOW_URL as string | undefined;
const OPS: Record<string, (a: number, b: number) => boolean> = {
  ">=": (a, b) => a >= b, "<=": (a, b) => a <= b, ">": (a, b) => a > b, "<": (a, b) => a < b, "==": (a, b) => a === b,
};

export function parseGate(expr: string): { metric: string; op: string; value: number } | null {
  const m = expr.match(/^\s*([\w.]+)\s*(>=|<=|==|>|<)\s*(-?[\d.]+)\s*$/);
  return m ? { metric: m[1], op: m[2], value: Number(m[3]) } : null;
}

export const fmtMetric = (v: number | null | undefined) => (v == null ? "—" : Math.abs(v) >= 100 ? v.toFixed(0) : v.toFixed(3));

export default function TrainingDetail() {
  const { id = "" } = useParams();
  const q = useQuery({ queryKey: ["training-job", id], refetchInterval: 5000,
    queryFn: async () => (await api.GET("/v1/training-jobs/{tj_id}", { params: { path: { tj_id: id } } })).data as TrainingJob });
  const tj = q.data;
  const task = useTask(tj?.task_name);
  const queue = useMyQueue();
  const versions = useQuery({ enabled: !!tj, queryKey: ["model-versions", tj?.task_name],
    queryFn: async () => (await api.GET("/v1/models/{task}/versions", { params: { path: { task: tj!.task_name } } })).data as ModelVersions });
  if (!tj) return q.error ? <ErrorBanner error={q.error} /> : <Spin />;

  const run = tj.runs?.[tj.runs.length - 1];
  const metrics = run?.metrics ?? {};
  const stable = versions.data?.versions.find((v) => v.route === "stable");
  const gates = (task.data?.spec?.metrics?.gates as string[] | undefined) ?? versions.data?.gates ?? [];
  const waiting = queue.data?.training_jobs.find((t) => t.training_job_id === tj.training_job_id)?.waiting_gpu;
  const released = tj.releases ?? [];
  const template = task.data?.spec?.training?.templates?.find((t: { id: string }) => t.id === tj.template);
  const active = ["queued", "running"].includes(tj.status);

  const step = tj.status === "queued" ? 1 : tj.status === "running" ? 2 : released.length ? 4 : run ? 3 : 2;
  const gateRows = gates.map((g) => {
    const p = parseGate(g);
    const v = p ? metrics[p.metric] : undefined;
    return { key: g, metric: p?.metric ?? g, op: p ? `${p.op} ${p.value}` : g, value: v, baseline: p ? stable?.metrics?.[p.metric] : undefined,
      passed: p && v != null ? OPS[p.op](v, p.value) : null };
  });
  const extra = Object.entries(metrics).filter(([k]) => !gateRows.some((g) => g.metric === k));

  return (
    <>
      <PageHeader
        title={<Space wrap>{task.data ? taskTypeLabel(task.data.task_type) : tj.task_name} · 训练 <JobStatusTag status={tj.status} /></Space>}
        subtitle={`${tj.training_job_id} · 数据集 ${tj.dataset_version} · ${template ? `模板「${template.label}」` : "自定义配置"} · 提交于 ${new Date(tj.created_at).toLocaleString()}`}
        extra={<>
          {active && <ExpediteButton kind="training_job" id={tj.training_job_id} type="default" size="middle" />}
          <Link to={`/models?task=${tj.task_name}`}><Button type={released.length ? "primary" : "default"}>{released.length ? "去模型库看发布" : "模型库"}</Button></Link>
        </>} />

      <Card style={{ marginBottom: 16 }}>
        <Steps current={step} status={tj.status === "failed" ? "error" : undefined} items={[
          { title: "已提交", description: new Date(tj.created_at).toLocaleTimeString() },
          { title: "等待资源", description: waiting ? `第 ${waiting.position} 位` : undefined },
          { title: "训练中" },
          { title: "评估与门禁" },
          { title: tj.auto_release ? "灰度发布" : "完成", description: released[0] ? `${released[0].semantic_version} · ${released[0].state}` : undefined },
        ]} />
        {tj.status === "failed" && <Alert style={{ marginTop: 16 }} type="error" showIcon message="训练失败" description="查看编排日志（Airflow）或 MLflow 中的运行记录定位原因。" />}
      </Card>

      {run?.progress && <TrainingProgressCard progress={run.progress} status={run.status} />}

      <Row gutter={[16, 16]}>
        <Col xs={24} xl={16}>
          <Card title="指标对门禁" extra={stable && <Typography.Text type="secondary">对比线上 {stable.semantic_version}</Typography.Text>}>
            {!run?.metrics ? <Empty description={active ? "训练完成后出现评估指标" : "没有评估记录"} /> : (
              <Table size="middle" pagination={false} rowKey="key" dataSource={[
                ...gateRows,
                ...extra.map(([k, v]) => ({ key: k, metric: k, op: "—", value: v, baseline: stable?.metrics?.[k], passed: null as boolean | null })),
              ]} columns={[
                { title: "指标", dataIndex: "metric" },
                { title: "本次", dataIndex: "value", render: (v: number | undefined) => <b>{fmtMetric(v)}</b> },
                { title: `线上${stable ? ` ${stable.semantic_version}` : ""}`, dataIndex: "baseline", render: (v: number | undefined) => fmtMetric(v) },
                { title: "门禁", dataIndex: "op" },
                { title: "结果", dataIndex: "passed", render: (p: boolean | null, r) => p == null
                  ? (r.op === "—" ? null : <Tag>{r.value == null ? "待测（发布时）" : "—"}</Tag>)
                  : <Tag color={p ? "green" : "red"}>{p ? "通过" : "未通过"}</Tag> },
              ]} />
            )}
            {run && <Typography.Paragraph type="secondary" style={{ marginTop: 12, marginBottom: 0 }}>
              延迟类门禁（如 p99_ms）在发布时导出模型后实测，结果见模型库中的门禁报告。</Typography.Paragraph>}
          </Card>
        </Col>
        <Col xs={24} xl={8}>
          <Card title="复现信息" style={{ marginBottom: 16 }}>
            <Descriptions size="small" column={1} items={[
              { key: "ds", label: "数据集", children: tj.dataset_version },
              { key: "cfg", label: "训练配置", children: <Typography.Text code copyable style={{ fontSize: 12 }}>{tj.config_uri}</Typography.Text> },
              ...(run ? [{ key: "ml", label: "实验记录", children: MLFLOW
                ? <a href={`${MLFLOW.replace(/\/$/, "")}/#/runs/${run.mlflow_run_id}`} target="_blank" rel="noreferrer">MLflow {run.mlflow_run_id.slice(0, 10)}</a>
                : <Typography.Text code>{run.mlflow_run_id}</Typography.Text> }] : []),
              ...Object.entries(run?.repro_manifest ?? {}).filter(([, v]) => v == null || typeof v !== "object").slice(0, 8)
                .map(([k, v]) => ({ key: k, label: k, children: String(v) })),
            ]} />
            <Link to={`/new?kind=train&task=${tj.task_name}&dataset=${encodeURIComponent(tj.dataset_version)}`}>用相同数据集再训练</Link>
          </Card>
          <Card title="产生的发布">
            {released.length === 0 ? <Typography.Text type="secondary">{tj.auto_release ? "通过门禁后自动发起灰度发布" : "未开启自动发布"}</Typography.Text> : (
              <Space direction="vertical" style={{ width: "100%" }}>
                {released.map((r) => <Space key={r.release_id} style={{ justifyContent: "space-between", width: "100%" }}>
                  <Link to={`/models?task=${tj.task_name}&release=${r.release_id}`}>{r.semantic_version}</Link>
                  <Tag>{r.state}{r.state === "CANARY" ? ` · ${r.canary_weight}%` : ""}</Tag></Space>)}
              </Space>
            )}
          </Card>
        </Col>
      </Row>
    </>
  );
}
