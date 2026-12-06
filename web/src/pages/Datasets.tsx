// 数据集与训练（SPEC §4.1 /datasets、/experiments 的最小版）：
// 版本列表 + 门禁报告 + 样本/血缘；触发 Spark 构建（build_dataset DAG）与训练（train_to_serve DAG）
import { useState } from "react";
import { Alert, Button, Card, Descriptions, Drawer, Form, Input, Modal, Select, Space, Switch, Table, Tag, message } from "antd";
import { useQuery, useQueryClient } from "@tanstack/react-query";
import { api } from "../api/client";
import { describeError } from "../api/errors";
import { hasRole, useAuth } from "../auth";
import { useTasks } from "../hooks";
import { ExpediteButton } from "../components/Expedite";

interface DatasetRow { dataset_id: string; version: string; task_type: string; task_spec: string; iceberg_snapshot: number;
  split_version: string; manifest_sha256: string; counts: Record<string, number>; gate_passed: boolean;
  soft_warnings: number; created_at: string; gate_report?: any }
interface TrainingJob { training_job_id: string; task_name: string; dataset_version: string; status: string;
  priority: string; orchestrator_ref: string | null; created_at: string; requested_by: string }

const TJ_COLOR: Record<string, string> = { queued: "default", running: "processing", succeeded: "success", failed: "error" };

function DatasetDrawer({ version, onClose }: { version: string; onClose: () => void }) {
  const d = useQuery({ queryKey: ["dataset", version], queryFn: async () =>
    (await api.GET("/v1/datasets/{version}", { params: { path: { version } } })).data as DatasetRow });
  const items = useQuery({ queryKey: ["dataset-items", version], queryFn: async () =>
    ((await api.GET("/v1/datasets/{version}/items", { params: { path: { version }, query: { limit: 50 } } })).data as { items: any[] }).items });
  const lineage = useQuery({ queryKey: ["dataset-lineage", version], queryFn: async () =>
    (await api.GET("/v1/datasets/{version}/lineage", { params: { path: { version } } })).data as { releases: any[]; training_jobs: any[] } });
  const g = d.data?.gate_report;
  return (
    <Drawer open width={820} title={`数据集 ${version}`} onClose={onClose}>
      {d.data && (
        <Space direction="vertical" style={{ width: "100%" }} size="large">
          <Descriptions bordered size="small" column={2}>
            <Descriptions.Item label="任务">{d.data.task_spec}</Descriptions.Item>
            <Descriptions.Item label="快照">{d.data.iceberg_snapshot}</Descriptions.Item>
            <Descriptions.Item label="切分版本">{d.data.split_version}</Descriptions.Item>
            <Descriptions.Item label="门禁">{d.data.gate_passed ? <Tag color="green">通过</Tag> : <Tag color="red">失败</Tag>}</Descriptions.Item>
            <Descriptions.Item label="manifest" span={2}><code>{d.data.manifest_sha256}</code></Descriptions.Item>
            <Descriptions.Item label="计数" span={2}>{Object.entries(d.data.counts).map(([k, v]) => <Tag key={k}>{k}: {v}</Tag>)}</Descriptions.Item>
          </Descriptions>
          {g?.soft_warnings?.length > 0 && <Alert type="warning" message="软门禁告警"
            description={g.soft_warnings.map((w: any) => `${w.rule}: ${typeof w.detail === "string" ? w.detail : JSON.stringify(w.detail)}`).join("；")} />}
          <Card size="small" title="门禁统计"><pre style={{ fontSize: 11, maxHeight: 200, overflow: "auto" }}>{JSON.stringify(g?.stats, null, 2)}</pre></Card>
          <Card size="small" title="样本（前 50）">
            <Table size="small" rowKey="item_id" dataSource={items.data ?? []} pagination={false} columns={[
              { title: "item", dataIndex: "item_id" }, { title: "split", dataIndex: "split" },
              { title: "分组", dataIndex: "group_key" }, { title: "标签", render: (_: unknown, r: any) => r.meta?.label_key },
              { title: "来源", dataIndex: "source_uri", ellipsis: true },
            ]} />
          </Card>
          <Card size="small" title="血缘（使用该版本的训练 / 发布）">
            {(lineage.data?.releases ?? []).map((r) => <Tag key={r.release_id}>{r.release_id} · {r.semantic_version} · {r.state}</Tag>)}
            {(lineage.data?.training_jobs ?? []).map((t) => <Tag key={t.training_job_id} color="blue">{t.training_job_id} · {t.status}</Tag>)}
          </Card>
        </Space>
      )}
    </Drawer>
  );
}

export default function Datasets() {
  const qc = useQueryClient();
  const { claims } = useAuth();
  const canBuild = hasRole(claims, "ml-engineer", "admin");
  const tasks = useTasks();
  const [open, setOpen] = useState<string | null>(null);
  const [buildOpen, setBuildOpen] = useState(false);
  const [trainFor, setTrainFor] = useState<DatasetRow | null>(null);
  const list = useQuery({ queryKey: ["datasets"], refetchInterval: 10_000,
    queryFn: async () => ((await api.GET("/v1/datasets")).data as { items: DatasetRow[] }).items });
  const jobs = useQuery({ queryKey: ["training-jobs"], refetchInterval: 10_000,
    queryFn: async () => ((await api.GET("/v1/training-jobs")).data as { items: TrainingJob[] }).items });

  async function submitBuild(v: { task: string; version: string; sources: string; split_version: string; train_after: boolean; config_uri?: string }) {
    try {
      await api.POST("/v1/datasets", { body: v });
      message.success("已触发 Spark 构建（build_dataset）");
      setBuildOpen(false);
    } catch (e) { message.error(describeError(e)); }
  }
  async function submitTrain(v: { config_uri: string; semantic_version?: string; priority: string }) {
    if (!trainFor) return;
    const task = (tasks.data ?? []).find((t) => t.task_type === trainFor.task_type)?.name ?? trainFor.task_spec.split("@")[0];
    try {
      const r = (await api.POST("/v1/training-jobs", { body: { task, dataset_version: trainFor.version, auto_release: true, git_sha: "HEAD", ...v } })).data as any;
      message.success(r.orchestrator?.triggered ? `已触发训练 ${r.training_job_id}` : `已排队（编排未就绪：${r.orchestrator?.error ?? "未配置"}）`);
      setTrainFor(null);
      qc.invalidateQueries({ queryKey: ["training-jobs"] });
    } catch (e) { message.error(describeError(e)); }
  }

  return (
    <Space direction="vertical" style={{ width: "100%" }} size="large">
      <Card title="数据集版本" extra={canBuild && <Button type="primary" onClick={() => setBuildOpen(true)}>构建新版本</Button>}>
        <Table rowKey="dataset_id" loading={list.isLoading} dataSource={list.data ?? []} size="small"
          onRow={(r) => ({ onClick: () => setOpen(r.version), style: { cursor: "pointer" } })} columns={[
            { title: "版本", dataIndex: "version" }, { title: "任务", dataIndex: "task_spec" },
            { title: "门禁", dataIndex: "gate_passed", render: (p: boolean, r: DatasetRow) => <>{p ? <Tag color="green">通过</Tag> : <Tag color="red">失败</Tag>}{r.soft_warnings > 0 && <Tag color="orange">{r.soft_warnings} 告警</Tag>}</> },
            { title: "train / val / test", render: (_: unknown, r: DatasetRow) => `${r.counts.train ?? 0} / ${r.counts.val ?? 0} / ${r.counts.test ?? 0}` },
            { title: "快照", dataIndex: "iceberg_snapshot" },
            { title: "时间", dataIndex: "created_at", render: (t: string) => new Date(t).toLocaleString() },
            { title: "", render: (_: unknown, r: DatasetRow) => canBuild && <a onClick={(e) => { e.stopPropagation(); setTrainFor(r); }}>训练</a> },
          ]} />
      </Card>
      <Card title="训练任务">
        <Table rowKey="training_job_id" loading={jobs.isLoading} dataSource={jobs.data ?? []} size="small" columns={[
          { title: "任务", dataIndex: "training_job_id" }, { title: "TaskSpec", dataIndex: "task_name" },
          { title: "数据集", dataIndex: "dataset_version" },
          { title: "状态", dataIndex: "status", render: (s: string) => <Tag color={TJ_COLOR[s]}>{s}</Tag> },
          { title: "编排", dataIndex: "orchestrator_ref" }, { title: "优先级", dataIndex: "priority" },
          { title: "提交", dataIndex: "created_at", render: (t: string) => new Date(t).toLocaleString() },
          { title: "", render: (_: unknown, t: TrainingJob) => canBuild && ["queued", "running"].includes(t.status)
            && <ExpediteButton kind="training_job" id={t.training_job_id} /> },
        ]} />
      </Card>
      {open && <DatasetDrawer version={open} onClose={() => setOpen(null)} />}
      <Modal open={buildOpen} title="构建数据集（Spark）" footer={null} onCancel={() => setBuildOpen(false)} destroyOnClose>
        <Form layout="vertical" onFinish={submitBuild} initialValues={{ split_version: "v1", train_after: false }}>
          <Form.Item name="task" label="TaskSpec" rules={[{ required: true }]}><Select options={(tasks.data ?? []).map((t) => ({ value: t.name }))} /></Form.Item>
          <Form.Item name="version" label="版本（不可复用）" rules={[{ required: true }]}><Input placeholder="ocsr-v1.4" /></Form.Item>
          <Form.Item name="sources" label="源清单 JSONL" rules={[{ required: true }]}><Input placeholder="s3://bronze/manifests/ocsr.jsonl" /></Form.Item>
          <Form.Item name="split_version" label="切分版本"><Input /></Form.Item>
          <Form.Item name="train_after" label="构建后自动训练" valuePropName="checked"><Switch /></Form.Item>
          <Form.Item name="config_uri" label="训练配置（自动训练时）"><Input placeholder="s3://configs/ocsr/swinb_384.yaml" /></Form.Item>
          <Button type="primary" htmlType="submit" block>提交</Button>
        </Form>
      </Modal>
      <Modal open={!!trainFor} title={`在 ${trainFor?.version} 上训练`} footer={null} onCancel={() => setTrainFor(null)} destroyOnClose>
        <Form layout="vertical" onFinish={submitTrain} initialValues={{ priority: "training-full" }}>
          <Form.Item name="config_uri" label="训练配置" rules={[{ required: true }]}><Input placeholder="s3://configs/path/linear.yaml" /></Form.Item>
          <Form.Item name="semantic_version" label="语义版本（缺省：stable patch + 1）"><Input placeholder="1.8.0" /></Form.Item>
          <Form.Item name="priority" label="优先级"><Select options={["training-full", "training-hpo", "batch"].map((v) => ({ value: v }))} /></Form.Item>
          <Button type="primary" htmlType="submit" block>提交训练</Button>
        </Form>
      </Modal>
    </Space>
  );
}
