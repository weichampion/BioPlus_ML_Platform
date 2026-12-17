// 数据集（SPEC §4.1 /datasets）：版本列表 + 门禁报告 + 样本 / 血缘。
// 构建（Spark build_dataset DAG）与训练（train_to_serve DAG）都从「新建任务」提交（C-23）。
import { Alert, Button, Card, Descriptions, Drawer, Space, Table, Tabs, Tag, Typography } from "antd";
import { useQuery } from "@tanstack/react-query";
import { Link, useSearchParams } from "react-router-dom";
import { api } from "../api/client";
import type { DatasetRow } from "../api/views";
import { useAuth } from "../auth";
import { useTaskLabel } from "../components/UnifiedTasks";
import { RunDatasetList } from "../components/runDatasets";
import { PageHeader } from "../components/ui";
import { useDatasets } from "../hooks";
import { canTrain } from "../roles";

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
  const { claims } = useAuth();
  const ml = canTrain(claims);
  const label = useTaskLabel();
  const [params, setParams] = useSearchParams();
  const open = params.get("version");
  const setOpen = (v: string | null) => { if (v) params.set("version", v); else params.delete("version"); setParams(params, { replace: true }); };
  const list = useDatasets();
  const trainLink = (r: DatasetRow) => `/new?kind=train&task=${encodeURIComponent(r.task_spec.split("@")[0])}&dataset=${encodeURIComponent(r.version)}`;

  const tab = params.get("tab") ?? (open ? "tasks" : "runs");
  return (
    <>
      <PageHeader title="数据集" subtitle="代码运行用的数据集经 Airflow 处理后挂载到运行里；任务数据集每个版本不可变，带门禁报告、样本和血缘"
        extra={ml && tab === "tasks" && <Link to="/new?kind=data"><Button type="primary">构建新版本</Button></Link>} />
      <Tabs activeKey={tab} onChange={(k) => { params.set("tab", k); setParams(params, { replace: true }); }} items={[
        { key: "runs", label: "代码运行数据集", children: <RunDatasetList /> },
        { key: "tasks", label: "任务数据集（Spark 构建）", children: <>
      <Card styles={{ body: { padding: 0 } }}>
        <Table rowKey="dataset_id" loading={list.isLoading} dataSource={list.data ?? []} scroll={{ x: 820 }}
          onRow={(r) => ({ onClick: () => setOpen(r.version), style: { cursor: "pointer" } })} columns={[
            { title: "版本", dataIndex: "version", render: (v: string) => <b>{v}</b> },
            { title: "能力", dataIndex: "task_spec", render: (t: string) => <Space direction="vertical" size={0}>{label(t)}
              <Typography.Text type="secondary" style={{ fontSize: 12 }}>{t}</Typography.Text></Space> },
            { title: "门禁", dataIndex: "gate_passed", render: (p: boolean, r: DatasetRow) => <>{p ? <Tag color="green">通过</Tag> : <Tag color="red">失败</Tag>}{r.soft_warnings > 0 && <Tag color="orange">{r.soft_warnings} 告警</Tag>}</> },
            { title: "train / val / test", render: (_: unknown, r: DatasetRow) => `${r.counts.train ?? 0} / ${r.counts.val ?? 0} / ${r.counts.test ?? 0}` },
            { title: "切分", dataIndex: "split_version" },
            { title: "时间", dataIndex: "created_at", render: (t: string) => new Date(t).toLocaleString() },
            { title: "", render: (_: unknown, r: DatasetRow) => ml && r.gate_passed
              && <Link to={trainLink(r)} onClick={(e) => e.stopPropagation()}>用它训练</Link> },
          ]} />
      </Card>
        </> },
      ]} />
      {open && <DatasetDrawer version={open} onClose={() => setOpen(null)} />}
    </>
  );
}
