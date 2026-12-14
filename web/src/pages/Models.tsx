// 模型库（SPEC §4.1 /models；C-23）：按能力看模型版本、训练指标、当前灰度；在线试用；发起训练 / 推理。
// 灰度权重 / 转正 / 回滚复用发布抽屉（FR-WEB-04/06：二次确认 + 审计）。
import { useState } from "react";
import { Alert, Button, Card, Col, Empty, List, Progress, Row, Space, Spin, Steps, Table, Tabs, Tag, Typography, Upload } from "antd";
import { InboxOutlined } from "@ant-design/icons";
import { useQuery } from "@tanstack/react-query";
import { Link, useSearchParams } from "react-router-dom";
import { api, idempotencyKey, rawFetch } from "../api/client";
import { isServing, type InferResponse, type ModelVersion, type ModelVersions } from "../api/views";
import { useAuth } from "../auth";
import { ErrorBanner } from "../components/QuotaBanner";
import { ResultList } from "../components/Results";
import { TrainedModels } from "../components/trained";
import { PageHeader } from "../components/ui";
import { useModels, useTasks } from "../hooks";
import { canTrain, taskTypeLabel } from "../roles";
import { ReleaseDrawer, STATE_COLOR } from "./Releases";
import { fmtMetric } from "./TrainingDetail";

const STATE_LABEL: Record<string, string> = {
  CANARY: "灰度中", SUCCEEDED: "已发布", ROLLED_BACK: "已回滚", GATE_FAILED: "门禁未通过", FAILED: "失败", REJECTED: "已拒绝",
};

function TryIt({ task, renderer }: { task: string; renderer: string }) {
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<unknown>(null);
  const [res, setRes] = useState<InferResponse | null>(null);
  async function run(file: File) {
    setBusy(true); setError(null);
    try {
      const form = new FormData();
      form.append("image", file);
      const r = await rawFetch(`/v1/tasks/${task}/infer`, { method: "POST", body: form, headers: { "Idempotency-Key": idempotencyKey() } });
      setRes((await r.json()) as InferResponse);
    } catch (e) { setError(e); } finally { setBusy(false); }
  }
  return (
    <Card title="在线试用">
      <ErrorBanner error={error} />
      <Upload.Dragger accept="image/*" showUploadList={false} disabled={busy} beforeUpload={(f) => { run(f); return false; }}>
        <p className="ant-upload-drag-icon"><InboxOutlined /></p>
        <p>拖入一张图片</p>
        <p style={{ color: "#5b6472", fontSize: 12 }}>使用线上版本，不进入任务列表</p>
      </Upload.Dragger>
      {busy && <div style={{ textAlign: "center", marginTop: 12 }}><Spin /></div>}
      {res && <div style={{ marginTop: 12 }}>
        <Typography.Text type="secondary" style={{ fontSize: 12 }}>{res.model.version} · {res.timings_ms.total} ms</Typography.Text>
        <ResultList renderer={renderer} results={res.results} />
      </div>}
    </Card>
  );
}

/** 平台能力的版本 | 正式运行产出的模型 */
export default function Models() {
  const { claims } = useAuth();
  const [params, setParams] = useSearchParams();
  if (!canTrain(claims)) return <TaskModels />;
  const tab = params.get("tab") === "trained" ? "trained" : "tasks";
  return (
    <>
      <Tabs activeKey={tab} onChange={(k) => setParams(k === "trained" ? { tab: k } : {})} items={[{ key: "tasks", label: "平台能力" }, { key: "trained", label: "训练产出的模型" }]} />
      {tab === "tasks" ? <TaskModels /> : <><PageHeader title="训练产出的模型" subtitle="正式运行成功后保存的模型文件，可以直接用来推理" /><Card><TrainedModels /></Card></>}
    </>
  );
}

function TaskModels() {
  const { claims } = useAuth();
  const ml = canTrain(claims);
  const [params, setParams] = useSearchParams();
  const tasks = useTasks();
  const models = useModels();
  const task = params.get("task") ?? tasks.data?.[0]?.name;
  const [open, setOpen] = useState<string | null>(params.get("release"));
  const spec = tasks.data?.find((t) => t.name === task);
  const route = models.data?.find((m) => m.task === task);
  const v = useQuery({ enabled: !!task, queryKey: ["model-versions", task], refetchInterval: 10_000,
    queryFn: async () => (await api.GET("/v1/models/{task}/versions", { params: { path: { task: task! } } })).data as ModelVersions });
  const versions = v.data?.versions ?? [];
  const primary = v.data?.primary_metric;
  const canary = versions.find((x) => x.route === "canary" || x.state === "CANARY");
  const steps: number[] = spec?.spec?.release?.steps ?? [5, 25, 100];

  return (
    <>
      <PageHeader title={spec ? taskTypeLabel(spec.task_type) : "模型库"} subtitle={task ? `${task}${spec ? ` · 能力定义 v${spec.version}` : ""}` : undefined}
        extra={task && <>
          {ml && <Link to={`/new?kind=train&task=${task}`}><Button>训练新版本</Button></Link>}
          <Link to={`/new?kind=infer&task=${task}`}><Button type="primary" disabled={!isServing(route)}>用线上模型推理</Button></Link>
        </>} />
      <Row gutter={[16, 16]}>
        <Col xs={24} lg={5}>
          <Card title="能力" styles={{ body: { padding: 8 } }} loading={tasks.isLoading}>
            <List dataSource={tasks.data ?? []} renderItem={(t) => {
              const m = models.data?.find((x) => x.task === t.name);
              const on = t.name === task;
              return (
                <List.Item style={{ padding: "10px 12px", borderRadius: 8, cursor: "pointer", background: on ? "#eef2ff" : undefined, borderBlockEnd: 0 }}
                  onClick={() => { params.set("task", t.name); params.delete("release"); setParams(params); }}>
                  <Space direction="vertical" size={0}>
                    <Typography.Text strong={on}>{taskTypeLabel(t.task_type)}</Typography.Text>
                    <Typography.Text type="secondary" style={{ fontSize: 12 }}>
                      {m?.canary ? `灰度 ${m.canary.semantic_version}` : m?.stable ? `线上 ${m.stable.semantic_version}` : m?.external ? `外部引擎 ${m.external}` : "未上线"} · {t.name}
                    </Typography.Text>
                  </Space>
                </List.Item>
              );
            }} />
          </Card>
        </Col>

        <Col xs={24} lg={19}>
          <Space direction="vertical" size={16} style={{ width: "100%" }}>
            {canary ? (
              <Card title={<Space>发布中：{canary.semantic_version}<Tag color="orange">灰度 {route?.canary_weight ?? canary.canary_weight}%</Tag></Space>}
                extra={<Button type="primary" onClick={() => setOpen(canary.release_id)}>调整灰度 / 转正 / 回滚</Button>}>
                <Steps size="small" current={steps.findIndex((s) => s >= (route?.canary_weight ?? canary.canary_weight)) + 1}
                  items={[{ title: "门禁" }, ...steps.map((s) => ({ title: s === 100 ? "全量" : `灰度 ${s}%` }))]} />
                <Row gutter={16} style={{ marginTop: 16 }}>
                  <Col xs={24} md={12}>
                    <Typography.Text type="secondary">{primary}（灰度 / 线上）</Typography.Text>
                    <div style={{ fontSize: 20, fontWeight: 600 }}>{fmtMetric(canary.metrics?.[primary ?? ""])} / {fmtMetric(versions.find((x) => x.route === "stable")?.metrics?.[primary ?? ""])}</div>
                  </Col>
                  <Col xs={24} md={12}>
                    <Typography.Text type="secondary">流量</Typography.Text>
                    <Progress percent={route?.canary_weight ?? canary.canary_weight} strokeColor="#b45309" />
                  </Col>
                </Row>
              </Card>
            ) : route?.stable ? (
              <Alert type="success" showIcon message={`线上版本 ${route.stable.semantic_version}`} description="当前没有进行中的灰度发布。训练新版本并开启自动发布后，会先经过门禁再逐步放量。" />
            ) : route?.external ? (
              <Alert type="success" showIcon message={`由外部引擎 ${route.external} 提供服务`} description="可以直接试用和推理。平台训练并发布自己的版本后，会自动改用自研版本。" />
            ) : task && <Alert type="info" showIcon message="这个能力还没有上线的模型" description={ml ? "先构建数据集并训练一个版本，通过门禁后会自动灰度发布。" : "等 ML 工程师训练并发布后即可使用。"} />}

            <Row gutter={[16, 16]}>
              <Col xs={24} xl={16}>
                <Card title="版本" styles={{ body: { padding: 0 } }}>
                  <Table<ModelVersion> rowKey="release_id" loading={v.isLoading} dataSource={versions} pagination={false} scroll={{ x: 760 }}
                    locale={{ emptyText: <Empty description="还没有发布过版本" /> }}
                    onRow={(r) => ({ onClick: () => setOpen(r.release_id), style: { cursor: "pointer" } })} columns={[
                      { title: "版本", dataIndex: "semantic_version", render: (s: string, r) => <Space><b>{s}</b>
                        {r.route === "stable" && <Tag color="green">线上</Tag>}{r.route === "canary" && <Tag color="orange">灰度</Tag>}</Space> },
                      { title: "状态", dataIndex: "state", render: (s: string) => <Tag color={STATE_COLOR[s]}>{STATE_LABEL[s] ?? s}</Tag> },
                      { title: primary ?? "主指标", render: (_: unknown, r) => fmtMetric(r.metrics?.[primary ?? ""]) },
                      { title: "数据集", dataIndex: "dataset_version" },
                      { title: "训练", dataIndex: "training_job_id", render: (t: string | null) => t
                        ? <Link to={`/trainings/${t}`} onClick={(e) => e.stopPropagation()}>{t.slice(-10)}</Link> : "—" },
                      { title: "时间", dataIndex: "created_at", render: (t: string) => new Date(t).toLocaleString() },
                    ]} />
                </Card>
                {!!v.data?.gates.length && <Typography.Paragraph type="secondary" style={{ marginTop: 8 }}>
                  门禁：{v.data.gates.join("；")} · SLO：P99 ≤ {v.data.slo.p99Ms} ms</Typography.Paragraph>}
              </Col>
              <Col xs={24} xl={8}>
                {task && spec && isServing(route) ? <TryIt key={task} task={task} renderer={spec.ui.renderer} />
                  : <Card title="在线试用"><Typography.Text type="secondary">模型上线后可在这里试用</Typography.Text></Card>}
              </Col>
            </Row>
          </Space>
        </Col>
      </Row>
      {open && <ReleaseDrawer id={open} onClose={() => { setOpen(null); params.delete("release"); setParams(params, { replace: true }); }} />}
    </>
  );
}
