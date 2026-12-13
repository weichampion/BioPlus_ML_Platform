// 新建任务（C-23）：推理 / 训练 / 构建数据集 三选一 → 选能力（来自 TaskSpec）→ 配置 → 提交。
// 推理：单图同步返回（FR-WEB-01：3 次点击内看到结果），PDF 预签名直传 + 异步任务（FR-PROD-01）。
// 训练：选数据集 + 训练模板（TaskSpec.training.templates），高级模式才填配置路径。
import { useEffect, useMemo, useState, type ReactNode } from "react";
import {
  Alert, Button, Card, Col, Collapse, Descriptions, Divider, Empty, Form, Input, Row, Select, Space, Spin, Switch,
  Tag, Tooltip, Typography, Upload, message,
} from "antd";
import { CloudUploadOutlined, DatabaseOutlined, InboxOutlined, LineChartOutlined } from "@ant-design/icons";
import { useQueryClient } from "@tanstack/react-query";
import { useNavigate, useSearchParams } from "react-router-dom";
import { api, idempotencyKey, rawFetch } from "../api/client";
import { describeError } from "../api/errors";
import { isServing, type InferResponse, type Priority, type TaskInfo, type TrainingTemplate } from "../api/views";
import { useAuth } from "../auth";
import { ErrorBanner } from "../components/QuotaBanner";
import { PageWithBoxes, ResultList } from "../components/Results";
import { fmtWait, PageHeader } from "../components/ui";
import { useDatasets, useModels, useMyQueue, useTasks } from "../hooks";
import { canTrain, taskTypeLabel } from "../roles";

type Kind = "infer" | "train" | "data";
const KINDS: { value: Kind; label: string; desc: string; icon: ReactNode }[] = [
  { value: "infer", label: "推理", desc: "用已上线的模型处理图片或 PDF", icon: <CloudUploadOutlined /> },
  { value: "train", label: "训练", desc: "在数据集上训练模型，完成后自动评估", icon: <LineChartOutlined /> },
  { value: "data", label: "构建数据集", desc: "把原始数据清洗、切分成可训练的版本", icon: <DatabaseOutlined /> },
];
const SPLIT_TEXT: Record<string, string> = {
  scaffold: "按分子骨架（scaffold）切分", stratified_group: "按分组分层切分", random: "随机切分",
};

async function submitPdf(file: File, task: string, priority: Priority): Promise<string> {
  const pre = (await api.POST("/v1/uploads/presign", {
    body: { filename: file.name, content_type: file.type || "application/pdf", size: file.size },
  })).data as { upload_id: string; url: string; headers: Record<string, string> };
  const put = await fetch(pre.url, { method: "PUT", body: file, headers: pre.headers });   // 直传对象存储
  if (!put.ok) throw new Error("upload failed");
  await api.POST("/v1/uploads/{upload_id}/complete", { params: { path: { upload_id: pre.upload_id } } });
  const job = await rawFetch("/v1/jobs", {
    method: "POST", headers: { "Content-Type": "application/json", "Idempotency-Key": `job-${pre.upload_id}` },
    body: JSON.stringify({ upload_id: pre.upload_id, task, priority }),
  });
  return ((await job.json()) as { job_id: string }).job_id;
}

const templatesOf = (t?: TaskInfo): TrainingTemplate[] => t?.spec?.training?.templates ?? [];

function Choice({ active, disabled, onClick, children }: { active: boolean; disabled?: boolean; onClick: () => void; children: ReactNode }) {
  return (
    <button type="button" disabled={disabled} onClick={onClick} style={{
      width: "100%", height: "100%", textAlign: "left", font: "inherit", cursor: disabled ? "not-allowed" : "pointer", borderRadius: 10,
      padding: active ? 15 : 16, background: disabled ? "#fafbfc" : active ? "#f5f7ff" : "#fff", opacity: disabled ? 0.65 : 1,
      border: active ? "2px solid #2f54eb" : disabled ? "1px dashed #d0d5dd" : "1px solid #d0d5dd", color: "inherit" }}>
      {children}
    </button>
  );
}

export default function NewTask() {
  const { claims } = useAuth();
  const ml = canTrain(claims);
  const nav = useNavigate();
  const qc = useQueryClient();
  const [params, setParams] = useSearchParams();
  const tasks = useTasks();
  const models = useModels();
  const queue = useMyQueue();
  const datasets = useDatasets(ml);
  const kind = (["infer", "train", "data"].includes(params.get("kind") ?? "") ? params.get("kind") : "infer") as Kind;
  const effectiveKind: Kind = ml ? kind : "infer";
  const [task, setTask] = useState<string | undefined>(params.get("task") ?? undefined);
  const spec = tasks.data?.find((t) => t.name === task);
  const route = models.data?.find((m) => m.task === task);

  // 推理
  const [priority, setPriority] = useState<Priority>("normal");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<unknown>(null);
  const [result, setResult] = useState<{ res: InferResponse; preview: string; elapsed: string | null } | null>(null);
  useEffect(() => () => { if (result) URL.revokeObjectURL(result.preview); }, [result]);
  // 训练 / 数据集
  const [trainForm] = Form.useForm();
  const [dataForm] = Form.useForm();
  const customConfig = Form.useWatch("config_uri", trainForm) as string | undefined;
  const [template, setTemplate] = useState<string | undefined>();
  const templates = templatesOf(spec);
  const tpl = templates.find((t) => t.id === template);

  const setKind = (k: Kind) => { params.set("kind", k); setParams(params, { replace: true }); setResult(null); };
  useEffect(() => {    // 默认选第一个可用能力；切换能力时默认模板
    if (!task && tasks.data?.length) setTask(tasks.data[0].name);
  }, [task, tasks.data]);
  useEffect(() => { setTemplate(templates.find((t) => t.default)?.id ?? templates[0]?.id); }, [task, tasks.data]);   // eslint-disable-line react-hooks/exhaustive-deps
  useEffect(() => {
    const ds = params.get("dataset");
    if (ds) trainForm.setFieldsValue({ dataset_version: ds });
  }, [params, trainForm]);

  const dsOptions = useMemo(() => (datasets.data ?? [])
    .filter((d) => spec && (d.task_spec.split("@")[0] === spec.name || d.task_type === spec.task_type))
    .map((d) => ({ value: d.version, disabled: !d.gate_passed,
      label: `${d.version} · ${d.gate_passed ? "门禁通过" : "门禁失败"} · ${(d.counts.train ?? 0) + (d.counts.val ?? 0) + (d.counts.test ?? 0)} 条` })),
  [datasets.data, spec]);

  async function infer(file: File) {
    if (!task) return;
    setError(null);
    setBusy(true);
    try {
      if (file.type === "application/pdf" || file.name.toLowerCase().endsWith(".pdf")) {
        nav(`/jobs/${await submitPdf(file, task, priority)}`);
        return;
      }
      const form = new FormData();
      form.append("image", file);
      const res = await rawFetch(`/v1/tasks/${task}/infer`, { method: "POST", body: form, headers: { "Idempotency-Key": idempotencyKey() } });
      setResult({ res: (await res.json()) as InferResponse, preview: URL.createObjectURL(file), elapsed: res.headers.get("X-Elapsed-Ms") });
    } catch (e) {
      setError(e);
    } finally {
      setBusy(false);
    }
  }

  async function train(v: { dataset_version: string; config_uri?: string; semantic_version?: string; priority: string; auto_release: boolean }) {
    if (!task) return;
    setBusy(true);
    try {
      const body = { task, dataset_version: v.dataset_version, priority: v.priority, auto_release: v.auto_release,
        semantic_version: v.semantic_version || undefined, git_sha: "HEAD",
        ...(v.config_uri ? { config_uri: v.config_uri } : { template }) };
      const r = (await api.POST("/v1/training-jobs", { body })).data as { training_job_id: string; orchestrator?: { triggered: boolean; error?: string } };
      message.success(r.orchestrator?.triggered ? "训练已提交" : `训练已排队（编排暂不可用：${r.orchestrator?.error ?? "未配置"}）`);
      qc.invalidateQueries({ queryKey: ["training-jobs"] });
      nav(`/trainings/${r.training_job_id}`);
    } catch (e) {
      message.error(describeError(e));
    } finally {
      setBusy(false);
    }
  }

  async function build(v: { version: string; sources: string; split_version: string; train_after: boolean; config_uri?: string }) {
    if (!task) return;
    setBusy(true);
    try {
      const config_uri = v.train_after ? (v.config_uri || tpl?.configUri) : undefined;
      if (v.train_after && !config_uri) { message.warning("该能力没有训练模板，请填写训练配置"); return; }
      await api.POST("/v1/datasets", { body: { task, version: v.version, sources: v.sources, split_version: v.split_version, include_feedback: false,
        train_after: v.train_after, config_uri } });
      message.success("已开始构建数据集，完成后出现在数据集列表");
      qc.invalidateQueries({ queryKey: ["datasets"] });
      nav("/jobs?tab=data");
    } catch (e) {
      message.error(describeError(e));
    } finally {
      setBusy(false);
    }
  }

  const est = queue.data?.estimate;
  const usage = queue.data?.usage;
  const startText = effectiveKind === "infer"
    ? (est ? (est.starts_now ? "图片立即返回；PDF 立即开始" : `图片立即返回；PDF 排第 ${est.next_position} 位，约 ${fmtWait(est.next_eta_s)}`) : "…")
    : effectiveKind === "train" ? "提交后排队获取 GPU，进度在任务详情里看" : "提交后开始构建，通常几分钟";
  const costText = effectiveKind === "train"
    ? `${tpl?.estGpuHours != null ? `约 ${tpl.estGpuHours} GPU·时` : "取决于训练配置"}${usage ? `（本月已用 ${usage.gpu_hours_month.toFixed(1)} / ${usage.gpu_hours_quota}）` : ""}`
    : "不占训练额度";

  return (
    <>
      <PageHeader title="新建任务" subtitle="先选要做什么，再选能力；能力列表来自能力定义（TaskSpec），新能力注册后自动出现" />
      <ErrorBanner error={error} />
      <Row gutter={[20, 20]}>
        <Col xs={24} xl={17}>
          <Space direction="vertical" size={20} style={{ width: "100%" }}>
            <Card title="1 · 要做什么">
              <Row gutter={[12, 12]}>
                {KINDS.map((k) => {
                  const locked = k.value !== "infer" && !ml;
                  const body = (
                    <Choice active={effectiveKind === k.value} disabled={locked} onClick={() => setKind(k.value)}>
                      <Space><span style={{ color: "#2f54eb", fontSize: 18 }}>{k.icon}</span><b style={{ fontSize: 16 }}>{k.label}</b></Space>
                      <div style={{ color: "#5b6472", marginTop: 6 }}>{k.desc}</div>
                    </Choice>
                  );
                  return <Col xs={24} md={8} key={k.value}>{locked ? <Tooltip title="需要 ML 工程师角色">{body}</Tooltip> : body}</Col>;
                })}
              </Row>
            </Card>

            <Card title="2 · 选择能力" loading={tasks.isLoading}>
              {(tasks.data ?? []).length === 0 ? <Empty description="还没有注册任何能力" /> : (
                <Row gutter={[12, 12]}>
                  {(tasks.data ?? []).map((t) => {
                    const m = models.data?.find((x) => x.task === t.name);
                    const offline = effectiveKind === "infer" && !isServing(m);
                    const noTpl = effectiveKind === "train" && templatesOf(t).length === 0;
                    return (
                      <Col xs={24} md={12} lg={8} key={t.name}>
                        <Choice active={task === t.name} disabled={offline} onClick={() => { setTask(t.name); setResult(null); }}>
                          <Space style={{ width: "100%", justifyContent: "space-between" }} align="start">
                            <b>{taskTypeLabel(t.task_type)}</b>
                            {m?.canary ? <Tag color="orange">灰度 {m.canary.semantic_version}</Tag>
                              : m?.stable ? <Tag color="green">线上 {m.stable.semantic_version}</Tag> : m?.external ? <Tag color="blue">外部引擎 {m.external}</Tag> : <Tag>未上线</Tag>}
                          </Space>
                          <div style={{ color: "#5b6472", fontSize: 12, marginTop: 2 }}>{t.name} · v{t.version}</div>
                          <div style={{ color: "#5b6472", marginTop: 6, fontSize: 13 }}>
                            {t.spec?.output?.classes ? `${t.spec.output.classes.length} 个类别` : t.spec?.output?.type}
                            {noTpl && " · 无训练模板"}
                          </div>
                        </Choice>
                      </Col>
                    );
                  })}
                </Row>
              )}
            </Card>

            <Card title="3 · 配置">
              {!spec ? <Empty description="先选择一个能力" /> : effectiveKind === "infer" ? (
                <Space direction="vertical" size={16} style={{ width: "100%" }}>
                  <Upload.Dragger multiple={false} showUploadList={false} accept="image/*,.pdf" disabled={busy || !isServing(route)}
                    beforeUpload={(f) => { infer(f); return false; }}>
                    <p className="ant-upload-drag-icon"><InboxOutlined /></p>
                    <p>拖入或点击选择图片 / PDF（单图 ≤ 20MB，PDF ≤ 200MB）</p>
                    <p style={{ color: "#5b6472" }}>图片即时返回结果；PDF 自动排队，完成后在「我的任务」里看</p>
                  </Upload.Dragger>
                  {busy && <div style={{ textAlign: "center" }}><Spin tip="处理中…"><div style={{ height: 32 }} /></Spin></div>}
                  <Row gutter={16}>
                    <Col xs={24} md={8}><Descriptions size="small" column={1} items={[{ key: "m", label: "模型",
                      children: route?.stable ? `线上 ${route.stable.semantic_version}${route.canary ? `（${route.canary_weight}% 流量走灰度 ${route.canary.semantic_version}）` : ""}` : route?.external ? `外部引擎 ${route.external}` : "未上线" }]} /></Col>
                    <Col xs={24} md={8}><Descriptions size="small" column={1} items={[{ key: "t", label: "低于此置信度进入复核",
                      children: spec.spec?.review?.confidenceThreshold ?? "—" }]} /></Col>
                    <Col xs={24} md={8}>
                      <Space><Typography.Text>PDF 优先级</Typography.Text>
                        <Select value={priority} onChange={setPriority} style={{ width: 110 }} aria-label="PDF 优先级" options={[
                          { value: "low", label: "低" }, { value: "normal", label: "普通" }, { value: "high", label: "高" }]} /></Space>
                    </Col>
                  </Row>
                </Space>
              ) : effectiveKind === "train" ? (
                <Form form={trainForm} layout="vertical" onFinish={train} initialValues={{ priority: "training-full", auto_release: true }}>
                  <Form.Item name="dataset_version" label="训练数据集" rules={[{ required: true, message: "请选择数据集" }]}
                    extra={dsOptions.length === 0 && !datasets.isLoading ? "这个能力还没有数据集，先「构建数据集」" : undefined}>
                    <Select options={dsOptions} loading={datasets.isLoading} placeholder="选择门禁通过的数据集版本" showSearch />
                  </Form.Item>
                  <Form.Item label="训练模板" required={templates.length > 0}>
                    {templates.length === 0 ? <Alert type="info" showIcon message="这个能力还没有训练模板，请在下面的高级设置里填写训练配置。" /> : (
                      <Row gutter={[10, 10]}>
                        {templates.map((t) => (
                          <Col xs={24} md={8} key={t.id}>
                            <Choice active={template === t.id} onClick={() => setTemplate(t.id)}>
                              <b>{t.label}</b>
                              <div style={{ color: "#5b6472", fontSize: 12, marginTop: 4 }}>{t.description}</div>
                              {t.estGpuHours != null && <div style={{ color: "#5b6472", fontSize: 12 }}>约 {t.estGpuHours} GPU·时</div>}
                            </Choice>
                          </Col>
                        ))}
                      </Row>
                    )}
                  </Form.Item>
                  <Form.Item name="auto_release" valuePropName="checked" label="训练完成后">
                    <Switch checkedChildren="自动评估，通过门禁后灰度发布" unCheckedChildren="只训练和评估" />
                  </Form.Item>
                  <Collapse ghost defaultActiveKey={templates.length === 0 ? ["adv"] : []} items={[{ key: "adv", label: "高级设置", children: <>
                    <Form.Item name="config_uri" label="自定义训练配置（填写后忽略模板）"
                      rules={templates.length === 0 ? [{ required: true, message: "请填写训练配置" }] : []}>
                      <Input placeholder="s3://configs/ocsr/swinb_384.yaml" />
                    </Form.Item>
                    <Row gutter={16}>
                      <Col xs={24} md={12}><Form.Item name="semantic_version" label="版本号（缺省：线上版本 patch + 1）"><Input placeholder="1.8.0" /></Form.Item></Col>
                      <Col xs={24} md={12}><Form.Item name="priority" label="训练类型"><Select options={[
                        { value: "training-full", label: "标准训练" }, { value: "training-hpo", label: "超参搜索" }, { value: "batch", label: "批量" }]} /></Form.Item></Col>
                    </Row>
                  </> }]} />
                  <Button type="primary" htmlType="submit" size="large" loading={busy}>提交训练</Button>
                </Form>
              ) : (
                <Form form={dataForm} layout="vertical" onFinish={build} initialValues={{ split_version: "v1", train_after: false }}>
                  <Row gutter={16}>
                    <Col xs={24} md={12}><Form.Item name="version" label="新版本号（不可复用）" rules={[{ required: true }, { pattern: /^[a-z0-9][a-z0-9.-]{1,62}$/, message: "小写字母、数字、点和横线" }]}>
                      <Input placeholder={`${spec.name}-v1`} /></Form.Item></Col>
                    <Col xs={24} md={12}><Form.Item name="split_version" label="切分版本"><Input /></Form.Item></Col>
                  </Row>
                  <Form.Item name="sources" label="原始数据清单（JSONL）" rules={[{ required: true }]}><Input placeholder="s3://bronze/manifests/xxx.jsonl" /></Form.Item>
                  <Alert type="info" showIcon style={{ marginBottom: 16 }} message={`切分方式由能力决定：${SPLIT_TEXT[spec.spec?.data?.split] ?? spec.spec?.data?.split}，分组键 ${spec.spec?.data?.groupKey}${spec.spec?.data?.leakageKeys?.length ? `，防泄漏键 ${spec.spec.data.leakageKeys.join(" / ")}` : ""}。构建完成后生成门禁报告。`} />
                  <Form.Item name="train_after" valuePropName="checked" label="门禁通过后自动训练"><Switch /></Form.Item>
                  <Form.Item noStyle shouldUpdate={(a, b) => a.train_after !== b.train_after}>
                    {({ getFieldValue }) => getFieldValue("train_after") && (templates.length ? (
                      <Form.Item label="训练模板"><Select value={template} onChange={setTemplate}
                        options={templates.map((t) => ({ value: t.id, label: `${t.label}${t.estGpuHours != null ? ` · 约 ${t.estGpuHours} GPU·时` : ""}` }))} /></Form.Item>
                    ) : (
                      <Form.Item name="config_uri" label="训练配置" rules={[{ required: true }]}><Input placeholder="s3://configs/…" /></Form.Item>
                    ))}
                  </Form.Item>
                  <Button type="primary" htmlType="submit" size="large" loading={busy}>开始构建</Button>
                </Form>
              )}
            </Card>

            {result && spec && effectiveKind === "infer" && (
              <Card title="结果">
                <Descriptions size="small" column={{ xs: 1, md: 4 }} style={{ marginBottom: 16 }}>
                  <Descriptions.Item label="模型">{result.res.model.name} {result.res.model.version}</Descriptions.Item>
                  <Descriptions.Item label="耗时">{result.elapsed ?? result.res.timings_ms.total} ms</Descriptions.Item>
                  <Descriptions.Item label="缓存">{result.res.cached ? "命中" : "未命中"}</Descriptions.Item>
                  {result.res.degraded && <Descriptions.Item label="降级"><Tag color="warning">{result.res.degraded}</Tag></Descriptions.Item>}
                </Descriptions>
                <Row gutter={16}>
                  <Col xs={24} md={10}><PageWithBoxes src={result.preview} results={result.res.results} /></Col>
                  <Col xs={24} md={14}><ResultList renderer={spec.ui.renderer} results={result.res.results} /></Col>
                </Row>
              </Card>
            )}
          </Space>
        </Col>

        <Col xs={24} xl={7}>
          <Card title="确认" style={{ position: "sticky", top: 16 }}>
            <Descriptions size="small" column={1} items={[
              { key: "k", label: "类型", children: KINDS.find((k) => k.value === effectiveKind)?.label },
              { key: "c", label: "能力", children: spec ? taskTypeLabel(spec.task_type) : "—" },
              ...(effectiveKind === "train" ? [{ key: "tp", label: "模板", children: customConfig ? "自定义配置" : tpl?.label ?? "—" }] : []),
              { key: "s", label: "预计开始", children: startText },
              { key: "q", label: "额度", children: costText },
            ]} />
            <Divider style={{ margin: "12px 0" }} />
            <Typography.Text type="secondary" style={{ fontSize: 12 }}>
              {effectiveKind === "infer" ? "拖入文件即提交。" : "填好左侧表单后点提交。"}资源紧张时，可以在任务上「申请加急」，管理员批准后优先执行。
            </Typography.Text>
          </Card>
        </Col>
      </Row>
    </>
  );
}
