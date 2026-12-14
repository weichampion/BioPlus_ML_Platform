// 模型库 · 在线接口（C-38）：把训练产出的模型部署成随时可调用的 HTTP 接口
import { useEffect, useState, type ReactNode } from "react";
import { Alert, Button, Card, Dropdown, Form, Input, InputNumber, Modal, Select, Space, Table, Tag, Tooltip, Typography, Upload, message } from "antd";
import { MoreOutlined, UploadOutlined } from "@ant-design/icons";
import { useQuery, useQueryClient } from "@tanstack/react-query";
import { api, authHeaders } from "../api/client";
import type { ModelService, TrainedModel } from "../api/views";
import { useAuth } from "../auth";
import { fmtBytes, modelLabel, useTrainedModels } from "./runs";
import { workspaceError } from "./workspaces";

const STATE: Record<ModelService["state"], [string, string]> = {
  ready: ["success", "运行中"], starting: ["processing", "启动中"], stuck: ["processing", "启动中"], queued: ["processing", "等待资源"], updating: ["processing", "更新中"],
  asleep: ["default", "已休眠"], off: ["default", "已停用"], failed: ["error", "启动失败"], unknown: ["warning", "状态未知"],
};
const BUSY = ["starting", "stuck", "queued", "updating", "unknown"];
const serviceUrl = (name: string) => `${window.location.origin}/v1/serve/${name}/`;
const mono = { fontFamily: "monospace" };
const slug = (s: string) => s.toLowerCase().replace(/[^a-z0-9-]+/g, "-").replace(/^-+|-+$/g, "").slice(0, 40);

const useServices = () => useQuery({
  queryKey: ["model-services"], queryFn: async () => (await api.GET("/v1/model-services")).data as { items: ModelService[] },
  refetchInterval: (q) => (q.state.data?.items.some((s) => BUSY.includes(s.state)) ? 3000 : 15000),
});

type Values = { name: string; model_id: string; command: string; port: number; health?: string; gpu_gb: number; cpu: number; memory_gb: number; idle_minutes: number };
const toBody = (v: Values) => ({ model_id: v.model_id, command: v.command, port: v.port, health: (v.health ?? "").trim(), cpu: v.cpu, memory_gb: v.memory_gb, gpumem_mb: Math.round((v.gpu_gb ?? 0) * 1024), idle_minutes: v.idle_minutes });

/** 密钥只有这一次能看到 */
function showKey(name: string, key: string, startError?: string | null) {
  const curl = `curl -H "Authorization: Bearer ${key}" --data-binary @sample.png ${serviceUrl(name)}predict`;
  Modal.success({ title: `在线接口 ${name}`, width: 720, okText: "我已保存密钥", content: (
    <>
      {startError && <Alert type="warning" showIcon style={{ marginBottom: 12 }} message={`暂时没能启动：${startError}。有请求时会再次尝试`} />}
      <Typography.Paragraph strong>调用地址</Typography.Paragraph><Typography.Paragraph code copyable>{serviceUrl(name)}</Typography.Paragraph>
      <Typography.Paragraph strong>调用密钥（只显示这一次）</Typography.Paragraph><Typography.Paragraph code copyable>{key}</Typography.Paragraph>
      <Typography.Paragraph strong>调用示例</Typography.Paragraph><Typography.Paragraph copyable={{ text: curl }}><pre style={{ whiteSpace: "pre-wrap", wordBreak: "break-all", margin: 0 }}>{curl}</pre></Typography.Paragraph>
      <Typography.Text type="secondary">地址最后的 predict 换成服务脚本里实际的路径。接口休眠后，第一次请求要等它启动，可能需要几十秒。</Typography.Text>
    </>) });
}

function ServiceFields() {
  return (
    <>
      <Form.Item name="command" label="启动命令" rules={[{ required: true, whitespace: true, message: "请填写启动命令" }]} extra="代码包里的服务脚本，要一直运行，并监听环境变量 PORT 的端口；模型在 MODEL_DIR / MODEL_FILE"><Input style={mono} /></Form.Item>
      <Space size={16} wrap align="start">
        <Form.Item name="port" label="端口" rules={[{ required: true }]}><InputNumber min={1024} max={65535} precision={0} /></Form.Item>
        <Form.Item name="health" label="就绪检查路径（可选）" extra="返回 200 才开始接收请求；不填只看端口" rules={[{ pattern: /^(\/[\w./-]*)?$/, message: "要以 / 开头" }]}><Input style={{ width: 220 }} placeholder="如 /health" /></Form.Item>
        <Form.Item name="idle_minutes" label="空闲多久后休眠（分钟）" extra="休眠会归还显存" rules={[{ required: true }]}><InputNumber min={5} max={1440} precision={0} /></Form.Item>
      </Space>
      <Space size={16} wrap>
        <Form.Item name="gpu_gb" label="显存（GB）" rules={[{ validator: (_, v) => (v === 0 || (v >= 1 && v <= 12) ? Promise.resolve() : Promise.reject(new Error("填 0 或 1–12"))) }]}><InputNumber min={0} max={12} step={0.5} /></Form.Item>
        <Form.Item name="cpu" label="CPU（核）" rules={[{ required: true }]}><InputNumber min={1} max={8} precision={0} /></Form.Item>
        <Form.Item name="memory_gb" label="内存（GB）" rules={[{ required: true }]}><InputNumber min={2} max={16} precision={0} /></Form.Item>
      </Space>
    </>
  );
}

export function DeployModel({ model, button }: { model: TrainedModel; button: ReactNode }) {
  const qc = useQueryClient();
  const [form] = Form.useForm<Values>();
  const [open, setOpen] = useState(false);
  const [busy, setBusy] = useState(false);
  function show() {
    setOpen(true);
    form.setFieldsValue({ name: slug(model.name), command: model.serve?.command ?? "python -u serve.py", port: model.serve?.port ?? 8000, health: model.serve?.health ?? (model.serve ? "" : "/health"),
      gpu_gb: model.gpumem_mb / 1024, cpu: model.cpu, memory_gb: model.memory_gb, idle_minutes: 10 });
  }
  async function submit() {
    const v = await form.validateFields();
    setBusy(true);
    try {
      const r = (await api.POST("/v1/model-services", { body: { ...toBody({ ...v, model_id: model.model_id }), name: v.name } })).data as { api_key: string; start_error: string | null };
      setOpen(false); void qc.invalidateQueries({ queryKey: ["model-services"] }); showKey(v.name, r.api_key, r.start_error);
    } catch (e) { message.error(workspaceError(e), 8); } finally { setBusy(false); }
  }
  return (
    <>
      <span onClick={show}>{button}</span>
      <Modal title={`把 ${modelLabel(model)} 部署为在线接口`} open={open} width={640} okText="部署" cancelText="取消" confirmLoading={busy} onCancel={() => setOpen(false)} onOk={() => void submit()}>
        {!model.serve && <Alert type="info" showIcon style={{ marginBottom: 12 }} message="代码包里要有服务脚本（默认按 serve.py 填写）。在 biopulse.yaml 里写 serve，以后会自动填好" />}
        <Form form={form} layout="vertical" requiredMark={false}>
          <Form.Item name="name" label="接口名称" extra="调用地址的一部分，部署后不能改" rules={[{ required: true, pattern: /^[a-z0-9][a-z0-9-]{0,39}$/, message: "用小写字母、数字和横线" }]}><Input addonBefore="/v1/serve/" style={mono} /></Form.Item>
          <ServiceFields />
        </Form>
      </Modal>
    </>
  );
}

/** 换版本 / 改设置：地址和密钥不变 */
function EditService({ s, onClose }: { s: ModelService; onClose: () => void }) {
  const qc = useQueryClient();
  const models = useTrainedModels();
  const [form] = Form.useForm<Values>();
  const [busy, setBusy] = useState(false);
  async function submit() {
    const v = await form.validateFields();
    setBusy(true);
    try {
      const r = (await api.PATCH("/v1/model-services/{service_id}", { params: { path: { service_id: s.service_id } }, body: toBody(v) })).data as { start_error: string | null };
      if (r.start_error) message.warning(`已更新，但暂时没能启动：${r.start_error}`, 8); else message.success("已更新，正在重启");
      void qc.invalidateQueries({ queryKey: ["model-services"] }); onClose();
    } catch (e) { message.error(workspaceError(e), 8); } finally { setBusy(false); }
  }
  return (
    <Modal title={`修改 ${s.name}`} open width={640} okText="保存并重启" cancelText="取消" confirmLoading={busy} onCancel={onClose} onOk={() => void submit()}>
      <Typography.Paragraph type="secondary">调用地址和密钥不变；重启期间的请求会等待。</Typography.Paragraph>
      <Form form={form} layout="vertical" requiredMark={false} initialValues={{ ...s, gpu_gb: s.gpumem_mb / 1024 }}>
        <Form.Item name="model_id" label="模型版本" rules={[{ required: true }]}><Select showSearch optionFilterProp="label" loading={models.isPending} options={(models.data?.items ?? []).map((m) => ({ value: m.model_id, label: modelLabel(m) }))} /></Form.Item>
        <ServiceFields />
      </Form>
    </Modal>
  );
}

/** 用当前登录直接发一个请求 */
function TestService({ s, onClose }: { s: ModelService; onClose: () => void }) {
  const qc = useQueryClient();
  const [method, setMethod] = useState("POST");
  const [path, setPath] = useState("predict");
  const [file, setFile] = useState<File | null>(null);
  const [text, setText] = useState("");
  const [busy, setBusy] = useState(false);
  const [res, setRes] = useState<{ status: number; ms: number; body: string } | null>(null);
  async function send() {
    setBusy(true); setRes(null); const t = performance.now();
    try {
      const body = method === "GET" ? undefined : file ?? text;
      const type = file ? file.type || "application/octet-stream" : "application/json";
      const r = await fetch(`/v1/serve/${s.name}/${path.replace(/^\/+/, "")}`, { method, body, headers: authHeaders(body === undefined ? {} : { "Content-Type": type }) });
      const raw = await r.text();
      let shown = raw;
      try { const j = JSON.parse(raw); shown = !r.ok && j?.details?.reason ? j.details.reason : JSON.stringify(j, null, 2); } catch { /* 不是 JSON，原样显示 */ }
      setRes({ status: r.status, ms: Math.round(performance.now() - t), body: shown.slice(0, 20000) });
    } catch { setRes({ status: 0, ms: Math.round(performance.now() - t), body: "请求没有发出去，请检查网络" }); }
    finally { setBusy(false); void qc.invalidateQueries({ queryKey: ["model-services"] }); }
  }
  return (
    <Modal title={`测试 ${s.name}`} open width={640} footer={null} onCancel={onClose}>
      <Space direction="vertical" size={12} style={{ width: "100%" }}>
        <Space.Compact style={{ width: "100%" }}><Select value={method} onChange={setMethod} style={{ width: 100 }} options={["POST", "GET"].map((value) => ({ value }))} />
          <Input addonBefore={`/v1/serve/${s.name}/`} value={path} onChange={(e) => setPath(e.target.value)} style={mono} aria-label="路径" /></Space.Compact>
        {method === "POST" && <Space wrap><Upload showUploadList={false} beforeUpload={(f) => { if (f.size > 20 * 2 ** 20) message.error("文件超过 20 MB 上限"); else setFile(f); return false; }}><Button icon={<UploadOutlined />}>选择文件</Button></Upload>
          {file ? <><Typography.Text>{file.name}（{fmtBytes(file.size)}）</Typography.Text><Button type="link" size="small" onClick={() => setFile(null)}>移除</Button></> : <Typography.Text type="secondary">或在下面填写 JSON</Typography.Text>}</Space>}
        {method === "POST" && !file && <Input.TextArea value={text} onChange={(e) => setText(e.target.value)} autoSize={{ minRows: 2, maxRows: 8 }} style={mono} placeholder='{"text": "..."}' />}
        <Button type="primary" loading={busy} onClick={() => void send()}>{busy && s.state !== "ready" ? "正在启动并发送…" : "发送"}</Button>
        {res && <div><Space><Tag color={res.status >= 200 && res.status < 300 ? "success" : "error"}>{res.status || "失败"}</Tag><Typography.Text type="secondary">{res.ms} 毫秒</Typography.Text></Space>
          <pre style={{ background: "#f4f6fb", padding: 12, borderRadius: 8, marginTop: 8, maxHeight: 320, overflow: "auto", whiteSpace: "pre-wrap", wordBreak: "break-all" }}>{res.body}</pre></div>}
      </Space>
    </Modal>
  );
}

function ServiceLog({ s, onClose }: { s: ModelService; onClose: () => void }) {
  const q = useQuery({ queryKey: ["model-service-log", s.service_id], refetchInterval: 3000,
    queryFn: async () => (await api.GET("/v1/model-services/{service_id}/log", { params: { path: { service_id: s.service_id } } })).data as { text: string } });
  return (
    <Modal title={`${s.name} 最近一次启动的日志`} open width={860} footer={null} onCancel={onClose}>
      {q.isError && <Alert type="warning" showIcon message={workspaceError(q.error)} />}
      <pre style={{ background: "#0f172a", color: "#e2e8f0", padding: 12, borderRadius: 8, height: 420, overflow: "auto", whiteSpace: "pre-wrap", wordBreak: "break-all", margin: 0 }}>{q.data?.text || "还没有日志"}</pre>
    </Modal>
  );
}

export function ModelServices() {
  const q = useServices();
  const qc = useQueryClient();
  const { claims } = useAuth();
  const [open, setOpen] = useState<{ kind: "edit" | "test" | "log"; id: string } | null>(null);
  const items = q.data?.items ?? [];
  const target = items.find((s) => s.service_id === open?.id);
  const gone = !!open && !!q.data && !target;
  useEffect(() => { if (gone) setOpen(null); }, [gone]);
  const path = (s: ModelService) => ({ params: { path: { service_id: s.service_id } } });
  const act = async (f: () => Promise<unknown>) => { try { await f(); } catch (e) { message.error(workspaceError(e), 8); } await qc.invalidateQueries({ queryKey: ["model-services"] }); };
  const mine = (s: ModelService) => claims?.sub === s.created_by || !!claims?.roles?.includes("admin");
  const confirm = (title: string, content: string, okText: string, f: () => Promise<unknown>) => Modal.confirm({ title, content, okText, cancelText: "取消", okButtonProps: { danger: true }, onOk: () => act(f) });
  const menu = (s: ModelService) => [
    { key: "log", label: "日志", onClick: () => setOpen({ kind: "log", id: s.service_id }) },
    ...(mine(s) ? [
      { key: "edit", label: "换版本 / 修改", onClick: () => setOpen({ kind: "edit", id: s.service_id }) },
      ...(s.state === "off" ? [] : [{ key: "stop", label: "停用", onClick: () => confirm(`停用 ${s.name}？`, "立即归还显存；停用期间的请求会被拒绝。", "停用", () => api.POST("/v1/model-services/{service_id}/stop", path(s))) }]),
      { key: "key", label: "重置密钥", onClick: () => confirm(`重置 ${s.name} 的密钥？`, "旧密钥立即失效，正在使用它的系统要换成新的。", "重置", async () => { const r = (await api.POST("/v1/model-services/{service_id}/key", path(s))).data as { api_key: string }; showKey(s.name, r.api_key); }) },
      { key: "del", danger: true, label: "删除", onClick: () => confirm(`删除接口 ${s.name}？`, "调用地址立即失效；模型不受影响。", "删除", () => api.DELETE("/v1/model-services/{service_id}", path(s))) },
    ] : []),
  ];
  if (!items.length && !q.isError) return null;
  return (
    <Card title="在线接口" size="small" style={{ marginBottom: 16 }}>
      {q.isError && <Alert type="warning" showIcon style={{ marginBottom: 12 }} message={workspaceError(q.error)} />}
      <Table<ModelService> rowKey="service_id" size="middle" dataSource={items} pagination={false} scroll={{ x: "max-content" }} columns={[
        { title: "接口", render: (_, s) => <b>{s.name}</b> },
        { title: "状态", render: (_, s) => <Space direction="vertical" size={0}><Tooltip title={s.state === "asleep" ? "有请求时会自动启动" : undefined}><Tag color={STATE[s.state][0]}>{STATE[s.state][1]}</Tag></Tooltip>
          {s.detail && s.state !== "off" && <Typography.Text type={s.state === "failed" ? "danger" : "secondary"} style={{ fontSize: 12, maxWidth: 260, display: "inline-block", whiteSpace: "normal" }}>{s.detail}</Typography.Text>}</Space> },
        { title: "模型", render: (_, s) => modelLabel({ name: s.model_name, version: s.model_version }) },
        { title: "调用地址", render: (_, s) => <Typography.Text code copyable={{ text: serviceUrl(s.name) }}>/v1/serve/{s.name}/</Typography.Text> },
        { title: "资源", render: (_, s) => `${s.gpumem_mb ? `${s.gpumem_mb / 1024} GB 显存` : "仅 CPU"}，空闲 ${s.idle_minutes} 分钟休眠` },
        { title: "最近使用", render: (_, s) => (s.last_used_at ? new Date(s.last_used_at).toLocaleString() : "—") },
        { title: "", fixed: "right", render: (_, s) => <Space>
          {s.state === "off" || s.state === "failed" ? <Button size="small" type="primary" onClick={() => void act(() => api.POST("/v1/model-services/{service_id}/start", path(s)))}>{s.state === "off" ? "启用" : "重试"}</Button>
            : <Button size="small" type="primary" onClick={() => setOpen({ kind: "test", id: s.service_id })}>测试</Button>}
          <Dropdown trigger={["click"]} menu={{ items: menu(s) }}><Button size="small" icon={<MoreOutlined />} aria-label={`${s.name} 更多操作`} /></Dropdown></Space> },
      ]} />
      {target && open?.kind === "edit" && <EditService key={target.service_id} s={target} onClose={() => setOpen(null)} />}
      {target && open?.kind === "test" && <TestService s={target} onClose={() => setOpen(null)} />}
      {target && open?.kind === "log" && <ServiceLog s={target} onClose={() => setOpen(null)} />}
    </Card>
  );
}
