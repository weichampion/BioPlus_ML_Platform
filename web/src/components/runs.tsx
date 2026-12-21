// 正式运行（C-35 / C-36）：从开发环境提交、从本地上传代码包、运行列表
import { useEffect, useRef, useState, type ReactNode } from "react";
import { Alert, Button, Form, Input, InputNumber, Modal, Progress, Select, Space, Spin, Table, Tag, Typography, Upload, message } from "antd";
import { InboxOutlined, UploadOutlined } from "@ant-design/icons";
import { useQuery, useQueryClient } from "@tanstack/react-query";
import { Link, useNavigate } from "react-router-dom";
import { api, uploadBinary } from "../api/client";
import type { CodePackage, CodeRun, RunPreview, RunProgress, TrainedModel, WorkspaceImage } from "../api/views";
import { fmtDuration } from "./TrainingProgress";
import { JobStatusTag } from "./ui";
import { datasetLabel, useRunDatasets } from "./runDatasets";
import { workspaceError } from "./workspaces";

export const fmtBytes = (n: number) => (n < 1024 ? `${n} B` : n < 2 ** 20 ? `${(n / 1024).toFixed(0)} KB` : n < 2 ** 30 ? `${(n / 2 ** 20).toFixed(1)} MB` : `${(n / 2 ** 30).toFixed(2)} GB`);
export const isActive = (r: Pick<CodeRun, "status">) => r.status === "queued" || r.status === "running";
/** 各框架自动打印的辅助数值，不是用户关心的结果 */
const NOISE = /^(t|epoch|step|learning_rate|lr|grad_norm|total_flos|total_steps|max_steps|num_steps|total_step|progress|eta_s|eta_min|.*(_runtime|_per_second|_flos))$/;
export const isResult = (k: string) => !NOISE.test(k);
/** 预计结束时间：今天的只写时刻，其余带日期 */
export function fmtClock(sec: number): string {
  const d = new Date(sec * 1000), hm = d.toLocaleTimeString([], { hour: "2-digit", minute: "2-digit", hour12: false });
  const days = Math.round((new Date(d).setHours(0, 0, 0, 0) - new Date().setHours(0, 0, 0, 0)) / 864e5);
  return days === 0 ? `今天 ${hm}` : days === 1 ? `明天 ${hm}` : `${d.getMonth() + 1}月${d.getDate()}日 ${hm}`;
}
/** "预计 今天 21:40 结束（还要 3 小时 5 分钟）"；超过最长运行时间的话提示会被提前停止 */
export function etaText(p: RunProgress | null | undefined, startedAt: string | null, maxHours: number | null): { text: string; late: boolean } | null {
  if (!p?.end_at) return null;
  const left = p.end_at - Date.now() / 1000;
  const limit = startedAt && maxHours ? new Date(startedAt).getTime() / 1000 + maxHours * 3600 : null;
  const late = !!limit && p.end_at > limit;
  const text = left <= 60 ? "即将结束" : `预计 ${fmtClock(p.end_at)} 结束（还要 ${fmtDuration(left)}）`;
  return { text: late ? `${text}，超过最长运行时间，会在 ${fmtClock(limit!)} 被停止` : text, late };
}
export const fmtNum = (v: number) => (Number.isInteger(v) ? String(v) : Math.abs(v) >= 100 ? v.toFixed(1) : String(Number(v.toPrecision(4))));
export function runTime(r: CodeRun): string {
  if (!r.started_at) return "—";
  const end = r.finished_at ? new Date(r.finished_at).getTime() : Date.now();
  return fmtDuration(Math.max(0, (end - new Date(r.started_at).getTime()) / 1000));
}
/** 列表里只放得下几个：测试 / 验证指标优先，其次损失 */
export function topMetrics(m: Record<string, number> | null, n = 3): [string, number][] {
  const rank = (k: string) => (/^test/.test(k) ? 0 : /^(eval|val)/.test(k) ? 1 : 2) + (/loss/.test(k) ? 0.5 : 0);
  return Object.entries(m ?? {}).filter(([k]) => isResult(k)).sort((a, b) => rank(a[0]) - rank(b[0])).slice(0, n);
}

type Values = { dataset_id?: string; dataset_hint?: string; model_name?: string; model_path?: string; model_id?: string; name: string; dir: string; command: string; smoke_command?: string; gpu_gb: number; cpu: number; memory_gb: number; max_hours: number };
/** 代码来自哪里：开发环境的目录，或上传的文件 */
export const runSource = (r: CodeRun) => (r.package_name ? `本地上传 / ${r.package_name}` : `${r.workspace_name} / ${r.source_dir || "家目录"}`);
const defaultName = (base: string) => `${base} ${new Date().toLocaleString("zh-CN", { month: "numeric", day: "numeric", hour: "2-digit", minute: "2-digit" })}`;
const guess = (p: RunPreview, file: string | null) => {
  const name = file?.split("/").pop();
  const entry = name && p.entries.includes(name) && /\.(py|ipynb|sh)$/.test(name) ? name : ["train.py", "main.py", "run.sh"].find((e) => p.entries.includes(e)) ?? (p.entries.length === 1 ? p.entries[0] : undefined);
  if (!entry) return "";
  const q = /^[\w.-]+$/.test(entry) ? entry : `'${entry}'`;
  return entry.endsWith(".ipynb") ? `ipython --colors=NoColor ${q}` : entry.endsWith(".sh") ? `bash ${q}` : entry.endsWith(".jar") ? `java -jar ${q}` : entry.endsWith(".java") ? `java ${q}` : `python -u ${q}`;
};

export const useTrainedModels = (enabled = true) => useQuery({ queryKey: ["trained-models"], enabled, queryFn: async () => (await api.GET("/v1/trained-models")).data as { items: TrainedModel[] } });
export const modelLabel = (m: { name: string; version: number }) => `${m.name} v${m.version}`;
const cleanName = (s: string) => s.replace(/[^\p{L}\p{N}_.-]+/gu, "-").replace(/^[^\p{L}\p{N}_]+/u, "").slice(0, 60);
export const MODEL_NAME_RULE = { pattern: /^[\p{L}\p{N}_][\p{L}\p{N}_.-]{0,59}$/u, message: "只能用文字、数字、点、横线和下划线" };

/** 命令、模型和资源：两种提交方式共用 */
function RunFields({ commandOptional }: { commandOptional?: boolean }) {
  const models = useTrainedModels();
  const datasets = useRunDatasets();
  const form = Form.useFormInstance<Values>();
  const hint = Form.useWatch("dataset_hint", form);
  const ready = (datasets.data?.items ?? []).filter((d) => d.status === "ready");
  useEffect(() => {                                   // biopulse.yaml 写了 dataset：名称 或 名称:v3
    if (!hint || form.getFieldValue("dataset_id") || !datasets.data) return;
    const [name, ver] = hint.split(":");
    const hit = ready.filter((d) => d.name === name.trim() && (!ver || d.version === Number(ver.trim().replace(/^v/, ""))))
      .sort((a, b) => b.version - a.version)[0];
    if (hit) form.setFieldValue("dataset_id", hit.dataset_id);
  }, [hint, datasets.data, form, ready]);
  const mono = { fontFamily: "monospace" };
  return (
    <>
      <Form.Item name="dataset_hint" hidden><Input /></Form.Item>
      <Form.Item name="dataset_id" label="数据集（可选）" extra={<>只读挂载到 <Typography.Text code>/data/datasets/名称</Typography.Text>，代码用环境变量 <Typography.Text code>DATASET_DIR</Typography.Text> 读取；
        {hint && !ready.some((d) => d.name === hint.split(":")[0].trim()) ? <Typography.Text type="warning">biopulse.yaml 要求的数据集 {hint} 还没有可用版本</Typography.Text> : <Link to="/datasets">管理数据集</Link>}</>}>
        <Select allowClear showSearch optionFilterProp="label" loading={datasets.isPending} placeholder="不用数据集"
          options={ready.map((d) => ({ value: d.dataset_id, label: `${datasetLabel(d)}${d.description ? ` · ${d.description}` : ""}` }))} notFoundContent="还没有处理好的数据集" /></Form.Item>
      <Form.Item name="command" label={commandOptional ? "运行命令（可选）" : "运行命令"} extra={commandOptional && "留空就用 Dockerfile 里的启动命令"}
        rules={commandOptional ? [] : [{ required: true, whitespace: true, message: "请填写运行命令" }]}><Input.TextArea autoSize={{ minRows: 1, maxRows: 5 }} style={mono} /></Form.Item>
      <Form.Item name="smoke_command" label="试跑命令（可选）" extra="先用少量数据跑几步；失败就立即停止，不浪费算力"><Input.TextArea autoSize={{ minRows: 1, maxRows: 5 }} style={mono} /></Form.Item>
      <Space size={16} wrap align="start">
        <Form.Item name="model_name" label="成功后存入模型库" rules={[MODEL_NAME_RULE]} extra="模型名称，留空就不存"><Input style={{ width: 200 }} /></Form.Item>
        <Form.Item name="model_path" label="模型位置（可选）" extra="不填会自动识别"><Input style={{ width: 160 }} placeholder="如 output" /></Form.Item>
        <Form.Item name="model_id" label="使用已有模型（可选）" extra="代码里用 MODEL_DIR 读取"><Select allowClear showSearch optionFilterProp="label" style={{ width: 190 }} loading={models.isPending}
          options={(models.data?.items ?? []).map((m) => ({ value: m.model_id, label: modelLabel(m) }))} notFoundContent="模型库里还没有训练出的模型" /></Form.Item>
      </Space>
      <Space size={16} wrap>
        <Form.Item name="gpu_gb" label="显存（GB）" rules={[{ validator: (_, v) => (v === 0 || (v >= 1 && v <= 12) ? Promise.resolve() : Promise.reject(new Error("填 0 或 1–12"))) }]}><InputNumber min={0} max={12} step={0.5} /></Form.Item>
        <Form.Item name="cpu" label="CPU（核）" rules={[{ required: true }]}><InputNumber min={1} max={8} precision={0} /></Form.Item>
        <Form.Item name="memory_gb" label="内存（GB）" rules={[{ required: true }]}><InputNumber min={2} max={16} precision={0} /></Form.Item>
        <Form.Item name="max_hours" label="最长运行（小时）" rules={[{ required: true }]}><InputNumber min={1} max={72} precision={0} /></Form.Item>
      </Space>
      <div><Typography.Text type="secondary">显存不够时会自动排队，有空位就开始；0 表示不用 GPU。</Typography.Text></div>
    </>
  );
}
const runBody = (v: Values) => ({ name: v.name, command: v.command ?? "", smoke_command: v.smoke_command || null, cpu: v.cpu, memory_gb: v.memory_gb,
  gpumem_mb: Math.round((v.gpu_gb ?? 0) * 1024), max_hours: v.max_hours, model_name: v.model_name || null, model_path: v.model_path || null, model_id: v.model_id || null,
  dataset_id: v.dataset_id || null });
const fromConfig = (p: RunPreview, command: string, gpuGb: number, model: string) => { const c = p.config; return { dataset_hint: c.dataset ?? "", dataset_id: undefined, model_name: c.model?.name ?? cleanName(model), model_path: c.model?.path ?? "", command: c.command ?? command, smoke_command: c.smoke ?? "",
  gpu_gb: c.gpumem_gb ?? gpuGb, cpu: c.cpu ?? 4, memory_gb: c.memory_gb ?? 16, max_hours: c.max_hours ?? 12 }; };

/** source = 开发环境当前文件所在目录；rerun = 用那次运行的快照 */
export function SubmitRun({ ws, file, rerun, gpuMb, button, before }: {
  ws: string | null; file?: string | null; rerun?: CodeRun; gpuMb?: number; button: ReactNode; before?: () => Promise<boolean>;
}) {
  const nav = useNavigate();
  const qc = useQueryClient();
  const [form] = Form.useForm<Values>();
  const [open, setOpen] = useState(false);
  const [dir, setDir] = useState("");
  const [busy, setBusy] = useState(false);
  const pre = useQuery({ queryKey: ["run-preview", ws, dir], enabled: open && !rerun && !!ws, retry: false, staleTime: 0, gcTime: 0,
    queryFn: async () => (await api.GET("/v1/workspaces/{workspace_id}/run-preview", { params: { path: { workspace_id: ws! }, query: { dir } } })).data as RunPreview });
  const p = pre.data;
  useEffect(() => {
    if (!p || rerun) return;
    form.setFieldsValue(fromConfig(p, guess(p, file ?? null), (gpuMb ?? 0) / 1024, dir.split("/").pop() || "model"));
  }, [p, rerun, file, gpuMb, dir, form]);
  async function show() {
    if (before && !(await before())) return;
    const d = rerun ? rerun.source_dir : file?.includes("/") ? file.slice(0, file.lastIndexOf("/")) : "";
    setDir(d); setOpen(true);
    form.setFieldsValue(rerun ? { name: rerun.name, dir: d, dataset_id: rerun.dataset_id ?? undefined, model_name: rerun.model_name ?? "", model_path: rerun.model_path ?? "", model_id: rerun.model_id ?? undefined, command: rerun.command, smoke_command: rerun.smoke_command ?? "", gpu_gb: rerun.gpumem_mb / 1024,
      cpu: rerun.cpu, memory_gb: rerun.memory_gb, max_hours: rerun.max_hours }
      : { name: defaultName(d.split("/").pop() || "训练"), dir: d });
  }
  async function submit() {
    const v = await form.validateFields();
    setBusy(true);
    try {
      const r = await api.POST("/v1/code-runs", { body: { ...runBody(v), workspace_id: ws, dir, from_run: rerun?.run_id ?? null } });
      setOpen(false); void qc.invalidateQueries({ queryKey: ["code-runs"] });
      nav(`/runs/${(r.data as { run_id: string }).run_id}`);
    } catch (e) { message.error(workspaceError(e), 8); } finally { setBusy(false); }
  }
  const tooBig = !!p && p.bytes > p.max_bytes;
  return (
    <>
      <span onClick={() => void show()}>{button}</span>
      <Modal title={rerun ? "用相同代码重新运行" : "提交正式运行"} open={open} width={640} okText="提交" cancelText="取消" confirmLoading={busy} onCancel={() => setOpen(false)} onOk={() => void submit()}
        okButtonProps={{ disabled: !rerun && (!p || pre.isFetching || tooBig || !p.files) }}>
        <Typography.Paragraph type="secondary">{rerun ? "使用那次运行保存的代码和依赖包，和现在的文件无关。" : "会把代码目录和已安装的依赖包保存成快照，在单独的 Pod 里运行；之后继续改代码、停掉开发环境或关掉页面都不影响它。"}</Typography.Paragraph>
        <Form form={form} layout="vertical" requiredMark={false}>
          <Form.Item name="name" label="名称" rules={[{ required: true, message: "请填写名称" }]}><Input maxLength={60} /></Form.Item>
          {!rerun && <>
            <Form.Item name="dir" label="代码目录" style={{ marginBottom: 8 }}><Input placeholder="空 = 整个家目录" onBlur={(e) => setDir(e.target.value.trim())} onPressEnter={(e) => setDir(e.currentTarget.value.trim())} /></Form.Item>
            <div style={{ marginBottom: 16 }}>
              {pre.isFetching ? <Spin size="small" /> : pre.isError ? <Alert type="error" showIcon message={workspaceError(pre.error)} />
                : p && <Typography.Text type={tooBig ? "danger" : "secondary"}>将提交 {p.files} 个文件，共 {fmtBytes(p.bytes)}{tooBig && "，超过 2 GB 上限，请只选代码所在的目录"}
                  {p.requirements && "；会先安装 requirements.txt"}{!!p.skipped.length && `；不包含 ${p.skipped.slice(0, 5).join("、")}${p.skipped.length > 5 ? " 等" : ""}`}
                  {!!p.skipped_links.length && `；指向目录外的链接未包含：${p.skipped_links.slice(0, 3).join("、")}`}</Typography.Text>}
            </div>
          </>}
          <RunFields commandOptional={rerun?.code.build?.mode === "dockerfile"} />
        </Form>
      </Modal>
    </>
  );
}

/** 从本地上传代码包：选文件 → 检查能不能直接在 Pod 里跑 → 确认命令和资源 */
export function UploadRun() {
  const nav = useNavigate();
  const qc = useQueryClient();
  const [form] = Form.useForm<Values & { image_id: string }>();
  const [open, setOpen] = useState(false);
  const [busy, setBusy] = useState(false);
  const [sent, setSent] = useState<{ name: string; percent: number } | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [pkg, setPkg] = useState<CodePackage | null>(null);
  const abort = useRef<AbortController | null>(null);
  const images = useQuery({ queryKey: ["workspace-images"], enabled: open, queryFn: async () => (await api.GET("/v1/workspace-images")).data as { items: WorkspaceImage[] } });
  const usable = (images.data?.items ?? []).filter((i) => i.enabled);
  const kind = pkg?.deploy.kind;
  const preferred = usable.find((i) => i.kind === kind)?.image_id;
  useEffect(() => { if (pkg && preferred && !form.getFieldValue("image_id")) form.setFieldValue("image_id", preferred); }, [pkg, preferred, form]);
  function reset() { abort.current?.abort(); abort.current = null; setSent(null); setError(null); setPkg(null); form.resetFields(); }
  async function send(file: File) {
    reset();
    if (!/\.(zip|tar|tgz|tar\.gz)$/i.test(file.name)) { setError("只支持 .zip、.tar.gz、.tar 格式的代码包"); return; }
    if (file.size > 2 * 2 ** 30) { setError("代码包超过 2 GB 上限；大数据请放到 /data/models 之类的共享目录"); return; }
    const ctl = new AbortController(); abort.current = ctl;
    setSent({ name: file.name, percent: 0 });
    try {
      const p = (await uploadBinary(`/v1/code-packages?filename=${encodeURIComponent(file.name)}`, file, (percent) => { if (!ctl.signal.aborted) setSent({ name: file.name, percent }); }, ctl.signal)) as CodePackage;
      if (ctl.signal.aborted) return;
      setPkg(p);
      const own = p.deploy.mode === "dockerfile";
      form.setFieldsValue({ name: defaultName(file.name.replace(/\.(zip|tar|tgz|tar\.gz)$/i, "").slice(0, 40)), image_id: usable.find((i) => i.kind === p.deploy.kind)?.image_id,
        ...fromConfig(p, own ? "" : guess(p, null), p.deploy.kind === "java" ? 0 : 6, file.name.replace(/\.(zip|tar|tgz|tar\.gz)$/i, "")) });
    } catch (e) { if (!ctl.signal.aborted) setError(workspaceError(e)); } finally { if (!ctl.signal.aborted) setSent(null); }
  }
  async function submit() {
    const v = await form.validateFields();
    setBusy(true);
    try {
      const r = await api.POST("/v1/code-runs", { body: { ...runBody(v), dir: "", package_id: pkg!.package_id, image_id: pkg!.deploy.mode === "dockerfile" ? null : v.image_id } });
      setOpen(false); reset(); void qc.invalidateQueries({ queryKey: ["code-runs"] });
      nav(`/runs/${(r.data as { run_id: string }).run_id}`);
    } catch (e) { message.error(workspaceError(e), 8); } finally { setBusy(false); }
  }
  const how = !pkg ? "" : pkg.deploy.mode === "direct" ? `直接用平台镜像运行${pkg.requirements ? "，会先安装 requirements.txt" : ""}`
    : pkg.deploy.mode === "dockerfile" ? `先按包里的 ${pkg.deploy.dockerfile} 构建镜像，再运行` : "先按包里的构建配置装好依赖、做成镜像，再运行";
  return (
    <>
      <Button type="primary" icon={<UploadOutlined />} onClick={() => setOpen(true)}>上传代码包</Button>
      <Modal title="从本地提交代码包" open={open} width={640} okText="提交" cancelText="取消" confirmLoading={busy} onCancel={() => { setOpen(false); reset(); }} onOk={() => void submit()}
        okButtonProps={{ disabled: !pkg || !!pkg.deploy.reason }}>
        {!pkg && <>
          <Upload.Dragger accept=".zip,.tar,.tgz,.gz" showUploadList={false} multiple={false} disabled={!!sent} beforeUpload={(f) => { void send(f); return false; }}>
            <p className="ant-upload-drag-icon"><InboxOutlined /></p>
            <p className="ant-upload-text">点击选择，或把代码包拖到这里</p>
            <p className="ant-upload-hint">.zip 或 .tar.gz，不超过 2 GB</p>
          </Upload.Dragger>
          {sent && <div style={{ marginTop: 12 }}><Typography.Text>{sent.percent < 100 ? `正在上传 ${sent.name}` : "上传完成，正在检查"}</Typography.Text><Progress percent={sent.percent} status="active" /></div>}
          {error && <Alert style={{ marginTop: 12 }} type="error" showIcon message={error} />}
          <Typography.Paragraph type="secondary" style={{ marginTop: 16, marginBottom: 4 }}>代码包要能直接在 Pod 里运行，满足一种即可：</Typography.Paragraph>
          <ul style={{ margin: 0, paddingLeft: 20, color: "rgba(0,0,0,.65)" }}>
            <li>最外层有启动文件（如 <Typography.Text code>train.py</Typography.Text>），依赖写在 <Typography.Text code>requirements.txt</Typography.Text></li>
            <li>最外层有 <Typography.Text code>Dockerfile</Typography.Text>，并用 WORKDIR 指定代码目录；需要 PyTorch 可以写 <Typography.Text code copyable>FROM 192.168.1.17:30500/notebook/python:1.0-build</Typography.Text></li>
            <li>用 <Typography.Text code>ptp.yaml</Typography.Text> 或 <Typography.Text code>biopulse.yaml</Typography.Text> 写明启动命令、依赖和资源</li>
          </ul>
          <div style={{ marginTop: 8 }}><a href="/samples/code-package-example.zip" download>下载示例代码包</a></div>
        </>}
        {pkg && <>
          <Alert style={{ marginBottom: 16 }} type={pkg.deploy.reason ? "error" : "success"} showIcon message={pkg.deploy.reason ? "这个包不能在 Pod 里运行" : "可以在 Pod 里运行"}
            description={<>{pkg.deploy.reason ?? how}<br /><Typography.Text type="secondary">{pkg.name}，{pkg.files} 个文件，共 {fmtBytes(pkg.bytes)}{!!pkg.skipped.length && `；不包含 ${pkg.skipped.slice(0, 5).join("、")}${pkg.skipped.length > 5 ? " 等" : ""}`}
              {!!pkg.skipped_links.length && `；指向包外的链接未包含：${pkg.skipped_links.slice(0, 3).join("、")}`}</Typography.Text></>}
            action={<Button size="small" onClick={reset}>换一个</Button>} />
        </>}
        <Form form={form} layout="vertical" requiredMark={false} style={{ display: pkg && !pkg.deploy.reason ? undefined : "none" }}>
          <Form.Item name="name" label="名称" rules={[{ required: true, message: "请填写名称" }]}><Input maxLength={60} /></Form.Item>
          {pkg?.deploy.mode !== "dockerfile" && <Form.Item name="image_id" label="平台镜像" rules={[{ required: !!pkg, message: "请选择镜像" }]}>
            <Select options={usable.map((i) => ({ value: i.image_id, label: i.name }))} loading={images.isPending} /></Form.Item>}
          <RunFields commandOptional={pkg?.deploy.mode === "dockerfile"} />
        </Form>
      </Modal>
    </>
  );
}

/** 用模型库里的模型推理：沿用训练那次的代码和镜像，换成推理命令 */
export function InferRun({ model, button }: { model: TrainedModel; button: ReactNode }) {
  const nav = useNavigate();
  const qc = useQueryClient();
  const [form] = Form.useForm<Values>();
  const [open, setOpen] = useState(false);
  const [busy, setBusy] = useState(false);
  const [file, setFile] = useState<File | null>(null);
  const [percent, setPercent] = useState(0);
  const abort = useRef<AbortController | null>(null);
  function show() {
    setFile(null); setPercent(0); setOpen(true);
    form.setFieldsValue({ name: defaultName(`推理 ${modelLabel(model)}`.slice(0, 44)), command: model.infer_command ?? "", gpu_gb: model.gpumem_mb / 1024, cpu: model.cpu, memory_gb: model.memory_gb });
  }
  async function submit() {
    const v = await form.validateFields();
    setBusy(true); const ctl = new AbortController(); abort.current = ctl;
    try {
      const input = file && (await uploadBinary(`/v1/run-inputs?filename=${encodeURIComponent(file.name)}`, file, setPercent, ctl.signal)) as { package_id: string } | null;
      if (ctl.signal.aborted) return;
      const r = await api.POST("/v1/code-runs", { body: { name: v.name, command: v.command, cpu: v.cpu, memory_gb: v.memory_gb, gpumem_mb: Math.round((v.gpu_gb ?? 0) * 1024), max_hours: 12,
        dir: "", from_run: model.run_id, model_id: model.model_id, input_id: input?.package_id ?? null } });
      setOpen(false); void qc.invalidateQueries({ queryKey: ["code-runs"] });
      nav(`/runs/${(r.data as { run_id: string }).run_id}`);
    } catch (e) { if (!ctl.signal.aborted) message.error(workspaceError(e), 8); } finally { setBusy(false); }
  }
  return (
    <>
      <span onClick={show}>{button}</span>
      <Modal title={`用 ${modelLabel(model)} 推理`} open={open} width={600} okText="开始推理" cancelText="取消" confirmLoading={busy} onCancel={() => { abort.current?.abort(); setOpen(false); }} onOk={() => void submit()}>
        <Typography.Paragraph type="secondary">使用训练时保存的代码和依赖，在新的 Pod 里加载这个模型。</Typography.Paragraph>
        <Form form={form} layout="vertical" requiredMark={false}>
          <Form.Item name="name" label="名称" rules={[{ required: true, message: "请填写名称" }]}><Input maxLength={60} /></Form.Item>
          <Form.Item label="输入文件（可选）" extra="代码里用环境变量 INPUT_FILE 读取，不超过 2 GB；有多个文件请打成一个压缩包">
            <Space wrap><Upload showUploadList={false} beforeUpload={(f) => { if (f.size > 2 * 2 ** 30) message.error("文件超过 2 GB 上限"); else setFile(f); return false; }}><Button icon={<UploadOutlined />} disabled={busy}>选择文件</Button></Upload>
              {file && <Typography.Text>{file.name}（{fmtBytes(file.size)}）</Typography.Text>}{file && !busy && <Button type="link" size="small" onClick={() => setFile(null)}>移除</Button>}</Space>
            {busy && file && percent < 100 && <Progress percent={percent} size="small" />}
          </Form.Item>
          <Form.Item name="command" label="推理命令" rules={[{ required: true, whitespace: true, message: "请填写推理命令" }]} extra={model.infer_command ? "模型目录在环境变量 MODEL_DIR" : "例如 python infer.py；模型目录在环境变量 MODEL_DIR。在 biopulse.yaml 里写 infer，以后会自动填好"}>
            <Input.TextArea autoSize={{ minRows: 1, maxRows: 5 }} style={{ fontFamily: "monospace" }} /></Form.Item>
          <Space size={16} wrap>
            <Form.Item name="gpu_gb" label="显存（GB）" rules={[{ validator: (_, v) => (v === 0 || (v >= 1 && v <= 12) ? Promise.resolve() : Promise.reject(new Error("填 0 或 1–12"))) }]}><InputNumber min={0} max={12} step={0.5} /></Form.Item>
            <Form.Item name="cpu" label="CPU（核）" rules={[{ required: true }]}><InputNumber min={1} max={8} precision={0} /></Form.Item>
            <Form.Item name="memory_gb" label="内存（GB）" rules={[{ required: true }]}><InputNumber min={2} max={16} precision={0} /></Form.Item>
          </Space>
        </Form>
      </Modal>
    </>
  );
}

/** 运行结束后手动存入模型库 */
export function SaveModel({ run, found, onSaved }: { run: CodeRun; found: string | null; onSaved: () => void }) {
  const [form] = Form.useForm<{ name: string; path: string }>();
  const [open, setOpen] = useState(false);
  const [busy, setBusy] = useState(false);
  async function submit() {
    const v = await form.validateFields();
    setBusy(true);
    try {
      const m = (await api.POST("/v1/code-runs/{run_id}/model", { params: { path: { run_id: run.run_id } }, body: { name: v.name, path: v.path } })).data as { name: string; version: number; existing?: boolean };
      if (m.existing) message.info(`这个模型已经存过了：${modelLabel(m)}，没有重复保存`); else message.success(`已存入模型库：${modelLabel(m)}`);
      setOpen(false); onSaved();
    }
    catch (e) { message.error(workspaceError(e), 8); } finally { setBusy(false); }
  }
  return (
    <>
      <Button size="small" onClick={() => { form.setFieldsValue({ name: run.model_name ?? cleanName(run.package_name?.replace(/\.(zip|tar|tgz|tar\.gz)$/i, "") ?? run.source_dir.split("/").pop() ?? "model"), path: run.model_path ?? found ?? "" }); setOpen(true); }}>存入模型库</Button>
      <Modal title="存入模型库" open={open} okText="保存" cancelText="取消" confirmLoading={busy} onCancel={() => setOpen(false)} onOk={() => void submit()}>
        <Form form={form} layout="vertical" requiredMark={false}>
          <Form.Item name="name" label="模型名称" extra="同名的会存成新版本" rules={[{ required: true, message: "请填写名称" }, MODEL_NAME_RULE]}><Input /></Form.Item>
          <Form.Item name="path" label="模型在结果里的位置" extra="文件或目录；目录会连同配置、词表一起保存" rules={[{ required: true, whitespace: true, message: "请填写位置" }]}><Input /></Form.Item>
        </Form>
      </Modal>
    </>
  );
}

export function RunsTable() {
  const [only, setOnly] = useState<string>();
  const q = useQuery({ queryKey: ["code-runs"], refetchInterval: 5000,
    queryFn: async () => (await api.GET("/v1/code-runs")).data as { items: CodeRun[] } });
  const items = q.data?.items ?? [];
  const names = [...new Map(items.map((r) => [r.workspace_id ?? "", r.workspace_name ?? "本地上传"])).entries()];
  return (
    <>
      {q.isError && <Alert type="warning" showIcon style={{ marginBottom: 12 }} message={workspaceError(q.error)} />}
      {names.length > 1 && <Select allowClear placeholder="全部来源" style={{ width: 200, marginBottom: 12 }} value={only} onChange={setOnly} options={names.map(([value, label]) => ({ value, label }))} />}
      <Table<CodeRun> rowKey="run_id" size="middle" loading={q.isPending} pagination={{ pageSize: 10, hideOnSinglePage: true }} scroll={{ x: "max-content" }}
        dataSource={items.filter((r) => only == null || (r.workspace_id ?? "") === only)} locale={{ emptyText: "还没有正式运行；可以上传本地的代码包，或在开发环境里写好代码后点“提交正式运行”" }} columns={[
          { title: "名称", render: (_, r) => <Link to={`/runs/${r.run_id}`}>{r.name}</Link> },
          { title: "状态", render: (_, r) => <JobStatusTag status={r.status} /> },
          { title: "结果", render: (_, r) => (r.status === "failed" ? <Typography.Text type="danger" ellipsis={{ tooltip: r.reason }} style={{ maxWidth: 320 }}>{r.reason}</Typography.Text>
            : topMetrics(r.metrics).map(([k, v]) => <Tag key={k}>{k} {fmtNum(v)}</Tag>)) },
          { title: "代码", render: (_, r) => <Typography.Text type="secondary">{runSource(r)}</Typography.Text> },
          { title: "用时", render: (_, r) => runTime(r) },
          { title: "提交", render: (_, r) => `${r.created_by} · ${new Date(r.created_at).toLocaleString()}` },
        ]} />
    </>
  );
}
