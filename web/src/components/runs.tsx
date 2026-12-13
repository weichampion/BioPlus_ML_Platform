// 正式运行（C-35）：提交对话框、运行列表
import { useEffect, useState, type ReactNode } from "react";
import { Alert, Form, Input, InputNumber, Modal, Select, Space, Spin, Table, Tag, Typography, message } from "antd";
import { useQuery, useQueryClient } from "@tanstack/react-query";
import { Link, useNavigate } from "react-router-dom";
import { api } from "../api/client";
import type { CodeRun, RunPreview } from "../api/views";
import { fmtDuration } from "./TrainingProgress";
import { JobStatusTag } from "./ui";
import { workspaceError } from "./workspaces";

export const fmtBytes = (n: number) => (n < 1024 ? `${n} B` : n < 2 ** 20 ? `${(n / 1024).toFixed(0)} KB` : n < 2 ** 30 ? `${(n / 2 ** 20).toFixed(1)} MB` : `${(n / 2 ** 30).toFixed(2)} GB`);
export const isActive = (r: Pick<CodeRun, "status">) => r.status === "queued" || r.status === "running";
/** 各框架自动打印的辅助数值，不是用户关心的结果 */
const NOISE = /^(t|epoch|step|learning_rate|lr|grad_norm|total_flos|.*(_runtime|_per_second|_flos))$/;
export const isResult = (k: string) => !NOISE.test(k);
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

type Values = { name: string; dir: string; command: string; smoke_command?: string; gpu_gb: number; cpu: number; memory_gb: number; max_hours: number };
const guess = (p: RunPreview, file: string | null) => {
  const name = file?.split("/").pop();
  const entry = name && p.entries.includes(name) && /\.(py|ipynb|sh)$/.test(name) ? name : ["train.py", "main.py"].find((e) => p.entries.includes(e));
  if (!entry) return "";
  const q = /^[\w.-]+$/.test(entry) ? entry : `'${entry}'`;
  return entry.endsWith(".ipynb") ? `ipython --colors=NoColor ${q}` : entry.endsWith(".sh") ? `bash ${q}` : `python -u ${q}`;
};

/** source = 开发环境当前文件所在目录；rerun = 用那次运行的快照 */
export function SubmitRun({ ws, file, rerun, gpuMb, button, before }: {
  ws: string; file?: string | null; rerun?: CodeRun; gpuMb?: number; button: ReactNode; before?: () => Promise<boolean>;
}) {
  const nav = useNavigate();
  const qc = useQueryClient();
  const [form] = Form.useForm<Values>();
  const [open, setOpen] = useState(false);
  const [dir, setDir] = useState("");
  const [busy, setBusy] = useState(false);
  const pre = useQuery({ queryKey: ["run-preview", ws, dir], enabled: open && !rerun, retry: false, staleTime: 0, gcTime: 0,
    queryFn: async () => (await api.GET("/v1/workspaces/{workspace_id}/run-preview", { params: { path: { workspace_id: ws }, query: { dir } } })).data as RunPreview });
  const p = pre.data;
  useEffect(() => {
    if (!p || rerun) return;
    const c = p.config;
    form.setFieldsValue({ command: c.command ?? guess(p, file ?? null), smoke_command: c.smoke ?? "",
      gpu_gb: c.gpumem_gb ?? (gpuMb ?? 0) / 1024, cpu: c.cpu ?? 4, memory_gb: c.memory_gb ?? 16, max_hours: c.max_hours ?? 12 });
  }, [p, rerun, file, gpuMb, form]);
  async function show() {
    if (before && !(await before())) return;
    const d = rerun ? rerun.source_dir : file?.includes("/") ? file.slice(0, file.lastIndexOf("/")) : "";
    setDir(d); setOpen(true);
    form.setFieldsValue(rerun ? { name: rerun.name, dir: d, command: rerun.command, smoke_command: rerun.smoke_command ?? "", gpu_gb: rerun.gpumem_mb / 1024,
      cpu: rerun.cpu, memory_gb: rerun.memory_gb, max_hours: rerun.max_hours }
      : { name: `${d.split("/").pop() || "训练"} ${new Date().toLocaleString("zh-CN", { month: "numeric", day: "numeric", hour: "2-digit", minute: "2-digit" })}`, dir: d });
  }
  async function submit() {
    const v = await form.validateFields();
    setBusy(true);
    try {
      const r = await api.POST("/v1/code-runs", { body: { name: v.name, workspace_id: ws, dir, from_run: rerun?.run_id ?? null, command: v.command,
        smoke_command: v.smoke_command || null, cpu: v.cpu, memory_gb: v.memory_gb, gpumem_mb: Math.round((v.gpu_gb ?? 0) * 1024), max_hours: v.max_hours } });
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
        <Typography.Paragraph type="secondary">{rerun ? "使用那次运行保存的代码和依赖包，和开发环境里现在的文件无关。" : "会把代码目录和已安装的依赖包保存成快照，在单独的 Pod 里运行；之后继续改代码、停掉开发环境或关掉页面都不影响它。"}</Typography.Paragraph>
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
          <Form.Item name="command" label="运行命令" rules={[{ required: true, whitespace: true, message: "请填写运行命令" }]}><Input.TextArea autoSize={{ minRows: 1, maxRows: 5 }} style={{ fontFamily: "monospace" }} /></Form.Item>
          <Form.Item name="smoke_command" label="试跑命令（可选）" extra="先用少量数据跑几步；失败就立即停止，不浪费算力"><Input.TextArea autoSize={{ minRows: 1, maxRows: 5 }} style={{ fontFamily: "monospace" }} /></Form.Item>
          <Space size={16} wrap>
            <Form.Item name="gpu_gb" label="显存（GB）" rules={[{ validator: (_, v) => (v === 0 || (v >= 1 && v <= 12) ? Promise.resolve() : Promise.reject(new Error("填 0 或 1–12"))) }]}><InputNumber min={0} max={12} step={0.5} /></Form.Item>
            <Form.Item name="cpu" label="CPU（核）" rules={[{ required: true }]}><InputNumber min={1} max={8} precision={0} /></Form.Item>
            <Form.Item name="memory_gb" label="内存（GB）" rules={[{ required: true }]}><InputNumber min={2} max={16} precision={0} /></Form.Item>
            <Form.Item name="max_hours" label="最长运行（小时）" rules={[{ required: true }]}><InputNumber min={1} max={72} precision={0} /></Form.Item>
          </Space>
          <div><Typography.Text type="secondary">显存不够时会自动排队，有空位就开始；0 表示不用 GPU。</Typography.Text></div>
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
  const names = [...new Map(items.map((r) => [r.workspace_id, r.workspace_name])).entries()];
  return (
    <>
      {q.isError && <Alert type="warning" showIcon style={{ marginBottom: 12 }} message={workspaceError(q.error)} />}
      {names.length > 1 && <Select allowClear placeholder="全部开发环境" style={{ width: 200, marginBottom: 12 }} value={only} onChange={setOnly} options={names.map(([value, label]) => ({ value, label }))} />}
      <Table<CodeRun> rowKey="run_id" size="middle" loading={q.isPending} pagination={{ pageSize: 10, hideOnSinglePage: true }} scroll={{ x: "max-content" }}
        dataSource={items.filter((r) => !only || r.workspace_id === only)} locale={{ emptyText: "还没有正式运行；在开发环境里写好代码后，点“提交正式运行”" }} columns={[
          { title: "名称", render: (_, r) => <Link to={`/runs/${r.run_id}`}>{r.name}</Link> },
          { title: "状态", render: (_, r) => <JobStatusTag status={r.status} /> },
          { title: "结果", render: (_, r) => (r.status === "failed" ? <Typography.Text type="danger" ellipsis={{ tooltip: r.reason }} style={{ maxWidth: 320 }}>{r.reason}</Typography.Text>
            : topMetrics(r.metrics).map(([k, v]) => <Tag key={k}>{k} {fmtNum(v)}</Tag>)) },
          { title: "代码", render: (_, r) => <Typography.Text type="secondary">{r.workspace_name} / {r.source_dir || "家目录"}</Typography.Text> },
          { title: "用时", render: (_, r) => runTime(r) },
          { title: "提交", render: (_, r) => `${r.created_by} · ${new Date(r.created_at).toLocaleString()}` },
        ]} />
    </>
  );
}
