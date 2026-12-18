// 代码运行用的数据集（C-39）：分片上传 / 从服务器目录导入 → Airflow 处理 → 提交运行时挂载
import { useRef, useState } from "react";
import { Alert, Button, Card, Checkbox, Descriptions, Drawer, Form, Input, InputNumber, Modal, Progress, Radio, Space, Table, Tag, Tooltip, Typography, Upload, message } from "antd";
import { FolderOpenOutlined, InboxOutlined } from "@ant-design/icons";
import { useQuery, useQueryClient } from "@tanstack/react-query";
import { rawFetch } from "../api/client";
import type { RunDataset, RunDatasetDetail } from "../api/views";
import { useAuth } from "../auth";
import { fmtBytes } from "./runs";
import { workspaceError } from "./workspaces";

const NAME_RULE = { pattern: /^[A-Za-z0-9][\w.-]{0,59}$/, message: "字母或数字开头，只能用字母、数字、点、横线和下划线（也是挂载目录名）" };
const STATUS: Record<string, { color: string; label: string }> = {
  uploading: { color: "default", label: "上传中" }, processing: { color: "processing", label: "Airflow 处理中" },
  ready: { color: "success", label: "可用" }, failed: { color: "error", label: "处理失败" },
};
export const DatasetStatus = ({ s }: { s: string }) => <Tag color={STATUS[s]?.color ?? "default"}>{STATUS[s]?.label ?? s}</Tag>;
export const datasetLabel = (d: { name: string; version: number }) => `${d.name} v${d.version}`;

async function json<T>(path: string, init: RequestInit = {}): Promise<T> {
  const res = await rawFetch(path, { ...init, headers: { "Content-Type": "application/json", ...(init.headers ?? {}) } });
  return (await res.json()) as T;
}

export const useRunDatasets = (enabled = true) => useQuery({
  queryKey: ["run-datasets"], enabled,
  queryFn: () => json<{ items: RunDataset[]; part_bytes: number }>("/v1/run-datasets"),
  refetchInterval: (q) => (q.state.data?.items.some((d) => d.status === "processing") ? 5000 : false),
});

const relPath = (f: File) => ((f as File & { webkitRelativePath?: string }).webkitRelativePath || f.name);

/** 分片上传，已经传过的片跳过（断点续传）；同时传 3 片 */
async function uploadFiles(d: RunDatasetDetail, files: File[], onBytes: (sent: number) => void, signal: AbortSignal) {
  const have = d.uploaded ?? {};
  const jobs: { file: File; path: string; n: number; start: number; end: number }[] = [];
  let sent = 0;
  for (const f of files) {
    const path = d.files.find((x) => x.path === relPath(f) && x.size === f.size)?.path;
    if (!path) continue;
    const parts = Math.max(1, Math.ceil(f.size / d.part_bytes));
    for (let n = 1; n <= parts; n++) {
      const start = (n - 1) * d.part_bytes, end = Math.min(f.size, n * d.part_bytes);
      if (have[path]?.includes(n)) sent += end - start; else jobs.push({ file: f, path, n, start, end });
    }
  }
  onBytes(sent);
  let next = 0;
  const worker = async () => {
    while (next < jobs.length && !signal.aborted) {
      const j = jobs[next++];
      for (let attempt = 1; ; attempt++) {
        try {
          await rawFetch(`/v1/run-datasets/${d.dataset_id}/parts/${j.n}?path=${encodeURIComponent(j.path)}`, {
            method: "PUT", body: j.file.slice(j.start, j.end), signal, headers: { "Content-Type": "application/octet-stream" } });
          break;
        } catch (e) { if (signal.aborted || attempt >= 3) throw e; await new Promise((r) => setTimeout(r, 2000 * attempt)); }
      }
      sent += j.end - j.start; onBytes(sent);
    }
  };
  await Promise.all([worker(), worker(), worker()]);
  if (signal.aborted) throw new Error("已取消");
}

/** 新建数据集（或给上传到一半的继续传）：选文件 / 文件夹，或填服务器上的目录 */
export function NewDataset({ resume, button }: { resume?: RunDataset; button: React.ReactNode }) {
  const qc = useQueryClient();
  const [open, setOpen] = useState(false);
  const [form] = Form.useForm<{ name: string; description?: string; source: "upload" | "server" | "hf"; source_path?: string; dedupe: boolean; val_pct: number;
    to_jsonl: boolean; revision?: string; include?: string }>();
  const source = Form.useWatch("source", form) ?? "upload";
  const [files, setFiles] = useState<File[]>([]);
  const [progress, setProgress] = useState<{ sent: number; total: number } | null>(null);
  const [error, setError] = useState<string | null>(null);
  const abort = useRef<AbortController | null>(null);
  const busy = !!progress;
  const total = files.reduce((a, f) => a + f.size, 0);
  const pick = (list: File[]) => setFiles((old) => {
    const seen = new Set(old.map(relPath));
    return [...old, ...list.filter((f) => !seen.has(relPath(f)) && !relPath(f).split("/").some((x) => x.startsWith(".")))];
  });
  const close = () => { abort.current?.abort(); setOpen(false); setFiles([]); setProgress(null); setError(null); form.resetFields(); };

  async function submit() {
    setError(null);
    try {
      let d: RunDatasetDetail;
      if (resume) {
        d = await json<RunDatasetDetail>(`/v1/run-datasets/${resume.dataset_id}`);
        const want = new Map(d.files.map((f) => [f.path, f.size]));
        const missing = d.files.filter((x) => !files.some((f) => relPath(f) === x.path && f.size === x.size));
        if (missing.length) { setError(`请选择和第一次相同的文件，还缺：${missing.slice(0, 3).map((x) => x.path).join("、")}${missing.length > 3 ? " 等" : ""}`); return; }
        setFiles(files.filter((f) => want.get(relPath(f)) === f.size));
      } else {
        const v = await form.validateFields();
        if (v.source === "upload" && !files.length) { setError("请先选择文件或文件夹"); return; }
        d = await json<RunDatasetDetail>("/v1/run-datasets", { method: "POST", body: JSON.stringify({
          name: v.name, description: v.description || null, source: v.source, source_path: v.source_path?.trim() || null,
          files: v.source === "upload" ? files.map((f) => ({ path: relPath(f), size: f.size })) : [],
          options: { dedupe: v.dedupe, val_ratio: (v.val_pct ?? 0) / 100, to_jsonl: !!v.to_jsonl,
            ...(v.source === "hf" ? { revision: v.revision?.trim() || null, include: (v.include ?? "").split("\n").map((x) => x.trim()).filter(Boolean) } : {}) } }) });
      }
      if (d.source === "upload") {
        const ctl = new AbortController(); abort.current = ctl;
        const size = d.files.reduce((a, f) => a + f.size, 0);
        setProgress({ sent: 0, total: size });
        await uploadFiles(d, files, (sent) => setProgress({ sent, total: size }), ctl.signal);
        await json(`/v1/run-datasets/${d.dataset_id}/process`, { method: "POST" });
      }
      message.success(`${datasetLabel(d)} 已提交给 Airflow 处理`);
      void qc.invalidateQueries({ queryKey: ["run-datasets"] });
      close();
    } catch (e) {
      setError(`${workspaceError(e)}${!resume && form.getFieldValue("source") === "upload" ? "。已经传上去的部分会保留，可以在列表里点“继续上传”" : ""}`);
      void qc.invalidateQueries({ queryKey: ["run-datasets"] });
      setProgress(null);
    }
  }
  const dirInput = useRef<HTMLInputElement>(null);
  return (
    <>
      <span onClick={() => setOpen(true)}>{button}</span>
      <Modal title={resume ? `继续上传 ${datasetLabel(resume)}` : "新建数据集"} open={open} width={680} onCancel={close} maskClosable={!busy}
        okText={busy ? "上传中…" : source !== "upload" && !resume ? "提交处理" : "上传并处理"} cancelText={busy ? "取消上传" : "取消"} okButtonProps={{ loading: busy }} onOk={() => void submit()}>
        <Typography.Paragraph type="secondary">
          {source === "hf" && !resume ? "由 Airflow 在 17 号机上从 HuggingFace 镜像（hf-mirror.com）下载，" : "文件先分片传到对象存储，再由 Airflow 在 17 号机上"}解压、清洗、去重、切分，结果放在数据盘上。
          提交运行时选这个数据集，代码从 <Typography.Text code>DATASET_DIR</Typography.Text> 读取。{source === "upload" || resume ? "上传中断了可以继续传，已传的部分不会重传。" : ""}
        </Typography.Paragraph>
        <Form form={form} layout="vertical" requiredMark={false} disabled={busy} initialValues={{ source: "upload", dedupe: true, val_pct: 0, to_jsonl: false }}>
          {!resume && <>
            <Space size={16} align="start" wrap>
              <Form.Item name="name" label="名称" rules={[{ required: true, message: "请填写名称" }, NAME_RULE]} extra="同名再建一次就是新版本" style={{ width: 260 }}><Input placeholder="如 chat-corpus" /></Form.Item>
              <Form.Item name="description" label="说明（可选）" style={{ width: 340 }}><Input maxLength={500} /></Form.Item>
            </Space>
            <Form.Item name="source" label="数据来源">
              <Radio.Group options={[{ value: "upload", label: "从本机上传" }, { value: "server", label: "服务器上已有的目录" }, { value: "hf", label: "HuggingFace" }]} optionType="button"
                onChange={() => form.setFieldValue("source_path", undefined)} />
            </Form.Item>
            {source === "server" && <Form.Item name="source_path" label="17 号机 /data/models 下的路径" rules={[{ required: true, message: "请填写路径" }]}
              extra="可以是目录、单个文件或压缩包，例如 datasets/minimind；适合几十 GB 以上、已经拷到服务器上的数据"><Input addonBefore="/data/models/" /></Form.Item>}
            {source === "hf" && <>
              <Form.Item name="source_path" label="HuggingFace 数据集" rules={[{ required: true, message: "请填写数据集名称或网址" }]}
                extra="网址里带分支和子目录（…/tree/main/data）时，会自动填到下面"><Input placeholder="组织/名称，如 stanfordnlp/imdb，或 https://huggingface.co/datasets/组织/名称" /></Form.Item>
              <Space size={16} align="start" wrap>
                <Form.Item name="revision" label="分支 / 标签（可选）" style={{ width: 200 }}><Input placeholder="main" /></Form.Item>
                <Form.Item name="include" label="只下载部分（可选，每行一个）" style={{ width: 400 }} extra="目录、文件或通配符，如 data/train-*.parquet；不填 = 整个数据集">
                  <Input.TextArea autoSize={{ minRows: 1, maxRows: 4 }} placeholder="data/train-*.parquet" /></Form.Item>
              </Space>
            </>}
            <Space size={24} wrap>
              <Form.Item name="dedupe" valuePropName="checked" style={{ marginBottom: 8 }}><Checkbox>去掉重复的行和图片</Checkbox></Form.Item>
              <Form.Item name="to_jsonl" valuePropName="checked" style={{ marginBottom: 8 }}><Checkbox>parquet 转成 jsonl</Checkbox></Form.Item>
              <Form.Item name="val_pct" label="切出验证集" style={{ marginBottom: 8 }} extra="0 = 不切分；否则输出 train/ 和 val/ 两个目录">
                <InputNumber min={0} max={50} step={5} addonAfter="%" style={{ width: 120 }} /></Form.Item>
            </Space>
          </>}
          {(resume || source === "upload") && <>
            <Upload.Dragger multiple showUploadList={false} disabled={busy} beforeUpload={(_, list) => { pick(list); return Upload.LIST_IGNORE; }}>
              <p className="ant-upload-drag-icon"><InboxOutlined /></p>
              <p className="ant-upload-text">点击选择文件，或拖到这里</p>
              <p className="ant-upload-hint">jsonl / csv / tsv / txt / 图片 / zip / tar.gz，单个文件不限大小</p>
            </Upload.Dragger>
            <input ref={dirInput} type="file" multiple style={{ display: "none" }} {...{ webkitdirectory: "" }}
              onChange={(e) => { pick(Array.from(e.target.files ?? [])); e.target.value = ""; }} />
            <Space style={{ marginTop: 8 }}>
              <Button size="small" icon={<FolderOpenOutlined />} disabled={busy} onClick={() => dirInput.current?.click()}>选择整个文件夹</Button>
              {!!files.length && <Typography.Text type="secondary">{files.length} 个文件，共 {fmtBytes(total)}</Typography.Text>}
              {!!files.length && !busy && <Button size="small" type="link" onClick={() => setFiles([])}>清空</Button>}
            </Space>
          </>}
        </Form>
        {progress && <div style={{ marginTop: 12 }}><Typography.Text>正在上传 {fmtBytes(progress.sent)} / {fmtBytes(progress.total)}</Typography.Text>
          <Progress percent={progress.total ? Math.floor((progress.sent / progress.total) * 100) : 100} status="active" /></div>}
        {error && <Alert style={{ marginTop: 12 }} type="error" showIcon message={error} />}
      </Modal>
    </>
  );
}

const HF_SITE = "https://huggingface.co/datasets/";

/** 来源：本机上传 / 服务器目录 / HuggingFace（带分支和筛选） */
function SourceText({ d, short }: { d: RunDataset; short?: boolean }) {
  if (d.source === "server") return short ? <Typography.Text code>/data/models/{d.source_path}</Typography.Text> : <>服务器目录 /data/models/{d.source_path}</>;
  if (d.source === "hf") {
    const rev = d.options.revision && d.options.revision !== "main" ? `@${d.options.revision}` : "";
    const inc = d.options.include?.length ? `（只要 ${d.options.include.join("、")}）` : "";
    return <>{!short && "HuggingFace "}<Typography.Link href={`${HF_SITE}${d.source_path}`} target="_blank" rel="noreferrer">{d.source_path}{rev}</Typography.Link>{inc}</>;
  }
  return <>{short ? `${d.files.length} 个文件 · ${fmtBytes(d.bytes)}` : `本机上传 ${d.files.length} 个文件，共 ${fmtBytes(d.bytes)}`}</>;
}

const STAT_LABELS: [string, string][] = [
  ["rows_in", "读入行数"], ["rows_out", "保留行数"], ["train_rows", "训练集行数"], ["val_rows", "验证集行数"], ["duplicates", "重复行"],
  ["invalid", "无效行"], ["empty", "空行"], ["images", "图片"], ["images_dup", "重复图片"], ["images_invalid", "无效图片"], ["other_files", "其他文件"],
  ["parquet_rows", "parquet 行数"], ["converted", "转成 jsonl 的 parquet"],
];

function DatasetDrawer({ id, onClose }: { id: string; onClose: () => void }) {
  const q = useQuery({ queryKey: ["run-dataset", id], queryFn: () => json<RunDatasetDetail>(`/v1/run-datasets/${id}`),
    refetchInterval: (x) => (x.state.data?.status === "processing" ? 5000 : false) });
  const d = q.data;
  const s = (d?.stats ?? {}) as Record<string, number>;
  return (
    <Drawer open width={760} title={d ? `数据集 ${datasetLabel(d)}` : "数据集"} onClose={onClose}>
      {d && <Space direction="vertical" style={{ width: "100%" }} size="large">
        {d.status === "failed" && <Alert type="error" showIcon message="处理失败" description={<pre style={{ whiteSpace: "pre-wrap", margin: 0 }}>{d.reason}</pre>} />}
        {d.status === "processing" && <Alert type="info" showIcon message="Airflow 正在处理" description={`DAG prepare_run_dataset，运行 ID ${d.dag_run_id}；可以关掉页面`} />}
        <Descriptions bordered size="small" column={2} items={[
          { key: "s", label: "状态", children: <DatasetStatus s={d.status} /> },
          { key: "c", label: "创建", children: `${d.created_by} · ${new Date(d.created_at).toLocaleString()}` },
          { key: "f", label: "来源", span: 2, children: <SourceText d={d} /> },
          { key: "o", label: "处理选项", span: 2, children: [d.options.dedupe ? "去重" : "不去重", d.options.val_ratio ? `切出 ${Math.round(d.options.val_ratio * 100)}% 验证集` : "不切分",
            ...(d.options.to_jsonl ? ["parquet 转 jsonl"] : [])].join(" · ") },
          ...(d.status === "ready" ? [{ key: "m", label: "运行时位置", span: 2, children: <><Typography.Text code copyable>{d.mount}</Typography.Text>（环境变量 <Typography.Text code>DATASET_DIR</Typography.Text>）
            {d.manifest?.layout === "split" && <>，下面是 <Typography.Text code>train/</Typography.Text> 和 <Typography.Text code>val/</Typography.Text></>}</> },
          { key: "y", label: "biopulse.yaml", span: 2, children: <Typography.Text code copyable>{`dataset: ${d.name}`}</Typography.Text> }] : []),
          ...(d.finished_at && d.started_at ? [{ key: "t", label: "处理用时", children: `${d.manifest?.seconds ?? Math.round((new Date(d.finished_at).getTime() - new Date(d.started_at).getTime()) / 1000)} 秒` }] : []),
          ...(s.bytes_out != null ? [{ key: "b", label: "处理后大小", children: fmtBytes(s.bytes_out) }] : []),
        ]} />
        {d.stats && <Card size="small" title="处理结果">
          <Space wrap size={[8, 8]}>{STAT_LABELS.filter(([k]) => s[k]).map(([k, l]) => <Tag key={k}>{l} {s[k].toLocaleString()}</Tag>)}
            {Object.entries((d.stats.formats ?? {}) as Record<string, number>).map(([k, v]) => <Tag key={k} color="blue">{k} × {v}</Tag>)}</Space>
        </Card>}
        {!!d.manifest?.samples.length && <Card size="small" title="样例">
          {d.manifest.samples.map((x) => <div key={x.path} style={{ marginBottom: 8 }}><Typography.Text type="secondary">{x.path}</Typography.Text>
            <pre style={{ fontSize: 12, background: "#fafafa", padding: 8, margin: 0, whiteSpace: "pre-wrap", wordBreak: "break-all" }}>{x.lines.join("\n")}</pre></div>)}
        </Card>}
        {!!d.manifest?.files.length && <Card size="small" title={`文件（${d.manifest.files_total} 个输入）`}>
          <Table size="small" rowKey="path" pagination={{ pageSize: 10, hideOnSinglePage: true, size: "small" }} dataSource={d.manifest.files} columns={[
            { title: "路径", dataIndex: "path", render: (v: string) => <span style={{ wordBreak: "break-all" }}>{v}</span> },
            { title: "行数 / 张数", align: "right", render: (_: unknown, f) => (f.rows ?? f.count)?.toLocaleString() ?? "—" },
            { title: "大小", dataIndex: "bytes", align: "right", render: (v?: number) => (v != null ? fmtBytes(v) : "—") }]} />
        </Card>}
      </Space>}
    </Drawer>
  );
}

/** 数据集页的“代码运行数据集”标签 */
export function RunDatasetList() {
  const { claims } = useAuth();
  const qc = useQueryClient();
  const list = useRunDatasets();
  const [open, setOpen] = useState<string | null>(null);
  const remove = (d: RunDataset) => Modal.confirm({ title: `删除 ${datasetLabel(d)}？`, content: "17 号机上处理好的文件会一起删除，不能恢复；已经结束的运行不受影响。",
    okText: "删除", okButtonProps: { danger: true }, cancelText: "取消",
    onOk: async () => { try { await rawFetch(`/v1/run-datasets/${d.dataset_id}`, { method: "DELETE" }); void qc.invalidateQueries({ queryKey: ["run-datasets"] }); }
      catch (e) { message.error(workspaceError(e), 8); } } });
  const retry = async (d: RunDataset) => { try { await rawFetch(`/v1/run-datasets/${d.dataset_id}/process`, { method: "POST" }); void qc.invalidateQueries({ queryKey: ["run-datasets"] }); }
    catch (e) { message.error(workspaceError(e), 8); } };
  const mine = (d: RunDataset) => d.created_by === claims?.sub || !!claims?.roles?.includes("admin");
  return (
    <>
      <Card styles={{ body: { padding: 0 } }} title={<Typography.Text type="secondary" style={{ fontWeight: "normal" }}>上传代码运行时选用：大数据经 Airflow 处理后放在 17 号机数据盘，只读挂载到运行的 Pod</Typography.Text>}
        extra={<NewDataset button={<Button type="primary">新建数据集</Button>} />}>
        <Table rowKey="dataset_id" loading={list.isLoading} dataSource={list.data?.items ?? []} scroll={{ x: 900 }}
          onRow={(r) => ({ onClick: () => setOpen(r.dataset_id), style: { cursor: "pointer" } })} columns={[
            { title: "数据集", render: (_: unknown, d: RunDataset) => <Space direction="vertical" size={0}><b>{datasetLabel(d)}</b>
              {d.description && <Typography.Text type="secondary" style={{ fontSize: 12 }}>{d.description}</Typography.Text>}</Space> },
            { title: "状态", dataIndex: "status", render: (v: string, d: RunDataset) => d.status === "failed" ? <Tooltip title={d.reason}><span><DatasetStatus s={v} /></span></Tooltip> : <DatasetStatus s={v} /> },
            { title: "来源", render: (_: unknown, d: RunDataset) => <SourceText d={d} short /> },
            { title: "保留", render: (_: unknown, d: RunDataset) => { const s = (d.stats ?? {}) as Record<string, number>;
              if (!d.stats) return "—";
              const img = (s.images ?? 0) - (s.images_dup ?? 0) - (s.images_invalid ?? 0);
              return [s.rows_out ? `${s.rows_out.toLocaleString()} 行` : "", img ? `${img.toLocaleString()} 张图` : "", s.other_files ? `${s.other_files} 个其他文件` : ""].filter(Boolean).join(" · ") || "—"; } },
            { title: "创建", render: (_: unknown, d: RunDataset) => <Space direction="vertical" size={0}>{d.created_by}<Typography.Text type="secondary" style={{ fontSize: 12 }}>{new Date(d.created_at).toLocaleString()}</Typography.Text></Space> },
            { title: "", width: 170, render: (_: unknown, d: RunDataset) => <Space onClick={(e) => e.stopPropagation()}>
              {d.status === "uploading" && d.created_by === claims?.sub && <NewDataset resume={d} button={<Button size="small">继续上传</Button>} />}
              {d.status === "failed" && mine(d) && <Button size="small" onClick={() => void retry(d)}>重新处理</Button>}
              {d.status !== "processing" && mine(d) && <Button size="small" danger type="text" onClick={() => remove(d)}>删除</Button>}
            </Space> },
          ]} />
      </Card>
      {open && <DatasetDrawer id={open} onClose={() => setOpen(null)} />}
    </>
  );
}
