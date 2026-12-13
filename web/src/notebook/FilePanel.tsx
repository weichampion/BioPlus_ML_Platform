// 开发环境的文件列表：新建笔记本、上传、下载、重命名、删除
import { useState } from "react";
import { Button, Card, Dropdown, Empty, Input, Modal, Space, Spin, Tooltip, Typography, Upload, message } from "antd";
import { ArrowUpOutlined, CodeOutlined, FileOutlined, FolderOutlined, MoreOutlined, PlusOutlined, ReloadOutlined, UploadOutlined } from "@ant-design/icons";
import { useQuery } from "@tanstack/react-query";
import type { WorkspaceKind } from "../api/views";
import { workspaceError } from "../components/workspaces";
import { type FileEntry, files, isNotebook, join } from "./files";
import { closeSession, emptyNotebook } from "./session";

const MAX_UPLOAD_MB = 100;
const toBase64 = (f: Blob) => new Promise<string>((ok, bad) => { const r = new FileReader(); r.onload = () => ok((r.result as string).split(",")[1] ?? ""); r.onerror = () => bad(r.error); r.readAsDataURL(f); });

export function FilePanel({ ws, kind, current, onOpen }: { ws: string; kind: WorkspaceKind; current: string | null; onOpen: (path: string | null) => void }) {
  const [dir, setDir] = useState(current?.includes("/") ? current.slice(0, current.lastIndexOf("/")) : "");
  const [name, setName] = useState<{ title: string; value: string; done: (v: string) => Promise<void> } | null>(null);
  const [busy, setBusy] = useState(false);
  const q = useQuery({ queryKey: ["ws-files", ws, dir], queryFn: () => files.list(ws, dir), refetchInterval: 10_000, retry: 1 });
  const list = [...(q.data ?? [])].sort((a, b) => Number(b.type === "directory") - Number(a.type === "directory") || a.name.localeCompare(b.name, "zh"));
  async function run(f: () => Promise<void>) {
    setBusy(true);
    try { await f(); await q.refetch(); } catch (e) { message.error(workspaceError(e), 8); } finally { setBusy(false); }
  }
  const taken = (n: string) => list.some((f) => f.name === n);
  const create = () => setName({ title: "新建笔记本", value: "未命名", done: async (v) => {
    const n = isNotebook(v) ? v : `${v}.ipynb`;
    if (taken(n)) throw new Error(`已经有 ${n} 了`);
    await files.write(ws, join(dir, n), "notebook", "json", emptyNotebook(kind)); onOpen(join(dir, n));
  } });
  const rename = (f: FileEntry) => setName({ title: `重命名 ${f.name}`, value: f.name, done: async (v) => {
    if (v === f.name) return;
    if (taken(v)) throw new Error(`已经有 ${v} 了`);
    await closeSession(ws, f.path, { shutdown: isNotebook(f.path) }); await files.rename(ws, f.path, join(dir, v));
    if (current === f.path) onOpen(join(dir, v));
  } });
  const remove = (f: FileEntry) => Modal.confirm({ title: `删除 ${f.name}？`, content: "这是共用环境，删除后其他人也看不到，且不能恢复。", okText: "删除", okButtonProps: { danger: true }, cancelText: "取消",
    onOk: () => run(async () => { await closeSession(ws, f.path, { saveFirst: false, shutdown: isNotebook(f.path) }); if (current === f.path) onOpen(null); await files.remove(ws, f.path); }) });
  async function download(f: FileEntry) {
    const bytes = isNotebook(f.path) ? JSON.stringify((await files.read(ws, f.path, "notebook")).content, null, 1)
      : await (await fetch(`data:application/octet-stream;base64,${((await files.read(ws, f.path, "base64")).content as string).replace(/\s/g, "")}`)).blob();
    const a = document.createElement("a"), url = URL.createObjectURL(new Blob([bytes])); a.href = url; a.download = f.name; a.click(); URL.revokeObjectURL(url);
  }
  async function upload(file: File) {
    if (file.size > MAX_UPLOAD_MB * 2 ** 20) { message.error(`${file.name} 超过 ${MAX_UPLOAD_MB} MB，请在代码里下载到环境中`); return; }
    if (taken(file.name)) { message.error(`已经有 ${file.name} 了，请先改名`); return; }
    await run(async () => {
      const raw = await toBase64(file);
      await files.write(ws, join(dir, file.name), "file", "base64", raw); message.success(`已上传 ${file.name}`);
    });
  }
  const submit = async () => {
    const v = name!.value.trim();
    if (!v || v.includes("/") || v.startsWith(".")) { message.error("名称不能为空、不能含 / 或以 . 开头"); return; }
    setBusy(true);
    try { await name!.done(v); setName(null); await q.refetch(); } catch (e) { message.error(e instanceof Error && e.message.startsWith("已经有") ? e.message : workspaceError(e), 8); } finally { setBusy(false); }
  };
  return (
    <Card size="small" title="文件" extra={<Space size={0}>
      <Tooltip title="新建笔记本"><Button type="text" size="small" aria-label="新建笔记本" icon={<PlusOutlined />} onClick={create} /></Tooltip>
      <Upload showUploadList={false} multiple beforeUpload={(f) => { void upload(f); return false; }}><Tooltip title={`上传文件（≤ ${MAX_UPLOAD_MB} MB）`}><Button type="text" size="small" aria-label="上传文件" loading={busy && !name} icon={<UploadOutlined />} /></Tooltip></Upload>
      <Tooltip title="刷新"><Button type="text" size="small" aria-label="刷新" icon={<ReloadOutlined />} onClick={() => void q.refetch()} /></Tooltip>
    </Space>} styles={{ body: { padding: 6, maxHeight: "70vh", overflow: "auto" } }}>
      {dir && <div className="nb-file"><ArrowUpOutlined /><button onClick={() => setDir(dir.includes("/") ? dir.slice(0, dir.lastIndexOf("/")) : "")}>上一级（{dir}）</button></div>}
      {q.isPending && <Spin style={{ display: "block", margin: 16 }} />}
      {q.isError && <Typography.Text type="danger">{workspaceError(q.error)}</Typography.Text>}
      {q.isSuccess && !list.length && <Empty image={Empty.PRESENTED_IMAGE_SIMPLE} description="没有文件" />}
      {list.map((f) => (
        <div key={f.path} className={`nb-file${f.path === current ? " on" : ""}`}>
          {f.type === "directory" ? <FolderOutlined /> : isNotebook(f.path) ? <CodeOutlined style={{ color: "#2f54eb" }} /> : <FileOutlined />}
          <button title={f.name} onClick={() => (f.type === "directory" ? setDir(f.path) : onOpen(f.path))}>{f.name}</button>
          <Dropdown trigger={["click"]} menu={{ items: [
            ...(f.type === "directory" ? [] : [{ key: "dl", label: "下载", onClick: () => void run(() => download(f)) }]),
            { key: "rn", label: "重命名", onClick: () => rename(f) }, { key: "rm", label: "删除", danger: true, onClick: () => remove(f) }] }}>
            <Button type="text" size="small" aria-label={`${f.name} 的操作`} icon={<MoreOutlined />} />
          </Dropdown>
        </div>
      ))}
      <Modal open={!!name} title={name?.title} okText="确定" cancelText="取消" confirmLoading={busy} onOk={submit} onCancel={() => setName(null)} destroyOnClose>
        <Input autoFocus aria-label="名称" value={name?.value} onChange={(e) => setName({ ...name!, value: e.target.value })} onPressEnter={submit} />
      </Modal>
    </Card>
  );
}
