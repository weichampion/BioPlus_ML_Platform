// 查看 / 修改普通文本文件（.py、.txt、.json…）
import { useEffect, useState } from "react";
import { Alert, Button, Card, Space, Spin, Typography, message } from "antd";
import CodeMirror, { EditorView } from "@uiw/react-codemirror";
import { java } from "@codemirror/lang-java";
import { python } from "@codemirror/lang-python";
import { workspaceError } from "../components/workspaces";
import { files } from "./files";

export function TextFile({ ws, path, onDirty }: { ws: string; path: string; onDirty: (d: boolean) => void }) {
  const [text, setText] = useState<string | null>(null);
  const [saved, setSaved] = useState("");
  const [mtime, setMtime] = useState("");
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  useEffect(() => {
    files.read(ws, path, "text").then((f) => { setText(f.content as string); setSaved(f.content as string); setMtime(f.last_modified); }, (e) => setError(workspaceError(e)));
  }, [ws, path]);
  const dirty = text !== null && text !== saved;
  useEffect(() => { onDirty(dirty); return () => onDirty(false); }, [dirty, onDirty]);
  async function save() {
    if (text === null) return;
    setBusy(true);
    try {
      if ((await files.stat(ws, path)).last_modified !== mtime) { message.warning("这个文件刚被其他人修改过，请重新打开后再改", 6); return; }
      setMtime((await files.write(ws, path, "file", "text", text)).last_modified); setSaved(text);
    } catch (e) { message.error(workspaceError(e), 8); } finally { setBusy(false); }
  }
  if (error) return <Alert type="warning" showIcon message="这个文件不能在页面里打开，可以下载查看" description={error} />;
  if (text === null) return <Card><Spin /></Card>;
  return (
    <Card size="small" title={path} extra={<Space><Typography.Text type="secondary">{dirty ? "有修改" : "已保存"}</Typography.Text>
      <Button size="small" type="primary" disabled={!dirty} loading={busy} onClick={save}>保存</Button></Space>}>
      <div className="nb-code"><CodeMirror value={text} maxHeight="70vh" onChange={setText}
        extensions={[EditorView.lineWrapping, ...(path.endsWith(".py") ? [python()] : path.endsWith(".java") ? [java()] : [])]} /></div>
    </Card>
  );
}
