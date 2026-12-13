// 代码执行页面（C-34）：平台自己的笔记本界面，代码在开发环境 Pod 的内核里运行
import { memo, useEffect, useMemo, useState } from "react";
import { Alert, Badge, Button, Card, Dropdown, Input, Modal, Space, Spin, Tooltip, Typography, message } from "antd";
import { ArrowDownOutlined, ArrowUpOutlined, CaretRightOutlined, ClockCircleOutlined, DeleteOutlined, LoadingOutlined, PauseOutlined, PlusOutlined, ReloadOutlined } from "@ant-design/icons";
import CodeMirror, { EditorView, keymap, Prec } from "@uiw/react-codemirror";
import { autocompletion, type CompletionContext } from "@codemirror/autocomplete";
import { java } from "@codemirror/lang-java";
import { python } from "@codemirror/lang-python";
import type { WorkspaceKind } from "../api/views";
import { workspaceError } from "../components/workspaces";
import { Markdown, Outputs } from "./Outputs";
import { type Cell, type NotebookSession, useNotebook } from "./session";
import "./notebook.css";

const KERNEL = { connecting: ["processing", "正在连接"], idle: ["success", "空闲"], busy: ["processing", "运行中"], restarting: ["warning", "正在重启"], offline: ["error", "已断开，正在重连"] } as const;
const SAVE = { saved: "已保存", dirty: "有修改", saving: "保存中…", error: "保存失败，正在重试", conflict: "未保存" } as const;
const BASIC = { foldGutter: false, highlightActiveLine: false, highlightActiveLineGutter: false };

const CellView = memo(function CellView({ s, cell, kind, active, autoFocus, onActive, onNext }:
  { s: NotebookSession; cell: Cell; kind: WorkspaceKind; active: boolean; autoFocus: boolean; onActive: (id: string) => void; onNext: (id: string) => void }) {
  const code = cell.type === "code", id = cell.id;
  const [editing, setEditing] = useState(!cell.source.trim());
  const ext = useMemo(() => [
    EditorView.lineWrapping,
    Prec.highest(keymap.of([
      { key: "Shift-Enter", run: () => { if (code) s.run(id); else setEditing(false); onNext(id); return true; } },
      { key: "Mod-Enter", run: () => { if (code) s.run(id); else setEditing(false); return true; } },
    ])),
    ...(code ? [kind === "java" ? java() : python(), autocompletion({ override: [async (c: CompletionContext) => {
      if (!c.explicit && !c.matchBefore(/[\w)\]]\.\w*$|\w{3,}$/)) return null;
      const r = await s.complete(c.state.doc.toString(), c.pos);
      return r?.matches.length ? { from: r.cursor_start, to: r.cursor_end, options: r.matches.slice(0, 200).map((label) => ({ label })) } : null;
    }] })] : []),
  ], [s, id, code, kind, onNext]);
  const running = cell.state !== "idle";
  return (
    <div className={`nb-cell${active ? " on" : ""}`} onFocus={() => onActive(id)} onClick={() => onActive(id)} data-state={cell.state}>
      <div className="nb-gutter">
        {code && <Tooltip title={running ? "停止运行" : "运行（Ctrl+Enter）"}>
          <Button type="text" shape="circle" aria-label={running ? "停止运行" : "运行"} icon={cell.state === "running" ? <LoadingOutlined /> : running ? <ClockCircleOutlined /> : <CaretRightOutlined />}
            onClick={() => (running ? s.interrupt().catch((e) => message.error(workspaceError(e))) : s.run(id))} />
        </Tooltip>}
        {code && <div>[{cell.state === "idle" ? cell.count ?? " " : "*"}]</div>}
        {cell.seconds != null && !running && <div>{cell.seconds < 60 ? `${cell.seconds.toFixed(1)}s` : `${Math.floor(cell.seconds / 60)}m${Math.round(cell.seconds % 60)}s`}</div>}
      </div>
      <div className="nb-body">
        <Space.Compact size="small" className="nb-tools">
          <Button aria-label="上移" icon={<ArrowUpOutlined />} onClick={() => s.move(id, -1)} />
          <Button aria-label="下移" icon={<ArrowDownOutlined />} onClick={() => s.move(id, 1)} />
          <Button onClick={() => s.setType(id, code ? "markdown" : "code")}>{code ? "转为文本" : "转为代码"}</Button>
          {!code && <Button onClick={() => setEditing(!editing)}>{editing ? "预览" : "编辑"}</Button>}
          <Button aria-label="删除单元" danger icon={<DeleteOutlined />} disabled={running} onClick={() => s.remove(id)} />
        </Space.Compact>
        {code || editing
          ? <div className="nb-code" style={{ clear: "both" }}><CodeMirror value={cell.source} autoFocus={autoFocus} basicSetup={{ ...BASIC, lineNumbers: code }} extensions={ext}
              placeholder={code ? "" : "支持 Markdown"} onChange={(v) => s.edit(id, v)} /></div>
          : <div style={{ clear: "both", cursor: "text" }} onDoubleClick={() => setEditing(true)}><Markdown source={cell.source || "*空白文本，双击编辑*"} /></div>}
        {code && cell.outputs.length > 0 && <Outputs items={cell.outputs} />}
      </div>
    </div>
  );
});

export function Notebook({ s, kind }: { s: NotebookSession; kind: WorkspaceKind }) {
  useNotebook(s);
  const [active, setActive] = useState<string | null>(null);
  const [focus, setFocus] = useState<string | null>(null);       // 新插入的单元直接进入编辑
  const [answer, setAnswer] = useState("");
  useEffect(() => () => { if (s.save === "dirty") void s.store(); }, [s]);
  const next = useMemo(() => (id: string) => {
    const i = s.cells.findIndex((c) => c.id === id), to = s.cells[i + 1]?.id ?? s.insert(id);
    setActive(to); setFocus(to);
    window.setTimeout(() => document.querySelector<HTMLElement>(`[data-cell="${to}"] .cm-content`)?.focus(), 30);
  }, [s]);
  if (s.error && !s.loaded) return <Alert type="error" showIcon message="打不开这个笔记本" description={s.error} />;
  if (!s.loaded) return <Card><Spin /></Card>;
  const add = (after: string | null, type: Cell["type"]) => { const id = s.insert(after, type); setActive(id); setFocus(id); };
  const ready = s.kernel === "idle" || s.kernel === "busy", running = s.cells.some((c) => c.state !== "idle");
  const fail = (e: unknown) => message.error(workspaceError(e), 8);
  const restart = (then?: () => void) => Modal.confirm({ title: "重启内核？", content: "变量会清空，并释放这个笔记本占用的内存和显存；代码和输出保留。其他打开同一笔记本的人也会受影响。",
    okText: "重启", cancelText: "取消", onOk: () => s.restart().then(then, fail) });
  const last = s.cells[s.cells.length - 1].id;
  return (
    <Card styles={{ body: { padding: 0 } }}>
      <div style={{ position: "sticky", top: 0, zIndex: 5, background: "#fff", borderBottom: "1px solid #e4e7ec", borderRadius: "8px 8px 0 0", padding: "8px 12px", display: "flex", flexWrap: "wrap", gap: 8, alignItems: "center" }}>
        <Dropdown.Button size="small" type="primary" disabled={!ready} onClick={() => s.runAll()} menu={{ items: [
          { key: "below", label: "运行选中单元及以下", disabled: !active, onClick: () => s.runAll(s.cells.findIndex((c) => c.id === active)) },
          { key: "fresh", label: "重启并全部运行", onClick: () => restart(() => window.setTimeout(() => s.runAll(), 1500)) },
        ] }}><CaretRightOutlined />全部运行</Dropdown.Button>
        <Button size="small" icon={<PauseOutlined />} disabled={!running && s.kernel !== "busy"} onClick={() => s.interrupt().catch(fail)}>停止运行</Button>
        <Button size="small" icon={<ReloadOutlined />} disabled={!ready} onClick={() => restart()}>重启内核</Button>
        <Button size="small" icon={<PlusOutlined />} onClick={() => add(active, "code")}>代码</Button>
        <Button size="small" icon={<PlusOutlined />} onClick={() => add(active, "markdown")}>文本</Button>
        <Button size="small" onClick={() => s.clearOutputs()}>清除输出</Button>
        <Typography.Text type="secondary" ellipsis style={{ flex: 1, minWidth: 80, textAlign: "right" }}>{s.path}</Typography.Text>
        <Typography.Text type={s.save === "error" || s.save === "conflict" ? "danger" : "secondary"}>{SAVE[s.save]}</Typography.Text>
        <Badge status={KERNEL[s.kernel][0]} text={`内核${KERNEL[s.kernel][1]}`} />
      </div>
      {s.notice && <Alert banner closable type="warning" message={s.notice} onClose={() => { s.notice = null; }} />}
      {s.kernel === "offline" && s.error && <Alert banner type="error" message={s.error} />}
      {s.save === "conflict" && <Alert banner type="warning" message="这个文件刚被其他人修改过，你的修改还没有保存" action={<Space>
        <Button size="small" onClick={() => void s.reload().catch(fail)}>放弃我的修改</Button>
        <Button size="small" danger onClick={() => void s.store(true)}>用我的覆盖</Button></Space>} />}
      <div style={{ padding: "8px 4px 24px" }}>
        {s.cells.map((c) => (
          <div key={c.id} data-cell={c.id}>
            <CellView s={s} cell={c} kind={kind} active={active === c.id} autoFocus={focus === c.id} onActive={setActive} onNext={next} />
            {c.id !== last && <div className="nb-add"><Button size="small" type="text" icon={<PlusOutlined />} onClick={() => add(c.id, "code")}>代码</Button>
              <Button size="small" type="text" icon={<PlusOutlined />} onClick={() => add(c.id, "markdown")}>文本</Button></div>}
          </div>
        ))}
      </div>
      <Modal open={!!s.input} title="代码正在等待输入" okText="提交" cancelText="停止运行" closable={false} maskClosable={false}
        onOk={() => { s.reply(answer); setAnswer(""); }} onCancel={() => { s.input = null; setAnswer(""); s.interrupt().catch(fail); }}>
        <p>{s.input?.prompt}</p>
        <Input autoFocus aria-label="输入内容" type={s.input?.password ? "password" : "text"} value={answer} onChange={(e) => setAnswer(e.target.value)} onPressEnter={() => { s.reply(answer); setAnswer(""); }} />
      </Modal>
    </Card>
  );
}
