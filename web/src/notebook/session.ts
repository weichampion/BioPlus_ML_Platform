// 一个打开的笔记本：单元内容 + 与 Pod 内核的连接（C-34）。
// 存在页面组件之外：切换平台页面时代码继续跑、输出继续收；刷新页面后由 Jupyter 补发断线期间的输出。
import { useSyncExternalStore } from "react";
import { authStore } from "../auth";
import { workspaceError } from "../components/workspaces";
import type { WorkspaceKind } from "../api/views";
import { uuid } from "../uuid";
import { enc, files, jupyter } from "./files";

type Mime = Record<string, string | string[] | object>;
export type Output =
  | { output_type: "stream"; name: string; text: string }
  | { output_type: "display_data" | "execute_result"; data: Mime; metadata: object; execution_count?: number | null; transient?: { display_id?: string } }
  | { output_type: "error"; ename: string; evalue: string; traceback: string[] };
export interface Cell { id: string; type: "code" | "markdown" | "raw"; source: string; outputs: Output[]; count: number | null; state: "idle" | "queued" | "running"; seconds?: number; extra: Record<string, unknown> }
export type KernelState = "connecting" | "idle" | "busy" | "restarting" | "offline";
interface Msg { channel: string; header: { msg_type: string; msg_id: string; date?: string }; parent_header: { msg_id?: string; session?: string }; content: Record<string, any> } // eslint-disable-line @typescript-eslint/no-explicit-any

const KERNEL = { python: { name: "python3", display_name: "Python 3 (ipykernel)", language: "python" }, java: { name: "java", display_name: "Java", language: "java" } };
const MAX_TEXT = 200_000;                                        // 单段输出只保留末尾这么多字符，避免长时间训练日志拖垮页面
const join = (s: string | string[] | undefined) => (Array.isArray(s) ? s.join("") : s ?? "");
const lines = (s: string) => s.split(/(?<=\n)/);
const newId = () => uuid().replace(/-/g, "").slice(0, 12);

/** 进度条用 \r 覆盖当前行：只留下最后一次的内容 */
export function foldCarriage(text: string): string {
  if (!text.includes("\r")) return text;
  return text.replace(/\r+\n/g, "\n").split("\n").map((l) => {
    const i = l.replace(/\r+$/, "").lastIndexOf("\r");
    return i < 0 ? l : l.slice(i + 1);
  }).join("\n");
}

export const newCell = (type: Cell["type"] = "code", source = ""): Cell => ({ id: newId(), type, source, outputs: [], count: null, state: "idle", extra: {} });
export const emptyNotebook = (kind: WorkspaceKind) => ({ cells: [{ id: newId(), cell_type: "code", source: "", metadata: {}, outputs: [], execution_count: null }],
  metadata: { kernelspec: KERNEL[kind], language_info: { name: kind } }, nbformat: 4, nbformat_minor: 5 });

export class NotebookSession {
  cells: Cell[] = [];
  kernel: KernelState = "connecting";
  save: "saved" | "dirty" | "saving" | "error" | "conflict" = "saved";
  loaded = false;
  error: string | null = null;
  notice: string | null = null;                                 // 内核意外重启等需要用户知道的事
  input: { prompt: string; password: boolean } | null = null;
  version = 0;

  private meta: Record<string, unknown> = {};
  private mtime = "";
  private edits = 0;
  private kernelId: string | null = null;
  private sock: WebSocket | null = null;
  private retry = 0;
  private closed = false;
  private paused = false;                                       // 没人在看且一直连不上（多半是环境停了）：不再重试
  private expected = false;                                     // 用户主动重启
  private timers: { save?: number; auto?: number; connect?: number; sync?: number; frame?: number } = {};
  private waiting = new Map<string, (c: Msg["content"]) => void>();
  private clearNext = new Set<string>();
  private startedAt = new Map<string, number>();
  private stdinParent: object = {};
  private subs = new Set<() => void>();
  /** 同一个标签页刷新后沿用，Jupyter 才会补发断线期间的输出 */
  private readonly sid: string;

  constructor(readonly ws: string, readonly path: string, readonly kind: WorkspaceKind) {
    const key = `bp.nb.${ws}.${path}`;
    this.sid = sessionStorage.getItem(key) ?? uuid();
    sessionStorage.setItem(key, this.sid);
    void this.open();
  }

  // ------------------------------------------------------------ 订阅
  subscribe = (f: () => void) => {
    this.subs.add(f);
    if (this.paused) { this.paused = false; this.retry = 0; void this.connect(); }
    return () => { this.subs.delete(f); };
  };
  private notify() { this.version++; this.subs.forEach((f) => f()); }
  /** 输出很快时按帧合并刷新；页面在后台时 requestAnimationFrame 不触发，所以用定时器 */
  private later() { this.timers.frame ??= window.setTimeout(() => { this.timers.frame = undefined; this.notify(); }, 60); }
  private patch(id: string, f: (c: Cell) => Cell) { this.cells = this.cells.map((c) => (c.id === id ? f(c) : c)); }

  // ------------------------------------------------------------ 文件
  private async open() {
    try { await this.reload(); this.restore(); this.loaded = true; this.notify(); } catch (e) { this.error = workspaceError(e); this.notify(); return; }
    this.timers.sync = window.setInterval(() => void this.sync(), 8000);
    void this.connect();
  }
  async reload() {
    const f = await files.read(this.ws, this.path, "notebook");
    const nb = f.content as { cells: Record<string, unknown>[]; metadata: Record<string, unknown> };
    const old = new Map(this.cells.map((c) => [c.id, c]));
    const seen = new Set<string>();
    this.meta = nb.metadata ?? {};
    this.cells = nb.cells.map((c) => {
      const { id, cell_type, source, outputs, execution_count, ...extra } = c as Record<string, never>;
      const cid = id && !seen.has(id) && /^[\w-]+$/.test(id) ? id as string : newId(); seen.add(cid);
      const was = old.get(cid);
      const live = was && was.state !== "idle";
      return { id: cid, type: cell_type, source: join(source), extra, count: live ? was.count : execution_count ?? null, state: live ? was.state : "idle",
        outputs: live ? was.outputs : ((outputs ?? []) as Output[]).map((o) => (o.output_type === "stream" ? { ...o, text: join(o.text) } : o)) } as Cell;
    });
    if (!this.cells.length) this.cells = [newCell()];
    this.mtime = f.last_modified; this.save = "saved"; this.notify();
  }
  /** 刷新页面前记下现场：上次存盘之后的修改和输出不丢，之后的输出由 Jupyter 补发 */
  private get key() { return `bp.nb.live.${this.ws}.${this.path}`; }
  snapshot() {
    sessionStorage.removeItem(this.key);
    if (!this.loaded || this.closed || (this.save === "saved" && this.cells.every((c) => c.state === "idle"))) return;
    try { sessionStorage.setItem(this.key, JSON.stringify({ mtime: this.mtime, cells: this.cells, started: [...this.startedAt] })); } catch { /* 超过浏览器容量：退回到上次存盘的内容 */ }
  }
  private restore() {
    const raw = sessionStorage.getItem(this.key); sessionStorage.removeItem(this.key);
    if (!raw) return;
    const s = JSON.parse(raw) as { mtime: string; cells: Cell[]; started: [string, number][] };
    if (s.mtime !== this.mtime) return;                          // 期间别人改过文件，以文件为准
    this.cells = s.cells; this.startedAt = new Map(s.started); this.touch();
  }
  private serialize() {
    const cells = this.cells.map(({ id, type, source, outputs, count, extra }) => ({ metadata: {}, ...extra, id, cell_type: type, source: lines(source),
      ...(type === "code" ? { execution_count: count, outputs: outputs.map((o) => {
        if (o.output_type === "stream") return { ...o, text: lines(foldCarriage(o.text)) };
        if (o.output_type === "error") return o;
        const { transient: _t, ...rest } = o; return rest;
      }) } : {}) }));
    return { cells, metadata: { kernelspec: KERNEL[this.kind], ...this.meta }, nbformat: 4, nbformat_minor: 5 };
  }
  private touch(delay = 1500) {
    this.edits++;
    if (this.save !== "conflict") this.save = "dirty";
    clearTimeout(this.timers.save);
    this.timers.save = window.setTimeout(() => void this.store(), delay);
  }
  async store(force = false) {
    clearTimeout(this.timers.save);
    if (this.save === "saving" || (this.save === "conflict" && !force)) return;
    const n = this.edits;
    this.save = "saving"; this.notify();
    try {
      if (!force && (await files.stat(this.ws, this.path)).last_modified !== this.mtime) { this.save = "conflict"; this.notify(); return; }
      this.mtime = (await files.write(this.ws, this.path, "notebook", "json", this.serialize())).last_modified;
      this.save = "saved";
      if (this.edits !== n) this.touch();                       // 保存期间又改了
    } catch { this.save = "error"; if (!this.closed) this.timers.save = window.setTimeout(() => void this.store(), 8000); }
    this.notify();
  }
  /** 共用环境：自己没有未保存的修改时，跟上别人保存的内容 */
  private async sync() {
    if (this.save !== "saved" || this.kernel === "offline" || !this.subs.size) return;
    try {
      const n = this.edits, m = (await files.stat(this.ws, this.path)).last_modified;
      if (m !== this.mtime && this.save === "saved" && n === this.edits) await this.reload();
    } catch { /* 下次再试 */ }
  }

  // ------------------------------------------------------------ 编辑
  edit(id: string, source: string) { this.patch(id, (c) => ({ ...c, source })); this.touch(); this.notify(); }
  insert(after: string | null, type: Cell["type"] = "code"): string {
    const c = newCell(type), i = after ? this.cells.findIndex((x) => x.id === after) + 1 : 0;
    this.cells = [...this.cells.slice(0, i), c, ...this.cells.slice(i)]; this.touch(); this.notify();
    return c.id;
  }
  remove(id: string) { this.cells = this.cells.filter((c) => c.id !== id); if (!this.cells.length) this.cells = [newCell()]; this.touch(); this.notify(); }
  move(id: string, by: -1 | 1) {
    const i = this.cells.findIndex((c) => c.id === id), j = i + by;
    if (j < 0 || j >= this.cells.length) return;
    const a = [...this.cells]; [a[i], a[j]] = [a[j], a[i]]; this.cells = a; this.touch(); this.notify();
  }
  setType(id: string, type: Cell["type"]) { this.patch(id, (c) => ({ ...c, type, outputs: [], count: null })); this.touch(); this.notify(); }
  clearOutputs() { this.cells = this.cells.map((c) => (c.state === "idle" ? { ...c, outputs: [], count: null } : c)); this.touch(); this.notify(); }

  // ------------------------------------------------------------ 运行
  run(id: string) {
    const c = this.cells.find((x) => x.id === id);
    if (!c || c.type !== "code" || c.state !== "idle" || this.sock?.readyState !== WebSocket.OPEN || this.kernel === "connecting") return;
    this.patch(id, (x) => ({ ...x, outputs: [], count: null, seconds: undefined, state: c.source.trim() ? "queued" : "idle" }));
    if (c.source.trim()) this.send("shell", "execute_request", { code: c.source, silent: false, store_history: true, user_expressions: {}, allow_stdin: true, stop_on_error: true }, `${id}.${newId()}`);
    this.touch(); this.notify();
  }
  runAll(from = 0) { this.cells.slice(from).forEach((c) => this.run(c.id)); }
  async interrupt() { await jupyter(this.ws, `kernels/${this.kernelId}/interrupt`, "POST", {}); }
  async restart() {
    this.expected = true; this.kernel = "restarting"; this.input = null; this.idleAll(); this.notify();
    try { await jupyter(this.ws, `kernels/${this.kernelId}/restart`, "POST", {}); this.notice = null; this.probe(); } finally { this.expected = false; }
  }
  reply(value: string) { this.input = null; this.send("stdin", "input_reply", { status: "ok", value }, undefined, this.stdinParent); this.notify(); }
  async complete(code: string, pos: number): Promise<{ matches: string[]; cursor_start: number; cursor_end: number } | null> {
    if (this.kernel !== "idle") return null;                    // 内核忙时补全会排在训练后面，不等
    const id = this.send("shell", "complete_request", { code, cursor_pos: pos });
    if (!id) return null;
    return new Promise((ok) => {
      const t = window.setTimeout(() => { this.waiting.delete(id); ok(null); }, 3000);
      this.waiting.set(id, (c) => { clearTimeout(t); ok(c.status === "ok" ? c as never : null); });
    });
  }
  private idleAll() { this.startedAt.clear(); this.cells = this.cells.map((c) => (c.state === "idle" ? c : { ...c, state: "idle" })); }

  // ------------------------------------------------------------ 连接
  private async connect() {
    if (this.closed) return;
    this.kernel = "connecting"; this.notify();
    try {
      // 同一个文件共用一个内核：刷新、换人打开，变量都还在
      const s = await jupyter<{ id: string; kernel: { id: string } }>(this.ws, "sessions", "POST",
        { path: this.path, name: this.path.split("/").pop(), type: "notebook", kernel: { name: (this.meta.kernelspec as { name?: string })?.name ?? KERNEL[this.kind].name } });
      if (this.closed) return;
      if (this.kernelId && this.kernelId !== s.kernel.id) { this.idleAll(); this.notice = "内核已重新启动，之前的变量需要重新运行代码"; }
      this.kernelId = s.kernel.id;
    } catch (e) { this.error = workspaceError(e); this.fail(); return; }
    const sock = this.sock = new WebSocket(`${location.protocol === "https:" ? "wss" : "ws"}://${location.host}/v1/workspaces/${this.ws}/kernels/${enc(this.kernelId)}/channels?session_id=${this.sid}`);
    sock.onopen = () => { const a = authStore.get(); sock.send(JSON.stringify({ token: a.token, tenant: a.activeTenant })); };
    sock.onmessage = (e) => {
      const m = JSON.parse(e.data as string) as Msg & { connected?: boolean };
      if (m.connected) { this.retry = 0; this.error = null; this.probe(); return; }
      this.handle(m);
    };
    sock.onclose = (e) => {
      if (this.sock !== sock || this.closed) return;
      if (e.code === 4401) this.error = "登录已过期，请重新登录";
      this.fail();
    };
  }
  private fail() {
    this.sock = null; this.kernel = "offline"; this.input = null; this.notify();
    if (!this.subs.size && this.retry > 6) { this.paused = true; return; }
    if (!this.closed) this.timers.connect = window.setTimeout(() => void this.connect(), Math.min(15_000, 1000 * 2 ** this.retry++));
  }
  /** 内核按顺序处理请求：收到这个回复，说明之前提交的代码都已结束 */
  private probe() {
    const id = this.send("shell", "kernel_info_request", {});
    const before = new Set(this.cells.filter((c) => c.state !== "idle").map((c) => c.id));
    if (id) this.waiting.set(id, () => { before.forEach((c) => this.finish(c)); if (this.kernel === "connecting" || this.kernel === "restarting") this.kernel = "idle"; this.notify(); });
    // 内核正在跑别的代码时 kernel_info 要排队，先按“忙”显示
    window.setTimeout(() => { if (id && this.waiting.has(id) && this.kernel === "connecting" && this.sock?.readyState === WebSocket.OPEN) { this.kernel = "busy"; this.notify(); } }, 1500);
  }
  private send(channel: string, msg_type: string, content: object, msg_id = uuid(), parent: object = {}): string | null {
    if (this.sock?.readyState !== WebSocket.OPEN) return null;
    this.sock.send(JSON.stringify({ channel, header: { msg_id, msg_type, session: this.sid, username: "platform", version: "5.3", date: new Date().toISOString() },
      parent_header: parent, metadata: {}, content, buffers: [] }));
    return msg_id;
  }
  private finish(id: string) {
    const t = this.startedAt.get(id); this.startedAt.delete(id);
    this.patch(id, (c) => ({ ...c, state: "idle", seconds: t ? (Date.now() - t) / 1000 : c.seconds }));
  }
  private output(id: string, o: Output) {
    const clear = this.clearNext.delete(id);
    // 长时间运行时定期存盘，中途关掉页面也能留下大部分日志
    this.timers.auto ??= window.setTimeout(() => { this.timers.auto = undefined; if (this.cells.some((c) => c.state === "running")) this.touch(0); }, 15_000);
    this.patch(id, (c) => {
      const outs = clear ? [] : c.outputs, last = outs[outs.length - 1];
      if (o.output_type === "stream" && last?.output_type === "stream" && last.name === o.name) {
        let text = foldCarriage(last.text + o.text);
        if (text.length > MAX_TEXT) text = "…（前面的输出已省略）\n" + text.slice(-MAX_TEXT);
        return { ...c, outputs: [...outs.slice(0, -1), { ...last, text }] };
      }
      return { ...c, outputs: [...outs, o] };
    });
  }
  private handle(m: Msg) {
    const type = m.header.msg_type, c = m.content, parent = m.parent_header?.msg_id ?? "", id = parent.split(".")[0];
    const mine = m.parent_header?.session === this.sid, has = parent.includes(".") && this.cells.some((x) => x.id === id);
    const wait = type.endsWith("_reply") && this.waiting.get(parent);
    if (wait) { this.waiting.delete(parent); wait(c); return; }
    if (type === "status") {
      const s = c.execution_state as string;
      if (s === "busy" || s === "idle") { if (this.kernel !== "restarting") this.kernel = s; }
      else if (s === "restarting" || s === "autorestarting" || s === "dead") {
        this.input = null; this.idleAll();
        if (!this.expected) this.notice = "内核异常退出并已重新启动，常见原因是内存或显存不足；之前的变量需要重新运行代码";
        this.kernel = s === "dead" ? "offline" : "restarting";
        if (s !== "dead") window.setTimeout(() => this.probe(), 1000);
      }
      if (has && s === "idle") { this.finish(id); if (mine) this.touch(500); }
    } else if (type === "input_request") {
      this.stdinParent = m.header; this.input = { prompt: c.prompt, password: c.password };
    } else if (type === "execute_reply") {
      if (has && c.status !== "ok") this.finish(id);            // 前面的单元出错，排队的被取消
    } else if (type === "update_display_data") {
      const d = c.transient?.display_id;
      this.cells = this.cells.map((x) => (x.outputs.some((o) => "transient" in o && o.transient?.display_id === d)
        ? { ...x, outputs: x.outputs.map((o) => ("transient" in o && o.transient?.display_id === d ? { ...o, data: c.data, metadata: c.metadata } : o)) } : x));
    } else if (has) {
      if (type === "execute_input") { this.startedAt.set(id, Date.now()); this.patch(id, (x) => ({ ...x, outputs: [], state: "running", count: c.execution_count })); }
      else if (type === "stream") this.output(id, { output_type: "stream", name: c.name, text: c.text });
      else if (type === "display_data" || type === "execute_result") this.output(id, { output_type: type, data: c.data, metadata: c.metadata ?? {},
        ...(type === "execute_result" ? { execution_count: c.execution_count } : {}), ...(c.transient ? { transient: c.transient } : {}) });
      else if (type === "error") this.output(id, { output_type: "error", ename: c.ename, evalue: c.evalue, traceback: c.traceback });
      else if (type === "clear_output") { if (c.wait) this.clearNext.add(id); else this.patch(id, (x) => ({ ...x, outputs: [] })); }
    }
    this.later();
  }

  /** 环境停止、文件改名或删除时调用；内核随 Pod 一起结束 */
  close() {
    this.closed = true;
    clearInterval(this.timers.sync); clearTimeout(this.timers.connect); clearTimeout(this.timers.save); clearTimeout(this.timers.auto); clearTimeout(this.timers.frame);
    const s = this.sock; this.sock = null; s?.close();
  }
}

// ---------------------------------------------------------------- 打开的笔记本
const open = new Map<string, NotebookSession>();
export function getSession(ws: string, run: string, path: string, kind: WorkspaceKind): NotebookSession {
  const key = `${ws}\n${path}`, full = `${key}\n${run}`;         // run = 环境的启动时间：重启后重新连接
  let s = open.get(full);
  if (!s || s.error && !s.loaded) {
    for (const [k, v] of open) if (k.startsWith(`${key}\n`)) { v.close(); open.delete(k); }
    s = new NotebookSession(ws, path, kind); open.set(full, s);
  }
  return s;
}
export async function closeSession(ws: string, path: string, { saveFirst = true, shutdown = false } = {}) {
  for (const [k, v] of open) if (k.startsWith(`${ws}\n${path}\n`)) {
    if (saveFirst && v.save !== "saved") await v.store();
    v.close(); open.delete(k);
  }
  if (shutdown) {
    const all = await jupyter<{ id: string; path: string }[]>(ws, "sessions");
    await Promise.all(all.filter((x) => x.path === path).map((x) => jupyter(ws, `sessions/${x.id}`, "DELETE")));
  }
}
/** 提交正式运行前先把打开的笔记本存盘；false = 有没存上的 */
export async function saveNotebooks(ws: string): Promise<boolean> {
  const mine = [...open].filter(([k]) => k.startsWith(`${ws}\n`)).map(([, v]) => v);
  for (const v of mine) if (v.loaded && v.save !== "saved") await v.store();
  return mine.every((v) => !v.loaded || v.save === "saved");
}
window.addEventListener("pagehide", () => open.forEach((s) => s.snapshot()));
window.addEventListener("beforeunload", (e) => { if ([...open.values()].some((s) => s.save !== "saved")) e.preventDefault(); });

export const useNotebook = (s: NotebookSession) => useSyncExternalStore(s.subscribe, () => s.version);
