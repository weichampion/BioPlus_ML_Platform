// 训练实时进度（C-26）：模型、轮次、剩余时间、损失与验证指标曲线。两个量纲不同的指标分两张图，不用双纵轴。
import { Alert, Card, Col, Descriptions, Progress, Row, Typography } from "antd";
import { useState, type MouseEvent } from "react";
import type { TrainingProgress } from "../api/views";

const W = 520, H = 190, L = 46, R = 14, T = 12, B = 26;
const LINE = "#2f54eb", GRID = "#eef0f5", INK = "rgba(0,0,0,0.65)";

type Point = { x: number; y: number };

export function ticks(min: number, max: number, n = 4): number[] {
  const span = max - min || Math.abs(max) || 1;
  const raw = span / n;
  const mag = 10 ** Math.floor(Math.log10(raw));
  const step = [1, 2, 5, 10].map((m) => m * mag).find((s) => s >= raw)!;
  const start = Math.floor(min / step) * step;
  const out = [start];
  while (out[out.length - 1] < max - 1e-9) out.push(start + out.length * step);
  return out;
}

export function fmtDuration(s: number): string {
  if (s < 60) return `${Math.max(0, Math.round(s))} 秒`;
  if (s < 3600) return `${Math.round(s / 60)} 分钟`;
  return `${Math.floor(s / 3600)} 小时 ${Math.round((s % 3600) / 60)} 分钟`;
}

export function LineChart({ title, points, total, fmt, resumes = [], unit = "步" }: {
  title: string; points: Point[]; total: number; fmt: (v: number) => string; resumes?: number[]; unit?: string;
}) {
  const [hover, setHover] = useState<number | null>(null);
  if (!points.length) return <Typography.Text type="secondary">{title}：等待第一个数据点</Typography.Text>;
  const ys = points.map((p) => p.y);
  const yt = ticks(Math.min(...ys), Math.max(...ys));
  const [y0, y1] = [yt[0], yt[yt.length - 1]];
  const sx = (x: number) => L + (x / (total || 1)) * (W - L - R);
  const sy = (y: number) => T + (1 - (y - y0) / (y1 - y0 || 1)) * (H - T - B);
  const digits = Math.max(0, Math.min(4, -Math.floor(Math.log10((yt[1] ?? 1) - yt[0] || 1))));
  const last = points[points.length - 1];
  const cur = hover == null ? null : points[hover];
  const move = (e: MouseEvent<SVGSVGElement>) => {
    const box = e.currentTarget.getBoundingClientRect();
    const x = ((e.clientX - box.left) / box.width) * W;
    setHover(points.reduce((b, p, i) => (Math.abs(sx(p.x) - x) < Math.abs(sx(points[b].x) - x) ? i : b), 0));
  };
  return (
    <div style={{ position: "relative" }}>
      <Typography.Text strong>{title}</Typography.Text>
      <Typography.Text type="secondary" style={{ marginLeft: 8 }}>最新 {fmt(last.y)}</Typography.Text>
      <svg viewBox={`0 0 ${W} ${H}`} style={{ width: "100%", display: "block" }} role="img"
        aria-label={`${title}，最新值 ${fmt(last.y)}，共 ${points.length} 个点`} onMouseMove={move} onMouseLeave={() => setHover(null)}>
        {yt.map((v) => <g key={v}>
          <line x1={L} x2={W - R} y1={sy(v)} y2={sy(v)} stroke={GRID} />
          <text x={L - 6} y={sy(v) + 4} textAnchor="end" fontSize={11} fill={INK}>{v.toFixed(digits)}</text>
        </g>)}
        {[0, 0.5, 1].map((f) => <text key={f} x={sx(total * f)} y={H - 8} fontSize={11} fill={INK}
          textAnchor={f === 0 ? "start" : f === 1 ? "end" : "middle"}>{unit === "步" ? Math.round(total * f) : Number((total * f).toFixed(2))} {unit}</text>)}
        {resumes.map((s) => <g key={s}>
          <line x1={sx(s)} x2={sx(s)} y1={T} y2={H - B} stroke={INK} strokeDasharray="3 3" />
          <text x={sx(s) + 4} y={T + 9} fontSize={11} fill={INK}>续训</text>
        </g>)}
        <polyline points={points.map((p) => `${sx(p.x)},${sy(p.y)}`).join(" ")} fill="none" stroke={LINE} strokeWidth={2}
          strokeLinejoin="round" />
        {(points.length < 20 ? points : [last]).map((p) => <circle key={p.x} cx={sx(p.x)} cy={sy(p.y)} r={4} fill={LINE} stroke="#fff" strokeWidth={2} />)}
        {cur && <>
          <line x1={sx(cur.x)} x2={sx(cur.x)} y1={T} y2={H - B} stroke={INK} strokeWidth={1} />
          <circle cx={sx(cur.x)} cy={sy(cur.y)} r={5} fill={LINE} stroke="#fff" strokeWidth={2} />
        </>}
      </svg>
      {cur && <div style={{ position: "absolute", top: 26, pointerEvents: "none", background: "#fff", border: "1px solid #d9d9d9",
        borderRadius: 6, padding: "4px 8px", fontSize: 12, whiteSpace: "nowrap", boxShadow: "0 2px 8px rgba(0,0,0,.12)",
        ...(sx(cur.x) > W / 2 ? { right: `${(1 - sx(cur.x) / W) * 100 + 2}%` } : { left: `${(sx(cur.x) / W) * 100 + 2}%` }) }}>
        {unit === "步" ? `第 ${cur.x} 步` : `${cur.x} ${unit}`} · <b>{fmt(cur.y)}</b></div>}
    </div>
  );
}

const METRIC_LABEL: Record<string, string> = { val_top1: "验证准确率", val_macro_f1: "验证 macro-F1", val_loss: "验证损失" };

export function TrainingProgressCard({ progress: p, status }: { progress: TrainingProgress; status: string }) {
  const total = p.total ?? 0;
  const pct = total ? Math.floor((p.step / total) * 100) : 0;
  const running = status === "running";
  const epoch = p.epochs && total ? Math.min(p.epochs, Math.floor((p.step / total) * p.epochs) + 1) : null;
  const series = (k: string) => p.curve.filter((c) => c[k] != null).map((c) => ({ x: c.step, y: c[k] }));
  const valKey = ["val_top1", "val_macro_f1", "val_loss"].find((k) => series(k).length) ?? "val_top1";
  const resumes = p.resumes.map((r) => r.step);
  const stale = running && p.updated_at && Date.now() - new Date(p.updated_at).getTime() > 120_000;
  return (
    <Card title="训练进度" style={{ marginBottom: 16 }}>
      {status === "preempted" && <Alert type="warning" showIcon style={{ marginBottom: 12 }}
        message={`已让出 GPU 给更高优先级任务，进度保存在第 ${p.step} 步，排到后自动继续`} />}
      {stale && <Alert type="warning" showIcon style={{ marginBottom: 12 }} message="超过 2 分钟没有新进度，训练可能已中断" />}
      <Descriptions size="small" column={{ xs: 1, md: 4 }} style={{ marginBottom: 4 }} items={[
        { key: "m", label: "模型", children: p.model },
        { key: "e", label: "轮次", children: epoch ? `${epoch} / ${p.epochs}` : "—" },
        { key: "s", label: "步数", children: total ? `${p.step} / ${total}` : "—" },
        { key: "t", label: "预计剩余", children: running && p.eta_s != null ? fmtDuration(p.eta_s) : "—" },
      ]} />
      <Progress percent={pct} status={running ? "active" : pct >= 100 ? "success" : "normal"} />
      <Row gutter={[24, 16]} style={{ marginTop: 8 }}>
        <Col xs={24} lg={12}><LineChart title="训练损失" points={series("train_loss")} total={total} resumes={resumes} fmt={(v) => v.toFixed(3)} /></Col>
        <Col xs={24} lg={12}><LineChart title={METRIC_LABEL[valKey]} points={series(valKey)} total={total} resumes={resumes}
          fmt={valKey === "val_loss" ? (v) => v.toFixed(3) : (v) => `${(v * 100).toFixed(2)}%`} /></Col>
      </Row>
    </Card>
  );
}
