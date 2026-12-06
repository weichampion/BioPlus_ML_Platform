// 通用展示组件：页头、指标卡、仪表、比例条、状态 / 优先级标签
import type { ReactNode } from "react";
import { Card, Progress, Space, Tag, Tooltip, Typography } from "antd";
import type { Priority } from "../api/views";

export function PageHeader({ title, subtitle, extra }: { title: ReactNode; subtitle?: ReactNode; extra?: ReactNode }) {
  return (
    <div style={{ display: "flex", alignItems: "flex-end", justifyContent: "space-between", marginBottom: 20, gap: 16 }}>
      <div>
        <Typography.Title level={3} style={{ margin: 0 }}>{title}</Typography.Title>
        {subtitle && <Typography.Text type="secondary">{subtitle}</Typography.Text>}
      </div>
      {extra && <Space wrap>{extra}</Space>}
    </div>
  );
}

export function StatCard({ title, value, suffix, icon, color = "#2f54eb", footer, loading }:
  { title: string; value: ReactNode; suffix?: ReactNode; icon?: ReactNode; color?: string; footer?: ReactNode; loading?: boolean }) {
  return (
    <Card loading={loading} styles={{ body: { padding: 18 } }} style={{ height: "100%" }}>
      <Space align="start" style={{ width: "100%", justifyContent: "space-between" }}>
        <div>
          <Typography.Text type="secondary">{title}</Typography.Text>
          <div style={{ fontSize: 28, fontWeight: 600, lineHeight: 1.3, marginTop: 4 }}>
            {value}{suffix && <span style={{ fontSize: 14, color: "#8c8c8c", marginLeft: 4 }}>{suffix}</span>}
          </div>
        </div>
        {icon && <div style={{ fontSize: 22, color, background: `${color}14`, borderRadius: 10, padding: "8px 10px" }}>{icon}</div>}
      </Space>
      {footer && <div style={{ marginTop: 8, color: "#8c8c8c", fontSize: 12 }}>{footer}</div>}
    </Card>
  );
}

const level = (pct: number) => (pct >= 90 ? "#e5484d" : pct >= 70 ? "#e8a33d" : "#22a06b");

export function Gauge({ percent, label, size = 120 }: { percent: number | null; label: ReactNode; size?: number }) {
  const p = percent == null ? 0 : Math.round(percent);
  return (
    <div style={{ textAlign: "center" }}>
      <Progress type="dashboard" percent={p} size={size} strokeColor={level(p)}
        format={() => (percent == null ? "—" : `${p}%`)} />
      <div style={{ marginTop: -8, color: "#595959" }}>{label}</div>
    </div>
  );
}

export function RatioBar({ value, total, label, unit = "" }: { value: number | null; total: number | null; label?: ReactNode; unit?: string }) {
  const pct = value != null && total ? Math.min(100, (value / total) * 100) : 0;
  return (
    <div>
      {label && <div style={{ display: "flex", justifyContent: "space-between", fontSize: 12, color: "#595959" }}>
        <span>{label}</span><span>{value == null ? "—" : `${Math.round(value)}${unit}`} / {total == null ? "—" : `${Math.round(total)}${unit}`}</span>
      </div>}
      <Progress percent={Math.round(pct)} showInfo={false} strokeColor={level(pct)} size="small" />
    </div>
  );
}

/** 多段比例条：用于按优先级 / 状态的分布。 */
export function SegmentBar({ segments }: { segments: { key: string; value: number; color: string; label: string }[] }) {
  const total = segments.reduce((s, x) => s + x.value, 0);
  if (!total) return <Typography.Text type="secondary">暂无</Typography.Text>;
  return (
    <div>
      <div style={{ display: "flex", height: 10, borderRadius: 5, overflow: "hidden", background: "#f0f0f0" }}>
        {segments.filter((s) => s.value > 0).map((s) => (
          <Tooltip key={s.key} title={`${s.label}：${s.value}`}><div style={{ width: `${(s.value / total) * 100}%`, background: s.color }} /></Tooltip>
        ))}
      </div>
      <Space size={12} style={{ marginTop: 6, fontSize: 12 }} wrap>
        {segments.map((s) => <span key={s.key}><span style={{ display: "inline-block", width: 8, height: 8, borderRadius: 4, background: s.color, marginRight: 4 }} />{s.label} {s.value}</span>)}
      </Space>
    </div>
  );
}

export const PRIORITY: Record<Priority, { color: string; label: string }> = {
  urgent: { color: "#e5484d", label: "加急" },
  high: { color: "#e8a33d", label: "高" },
  normal: { color: "#2f54eb", label: "普通" },
  low: { color: "#8c8c8c", label: "低" },
};

export function PriorityTag({ priority }: { priority?: Priority | string | null }) {
  const p = PRIORITY[(priority ?? "normal") as Priority] ?? PRIORITY.normal;
  return <Tag color={p.color} style={{ marginInlineEnd: 0 }}>{p.label}</Tag>;
}

const JOB_STATUS: Record<string, { color: string; label: string }> = {
  queued: { color: "default", label: "排队中" }, running: { color: "processing", label: "运行中" },
  succeeded: { color: "success", label: "已完成" }, failed: { color: "error", label: "失败" },
  canceled: { color: "warning", label: "已取消" },
};

export function JobStatusTag({ status, paused, pausing }: { status: string; paused?: number; pausing?: boolean }) {
  const s = JOB_STATUS[status] ?? { color: "default", label: status };
  return (
    <Space size={4}>
      <Tag color={s.color} style={{ marginInlineEnd: 0 }}>{s.label}</Tag>
      {pausing && <Tag color="orange">暂停中</Tag>}
      {!!paused && status === "queued" && <Tooltip title="曾为加急任务让出资源，已完成的页不会重做"><Tag color="gold">已暂停 ×{paused}</Tag></Tooltip>}
    </Space>
  );
}

export function blockedText(blocked?: string | null): string {
  if (blocked === "capacity") return "集群批处理槽位已满";
  if (blocked === "tenant_limit") return "已达本租户同时运行上限";
  return "等待调度";
}

export function fmtWait(s: number | null | undefined): string {
  if (s == null) return "—";
  if (s < 60) return `${Math.round(s)} 秒`;
  if (s < 3600) return `${Math.round(s / 60)} 分钟`;
  return `${(s / 3600).toFixed(1)} 小时`;
}
