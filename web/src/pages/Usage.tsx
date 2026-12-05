// 配额 / GPU-H / 成本 / 排队（FR-PROD-07 / FR-COST-01，showback）
import { Card, Progress, Space, Table, Tag } from "antd";
import { useQuery } from "@tanstack/react-query";
import { api } from "../api/client";

interface UsageRow { tenant: string; pages_today: number; daily_pages: number; quota_used_ratio: number | null;
  interactive_rps: number; batch_rps: number; gpu_hours_month: number; cost_cny_month: number; jobs: Record<string, number> }

export default function Usage() {
  const q = useQuery({ queryKey: ["usage"], refetchInterval: 15_000,
    queryFn: async () => (await api.GET("/v1/usage")).data as { as_of: string; items: UsageRow[]; leases: any[] } });
  return (
    <Space direction="vertical" style={{ width: "100%" }} size="large">
      <Card title="租户用量（本月 showback）" extra={q.data && new Date(q.data.as_of).toLocaleString()}>
        <Table rowKey="tenant" loading={q.isLoading} dataSource={q.data?.items ?? []} pagination={false} columns={[
          { title: "租户", dataIndex: "tenant" },
          { title: "今日页数", render: (_: unknown, r: UsageRow) => (
            <Space direction="vertical" size={0} style={{ width: 200 }}>
              <span>{r.pages_today} / {r.daily_pages}</span>
              <Progress size="small" percent={Math.round((r.quota_used_ratio ?? 0) * 100)} status={(r.quota_used_ratio ?? 0) > 0.9 ? "exception" : undefined} />
            </Space>) },
          { title: "交互/批 RPS", render: (_: unknown, r: UsageRow) => `${r.interactive_rps} / ${r.batch_rps}` },
          { title: "GPU-H", dataIndex: "gpu_hours_month" },
          { title: "成本 ¥", dataIndex: "cost_cny_month" },
          { title: "任务", dataIndex: "jobs", render: (j: Record<string, number>) => Object.entries(j).map(([k, v]) => <Tag key={k}>{k}:{v}</Tag>) },
        ]} />
      </Card>
      <Card title="GPU Lease">
        <Table rowKey="gpu_id" dataSource={q.data?.leases ?? []} pagination={false} columns={[
          { title: "GPU", dataIndex: "gpu_id" }, { title: "租户", dataIndex: "tenant" }, { title: "作业", dataIndex: "job_id" },
          { title: "优先级", dataIndex: "priority" },
          { title: "状态", dataIndex: "state", render: (s: string) => <Tag color={s === "preempting" ? "orange" : "blue"}>{s}</Tag> },
          { title: "排队", dataIndex: "waiting" },
          { title: "心跳", dataIndex: "heartbeat_at", render: (t: string) => new Date(t).toLocaleTimeString() },
        ]} />
      </Card>
    </Space>
  );
}
