// 资源与调度（管理员 / SRE）：GPU 实际使用（DCGM）+ 分配（K8s/HAMi）、GPU Lease 排队、批处理调度、在线并发
import { useState } from "react";
import { Alert, Card, Col, Descriptions, Empty, Row, Space, Statistic, Switch, Table, Tabs, Tag, Tooltip, Typography } from "antd";
import { useQuery } from "@tanstack/react-query";
import { Link, useSearchParams } from "react-router-dom";
import { api } from "../api/client";
import type { GpuAllocation, Lease, Resources as R, SchedulerSnapshot } from "../api/views";

type RunningJob = SchedulerSnapshot["running_jobs"][number];
import { fmtWait, Gauge, PageHeader, PriorityTag, RatioBar, SegmentBar } from "../components/ui";
import { ClusterPanel } from "../components/ClusterPanel";
import { WorkspaceAdmin } from "../components/WorkspaceAdmin";

const PRIO_SEG = (m: Record<string, number>) => [
  { key: "urgent", label: "加急", color: "#e5484d", value: m.urgent ?? 0 },
  { key: "high", label: "高", color: "#e8a33d", value: m.high ?? 0 },
  { key: "normal", label: "普通", color: "#2f54eb", value: m.normal ?? 0 },
  { key: "low", label: "低", color: "#bfbfbf", value: m.low ?? 0 },
];

function GpuPanel({ data }: { data: R["gpu"] }) {
  const byNode = new Map<string, GpuAllocation[]>();
  data.allocations.forEach((a) => byNode.set(a.node, [...(byNode.get(a.node) ?? []), a]));
  const nodes = Array.from(new Set([...data.devices.map((d) => d.node), ...data.nodes.map((n) => n.node)]));
  if (!nodes.length) {
    return <Empty description={<span>没有 GPU 数据源。设置 <code>PROM_URL</code>（DCGM）或 <code>GPU_K8S_SOURCE=1</code>（K8s/HAMi 分配）</span>} />;
  }
  return (
    <Row gutter={[16, 16]}>
      {nodes.map((node) => {
        const info = data.nodes.find((n) => n.node === node);
        const devs = data.devices.filter((d) => d.node === node);
        const allocs = byNode.get(node) ?? [];
        return (
          <Col xs={24} xl={12} key={node}>
            <Card size="small" title={<Space>{node}{info?.role && <Tag color={info.role === "inference" ? "blue" : "purple"}>{info.role}</Tag>}
              {info?.model && <Typography.Text type="secondary">{info.model}</Typography.Text>}</Space>}
              extra={info && <Typography.Text type="secondary">GPU {info.gpus} · 可分配 {info.allocatable_gpus}</Typography.Text>}>
              <Row gutter={16}>
                {devs.map((d) => (
                  <Col span={devs.length > 1 ? 12 : 24} key={d.index}>
                    <Space align="start" size={16}>
                      <Gauge size={96} percent={d.util_pct} label={`GPU${d.index} 利用率`} />
                      <div style={{ minWidth: 180 }}>
                        <RatioBar label="显存" value={d.mem_used_mb} total={d.mem_total_mb} unit="MB" />
                        <Typography.Text type="secondary" style={{ fontSize: 12 }}>
                          {d.temp_c != null && `${Math.round(d.temp_c)}°C`} {d.power_w != null && `· ${Math.round(d.power_w)}W`} {d.model}
                        </Typography.Text>
                      </div>
                    </Space>
                  </Col>
                ))}
              </Row>
              {info && Object.keys(info.allocated).length > 0 && (
                <Descriptions size="small" column={3} style={{ marginTop: 8 }}>
                  {Object.entries(info.allocated).map(([k, v]) => <Descriptions.Item key={k} label={k.replace("nvidia.com/", "")}>{v}</Descriptions.Item>)}
                </Descriptions>
              )}
              <Table size="small" rowKey={(a) => `${a.namespace}/${a.pod}`} dataSource={allocs} pagination={false}
                locale={{ emptyText: "没有 GPU Pod" }} style={{ marginTop: 8 }} columns={[
                  { title: "Pod", render: (_: unknown, a: GpuAllocation) => <Tooltip title={a.devices.join(", ")}>{a.namespace}/{a.pod}</Tooltip> },
                  { title: "租户/负载", render: (_: unknown, a: GpuAllocation) => `${a.tenant || "-"} / ${a.workload || "-"}` },
                  { title: "分配", render: (_: unknown, a: GpuAllocation) => a.exclusive ? <Tag color="red">整卡独占</Tag>
                    : <Tag>{a.gpumem_mb ? `${a.gpumem_mb}MB` : a.gpumem_pct ? `${a.gpumem_pct}%` : "?"} · {a.gpucores ?? "?"}% 算力</Tag> },
                  { title: "优先级", dataIndex: "priority_class" },
                  { title: "状态", dataIndex: "phase" },
                ]} />
            </Card>
          </Col>
        );
      })}
    </Row>
  );
}


// 两个页签：资源总览；开发环境与镜像（C-32）
export default function Resources() {
  const [sp, setSp] = useSearchParams();
  return (
    <Tabs activeKey={sp.get("tab") ?? "overview"} onChange={(k) => setSp(k === "overview" ? {} : { tab: k })} destroyInactiveTabPane items={[
      { key: "overview", label: "资源总览", children: <ResourceOverview /> },
      { key: "workspaces", label: "开发环境与镜像", children: <WorkspaceAdmin /> },
    ]} />
  );
}

function ResourceOverview() {
  const [auto, setAuto] = useState(true);
  const q = useQuery({ queryKey: ["resources"], refetchInterval: auto ? 10_000 : false,
    queryFn: async () => (await api.GET("/v1/admin/resources")).data as R });
  const d = q.data;
  return (
    <>
      <PageHeader title="资源与调度" subtitle={d ? `更新于 ${new Date(d.as_of).toLocaleTimeString()}` : "加载中…"}
        extra={<Space>自动刷新 <Switch checked={auto} onChange={setAuto} /></Space>} />
      {d?.gpu.errors.map((e) => <Alert key={e.source} type="warning" showIcon style={{ marginBottom: 12 }} message={`数据源 ${e.source} 不可用`} description={e.error} />)}
      {d && d.preemptions.pending > 0 && <Alert type="error" showIcon style={{ marginBottom: 12 }}
        message={<span>{d.preemptions.pending} 个加急申请等待审批 · <Link to="/admin/approvals">去审批</Link></span>} />}

      <Row gutter={[16, 16]}>
        <Col xs={24} lg={8}>
          <Card title="批处理调度（异步任务）" loading={q.isLoading} style={{ height: "100%" }}>
            {d && (
              <Space direction="vertical" style={{ width: "100%" }} size="middle">
                <Row align="middle">
                  <Col span={12}><Gauge percent={(d.scheduler.utilization ?? 0) * 100} label={`槽位 ${d.scheduler.running}/${d.scheduler.capacity}`} /></Col>
                  <Col span={12}>
                    <Statistic title="排队" value={d.scheduler.queued} />
                    <Statistic title="最长等待" value={fmtWait(d.scheduler.oldest_wait_s)} valueStyle={{ fontSize: 18 }} />
                  </Col>
                </Row>
                <div><Typography.Text type="secondary">运行中（按优先级）</Typography.Text><SegmentBar segments={PRIO_SEG(d.scheduler.running_by_priority)} /></div>
                <div><Typography.Text type="secondary">排队中（按优先级）</Typography.Text><SegmentBar segments={PRIO_SEG(d.scheduler.queued_by_priority)} /></div>
                <Descriptions size="small" column={2}>
                  <Descriptions.Item label="24h 完成">{d.jobs_24h.finished}</Descriptions.Item>
                  <Descriptions.Item label="正在让出">{d.scheduler.pausing}</Descriptions.Item>
                  <Descriptions.Item label="等待 P50">{fmtWait(d.jobs_24h.wait_p50_s)}</Descriptions.Item>
                  <Descriptions.Item label="等待 P95">{fmtWait(d.jobs_24h.wait_p95_s)}</Descriptions.Item>
                </Descriptions>
              </Space>
            )}
          </Card>
        </Col>
        <Col xs={24} lg={8}>
          <Card title="租户占用" loading={q.isLoading} style={{ height: "100%" }}>
            <Table size="small" rowKey="tenant" dataSource={d?.scheduler.tenants ?? []} pagination={false} columns={[
              { title: "租户", dataIndex: "tenant" },
              { title: "运行 / 上限", render: (_: unknown, t: { running: number; limit: number }) => <span style={{ color: t.running >= t.limit ? "#e8a33d" : undefined }}>{t.running}/{t.limit}</span> },
              { title: "排队", dataIndex: "queued" },
              { title: "被暂停", dataIndex: "paused" },
            ]} />
          </Card>
        </Col>
        <Col xs={24} lg={8}>
          <Card title="在线推理与训练" loading={q.isLoading} style={{ height: "100%" }}>
            {d && (
              <Space direction="vertical" style={{ width: "100%" }}>
                {Object.entries(d.inference.limits).map(([k, limit]) => (
                  <RatioBar key={k} label={k === "interactive" ? "交互请求并发（本实例）" : "批量请求并发（本实例）"} value={d.inference.inflight[k] ?? 0} total={limit} />
                ))}
                {d.inference.queue_limits && Object.entries(d.inference.queue_limits).map(([k, qlim]) => (
                  <RatioBar key={`q-${k}`} label={k === "interactive" ? "交互突发缓冲队列" : "批量突发缓冲队列"} value={d.inference.queued?.[k] ?? 0} total={qlim} />
                ))}
                {d.inference.stats && (
                  <Descriptions size="small" column={2}>
                    <Descriptions.Item label="合并防击穿">{d.inference.stats.coalesced_hits}</Descriptions.Item>
                    <Descriptions.Item label="微批最大批">{d.inference.backend?.max_observed_batch ?? 0}</Descriptions.Item>
                  </Descriptions>
                )}
                <Typography.Text type="secondary">训练任务状态</Typography.Text>
                <Space wrap>{Object.entries(d.training_jobs).map(([s, n]) => <Tag key={s}>{s}: {n}</Tag>)}
                  {Object.keys(d.training_jobs).length === 0 && <Typography.Text type="secondary">暂无</Typography.Text>}</Space>
              </Space>
            )}
          </Card>
        </Col>
      </Row>

      <Card title="K8s 集群资源" style={{ marginTop: 16 }} loading={q.isLoading}
        extra={d && <Typography.Text type="secondary">数据源：{d.cluster?.sources.join(" / ") || "未启用"}</Typography.Text>}>
        {d?.cluster && <ClusterPanel data={d.cluster} />}
      </Card>

      <Card title="GPU 节点（DCGM 实际使用 + K8s/HAMi 分配）" style={{ marginTop: 16 }} loading={q.isLoading}
        extra={d && <Typography.Text type="secondary">数据源：{d.gpu.sources.join(" / ") || "无"}</Typography.Text>}>
        {d && <GpuPanel data={d.gpu} />}
      </Card>

      <Row gutter={[16, 16]} style={{ marginTop: 16 }}>
        <Col xs={24} xl={12}>
          <Card title="GPU Lease（全量训练互斥 · 抢占需审批）">
            <Table size="small" rowKey="gpu_id" dataSource={d?.leases ?? []} pagination={false} locale={{ emptyText: "没有训练占用 GPU" }}
              expandable={{ rowExpandable: (l: Lease) => l.waiters.length > 0, expandedRowRender: (l: Lease) => (
                <Table size="small" rowKey="job_id" pagination={false} dataSource={l.waiters.map((w, i) => ({ ...w, pos: i + 1 }))} columns={[
                  { title: "#", dataIndex: "pos", width: 40 }, { title: "排队作业", dataIndex: "job_id" }, { title: "租户", dataIndex: "tenant" },
                  { title: "优先级", dataIndex: "priority" }, { title: "入队", dataIndex: "enqueued_at", render: (t: string) => new Date(t).toLocaleTimeString() },
                ]} />) }}
              columns={[
                { title: "GPU", dataIndex: "gpu_id" }, { title: "持有作业", dataIndex: "job_id" }, { title: "租户", dataIndex: "tenant" },
                { title: "优先级", dataIndex: "priority" },
                { title: "状态", render: (_: unknown, l: Lease) => <Space>{l.state === "preempting" ? <Tag color="orange">让出中 → {l.preempted_by}</Tag> : <Tag color="blue">占用</Tag>}
                  {!l.preemptible && <Tag>不可抢占</Tag>}</Space> },
                { title: "排队", render: (_: unknown, l: Lease) => l.waiters.length },
                { title: "心跳", dataIndex: "heartbeat_at", render: (t: string) => new Date(t).toLocaleTimeString() },
              ]} />
          </Card>
        </Col>
        <Col xs={24} xl={12}>
          <Card title="运行中的异步任务">
            <Table size="small" rowKey="job_id" dataSource={d?.scheduler.running_jobs ?? []} pagination={{ pageSize: 8 }} columns={[
              { title: "任务", dataIndex: "job_id", render: (id: string) => <Typography.Text copyable={{ text: id }}>{id.slice(-12)}</Typography.Text> },
              { title: "租户", dataIndex: "tenant" },
              { title: "优先级", dataIndex: "priority", render: (p: string) => <PriorityTag priority={p} /> },
              { title: "进度", render: (_: unknown, j: RunningJob) => `${j.pages_done}/${j.pages_total ?? "?"}` },
              { title: "", render: (_: unknown, j: RunningJob) => j.preempt_requested && <Tag color="orange">暂停中</Tag> },
            ]} />
          </Card>
        </Col>
      </Row>
    </>
  );
}
