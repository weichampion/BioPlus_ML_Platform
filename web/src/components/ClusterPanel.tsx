// 管理员 / SRE：K8s 集群节点、Pod、命名空间与异常工作负载（真实 K8s API）
import { Alert, Card, Col, Empty, Progress, Row, Space, Table, Tag, Tooltip, Typography } from "antd";
import type { Cluster } from "../api/views";
import { StatCard } from "./ui";

function uptime(s: number | null): string {
  if (s == null) return "—";
  const d = Math.floor(s / 86400);
  if (d > 0) return `${d}d`;
  const h = Math.floor(s / 3600);
  return h > 0 ? `${h}h` : `${Math.floor(s / 60)}m`;
}
const gb = (mb: number | null | undefined) => (mb == null ? "—" : (mb / 1024).toFixed(1));
const pct = (used: number | null, total: number) => (used == null || total <= 0 ? null : (used / total) * 100);

export function ClusterPanel({ data, compact = false }: { data: Cluster; compact?: boolean }) {
  if (!data.sources.length) {
    return <Empty description={<span>未启用 K8s 集群数据源。设置 <code>K8S_CLUSTER_SOURCE=1</code>（集群内用 ServiceAccount，宿主机用 kubeconfig）</span>} />;
  }
  const t = data.totals;
  const cpuPct = pct(t.cpu_used, t.cpu_cores);
  const memPct = pct(t.memory_used, t.memory_mb);
  return (
    <Space direction="vertical" size={16} style={{ width: "100%" }}>
      {data.errors.map((e) => <Alert key={e.source} type="warning" showIcon message={`集群数据源 ${e.source} 部分不可用`} description={e.error} />)}
      <Row gutter={[16, 16]}>
        <Col xs={12} lg={6}><StatCard title="节点" value={`${t.ready} / ${t.nodes}`} color={t.ready === t.nodes ? "#15803d" : "#b42318"}
          footer={t.nodes === t.ready ? "全部 Ready" : "存在 NotReady 节点"} /></Col>
        <Col xs={12} lg={6}><StatCard title="Pod" value={`${t.pods_running} / ${t.pods}`} color={t.pods_problem ? "#b45309" : "#2f54eb"}
          footer={`异常 ${t.pods_problem} · 重启 ${t.restarts}`} /></Col>
        <Col xs={12} lg={6}><StatCard title="CPU" value={t.cpu_used == null ? `${t.cpu_requested}` : `${t.cpu_used.toFixed(2)}`}
          suffix={t.cpu_used == null ? "核请求" : `/ ${t.cpu_cores} 核`} color={cpuPct != null && cpuPct >= 90 ? "#b42318" : "#2f54eb"}
          footer={t.cpu_used == null ? "metrics-server 不可用，显示 requests" : `使用率 ${cpuPct?.toFixed(0)}% · 请求 ${t.cpu_requested.toFixed(2)} 核`} /></Col>
        <Col xs={12} lg={6}><StatCard title="内存" value={t.memory_used == null ? gb(t.memory_requested) : gb(t.memory_used)}
          suffix={t.memory_used == null ? "GiB 请求" : `/ ${gb(t.memory_mb)} GiB`} color={memPct != null && memPct >= 90 ? "#b42318" : "#2f54eb"}
          footer={t.memory_used == null ? "metrics-server 不可用，显示 requests" : `使用率 ${memPct?.toFixed(0)}% · 请求 ${gb(t.memory_requested)} GiB`} /></Col>
      </Row>
      <Card title="K8s 节点" extra={<Typography.Text type="secondary">GPU 物理卡 {t.gpu_physical} · vGPU 槽位 {t.gpu_slots} · 已申请 {t.gpu_requested}</Typography.Text>}>
        <Table size="small" rowKey="name" dataSource={data.nodes} pagination={false} scroll={{ x: 980 }} columns={[
          { title: "节点", render: (_: unknown, n: Cluster["nodes"][number]) => <Space direction="vertical" size={0}>
            <Typography.Text strong>{n.name}</Typography.Text>
            <Space size={4} wrap>{n.roles.map((r) => <Tag key={r}>{r}</Tag>)}{n.unschedulable && <Tag color="orange">cordon</Tag>}
              <Typography.Text type="secondary" style={{ fontSize: 12 }}>{n.internal_ip}</Typography.Text></Space>
          </Space> },
          { title: "状态", width: 90, render: (_: unknown, n: Cluster["nodes"][number]) => <Tag color={n.ready ? "green" : "red"}>{n.ready ? "Ready" : "NotReady"}</Tag> },
          { title: "CPU", width: 170, render: (_: unknown, n: Cluster["nodes"][number]) => {
            const p = pct(n.cpu.used, n.cpu.allocatable);
            return <Space direction="vertical" size={0} style={{ width: 150 }}>
              <Typography.Text>{n.cpu.used == null ? `${n.cpu.requested.toFixed(1)} 请求` : `${n.cpu.used.toFixed(2)} / ${n.cpu.allocatable} 核`}</Typography.Text>
              <Progress percent={p == null ? 0 : Math.round(p)} showInfo={false} size="small" status={p != null && p >= 90 ? "exception" : "normal"} />
            </Space>;
          } },
          { title: "内存", width: 170, render: (_: unknown, n: Cluster["nodes"][number]) => {
            const p = pct(n.memory_mb.used, n.memory_mb.allocatable);
            return <Space direction="vertical" size={0} style={{ width: 150 }}>
              <Typography.Text>{n.memory_mb.used == null ? `${gb(n.memory_mb.requested)} 请求` : `${gb(n.memory_mb.used)} / ${gb(n.memory_mb.allocatable)} GiB`}</Typography.Text>
              <Progress percent={p == null ? 0 : Math.round(p)} showInfo={false} size="small" status={p != null && p >= 90 ? "exception" : "normal"} />
            </Space>;
          } },
          { title: "Pod", width: 90, render: (_: unknown, n: Cluster["nodes"][number]) => `${n.pods.count} / ${n.pods.allocatable}` },
          { title: "GPU", width: 190, render: (_: unknown, n: Cluster["nodes"][number]) => n.gpu.slots
            ? <Space direction="vertical" size={0}><Tag color="blue">{n.gpu.product || "GPU"} × {n.gpu.physical}</Tag>
              <Typography.Text type="secondary" style={{ fontSize: 12 }}>vGPU {n.gpu.requested}/{n.gpu.allocatable} · {n.gpu.memory_mb ? `${n.gpu.memory_mb} MB/卡` : "—"}</Typography.Text></Space>
            : <Typography.Text type="secondary">—</Typography.Text> },
          { title: "运行", width: 80, render: (_: unknown, n: Cluster["nodes"][number]) => uptime(n.age_s) },
        ]} />
      </Card>
      {!compact && (data.services?.length || data.volcano?.queues?.length) ? (
        <Row gutter={[16, 16]}>
          <Col xs={24} xl={14}>
            <Card title="已融合 K8s 集群基础设施服务" size="small">
              <Table size="small" rowKey={(s) => `${s.namespace}/${s.name}`} dataSource={data.services ?? []} pagination={{ pageSize: 6 }}
                locale={{ emptyText: "暂无融合服务" }} columns={[
                  { title: "服务", render: (_: unknown, s: NonNullable<Cluster["services"]>[number]) => <Typography.Text strong>{s.namespace}/{s.name}</Typography.Text> },
                  { title: "角色", render: (_: unknown, s: NonNullable<Cluster["services"]>[number]) => <Tag color="blue">{s.role}</Tag> },
                  { title: "类型", dataIndex: "type" },
                  { title: "ClusterIP / 端口", render: (_: unknown, s: NonNullable<Cluster["services"]>[number]) =>
                    `${s.cluster_ip ?? "—"} : ${s.ports.join(",")}${s.node_ports.length ? ` (NodePort ${s.node_ports.join(",")})` : ""}` },
                ]} />
            </Card>
          </Col>
          <Col xs={24} xl={10}>
            <Card title="Volcano 批处理与多租户队列" size="small"
              extra={data.volcano && <Typography.Text type="secondary">PodGroups {data.volcano.podgroups.total}</Typography.Text>}>
              <Table size="small" rowKey="name" dataSource={data.volcano?.queues ?? []} pagination={false}
                locale={{ emptyText: "未检测到 Volcano Queue" }} columns={[
                  { title: "队列", dataIndex: "name", render: (n: string) => <Typography.Text strong>{n}</Typography.Text> },
                  { title: "状态", dataIndex: "state", render: (s: string) => <Tag color={s === "Open" ? "green" : "orange"}>{s}</Tag> },
                  { title: "权重", dataIndex: "weight" },
                  { title: "可回收", render: (_: unknown, q: NonNullable<Cluster["volcano"]>["queues"][number]) => q.reclaimable ? "是" : "独占" },
                  { title: "运行/排队", render: (_: unknown, q: NonNullable<Cluster["volcano"]>["queues"][number]) => `${q.running} / ${q.pending + q.inqueue}` },
                ]} />
            </Card>
          </Col>
        </Row>
      ) : null}
      {!compact && <Card title="ResourceQuota" size="small">
        {data.quotas.length === 0 ? <Typography.Text type="secondary">集群未配置 ResourceQuota（平台清单中的 quota 尚未 apply）</Typography.Text> : (
          <Table size="small" rowKey={(q) => `${q.namespace}/${q.name}`} dataSource={data.quotas} pagination={false} columns={[
            { title: "命名空间", dataIndex: "namespace" },
            { title: "名称", dataIndex: "name" },
            { title: "Hard", render: (_: unknown, q: Cluster["quotas"][number]) => Object.entries(q.hard).map(([k, v]) => `${k.replace("requests.", "").replace("limits.", "")}=${v}`).join(" · ") || "—" },
            { title: "Used", render: (_: unknown, q: Cluster["quotas"][number]) => Object.entries(q.used).map(([k, v]) => `${k.replace("requests.", "").replace("limits.", "")}=${v}`).join(" · ") || "—" },
          ]} />
        )}
      </Card>}
      {!compact && <Row gutter={[16, 16]}>
        <Col xs={24} xl={14}>
          <Card title="命名空间工作负载">
            <Table size="small" rowKey="name" dataSource={data.namespaces} pagination={{ pageSize: 8 }} columns={[
              { title: "命名空间", dataIndex: "name" },
              { title: "Pod", render: (_: unknown, n: Cluster["namespaces"][number]) => `${n.running}/${n.pods}` },
              { title: "Pending", dataIndex: "pending" },
              { title: "Failed", dataIndex: "failed" },
              { title: "CPU 请求", render: (_: unknown, n: Cluster["namespaces"][number]) => `${n.cpu_requested.toFixed(2)} 核` },
              { title: "内存请求", render: (_: unknown, n: Cluster["namespaces"][number]) => `${gb(n.memory_mb_requested)} GiB` },
              { title: "GPU", dataIndex: "gpu_requested" },
            ]} />
          </Card>
        </Col>
        <Col xs={24} xl={10}>
          <Card title={`异常 Pod（${data.pods.problems.length}）`}>
            <Table size="small" rowKey={(p) => `${p.namespace}/${p.pod}`} dataSource={data.pods.problems} pagination={{ pageSize: 8 }}
              locale={{ emptyText: "没有异常 Pod" }} columns={[
                { title: "Pod", render: (_: unknown, p: Cluster["pods"]["problems"][number]) => <Tooltip title={p.message}>
                  <Space direction="vertical" size={0}><Typography.Text>{p.namespace}/{p.pod}</Typography.Text>
                    <Typography.Text type="secondary" style={{ fontSize: 12 }}>{p.node ?? "未调度"} · {uptime(p.age_s)}</Typography.Text></Space></Tooltip> },
                { title: "状态", render: (_: unknown, p: Cluster["pods"]["problems"][number]) => <Tag color={p.phase === "Running" ? "orange" : "red"}>{p.phase}</Tag> },
                { title: "原因", dataIndex: "reason" },
                { title: "重启", dataIndex: "restarts" },
              ]} />
          </Card>
        </Col>
      </Row>}
    </Space>
  );
}

