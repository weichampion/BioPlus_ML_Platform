// 运维控制台 · 平台总览（C-23）：推理 SLO、GPU 使用、批处理队列、在线服务、告警。
import { Alert, Button, Card, Col, Empty, List, Progress, Row, Space, Table, Tag, Tooltip, Typography } from "antd";
import { useQuery } from "@tanstack/react-query";
import { Link } from "react-router-dom";
import { api } from "../../api/client";
import { isServing, type Overview as O, type PlatformAlert, type Resources, type ServiceRow } from "../../api/views";
import { fmtWait, PageHeader, SegmentBar, StatCard } from "../../components/ui";
import { ClusterPanel } from "../../components/ClusterPanel";
import { taskTypeLabel } from "../../roles";

const LEVEL: Record<PlatformAlert["level"], { color: string; label: string }> = {
  critical: { color: "red", label: "严重" }, warning: { color: "orange", label: "警告" }, info: { color: "default", label: "提示" },
};
const ok = (good: boolean | null) => (good == null ? "#5b6472" : good ? "#15803d" : "#b42318");
const pct = (r: number | null | undefined, digits = 2) => (r == null ? "—" : `${(r * 100).toFixed(digits)}%`);

export default function Overview() {
  const ov = useQuery({ queryKey: ["admin-overview"], refetchInterval: 15_000,
    queryFn: async () => (await api.GET("/v1/admin/overview")).data as O });
  const res = useQuery({ queryKey: ["resources"], refetchInterval: 10_000,
    queryFn: async () => (await api.GET("/v1/admin/resources")).data as Resources });
  const slo = ov.data?.slo;
  const s = res.data?.scheduler;
  const devices = res.data?.gpu.devices ?? [];
  const waitingTrain = (res.data?.leases ?? []).reduce((n, l) => n + l.waiters.length, 0);
  const p99Good = slo?.p99_ms == null ? null : slo.p99_ms <= slo.targets.p99_ms;
  const errGood = slo?.error_rate == null ? null : slo.error_rate <= slo.targets.error_rate;
  const source = slo ? (slo.source === "prometheus" ? `Prometheus · 最近 ${slo.window}` : "本实例累计（未配置 Prometheus）") : "";

  return (
    <>
      <PageHeader title="平台总览" subtitle={`推理 SLO、资源、队列与告警${source ? ` · SLO 数据源：${source}` : ""}`} />
      {slo?.error && <Alert type="warning" showIcon style={{ marginBottom: 16 }} message="Prometheus 暂不可用，SLO 显示的是本实例数据" description={slo.error} />}
      <Row gutter={[16, 16]}>
        <Col xs={12} lg={6}><StatCard title="推理 P99 延迟" loading={ov.isLoading} value={slo?.p99_ms != null ? Math.round(slo.p99_ms) : "—"} suffix="ms" color={ok(p99Good)}
          footer={<span style={{ color: ok(p99Good) }}>{p99Good == null ? "暂无数据" : p99Good ? "达标" : "超标"} · 目标 ≤ {slo?.targets.p99_ms} ms</span>} /></Col>
        <Col xs={12} lg={6}><StatCard title="推理错误率（5xx）" loading={ov.isLoading} value={pct(slo?.error_rate)} color={ok(errGood)}
          footer={<span style={{ color: ok(errGood) }}>{errGood == null ? "暂无数据" : errGood ? "达标" : "超标"} · 目标 ≤ {pct(slo?.targets.error_rate, 1)}</span>} /></Col>
        <Col xs={12} lg={6}><StatCard title={slo?.rps != null ? "吞吐" : "累计请求"} loading={ov.isLoading}
          value={slo?.rps != null ? slo.rps : (slo?.requests ?? "—")} suffix={slo?.rps != null ? "次/秒" : "次"}
          footer={`${ov.data?.services.filter(isServing).length ?? 0} 个在线模型`} /></Col>
        <Col xs={12} lg={6}><StatCard title="批处理槽位" loading={res.isLoading} value={s ? `${s.running} / ${s.capacity}` : "—"}
          color={s && s.running >= s.capacity ? "#b42318" : "#2f54eb"}
          footer={s ? `排队 ${s.queued} 个 · 最久等待 ${fmtWait(s.oldest_wait_s)}` : ""} /></Col>
      </Row>

      <Card title="集群资源" extra={<Link to="/admin/resources">资源详情 →</Link>} loading={res.isLoading} style={{ marginTop: 16 }}>
        {res.data?.cluster && <ClusterPanel data={res.data.cluster} compact />}
      </Card>

      <Row gutter={[16, 16]} style={{ marginTop: 16 }}>
        <Col xs={24} xl={14}>
          <Card title="GPU 使用" extra={<Link to="/admin/resources">资源详情 →</Link>} loading={res.isLoading} style={{ height: "100%" }}>
            {devices.length === 0 ? <Empty description={res.data?.gpu.sources.length ? "数据源没有返回 GPU" : "未配置 GPU 数据源（PROM_URL / GPU_K8S_SOURCE / GPU_INVENTORY）"} /> : (
              <Row gutter={[24, 16]}>
                {devices.map((d) => {
                  const mem = d.mem_used_mb != null && d.mem_total_mb ? (d.mem_used_mb / d.mem_total_mb) * 100 : null;
                  const u = d.util_pct ?? 0;
                  return (
                    <Col xs={24} md={12} key={`${d.node}-${d.index}`}>
                      <Space style={{ width: "100%", justifyContent: "space-between" }}>
                        <Typography.Text strong>{d.node} · GPU{d.index}</Typography.Text>
                        <Typography.Text>{d.util_pct == null ? "—" : `${Math.round(u)}%`}</Typography.Text>
                      </Space>
                      <Progress percent={Math.round(u)} showInfo={false} strokeColor={u >= 90 ? "#b45309" : "#2f54eb"} />
                      <Typography.Text type="secondary" style={{ fontSize: 12 }}>
                        {d.model}{mem != null && ` · 显存 ${(d.mem_used_mb! / 1024).toFixed(1)} / ${(d.mem_total_mb! / 1024).toFixed(0)} GB`}
                        {d.temp_c != null && ` · ${Math.round(d.temp_c)}°C`}
                      </Typography.Text>
                    </Col>
                  );
                })}
              </Row>
            )}
          </Card>
        </Col>
        <Col xs={24} xl={10}>
          <Card title="队列" loading={res.isLoading} style={{ height: "100%" }}
            extra={s && s.running >= s.capacity ? <Tag color="red">批处理已满</Tag> : null}>
            {s && <Space direction="vertical" size={14} style={{ width: "100%" }}>
              <Row>
                <Col span={8}><Typography.Text type="secondary">批处理排队</Typography.Text><div style={{ fontSize: 22, fontWeight: 600 }}>{s.queued}</div></Col>
                <Col span={8}><Typography.Text type="secondary">训练等资源</Typography.Text><div style={{ fontSize: 22, fontWeight: 600 }}>{waitingTrain}</div></Col>
                <Col span={8}><Typography.Text type="secondary">24h 等待 P50</Typography.Text><div style={{ fontSize: 22, fontWeight: 600 }}>{fmtWait(res.data?.jobs_24h.wait_p50_s)}</div></Col>
              </Row>
              <SegmentBar segments={[
                { key: "urgent", label: "加急", color: "#b42318", value: s.queued_by_priority.urgent ?? 0 },
                { key: "high", label: "高", color: "#b45309", value: s.queued_by_priority.high ?? 0 },
                { key: "normal", label: "普通", color: "#2f54eb", value: s.queued_by_priority.normal ?? 0 },
                { key: "low", label: "低", color: "#a3aab8", value: s.queued_by_priority.low ?? 0 },
              ]} />
              <Link to="/admin/approvals"><Button block type={res.data?.preemptions.pending ? "primary" : "default"}>
                {res.data?.preemptions.pending ? `处理 ${res.data.preemptions.pending} 个加急申请` : "没有待审批的加急申请"}</Button></Link>
            </Space>}
          </Card>
        </Col>
      </Row>

      <Row gutter={[16, 16]} style={{ marginTop: 16 }}>
        <Col xs={24} xl={14}>
          <Card title="在线推理服务" extra={<Link to="/admin/services">发布记录 →</Link>} styles={{ body: { padding: 0 } }}>
            <Table<ServiceRow> rowKey="task" size="middle" loading={ov.isLoading} dataSource={ov.data?.services ?? []} pagination={false} scroll={{ x: 640 }} columns={[
              { title: "能力", render: (_: unknown, r) => <Space direction="vertical" size={0}>{taskTypeLabel(r.task_type)}
                <Typography.Text type="secondary" style={{ fontSize: 12 }}>{r.task}</Typography.Text></Space> },
              { title: "版本", render: (_: unknown, r) => r.stable ? <Space size={4} wrap>{r.stable}{r.canary && <Tag color="orange">+ {r.canary} · {r.canary_weight}%</Tag>}</Space> : r.external ? <Tag color="blue">外部引擎 {r.external}</Tag> : <Tag>未上线</Tag> },
              { title: slo?.rps != null ? "请求/秒" : "请求数", render: (_: unknown, r) => r.rps ?? r.requests ?? "—" },
              { title: "P99", render: (_: unknown, r) => r.p99_ms == null ? "—" : (
                <Tooltip title={`SLO ≤ ${r.slo.p99_ms} ms`}><span style={{ color: r.p99_ms > r.slo.p99_ms ? "#b42318" : undefined }}>{Math.round(r.p99_ms)} ms</span></Tooltip>) },
              { title: "错误率", render: (_: unknown, r) => pct(r.error_rate) },
            ]} />
          </Card>
        </Col>
        <Col xs={24} xl={10}>
          <Card title="告警" loading={ov.isLoading}>
            <List dataSource={ov.data?.alerts ?? []} locale={{ emptyText: "一切正常" }} renderItem={(a) => (
              <List.Item>
                <Space align="start">
                  <Tag color={LEVEL[a.level].color}>{LEVEL[a.level].label}</Tag>
                  <span>{a.message}{a.hint && <><br /><Typography.Text type="secondary" style={{ fontSize: 12 }}>{a.hint}</Typography.Text></>}</span>
                </Space>
              </List.Item>
            )} />
          </Card>
        </Col>
      </Row>
    </>
  );
}
