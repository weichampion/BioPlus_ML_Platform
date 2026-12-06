// 概览：业务用户看"我的任务与排队"，ML 看模型版本，管理员 / SRE 额外看集群容量与待审批
import { Alert, Button, Card, Col, Empty, List, Row, Space, Tag, Typography } from "antd";
import {
  AuditOutlined, ClockCircleOutlined, CloudServerOutlined, FileSearchOutlined, InboxOutlined, PlayCircleOutlined,
} from "@ant-design/icons";
import { useQuery } from "@tanstack/react-query";
import { Link } from "react-router-dom";
import { api } from "../api/client";
import type { MyQueue, Resources } from "../api/views";
import { hasRole, useAuth } from "../auth";
import { blockedText, fmtWait, Gauge, JobStatusTag, PageHeader, PriorityTag, SegmentBar, StatCard } from "../components/ui";

interface ModelRoute { task: string; runtime: string; canary_weight: number;
  stable: { semantic_version: string } | null; canary: { semantic_version: string } | null }

export default function Dashboard() {
  const { claims } = useAuth();
  const isAdmin = hasRole(claims, "admin", "sre");
  const isReviewer = hasRole(claims, "annotator", "ml-engineer", "admin");
  const queue = useQuery({ queryKey: ["my-queue"], refetchInterval: 5000,
    queryFn: async () => (await api.GET("/v1/queue")).data as MyQueue });
  const models = useQuery({ queryKey: ["models"], refetchInterval: 30_000,
    queryFn: async () => ((await api.GET("/v1/models")).data as { models: ModelRoute[] }).models });
  const review = useQuery({ enabled: isReviewer, queryKey: ["review", "counts"], refetchInterval: 30_000,
    queryFn: async () => ((await api.GET("/v1/review/items", { params: { query: { limit: 1 } } })).data as { counts: Record<string, number> }).counts });
  const res = useQuery({ enabled: isAdmin, queryKey: ["resources"], refetchInterval: 10_000,
    queryFn: async () => (await api.GET("/v1/admin/resources")).data as Resources });

  const q = queue.data;
  const running = q?.jobs.filter((j) => j.status === "running").length ?? 0;
  const queued = q?.jobs.filter((j) => j.status === "queued").length ?? 0;
  const hour = new Date().getHours();
  const hello = hour < 12 ? "早上好" : hour < 18 ? "下午好" : "晚上好";

  return (
    <>
      <PageHeader title={`${hello}，${claims?.sub}`} subtitle={`租户 ${q?.tenant ?? "…"} · 实时刷新`}
        extra={<Link to="/workspace"><Button type="primary" icon={<InboxOutlined />}>上传识别</Button></Link>} />
      <Row gutter={[16, 16]}>
        <Col xs={12} lg={6}><StatCard title="运行中的任务" value={running} icon={<PlayCircleOutlined />} loading={queue.isLoading}
          footer={q && `本租户同时运行上限 ${q.limits.max_concurrent_jobs}`} /></Col>
        <Col xs={12} lg={6}><StatCard title="排队中的任务" value={queued} icon={<ClockCircleOutlined />} color="#e8a33d" loading={queue.isLoading}
          footer={q && `排队上限 ${q.limits.max_queued_jobs}，超过将被限流`} /></Col>
        <Col xs={12} lg={6}><StatCard title="集群批处理槽位" value={q ? `${q.cluster.running}/${q.cluster.capacity}` : "…"} icon={<CloudServerOutlined />} color="#22a06b"
          footer={q && `全平台排队 ${q.cluster.queued} 个`} /></Col>
        <Col xs={12} lg={6}>{isReviewer
          ? <StatCard title="待复核" value={review.data?.pending ?? 0} icon={<FileSearchOutlined />} color="#9254de" footer={<Link to="/queue">进入复核队列 →</Link>} />
          : <StatCard title="在线模型" value={models.data?.filter((m) => m.stable).length ?? 0} suffix="个" icon={<AuditOutlined />} color="#9254de" />}</Col>
      </Row>

      <Row gutter={[16, 16]} style={{ marginTop: 16 }}>
        <Col xs={24} xl={14}>
          <Card title="我的任务队列" extra={<Link to="/jobs">全部任务</Link>}>
            {q && q.jobs.length === 0 ? <Empty description="当前没有运行或排队的任务" /> : (
              <List dataSource={q?.jobs ?? []} loading={queue.isLoading} renderItem={(j) => (
                <List.Item actions={[<Link key="d" to={`/jobs/${j.job_id}`}>详情</Link>]}>
                  <List.Item.Meta
                    title={<Space><PriorityTag priority={j.priority} /><span>{j.task_name}</span><Typography.Text type="secondary" copyable={{ text: j.job_id }}>{j.job_id.slice(-10)}</Typography.Text></Space>}
                    description={j.status === "queued"
                      ? <Space><JobStatusTag status={j.status} paused={j.paused_count} />第 {j.queue?.position ?? "?"} 位 · {blockedText(j.queue?.blocked_by)}</Space>
                      : <Space><JobStatusTag status={j.status} />进度 {j.pages_done}/{j.pages_total ?? "?"} 页</Space>} />
                </List.Item>
              )} />
            )}
            {q && q.training_jobs.length > 0 && (
              <Alert style={{ marginTop: 12 }} type="info" showIcon message="训练任务"
                description={q.training_jobs.map((t) => (
                  <div key={t.training_job_id}>{t.task_name} · {t.training_job_id.slice(-10)} · {t.holding_gpu ? `正在使用 ${t.holding_gpu}`
                    : t.waiting_gpu ? `排队等 GPU ${t.waiting_gpu.gpu_id}（第 ${t.waiting_gpu.position} 位）` : t.status}</div>))} />
            )}
          </Card>
        </Col>
        <Col xs={24} xl={10}>
          <Card title="在线模型">
            <List dataSource={models.data ?? []} loading={models.isLoading} renderItem={(m) => (
              <List.Item>
                <List.Item.Meta title={m.task} description={<Space wrap>
                  <Tag>{m.runtime.toUpperCase()}</Tag>
                  {m.stable ? <Tag color="green">stable {m.stable.semantic_version}</Tag> : <Tag>未发布</Tag>}
                  {m.canary && <Tag color="orange">canary {m.canary.semantic_version} · {m.canary_weight}%</Tag>}
                </Space>} />
              </List.Item>
            )} />
          </Card>
        </Col>
      </Row>

      {isAdmin && res.data && (
        <Card title="集群资源（管理员）" style={{ marginTop: 16 }} extra={<Link to="/admin/resources">资源与调度 →</Link>}>
          <Row gutter={24} align="middle">
            <Col xs={24} md={6}><Gauge percent={(res.data.scheduler.utilization ?? 0) * 100} label="批处理槽位占用" /></Col>
            {res.data.gpu.devices.slice(0, 3).map((d) => (
              <Col xs={12} md={4} key={`${d.node}-${d.index}`}><Gauge size={100} percent={d.util_pct} label={`${d.node} · GPU${d.index}`} /></Col>
            ))}
            <Col xs={24} md={6}>
              <Space direction="vertical" style={{ width: "100%" }}>
                <Typography.Text type="secondary">排队任务按优先级</Typography.Text>
                <SegmentBar segments={[
                  { key: "urgent", label: "加急", color: "#e5484d", value: res.data.scheduler.queued_by_priority.urgent ?? 0 },
                  { key: "high", label: "高", color: "#e8a33d", value: res.data.scheduler.queued_by_priority.high ?? 0 },
                  { key: "normal", label: "普通", color: "#2f54eb", value: res.data.scheduler.queued_by_priority.normal ?? 0 },
                  { key: "low", label: "低", color: "#bfbfbf", value: res.data.scheduler.queued_by_priority.low ?? 0 },
                ]} />
                <Typography.Text type="secondary">最长等待 {fmtWait(res.data.scheduler.oldest_wait_s)}</Typography.Text>
                {res.data.preemptions.pending > 0 && <Link to="/admin/approvals"><Tag color="red">{res.data.preemptions.pending} 个加急申请待审批</Tag></Link>}
              </Space>
            </Col>
          </Row>
        </Card>
      )}
    </>
  );
}
