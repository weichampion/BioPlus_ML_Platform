// 生物工程师首页（C-23）：我的任务（推理 / 训练 / 数据集）、待复核、训练用量、我的模型、快捷入口。
// 不展示 GPU、节点等基础设施信息；排队只显示「第几位 · 约多久」。
import type { ReactNode } from "react";
import { Alert, Card, Col, List, Progress, Row, Space, Tag, Typography } from "antd";
import { ClockCircleOutlined, CloudUploadOutlined, DatabaseOutlined, FileSearchOutlined, LineChartOutlined, PlayCircleOutlined } from "@ant-design/icons";
import { useQuery } from "@tanstack/react-query";
import { Link } from "react-router-dom";
import { api } from "../api/client";
import { useAuth } from "../auth";
import { UnifiedTaskTable, useTaskLabel, useUnifiedRows } from "../components/UnifiedTasks";
import { fmtWait, PageHeader, StatCard } from "../components/ui";
import { useModels } from "../hooks";
import { canReview } from "../roles";

function QuickStart({ to, icon, color, title, text }: { to: string; icon: ReactNode; color: string; title: string; text: string }) {
  return (
    <Link to={to} style={{ display: "block", height: "100%" }}>
      <Card hoverable style={{ height: "100%" }} styles={{ body: { display: "flex", gap: 14, alignItems: "flex-start" } }}>
        <div style={{ fontSize: 20, color, background: `${color}14`, borderRadius: 10, width: 42, height: 42, flex: "none",
          display: "flex", alignItems: "center", justifyContent: "center" }}>{icon}</div>
        <div><Typography.Text strong>{title}</Typography.Text><br /><Typography.Text type="secondary">{text}</Typography.Text></div>
      </Card>
    </Link>
  );
}

export default function Home() {
  const { claims } = useAuth();
  const reviewer = canReview(claims);
  const { rows, loading, queue, ml } = useUnifiedRows(8);
  const models = useModels();
  const label = useTaskLabel();
  const review = useQuery({ enabled: reviewer, queryKey: ["review", "counts"], refetchInterval: 30_000,
    queryFn: async () => ((await api.GET("/v1/review/items", { params: { query: { limit: 1 } } })).data as { counts: Record<string, number> }).counts });

  const q = queue;
  const runningJobs = q?.jobs.filter((j) => j.status === "running").length ?? 0;
  const runningTrain = q?.training_jobs.filter((t) => t.status === "running").length ?? 0;
  const queued = q?.jobs.filter((j) => j.status === "queued") ?? [];
  const firstQueued = queued.map((j) => j.queue).filter(Boolean).sort((a, b) => (a!.position ?? 0) - (b!.position ?? 0))[0];
  const waitingTrain = q?.training_jobs.filter((t) => t.waiting_gpu).length ?? 0;
  const usage = q?.usage;
  const hour = new Date().getHours();
  const hello = hour < 12 ? "上午好" : hour < 18 ? "下午好" : "晚上好";
  const pendingReview = review.data?.pending ?? 0;

  return (
    <>
      <PageHeader title={`${hello}，${claims?.sub}`}
        subtitle={`${runningJobs + runningTrain} 个任务在运行，${queued.length + waitingTrain} 个在排队${reviewer ? `，${pendingReview} 条结果等你复核` : ""}`} />
      <Row gutter={[16, 16]}>
        <Col xs={12} lg={6}><StatCard title="运行中" value={runningJobs + runningTrain} icon={<PlayCircleOutlined />} loading={!q}
          footer={`${runningJobs} 个推理 · ${runningTrain} 个训练`} /></Col>
        <Col xs={12} lg={6}><StatCard title="排队中" value={queued.length + waitingTrain} icon={<ClockCircleOutlined />} color="#b45309" loading={!q}
          footer={firstQueued?.position ? `最前面的在第 ${firstQueued.position} 位${firstQueued.eta_s != null ? ` · 约 ${fmtWait(firstQueued.eta_s)}` : ""}`
            : waitingTrain ? `${waitingTrain} 个训练在等资源` : "没有排队的任务"} /></Col>
        {reviewer && <Col xs={12} lg={6}><StatCard title="待复核" value={pendingReview} icon={<FileSearchOutlined />} color="#6b21a8"
          footer={<Link to="/queue">开始复核 →</Link>} /></Col>}
        {ml && usage && <Col xs={12} lg={6}><StatCard title="本月训练用量" value={usage.gpu_hours_month.toFixed(1)}
          suffix={`/ ${usage.gpu_hours_quota} GPU·时`} icon={<LineChartOutlined />} color="#15803d"
          footer={<Progress percent={Math.round((usage.gpu_hours_month / (usage.gpu_hours_quota || 1)) * 100)} size="small"
            status={usage.gpu_hours_month >= usage.gpu_hours_quota * 0.9 ? "exception" : "normal"} />} /></Col>}
      </Row>

      <Row gutter={[16, 16]} style={{ marginTop: 16 }}>
        <Col xs={24} md={8}><QuickStart to="/new?kind=infer" icon={<CloudUploadOutlined />} color="#2f54eb" title="上传并推理"
          text="图片即时出结果，PDF 自动排队" /></Col>
        {ml && <Col xs={24} md={8}><QuickStart to="/new?kind=train" icon={<LineChartOutlined />} color="#15803d" title="训练新模型"
          text="选数据集和训练模板，完成后自动评估" /></Col>}
        {ml && <Col xs={24} md={8}><QuickStart to="/new?kind=data" icon={<DatabaseOutlined />} color="#b45309" title="构建数据集"
          text="从原始数据生成可训练的版本，带门禁报告" /></Col>}
      </Row>

      <Row gutter={[16, 16]} style={{ marginTop: 16 }}>
        <Col xs={24} xl={17}>
          <Card title="我的任务" extra={<Link to="/jobs">全部任务</Link>} styles={{ body: { padding: 0 } }}>
            <UnifiedTaskTable rows={rows} loading={loading} />
          </Card>
        </Col>
        <Col xs={24} xl={7}>
          <Card title="模型" extra={<Link to="/models">模型库</Link>}>
            <List loading={models.isLoading} dataSource={models.data ?? []} locale={{ emptyText: "暂无模型" }} renderItem={(m) => (
              <List.Item>
                <List.Item.Meta title={<Link to={`/models?task=${m.task}`}>{label(m.task)}</Link>}
                  description={<Typography.Text type="secondary" style={{ fontSize: 12 }}>{m.task}</Typography.Text>} />
                <Space direction="vertical" size={2} align="end">
                  {m.stable ? <Tag color="green">线上 {m.stable.semantic_version}</Tag> : m.external ? <Tag color="blue">外部引擎 {m.external}</Tag> : <Tag>未上线</Tag>}
                  {m.canary && <Tag color="orange">灰度 {m.canary.semantic_version} · {m.canary_weight}%</Tag>}
                </Space>
              </List.Item>
            )} />
          </Card>
          <Alert style={{ marginTop: 16 }} type="warning" showIcon message="排队太久？"
            description="在任务上点「申请加急」并写明原因。管理员批准后会优先执行，不需要你关心资源分配。" />
        </Col>
      </Row>
    </>
  );
}
