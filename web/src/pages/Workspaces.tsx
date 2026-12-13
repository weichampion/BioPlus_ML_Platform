// 工作台 · 开发环境（C-32）：管理员分配给我的 JupyterLab（类似 Colab）
import { Alert, Card, Col, Empty, Row, Space, Tag, Typography } from "antd";
import { PageHeader } from "../components/ui";
import { KIND, specText, StateTag, useWorkspaces, WorkspaceActions } from "../components/workspaces";

export default function Workspaces() {
  const q = useWorkspaces(false);
  const items = q.data?.items ?? [];
  return (
    <>
      <PageHeader title="开发环境" subtitle="在浏览器里写代码、跑训练；长时间不用会自动停止，文件会保留" />
      {q.data?.error && <Alert type="warning" showIcon style={{ marginBottom: 12 }} message="暂时读不到运行状态" description={q.data.error} />}
      {q.isSuccess && !items.length && <Card><Empty description="还没有分配给你的开发环境，请联系管理员创建" /></Card>}
      <Row gutter={[16, 16]}>
        {items.map((w) => (
          <Col xs={24} md={12} xl={8} key={w.workspace_id}>
            <Card title={<Space>{w.name}<Tag color={KIND[w.kind].color}>{KIND[w.kind].label}</Tag></Space>} extra={<StateTag ws={w} />}>
              <Space direction="vertical" size={8} style={{ width: "100%" }}>
                <Typography.Text>{specText(w)}</Typography.Text>
                <Typography.Text type="secondary">镜像 {w.image_name}</Typography.Text>
                {w.detail && <Typography.Text type={w.state === "failed" ? "danger" : "secondary"}>{w.detail}</Typography.Text>}
                <WorkspaceActions ws={w} />
                <Typography.Text type="secondary" style={{ fontSize: 12 }}>打开后需要输入密码，密码由管理员提供</Typography.Text>
              </Space>
            </Card>
          </Col>
        ))}
      </Row>
    </>
  );
}
