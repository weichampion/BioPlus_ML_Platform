// TaskSpec 列表（ML 工程师，P1）：新增任务类型 = TaskSpec + 插件 + 渲染器，不改发布链路（FR-TASK-02）
import { Card, Collapse, Space, Tag, Typography } from "antd";
import { useTasks } from "../hooks";

export default function Tasks() {
  const q = useTasks();
  return (
    <Card title="能力定义（TaskSpec）" loading={q.isLoading}>
      <Collapse items={(q.data ?? []).map((t) => ({
        key: t.name,
        label: <Space><b>{t.name}</b><Tag>{t.task_type}</Tag><Tag color="blue">v{t.version}</Tag>
          <Tag>{t.spec.runtime?.backend}</Tag><Tag>渲染器 {t.ui.renderer}</Tag></Space>,
        children: <Typography.Paragraph><pre style={{ fontSize: 12 }}>{JSON.stringify(t.spec, null, 2)}</pre></Typography.Paragraph>,
      }))} />
    </Card>
  );
}
