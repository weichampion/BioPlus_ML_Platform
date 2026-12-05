// 复核队列（FR-DATA-16：按任务类型、置信度、来源、状态筛选；批量领取后进入键盘流）
import { useState } from "react";
import { Button, Card, Form, InputNumber, Select, Space, Statistic, Table, Tag, message } from "antd";
import { useQuery } from "@tanstack/react-query";
import { useNavigate } from "react-router-dom";
import { api } from "../api/client";
import { describeError } from "../api/errors";
import type { ReviewItem } from "../api/views";
import { useTasks } from "../hooks";
import { saveQueue } from "./Review";

export default function Queue() {
  const nav = useNavigate();
  const tasks = useTasks();
  const [filters, setFilters] = useState<{ status: string; task?: string; source?: string; min_conf?: number; max_conf?: number }>({ status: "pending" });
  const q = useQuery({
    queryKey: ["review", "list", filters],
    queryFn: async () => (await api.GET("/v1/review/items", { params: { query: { ...filters, limit: 100 } } })).data as
      { items: ReviewItem[]; counts: Record<string, number> },
    refetchInterval: 10_000,
  });

  async function claim(n: number) {
    try {
      const res = (await api.POST("/v1/review/items/claim", { body: { limit: n, task: filters.task } })).data as { items: ReviewItem[] };
      if (!res.items.length) return message.info("没有可领取的条目");
      saveQueue(res.items.map((i) => i.item_id));
      nav(`/review/${res.items[0].item_id}`);
    } catch (e) {
      message.error(describeError(e));
    }
  }

  return (
    <Card title="复核队列" extra={<Space>
      <Button type="primary" onClick={() => claim(20)}>领取 20 条并开始</Button>
    </Space>}>
      <Space size="large" style={{ marginBottom: 16 }}>
        {Object.entries(q.data?.counts ?? {}).map(([k, v]) => <Statistic key={k} title={k} value={v} />)}
      </Space>
      <Form layout="inline" initialValues={filters} onValuesChange={(_, all) => setFilters(all)} style={{ marginBottom: 16 }}>
        <Form.Item name="status" label="状态"><Select style={{ width: 120 }} options={["pending", "claimed", "accepted", "corrected", "rejected", "all"].map((v) => ({ value: v }))} /></Form.Item>
        <Form.Item name="task" label="任务"><Select allowClear style={{ width: 200 }} options={(tasks.data ?? []).map((t) => ({ value: t.name }))} /></Form.Item>
        <Form.Item name="source" label="来源"><Select allowClear style={{ width: 150 }} options={["low_confidence", "invalid", "audit", "drift", "active"].map((v) => ({ value: v }))} /></Form.Item>
        <Form.Item name="min_conf" label="置信度 ≥"><InputNumber min={0} max={1} step={0.05} /></Form.Item>
        <Form.Item name="max_conf" label="≤"><InputNumber min={0} max={1} step={0.05} /></Form.Item>
      </Form>
      <Table rowKey="item_id" loading={q.isLoading} dataSource={q.data?.items ?? []} size="small"
        onRow={(r) => ({ onDoubleClick: () => { saveQueue((q.data?.items ?? []).map((i) => i.item_id)); nav(`/review/${r.item_id}`); } })}
        columns={[
          { title: "条目", dataIndex: "item_id" },
          { title: "任务", dataIndex: "task_name" },
          { title: "来源", dataIndex: "source", render: (s: string) => <Tag>{s}</Tag> },
          { title: "置信度", dataIndex: "confidence", sorter: (a: ReviewItem, b: ReviewItem) => (a.confidence ?? 0) - (b.confidence ?? 0),
            render: (c: number | null) => (c == null ? "-" : `${(c * 100).toFixed(1)}%`) },
          { title: "模型", dataIndex: "model_version" },
          { title: "状态", dataIndex: "status" },
          { title: "入队", dataIndex: "created_at", render: (t: string) => new Date(t).toLocaleString() },
        ]} />
    </Card>
  );
}
