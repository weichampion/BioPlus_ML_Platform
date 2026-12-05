import { useState } from "react";
import { Button, Card, Modal, Segmented, Table, Tag, message } from "antd";
import { useInfiniteQuery, useQueryClient } from "@tanstack/react-query";
import { Link } from "react-router-dom";
import { api } from "../api/client";
import { describeError } from "../api/errors";
import type { Job } from "../api/views";
import { JOB_COLORS } from "../components/JobProgress";

export default function Jobs() {
  const [status, setStatus] = useState<string>("all");
  const qc = useQueryClient();
  const q = useInfiniteQuery({
    queryKey: ["jobs", status],
    initialPageParam: undefined as string | undefined,
    queryFn: async ({ pageParam }) => (await api.GET("/v1/jobs", { params: { query: {
      limit: 20, cursor: pageParam, status: status === "all" ? undefined : status } } })).data as { items: Job[]; next_cursor: string | null },
    getNextPageParam: (last) => last.next_cursor ?? undefined,
    refetchInterval: 5000,
  });
  const rows = q.data?.pages.flatMap((p) => p.items) ?? [];

  function cancel(j: Job) {
    Modal.confirm({
      title: `取消任务 ${j.job_id}？`, content: "已处理的页会保留，未开始的页不再调度。", okButtonProps: { danger: true },
      onOk: async () => {
        try {
          await api.DELETE("/v1/jobs/{job_id}", { params: { path: { job_id: j.job_id } } });
          qc.invalidateQueries({ queryKey: ["jobs"] });
        } catch (e) {
          message.error(describeError(e));
        }
      },
    });
  }

  return (
    <Card title="任务" extra={<Segmented value={status} onChange={(v) => setStatus(String(v))}
      options={["all", "queued", "running", "succeeded", "failed", "canceled"]} />}>
      <Table rowKey="job_id" dataSource={rows} loading={q.isLoading} pagination={false} columns={[
        { title: "任务", dataIndex: "job_id", render: (id: string) => <Link to={`/jobs/${id}`}>{id}</Link> },
        { title: "类型", dataIndex: "task" },
        { title: "状态", dataIndex: "status", render: (s: string, j: Job) => <><Tag color={JOB_COLORS[s]}>{s}</Tag>{j.partial && <Tag color="warning">partial</Tag>}</> },
        { title: "进度", render: (_: unknown, j: Job) => `${j.progress.pages_done}/${j.progress.pages_total ?? "?"}` },
        { title: "识别项", render: (_: unknown, j: Job) => j.progress.items_found },
        { title: "创建", dataIndex: "created_at", render: (t: string) => new Date(t).toLocaleString() },
        { title: "", render: (_: unknown, j: Job) => ["queued", "running"].includes(j.status) && <a onClick={() => cancel(j)}>取消</a> },
      ]} />
      {q.hasNextPage && <Button block style={{ marginTop: 12 }} onClick={() => q.fetchNextPage()} loading={q.isFetchingNextPage}>加载更多</Button>}
    </Card>
  );
}
