// 加急审批（运维控制台）：管理员 / SRE 先看资源评估（是否不足、会暂停谁）再批准 / 驳回。
// ExpediteRequests：工作台「我的任务 → 加急申请」，申请人查看 / 撤回自己的申请（C-23）。
import { useState } from "react";
import { Alert, Button, Card, Col, Descriptions, Empty, Input, List, Modal, Row, Segmented, Space, Spin, Table, Tag, Typography, message } from "antd";
import { CheckOutlined, CloseOutlined, ThunderboltOutlined } from "@ant-design/icons";
import { useQuery, useQueryClient } from "@tanstack/react-query";
import { Link } from "react-router-dom";
import { api } from "../api/client";
import { describeError } from "../api/errors";
import type { PreemptionRequest } from "../api/views";
import { useAuth } from "../auth";
import { isOperator } from "../roles";
import { PageHeader } from "../components/ui";

const STATUS: Record<string, { color: string; label: string }> = {
  pending: { color: "gold", label: "待审批" }, approved: { color: "blue", label: "已批准（待执行）" },
  executed: { color: "green", label: "已执行" }, rejected: { color: "red", label: "已驳回" }, cancelled: { color: "default", label: "已撤回" },
};

function targetLink(r: PreemptionRequest) {
  return r.target_kind === "job" ? <Link to={`/jobs/${r.target_id}`}>任务 {r.target_id.slice(-12)}</Link>
    : <Link to={`/trainings/${r.target_id}`}>训练 {r.target_id.slice(-12)}</Link>;
}

function Assessment({ id }: { id: string }) {
  const q = useQuery({ queryKey: ["preemption-assess", id], refetchInterval: 10_000,
    queryFn: async () => (await api.GET("/v1/preemptions/{request_id}/assessment", { params: { path: { request_id: id } } })).data as
      { assessment: Record<string, any> } });
  if (q.isLoading) return <Spin size="small" />;
  const a = q.data?.assessment;
  if (!a) return <Typography.Text type="danger">评估失败</Typography.Text>;
  return (
    <Space direction="vertical" style={{ width: "100%" }}>
      <Alert type={a.resource_shortage ? "warning" : "success"} showIcon message={a.resource_shortage ? "资源不足" : "资源充足"} description={a.effect} />
      <Descriptions size="small" column={3}>
        <Descriptions.Item label="目标状态">{a.target_status}</Descriptions.Item>
        {a.capacity != null && <Descriptions.Item label="槽位">{a.running}/{a.capacity}</Descriptions.Item>}
        {a.queue_position != null && <Descriptions.Item label="当前排位">第 {a.queue_position} 位</Descriptions.Item>}
        {a.waiting_gpu && <Descriptions.Item label="等待 GPU">{a.waiting_gpu}</Descriptions.Item>}
      </Descriptions>
      {a.would_pause?.length > 0 && (
        <Table size="small" rowKey="job_id" pagination={false} dataSource={a.would_pause} title={() => "批准后将暂停（进度保留，稍后自动继续）"} columns={[
          { title: "任务", dataIndex: "job_id" }, { title: "租户", dataIndex: "tenant" }, { title: "优先级", dataIndex: "priority" },
          { title: "进度", render: (_: unknown, v: any) => `${v.pages_done}/${v.pages_total ?? "?"}` }]} />
      )}
      {a.holder && <Alert type="warning" message={`将要求 ${a.holder.job_id}（租户 ${a.holder.tenant}，优先级 ${a.holder.priority}）保存 checkpoint 后让出 ${a.waiting_gpu}`}
        description={`该作业已被抢占 ${a.holder.times_preempted} 次（上限 3 次，1 小时内最多 1 次）`} />}
    </Space>
  );
}

function RequestList({ items, loading, approver, onCancel }:
  { items: PreemptionRequest[]; loading: boolean; approver?: boolean; onCancel?: (r: PreemptionRequest) => void }) {
  return (
    <List loading={loading} dataSource={items} locale={{ emptyText: "暂无记录" }} renderItem={(r) => (
      <List.Item actions={[r.status === "pending" && onCancel && <a key="c" onClick={() => onCancel(r)}>撤回</a>]}>
        <List.Item.Meta
          title={<Space>{targetLink(r)}<Tag color={STATUS[r.status].color}>{STATUS[r.status].label}</Tag>{approver && <Tag>{r.tenant}</Tag>}</Space>}
          description={<Space direction="vertical" size={2}>
            <span>{r.requested_by}：{r.reason}</span>
            {r.decided_by && <span>审批人 {r.decided_by}{r.decision_note ? `：${r.decision_note}` : ""} · {r.decided_at && new Date(r.decided_at).toLocaleString()}</span>}
            {!!r.victims?.length && <span>已暂停 / 让出：{r.victims.map((v) => <Tag key={v.id}>{v.kind === "job" ? "任务" : "训练"} {v.id.slice(-10)}</Tag>)}</span>}
          </Space>} />
        <Typography.Text type="secondary">{new Date(r.created_at).toLocaleString()}</Typography.Text>
      </List.Item>
    )} />
  );
}

/** 工作台：我的加急申请（只看本租户、可撤回未审批的）。 */
export function ExpediteRequests() {
  const qc = useQueryClient();
  const list = useQuery({ queryKey: ["preemptions", "mine"], refetchInterval: 10_000,
    queryFn: async () => ((await api.GET("/v1/preemptions")).data as { items: PreemptionRequest[] }).items });
  async function cancel(r: PreemptionRequest) {
    try {
      await api.POST("/v1/preemptions/{request_id}/cancel", { params: { path: { request_id: r.request_id } } });
      qc.invalidateQueries({ queryKey: ["preemptions"] });
    } catch (e) { message.error(describeError(e)); }
  }
  return (
    <>
      <Alert type="info" showIcon style={{ marginBottom: 12 }} message="在排队或运行中的任务上点「申请加急」提交；管理员批准后任务会优先执行。" />
      <RequestList items={list.data ?? []} loading={list.isLoading} onCancel={cancel} />
    </>
  );
}

export default function Approvals() {
  const { claims } = useAuth();
  const approver = isOperator(claims);
  const qc = useQueryClient();
  const [view, setView] = useState<string>("pending");
  const list = useQuery({ queryKey: ["preemptions", view], refetchInterval: 10_000,
    queryFn: async () => ((await api.GET("/v1/preemptions", { params: { query: { status: view === "all" ? undefined : view } } })).data as
      { items: PreemptionRequest[] }).items });

  function decide(r: PreemptionRequest, action: "approve" | "reject") {
    let note = "";
    Modal.confirm({
      title: action === "approve" ? "批准加急？" : "驳回申请？",
      okText: action === "approve" ? "批准并执行" : "驳回", okButtonProps: { danger: action === "reject" },
      content: <Space direction="vertical" style={{ width: "100%" }}>
        <Typography.Text>{r.requested_by} · {r.reason}</Typography.Text>
        <Input.TextArea rows={2} placeholder="审批意见（写入审计）" onChange={(e) => { note = e.target.value; }} />
      </Space>,
      onOk: async () => {
        try {
          const path = action === "approve" ? "/v1/preemptions/{request_id}/approve" : "/v1/preemptions/{request_id}/reject";
          const out = (await api.POST(path, { params: { path: { request_id: r.request_id } }, body: { note } })).data as PreemptionRequest;
          message.success(action === "reject" ? "已驳回" : out.victims?.length ? `已执行：暂停 ${out.victims.length} 个低优任务` : "已批准：已提升为最高优先级");
          qc.invalidateQueries({ queryKey: ["preemptions"] });
          qc.invalidateQueries({ queryKey: ["resources"] });
        } catch (e) {
          message.error(describeError(e));
          throw e;
        }
      },
    });
  }
  const items = list.data ?? [];
  return (
    <>
      <PageHeader title="加急审批" subtitle="只有资源不足时才会暂停低优先级任务；被暂停任务的进度会保留并自动继续"
        extra={<Segmented value={view} onChange={(v) => setView(String(v))} options={[
          { value: "pending", label: "待审批" }, { value: "executed", label: "已执行" }, { value: "approved", label: "已批准" },
          { value: "rejected", label: "已驳回" }, { value: "all", label: "全部" }]} />} />
      {approver && view === "pending" ? (
        items.length === 0 ? <Card><Empty description="没有待审批的申请" /></Card> : (
          <Row gutter={[16, 16]}>
            {items.map((r) => (
              <Col xs={24} xl={12} key={r.request_id}>
                <Card title={<Space><ThunderboltOutlined style={{ color: "#e5484d" }} />{targetLink(r)}<Tag>{r.tenant}</Tag></Space>}
                  extra={<Typography.Text type="secondary">{new Date(r.created_at).toLocaleString()}</Typography.Text>}
                  actions={[
                    <Button key="a" type="link" icon={<CheckOutlined />} disabled={r.requested_by === claims?.sub} onClick={() => decide(r, "approve")}>
                      {r.requested_by === claims?.sub ? "不能审批自己的申请" : "批准"}</Button>,
                    <Button key="r" type="link" danger icon={<CloseOutlined />} onClick={() => decide(r, "reject")}>驳回</Button>]}>
                  <Descriptions size="small" column={1} style={{ marginBottom: 12 }}>
                    <Descriptions.Item label="申请人">{r.requested_by}</Descriptions.Item>
                    <Descriptions.Item label="理由">{r.reason}</Descriptions.Item>
                  </Descriptions>
                  <Assessment id={r.request_id} />
                </Card>
              </Col>
            ))}
          </Row>
        )
      ) : (
        <Card><RequestList items={items} loading={list.isLoading} approver /></Card>
      )}
    </>
  );
}
