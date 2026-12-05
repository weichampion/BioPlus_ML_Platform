// 发布控制台（FR-WEB-04：版本、门禁报告、canary 权重、回滚按钮、审计记录；AC-WEB-04：全程无 kubectl）
// FR-WEB-06：破坏性操作（回滚/转正）二次确认，后端写审计
import { useState } from "react";
import { Alert, Button, Card, Descriptions, Drawer, Input, Modal, Slider, Space, Table, Tag, Timeline, Typography, message } from "antd";
import { useQuery, useQueryClient } from "@tanstack/react-query";
import { api } from "../api/client";
import { describeError } from "../api/errors";
import type { Release } from "../api/views";
import { hasRole, useAuth } from "../auth";

const STATE_COLOR: Record<string, string> = {
  CANARY: "processing", SUCCEEDED: "success", ROLLED_BACK: "warning", GATE_FAILED: "error", LOAD_FAILED: "error",
  WARMUP_FAILED: "error", FAILED: "error", REJECTED: "error",
};

interface ModelRoute { task: string; model: string; runtime: string; canary_weight: number;
  stable: { release_id: string; semantic_version: string } | null; canary: { release_id: string; semantic_version: string } | null }

function GateReports({ rel }: { rel: Release }) {
  const step = rel.steps?.find((s) => s.step === "GATE_REPORT");
  if (!step) return <Typography.Text type="secondary">尚无门禁报告</Typography.Text>;
  const reports = step.output?.reports ?? {};
  return (
    <Table size="small" pagination={false} rowKey="layer"
      dataSource={Object.entries(reports).map(([layer, r]: [string, any]) => ({ layer, ...r }))}
      columns={[
        { title: "层", dataIndex: "layer" },
        { title: "结果", dataIndex: "passed", render: (p: boolean) => <Tag color={p ? "green" : "red"}>{p ? "通过" : "失败"}</Tag> },
        { title: "绑定 manifest", dataIndex: "artifact_manifest_sha256", render: (s: string) => <code>{s?.slice(0, 12)}</code> },
        { title: "失败原因", dataIndex: "failures", render: (f: string[]) => (f ?? []).join("; ") },
      ]} />
  );
}

function ReleaseDrawer({ id, onClose }: { id: string; onClose: () => void }) {
  const qc = useQueryClient();
  const { claims } = useAuth();
  const canOperate = hasRole(claims, "ml-engineer", "admin", "sre");
  const q = useQuery({ queryKey: ["release", id], refetchInterval: 3000,
    queryFn: async () => (await api.GET("/v1/releases/{release_id}", { params: { path: { release_id: id } } })).data as Release });
  const [weight, setWeight] = useState<number | null>(null);
  const rel = q.data;
  const refresh = () => { qc.invalidateQueries({ queryKey: ["release"] }); qc.invalidateQueries({ queryKey: ["releases"] }); qc.invalidateQueries({ queryKey: ["models"] }); };

  async function act(fn: () => Promise<unknown>, ok: string) {
    try { await fn(); message.success(ok); refresh(); } catch (e) { message.error(describeError(e)); }
  }
  function rollback() {
    let reason = "";
    Modal.confirm({
      title: `回滚 ${rel?.semantic_version}？`, okText: "确认回滚", okButtonProps: { danger: true },
      content: <Space direction="vertical" style={{ width: "100%" }}>
        <Typography.Text>只切换路由（≤ 10s），不重建引擎、不重启服务；操作会写入审计。</Typography.Text>
        <Input.TextArea placeholder="原因（必填）" onChange={(e) => { reason = e.target.value; }} />
      </Space>,
      onOk: () => {
        if (!reason.trim()) { message.warning("请填写原因"); return Promise.reject(); }
        return act(() => api.POST("/v1/releases/{release_id}/rollback", { params: { path: { release_id: id } }, body: { reason } }), "已回滚");
      },
    });
  }
  function promote() {
    Modal.confirm({ title: `将 ${rel?.semantic_version} 转正为 stable？`, onOk: () =>
      act(() => api.POST("/v1/releases/{release_id}/promote", { params: { path: { release_id: id } } }), "已转正") });
  }

  return (
    <Drawer open width={760} title={`发布 ${id}`} onClose={onClose}>
      {rel && (
        <Space direction="vertical" style={{ width: "100%" }} size="large">
          <Descriptions bordered size="small" column={2}>
            <Descriptions.Item label="任务">{rel.task_name}</Descriptions.Item>
            <Descriptions.Item label="版本">{rel.semantic_version}</Descriptions.Item>
            <Descriptions.Item label="状态"><Tag color={STATE_COLOR[rel.state]}>{rel.state}</Tag></Descriptions.Item>
            <Descriptions.Item label="运行时"><Tag>{rel.runtime.toUpperCase()}</Tag>{rel.dry_run && <Tag>dry-run</Tag>}</Descriptions.Item>
            <Descriptions.Item label="Triton 版本" span={2}>{rel.models.map((m) => <Tag key={m.triton_name}>{m.triton_name}:{m.triton_version}</Tag>)}</Descriptions.Item>
            <Descriptions.Item label="manifest" span={2}><code>{rel.manifest_sha256 ?? "-"}</code></Descriptions.Item>
          </Descriptions>
          {rel.error && <Alert type="error" message={rel.error.code} description={rel.error.detail} />}
          {rel.state === "CANARY" && canOperate && (
            <Card size="small" title={`灰度权重：${weight ?? rel.canary_weight}%`}>
              <Slider min={0} max={100} value={weight ?? rel.canary_weight} onChange={setWeight}
                marks={{ 0: "0", 1: "1", 5: "5", 25: "25", 50: "50", 100: "100" }} />
              <Space>
                <Button disabled={weight === null} onClick={() => act(() => api.POST("/v1/releases/{release_id}/weight",
                  { params: { path: { release_id: id } }, body: { weight: weight ?? 0 } }), "权重已更新").then(() => setWeight(null))}>应用权重</Button>
                <Button type="primary" onClick={promote}>转正 (promote)</Button>
                <Button danger onClick={rollback}>回滚</Button>
              </Space>
            </Card>
          )}
          {rel.state === "SUCCEEDED" && canOperate && <Button danger onClick={rollback}>回滚到上一版本</Button>}
          <Card size="small" title="门禁报告"><GateReports rel={rel} /></Card>
          <Card size="small" title="状态时间线与审计">
            <Timeline items={(rel.events ?? []).map((e) => ({
              color: e.event.includes("FAILED") || e.event.includes("violation") ? "red" : "blue",
              children: <><b>{e.event}</b> · {e.actor} · {new Date(e.created_at).toLocaleString()}
                {e.payload && Object.keys(e.payload).length > 0 && <pre style={{ fontSize: 11, margin: 0 }}>{JSON.stringify(e.payload)}</pre>}</>,
            }))} />
          </Card>
        </Space>
      )}
    </Drawer>
  );
}

export default function Releases() {
  const [open, setOpen] = useState<string | null>(null);
  const models = useQuery({ queryKey: ["models"], refetchInterval: 5000,
    queryFn: async () => ((await api.GET("/v1/models")).data as { models: ModelRoute[] }).models });
  const list = useQuery({ queryKey: ["releases"], refetchInterval: 5000,
    queryFn: async () => ((await api.GET("/v1/releases", { params: { query: { limit: 50 } } })).data as { items: Release[] }).items });
  return (
    <Space direction="vertical" style={{ width: "100%" }} size="large">
      <Card title="线上路由">
        <Table rowKey="model" size="small" pagination={false} dataSource={models.data ?? []} columns={[
          { title: "任务", dataIndex: "task" },
          { title: "运行时", dataIndex: "runtime", render: (r: string) => <Tag>{r.toUpperCase()}</Tag> },
          { title: "stable", render: (_: unknown, m: ModelRoute) => m.stable ? `${m.stable.semantic_version}（${m.stable.release_id}）` : "-" },
          { title: "canary", render: (_: unknown, m: ModelRoute) => m.canary ? <a onClick={() => setOpen(m.canary!.release_id)}>{m.canary.semantic_version}</a> : "-" },
          { title: "权重", dataIndex: "canary_weight", render: (w: number) => `${w}%` },
        ]} />
      </Card>
      <Card title="发布">
        <Table rowKey="release_id" size="small" loading={list.isLoading} dataSource={list.data ?? []}
          onRow={(r) => ({ onClick: () => setOpen(r.release_id), style: { cursor: "pointer" } })} columns={[
            { title: "发布", dataIndex: "release_id" },
            { title: "任务", dataIndex: "task_name" },
            { title: "版本", dataIndex: "semantic_version" },
            { title: "状态", dataIndex: "state", render: (s: string) => <Tag color={STATE_COLOR[s]}>{s}</Tag> },
            { title: "运行时", dataIndex: "runtime" },
            { title: "权重", dataIndex: "canary_weight" },
            { title: "发起", dataIndex: "requested_by" },
            { title: "时间", dataIndex: "created_at", render: (t: string) => new Date(t).toLocaleString() },
          ]} />
      </Card>
      {open && <ReleaseDrawer id={open} onClose={() => setOpen(null)} />}
    </Space>
  );
}
