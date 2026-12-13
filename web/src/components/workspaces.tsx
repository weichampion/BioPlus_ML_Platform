// 开发环境（C-32）：工作台与控制台共用的查询、状态标签、启停操作
import { useState } from "react";
import { Alert, Button, Modal, Space, Tag, Tooltip, Typography, message } from "antd";
import { useQuery, useQueryClient } from "@tanstack/react-query";
import { api } from "../api/client";
import { ApiError, describeError } from "../api/errors";
import type { Workspace, WorkspaceKind } from "../api/views";

export const KIND: Record<WorkspaceKind, { label: string; color: string }> = {
  python: { label: "Python", color: "blue" }, java: { label: "Java", color: "orange" },
};
const STATE: Record<Workspace["state"], { label: string; color: string }> = {
  running: { label: "运行中", color: "green" }, starting: { label: "启动中", color: "processing" },
  queued: { label: "等待显存", color: "gold" }, stopping: { label: "停止中", color: "default" },
  stopped: { label: "已停止", color: "default" }, failed: { label: "失败", color: "red" }, unknown: { label: "状态未知", color: "default" },
};

/** 集群 / 仲裁器给出的原因比通用错误文案更有用 */
export const workspaceError = (e: unknown) =>
  e instanceof ApiError && typeof e.details.reason === "string" ? e.details.reason : describeError(e);

export function useWorkspaces(all: boolean) {
  return useQuery({ queryKey: ["workspaces", all], refetchInterval: 5000,
    queryFn: async () => (await api.GET("/v1/workspaces", { params: { query: { all } } })).data as { items: Workspace[]; error: string | null } });
}

export const StateTag = ({ ws }: { ws: Workspace }) => (
  <Tooltip title={ws.detail}><Tag color={STATE[ws.state].color}>{STATE[ws.state].label}</Tag></Tooltip>
);
export const specText = (w: Pick<Workspace, "cpu" | "memory_gb" | "gpumem_mb">) =>
  `${w.cpu} 核 · ${w.memory_gb} GB 内存 · ${w.gpumem_mb ? `${(w.gpumem_mb / 1024).toFixed(1)} GB 显存` : "无 GPU"}`;

export function showPassword(title: string, password: string, note: string) {
  Modal.success({ title, width: 560, content: <Space direction="vertical" style={{ width: "100%" }}>
    <Alert type="warning" showIcon message="密码只显示这一次，请复制后交给使用者" />
    <Typography.Text code copyable>{password}</Typography.Text>
    <Typography.Text type="secondary">{note}</Typography.Text>
  </Space> });
}

export function WorkspaceActions({ ws }: { ws: Workspace }) {
  const qc = useQueryClient();
  const [busy, setBusy] = useState(false);
  async function act(path: "/v1/workspaces/{workspace_id}/start" | "/v1/workspaces/{workspace_id}/stop") {
    setBusy(true);
    try {
      await api.POST(path, { params: { path: { workspace_id: ws.workspace_id } } });
      await qc.invalidateQueries({ queryKey: ["workspaces"] });
    } catch (e) { message.error(workspaceError(e)); } finally { setBusy(false); }
  }
  const idle = ws.state === "stopped" || ws.state === "failed";
  return (
    <Space size={4}>
      {ws.state === "running" && ws.url && <Button type="primary" size="small" href={ws.url} target="_blank" rel="noreferrer">打开</Button>}
      {idle && <Button size="small" loading={busy} onClick={() => act("/v1/workspaces/{workspace_id}/start")}>启动</Button>}
      {!idle && ws.state !== "stopping" && <Button size="small" loading={busy} onClick={() => Modal.confirm({
        title: `停止 ${ws.name}？`, content: "正在运行的代码会中断，已保存的文件会保留。", okText: "停止", cancelText: "取消",
        onOk: () => act("/v1/workspaces/{workspace_id}/stop") })}>停止</Button>}
    </Space>
  );
}
