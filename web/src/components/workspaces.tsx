// 开发环境（C-32）：工作台与控制台共用的查询、状态标签、启停操作
import { useState } from "react";
import { Button, InputNumber, Modal, Space, Tag, Tooltip, Typography, message } from "antd";
import { useQuery, useQueryClient } from "@tanstack/react-query";
import { api } from "../api/client";
import { ApiError, describeError } from "../api/errors";
import type { Workspace, WorkspaceKind } from "../api/views";

export const KIND: Record<WorkspaceKind, { label: string; color: string }> = {
  python: { label: "Python", color: "blue" }, java: { label: "Java", color: "orange" },
};
const STATE: Record<Workspace["state"], { label: string; color: string }> = {
  running: { label: "运行中", color: "green" }, starting: { label: "启动中", color: "processing" },
  queued: { label: "准备显存", color: "gold" }, stopping: { label: "停止中", color: "default" },
  stopped: { label: "已停止", color: "default" }, failed: { label: "失败", color: "red" }, unknown: { label: "状态未知", color: "default" },
};

/** 集群 / 仲裁器给出的原因比通用错误文案更有用 */
export const workspaceError = (e: unknown) =>
  e instanceof ApiError && typeof e.details.reason === "string" ? e.details.reason : describeError(e);

export function useWorkspaces() {
  return useQuery({ queryKey: ["workspaces"], refetchInterval: 5000,
    queryFn: async () => (await api.GET("/v1/workspaces")).data as { items: Workspace[]; error: string | null } });
}

export const StateTag = ({ ws }: { ws: Workspace }) => (
  <Tooltip title={ws.detail}><Tag color={STATE[ws.state].color}>{STATE[ws.state].label}</Tag></Tooltip>
);
export const specText = (w: Pick<Workspace, "cpu" | "memory_gb" | "gpumem_mb">) =>
  `${w.cpu} 核 · ${w.memory_gb} GB 内存 · ${w.gpumem_mb ? `${(w.gpumem_mb / 1024).toFixed(1)} GB 显存` : "无 GPU"}`;

export const GpuInput = (p: { value?: number; onChange?: (v: number | null) => void; id?: string }) =>
  <InputNumber min={1} max={6} step={0.5} {...p} />;

export function WorkspaceActions({ ws }: { ws: Workspace }) {
  const qc = useQueryClient();
  const [busy, setBusy] = useState(false);
  const [gpuGb, setGpuGb] = useState<number | null>(null);       // 非空 = 正在选显存
  async function act(path: "/v1/workspaces/{workspace_id}/start" | "/v1/workspaces/{workspace_id}/stop", gpumem_mb?: number) {
    setBusy(true);
    try {
      const params = { path: { workspace_id: ws.workspace_id } };
      if (path.endsWith("/start")) await api.POST("/v1/workspaces/{workspace_id}/start", { params, body: gpumem_mb ? { gpumem_mb } : undefined });
      else await api.POST("/v1/workspaces/{workspace_id}/stop", { params });
      setGpuGb(null);
      await qc.invalidateQueries({ queryKey: ["workspaces"] });
    } catch (e) { message.error(workspaceError(e), 8); } finally { setBusy(false); }
  }
  // 先同步打开空白页再跳转，否则会被浏览器当成弹窗拦截
  async function open() {
    const tab = window.open("about:blank", "_blank");
    try {
      const { url } = (await api.POST("/v1/workspaces/{workspace_id}/open", { params: { path: { workspace_id: ws.workspace_id } } })).data as { url: string };
      if (!tab) { message.warning("浏览器拦截了新窗口，请允许本站弹出窗口后重试"); return; }
      tab.opener = null;
      tab.location.replace(url);
    } catch (e) { tab?.close(); message.error(workspaceError(e), 8); }
  }
  const idle = ws.state === "stopped" || ws.state === "failed";
  return (
    <Space size={4}>
      {ws.state === "running" && <Button type="primary" size="small" onClick={open}>打开</Button>}
      {idle && <Button size="small" loading={busy} onClick={() => ws.gpumem_mb ? setGpuGb(ws.gpumem_mb / 1024) : act("/v1/workspaces/{workspace_id}/start")}>启动</Button>}
      <Modal title={`启动 ${ws.name}`} open={gpuGb !== null} okText="启动" cancelText="取消" confirmLoading={busy} okButtonProps={{ disabled: !gpuGb }}
        onCancel={() => setGpuGb(null)} onOk={() => act("/v1/workspaces/{workspace_id}/start", Math.round((gpuGb ?? 0) * 1024))}>
        <Space>显存（GB）<GpuInput value={gpuGb ?? undefined} onChange={(v) => setGpuGb(v ?? 0)} /></Space>
        <div style={{ marginTop: 8 }}><Typography.Text type="secondary">可填 1–6 GB；不够时会提示还能申请多少。</Typography.Text></div>
      </Modal>
      {!idle && ws.state !== "stopping" && <Button size="small" loading={busy} onClick={() => Modal.confirm({
        title: `停止 ${ws.name}？`, content: "这是共用环境，其他人正在运行的代码也会中断；已保存的文件会保留。", okText: "停止", cancelText: "取消",
        onOk: () => act("/v1/workspaces/{workspace_id}/stop") })}>停止</Button>}
    </Space>
  );
}
