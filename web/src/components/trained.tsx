// 模型库 · 训练产出的模型（C-37）：代码包 / 开发环境跑出来的模型文件，供后续推理
import { Alert, Button, Modal, Space, Table, Tag, Typography, message } from "antd";
import { useQueryClient } from "@tanstack/react-query";
import { Link } from "react-router-dom";
import { api } from "../api/client";
import type { TrainedModel } from "../api/views";
import { useAuth } from "../auth";
import { DeployModel, ModelServices } from "./services";
import { fmtBytes, fmtNum, InferRun, modelLabel, topMetrics, useTrainedModels } from "./runs";
import { workspaceError } from "./workspaces";

export function TrainedModels() {
  const q = useTrainedModels();
  const qc = useQueryClient();
  const { claims } = useAuth();
  const path = (m: TrainedModel) => ({ params: { path: { model_id: m.model_id } } });
  const download = async (m: TrainedModel) => {
    try {
      const { url } = (await api.POST("/v1/trained-models/{model_id}/download", path(m))).data as { url: string };
      const a = document.createElement("a"); a.href = url; a.click();
    } catch (e) { message.error(workspaceError(e), 8); }
  };
  const remove = (m: TrainedModel) => Modal.confirm({ title: `删除 ${modelLabel(m)}？`, content: "模型文件不能恢复；训练那次运行的结果不受影响。", okText: "删除", okButtonProps: { danger: true }, cancelText: "取消",
    onOk: async () => { try { await api.DELETE("/v1/trained-models/{model_id}", path(m)); await qc.invalidateQueries({ queryKey: ["trained-models"] }); } catch (e) { message.error(workspaceError(e), 8); } } });
  return (
    <>
      {q.isError && <Alert type="warning" showIcon style={{ marginBottom: 12 }} message={workspaceError(q.error)} />}
      <ModelServices />
      <Table<TrainedModel> rowKey="model_id" loading={q.isPending} dataSource={q.data?.items ?? []} pagination={{ pageSize: 20, hideOnSinglePage: true }} scroll={{ x: "max-content" }}
        locale={{ emptyText: "还没有模型；在“开发环境”里上传代码包或提交正式运行，成功后模型会出现在这里" }} columns={[
          { title: "模型", render: (_, m) => <Space><b>{m.name}</b><Tag>v{m.version}</Tag></Space> },
          { title: "指标", render: (_, m) => topMetrics(m.metrics).map(([k, v]) => <Tag key={k}>{k} {fmtNum(v)}</Tag>) },
          { title: "大小", render: (_, m) => `${fmtBytes(m.info.bytes)}${m.info.files > 1 ? `，${m.info.files} 个文件` : ""}` },
          { title: "训练运行", render: (_, m) => <Link to={`/runs/${m.run_id}`}>{m.run_name}</Link> },
          { title: "代码里的路径", render: (_, m) => <Typography.Text code copyable>{m.path}</Typography.Text> },
          { title: "保存", render: (_, m) => `${m.created_by} · ${new Date(m.created_at).toLocaleString()}` },
          { title: "", fixed: "right", render: (_, m) => <Space>
            <InferRun model={m} button={<Button type="primary" size="small">推理</Button>} />
            <DeployModel model={m} button={<Button size="small">部署为在线接口</Button>} />
            <Button size="small" onClick={() => void download(m)}>下载</Button>
            {(claims?.sub === m.created_by || claims?.roles?.includes("admin")) && <Button size="small" onClick={() => remove(m)}>删除</Button>}</Space> },
        ]} />
    </>
  );
}
