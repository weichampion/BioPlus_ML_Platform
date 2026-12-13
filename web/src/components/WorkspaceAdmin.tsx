// 控制台 · 开发环境与镜像（C-32）：管理员维护镜像，创建 Pod 并分配给模型训练者；SRE 只读
import { useState } from "react";
import { Alert, Button, Card, Form, Input, InputNumber, Modal, Radio, Select, Space, Switch, Table, Tag, Typography, message } from "antd";
import { useQuery, useQueryClient } from "@tanstack/react-query";
import { api } from "../api/client";
import type { TenantRow, Workspace, WorkspaceImage, WorkspaceKind } from "../api/views";
import { hasRole, useAuth } from "../auth";
import { PageHeader } from "./ui";
import { GpuInput, KIND, showPassword, specText, StateTag, useWorkspaces, WorkspaceActions, workspaceError } from "./workspaces";

const KIND_OPTIONS = (Object.keys(KIND) as WorkspaceKind[]).map((k) => ({ value: k, label: KIND[k].label }));
interface NewWorkspace { name: string; owner: string; tenant: string; kind: WorkspaceKind; image_id: string; cpu: number; memory_gb: number; gpu: boolean; gpu_gb: number }
interface NewImage { name: string; kind: WorkspaceKind; image: string; description?: string; components?: string[] }

export function WorkspaceAdmin() {
  const { claims, activeTenant } = useAuth();
  const admin = hasRole(claims, "admin");
  const qc = useQueryClient();
  const list = useWorkspaces(true);
  const images = useQuery({ queryKey: ["workspace-images"],
    queryFn: async () => (await api.GET("/v1/workspace-images")).data as { items: WorkspaceImage[]; allowed_prefixes: string[] } });
  const tenants = useQuery({ queryKey: ["admin-tenants"], enabled: admin,
    queryFn: async () => (await api.GET("/v1/admin/tenants")).data as { items: TenantRow[] } });
  const [dlg, setDlg] = useState<"workspace" | "image" | null>(null);
  const [saving, setSaving] = useState(false);
  const [form] = Form.useForm<NewWorkspace>();
  const kind = Form.useWatch("kind", form) ?? "python";
  const gpu = Form.useWatch("gpu", form);
  const usable = (k: WorkspaceKind) => (images.data?.items ?? []).filter((i) => i.enabled && i.kind === k);

  async function run(fn: () => Promise<void>) {
    setSaving(true);
    try { await fn(); } catch (e) { message.error(workspaceError(e)); } finally {
      setSaving(false);
      qc.invalidateQueries({ queryKey: ["workspaces"] });
      qc.invalidateQueries({ queryKey: ["workspace-images"] });
    }
  }
  const pickKind = (k: WorkspaceKind) => form.setFieldsValue({ image_id: usable(k)[0]?.image_id,
    ...(k === "java" ? { gpu: false, cpu: 2, memory_gb: 4 } : { gpu: true, gpu_gb: 6, cpu: 4, memory_gb: 16 }) });
  function openCreate() {
    setDlg("workspace");
    form.setFieldsValue({ kind: "python", tenant: activeTenant ?? claims?.tenant });
    pickKind("python");
  }
  const create = ({ kind: _kind, gpu: useGpu, gpu_gb, ...v }: NewWorkspace) => run(async () => {
    const body = { ...v, gpumem_mb: useGpu ? Math.round(gpu_gb * 1024) : 0 };
    const r = (await api.POST("/v1/workspaces", { body })).data as { password: string };
    setDlg(null);
    form.resetFields();
    showPassword(`已为 ${body.owner} 创建开发环境`, r.password, "使用者登录平台后，在“开发环境”菜单里打开，首次进入输入这个密码。");
  });
  const addImage = (v: NewImage) => run(async () => {
    await api.POST("/v1/workspace-images", { body: { description: "", components: [], ...v } });
    setDlg(null);
    message.success("镜像已添加");
  });
  const path = (w: Workspace) => ({ params: { path: { workspace_id: w.workspace_id } } });
  const reset = (w: Workspace) => Modal.confirm({ title: `重置 ${w.name} 的密码？`, content: "运行中的环境需要停止再启动后，新密码才生效。", okText: "重置", cancelText: "取消",
    onOk: () => run(async () => {
      const r = (await api.POST("/v1/workspaces/{workspace_id}/reset-password", path(w))).data as { password: string };
      showPassword("新密码", r.password, "停止再启动后生效。");
    }) });
  const remove = (w: Workspace) => Modal.confirm({ title: `删除 ${w.name}？`, content: "Pod 和访问地址会删除，文件仍保留在服务器磁盘上。", okText: "删除", okButtonProps: { danger: true }, cancelText: "取消",
    onOk: () => run(async () => { await api.DELETE("/v1/workspaces/{workspace_id}", path(w)); }) });

  return (
    <>
      <PageHeader title="开发环境与镜像" subtitle="为模型训练者创建带 JupyterLab 的 Pod；长时间不用会自动停止并归还资源"
        extra={admin && <Button type="primary" onClick={openCreate}>创建开发环境</Button>} />
      {list.data?.error && <Alert type="warning" showIcon style={{ marginBottom: 12 }} message="读取运行状态失败" description={list.data.error} />}
      <Card title="开发环境" style={{ marginBottom: 16 }}>
        <Table<Workspace> size="small" rowKey="workspace_id" loading={list.isLoading} dataSource={list.data?.items ?? []} pagination={false}
          scroll={{ x: 960 }} locale={{ emptyText: "还没有开发环境" }} columns={[
            { title: "名称", render: (_: unknown, w) => <Space>{w.name}<Tag color={KIND[w.kind].color}>{KIND[w.kind].label}</Tag></Space> },
            { title: "使用者", render: (_: unknown, w) => `${w.owner} @ ${w.tenant}` },
            { title: "镜像", dataIndex: "image_name" },
            { title: "规格", render: (_: unknown, w) => specText(w) },
            { title: "状态", render: (_: unknown, w) => <Space direction="vertical" size={0}><StateTag ws={w} />
              {w.detail && <Typography.Text type="secondary" style={{ fontSize: 12 }}>{w.detail}</Typography.Text>}</Space> },
            { title: "", render: (_: unknown, w) => admin && <Space size={4}><WorkspaceActions ws={w} />
              <Button type="link" size="small" onClick={() => reset(w)}>重置密码</Button>
              <Button type="link" size="small" danger onClick={() => remove(w)}>删除</Button></Space> },
          ]} />
      </Card>
      <Card title="镜像配置" extra={admin && <Button onClick={() => setDlg("image")}>添加镜像</Button>}>
        <Table<WorkspaceImage> size="small" rowKey="image_id" loading={images.isLoading} dataSource={images.data?.items ?? []} pagination={false}
          scroll={{ x: 960 }} locale={{ emptyText: "还没有镜像" }} columns={[
            { title: "名称", dataIndex: "name" },
            { title: "环境", render: (_: unknown, i) => <Tag color={KIND[i.kind].color}>{KIND[i.kind].label}</Tag> },
            { title: "镜像地址", render: (_: unknown, i) => <Typography.Text code>{i.image}</Typography.Text> },
            { title: "预装组件", render: (_: unknown, i) => i.components.length ? i.components.map((c) => <Tag key={c}>{c}</Tag>) : "-" },
            { title: "说明", dataIndex: "description" },
            { title: "可用", render: (_: unknown, i) => <Switch size="small" aria-label={`${i.name} 是否可用`} checked={i.enabled} disabled={!admin} onChange={(enabled) => run(async () => {
              await api.PATCH("/v1/workspace-images/{image_id}", { params: { path: { image_id: i.image_id } }, body: { enabled } }); })} /> },
          ]} />
      </Card>

      <Modal title="创建开发环境" open={dlg === "workspace"} onCancel={() => setDlg(null)} onOk={() => form.submit()} confirmLoading={saving} okText="创建" cancelText="取消" forceRender>
        <Form name="workspace" form={form} layout="vertical" onFinish={create}>
          <Form.Item name="kind" label="环境"><Radio.Group optionType="button" buttonStyle="solid" options={KIND_OPTIONS} onChange={(e) => pickKind(e.target.value)} /></Form.Item>
          <Form.Item name="image_id" label="镜像" rules={[{ required: true, message: "请选择镜像；没有可选项时先添加镜像" }]}>
            <Select options={usable(kind).map((i) => ({ value: i.image_id, label: i.name }))} /></Form.Item>
          <Form.Item name="name" label="名称" rules={[{ required: true, message: "请填写名称" }]}><Input maxLength={60} placeholder="例如 BART 微调" /></Form.Item>
          <Space align="start">
            <Form.Item name="owner" label="分配给（登录名）" rules={[{ required: true, message: "请填写使用者登录名" }]}><Input placeholder="使用者的平台登录名" /></Form.Item>
            <Form.Item name="tenant" label="使用者所在租户" rules={[{ required: true }]}>
              <Select style={{ width: 200 }} options={(tenants.data?.items ?? []).map((t) => ({ value: t.tenant_id, label: t.tenant_id }))} /></Form.Item>
          </Space>
          <Space align="start">
            <Form.Item name="cpu" label="CPU（核）"><InputNumber min={1} max={8} /></Form.Item>
            <Form.Item name="memory_gb" label="内存（GB）"><InputNumber min={2} max={16} /></Form.Item>
            <Form.Item name="gpu" label="使用 GPU" valuePropName="checked"><Switch /></Form.Item>
            {gpu && <Form.Item name="gpu_gb" label="显存（GB）" initialValue={6} rules={[{ required: true, message: "请填写显存" }]}><GpuInput /></Form.Item>}
          </Space>
          <Alert type="info" showIcon message="显存可填 1–6 GB，所有开发环境合计约 6.5 GB；不够时会直接提示，不排队。使用 GPU 期间 17 号机的语音合成会暂停。" />
        </Form>
      </Modal>
      <Modal title="添加镜像" open={dlg === "image"} onCancel={() => setDlg(null)} footer={null} destroyOnClose>
        <Form<NewImage> name="image" layout="vertical" onFinish={addImage} initialValues={{ kind: "python" }}>
          <Form.Item name="kind" label="环境"><Radio.Group optionType="button" buttonStyle="solid" options={KIND_OPTIONS} /></Form.Item>
          <Form.Item name="name" label="名称" rules={[{ required: true, message: "请填写名称" }]}><Input maxLength={60} /></Form.Item>
          <Form.Item name="image" label="镜像地址" rules={[{ required: true, message: "请填写镜像地址" }]}
            extra={`只允许来自：${images.data?.allowed_prefixes.join("、") || "（未配置）"}；镜像里需要有 python3 和 jupyterlab`}><Input /></Form.Item>
          <Form.Item name="components" label="预装组件（仅用于展示）"><Select mode="tags" open={false} placeholder="输入后回车" /></Form.Item>
          <Form.Item name="description" label="说明"><Input maxLength={300} /></Form.Item>
          <Button type="primary" htmlType="submit" loading={saving}>添加</Button>
        </Form>
      </Modal>
    </>
  );
}
