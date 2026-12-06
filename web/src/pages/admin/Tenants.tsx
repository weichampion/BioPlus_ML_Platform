// 运维控制台 · 租户与配额（C-23）：按租户看运行 / 排队、训练 GPU·时与成本（showback）、今日页数；
// 管理员可修改配额（立即生效、写审计）、新建租户、签发服务账号 API Key（仅显示一次）。SRE 只读。
import { useState } from "react";
import { Alert, Button, Card, Form, Input, InputNumber, Modal, Progress, Select, Space, Table, Typography, message } from "antd";
import { useQuery, useQueryClient } from "@tanstack/react-query";
import { api } from "../../api/client";
import { describeError } from "../../api/errors";
import { QUOTA_FIELDS, type QuotaField, type TenantRow } from "../../api/views";
import { hasRole, useAuth } from "../../auth";
import { PageHeader } from "../../components/ui";

const QUOTA_LABEL: Record<QuotaField, { label: string; unit?: string; defaults: number }> = {
  max_concurrent_jobs: { label: "同时运行的批处理任务", defaults: 2 },
  max_queued_jobs: { label: "排队上限（超过返回 429）", defaults: 50 },
  gpu_hours_month: { label: "月度训练额度", unit: "GPU·时", defaults: 200 },
  daily_pages: { label: "每日页数", defaults: 20000 },
  interactive_rps: { label: "同步推理速率", unit: "次/秒", defaults: 20 },
  interactive_burst: { label: "同步推理突发", unit: "次", defaults: 40 },
  batch_rps: { label: "批处理速率", unit: "次/秒", defaults: 5 },
};
const ROLE_OPTIONS = ["service", "viewer", "annotator", "ml-engineer"].map((r) => ({ value: r, label: r }));
const val = (t: TenantRow, f: QuotaField) => t.quota[f] ?? QUOTA_LABEL[f].defaults;

export default function Tenants() {
  const { claims } = useAuth();
  const admin = hasRole(claims, "admin");
  const qc = useQueryClient();
  const list = useQuery({ queryKey: ["admin-tenants"], refetchInterval: 15_000,
    queryFn: async () => (await api.GET("/v1/admin/tenants")).data as { as_of: string; items: TenantRow[] } });
  const [edit, setEdit] = useState<TenantRow | null>(null);
  const [creating, setCreating] = useState(false);
  const [keyFor, setKeyFor] = useState<string | null>(null);
  const refresh = () => qc.invalidateQueries({ queryKey: ["admin-tenants"] });

  async function saveQuota(v: Record<QuotaField, number>) {
    if (!edit) return;
    const changes = Object.fromEntries(QUOTA_FIELDS.filter((f) => v[f] != null && v[f] !== val(edit, f)).map((f) => [f, v[f]]));
    if (!Object.keys(changes).length) { setEdit(null); return; }
    try {
      await api.PATCH("/v1/admin/tenants/{tenant_id}/quota", { params: { path: { tenant_id: edit.tenant_id } }, body: changes });
      message.success("配额已更新，立即生效");
      setEdit(null);
      refresh();
    } catch (e) { message.error(describeError(e)); }
  }
  async function createTenant(v: { tenant_id: string; name: string }) {
    try {
      await api.POST("/v1/admin/tenants", { body: { ...v, interactive_rps: QUOTA_LABEL.interactive_rps.defaults,
        interactive_burst: QUOTA_LABEL.interactive_burst.defaults, batch_rps: QUOTA_LABEL.batch_rps.defaults,
        daily_pages: QUOTA_LABEL.daily_pages.defaults } });
      message.success(`已创建租户 ${v.tenant_id}`);
      setCreating(false);
      refresh();
    } catch (e) { message.error(describeError(e)); }
  }
  async function createKey(v: { roles: string[]; description: string }) {
    if (!keyFor) return;
    try {
      const r = (await api.POST("/v1/admin/api-keys", { body: { tenant_id: keyFor, ...v } })).data as { key_id: string; api_key: string };
      setKeyFor(null);
      Modal.success({ title: "API Key 已签发", width: 560, content: <Space direction="vertical" style={{ width: "100%" }}>
        <Alert type="warning" showIcon message="只显示这一次，请立即保存" />
        <Typography.Text code copyable>{r.api_key}</Typography.Text>
      </Space> });
    } catch (e) { message.error(describeError(e)); }
  }

  return (
    <>
      <PageHeader title="租户与配额" subtitle={`本月训练用量按 GPU·时 showback${admin ? "；修改配额立即生效并写入审计" : "；SRE 只读，修改需管理员"}`}
        extra={admin && <Button type="primary" onClick={() => setCreating(true)}>新建租户</Button>} />
      <Card styles={{ body: { padding: 0 } }}>
        <Table<TenantRow> rowKey="tenant_id" loading={list.isLoading} dataSource={list.data?.items ?? []} pagination={false} scroll={{ x: 960 }} columns={[
          { title: "租户", render: (_: unknown, t) => <Space direction="vertical" size={0}><b>{t.tenant_id}</b>
            <Typography.Text type="secondary" style={{ fontSize: 12 }}>{t.name}</Typography.Text></Space> },
          { title: "运行 / 上限", render: (_: unknown, t) => `${t.usage.running} / ${val(t, "max_concurrent_jobs")}` },
          { title: "排队 / 上限", render: (_: unknown, t) => `${t.usage.queued} / ${val(t, "max_queued_jobs")}` },
          { title: "本月训练", width: 220, render: (_: unknown, t) => {
            const q = val(t, "gpu_hours_month");
            const p = q ? Math.min(100, Math.round((t.usage.gpu_hours_month / q) * 100)) : 0;
            return <div><Typography.Text style={{ fontSize: 12 }}>{t.usage.gpu_hours_month.toFixed(1)} / {q} GPU·时</Typography.Text>
              <Progress percent={p} size="small" status={p >= 90 ? "exception" : "normal"} /></div>;
          } },
          { title: "本月成本", render: (_: unknown, t) => `¥${t.usage.cost_cny_month.toFixed(2)}` },
          { title: "今日页数", render: (_: unknown, t) => `${t.usage.pages_today} / ${val(t, "daily_pages")}` },
          { title: "", render: (_: unknown, t) => admin && <Space size={0}>
            <Button type="link" onClick={() => setEdit(t)}>修改配额</Button>
            <Button type="link" onClick={() => setKeyFor(t.tenant_id)}>签发 API Key</Button></Space> },
        ]} />
      </Card>

      <Modal open={!!edit} title={`修改配额 · ${edit?.tenant_id}`} footer={null} onCancel={() => setEdit(null)} destroyOnClose width={560}>
        {edit && <Form layout="vertical" onFinish={saveQuota} initialValues={Object.fromEntries(QUOTA_FIELDS.map((f) => [f, val(edit, f)]))}>
          {QUOTA_FIELDS.map((f) => (
            <Form.Item key={f} name={f} label={QUOTA_LABEL[f].label} rules={[{ required: true }]}>
              <InputNumber min={0} style={{ width: "100%" }} addonAfter={QUOTA_LABEL[f].unit} />
            </Form.Item>
          ))}
          <Button type="primary" htmlType="submit" block>保存</Button>
        </Form>}
      </Modal>
      <Modal open={creating} title="新建租户" footer={null} onCancel={() => setCreating(false)} destroyOnClose>
        <Form layout="vertical" onFinish={createTenant}>
          <Form.Item name="tenant_id" label="租户 ID" rules={[{ required: true }, { pattern: /^[a-z0-9][a-z0-9-]{1,40}$/, message: "小写字母、数字和横线" }]}><Input placeholder="path-lab" /></Form.Item>
          <Form.Item name="name" label="名称" rules={[{ required: true }]}><Input placeholder="病理实验室" /></Form.Item>
          <Typography.Paragraph type="secondary">创建后使用默认配额，可再「修改配额」。</Typography.Paragraph>
          <Button type="primary" htmlType="submit" block>创建</Button>
        </Form>
      </Modal>
      <Modal open={!!keyFor} title={`签发 API Key · ${keyFor}`} footer={null} onCancel={() => setKeyFor(null)} destroyOnClose>
        <Form layout="vertical" onFinish={createKey} initialValues={{ roles: ["service"], description: "" }}>
          <Form.Item name="roles" label="角色"><Select mode="multiple" options={ROLE_OPTIONS} /></Form.Item>
          <Form.Item name="description" label="用途"><Input placeholder="LIMS 对接" /></Form.Item>
          <Button type="primary" htmlType="submit" block>签发</Button>
        </Form>
      </Modal>
    </>
  );
}
