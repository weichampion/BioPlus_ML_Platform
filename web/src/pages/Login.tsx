import { useEffect, useState } from "react";
import { Button, Card, Checkbox, Divider, Form, Input, Space, Typography, message } from "antd";
import { ExperimentOutlined, SafetyOutlined, ThunderboltOutlined, CloudServerOutlined } from "@ant-design/icons";
import { useLocation, useNavigate } from "react-router-dom";
import { authStore, finishOidcLogin, oidcEnabled, startOidcLogin } from "../auth";
import { landing } from "../roles";

const ROLES = ["viewer", "annotator", "ml-engineer", "sre", "admin"];
const FEATURES = [
  { icon: <ThunderboltOutlined />, title: "推理 · 训练 · 数据集", text: "一个入口提交，任务类型由能力定义自动生成" },
  { icon: <CloudServerOutlined />, title: "优先级调度", text: "租户公平排队；紧急任务经审批可优先处理" },
  { icon: <SafetyOutlined />, title: "可追溯发布", text: "门禁、灰度、10 秒回滚，全程审计" },
];

export default function Login() {
  const nav = useNavigate();
  const loc = useLocation();
  const [busy, setBusy] = useState(false);

  useEffect(() => {
    if (loc.pathname === "/login/callback") {
      finishOidcLogin(new URLSearchParams(loc.search)).then(() => nav(landing(authStore.get().claims))).catch(() => message.error("登录失败"));
    }
  }, [loc, nav]);

  async function devLogin(v: { sub: string; tenant: string; roles: string[] }) {
    setBusy(true);
    try {
      const res = await fetch("/v1/dev/token", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(v) });
      if (!res.ok) throw new Error();
      authStore.login((await res.json()).access_token);
      nav(landing(authStore.get().claims));
    } catch {
      message.error("开发登录不可用（仅 AUTH_MODE=dev）");
    } finally {
      setBusy(false);
    }
  }

  return (
    <div style={{ display: "flex", minHeight: "100vh", background: "#f4f6fb" }}>
      <div style={{ flex: 1, background: "linear-gradient(135deg, #0f1b3d 0%, #2f54eb 100%)", color: "#fff", padding: "72px 64px",
        display: "flex", flexDirection: "column", justifyContent: "center" }}>
        <Space size={12} align="center"><ExperimentOutlined style={{ fontSize: 36 }} />
          <Typography.Title level={2} style={{ color: "#fff", margin: 0 }}>BioPulse ML Platform</Typography.Title></Space>
        <Typography.Paragraph style={{ color: "#c9d3ff", fontSize: 16, marginTop: 12 }}>
          分子结构识别与病理图像分类的一站式平台：上传、识别、复核、训练、发布。
        </Typography.Paragraph>
        <Space direction="vertical" size={20} style={{ marginTop: 32 }}>
          {FEATURES.map((f) => (
            <Space key={f.title} align="start" size={14}>
              <div style={{ fontSize: 20, background: "rgba(255,255,255,0.12)", borderRadius: 10, padding: "6px 10px" }}>{f.icon}</div>
              <div><div style={{ fontWeight: 600 }}>{f.title}</div><div style={{ color: "#c9d3ff" }}>{f.text}</div></div>
            </Space>
          ))}
        </Space>
      </div>
      <div style={{ width: 480, display: "grid", placeItems: "center", padding: 32 }}>
        <Card style={{ width: "100%", maxWidth: 400 }} bordered={false}>
          <Typography.Title level={3} style={{ marginTop: 0 }}>登录</Typography.Title>
          {oidcEnabled && <><Button type="primary" size="large" block onClick={startOidcLogin}>企业账号登录（OIDC）</Button>
            <Divider plain>或</Divider></>}
          <Typography.Paragraph type="secondary">开发环境登录（AUTH_MODE=dev）</Typography.Paragraph>
          <Form layout="vertical" onFinish={devLogin} initialValues={{ sub: "chemist-1", tenant: "acme", roles: ["viewer", "annotator"] }}>
            <Form.Item name="sub" label="用户" rules={[{ required: true }]}><Input size="large" /></Form.Item>
            <Form.Item name="tenant" label="租户" rules={[{ required: true }]}><Input size="large" /></Form.Item>
            <Form.Item name="roles" label="角色"><Checkbox.Group options={ROLES} /></Form.Item>
            <Button htmlType="submit" type="primary" size="large" block loading={busy}>登录</Button>
          </Form>
        </Card>
      </div>
    </div>
  );
}
