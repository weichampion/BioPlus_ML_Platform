import { useEffect, useState } from "react";
import { Button, Card, Checkbox, Form, Input, Typography, message } from "antd";
import { useLocation, useNavigate } from "react-router-dom";
import { authStore, finishOidcLogin, oidcEnabled, startOidcLogin } from "../auth";

const ROLES = ["viewer", "annotator", "ml-engineer", "sre", "admin"];

export default function Login() {
  const nav = useNavigate();
  const loc = useLocation();
  const [busy, setBusy] = useState(false);

  useEffect(() => {
    if (loc.pathname === "/login/callback") {
      finishOidcLogin(new URLSearchParams(loc.search)).then(() => nav("/workspace")).catch(() => message.error("登录失败"));
    }
  }, [loc, nav]);

  async function devLogin(v: { sub: string; tenant: string; roles: string[] }) {
    setBusy(true);
    try {
      const res = await fetch("/v1/dev/token", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(v) });
      if (!res.ok) throw new Error();
      authStore.login((await res.json()).access_token);
      nav("/workspace");
    } catch {
      message.error("开发登录不可用（仅 AUTH_MODE=dev）");
    } finally {
      setBusy(false);
    }
  }

  return (
    <div style={{ display: "grid", placeItems: "center", minHeight: "100vh", background: "#f5f7fa" }}>
      <Card title="BioPulse 工作台" style={{ width: 380 }}>
        {oidcEnabled && <Button type="primary" block onClick={startOidcLogin} style={{ marginBottom: 16 }}>企业账号登录（OIDC）</Button>}
        <Typography.Paragraph type="secondary">开发环境登录</Typography.Paragraph>
        <Form layout="vertical" onFinish={devLogin} initialValues={{ sub: "chemist-1", tenant: "acme", roles: ["viewer", "annotator"] }}>
          <Form.Item name="sub" label="用户" rules={[{ required: true }]}><Input /></Form.Item>
          <Form.Item name="tenant" label="租户" rules={[{ required: true }]}><Input /></Form.Item>
          <Form.Item name="roles" label="角色"><Checkbox.Group options={ROLES} /></Form.Item>
          <Button htmlType="submit" type="primary" block loading={busy}>登录</Button>
        </Form>
      </Card>
    </div>
  );
}
