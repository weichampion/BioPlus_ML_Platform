// 应用外壳：深色分组侧边栏 + 顶栏（面包屑 / 待审批徽标 / 租户切换 / 用户菜单）
import { useMemo, useState } from "react";
import { Avatar, Badge, Breadcrumb, Button, Dropdown, Layout, Menu, Select, Space, Tag, Typography } from "antd";
import {
  AuditOutlined, CloudServerOutlined, DashboardOutlined, DatabaseOutlined, DeploymentUnitOutlined, ExperimentOutlined,
  FileSearchOutlined, InboxOutlined, LogoutOutlined, MenuFoldOutlined, MenuUnfoldOutlined, PieChartOutlined,
  ProfileOutlined, UnorderedListOutlined, UserOutlined,
} from "@ant-design/icons";
import { useQuery } from "@tanstack/react-query";
import { Link, Navigate, Outlet, useLocation } from "react-router-dom";
import { api } from "../api/client";
import { authStore, hasRole, useAuth } from "../auth";

interface NavItem { key: string; label: string; icon: JSX.Element; roles: string[] | null }
const GROUPS: { title: string; items: NavItem[] }[] = [
  { title: "工作区", items: [
    { key: "/dashboard", label: "概览", icon: <DashboardOutlined />, roles: null },
    { key: "/workspace", label: "识别工作台", icon: <InboxOutlined />, roles: null },
    { key: "/jobs", label: "我的任务", icon: <UnorderedListOutlined />, roles: null },
  ] },
  { title: "复核", items: [
    { key: "/queue", label: "复核队列", icon: <FileSearchOutlined />, roles: ["annotator", "ml-engineer", "admin"] },
  ] },
  { title: "模型", items: [
    { key: "/datasets", label: "数据集与训练", icon: <DatabaseOutlined />, roles: ["ml-engineer", "admin", "sre", "annotator"] },
    { key: "/tasks", label: "TaskSpec", icon: <ProfileOutlined />, roles: ["ml-engineer", "admin"] },
    { key: "/releases", label: "发布", icon: <DeploymentUnitOutlined />, roles: ["ml-engineer", "sre", "admin"] },
  ] },
  { title: "运维", items: [
    { key: "/admin/resources", label: "资源与调度", icon: <CloudServerOutlined />, roles: ["sre", "admin"] },
    { key: "/admin/approvals", label: "加急审批", icon: <AuditOutlined />, roles: null },
    { key: "/admin/usage", label: "配额与成本", icon: <PieChartOutlined />, roles: ["sre", "admin"] },
  ] },
];
const ALL = GROUPS.flatMap((g) => g.items);

export default function AppShell() {
  const { claims, activeTenant } = useAuth();
  const loc = useLocation();
  const [collapsed, setCollapsed] = useState(false);
  const approver = hasRole(claims, "admin", "sre");
  const pending = useQuery({
    enabled: !!claims && approver, queryKey: ["preemptions", "pending-count"], refetchInterval: 15_000,
    queryFn: async () => ((await api.GET("/v1/preemptions", { params: { query: { status: "pending", limit: 100 } } })).data as { items: unknown[] }).items.length,
  });
  const items = useMemo(() => GROUPS.map((g) => ({
    type: "group" as const, label: collapsed ? null : g.title,
    children: g.items.filter((n) => !n.roles || hasRole(claims, ...n.roles)).map((n) => ({
      key: n.key, icon: n.icon,
      label: <Link to={n.key}>{n.key === "/admin/approvals" && approver
        ? <Badge count={pending.data ?? 0} size="small" offset={[10, 0]}>{n.label}</Badge> : n.key === "/admin/approvals" ? "我的加急申请" : n.label}</Link>,
    })),
  })).filter((g) => g.children.length), [claims, collapsed, approver, pending.data]);
  if (!claims) return <Navigate to="/login" replace />;
  const current = ALL.find((n) => loc.pathname.startsWith(n.key)) ?? ALL[0];
  const crumbs = [{ title: "BioPulse" }, { title: current.label }];
  if (/^\/(jobs|review)\/.+/.test(loc.pathname)) crumbs.push({ title: decodeURIComponent(loc.pathname.split("/")[2]) });

  return (
    <Layout style={{ minHeight: "100vh" }}>
      <Layout.Sider width={224} collapsible collapsed={collapsed} trigger={null} breakpoint="lg" onBreakpoint={setCollapsed}>
        <div style={{ height: 56, display: "flex", alignItems: "center", gap: 10, padding: "0 20px", color: "#fff" }}>
          <ExperimentOutlined style={{ fontSize: 22, color: "#7f9cff" }} />
          {!collapsed && <div><div style={{ fontWeight: 700, fontSize: 16, lineHeight: 1 }}>BioPulse</div>
            <div style={{ fontSize: 11, color: "#9aa7c7" }}>ML Platform</div></div>}
        </div>
        <Menu theme="dark" mode="inline" selectedKeys={[current.key]} items={items} />
      </Layout.Sider>
      <Layout>
        <Layout.Header style={{ display: "flex", alignItems: "center", gap: 16, borderBottom: "1px solid #eef0f5" }}>
          <Button type="text" icon={collapsed ? <MenuUnfoldOutlined /> : <MenuFoldOutlined />} onClick={() => setCollapsed(!collapsed)} />
          <Breadcrumb items={crumbs} style={{ flex: 1 }} />
          <Space size="middle">
            {claims.tenants.length > 1 && (
              <Select size="small" value={activeTenant ?? claims.tenant} onChange={authStore.switchTenant}
                options={claims.tenants.map((t) => ({ value: t, label: `租户 ${t}` }))} style={{ width: 140 }} />
            )}
            {approver && !!pending.data && (
              <Link to="/admin/approvals"><Badge count={pending.data} size="small"><AuditOutlined style={{ fontSize: 18 }} /></Badge></Link>
            )}
            <Dropdown menu={{ items: [
              { key: "roles", disabled: true, label: <Space wrap size={4}>{claims.roles.map((r) => <Tag key={r}>{r}</Tag>)}</Space> },
              { type: "divider" },
              { key: "logout", icon: <LogoutOutlined />, label: "退出登录", onClick: authStore.logout },
            ] }}>
              <Space style={{ cursor: "pointer" }}>
                <Avatar size="small" style={{ background: "#2f54eb" }} icon={<UserOutlined />} />
                <Typography.Text>{claims.sub}</Typography.Text>
                <Typography.Text type="secondary">@{activeTenant}</Typography.Text>
              </Space>
            </Dropdown>
          </Space>
        </Layout.Header>
        <Layout.Content style={{ padding: 24, maxWidth: 1600, width: "100%", margin: "0 auto" }}><Outlet /></Layout.Content>
      </Layout>
    </Layout>
  );
}
