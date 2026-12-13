// 两个外壳（SPEC §17.7 C-23）：
// - WorkspaceShell：生物工程师工作台（浅色侧栏、蓝色）——提交任务 / 看结果 / 训练 / 模型
// - ConsoleShell：管理员运维控制台（深色侧栏、琥珀色）——平台性能 / 资源 / 审批 / 配额
// 菜单按角色隐藏（后端仍强制校验）；同时拥有两类角色的用户可在用户菜单里切换。
import { useMemo, useState, type ReactNode } from "react";
import { Avatar, Badge, Breadcrumb, Button, ConfigProvider, Dropdown, Layout, Menu, Select, Space, Tag, Typography } from "antd";
import {
  AppstoreOutlined, AuditOutlined, CloudServerOutlined, CodeOutlined, DashboardOutlined, DatabaseOutlined, DeploymentUnitOutlined,
  ExperimentOutlined, FileSearchOutlined, HomeOutlined, LogoutOutlined, MenuFoldOutlined, MenuUnfoldOutlined,
  PlusOutlined, ProfileOutlined, SwapOutlined, TeamOutlined, UnorderedListOutlined, UserOutlined,
} from "@ant-design/icons";
import { useQuery } from "@tanstack/react-query";
import { Link, Navigate, Outlet, useLocation, useNavigate } from "react-router-dom";
import { api } from "../api/client";
import { authStore, useAuth, type Claims } from "../auth";
import { UpdateNotice } from "./UpdateNotice";
import { canReview, canTrain, isOperator } from "../roles";

interface NavItem { key: string; label: string; icon: JSX.Element; show?: (c: Claims | null) => boolean; badge?: "approvals" }
interface NavGroup { title: string; items: NavItem[] }
type Variant = "workspace" | "console";

const WORKSPACE: NavGroup[] = [
  { title: "工作", items: [
    { key: "/home", label: "首页", icon: <HomeOutlined /> },
    { key: "/jobs", label: "我的任务", icon: <UnorderedListOutlined /> },
    { key: "/queue", label: "复核队列", icon: <FileSearchOutlined />, show: canReview },
  ] },
  { title: "模型", items: [
    { key: "/models", label: "模型库", icon: <AppstoreOutlined /> },
    { key: "/datasets", label: "数据集", icon: <DatabaseOutlined />, show: canTrain },
    { key: "/taskspecs", label: "能力定义", icon: <ProfileOutlined />, show: canTrain },
    { key: "/workspaces", label: "开发环境", icon: <CodeOutlined />, show: canTrain },
  ] },
];

const CONSOLE: NavGroup[] = [
  { title: "平台", items: [
    { key: "/admin", label: "平台总览", icon: <DashboardOutlined /> },
    { key: "/admin/resources", label: "资源与调度", icon: <CloudServerOutlined /> },
    { key: "/admin/approvals", label: "加急审批", icon: <AuditOutlined />, badge: "approvals" },
    { key: "/admin/services", label: "推理服务与发布", icon: <DeploymentUnitOutlined /> },
  ] },
  { title: "治理", items: [
    { key: "/admin/tenants", label: "租户与配额", icon: <TeamOutlined /> },
  ] },
];

// 详情页挂在哪个菜单下、面包屑显示什么
const DETAIL: { re: RegExp; parent: string; label: string }[] = [
  { re: /^\/jobs\/(.+)/, parent: "/jobs", label: "推理任务" },
  { re: /^\/trainings\/(.+)/, parent: "/jobs", label: "训练任务" },
  { re: /^\/review\/(.+)/, parent: "/queue", label: "复核" },
  { re: /^\/workspaces\/(.+)/, parent: "/workspaces", label: "写代码" },
  { re: /^\/runs\/(.+)/, parent: "/workspaces", label: "正式运行" },
  { re: /^\/new/, parent: "", label: "新建任务" },
];

const THEMES: Record<Variant, Parameters<typeof ConfigProvider>[0]["theme"]> = {
  workspace: { components: {
    Layout: { siderBg: "#ffffff", headerBg: "#ffffff", headerHeight: 56, headerPadding: "0 24px", bodyBg: "#f5f6f8" },
    Menu: { itemBg: "#ffffff", itemSelectedBg: "#eef2ff", itemSelectedColor: "#1d39c4", itemColor: "#374151", groupTitleColor: "#5b6472" },
  } },
  console: { components: {
    Layout: { siderBg: "#111827", headerBg: "#ffffff", headerHeight: 56, headerPadding: "0 24px", bodyBg: "#f3f4f6" },
    Menu: { darkItemBg: "#111827", darkItemSelectedBg: "#fbbf24", darkItemSelectedColor: "#111827", darkItemColor: "#d1d5db",
            darkItemHoverBg: "#1f2937", darkGroupTitleColor: "#9ca3af" },
  } },
};

function usePendingApprovals(enabled: boolean) {
  return useQuery({
    enabled, queryKey: ["preemptions", "pending-count"], refetchInterval: 15_000,
    queryFn: async () => ((await api.GET("/v1/preemptions", { params: { query: { status: "pending", limit: 100 } } })).data as { items: unknown[] }).items.length,
  });
}

function Shell({ variant, groups }: { variant: Variant; groups: NavGroup[] }) {
  const { claims, activeTenant } = useAuth();
  const loc = useLocation();
  const nav = useNavigate();
  const [collapsed, setCollapsed] = useState(false);
  const operator = isOperator(claims);
  const pending = usePendingApprovals(!!claims && operator && variant === "console");
  const dark = variant === "console";

  const visible = useMemo(() => groups.map((g) => ({ ...g, items: g.items.filter((n) => !n.show || n.show(claims)) }))
    .filter((g) => g.items.length), [groups, claims]);
  const all = visible.flatMap((g) => g.items);
  // 最长前缀匹配（/admin 与 /admin/resources 都存在）
  const detail = DETAIL.find((d) => d.re.test(loc.pathname));
  const current = all.filter((n) => loc.pathname === n.key || loc.pathname.startsWith(`${n.key}/`)
    || (detail && detail.parent === n.key)).sort((a, b) => b.key.length - a.key.length)[0];
  const menu = visible.map((g) => ({
    type: "group" as const, label: collapsed ? null : g.title,
    children: g.items.map((n) => ({
      key: n.key, icon: n.icon,
      label: <Link to={n.key}>{n.badge === "approvals" && pending.data
        ? <Space>{n.label}<Badge count={pending.data} size="small" /></Space> : n.label}</Link>,
    })),
  }));

  if (!claims) return <Navigate to="/login" replace />;
  if (variant === "console" && !operator) return <Navigate to="/home" replace />;

  const crumbs: { title: ReactNode }[] = [{ title: dark ? "运维控制台" : "工作台" }];
  if (current) crumbs.push({ title: <Link to={current.key}>{current.label}</Link> });
  if (detail) {
    const m = loc.pathname.match(detail.re);
    crumbs.push({ title: m?.[1] ? `${detail.label} ${decodeURIComponent(m[1]).slice(-14)}` : detail.label });
  }
  const switchTo = operator && (dark
    ? { key: "switch", icon: <SwapOutlined />, label: "切换到工作台", onClick: () => nav("/home") }
    : { key: "switch", icon: <SwapOutlined />, label: "切换到运维控制台", onClick: () => nav("/admin") });

  return (
    <ConfigProvider theme={THEMES[variant]}>
      <Layout style={{ minHeight: "100vh" }}>
        <Layout.Sider width={232} collapsible collapsed={collapsed} trigger={null} breakpoint="lg" onBreakpoint={setCollapsed}
          theme={dark ? "dark" : "light"} style={dark ? undefined : { borderRight: "1px solid #e4e7ec" }}>
          <div style={{ height: 60, display: "flex", alignItems: "center", gap: 10, padding: "0 20px", color: dark ? "#fff" : "#111827" }}>
            {dark ? <CloudServerOutlined style={{ fontSize: 22, color: "#fbbf24" }} /> : <ExperimentOutlined style={{ fontSize: 22, color: "#2f54eb" }} />}
            {!collapsed && <div><div style={{ fontWeight: 700, fontSize: 16, lineHeight: 1.1 }}>BioPulse</div>
              <div style={{ fontSize: 12, color: dark ? "#9ca3af" : "#5b6472" }}>{dark ? "运维控制台" : "工作台"}</div></div>}
          </div>
          {!dark && (
            <div style={{ padding: collapsed ? "0 12px 8px" : "0 16px 8px" }}>
              <Button type="primary" block icon={<PlusOutlined />} size="large" onClick={() => nav("/new")}>{!collapsed && "新建任务"}</Button>
            </div>
          )}
          <Menu theme={dark ? "dark" : "light"} mode="inline" selectedKeys={current ? [current.key] : []} items={menu}
            style={{ borderInlineEnd: 0 }} />
        </Layout.Sider>
        <Layout>
          <Layout.Header style={{ display: "flex", alignItems: "center", gap: 16, borderBottom: "1px solid #e4e7ec" }}>
            <Button type="text" aria-label={collapsed ? "展开菜单" : "收起菜单"} icon={collapsed ? <MenuUnfoldOutlined /> : <MenuFoldOutlined />}
              onClick={() => setCollapsed(!collapsed)} />
            <Breadcrumb items={crumbs} style={{ flex: 1 }} />
            <Space size="middle">
              {claims.tenants.length > 1 && (
                <Select size="small" value={activeTenant ?? claims.tenant} onChange={authStore.switchTenant} aria-label="切换租户"
                  options={claims.tenants.map((t) => ({ value: t, label: `租户 ${t}` }))} style={{ width: 140 }} />
              )}
              {dark && !!pending.data && (
                <Link to="/admin/approvals" aria-label="待审批"><Badge count={pending.data} size="small"><AuditOutlined style={{ fontSize: 18 }} /></Badge></Link>
              )}
              <Dropdown menu={{ items: [
                { key: "roles", disabled: true, label: <Space wrap size={4}>{claims.roles.map((r) => <Tag key={r}>{r}</Tag>)}</Space> },
                { type: "divider" },
                ...(switchTo ? [switchTo] : []),
                { key: "logout", icon: <LogoutOutlined />, label: "退出登录", onClick: authStore.logout },
              ] }}>
                <Space style={{ cursor: "pointer" }}>
                  <Avatar size="small" style={{ background: dark ? "#111827" : "#2f54eb", color: dark ? "#fbbf24" : "#fff" }} icon={<UserOutlined />} />
                  <Typography.Text>{claims.sub}</Typography.Text>
                  <Typography.Text type="secondary">@{activeTenant}</Typography.Text>
                </Space>
              </Dropdown>
            </Space>
          </Layout.Header>
          <UpdateNotice />
          <Layout.Content style={{ padding: 24, maxWidth: 1600, width: "100%", margin: "0 auto" }}><Outlet /></Layout.Content>
        </Layout>
      </Layout>
    </ConfigProvider>
  );
}

export const WorkspaceShell = () => <Shell variant="workspace" groups={WORKSPACE} />;
export const ConsoleShell = () => <Shell variant="console" groups={CONSOLE} />;
