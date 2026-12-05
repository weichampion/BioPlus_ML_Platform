import { Layout, Menu, Select, Space, Typography } from "antd";
import { Link, Navigate, Outlet, Route, Routes, useLocation } from "react-router-dom";
import { authStore, hasRole, useAuth } from "./auth";
import Datasets from "./pages/Datasets";
import JobDetail from "./pages/JobDetail";
import Jobs from "./pages/Jobs";
import Login from "./pages/Login";
import Queue from "./pages/Queue";
import Releases from "./pages/Releases";
import Review from "./pages/Review";
import Tasks from "./pages/Tasks";
import Usage from "./pages/Usage";
import Workspace from "./pages/Workspace";

// SPEC §4.1 页面地图；管理员页面按 role 隐藏（后端仍强制校验）
const NAV = [
  { key: "/workspace", label: "工作台", roles: null },
  { key: "/jobs", label: "任务", roles: null },
  { key: "/queue", label: "复核队列", roles: ["annotator", "ml-engineer", "admin"] },
  { key: "/tasks", label: "TaskSpec", roles: ["ml-engineer", "admin"] },
  { key: "/datasets", label: "数据集与训练", roles: ["ml-engineer", "admin", "sre", "annotator"] },
  { key: "/releases", label: "发布", roles: ["ml-engineer", "sre", "admin"] },
  { key: "/admin/usage", label: "配额与成本", roles: ["sre", "admin"] },
];

function Shell() {
  const { claims, activeTenant } = useAuth();
  const loc = useLocation();
  if (!claims) return <Navigate to="/login" replace />;
  const items = NAV.filter((n) => !n.roles || hasRole(claims, ...n.roles))
    .map((n) => ({ key: n.key, label: <Link to={n.key}>{n.label}</Link> }));
  const selected = NAV.map((n) => n.key).find((k) => loc.pathname.startsWith(k)) ?? "/workspace";
  return (
    <Layout style={{ minHeight: "100vh" }}>
      <Layout.Header style={{ display: "flex", alignItems: "center", gap: 24 }}>
        <Typography.Title level={4} style={{ color: "#fff", margin: 0 }}>BioPulse</Typography.Title>
        <Menu theme="dark" mode="horizontal" selectedKeys={[selected]} items={items} style={{ flex: 1 }} />
        <Space>
          {claims.tenants.length > 1 && (
            <Select size="small" value={activeTenant ?? claims.tenant} onChange={authStore.switchTenant}
              options={claims.tenants.map((t) => ({ value: t }))} style={{ width: 120 }} />
          )}
          <Typography.Text style={{ color: "#ddd" }}>{claims.sub} @ {activeTenant}</Typography.Text>
          <a onClick={authStore.logout}>退出</a>
        </Space>
      </Layout.Header>
      <Layout.Content style={{ padding: 24 }}><Outlet /></Layout.Content>
    </Layout>
  );
}

export default function App() {
  return (
    <Routes>
      <Route path="/login" element={<Login />} />
      <Route path="/login/callback" element={<Login />} />
      <Route element={<Shell />}>
        <Route path="/workspace" element={<Workspace />} />
        <Route path="/jobs" element={<Jobs />} />
        <Route path="/jobs/:id" element={<JobDetail />} />
        <Route path="/queue" element={<Queue />} />
        <Route path="/review/:itemId" element={<Review />} />
        <Route path="/tasks" element={<Tasks />} />
        <Route path="/datasets" element={<Datasets />} />
        <Route path="/releases" element={<Releases />} />
        <Route path="/admin/usage" element={<Usage />} />
        <Route path="*" element={<Navigate to="/workspace" replace />} />
      </Route>
    </Routes>
  );
}
