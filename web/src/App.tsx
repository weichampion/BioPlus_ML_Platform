import { lazy, Suspense } from "react";
import { Spin } from "antd";
import { Navigate, Route, Routes } from "react-router-dom";
import { ConsoleShell, WorkspaceShell } from "./components/AppShell";
import { useAuth } from "./auth";
import { landing } from "./roles";
import Approvals from "./pages/Approvals";
import Datasets from "./pages/Datasets";
import Home from "./pages/Home";
import JobDetail from "./pages/JobDetail";
import Login from "./pages/Login";
import Models from "./pages/Models";
import MyTasks from "./pages/MyTasks";
import NewTask from "./pages/NewTask";
import Queue from "./pages/Queue";
import Releases from "./pages/Releases";
import Resources from "./pages/Resources";
import Review from "./pages/Review";
import Tasks from "./pages/Tasks";
import RunDetail from "./pages/RunDetail";
import Workspaces from "./pages/Workspaces";
import TrainingDetail from "./pages/TrainingDetail";
import Overview from "./pages/admin/Overview";
import Tenants from "./pages/admin/Tenants";

const WorkspaceDetail = lazy(() => import("./pages/WorkspaceDetail"));   // 带代码编辑器，用到时再加载

function Landing() {
  const { claims } = useAuth();
  return <Navigate to={claims ? landing(claims) : "/login"} replace />;
}

// 页面地图（SPEC §4.1，按 §17.7 C-23 分为工作台与运维控制台）；菜单按角色隐藏，后端仍强制校验
export default function App() {
  return (
    <Routes>
      <Route path="/login" element={<Login />} />
      <Route path="/login/callback" element={<Login />} />
      <Route element={<WorkspaceShell />}>
        <Route path="/home" element={<Home />} />
        <Route path="/new" element={<NewTask />} />
        <Route path="/jobs" element={<MyTasks />} />
        <Route path="/jobs/:id" element={<JobDetail />} />
        <Route path="/trainings/:id" element={<TrainingDetail />} />
        <Route path="/queue" element={<Queue />} />
        <Route path="/review/:itemId" element={<Review />} />
        <Route path="/models" element={<Models />} />
        <Route path="/datasets" element={<Datasets />} />
        <Route path="/taskspecs" element={<Tasks />} />
        <Route path="/workspaces" element={<Workspaces />} />
        <Route path="/runs/:id" element={<RunDetail />} />
        <Route path="/workspaces/:id" element={<Suspense fallback={<Spin />}><WorkspaceDetail /></Suspense>} />
      </Route>
      <Route path="/admin" element={<ConsoleShell />}>
        <Route index element={<Overview />} />
        <Route path="resources" element={<Resources />} />
        <Route path="approvals" element={<Approvals />} />
        <Route path="services" element={<Releases />} />
        <Route path="tenants" element={<Tenants />} />
      </Route>
      {/* 旧地址 */}
      <Route path="/dashboard" element={<Landing />} />
      <Route path="/workspace" element={<Navigate to="/new" replace />} />
      <Route path="/tasks" element={<Navigate to="/taskspecs" replace />} />
      <Route path="/releases" element={<Navigate to="/models" replace />} />
      <Route path="/admin/usage" element={<Navigate to="/admin/tenants" replace />} />
      <Route path="*" element={<Landing />} />
    </Routes>
  );
}
