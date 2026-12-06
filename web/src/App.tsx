import { Navigate, Route, Routes } from "react-router-dom";
import AppShell from "./components/AppShell";
import Approvals from "./pages/Approvals";
import Dashboard from "./pages/Dashboard";
import Datasets from "./pages/Datasets";
import JobDetail from "./pages/JobDetail";
import Jobs from "./pages/Jobs";
import Login from "./pages/Login";
import Queue from "./pages/Queue";
import Releases from "./pages/Releases";
import Resources from "./pages/Resources";
import Review from "./pages/Review";
import Tasks from "./pages/Tasks";
import Usage from "./pages/Usage";
import Workspace from "./pages/Workspace";

// SPEC §4.1 页面地图；菜单按角色隐藏（后端仍强制校验）
export default function App() {
  return (
    <Routes>
      <Route path="/login" element={<Login />} />
      <Route path="/login/callback" element={<Login />} />
      <Route element={<AppShell />}>
        <Route path="/dashboard" element={<Dashboard />} />
        <Route path="/workspace" element={<Workspace />} />
        <Route path="/jobs" element={<Jobs />} />
        <Route path="/jobs/:id" element={<JobDetail />} />
        <Route path="/queue" element={<Queue />} />
        <Route path="/review/:itemId" element={<Review />} />
        <Route path="/tasks" element={<Tasks />} />
        <Route path="/datasets" element={<Datasets />} />
        <Route path="/releases" element={<Releases />} />
        <Route path="/admin/resources" element={<Resources />} />
        <Route path="/admin/approvals" element={<Approvals />} />
        <Route path="/admin/usage" element={<Usage />} />
        <Route path="*" element={<Navigate to="/dashboard" replace />} />
      </Route>
    </Routes>
  );
}
