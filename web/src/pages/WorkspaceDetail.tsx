// 工作台 · 开发环境 · 代码执行页面（C-34）：界面是平台的，Pod 只负责运行代码
import { useCallback, useRef } from "react";
import { Alert, Button, Card, Col, Empty, Modal, Result, Row, Space, Spin, Tag, message } from "antd";
import { useNavigate, useParams, useSearchParams } from "react-router-dom";
import { PageHeader } from "../components/ui";
import { SubmitRun } from "../components/runs";
import { KIND, specText, StateTag, useWorkspaces, WorkspaceActions } from "../components/workspaces";
import { FilePanel } from "../notebook/FilePanel";
import { isNotebook } from "../notebook/files";
import { Notebook } from "../notebook/Notebook";
import { getSession, saveNotebooks } from "../notebook/session";
import { TextFile } from "../notebook/TextFile";
import "../notebook/notebook.css";

export default function WorkspaceDetail() {
  const { id = "" } = useParams();
  const nav = useNavigate();
  const [params, setParams] = useSearchParams();
  const path = params.get("file");
  const dirty = useRef(false);
  const onDirty = useCallback((d: boolean) => { dirty.current = d; }, []);
  const was = useRef(false);                                     // 平台短暂读不到状态时，保留正在用的界面
  const q = useWorkspaces();
  const ws = q.data?.items.find((w) => w.workspace_id === id);
  if (q.isPending) return <Card><Spin /></Card>;
  if (!ws) return <Result status="404" title="这个开发环境不存在或已被删除" extra={<Button onClick={() => nav("/workspaces")}>返回开发环境</Button>} />;
  const running = ws.state === "running" || (ws.state === "unknown" && was.current);
  was.current = running;
  const open = (to: string | null) => {
    const go = () => setParams(to ? { file: to } : {});
    if (dirty.current && to !== path) Modal.confirm({ title: "有修改还没有保存", content: "离开后这些修改会丢失。", okText: "不保存，离开", cancelText: "留下", onOk: go });
    else go();
  };
  const ready = async () => {
    if (dirty.current) { message.warning("当前文件有修改还没有保存，请先保存再提交", 6); return false; }
    if (await saveNotebooks(id)) return true;
    message.warning("笔记本还没有保存成功，请稍后再提交", 6); return false;
  };
  return (
    <>
      <PageHeader title={<Space>{ws.name}<Tag color={KIND[ws.kind].color}>{KIND[ws.kind].label}</Tag><StateTag ws={ws} /></Space>}
        subtitle={specText(ws)} extra={running && <>
          <SubmitRun ws={id} file={path} gpuMb={ws.gpumem_mb} before={ready} button={<Button type="primary">提交正式运行</Button>} />
          <WorkspaceActions ws={ws} embedded /></>} />
      {running ? (
        <Row gutter={16} wrap={false}>
          <Col flex="250px"><FilePanel ws={id} kind={ws.kind} current={path} onOpen={open} /></Col>
          <Col flex="auto" style={{ minWidth: 0 }}>
            {!path ? <Card><Empty description="从左边打开一个笔记本，或点“＋”新建；examples 里有现成的示例" /></Card>
              : isNotebook(path) ? <Notebook key={`${path}@${ws.started_at}`} s={getSession(id, String(ws.started_at), path, ws.kind)} kind={ws.kind} />
              : <TextFile key={path} ws={id} path={path} onDirty={onDirty} />}
          </Col>
        </Row>
      ) : ws.state === "stopped" || ws.state === "failed"
        ? <Card><Result status={ws.state === "failed" ? "error" : "info"} title={ws.state === "failed" ? "开发环境异常退出" : "开发环境已停止"}
            subTitle={ws.detail || "文件都还在，启动后可以继续写"} extra={<WorkspaceActions ws={ws} embedded />} /></Card>
        : <Alert showIcon type="info" icon={<Spin size="small" />} message={ws.detail || "正在准备，好了会自动打开"} />}
    </>
  );
}
