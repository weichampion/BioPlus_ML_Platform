// 业务用户工作台：拖入即识别（FR-WEB-01：3 次点击内完成"上传 → 看结果"）
// 单图 → 同步识别；PDF → 预签名直传 + 异步任务（FR-PROD-01）
import { useEffect, useMemo, useState } from "react";
import { Card, Col, Descriptions, List, Row, Select, Space, Spin, Tag, Tooltip, Typography, Upload } from "antd";
import { InboxOutlined } from "@ant-design/icons";
import { useQuery } from "@tanstack/react-query";
import { Link, useNavigate } from "react-router-dom";
import { api, rawFetch } from "../api/client";
import type { InferResponse, Job, Priority } from "../api/views";
import { PageHeader } from "../components/ui";
import { ErrorBanner } from "../components/QuotaBanner";
import { JOB_COLORS } from "../components/JobProgress";
import { PageWithBoxes, ResultList } from "../components/Results";
import { useTasks } from "../hooks";

async function submitPdf(file: File, task: string, priority: Priority): Promise<string> {
  const pre = (await api.POST("/v1/uploads/presign", {
    body: { filename: file.name, content_type: file.type || "application/pdf", size: file.size },
  })).data as { upload_id: string; url: string; headers: Record<string, string> };
  const put = await fetch(pre.url, { method: "PUT", body: file, headers: pre.headers });   // 直传对象存储
  if (!put.ok) throw new Error("upload failed");
  await api.POST("/v1/uploads/{upload_id}/complete", { params: { path: { upload_id: pre.upload_id } } });
  const job = await rawFetch("/v1/jobs", {
    method: "POST", headers: { "Content-Type": "application/json", "Idempotency-Key": `job-${pre.upload_id}` },
    body: JSON.stringify({ upload_id: pre.upload_id, task, priority }),
  });
  return ((await job.json()) as { job_id: string }).job_id;
}

export default function Workspace() {
  const nav = useNavigate();
  const tasks = useTasks();
  const [task, setTask] = useState<string>("ocsr");
  const [priority, setPriority] = useState<Priority>("normal");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<unknown>(null);
  const [result, setResult] = useState<{ res: InferResponse; preview: string; elapsed: string | null } | null>(null);
  const spec = tasks.data?.find((t) => t.name === task);
  const recent = useQuery({
    queryKey: ["jobs", "recent"],
    queryFn: async () => ((await api.GET("/v1/jobs", { params: { query: { limit: 5 } } })).data as { items: Job[] }).items,
    refetchInterval: 5000,
  });
  useEffect(() => () => { if (result) URL.revokeObjectURL(result.preview); }, [result]);

  async function handle(file: File) {
    setError(null);
    setBusy(true);
    try {
      if (file.type === "application/pdf" || file.name.toLowerCase().endsWith(".pdf")) {
        nav(`/jobs/${await submitPdf(file, task, priority)}`);
        return;
      }
      const form = new FormData();
      form.append("image", file);
      const res = await rawFetch(`/v1/tasks/${task}/infer`, { method: "POST", body: form,
        headers: { "Idempotency-Key": crypto.randomUUID() } });
      setResult({ res: (await res.json()) as InferResponse, preview: URL.createObjectURL(file), elapsed: res.headers.get("X-Elapsed-Ms") });
    } catch (e) {
      setError(e);
    } finally {
      setBusy(false);
    }
  }

  const options = useMemo(() => (tasks.data ?? []).map((t) => ({ value: t.name, label: `${t.name}（${t.task_type}）` })), [tasks.data]);

  return (
    <Row gutter={24}>
      <Col xs={24} lg={16}>
        <ErrorBanner error={error} />
        <PageHeader title="识别工作台" subtitle="拖入图片即时识别；PDF 自动转为异步任务并进入排队" />
        <Card title="识别" extra={<Space>
          <Select value={task} onChange={setTask} options={options} style={{ width: 260 }} />
          <Tooltip title="只影响 PDF 异步任务的排队顺序；需要「加急」请在任务提交后申请审批">
            <Select value={priority} onChange={setPriority} style={{ width: 120 }} options={[
              { value: "low", label: "低优先级" }, { value: "normal", label: "普通" }, { value: "high", label: "高优先级" }]} />
          </Tooltip></Space>}>
          <Upload.Dragger multiple={false} showUploadList={false} accept="image/*,.pdf"
            beforeUpload={(f) => { handle(f); return false; }} disabled={busy}>
            <p className="ant-upload-drag-icon"><InboxOutlined /></p>
            <p>拖入或点击选择图片 / PDF（单图 ≤ 20MB，PDF ≤ 200MB）</p>
            <p style={{ color: "#999" }}>图片同步返回；PDF 自动转为异步任务</p>
          </Upload.Dragger>
          {busy && <div style={{ textAlign: "center", marginTop: 24 }}><Spin tip="识别中…" /></div>}
        </Card>
        {result && spec && (
          <Card style={{ marginTop: 16 }} title="结果">
            <Descriptions size="small" column={4} style={{ marginBottom: 16 }}>
              <Descriptions.Item label="模型">{result.res.model.name} {result.res.model.version}</Descriptions.Item>
              <Descriptions.Item label="运行时">{result.res.model.runtime}</Descriptions.Item>
              <Descriptions.Item label="耗时">{result.elapsed ?? result.res.timings_ms.total} ms</Descriptions.Item>
              <Descriptions.Item label="缓存">{result.res.cached ? "命中" : "未命中"}{result.res.degraded && <Tag color="warning">降级 {result.res.degraded}</Tag>}</Descriptions.Item>
            </Descriptions>
            <Row gutter={16}>
              <Col span={10}><PageWithBoxes src={result.preview} results={result.res.results} /></Col>
              <Col span={14}><ResultList renderer={spec.ui.renderer} results={result.res.results} /></Col>
            </Row>
          </Card>
        )}
      </Col>
      <Col xs={24} lg={8}>
        <Card title="最近任务" extra={<Link to="/jobs">全部</Link>}>
          <List loading={recent.isLoading} dataSource={recent.data ?? []} renderItem={(j) => (
            <List.Item>
              <Space direction="vertical" size={0}>
                <Link to={`/jobs/${j.job_id}`}>{j.job_id}</Link>
                <Typography.Text type="secondary">{new Date(j.created_at).toLocaleString()}</Typography.Text>
              </Space>
              <Tag color={JOB_COLORS[j.status]}>{j.status}</Tag>
            </List.Item>
          )} />
        </Card>
      </Col>
    </Row>
  );
}
