// 正式运行详情（C-35）：进度、曲线、最终指标、日志、结果文件。日志和指标来自用户代码，只按纯文本显示。
import { useEffect, useRef, useState } from "react";
import { Alert, Button, Card, Col, Descriptions, Empty, Modal, Progress, Row, Space, Spin, Steps, Table, Typography, message } from "antd";
import { DownloadOutlined } from "@ant-design/icons";
import { useQuery, useQueryClient } from "@tanstack/react-query";
import { Link, useNavigate, useParams } from "react-router-dom";
import { api } from "../api/client";
import type { CodeRunDetail } from "../api/views";
import { useAuth } from "../auth";
import { ErrorBanner } from "../components/QuotaBanner";
import { etaText, fmtBytes, fmtNum, isActive, isResult, InferRun, modelLabel, runSource, runTime, SaveModel, SubmitRun, topMetrics, useTrainedModels } from "../components/runs";
import { LineChart } from "../components/TrainingProgress";
import { JobStatusTag, PageHeader } from "../components/ui";
import { specText, workspaceError } from "../components/workspaces";

const MAX_TEXT = 400_000;

function Log({ id, live }: { id: string; live: boolean }) {
  const [text, setText] = useState("");
  const [error, setError] = useState<string | null>(null);
  const box = useRef<HTMLPreElement>(null);
  const stick = useRef(true);
  useEffect(() => {
    let off = -200_000, dead = false, timer = 0, rest = live ? Infinity : 2;       // 结束后再读两次，补齐最后几行
    const tick = async () => {
      let more = false;
      try {
        const d = (await api.GET("/v1/code-runs/{run_id}/log", { params: { path: { run_id: id }, query: { offset: off } } })).data as { text: string; offset: number };
        if (dead) return;
        more = d.text.length > 100_000;
        if (off < 0) setText(d.text); else if (d.text) setText((t) => (t + d.text).slice(-MAX_TEXT));
        off = d.offset; setError(null);
      } catch (e) { if (!dead) setError(workspaceError(e)); }
      if (!dead && (more || --rest > 0)) timer = window.setTimeout(tick, more ? 0 : 2000);
    };
    void tick();
    return () => { dead = true; clearTimeout(timer); };
  }, [id, live]);
  useEffect(() => { if (stick.current && box.current) box.current.scrollTop = box.current.scrollHeight; }, [text]);
  return (
    <>
      {error && <Alert type="warning" showIcon style={{ marginBottom: 8 }} message={error} />}
      <pre ref={box} tabIndex={0} aria-label="运行日志" onScroll={(e) => { const b = e.currentTarget; stick.current = b.scrollHeight - b.scrollTop - b.clientHeight < 40; }}
        style={{ margin: 0, height: 420, overflow: "auto", background: "#0f172a", color: "#e2e8f0", padding: 12, borderRadius: 6, fontSize: 12, lineHeight: 1.6, whiteSpace: "pre-wrap", wordBreak: "break-all" }}>{text || "还没有日志"}</pre>
    </>
  );
}

export default function RunDetail() {
  const { id = "" } = useParams();
  const nav = useNavigate();
  const qc = useQueryClient();
  const { claims } = useAuth();
  const q = useQuery({ queryKey: ["code-run", id], refetchInterval: (s) => { const d = s.state.data;                    // 成功后还要等模型存好
      return !d || isActive(d) || (d.status === "succeeded" && !!d.model_name && !d.reason && !d.saved_models.length && Date.now() - new Date(d.finished_at ?? 0).getTime() < 180_000) ? 3000 : false; },
    queryFn: async () => (await api.GET("/v1/code-runs/{run_id}", { params: { path: { run_id: id } } })).data as CodeRunDetail });
  const r = q.data;
  const models = useTrainedModels(!!r?.saved_models.length);
  if (!r) return q.error ? <ErrorBanner error={q.error} /> : <Spin />;
  const params = { path: { run_id: id } };
  const guard = async (f: () => Promise<void>) => { try { await f(); } catch (e) { message.error(workspaceError(e), 8); } };
  const download = (path: string) => guard(async () => {
    const { url } = (await api.POST("/v1/code-runs/{run_id}/download", { params: { ...params, query: { path } } })).data as { url: string };
    const a = document.createElement("a"); a.href = url; a.click();
  });
  const cancel = () => Modal.confirm({ title: `停止 ${r.name}？`, content: "已经写出的日志和文件会保留。", okText: "停止运行", cancelText: "取消",
    onOk: () => guard(async () => { await api.POST("/v1/code-runs/{run_id}/cancel", { params }); await q.refetch(); }) });
  const remove = () => Modal.confirm({ title: `删除 ${r.name}？`, content: "代码快照、日志和结果文件会一起删除，不能恢复。", okText: "删除", okButtonProps: { danger: true }, cancelText: "取消",
    onOk: () => guard(async () => { await api.DELETE("/v1/code-runs/{run_id}", { params }); void qc.invalidateQueries({ queryKey: ["code-runs"] }); nav("/workspaces"); }) });

  const active = isActive(r);
  const at = { queued: 1, starting: 1, preparing: 2, smoke: 3, running: 4 } as Record<string, number>;
  const built = !!r.code.build;                                    // 自带 Dockerfile / 构建配置：多一步构建镜像，依赖已在镜像里
  const step = r.status === "succeeded" ? 6 : built && (r.phase === "building" || r.build === "failed" || r.build === "building") ? 1 : built && (active ? r.phase : r.failed_at) === "preparing" ? 2 : built && active && (r.phase === "queued" || r.phase === "starting") ? 2 : at[(active ? r.phase : r.failed_at) ?? ""] ?? (r.started_at ? 4 : 1);
  const xKey = ["step", "epoch"].find((k) => r.points.some((p) => p[k] != null));
  const series = (k: string) => r.points.map((p, i) => ({ x: xKey ? p[xKey] : i + 1, y: p[k] })).filter((p) => p.x != null && p.y != null);
  const keys = [...new Set(r.points.flatMap((p) => Object.keys(p)))].filter((k) => k !== "t" && isResult(k));
  const charts = keys.map((k) => ({ k, s: series(k) })).filter((c) => c.s.length > 1 && new Set(c.s.map((p) => p.x)).size > 1).slice(0, 6);
  const maxX = Math.max(0, ...charts.flatMap((c) => c.s.map((p) => p.x)));
  const last: Record<string, number> = Object.assign({}, ...r.points);
  const pg = r.progress;
  const eta = etaText(pg, r.started_at, r.max_hours);
  return (
    <>
      <PageHeader title={<Space wrap>{r.name}<JobStatusTag status={r.status} /></Space>}
        subtitle={`${r.run_id} · ${r.created_by} 提交于 ${new Date(r.created_at).toLocaleString()} · 已用时 ${runTime(r)}`} extra={<>
          {active ? <Button danger onClick={cancel}>停止</Button> : <>
            <SubmitRun ws={r.workspace_id} rerun={r} button={<Button>重新运行</Button>} />
            {(claims?.sub === r.created_by || claims?.roles?.includes("admin")) && <Button onClick={remove}>删除</Button>}</>}
          <Link to={r.workspace_id ? `/workspaces/${r.workspace_id}` : "/workspaces"}><Button>{r.workspace_id ? "回到开发环境" : "返回列表"}</Button></Link></>} />
      <Card style={{ marginBottom: 16 }}>
        <Steps size="small" current={step} status={r.status === "failed" ? "error" : undefined} items={[{ title: "已冻结代码" }, ...(built ? [{ title: "构建镜像" }, { title: r.gpumem_mb ? "等待显存" : "创建 Pod" }] : [{ title: r.gpumem_mb ? "等待显存" : "创建 Pod" }, { title: "准备依赖" }]),
          { title: r.smoke_command ? "试跑" : "不试跑" }, { title: "正式运行" }, { title: "完成" }]} />
        {active && (r.phase === "building" || r.phase === "queued" || r.phase === "starting" || r.phase === "unknown") && <Alert style={{ marginTop: 16 }} type={r.phase === "unknown" ? "warning" : "info"} showIcon message={r.phase_detail || "正在准备"}
          description={r.phase === "queued" ? "有空位后自动开始，可以关掉页面" : r.phase === "building" ? "构建完自动开始运行，可以关掉页面" : undefined} />}
        {active && pg && <div style={{ marginTop: 16 }}>
          <Progress percent={Math.floor(pg.percent)} format={() => pg.total ? `${Math.floor(pg.percent)}% · ${pg.done} / ${pg.total}` : `${Math.floor(pg.percent)}%`} status="active" />
          <Typography.Text type={eta?.late ? "warning" : "secondary"}>{eta?.text ?? "正在估算预计结束时间"}</Typography.Text>
        </div>}
        {active && !pg && r.phase === "running" && <Typography.Paragraph type="secondary" style={{ marginTop: 16, marginBottom: 0 }}>
          想看到进度百分比和预计结束时间：指标里带上总步数，例如 <Typography.Text code>{'print({"step": 100, "total_steps": 5000, "loss": 0.5})'}</Typography.Text>，
          或直接打印完成比例 <Typography.Text code>{'{"progress": 0.02}'}</Typography.Text>；用 tqdm 进度条也可以。</Typography.Paragraph>}
        {r.status === "failed" && <Alert style={{ marginTop: 16 }} type="error" showIcon message={r.reason} />}
        {r.status === "succeeded" && r.reason && <Alert style={{ marginTop: 16 }} type="warning" showIcon message={r.reason} />}
        {r.status === "canceled" && <Alert style={{ marginTop: 16 }} type="warning" showIcon message={r.reason || "已停止"} />}
        {!r.store_ok && !active && <Alert style={{ marginTop: 16 }} type="warning" showIcon message="暂时读不到日志和结果文件" />}
      </Card>
      <Row gutter={[16, 16]}>
        <Col xs={24} xl={16}>
          {!!charts.length && <Card title="曲线" style={{ marginBottom: 16 }}><Row gutter={[24, 16]}>
            {charts.map(({ k, s }) => <Col xs={24} lg={12} key={k}><LineChart title={k} points={s} total={maxX} fmt={fmtNum} unit={xKey === "step" ? "步" : xKey === "epoch" ? "轮" : "次"} /></Col>)}
          </Row></Card>}
          <Card title="日志"><Log id={id} live={active} /></Card>
        </Col>
        <Col xs={24} xl={8}>
          <Card title={active ? "最新指标" : "最终指标"} style={{ marginBottom: 16 }}>
            {!keys.length ? <Empty image={Empty.PRESENTED_IMAGE_SIMPLE} description={<>没有识别到指标<br />在代码里 print 一个字典即可，例如<br /><Typography.Text code>{'print({"step": 10, "loss": 0.5})'}</Typography.Text></>} />
              : <Table size="small" pagination={false} rowKey="k" showHeader={false} dataSource={topMetrics(last, 100).map(([k, v]) => ({ k, v }))}
                columns={[{ dataIndex: "k" }, { dataIndex: "v", align: "right", render: (v: number) => <b>{fmtNum(v)}</b> }]} />}
          </Card>
          {!active && (!!r.saved_models.length || !!r.found_model || (!!r.files.length && !r.used_model)) && <Card title="模型" style={{ marginBottom: 16 }} extra={!r.saved_models.length && <SaveModel run={r} found={r.found_model} onSaved={() => { void q.refetch(); void qc.invalidateQueries({ queryKey: ["trained-models"] }); }} />}>
            {r.saved_models.map((m) => { const full = models.data?.items.find((x) => x.model_id === m.model_id);
              return <div key={m.model_id} style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: 8 }}><Link to="/models?tab=trained">{modelLabel(m)}</Link>
                {full && <InferRun model={full} button={<Button type="primary" size="small">推理</Button>} />}</div>; })}
            {!r.saved_models.length && <Typography.Text type="secondary">{r.found_model ? <>找到模型 <Typography.Text code>{r.found_model}</Typography.Text>，还没有存入模型库</> : "没有识别到模型文件，可以手动指定"}</Typography.Text>}
          </Card>}
          <Card title="结果文件" style={{ marginBottom: 16 }}>
            {!r.files.length ? <Typography.Text type="secondary">代码写出的新文件会出现在这里</Typography.Text>
              : <Table size="small" pagination={{ pageSize: 10, hideOnSinglePage: true, size: "small" }} rowKey="path" showHeader={false} dataSource={r.files} columns={[
                { dataIndex: "path", render: (v: string) => <span style={{ wordBreak: "break-all" }}>{v}</span> },
                { dataIndex: "size", align: "right", render: (v: number) => <span style={{ whiteSpace: "nowrap" }}>{fmtBytes(v)}</span> },
                { key: "d", width: 40, render: (_, f) => <Button type="text" size="small" aria-label={`下载 ${f.path}`} icon={<DownloadOutlined />} onClick={() => void download(f.path)} /> }]} />}
            {r.files_total > r.files.length && <Typography.Text type="secondary">共 {r.files_total} 个，只列出前 {r.files.length} 个</Typography.Text>}
          </Card>
          <Card title="复现信息" extra={<Button type="link" size="small" onClick={() => void download("")}>下载代码快照</Button>}>
            <Descriptions size="small" column={1} items={[
              { key: "s", label: "代码", children: `${runSource(r)}（${r.code.files} 个文件，${fmtBytes(r.code.bytes)}）` },
              ...(r.used_model ? [{ key: "m", label: "使用模型", children: <Link to="/models?tab=trained">{modelLabel(r.used_model)}</Link> }] : []),
              ...(r.code.input ? [{ key: "n", label: "输入文件", children: r.code.input }] : []),
              ...(r.code.dataset ? [{ key: "d", label: "数据集", children: <><Link to="/datasets">{`${r.code.dataset.name} v${r.code.dataset.version}`}</Link>
                <Typography.Text type="secondary">（{r.code.dataset.dir}）</Typography.Text></> }] : []),
              ...(r.from_run ? [{ key: "f", label: "沿用快照", children: <Link to={`/runs/${r.from_run}`}>{r.from_run}</Link> }] : []),
              { key: "h", label: "代码指纹", children: <Typography.Text code copyable={{ text: r.code.sha256 }}>{r.code.sha256.slice(0, 12)}</Typography.Text> },
              { key: "i", label: "镜像", children: r.image.split("/").slice(-2).join("/") },
              { key: "r", label: "资源", children: `${specText(r)} · 最长 ${r.max_hours} 小时` },
              { key: "c", label: "命令", children: <Typography.Text code style={{ wordBreak: "break-all" }}>{r.command}</Typography.Text> },
              ...(r.smoke_command ? [{ key: "t", label: "试跑", children: <Typography.Text code style={{ wordBreak: "break-all" }}>{r.smoke_command}</Typography.Text> }] : []),
            ]} />
          </Card>
        </Col>
      </Row>
    </>
  );
}
