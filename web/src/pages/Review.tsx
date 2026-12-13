// 单条复核（FR-WEB-02 键盘流：J/K 切换、A 接受、E 编辑、R 拒绝、Enter 保存）
// AC-WEB-02：领取列表存 sessionStorage，刷新后状态不丢；提交带幂等键，断网重试不重复写
import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { Alert, Button, Card, Col, Descriptions, Image, Input, Row, Select, Space, Tag, Typography, message } from "antd";
import { useQuery, useQueryClient } from "@tanstack/react-query";
import { useLocation, useNavigate, useParams, useSearchParams } from "react-router-dom";
import { api } from "../api/client";
import { ApiError, describeError } from "../api/errors";
import type { ReviewItem } from "../api/views";
import { checkSmiles, MoleculeCard, useRDKit } from "../components/Molecule";
import { Warnings } from "../components/Results";
import { useTask } from "../hooks";

export const QUEUE_KEY = "bp.review.queue";
export const loadQueue = (): string[] => JSON.parse(sessionStorage.getItem(QUEUE_KEY) ?? "[]");
export const saveQueue = (ids: string[]) => sessionStorage.setItem(QUEUE_KEY, JSON.stringify(ids));

/** 小图最多放大到 128 像素（再大只会更糊），大图按栏宽显示、点开看原尺寸 */
function SourceImage({ url }: { url: string }) {
  const [size, setSize] = useState<[number, number] | null>(null);
  const long = size ? Math.max(...size) : 0, small = long > 0 && long < 128;
  return (
    <>
      <Image src={url} alt="原图" preview={!small} width={small ? Math.round(size![0] * 128 / long) : undefined} style={{ maxWidth: "100%", border: "1px solid #eee" }}
        onLoad={(e) => { const i = e.target as HTMLImageElement; setSize([i.naturalWidth, i.naturalHeight]); }} />{/* antd 把事件挂在外层容器上，要取 target */}
      {size && <div><Typography.Text type="secondary">原始分辨率 {size[0]}×{size[1]}{small ? "，图片本身较小，放大也不会更清楚" : "，点击查看原尺寸"}</Typography.Text></div>}
    </>
  );
}

type Verdict = "accepted" | "corrected" | "rejected";

export default function Review() {
  const { itemId = "" } = useParams();
  const [params] = useSearchParams();
  const loc = useLocation();
  const nav = useNavigate();
  const qc = useQueryClient();
  const rdkit = useRDKit();
  const queue = useMemo(loadQueue, [itemId]);
  const idx = queue.indexOf(itemId);
  const fallback = (loc.state as { prediction?: Record<string, any> } | null)?.prediction;

  const item = useQuery({
    queryKey: ["review", itemId],
    retry: false,
    queryFn: async () => {
      try {
        return (await api.GET("/v1/review/items/{item_id}", { params: { path: { item_id: itemId } } })).data as ReviewItem;
      } catch (e) {
        if (e instanceof ApiError && e.status === 404 && fallback) {
          return { item_id: itemId, task_name: params.get("task") ?? "ocsr", prediction: fallback, status: "external",
                   source: "result_page", confidence: fallback.confidence ?? null } as ReviewItem;
        }
        throw e;
      }
    },
  });
  const task = useTask(item.data?.task_name);
  const renderer = item.data?.ui?.renderer ?? task.data?.ui.renderer ?? "molecule";
  const pred = item.data?.prediction ?? {};
  const [draft, setDraft] = useState<string>("");
  const [editing, setEditing] = useState(false);
  const [saving, setSaving] = useState(false);
  const inputRef = useRef<any>(null);

  useEffect(() => {
    setDraft(renderer === "molecule" ? (pred.smiles_canonical ?? pred.smiles ?? "") : (pred.label ?? ""));
    setEditing(false);
  }, [itemId, item.data]); // eslint-disable-line react-hooks/exhaustive-deps

  const check = renderer === "molecule" ? checkSmiles(rdkit, draft, 260) : null;
  const changed = renderer === "molecule" ? draft !== (pred.smiles_canonical ?? pred.smiles) : draft !== pred.label;

  const go = useCallback((delta: number) => {
    const next = queue[idx + delta];
    if (next) nav(`/review/${next}`);
  }, [queue, idx, nav]);

  const submit = useCallback(async (verdict: Verdict) => {
    if (!item.data || saving) return;
    if (verdict === "corrected" && renderer === "molecule" && !check?.valid) {
      message.warning("结构不合法，无法保存");
      return;
    }
    setSaving(true);
    try {
      const payload = verdict === "corrected" ? (renderer === "molecule" ? { smiles: draft } : { label: draft }) : undefined;
      await api.POST("/v1/feedback", {
        body: { item_id: itemId, verdict, payload, task: item.data.task_name, prediction: pred },
        headers: { "Idempotency-Key": `fb-${itemId}-${verdict}-${draft}` },
      });
      message.success({ accepted: "已接受", corrected: "已修正", rejected: "已拒绝" }[verdict]);
      qc.invalidateQueries({ queryKey: ["review"] });
      if (idx >= 0 && idx + 1 < queue.length) go(1);
      else if (idx >= 0) nav("/queue");
    } catch (e) {
      message.error(describeError(e));
    } finally {
      setSaving(false);
    }
  }, [item.data, saving, renderer, check, draft, itemId, pred, qc, idx, queue, go, nav]);

  useEffect(() => {
    function onKey(e: KeyboardEvent) {
      const typing = (e.target as HTMLElement)?.tagName === "INPUT";
      if (typing) {
        if (e.key === "Enter") { e.preventDefault(); submit(changed ? "corrected" : "accepted"); }
        if (e.key === "Escape") { setEditing(false); (e.target as HTMLElement).blur(); }
        return;
      }
      const k = e.key.toLowerCase();
      if (k === "j") go(1);
      else if (k === "k") go(-1);
      else if (k === "a") submit("accepted");
      else if (k === "r") submit("rejected");
      else if (k === "e") { e.preventDefault(); setEditing(true); setTimeout(() => inputRef.current?.focus(), 0); }
      else if (e.key === "Enter") submit(changed ? "corrected" : "accepted");
    }
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [go, submit, changed]);

  if (item.error) return <Alert type="error" message={describeError(item.error)} />;
  if (!item.data) return null;
  const d = item.data;
  const classes: string[] = task.data?.spec?.output?.classes ?? [];

  return (
    <Card title={<Space>复核 {d.item_id}{idx >= 0 && <Tag>{idx + 1}/{queue.length}</Tag>}<Tag>{d.status}</Tag></Space>}
      extra={<Typography.Text type="secondary">J/K 切换 · A 接受 · E 编辑 · R 拒绝 · Enter 保存</Typography.Text>}>
      <Row gutter={24}>
        <Col span={10}>
          <Typography.Title level={5}>原图</Typography.Title>
          {d.image_url ? <SourceImage key={itemId} url={d.image_url} />
            : <Alert type="info" message="无原图（同步请求的原图在复核入队时异步落盘）" />}
          <Descriptions size="small" column={1} style={{ marginTop: 12 }}>
            <Descriptions.Item label="来源">{d.source}</Descriptions.Item>
            <Descriptions.Item label="模型版本">{d.model_version ?? pred.model_version ?? "-"}</Descriptions.Item>
            <Descriptions.Item label="置信度">{d.confidence != null ? (d.confidence * 100).toFixed(1) + "%" : "-"}</Descriptions.Item>
            <Descriptions.Item label="警告"><Warnings items={pred.warnings ?? []} /></Descriptions.Item>
          </Descriptions>
        </Col>
        <Col span={14}>
          <Row gutter={16}>
            <Col span={12}>
              <Typography.Title level={5}>模型输出</Typography.Title>
              {renderer === "molecule"
                ? <MoleculeCard smiles={pred.smiles_canonical ?? pred.smiles ?? ""} inchikey={pred.inchikey} valid={pred.valid} />
                : <Typography.Title level={4}>{pred.label}</Typography.Title>}
            </Col>
            <Col span={12}>
              <Typography.Title level={5}>修正后 {changed && <Tag color="orange">已修改</Tag>}</Typography.Title>
              {renderer === "molecule" ? (
                <Space direction="vertical" style={{ width: "100%" }}>
                  {check?.svg ? <div dangerouslySetInnerHTML={{ __html: check.svg }} style={{ border: "1px solid #eee" }} />
                    : <Alert type="error" message="结构非法" />}
                  <Input ref={inputRef} value={draft} disabled={!editing} onChange={(e) => setDraft(e.target.value)}
                    status={check?.valid ? undefined : "error"} placeholder="SMILES（Ketcher 编辑器见路线图）" />
                </Space>
              ) : (
                <Select value={draft} onChange={setDraft} options={classes.map((c) => ({ value: c, label: c }))} style={{ width: "100%" }} />
              )}
            </Col>
          </Row>
          <Space style={{ marginTop: 24 }}>
            <Button onClick={() => go(-1)} disabled={idx <= 0}>上一条 (K)</Button>
            <Button type="primary" onClick={() => submit("accepted")} loading={saving}>接受 (A)</Button>
            <Button onClick={() => { setEditing(true); setTimeout(() => inputRef.current?.focus(), 0); }}>编辑 (E)</Button>
            <Button type="primary" ghost disabled={!changed} onClick={() => submit("corrected")} loading={saving}>保存修正 (Enter)</Button>
            <Button danger onClick={() => submit("rejected")} loading={saving}>拒绝 (R)</Button>
            <Button onClick={() => go(1)} disabled={idx < 0 || idx + 1 >= queue.length}>下一条 (J)</Button>
          </Space>
        </Col>
      </Row>
    </Card>
  );
}
