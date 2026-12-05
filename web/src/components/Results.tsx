// 结果渲染：由 TaskSpec.ui.renderer 选择（SPEC §3.4 第 8 步），不在页面里写 if task == ...
import { Card, Empty, List, Progress, Space, Tag, Typography } from "antd";
import type { AnyResult, ClassResult, MoleculeResult } from "../api/views";
import { MoleculeCard } from "./Molecule";

const WARN: Record<string, string> = {
  low_confidence: "低置信度", rdkit_invalid: "结构非法", truncated: "解码截断", beam_reduced: "已降级(beam)", degraded: "已降级",
};

export function Warnings({ items }: { items: string[] }) {
  return <>{items.map((w) => <Tag key={w} color="warning">{WARN[w] ?? w}</Tag>)}</>;
}

function ClassificationResult({ r }: { r: ClassResult }) {
  return (
    <Space direction="vertical" style={{ width: 260 }}>
      <Typography.Title level={5} style={{ margin: 0 }}>{r.label}</Typography.Title>
      {r.top_k.map((t) => (
        <div key={t.label}>
          <Typography.Text>{t.label}</Typography.Text>
          <Progress percent={Math.round(t.prob * 1000) / 10} size="small" />
        </div>
      ))}
    </Space>
  );
}

const RENDERERS: Record<string, (r: AnyResult) => JSX.Element> = {
  molecule: (r) => {
    const m = r as MoleculeResult;
    return <MoleculeCard smiles={m.smiles_canonical || m.smiles} inchikey={m.inchikey} confidence={m.confidence} valid={m.valid} />;
  },
  classification: (r) => <ClassificationResult r={r as ClassResult} />,
};

export function ResultList({ renderer, results, onReview }:
  { renderer: string; results: AnyResult[]; onReview?: (r: AnyResult) => void }) {
  const render = RENDERERS[renderer] ?? ((r: AnyResult) => <pre>{JSON.stringify(r, null, 2)}</pre>);
  if (!results.length) return <Empty description="未识别到结果" />;
  return (
    <List
      grid={{ gutter: 16, xs: 1, sm: 2, md: 3, lg: 4 }}
      dataSource={results}
      renderItem={(r) => (
        <List.Item key={r.item_id}>
          <Card size="small" title={r.page_no !== undefined ? `第 ${r.page_no + 1} 页` : undefined}
            extra={onReview && <a onClick={() => onReview(r)}>修正</a>}>
            {render(r)}
            <div style={{ marginTop: 8 }}><Warnings items={r.warnings ?? []} /></div>
          </Card>
        </List.Item>
      )}
    />
  );
}

/** 原图 + 归一化 bbox 叠加（PageViewer 的轻量实现）。 */
export function PageWithBoxes({ src, results, active }: { src: string; results: AnyResult[]; active?: string }) {
  return (
    <div style={{ position: "relative", display: "inline-block", maxWidth: "100%" }}>
      <img src={src} style={{ maxWidth: "100%", display: "block" }} alt="page" />
      {results.map((r, i) => {
        const [x1, y1, x2, y2] = r.bbox ?? [0, 0, 1, 1];
        return (
          <div key={r.item_id} title={`#${i + 1}`} style={{
            position: "absolute", left: `${x1 * 100}%`, top: `${y1 * 100}%`, width: `${(x2 - x1) * 100}%`,
            height: `${(y2 - y1) * 100}%`, border: `2px solid ${active === r.item_id ? "#fa541c" : "#1677ff"}`,
            boxSizing: "border-box", pointerEvents: "none" }}>
            <span style={{ background: "#1677ff", color: "#fff", fontSize: 11, padding: "0 4px" }}>{i + 1}</span>
          </div>
        );
      })}
    </div>
  );
}
