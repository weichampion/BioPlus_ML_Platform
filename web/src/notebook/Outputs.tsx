// 单元输出（C-34）。环境是共用的，笔记本内容不可信：HTML 一律净化，脚本不执行，SVG 按图片显示。
import { memo, useMemo } from "react";
import DOMPurify from "dompurify";
import { marked } from "marked";
import { foldCarriage, type Output } from "./session";

const str = (v: unknown) => (Array.isArray(v) ? v.join("") : typeof v === "string" ? v : JSON.stringify(v, null, 2));
// eslint-disable-next-line no-control-regex
const plain = (s: string) => foldCarriage(s).replace(/\x1b\[[0-9;?]*[A-Za-z]/g, "");
const clean = (html: string) => DOMPurify.sanitize(html, { FORBID_TAGS: ["style", "form", "input", "button", "textarea", "select"], ADD_ATTR: ["target"] });

export const Html = memo(({ html, className = "" }: { html: string; className?: string }) => {
  const safe = useMemo(() => clean(html), [html]);
  return <div className={`nb-html ${className}`} dangerouslySetInnerHTML={{ __html: safe }} />;
});
export const Markdown = ({ source }: { source: string }) => <Html className="nb-md" html={marked.parse(source, { async: false })} />;

function Rich({ data }: { data: Record<string, unknown> }) {
  if (data["text/html"]) return <Html html={str(data["text/html"])} />;
  for (const t of ["image/png", "image/jpeg", "image/gif"])
    if (data[t]) return <img alt="输出图片" src={`data:${t};base64,${str(data[t]).replace(/\s/g, "")}`} style={{ maxWidth: "100%" }} />;
  if (data["image/svg+xml"]) return <img alt="输出图形" src={`data:image/svg+xml;charset=utf-8,${encodeURIComponent(str(data["image/svg+xml"]))}`} style={{ maxWidth: "100%" }} />;
  if (data["text/markdown"]) return <Markdown source={str(data["text/markdown"])} />;
  return <pre>{plain(str(data["text/plain"] ?? Object.values(data)[0] ?? ""))}</pre>;
}

export const Outputs = memo(({ items }: { items: Output[] }) => (
  <div className="nb-out">{items.map((o, i) => {
    if (o.output_type === "stream") return <pre key={i} className={o.name === "stderr" ? "nb-stderr" : ""}>{plain(o.text)}</pre>;
    if (o.output_type === "error") return <pre key={i} className="nb-error">{plain(o.traceback.length ? o.traceback.join("\n") : `${o.ename}: ${o.evalue}`)}</pre>;
    return <Rich key={i} data={o.data as Record<string, unknown>} />;
  })}</div>
));
