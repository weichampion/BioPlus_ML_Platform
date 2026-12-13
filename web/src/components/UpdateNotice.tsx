// 页面一直开着时不会自己更新：发现服务器上有新版本就提示刷新
import { useEffect, useState } from "react";
import { Alert, Button } from "antd";

const entry = (html: string) => html.match(/assets\/index-[\w-]+\.js/)?.[0];
const mine = entry(document.documentElement.outerHTML);

export function UpdateNotice() {
  const [stale, setStale] = useState(false);
  useEffect(() => {
    if (!mine || stale) return;                                  // 开发模式没有带哈希的入口文件
    const check = () => fetch("/", { cache: "no-store" }).then((r) => (r.ok ? r.text() : "")).then((t) => { const e = entry(t); if (e && e !== mine) setStale(true); }, () => {});
    const seen = () => { if (!document.hidden) void check(); };
    const t = window.setInterval(check, 60_000);
    document.addEventListener("visibilitychange", seen);
    return () => { clearInterval(t); document.removeEventListener("visibilitychange", seen); };
  }, [stale]);
  return stale ? <Alert banner type="info" message="平台页面有新版本，刷新后生效" action={<Button size="small" type="primary" onClick={() => location.reload()}>刷新</Button>} /> : null;
}
