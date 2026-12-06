"""从 FastAPI 应用导出 OpenAPI（SPEC §4.3：前端从 OpenAPI 生成类型，契约以此文件为准）。

    python scripts/export_openapi.py            # 写入 services/ocsr-api/openapi.yaml
    python scripts/export_openapi.py --check    # CI：文件与代码不一致则失败
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import yaml
from biopulse_core.config import Settings
from ocsr_api.app import create_app

OUT = Path(__file__).resolve().parents[1] / "services" / "ocsr-api" / "openapi.yaml"


def _normalize(node):
    """抹平 FastAPI 版本差异：文件字段有的版本输出 `format: binary`，有的只输出 `contentMediaType`。
    统一保留 contentMediaType（OpenAPI 3.1 写法），让 --check 不随依赖版本翻转。"""
    if isinstance(node, dict):
        if "contentMediaType" in node and node.get("format") == "binary":
            node.pop("format")
        for v in node.values():
            _normalize(v)
    elif isinstance(node, list):
        for v in node:
            _normalize(v)
    return node


def render() -> str:
    spec = _normalize(create_app(Settings()).openapi())
    spec["servers"] = [{"url": "http://localhost:8080", "description": "local"},
                       {"url": "http://ocsr-api.bp-online.svc.cluster.local:8080", "description": "cluster"}]
    spec.setdefault("components", {})["securitySchemes"] = {
        "bearerAuth": {"type": "http", "scheme": "bearer", "bearerFormat": "JWT"},
        "apiKey": {"type": "apiKey", "in": "header", "name": "X-API-Key"}}
    spec["security"] = [{"bearerAuth": []}, {"apiKey": []}]
    return yaml.safe_dump(spec, sort_keys=False, allow_unicode=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    text = render()
    if args.check:
        if not OUT.exists() or OUT.read_text(encoding="utf-8") != text:
            print("openapi.yaml is stale: run python scripts/export_openapi.py", file=sys.stderr)
            return 1
        return 0
    OUT.write_text(text, encoding="utf-8")
    print(f"wrote {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
