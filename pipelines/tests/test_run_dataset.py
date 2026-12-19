"""代码运行数据集的处理脚本（C-39）：只用标准库，在 17 号机的 Pod 里跑。"""
from __future__ import annotations

import io
import json
import zipfile
from pathlib import Path

import pytest
from biopulse_pipelines import run_dataset as R
from PIL import Image


def _png(color) -> bytes:
    b = io.BytesIO()
    Image.new("RGB", (4, 4), color).save(b, "PNG")
    return b.getvalue()


@pytest.fixture
def roots(tmp_path, monkeypatch):
    monkeypatch.setattr(R, "ROOT", tmp_path / "datasets")
    monkeypatch.setattr(R, "MODELS", tmp_path / "models")
    (tmp_path / "models").mkdir()
    return tmp_path


def _serve(tmp_path: Path, name: str, data: bytes, parts: int = 2) -> dict:
    """把文件切成几片，用 file:// 地址代替预签名 URL"""
    n = -(-len(data) // parts)
    urls = []
    for i in range(parts):
        p = tmp_path / f"{name}.part{i}"
        p.write_bytes(data[i * n:(i + 1) * n])
        urls.append(p.as_uri())
    return {"path": name, "size": len(data), "urls": urls}


def test_upload_jsonl_dedupe_split_and_zip(roots):
    rows = [json.dumps({"q": f"问题{i}", "a": "答"}, ensure_ascii=False) for i in range(200)]
    body = "\n".join([*rows, rows[0], '{"a": "答", "q": "问题1"}', "", "not json"]) + "\n"
    z = io.BytesIO()
    with zipfile.ZipFile(z, "w") as zf:
        zf.writestr("imgs/a.png", _png("red"))
        zf.writestr("imgs/a.txt", "a red square")
        zf.writestr("imgs/b.png", _png("red"))                  # 与 a.png 内容相同
        zf.writestr("imgs/c.png", b"broken")
        zf.writestr("labels.csv", "x,y\n1,2\n1,2\n3,4\n")
        zf.writestr("__MACOSX/._junk", "x")
    conf = {"dataset_id": "rds-test01", "options": {"val_ratio": 0.1},
            "files": [_serve(roots, "chat.jsonl", body.encode(), 3), _serve(roots, "extra.zip", z.getvalue())]}
    m = R.prepare(conf)
    s = m["stats"]
    assert s["rows_out"] == 200 + 2 and s["duplicates"] == 3 and s["invalid"] == 1 and s["empty"] == 1
    assert s["images_dup"] == 1 and s["images_invalid"] == 1 and s["train_rows"] + s["val_rows"] == 202
    out = roots / "datasets" / "rds-test01"
    train = (out / "train" / "chat.jsonl").read_text().splitlines()
    val = (out / "val" / "chat.jsonl").read_text().splitlines()
    assert len(train) + len(val) == 200 and 5 <= len(val) <= 40
    pngs = list(out.rglob("*.png"))
    assert len(pngs) == 1 and (pngs[0].with_suffix(".txt")).exists()     # 标注跟着图片
    labels = [p for p in out.rglob("labels.csv")]
    assert all(p.read_text().startswith("x,y\n") for p in labels)
    assert json.loads((out / "manifest.json").read_text())["layout"] == "split"
    assert not (roots / "datasets" / ".work" / "rds-test01").exists()
    # 切分稳定：再处理一次结果相同
    R.prepare(conf)
    assert (out / "val" / "chat.jsonl").read_text().splitlines() == val


def test_server_source_and_delete(roots):
    d = roots / "models" / "corpus"
    d.mkdir()
    (d / "a.txt").write_text("x\ny\nx\n\n")
    (d / "README.md").write_text("hi")
    m = R.prepare({"dataset_id": "rds-test02", "source_path": "corpus", "options": {}})
    out = roots / "datasets" / "rds-test02"
    assert (out / "a.txt").read_text() == "x\ny\n" and (out / "README.md").exists()
    assert m["layout"] == "flat" and m["stats"]["other_files"] == 1
    R.delete("rds-test02")
    assert not out.exists()


def test_rejects_bad_input(roots):
    with pytest.raises(SystemExit):
        R.prepare({"dataset_id": "rds-test03", "source_path": "../etc", "options": {}})
    with pytest.raises(SystemExit):
        R.safe_rel("../x")
    with pytest.raises(SystemExit):
        R.delete("../../etc")
    (roots / "models" / "empty").mkdir()
    (roots / "models" / "empty" / "e.txt").write_text("\n\n")
    with pytest.raises(SystemExit, match="没有剩下"):
        R.prepare({"dataset_id": "rds-test04", "source_path": "empty", "options": {}})


# —— HuggingFace 来源：本地起一个假的镜像（文件列表分页、302 跳到 CDN、CDN 支持 Range、偶尔 429）——
class _Mirror:
    def __init__(self, files: dict[str, bytes], oids: dict[str, str] | None = None) -> None:
        import hashlib
        import http.server
        import threading

        self.files, self.hits, self.throttled = files, [], set()
        oids = oids or {p: hashlib.sha256(b).hexdigest() for p, b in files.items()}
        me = self

        class H(http.server.BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def do_GET(self):  # noqa: N802
                me.hits.append(self.path)
                assert self.headers["User-Agent"] == R.UA
                base = f"http://127.0.0.1:{self.server.server_port}"
                if self.path.startswith("/api/datasets/org/ds/tree/main"):
                    names = sorted(me.files)
                    page = names[:2] if "cursor" not in self.path else names[2:]
                    body = json.dumps([{"type": "directory", "path": "data"}] + [
                        {"type": "file", "path": n, "size": len(me.files[n]),
                         **({"lfs": {"oid": oids[n]}} if n.endswith(".parquet") else {})} for n in page]).encode()
                    self.send_response(200)
                    if "cursor" not in self.path:
                        nxt = f"{base}/api/datasets/org/ds/tree/main?recursive=true&cursor=x"
                        self.send_header("Link", f'<{nxt}>; rel="next"')
                elif self.path.startswith("/api/datasets/"):
                    self.send_response(404)
                    body = b"{}"
                elif self.path.startswith("/datasets/org/ds/resolve/main/"):
                    name = self.path.split("/resolve/main/", 1)[1]
                    if name not in me.throttled:             # 第一次 429，之后跳到 CDN
                        me.throttled.add(name)
                        self.send_response(429)
                        self.send_header("Retry-After", "0")
                        body = b""
                    else:
                        self.send_response(302)
                        self.send_header("Location", f"http://localhost:{self.server.server_port}/cdn/{name}?sig=1")
                        body = b""
                elif self.path.startswith("/cdn/"):
                    assert "Authorization" not in self.headers   # 令牌不发给 CDN
                    data = me.files[self.path[5:].split("?")[0]]
                    rng = self.headers.get("Range")
                    if rng:
                        a, b = (int(x) for x in rng.split("=")[1].split("-"))
                        body = data[a:b + 1]
                        self.send_response(206)
                    else:
                        body = data
                        self.send_response(200)
                else:
                    self.send_response(404)
                    body = b""
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        self.srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), H)
        threading.Thread(target=self.srv.serve_forever, daemon=True).start()
        self.url = f"http://127.0.0.1:{self.srv.server_port}"

    def close(self):
        self.srv.shutdown()


def _parquet(rows: list[dict]) -> bytes:
    import pyarrow as pa
    import pyarrow.parquet as pq
    b = io.BytesIO()
    pq.write_table(pa.Table.from_pylist(rows), b, row_group_size=7)
    return b.getvalue()


@pytest.fixture
def mirror(roots, monkeypatch):
    rows = [{"text": f"句子{i}", "label": i % 2} for i in range(50)] + [{"text": "句子1", "label": 1}]
    img = _parquet([{"image": {"bytes": b"\x89PNG", "path": "a.png"}}])
    files = {"data/train.parquet": _parquet(rows), "data/img.parquet": img,
             "README.md": b"# ds\n", ".gitattributes": b"*.parquet lfs\n", "other/skip.txt": b"no\n"}
    m = _Mirror(files)
    monkeypatch.setenv("HF_ENDPOINT", m.url)
    monkeypatch.setenv("HF_TOKEN", "hf_test")
    monkeypatch.setattr(R, "HF_CHUNK", 1000)                     # 小分段，走并行 Range
    monkeypatch.setattr(R.time, "sleep", lambda s: None)
    yield m
    m.close()


def test_hf_download_filter_and_parquet_to_jsonl(roots, mirror):
    conf = {"dataset_id": "rds-hf0001", "options": {"to_jsonl": True},
            "hf": {"repo": "org/ds", "revision": "main", "include": ["data", "README.md"]}}
    m = R.prepare(conf)
    s = m["stats"]
    out = roots / "datasets" / "rds-hf0001"
    lines = (out / "data" / "train.jsonl").read_text().splitlines()
    assert len(lines) == 50 and s["duplicates"] == 1 and s["converted"] == 1
    assert json.loads(lines[0]) == {"text": "句子0", "label": 0}
    assert (out / "data" / "img.parquet").exists() and s["parquet_rows"] == 1   # 二进制列保持 parquet
    assert (out / "README.md").exists()
    assert not (out / "other").exists() and not (out / ".gitattributes").exists()
    assert any("cursor" in h for h in mirror.hits)                              # 文件列表翻页
    assert sum(h.startswith("/cdn/data/train.parquet") for h in mirror.hits) > 1  # 分段下载


def test_hf_keep_parquet_and_errors(roots, mirror):
    m = R.prepare({"dataset_id": "rds-hf0002", "options": {}, "hf": {"repo": "org/ds", "include": ["data/*.parquet"]}})
    assert m["stats"]["parquet_rows"] == 52 and m["stats"]["rows_out"] == 0
    assert {f["path"]: f.get("rows") for f in m["files"]} == {"data/img.parquet": 1, "data/train.parquet": 51}
    with pytest.raises(SystemExit, match="找不到"):
        R.prepare({"dataset_id": "rds-hf0003", "hf": {"repo": "org/missing"}})
    with pytest.raises(SystemExit, match="没有符合条件"):
        R.prepare({"dataset_id": "rds-hf0004", "hf": {"repo": "org/ds", "include": ["nope/*"]}})


def test_hf_checksum_mismatch(roots, monkeypatch):
    m = _Mirror({"a.parquet": _parquet([{"x": 1}])}, oids={"a.parquet": "0" * 64})
    monkeypatch.setenv("HF_ENDPOINT", m.url)
    monkeypatch.setattr(R.time, "sleep", lambda s: None)
    try:
        with pytest.raises(SystemExit, match="校验失败"):
            R.prepare({"dataset_id": "rds-hf0005", "hf": {"repo": "org/ds"}})
    finally:
        m.close()
