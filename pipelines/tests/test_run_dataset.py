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
