"""代码运行用的数据集（C-39）：Airflow `prepare_run_dataset` 在 17 号机的数据处理 Pod 里执行本文件。

只用标准库（有 PIL 就顺带校验图片），DAG 以 `python3 -c <源码> prepare` 运行，镜像里不必装平台代码。

    prepare  读环境变量 RD_CONF（JSON），产出 RD_ROOT/<dataset_id>/ 与 manifest.json
    delete   删除 RD_ROOT/<dataset_id>（参数为 dataset_id）

RD_CONF：
    dataset_id     rds-xxxx
    files          上传来源：[{"path": 相对路径, "size": 字节数, "urls": [分片的预签名 GET 地址，按顺序]}]
    source_path    服务器来源：RD_MODELS 下的相对路径（目录或单个文件）
    options        dedupe（默认 true）、val_ratio（0~0.5，默认 0）、seed
    manifest_put   处理结果回传的预签名 PUT 地址（Content-Type: application/json）

处理规则：
- 压缩包（zip / tar / tar.gz / tgz）先解开，路径不得越出目录；
- jsonl：逐行解析，丢掉空行和解析失败的行；csv / tsv：保留表头，按行处理；txt：按行处理；
- 去重：同一数据集里内容完全相同的行 / 图片只留第一份（jsonl 按键排序后的内容比较）；
- 图片：校验能否打开，同名的 .txt / .json 标注跟着图片走；
- 其他文件原样复制；
- val_ratio > 0 时按内容哈希稳定切分，输出 train/ 与 val/ 两个目录，结构与原来一致。
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import os
import re
import shutil
import sys
import tarfile
import time
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(os.environ.get("RD_ROOT", "/data/datasets"))
MODELS = Path(os.environ.get("RD_MODELS", "/data/models"))
TEXT = {".jsonl", ".txt", ".csv", ".tsv"}
IMAGES = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".gif"}
ARCHIVES = (".zip", ".tar", ".tar.gz", ".tgz")
SIDECAR = {".txt", ".json"}
MAX_LISTED = 2000
ID = re.compile(r"^rds-[a-z0-9]{6,40}$")

try:                                                     # 可选：校验图片
    from PIL import Image
except ImportError:                                      # pragma: no cover
    Image = None


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def safe_rel(rel: str) -> Path:
    p = Path(rel)
    if p.is_absolute() or ".." in p.parts or not p.parts:
        raise SystemExit(f"非法路径：{rel}")
    return p


def is_archive(name: str) -> bool:
    return name.lower().endswith(ARCHIVES)


def strip_archive(name: str) -> str:
    low = name.lower()
    for ext in sorted(ARCHIVES, key=len, reverse=True):
        if low.endswith(ext):
            return name[: -len(ext)]
    return name


def extract(archive: Path, dest: Path) -> None:
    dest.mkdir(parents=True, exist_ok=True)
    if archive.name.lower().endswith(".zip"):
        with zipfile.ZipFile(archive) as z:
            for m in z.infolist():
                if m.is_dir():
                    continue
                target = dest / safe_rel(m.filename)
                target.parent.mkdir(parents=True, exist_ok=True)
                with z.open(m) as src, open(target, "wb") as out:
                    shutil.copyfileobj(src, out, 1 << 20)
    else:
        with tarfile.open(archive) as t:
            t.extractall(dest, filter="data")           # 拒绝绝对路径、.. 和链接越界


def fetch(conf: dict, raw: Path) -> Path:
    """把输入准备好，返回要处理的根目录"""
    if conf.get("source_path"):
        src = (MODELS / safe_rel(conf["source_path"])).resolve()
        if not src.is_relative_to(MODELS.resolve()) or not src.exists():
            raise SystemExit(f"服务器上找不到 {conf['source_path']}")
        if src.is_file() and is_archive(src.name):
            log(f"解压 {src.name}")
            extract(src, raw / strip_archive(src.name))
            return raw
        if src.is_file():
            raw.mkdir(parents=True, exist_ok=True)
            os.symlink(src, raw / src.name)
            return raw
        return src
    raw.mkdir(parents=True, exist_ok=True)
    total = sum(f["size"] for f in conf["files"])
    got, last = 0, 0.0
    for f in conf["files"]:
        target = raw / safe_rel(f["path"])
        target.parent.mkdir(parents=True, exist_ok=True)
        with open(target, "wb") as out:
            for url in f["urls"]:
                with urllib.request.urlopen(url, timeout=600) as r:  # noqa: S310 - 预签名地址
                    while chunk := r.read(1 << 22):
                        out.write(chunk)
                        got += len(chunk)
                        if time.time() - last > 30:
                            log(f"下载 {got / 2**20:,.0f} / {total / 2**20:,.0f} MB")
                            last = time.time()
        if target.stat().st_size != f["size"]:
            raise SystemExit(f"{f['path']} 大小不对：应为 {f['size']}，实际 {target.stat().st_size}")
        if is_archive(target.name):
            log(f"解压 {f['path']}")
            extract(target, target.parent / strip_archive(target.name))
            target.unlink()
    log(f"下载完成：{len(conf['files'])} 个文件，{total / 2**20:,.1f} MB")
    return raw


class Prep:
    def __init__(self, src: Path, out: Path, options: dict) -> None:
        self.src, self.out = src, out
        self.dedupe = options.get("dedupe", True)
        self.val = min(0.5, max(0.0, float(options.get("val_ratio") or 0)))
        self.seed = str(options.get("seed", 0))
        self.seen: set[int] = set()
        self.files: list[dict] = []
        self.samples: list[dict] = []
        self.s = {"files_in": 0, "rows_in": 0, "rows_out": 0, "train_rows": 0, "val_rows": 0, "empty": 0,
                  "invalid": 0, "duplicates": 0, "images": 0, "images_invalid": 0, "images_dup": 0,
                  "other_files": 0, "bytes_out": 0, "formats": {}}
        self.last = 0.0

    # —— 工具 ——
    def first(self, key: bytes) -> bool:
        """去重：第一次见到返回 True"""
        if not self.dedupe:
            return True
        h = int.from_bytes(hashlib.blake2b(key, digest_size=8).digest(), "big")
        if h in self.seen:
            return False
        self.seen.add(h)
        return True

    def split(self, key: bytes) -> str:
        if not self.val:
            return ""
        h = int.from_bytes(hashlib.blake2b(self.seed.encode() + key, digest_size=8).digest(), "big")
        return "val" if h / 2**64 < self.val else "train"

    def dest(self, part: str, rel: Path) -> Path:
        p = self.out / part / rel if part else self.out / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        return p

    def tick(self) -> None:
        if time.time() - self.last > 30:
            s = self.s
            log(f"已处理 {s['rows_in']:,} 行、{s['images']:,} 张图片；保留 {s['rows_out']:,} 行，"
                f"重复 {s['duplicates'] + s['images_dup']:,}，无效 {s['invalid'] + s['images_invalid']:,}")
            self.last = time.time()

    def record(self, rel: Path, rows: int | None = None) -> None:
        for part in (("train", "val") if self.val else ("",)):
            p = self.out / part / rel if part else self.out / rel
            if p.exists():
                size = p.stat().st_size
                self.s["bytes_out"] += size
                if len(self.files) < MAX_LISTED:
                    self.files.append({"path": str(p.relative_to(self.out)), "bytes": size,
                                       **({"rows": rows[part or "all"]} if isinstance(rows, dict) else {})})

    # —— 各类文件 ——
    def text(self, path: Path, rel: Path) -> None:
        ext = path.suffix.lower()
        outs: dict[str, object] = {}
        rows = {"train": 0, "val": 0, "all": 0}
        header: str | None = None
        sample: list[str] = []

        def write(part: str, line: str) -> None:
            if part not in outs:
                outs[part] = open(self.dest(part, rel), "w", encoding="utf-8", newline="")  # noqa: SIM115
                if header is not None:
                    outs[part].write(header)
            outs[part].write(line)

        with open(path, encoding="utf-8", errors="replace", newline="") as f:
            if ext in (".csv", ".tsv"):
                reader = csv.reader(f, delimiter="\t" if ext == ".tsv" else ",")
                head = next(reader, None)
                if head is None:
                    return
                buf = io.StringIO()
                w = csv.writer(buf, delimiter="\t" if ext == ".tsv" else ",", lineterminator="\n")
                w.writerow(head)
                header = buf.getvalue()
                lines = ((r, None) for r in reader)
            else:
                lines = ((None, line) for line in f)
            for row, line in lines:
                self.s["rows_in"] += 1
                if row is not None:
                    if not any(c.strip() for c in row):
                        self.s["empty"] += 1
                        continue
                    buf = io.StringIO()
                    csv.writer(buf, delimiter="\t" if ext == ".tsv" else ",", lineterminator="\n").writerow(row)
                    line = key = buf.getvalue()
                else:
                    line = line.rstrip("\r\n")
                    if not line.strip():
                        self.s["empty"] += 1
                        continue
                    key = line
                    if ext == ".jsonl":
                        try:
                            key = json.dumps(json.loads(line), sort_keys=True, ensure_ascii=False)
                        except ValueError:
                            self.s["invalid"] += 1
                            continue
                    line += "\n"
                kb = key.encode()
                if not self.first(kb):
                    self.s["duplicates"] += 1
                    continue
                part = self.split(kb)
                write(part, line)
                rows[part or "all"] += 1
                self.s["rows_out"] += 1
                if part:
                    self.s[f"{part}_rows"] += 1
                if len(sample) < 3:
                    sample.append(line.rstrip("\n")[:300])
                if self.s["rows_in"] % 100000 == 0:
                    self.tick()
        for o in outs.values():
            o.close()
        self.s["formats"][ext] = self.s["formats"].get(ext, 0) + 1
        if sample and len(self.samples) < 5:
            self.samples.append({"path": str(rel), "lines": sample})
        self.record(rel, rows)

    def image(self, path: Path, rel: Path, sidecars: list[Path]) -> None:
        self.s["images"] += 1
        data = path.read_bytes()
        if Image is not None:
            try:
                with Image.open(io.BytesIO(data)) as im:
                    im.verify()
            except Exception:  # noqa: BLE001 - 任何打不开的图都算无效
                self.s["images_invalid"] += 1
                return
        if not self.first(data):
            self.s["images_dup"] += 1
            return
        part = self.split(hashlib.sha256(data).digest())
        self.dest(part, rel).write_bytes(data)
        for sc in sidecars:
            shutil.copyfile(sc, self.dest(part, rel.with_name(sc.name)))
        self.s["formats"][path.suffix.lower()] = self.s["formats"].get(path.suffix.lower(), 0) + 1
        self.s["bytes_out"] += len(data)
        if self.s["images"] % 1000 == 0:
            self.tick()

    def other(self, path: Path, rel: Path) -> None:
        shutil.copyfile(path, self.dest("", rel))
        self.s["other_files"] += 1
        self.record(rel)

    def run(self) -> None:
        paths = sorted(p for p in self.src.rglob("*") if p.is_file() and not any(
            x.startswith(".") or x == "__MACOSX" for x in p.relative_to(self.src).parts))
        stems = {(p.parent, p.stem) for p in paths if p.suffix.lower() in IMAGES}
        taken = {p for p in paths if p.suffix.lower() in SIDECAR and (p.parent, p.stem) in stems}
        side: dict[tuple, list[Path]] = {}
        for p in taken:
            side.setdefault((p.parent, p.stem), []).append(p)
        for p in paths:
            if p in taken:
                continue
            self.s["files_in"] += 1
            rel = p.relative_to(self.src)
            ext = p.suffix.lower()
            if ext in IMAGES:
                self.image(p, rel, side.get((p.parent, p.stem), []))
            elif ext in TEXT:
                self.text(p, rel)
            else:
                self.other(p, rel)
        if self.s["images"]:
            self.files.append({"path": "（图片）", "count": self.s["images"] - self.s["images_invalid"]
                               - self.s["images_dup"]})
        self.tick()


def prepare(conf: dict) -> dict:
    did = conf["dataset_id"]
    if not ID.match(did):
        raise SystemExit(f"非法 dataset_id：{did}")
    work = ROOT / ".work" / did
    shutil.rmtree(work, ignore_errors=True)
    t0 = time.time()
    src = fetch(conf, work / "raw")
    out = work / "out"
    out.mkdir(parents=True)
    prep = Prep(src, out, conf.get("options") or {})
    prep.run()
    s = prep.s
    kept = s["rows_out"] + s["images"] - s["images_invalid"] - s["images_dup"] + s["other_files"]
    if not kept:
        raise SystemExit("处理后没有剩下任何数据：检查文件格式（支持 jsonl / csv / tsv / txt / 图片 / 压缩包）")
    manifest = {"dataset_id": did, "created_at": time.time(), "seconds": round(time.time() - t0),
                "layout": "split" if prep.val else "flat", "options": conf.get("options") or {},
                "stats": s, "files": prep.files, "files_total": s["files_in"], "samples": prep.samples}
    (out / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=1))
    final = ROOT / did
    shutil.rmtree(final, ignore_errors=True)
    out.rename(final)
    shutil.rmtree(work, ignore_errors=True)
    log(f"完成：保留 {s['rows_out']:,} 行，重复 {s['duplicates']:,}，无效 {s['invalid']:,}，空行 {s['empty']:,}；"
        f"图片 {s['images']:,}（重复 {s['images_dup']:,}，无效 {s['images_invalid']:,}）；"
        f"其他文件 {s['other_files']:,}；共 {s['bytes_out'] / 2**20:,.1f} MB，用时 {manifest['seconds']} 秒")
    if conf.get("manifest_put"):
        body = json.dumps(manifest, ensure_ascii=False).encode()
        req = urllib.request.Request(conf["manifest_put"], data=body, method="PUT",  # noqa: S310 - 预签名地址
                                     headers={"Content-Type": "application/json"})
        urllib.request.urlopen(req, timeout=60).close()  # noqa: S310 - 预签名地址
    return manifest


def delete(did: str) -> None:
    if not ID.match(did):
        raise SystemExit(f"非法 dataset_id：{did}")
    for p in (ROOT / did, ROOT / ".work" / did):
        shutil.rmtree(p, ignore_errors=True)
    log(f"已删除 {did}")


def main(argv: list[str]) -> int:
    if argv[:1] == ["prepare"]:
        m = prepare(json.loads(os.environ["RD_CONF"]))
        print(json.dumps({"dataset_id": m["dataset_id"], "rows_out": m["stats"]["rows_out"]}))
    elif argv[:1] == ["delete"] and len(argv) == 2:
        delete(argv[1])
    else:
        raise SystemExit("用法：prepare | delete <dataset_id>")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
