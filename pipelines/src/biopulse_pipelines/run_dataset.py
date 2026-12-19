"""代码运行用的数据集（C-39）：Airflow `prepare_run_dataset` 在 17 号机的数据处理 Pod 里执行本文件。

只用标准库（有 PIL 就顺带校验图片），DAG 以 `python3 -c <源码> prepare` 运行，镜像里不必装平台代码。

    prepare  读环境变量 RD_CONF（JSON），产出 RD_ROOT/<dataset_id>/ 与 manifest.json
    delete   删除 RD_ROOT/<dataset_id>（参数为 dataset_id）

RD_CONF：
    dataset_id     rds-xxxx
    files          上传来源：[{"path": 相对路径, "size": 字节数, "urls": [分片的预签名 GET 地址，按顺序]}]
    source_path    服务器来源：RD_MODELS 下的相对路径（目录或单个文件）
    hf             HuggingFace 来源：{"repo": "组织/名称", "revision": "main", "include": [目录 / 文件 / 通配符…]}
                   从 HF_ENDPOINT（默认 https://hf-mirror.com）下载，HF_TOKEN 可选（需要授权的数据集）
    options        dedupe（默认 true）、val_ratio（0~0.5，默认 0）、to_jsonl（parquet 转 jsonl，默认 false）、seed
    manifest_put   处理结果回传的预签名 PUT 地址（Content-Type: application/json）

处理规则：
- 压缩包（zip / tar / tar.gz / tgz）先解开，路径不得越出目录；
- jsonl：逐行解析，丢掉空行和解析失败的行；csv / tsv：保留表头，按行处理；txt：按行处理；
- 去重：同一数据集里内容完全相同的行 / 图片只留第一份（jsonl 按键排序后的内容比较）；
- 图片：校验能否打开，同名的 .txt / .json 标注跟着图片走；
- parquet：默认原样保留（统计行数）；to_jsonl 时转成 jsonl 再按上面的规则清洗，含二进制列（图片、音频）的保持 parquet；
- 其他文件原样复制；
- val_ratio > 0 时按内容哈希稳定切分，输出 train/ 与 val/ 两个目录，结构与原来一致。
"""

from __future__ import annotations

import contextlib
import csv
import fnmatch
import hashlib
import io
import json
import os
import re
import shutil
import sys
import tarfile
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(os.environ.get("RD_ROOT", "/data/datasets"))
MODELS = Path(os.environ.get("RD_MODELS", "/data/models"))
TEXT = {".jsonl", ".txt", ".csv", ".tsv"}
IMAGES = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".gif"}
ARCHIVES = (".zip", ".tar", ".tar.gz", ".tgz")
SIDECAR = {".txt", ".json"}
MAX_LISTED = 2000
ID = re.compile(r"^rds-[a-z0-9]{6,40}$")
HF_REPO = re.compile(r"^[A-Za-z0-9][\w.-]*(/[A-Za-z0-9][\w.-]*)?$")
HF_CHUNK = 16 * 2**20                                    # 大文件按 16 MB 分段并行下载（镜像单连接只有几百 KB/s）
HF_WORKERS = int(os.environ.get("HF_WORKERS", "8"))
UA = "biopulse-run-dataset/1.0"

try:                                                     # 可选：校验图片
    from PIL import Image
except ImportError:                                      # pragma: no cover
    Image = None
try:                                                     # 可选：parquet 行数、转 jsonl
    import pyarrow as pa
    import pyarrow.parquet as pq
except ImportError:                                      # pragma: no cover
    pa = pq = None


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


def unpack(target: Path, label: str) -> None:
    if is_archive(target.name):
        log(f"解压 {label}")
        extract(target, target.parent / strip_archive(target.name))
        target.unlink()


# —— HuggingFace ——
class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):         # 自己处理跳转：令牌只发给 HF_ENDPOINT，不发给 CDN
        return None


_opener = urllib.request.build_opener(_NoRedirect)


def hf_open(url: str, headers: dict | None = None, timeout: int = 60):
    """GET，遇到 429 / 5xx / 网络错误退避重试；返回 (响应, 最终地址)"""
    host = urllib.parse.urlsplit(os.environ.get("HF_ENDPOINT", "https://hf-mirror.com")).netloc
    for attempt in range(8):
        cur = url
        try:
            for _ in range(6):                           # 跟随跳转
                h = {"User-Agent": UA, **(headers or {})}    # 镜像的 Cloudflare 拒绝 Python 默认 UA（error 1010）
                if os.environ.get("HF_TOKEN") and urllib.parse.urlsplit(cur).netloc == host:
                    h["Authorization"] = f"Bearer {os.environ['HF_TOKEN']}"
                if urllib.parse.urlsplit(cur).scheme not in ("http", "https"):
                    raise SystemExit(f"不支持的地址：{cur.split('?')[0]}")
                try:
                    return _opener.open(urllib.request.Request(cur, headers=h), timeout=timeout), cur  # noqa: S310
                except urllib.error.HTTPError as e:
                    if e.code in (301, 302, 303, 307, 308) and e.headers.get("Location"):
                        cur = urllib.parse.urljoin(cur, e.headers["Location"])
                        continue
                    if e.code == 403 and urllib.parse.urlsplit(cur).netloc != host:
                        raise ConnectionError("CDN 下载地址过期") from e   # 由调用方重新向镜像要地址
                    raise
            raise SystemExit(f"跳转次数太多：{url}")
        except urllib.error.HTTPError as e:
            if e.code in (401, 403) and urllib.parse.urlsplit(cur).netloc == host:
                raise SystemExit("这个数据集需要授权：先在 HuggingFace 网页上同意使用条款，"
                                 "再让管理员把访问令牌存到 bp-data 命名空间的 hf-token Secret") from e
            if e.code == 404:
                raise SystemExit(f"HuggingFace 上找不到：{url.split('?')[0]}") from e
            if e.code not in (403, 408, 429) and e.code < 500 or attempt == 7:
                raise SystemExit(f"下载失败（HTTP {e.code}）：{url.split('?')[0]}") from e
            wait, why = int(e.headers.get("Retry-After") or 0) or min(60, 2 ** attempt), f"HTTP {e.code}"
        except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
            if attempt == 7:
                raise SystemExit(f"连不上 HuggingFace（{e}）：检查 17 号机能否访问 "
                                 f"{os.environ.get('HF_ENDPOINT', 'https://hf-mirror.com')}") from e
            wait, why = min(60, 2 ** attempt), str(e)[:80]
        log(f"稍后重试（{why}，{wait} 秒后）：{url.split('?')[0]}")
        time.sleep(wait)
    raise AssertionError("unreachable")


def hf_wanted(path: str, include: list[str]) -> bool:
    if any(x.startswith(".") for x in path.split("/")):
        return False                                     # .gitattributes 之类
    if not include:
        return True
    for pat in include:
        pat = pat.strip().strip("/")
        if any(c in pat for c in "*?["):
            if fnmatch.fnmatchcase(path, pat):
                return True
        elif path == pat or path.startswith(pat + "/"):  # 不带通配符：目录或文件
            return True
    return False


def hf_list(endpoint: str, repo: str, rev: str) -> list[dict]:
    url = f"{endpoint}/api/datasets/{repo}/tree/{urllib.parse.quote(rev, safe='')}?recursive=true"
    items: list[dict] = []
    while url:
        r, _ = hf_open(url)
        with r:
            items += json.loads(r.read())
            m = re.search(r'<([^>]+)>;\s*rel="next"', r.headers.get("Link") or "")
        url = m[1] if m else ""
        if url.startswith("https://huggingface.co/") and not endpoint.startswith("https://huggingface.co"):
            url = endpoint + url[len("https://huggingface.co"):]
    return [i for i in items if i.get("type") == "file"]


def hf_fetch(spec: dict, raw: Path) -> None:
    endpoint = os.environ.get("HF_ENDPOINT", "https://hf-mirror.com").rstrip("/")
    repo, rev = spec["repo"], spec.get("revision") or "main"
    if not HF_REPO.match(repo):
        raise SystemExit(f"数据集名称不对：{repo}（应为 组织/名称）")
    log(f"从 {endpoint} 获取 {repo}@{rev} 的文件列表")
    files = [f for f in hf_list(endpoint, repo, rev) if hf_wanted(f["path"], spec.get("include") or [])]
    if not files:
        raise SystemExit(f"{repo}@{rev} 里没有符合条件的文件" + (f"（筛选：{', '.join(spec['include'])}）"
                                                                if spec.get("include") else ""))
    total = sum(f["size"] for f in files)
    free = shutil.disk_usage(ROOT).free
    if total * 2.1 > free:                               # 下载一份 + 处理结果一份
        raise SystemExit(f"数据盘空间不够：数据集 {total / 2**30:,.1f} GB，处理时约需 {total * 2.1 / 2**30:,.1f} GB，"
                         f"剩余 {free / 2**30:,.1f} GB；可以只选部分文件")
    log(f"共 {len(files)} 个文件，{total / 2**20:,.1f} MB，{HF_WORKERS} 路并行下载")
    base = f"{endpoint}/datasets/{repo}/resolve/{urllib.parse.quote(rev, safe='')}/"
    tasks: list[tuple[dict, Path, int, int]] = []
    for f in files:
        target = raw / safe_rel(f["path"])
        target.parent.mkdir(parents=True, exist_ok=True)
        with open(target, "wb") as out:
            out.truncate(f["size"])
        tasks += [(f, target, a, min(a + HF_CHUNK, f["size"])) for a in range(0, max(f["size"], 1), HF_CHUNK)]
    lock, state = threading.Lock(), {"got": 0, "last": time.time(), "t0": time.time()}
    cdn: dict[str, str] = {}                             # 文件 → 跳转后的下载地址（同一个文件只问镜像一次）

    def one(task: tuple[dict, Path, int, int]) -> None:
        f, target, a, b = task
        if not f["size"]:
            return
        for attempt in range(5):
            url = cdn.get(f["path"]) or base + urllib.parse.quote(f["path"])
            done = 0
            try:
                r, final = hf_open(url, {"Range": f"bytes={a}-{b - 1}"}, timeout=120)
                with r, open(target, "r+b") as out:
                    if r.status != 206 and not (a == 0 and b == f["size"]):
                        raise SystemExit(f"下载地址不支持分段：{f['path']}")
                    cdn[f["path"]] = final
                    out.seek(a)
                    while chunk := r.read(1 << 20):
                        out.write(chunk)
                        done += len(chunk)
                        with lock:
                            state["got"] += len(chunk)
                            if time.time() - state["last"] > 30:
                                speed = state["got"] / max(1.0, time.time() - state["t0"])
                                left = (total - state["got"]) / max(speed, 1) / 60
                                log(f"下载 {state['got'] / 2**20:,.0f} / {total / 2**20:,.0f} MB，"
                                    f"{speed / 2**20:.1f} MB/s，还要约 {left:,.0f} 分钟")
                                state["last"] = time.time()
                if done != b - a:
                    raise ConnectionError(f"{f['path']} 只收到 {done} / {b - a} 字节")
                return
            except (ConnectionError, TimeoutError, urllib.error.URLError, OSError) as e:
                with lock:
                    state["got"] -= done
                cdn.pop(f["path"], None)                 # 地址可能过期了，下次重新问镜像
                if attempt == 4:
                    raise SystemExit(f"下载 {f['path']} 失败：{e}") from e
                time.sleep(2 ** attempt)

    with ThreadPoolExecutor(HF_WORKERS) as pool:
        list(pool.map(one, tasks))
    for f in files:
        target = raw / f["path"]
        want = (f.get("lfs") or {}).get("oid")
        if want:
            h = hashlib.sha256()
            with open(target, "rb") as fh:
                while chunk := fh.read(1 << 24):
                    h.update(chunk)
            if h.hexdigest() != want:
                raise SystemExit(f"{f['path']} 校验失败（sha256 不一致），请重新处理")
        unpack(target, f["path"])
    log(f"下载完成：{len(files)} 个文件，{total / 2**20:,.1f} MB，用时 {time.time() - state['t0']:,.0f} 秒")


def fetch(conf: dict, raw: Path) -> Path:
    """把输入准备好，返回要处理的根目录"""
    if conf.get("hf"):
        raw.mkdir(parents=True, exist_ok=True)
        hf_fetch(conf["hf"], raw)
        return raw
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
        unpack(target, f["path"])
    log(f"下载完成：{len(conf['files'])} 个文件，{total / 2**20:,.1f} MB")
    return raw


class Prep:
    def __init__(self, src: Path, out: Path, options: dict) -> None:
        self.src, self.out = src, out
        self.dedupe = options.get("dedupe", True)
        self.val = min(0.5, max(0.0, float(options.get("val_ratio") or 0)))
        self.seed = str(options.get("seed", 0))
        self.to_jsonl = bool(options.get("to_jsonl"))
        self.seen: set[int] = set()
        self.files: list[dict] = []
        self.samples: list[dict] = []
        self.s = {"files_in": 0, "rows_in": 0, "rows_out": 0, "train_rows": 0, "val_rows": 0, "empty": 0,
                  "invalid": 0, "duplicates": 0, "images": 0, "images_invalid": 0, "images_dup": 0,
                  "other_files": 0, "parquet_rows": 0, "converted": 0, "bytes_out": 0, "formats": {}}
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
        for part in (("train", "val", "") if self.val else ("",)):   # 不切分的文件（图片以外的其他文件）在根目录
            p = self.out / part / rel if part else self.out / rel
            if p.exists():
                size = p.stat().st_size
                self.s["bytes_out"] += size
                if len(self.files) < MAX_LISTED:
                    self.files.append({"path": str(p.relative_to(self.out)), "bytes": size,
                                       **({"rows": rows[part or "all"]} if isinstance(rows, dict) else {})})

    # —— 各类文件 ——
    def text(self, path: Path, rel: Path, source=None) -> None:
        """source：现成的 jsonl 行（parquet 转换来的），否则读 path"""
        ext = rel.suffix.lower()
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

        with contextlib.ExitStack() as stack:
            f = source if source is not None else stack.enter_context(
                open(path, encoding="utf-8", errors="replace", newline=""))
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

    def parquet(self, path: Path, rel: Path) -> None:
        if pq is None:
            return self.other(path, rel)
        pf = pq.ParquetFile(path)
        if self.to_jsonl and not _binary(pf.schema_arrow):
            self.s["converted"] += 1
            return self.text(path, rel.with_suffix(".jsonl"), parquet_lines(pf))
        if self.to_jsonl:
            log(f"{rel} 含二进制列（图片 / 音频），保持 parquet")
        shutil.copyfile(path, self.dest("", rel))
        rows = pf.metadata.num_rows
        self.s["parquet_rows"] += rows
        self.s["other_files"] += 1
        self.s["formats"][".parquet"] = self.s["formats"].get(".parquet", 0) + 1
        self.record(rel, {"all": rows})
        return None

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
            elif ext == ".parquet":
                self.parquet(p, rel)
            else:
                self.other(p, rel)
        if self.s["images"]:
            self.files.append({"path": "（图片）", "count": self.s["images"] - self.s["images_invalid"]
                               - self.s["images_dup"]})
        self.tick()


def _binary(t) -> bool:
    """parquet 里有没有二进制列（HF 的图片、音频列是 {bytes, path}）"""
    if isinstance(t, pa.Schema):
        return any(_binary(f.type) for f in t)
    if pa.types.is_binary(t) or pa.types.is_large_binary(t) or pa.types.is_fixed_size_binary(t):
        return True
    if pa.types.is_struct(t):
        return any(_binary(t.field(i).type) for i in range(t.num_fields))
    if pa.types.is_list(t) or pa.types.is_large_list(t) or pa.types.is_fixed_size_list(t):
        return _binary(t.value_type)
    if pa.types.is_map(t):
        return _binary(t.key_type) or _binary(t.item_type)
    return False


def parquet_lines(pf):
    for batch in pf.iter_batches(batch_size=4096):
        for rec in batch.to_pylist():
            yield json.dumps(rec, ensure_ascii=False, default=str)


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
        raise SystemExit("处理后没有剩下任何数据：检查文件格式"
                         "（支持 jsonl / csv / tsv / txt / parquet / 图片 / 压缩包）")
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
        f"其他文件 {s['other_files']:,}（parquet {s['parquet_rows']:,} 行）；"
        f"共 {s['bytes_out'] / 2**20:,.1f} MB，用时 {manifest['seconds']} 秒")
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
