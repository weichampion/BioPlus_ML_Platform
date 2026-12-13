"""正式运行的存储服务（SPEC §17.7 C-35）：在 17 号机上保存代码快照、日志、指标和结果文件，只供平台后端调用。

目录：RUNS/<run-id>/{code.tar, manifest.json, job/}；只有 job/ 会挂进训练 Pod，快照本身用户代码碰不到。
开发环境的家目录只读挂载。训练 Pod 写出来的内容不可信：不跟随符号链接，只读取 job/ 以内的文件。
"""
import hashlib, hmac, json, os, re, shutil, sys, tarfile, threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlsplit

HOMES, RUNS = os.environ.get("HOMES", "/homes"), os.environ.get("RUNS", "/runs")
TOKEN = os.environ["RUNSTORE_TOKEN"]
MAX_CODE, MAX_SITE, MIN_FREE = 2 * 2**30, 4 * 2**30, 20 * 2**30
SKIP = {"__pycache__", "node_modules", "runs", "outputs", "checkpoints", "wandb", "mlruns"}   # 训练产物和缓存，不属于代码
ID, MODELS = re.compile(r"(ws|run)-[0-9a-f]{8}"), "/data/models"
lock = threading.Lock()


class Bad(Exception):
    def __init__(self, msg, code=422): super().__init__(msg); self.code = code


def ident(v, kind):
    if not ID.fullmatch(v or "") or not v.startswith(kind): raise Bad("编号不合法", 404)
    return v


def inside(path, root):
    """解析符号链接后仍在 root 内"""
    real, root = os.path.realpath(path), os.path.realpath(root)
    return real == root or real.startswith(root + os.sep)


def scan(src):
    """要提交的文件 [(相对路径, 大小)]、跳过的目录、跳过的链接"""
    files, dirs_out, links_out, total = [], [], [], 0
    for base, dirs, names in os.walk(src):
        rel = os.path.relpath(base, src); rel = "" if rel == "." else rel + "/"
        for d in sorted(dirs):
            if os.path.islink(f"{base}/{d}"): names.append(d)
            elif d in SKIP or d.startswith("."): dirs_out.append(rel + d)
        dirs[:] = sorted(d for d in dirs if not os.path.islink(f"{base}/{d}") and d not in SKIP and not d.startswith("."))
        for n in sorted(names):
            p = f"{base}/{n}"
            if os.path.islink(p):
                to = os.readlink(p)
                if not (os.path.normpath(to).startswith(MODELS + "/") or (not os.path.isabs(to) and inside(p, src))):
                    links_out.append(rel + n); continue
                files.append((rel + n, 0)); continue
            if not os.path.isfile(p): continue
            files.append((rel + n, os.path.getsize(p))); total += files[-1][1]
            if len(files) > 20000: raise Bad("文件超过 2 万个，请只提交代码所在的目录")
    return files, dirs_out, links_out, total


def source(ws, rel):
    home = f"{HOMES}/{ident(ws, 'ws')}"
    src = os.path.join(home, rel.strip("/"))
    if not inside(src, home) or not os.path.isdir(src): raise Bad("找不到这个目录", 404)
    return home, os.path.realpath(src)


def config(src):
    """代码目录里的 biopulse.yaml：command / smoke / gpumem_gb / cpu / memory_gb / max_hours，都可省略"""
    import yaml
    try:
        with open(f"{src}/biopulse.yaml", encoding="utf-8") as f: c = yaml.safe_load(f.read(65536)) or {}
        if not isinstance(c, dict): raise ValueError("内容应为 键: 值")
    except FileNotFoundError: return {}
    except Exception as e: raise Bad(f"biopulse.yaml 写得不对：{str(e)[:200]}") from e
    return {k: c[k] for k in ("command", "smoke", "gpumem_gb", "cpu", "memory_gb", "max_hours") if c.get(k) is not None}


def preview(ws, rel):
    _, src = source(ws, rel)
    files, dirs, links, total = scan(src)
    entry = [f for f, _ in files if "/" not in f and f.endswith((".py", ".ipynb", ".sh", ".java", ".jar"))]
    return {"files": len(files), "bytes": total, "max_bytes": MAX_CODE, "skipped": dirs[:50], "skipped_links": links[:50],
            "entries": entry[:50], "requirements": any(f == "requirements.txt" for f, _ in files), "config": config(src)}


def copy_site(home, dst):
    """把开发环境里 pip 装的包一起冻结，保证“环境里能跑，正式运行也能跑”"""
    n = 0
    for part in ("lib", "bin"):
        root = f"{home}/.local/{part}"
        if not os.path.isdir(root) or os.path.islink(root): continue
        for base, _, names in os.walk(root):
            n += sum(os.lstat(f"{base}/{x}").st_size for x in names)
            if n > MAX_SITE: raise Bad("pip 安装的包超过 4 GB，请清理后再提交")
        shutil.copytree(root, f"{dst}/{part}", symlinks=True, ignore=shutil.ignore_patterns("__pycache__"))


def create(body):
    run = ident(body.get("run"), "run"); d = f"{RUNS}/{run}"
    if os.path.exists(d): raise Bad("这个运行已经存在", 409)
    if shutil.disk_usage(RUNS).free < MIN_FREE: raise Bad("服务器磁盘剩余不足 20 GB，请先删除不用的运行", 409)
    try:
        os.makedirs(f"{d}/job/work")
        if body.get("from"):                                   # 用完全相同的代码和依赖重新运行
            old = f"{RUNS}/{ident(body['from'], 'run')}"
            if not os.path.isfile(f"{old}/code.tar"): raise Bad("原来的代码快照已删除", 404)
            os.link(f"{old}/code.tar", f"{d}/code.tar")
            with open(f"{old}/manifest.json") as f: m = json.load(f)
            if os.path.isdir(f"{old}/job/site"): shutil.copytree(f"{old}/job/site", f"{d}/job/site", symlinks=True)
        else:
            home, src = source(body.get("ws"), body.get("dir") or "")
            files, dirs, links, total = scan(src)
            if not files: raise Bad("这个目录里没有可以提交的文件")
            if total > MAX_CODE: raise Bad(f"这个目录有 {total / 2**30:.1f} GB，超过 2 GB 上限；大数据请放到 /data/models 之类的共享目录")
            h = hashlib.sha256()
            with tarfile.open(f"{d}/code.tar", "w") as t:
                for rel, _ in files: t.add(f"{src}/{rel}", rel, recursive=False)
            m = {"files": len(files), "bytes": total, "skipped": dirs[:50], "skipped_links": links[:50]}
            copy_site(home, f"{d}/job/site")
        with tarfile.open(f"{d}/code.tar") as t: t.extractall(f"{d}/job/work", filter="tar")
        base = {}
        if not body.get("from"):
            for rel, _ in files:                               # 按快照内容（而不是原目录）算指纹
                p = f"{d}/job/work/{rel}"
                h.update(rel.encode() + b"\0")
                if os.path.islink(p): h.update(os.readlink(p).encode()); continue
                with open(p, "rb") as f: h.update(hashlib.file_digest(f, "sha256").digest())
                if rel.endswith(".py"):                        # 语法错误当场报，不用等到排上显存
                    try:
                        with open(p, "rb") as f: compile(f.read(), rel, "exec", dont_inherit=True)
                    except (SyntaxError, ValueError) as e: raise Bad(f"代码有语法错误：{rel} 第 {getattr(e, 'lineno', None) or '?'} 行，{getattr(e, 'msg', e)}") from e
            m["sha256"] = h.hexdigest()
        for b, _, names in os.walk(f"{d}/job/work"):
            for n in names:
                s = os.lstat(f"{b}/{n}"); base[os.path.relpath(f"{b}/{n}", f"{d}/job/work")] = [s.st_size, s.st_mtime_ns]
        m["base"] = base
        with open(f"{d}/manifest.json", "w") as f: json.dump(m, f)
    except BaseException:
        shutil.rmtree(d, ignore_errors=True); raise
    return {k: v for k, v in m.items() if k != "base"}


def safe_open(run, rel):
    root = f"{RUNS}/{run}/job"; p = os.path.realpath(f"{root}/{rel}")
    if not inside(p, root) or not os.path.isfile(p): raise Bad("文件不存在", 404)
    return os.fdopen(os.open(p, os.O_RDONLY | os.O_NOFOLLOW), "rb")


def load(run, rel, default):
    try:
        with safe_open(run, rel) as f: return json.loads(f.read(2**20))
    except (Bad, OSError, ValueError): return default


def detail(run):
    d = f"{RUNS}/{run}"
    if not os.path.isfile(f"{d}/manifest.json"): raise Bad("运行的文件已删除", 404)
    points = []
    try:
        with safe_open(run, "metrics.jsonl") as f:
            for line in f.read(8 * 2**20).splitlines():
                try: points.append(json.loads(line))
                except ValueError: pass
    except Bad: pass
    with open(f"{d}/manifest.json") as f: base = json.load(f)["base"]
    out, work = [], f"{d}/job/work"
    for b, dirs, names in os.walk(work):
        dirs[:] = sorted(x for x in dirs if x not in ("__pycache__", ".ipynb_checkpoints"))
        for n in sorted(names):
            try: s = os.lstat(f"{b}/{n}")
            except OSError: continue
            rel = os.path.relpath(f"{b}/{n}", work)
            if not os.path.islink(f"{b}/{n}") and base.get(rel) != [s.st_size, s.st_mtime_ns]:
                out.append({"path": rel, "size": s.st_size, "mtime": s.st_mtime})
    return {"status": load(run, "status.json", {}), "metrics": points[-5000:], "files": out[:500], "files_total": len(out)}


class H(BaseHTTPRequestHandler):
    protocol_version, timeout = "HTTP/1.1", 120

    def reply(self, obj, code=200):
        b = json.dumps(obj, ensure_ascii=False).encode()
        self.send_response(code); self.send_header("Content-Type", "application/json"); self.send_header("Content-Length", str(len(b)))
        self.end_headers(); self.wfile.write(b)

    def route(self):
        u = urlsplit(self.path); q = {k: v[0] for k, v in parse_qs(u.query).items()}
        if u.path == "/health": return self.reply({"status": "ok"})
        n = int(self.headers.get("Content-Length") or 0); raw = self.rfile.read(min(n, 65536))
        if not hmac.compare_digest((self.headers.get("Authorization") or "").encode(), f"Bearer {TOKEN}".encode()): return self.reply({"message": "unauthorized"}, 401)
        try:
            if u.path == "/preview": return self.reply(preview(q.get("ws"), q.get("dir", "")))
            if u.path == "/runs" and self.command == "POST":
                with lock: return self.reply(create(json.loads(raw)), 201)
            _, root, run, *rest = [*u.path.split("/"), "", ""]
            if root != "runs": raise Bad("not found", 404)
            ident(run, "run")
            if self.command == "DELETE":
                shutil.rmtree(f"{RUNS}/{run}", ignore_errors=True); return self.reply({})
            if rest[0] == "log": return self.log_part(run, q)
            if rest[0] == "file": return self.send_file(run, q)
            return self.reply(detail(run))
        except Bad as e: return self.reply({"message": str(e)}, e.code)
        except (BrokenPipeError, ConnectionResetError): raise
        except Exception as e:
            print(f"ERROR {self.path.split('?')[0]}: {e!r}", flush=True); return self.reply({"message": f"存储服务出错：{type(e).__name__}"}, 500)

    def log_part(self, run, q):
        """从 offset 起返回一段；offset<0 = 只要最后这么多字节"""
        try: f = safe_open(run, "log.txt")
        except Bad: return self.reply({"text": "", "offset": 0})
        with f:
            size = os.fstat(f.fileno()).st_size; off = int(q.get("offset", 0))
            off = max(0, size + off) if off < 0 else min(off, size)
            f.seek(off); b = f.read(256 * 1024)
        end = b.rfind(b"\n") + 1                               # 只给完整的行，避免切断多字节字符
        return self.reply({"text": b[:end].decode(errors="replace"), "offset": off + end})

    def send_file(self, run, q):
        f = open(f"{RUNS}/{run}/code.tar", "rb") if q.get("code") else safe_open(run, "work/" + q.get("path", ""))
        with f:
            self.send_response(200); self.send_header("Content-Type", "application/octet-stream")
            self.send_header("Content-Length", str(os.fstat(f.fileno()).st_size)); self.end_headers()
            left = os.fstat(f.fileno()).st_size
            while left > 0 and (b := f.read(min(left, 2**20))): self.wfile.write(b); left -= len(b)
            if left: self.close_connection = True

    do_GET = do_POST = do_DELETE = route
    def log_message(self, *a): pass


if __name__ == "__main__":
    os.umask(0o022); sys.stdout.reconfigure(line_buffering=True)
    ThreadingHTTPServer(("0.0.0.0", int(os.environ.get("PORT", "8010"))), H).serve_forever()
