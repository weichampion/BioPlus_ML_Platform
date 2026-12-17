"""正式运行的存储服务（SPEC §17.7 C-35 / C-36）：在 17 号机上保存代码快照、日志、指标和结果文件，只供平台后端调用。

训练出的模型另存到 RUNS/trained/<名称>/v<版本>/（C-37），和运行的结果文件是硬链接，不多占空间；Pod 里只读挂载在 /data/trained。
目录：RUNS/<run-id>/{code.tar, manifest.json, job/}；只有 job/ 会挂进训练 Pod，快照本身用户代码碰不到。
本地上传的代码包先解到 RUNS/<up-id>/src，提交后同样冻结成快照；带 Dockerfile 的交给 BuildKit 构建成镜像（BUILDKIT_HOST，可不配）。
开发环境的家目录只读挂载。训练 Pod 写出来的内容不可信：不跟随符号链接，只读取 job/ 以内的文件。
"""
import hashlib, hmac, json, math, os, re, shlex, shutil, stat, subprocess, sys, tarfile, threading, time, urllib.error, urllib.request, zipfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlsplit

HOMES, RUNS = os.environ.get("HOMES", "/homes"), os.environ.get("RUNS", "/runs")
TOKEN = os.environ["RUNSTORE_TOKEN"]
MAX_CODE, MAX_SITE, MIN_FREE = 2 * 2**30, 4 * 2**30, 20 * 2**30
SKIP = {"__pycache__", "node_modules", "runs", "outputs", "checkpoints", "wandb", "mlruns"}   # 训练产物和缓存，不属于代码
ID, MODELS = re.compile(r"(ws|run|up)-[0-9a-f]{8}"), "/data/models"
PKG_SKIP = {"__pycache__", "node_modules", "__MACOSX"}        # 打包时特意放进去的 outputs / checkpoints 要保留
MAX_FILES, PKG_KEEP_S, BUILD_S = 20000, 24 * 3600, 3600
BUILDCTL, REGISTRY = os.environ.get("BUILDCTL", "/opt/notebook/buildctl"), os.environ.get("REGISTRY", "192.168.1.17:30500")
PIP_INDEX = os.environ.get("PIP_INDEX_URL", "https://pypi.tuna.tsinghua.edu.cn/simple")
MODEL_NAME = re.compile(r"\w[\w.-]{0,59}")
WEIGHTS = re.compile(r"\.(pt|pth|ckpt|safetensors|onnx|bin|pkl|pickle|joblib|h5|keras|pdparams|gguf|npz|cbm|ubj|model)$", re.I)
NOT_MODEL = re.compile(r"(^|/)(optimizer|scheduler|scaler|training_args|rng_state)[^/]*$", re.I)   # 断点里的辅助文件
lock, builds, build_slot = threading.Lock(), {}, threading.Semaphore(1)   # builds：run → 正在执行的 buildctl（排队时为 None）


class Bad(Exception):
    def __init__(self, msg, code=422): super().__init__(msg); self.code = code


def ident(v, kind):
    if not ID.fullmatch(v or "") or not v.startswith(kind): raise Bad("编号不合法", 404)
    return v


def inside(path, root):
    """解析符号链接后仍在 root 内"""
    real, root = os.path.realpath(path), os.path.realpath(root)
    return real == root or real.startswith(root + os.sep)


def scan(src, skip=SKIP):
    """要提交的文件 [(相对路径, 大小)]、跳过的目录、跳过的链接"""
    files, dirs_out, links_out, total = [], [], [], 0
    for base, dirs, names in os.walk(src):
        rel = os.path.relpath(base, src); rel = "" if rel == "." else rel + "/"
        for d in sorted(dirs):
            if os.path.islink(f"{base}/{d}"): names.append(d)
            elif d in skip or d.startswith("."): dirs_out.append(rel + d)
        dirs[:] = sorted(d for d in dirs if not os.path.islink(f"{base}/{d}") and d not in skip and not d.startswith("."))
        for n in sorted(names):
            p = f"{base}/{n}"
            if os.path.islink(p):
                to = os.readlink(p)
                if not (os.path.normpath(to).startswith(MODELS + "/") or (not os.path.isabs(to) and inside(p, src))):
                    links_out.append(rel + n); continue
                files.append((rel + n, 0)); continue
            if not os.path.isfile(p): continue
            files.append((rel + n, os.path.getsize(p))); total += files[-1][1]
            if len(files) > MAX_FILES: raise Bad("文件超过 2 万个，请只提交代码所在的目录")
    return files, dirs_out, links_out, total


def source(ws, rel):
    home = f"{HOMES}/{ident(ws, 'ws')}"
    src = os.path.join(home, rel.strip("/"))
    if not inside(src, home) or not os.path.isdir(src): raise Bad("找不到这个目录", 404)
    return home, os.path.realpath(src)


def read_yaml(src, name):
    import yaml
    try:
        with open(f"{src}/{name}", encoding="utf-8") as f: c = yaml.safe_load(f.read(65536)) or {}
        if not isinstance(c, dict): raise ValueError("内容应为 键: 值")
        return c
    except FileNotFoundError: return {}
    except Exception as e: raise Bad(f"{name} 写得不对：{str(e)[:200]}") from e


def number(v, div=1):
    """K8s 写法的数量：'500m'、'4Gi'、8 → 向上取整；div = 结果的单位（字节）"""
    m = re.fullmatch(r"([\d.]+)(m|[KMGT]i?)?", str(v).strip())
    if not m: raise Bad(f"ptp.yaml 写得不对：看不懂数量 {v}")
    x = float(m[1]) * {"m": 1e-3, **{k + i: b ** n for n, k in enumerate("KMGT", 1) for i, b in (("i", 1024), ("", 1000))}}.get(m[2], 1)
    return math.ceil(x / div)


def config(src):
    """biopulse.yaml：command / smoke / gpumem_gb / cpu / memory_gb / max_hours / build / dataset，都可省略；也认识 ptp.yaml 的写法"""
    p, out = read_yaml(src, "ptp.yaml"), {}
    if p:
        ep, r = p.get("entrypoint"), p.get("resources") or {}
        if ep: out["command"] = ep if isinstance(ep, str) else shlex.join(map(str, ep))
        if "cpu" in r: out["cpu"] = min(8, max(1, number(r["cpu"])))
        if "memory" in r: out["memory_gb"] = min(16, max(2, number(r["memory"], 2**30)))
        if "gpu" in r: out["gpumem_gb"] = min(12, max(1, number(r.get("gpumem", "8Gi"), 2**30))) if number(r["gpu"]) else 0
        if p.get("build"): out["build"] = p["build"]
    c = read_yaml(src, "biopulse.yaml")
    ds = {"dataset": str(c["dataset"])} if c.get("dataset") else {}           # 数据集名称，或 名称:v3（C-39）
    return {**out, **{k: c[k] for k in ("command", "smoke", "gpumem_gb", "cpu", "memory_gb", "max_hours", "build") if c.get(k) is not None}, **ds, **usage(c)}


def usage(c):
    """model：训练完存哪个模型（路径，或 {name, path}）；infer：之后用模型推理的命令；serve：部署成在线接口时的启动命令（或 {command, port, health}）"""
    m = c.get("model"); m = {"path": m} if isinstance(m, str) else m or {}
    if not isinstance(m, dict): raise Bad("biopulse.yaml 写得不对：model 应为路径，或 name / path")
    out = {k: str(m[k]) for k in ("name", "path") if m.get(k)}
    s = c.get("serve"); s = {"command": s} if isinstance(s, str) else s or {}
    if not isinstance(s, dict) or (s and not s.get("command")): raise Bad("biopulse.yaml 写得不对：serve 应为启动命令，或 command / port / health")
    if s:
        try: s = {"command": str(s["command"]), **({"port": int(s["port"])} if s.get("port") else {}), **({"health": str(s["health"] or "")} if "health" in s else {})}
        except (TypeError, ValueError): raise Bad("biopulse.yaml 写得不对：serve.port 应为端口号") from None
    return {**({"model": out} if out else {}), **({"infer": str(c["infer"])} if c.get("infer") else {}), **({"serve": s} if s else {})}


def preview(ws, rel):
    _, src = source(ws, rel)
    files, dirs, links, total = scan(src)
    entry = [f for f, _ in files if "/" not in f and f.endswith((".py", ".ipynb", ".sh", ".java", ".jar"))]
    return {"files": len(files), "bytes": total, "max_bytes": MAX_CODE, "skipped": dirs[:50], "skipped_links": links[:50],
            "entries": entry[:50], "requirements": any(f == "requirements.txt" for f, _ in files), "config": {k: v for k, v in config(src).items() if k != "build"}}


# ------------------------------------------------------------------ 本地上传的代码包（C-36）
def clean_name(n):
    parts = [x for x in n.replace("\\", "/").split("/") if x not in ("", ".")]
    if ".." in parts or n.startswith(("/", "\\")) or "\0" in n or (parts and re.match(r"^[A-Za-z]:", parts[0])): raise Bad(f"压缩包里有不安全的路径：{n[:100]}")
    return "/".join(parts)


def unzip(path, dst):
    with zipfile.ZipFile(path) as z:
        items, total = z.infolist(), 0
        if len(items) > 2 * MAX_FILES: raise Bad("压缩包里的文件太多，请只打包代码")
        for i in items:
            name = i.filename
            if not i.flag_bits & 0x800:                        # Windows 打的包，中文名多为 GBK
                raw = name.encode("cp437", "replace")
                for enc in ("utf-8", "gbk"):
                    try: name = raw.decode(enc); break
                    except UnicodeDecodeError: pass
            rel, mode = clean_name(name), i.external_attr >> 16
            if not rel or i.is_dir() or stat.S_ISLNK(mode): continue
            if i.flag_bits & 1: raise Bad("压缩包有密码，请去掉密码重新打包")
            os.makedirs(os.path.dirname(f"{dst}/{rel}"), exist_ok=True)
            with z.open(i) as r, open(f"{dst}/{rel}", "wb") as w:
                head = b""
                while b := r.read(2**20):                      # 按实际解出的大小计，不信压缩包自己写的
                    head = head or b[:2]; total += len(b)
                    if total > MAX_CODE: raise Bad("解压后超过 2 GB；大数据请放到 /data/models 之类的共享目录")
                    w.write(b)
            os.chmod(f"{dst}/{rel}", 0o755 if mode & 0o111 or head == b"#!" else 0o644)


def untar(path, dst):
    total = n = 0
    with tarfile.open(path, "r:*") as t:
        for m in t:
            n += 1; total += m.size if m.isreg() else 0
            if n > 2 * MAX_FILES: raise Bad("压缩包里的文件太多，请只打包代码")
            if total > MAX_CODE: raise Bad("解压后超过 2 GB；大数据请放到 /data/models 之类的共享目录")
            m.name = clean_name(m.name)
            if not m.name or not (m.isreg() or m.isdir() or m.issym() or m.islnk()): continue
            try: t.extract(m, dst, filter="data")
            except tarfile.FilterError as e: raise Bad(f"压缩包里有不安全的文件：{m.name[:100]}") from e
            except KeyError as e: raise Bad(f"压缩包不完整：{m.name[:100]}") from e


def plan(src):
    """这个包怎么在 Pod 里跑：dockerfile | compose（按配置合成 Dockerfile）| direct（直接用平台镜像）；跑不了就说明原因"""
    c, tops = config(src), os.listdir(src)
    b = c.get("build") or {}
    if not isinstance(b, dict): raise Bad("build 写得不对：内容应为 键: 值")
    df = b.get("dockerfile") or ("Dockerfile" if "Dockerfile" in tops else None)
    entry = [f for f in tops if f.endswith((".py", ".ipynb", ".sh", ".java", ".jar"))]
    d = {"mode": "direct", "dockerfile": None, "reason": None, "kind": "java" if "pom.xml" in tops or (entry and all(f.endswith((".java", ".jar")) for f in entry)) else "python"}
    if df:
        d.update(mode="dockerfile", dockerfile=str(df))
        if not inside(f"{src}/{df}", src) or not os.path.isfile(f"{src}/{df}"): d["reason"] = f"包里没有 {df}"
    elif any(b.get(k) for k in ("base_image", "pip", "requirements", "apt", "env")):
        d["mode"] = "compose"; compose(b, "x")                 # 先检查写法
    elif not entry and not c.get("command"):
        compose_yml = any(re.fullmatch(r"(docker-)?compose\.ya?ml", f) for f in tops)
        d["reason"] = ("不支持 docker-compose，请改成一个 Dockerfile" if compose_yml else
                       "最外层没有 Dockerfile，也没有可以启动的代码文件（.py / .ipynb / .sh / .jar），请检查打包的目录，或在 biopulse.yaml 里写 command")
    if d["mode"] != "direct" and not d["reason"] and not can_build(): d["reason"] = "这个包需要先构建镜像，但平台的镜像构建服务还没有启用"
    return d


def compose(b, base):
    """按 build 配置合成 Dockerfile：依赖在前、代码在后，改代码不用重装依赖"""
    items = lambda k: [str(x).strip() for x in (b.get(k) if isinstance(b.get(k), list) else str(b.get(k) or "").split()) if str(x).strip()]
    base, apt, env, req = str(b.get("base_image") or base), items("apt"), b.get("env") or {}, b.get("requirements")
    if not re.fullmatch(r"[A-Za-z0-9][\w.:/@-]*", base): raise Bad("build.base_image 不是合法的镜像地址")
    if not isinstance(env, dict) or any(not re.fullmatch(r"[A-Za-z_]\w*", str(k)) or "\n" in str(v) for k, v in env.items()): raise Bad("build.env 写得不对：应为 名称: 值")
    if any(not re.fullmatch(r"[\w.+:=~-]+", x) for x in apt): raise Bad("build.apt 写得不对：应为系统包名列表")
    if any("\n" in x for x in items("pip")) or (req and ("\n" in str(req) or not clean_name(str(req)))): raise Bad("build.pip / build.requirements 写得不对")
    pip = f"PIP_USER=0 PIP_INDEX_URL={PIP_INDEX} pip install --no-cache-dir --disable-pip-version-check"
    out = [f"FROM {base}", "USER root", "WORKDIR /app"]
    if apt: out.append(f"RUN apt-get update && apt-get install -y --no-install-recommends {' '.join(apt)} && rm -rf /var/lib/apt/lists/*")
    if items("pip"): out.append(f"RUN {pip} {shlex.join(items('pip'))}")
    if req: out += [f"COPY {json.dumps([str(req), '/tmp/requirements.txt'])}", f"RUN {pip} -r /tmp/requirements.txt"]
    out += ["COPY . /app", *(f"ENV {k}={json.dumps(str(v), ensure_ascii=False).replace('$', chr(92) + '$')}" for k, v in env.items())]
    return "\n".join(out) + "\n"


def receive(name, f, raw=False):
    """接收并解开上传的压缩包；raw = 推理的输入文件，原样保存。24 小时内没有提交就清掉"""
    for x in os.listdir(RUNS):
        if x.startswith("up-") and time.time() - os.lstat(f"{RUNS}/{x}").st_mtime > PKG_KEEP_S: shutil.rmtree(f"{RUNS}/{x}", ignore_errors=True)
    if shutil.disk_usage(RUNS).free < MIN_FREE: raise Bad("服务器磁盘剩余不足 20 GB，请先删除不用的运行", 409)
    up = f"up-{os.urandom(4).hex()}"; d = f"{RUNS}/{up}"; os.makedirs(f"{d}/x")
    try:
        with open(f"{d}/archive", "wb") as w:
            while f.left and (b := f.read(2**20)): w.write(b)
        if f.left: raise Bad("上传中断，请重试")
        if raw:
            base = clean_name(name).split("/")[-1] or "input"
            os.mkdir(f"{d}/input"); os.rename(f"{d}/archive", f"{d}/input/{base}"); shutil.rmtree(f"{d}/x")
            return {"package_id": up, "name": base, "bytes": os.path.getsize(f"{d}/input/{base}")}
        try:
            if zipfile.is_zipfile(f"{d}/archive"): unzip(f"{d}/archive", f"{d}/x")
            elif tarfile.is_tarfile(f"{d}/archive"): untar(f"{d}/archive", f"{d}/x")
            else: raise Bad("只支持 .zip、.tar.gz、.tar 格式的代码包")
        except (zipfile.BadZipFile, tarfile.TarError, EOFError, NotImplementedError, RuntimeError, UnicodeError, FileExistsError, NotADirectoryError, IsADirectoryError, OSError) as e:
            if isinstance(e, OSError) and e.errno == 28: raise
            raise Bad(f"压缩包解不开，请重新打包（{type(e).__name__}）") from e
        os.remove(f"{d}/archive"); root = f"{d}/x"             # 多套了一层目录时去掉
        while len(tops := [x for x in os.listdir(root) if x not in ("__MACOSX", ".DS_Store")]) == 1 and os.path.isdir(f"{root}/{tops[0]}") and not os.path.islink(f"{root}/{tops[0]}"): root += "/" + tops[0]
        os.rename(root, f"{d}/src"); shutil.rmtree(f"{d}/x", ignore_errors=True)
        with open(f"{d}/name", "w") as w: w.write(name)
        return {"package_id": up, "name": name, **package(up)}
    except BaseException:
        shutil.rmtree(d, ignore_errors=True); raise


def pkg_source(up):
    src = f"{RUNS}/{ident(up, 'up')}/src"
    if not os.path.isdir(src): raise Bad("上传的代码包已过期，请重新上传", 404)
    return src


def package(up):
    src = pkg_source(up); files, dirs, links, total = scan(src, PKG_SKIP)
    if not files: raise Bad("压缩包里没有文件")
    return {"files": len(files), "bytes": total, "max_bytes": MAX_CODE, "skipped": dirs[:50], "skipped_links": links[:50],
            "entries": sorted(f for f, _ in files if "/" not in f and f.endswith((".py", ".ipynb", ".sh", ".java", ".jar")))[:50],
            "requirements": os.path.isfile(f"{src}/requirements.txt"), "config": {k: v for k, v in config(src).items() if k != "build"}, "deploy": plan(src)}


# ------------------------------------------------------------------ 构建镜像（C-36）
def can_build():
    h = os.environ.get("BUILDKIT_HOST", "")
    return bool(h) and os.path.exists(h.removeprefix("unix://")) and os.path.exists(BUILDCTL)


def note(run, text):
    with open(f"{RUNS}/{run}/job/log.txt", "a", encoding="utf-8") as f: f.write(f"【平台】{time.strftime('%H:%M:%S')} {text}\n")


def build_info(run):
    try:
        with open(f"{RUNS}/{run}/build.json") as f: b = json.load(f)
    except FileNotFoundError: return None
    if b["state"] == "building":
        with lock:
            if run not in builds: start_build(run)             # 服务重启过：接着构建，缓存还在
    return b


def start_build(run):
    """调用方持有 lock"""
    builds[run] = None; threading.Thread(target=build, args=(run,), daemon=True).start()


def set_build(run, **kw):
    d = f"{RUNS}/{run}"
    if not os.path.isdir(d): return
    if kw.get("ptp_workdir"): os.makedirs(f"{d}/job/work/outputs", exist_ok=True)   # 会挂成 /work；等 kubelet 建就成 root 的了
    with open(f"{d}/build.json.tmp", "w") as f: json.dump(kw, f, ensure_ascii=False)
    os.replace(f"{d}/build.json.tmp", f"{d}/build.json")


def build(run):
    d = f"{RUNS}/{run}"
    try:
        with build_slot:
            if run in builds: set_build(run, state="done", **do_build(run, d))
    except Bad as e:
        if run in builds: note(run, str(e)); set_build(run, state="failed", reason=str(e))
    except Exception as e:
        print(f"ERROR build {run}: {e!r}", flush=True)
        if run in builds: set_build(run, state="failed", reason=f"构建镜像时出错：{type(e).__name__}")
    finally:
        shutil.rmtree(f"{d}/ctx", ignore_errors=True); shutil.rmtree(f"{d}/df", ignore_errors=True)
        with lock: builds.pop(run, None)


def do_build(run, d):
    with open(f"{d}/manifest.json") as f: spec = json.load(f)["build"]
    for x in ("ctx", "df"): shutil.rmtree(f"{d}/{x}", ignore_errors=True); os.makedirs(f"{d}/{x}")
    with tarfile.open(f"{d}/code.tar") as t: t.extractall(f"{d}/ctx", filter="tar")
    dfdir, name = f"{d}/ctx", spec.get("dockerfile")
    if spec["mode"] == "compose":
        dfdir, name = f"{d}/df", "Dockerfile"
        with open(f"{dfdir}/Dockerfile", "w") as f: f.write(spec["text"])
    image = f"{REGISTRY}/user-code/{run}"; note(run, "开始构建镜像" + ("" if spec["mode"] == "dockerfile" else "，合成的 Dockerfile：\n" + spec["text"]))
    cmd = [BUILDCTL, "build", "--progress=plain", "--frontend=dockerfile.v0", f"--local=context={d}/ctx", f"--local=dockerfile={dfdir}",
           f"--opt=filename={name}", f"--output=type=image,name={image}:1,push=true", f"--metadata-file={d}/df/meta.json"]
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)
    with lock:
        if run in builds: builds[run] = p
        else: p.terminate()                                    # 刚要开始就被停止
    late = threading.Timer(BUILD_S, p.terminate); late.start(); t0, last, size = time.time(), "", 0
    try:
        with open(f"{d}/job/log.txt", "ab") as log:
            for line in p.stdout:
                text = line.decode(errors="replace").split("\r")[-1].rstrip()
                if re.search(r"^(error|ERROR): ", text): last = text
                if not text or re.match(r"#\d+ (sha256:|extracting sha256|transferring |resolve |DONE |\.\.\.)", text) or size > 5 * 2**20: continue
                size += len(text); log.write(text.encode() + b"\n"); log.flush()
        code = p.wait()
    finally: late.cancel()
    if code:
        if time.time() - t0 >= BUILD_S: raise Bad(f"构建镜像超过 {BUILD_S // 60} 分钟，已停止")
        if m := re.search(r'process "(.*)" did not complete successfully: exit code: (\d+)', last): raise Bad(f"构建镜像失败：{m[1].removeprefix('/bin/sh -c ')[:200]} 退出码 {m[2]}，详见日志")
        raise Bad(f"构建镜像失败：{re.sub(r'^(error: |ERROR: |failed to solve: )+', '', last)[:300] or f'退出码 {code}'}")
    with open(f"{d}/df/meta.json") as f: digest = json.load(f)["containerimage.digest"]
    out = image_config(f"user-code/{run}", digest); note(run, f"镜像构建完成，用时 {time.time() - t0:.0f} 秒")
    return {"image": f"{image}@{digest}", **out}


def registry(method, path, accept="*/*"):
    req = urllib.request.Request(f"http://{REGISTRY}/v2/{path}", method=method, headers={"Accept": accept})
    with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(req, timeout=20) as r: return r.read(16 * 2**20)


def image_config(repo, digest):
    """镜像自己的工作目录和启动命令；工作目录会换成可写的结果目录，所以不能是系统目录"""
    kinds = "application/vnd.oci.image.index.v1+json, application/vnd.docker.distribution.manifest.list.v2+json, application/vnd.oci.image.manifest.v1+json, application/vnd.docker.distribution.manifest.v2+json"
    m = json.loads(registry("GET", f"{repo}/manifests/{digest}", kinds))
    if "manifests" in m:
        one = next((x for x in m["manifests"] if x.get("platform", {}).get("architecture") == "amd64"), None)
        if not one: raise Bad("镜像没有 linux/amd64 版本，不能在这里运行")
        m = json.loads(registry("GET", f"{repo}/manifests/{one['digest']}", kinds))
    c = json.loads(registry("GET", f"{repo}/blobs/{m['config']['digest']}")).get("config") or {}
    wd = os.path.normpath(c.get("WorkingDir") or "/")
    if re.fullmatch(r"//?|/(usr|opt|var|home|data|root|srv|mnt|run)|/usr/(local|bin|lib|sbin|share)|/(proc|sys|dev|etc|bin|sbin|lib|lib64|boot|tmp|job|opt/notebook|data/models|data/trained)(/.*)?", wd):
        raise Bad(f"Dockerfile 里请用 WORKDIR 指定一个单独的代码目录，例如 /app（现在是 {wd}）")
    env = dict(x.split("=", 1) for x in c.get("Env") or [] if "=" in x)
    return {"workdir": wd, "cmd": [*(c.get("Entrypoint") or []), *(c.get("Cmd") or [])], "ptp_workdir": env.get("PTP_WORKDIR") == "/work" and wd != "/work"}


def cancel_build(run):
    with lock: p = builds.pop(run, None)
    if p: p.terminate()
    if os.path.isfile(f"{RUNS}/{run}/build.json"): set_build(run, state="failed", reason="已停止")


def remove(run, keep_image):
    with lock: p = builds.pop(run, None)
    if p: p.terminate()
    b = load_json(f"{RUNS}/{run}/build.json")
    if b.get("image") and not keep_image:
        repo, digest = b["image"].removeprefix(f"{REGISTRY}/").split("@")
        try: registry("DELETE", f"{repo}/manifests/{digest}")
        except (urllib.error.URLError, OSError) as e: print(f"WARN image of {run} not deleted: {e!r}", flush=True)
    shutil.rmtree(f"{RUNS}/{run}", ignore_errors=True)


def load_json(p):
    try:
        with open(p) as f: return json.load(f)
    except FileNotFoundError: return {}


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
            done = load_json(f"{old}/build.json")
            if done.get("state") == "done": set_build(run, **done)   # 镜像已经有了，不重新构建
            if os.path.isdir(f"{old}/job/site"): shutil.copytree(f"{old}/job/site", f"{d}/job/site", symlinks=True)
        else:
            if up := body.get("package"): home, src = None, pkg_source(up)
            else: home, src = source(body.get("ws"), body.get("dir") or "")
            files, dirs, links, total = scan(src, PKG_SKIP if up else SKIP)
            if not files: raise Bad("这个目录里没有可以提交的文件")
            if total > MAX_CODE: raise Bad(f"这个目录有 {total / 2**30:.1f} GB，超过 2 GB 上限；大数据请放到 /data/models 之类的共享目录")
            h = hashlib.sha256()
            with tarfile.open(f"{d}/code.tar", "w") as t:
                for rel, _ in files: t.add(f"{src}/{rel}", rel, recursive=False)
            m = {"files": len(files), "bytes": total, "skipped": dirs[:50], "skipped_links": links[:50]}
            if up:
                with open(f"{RUNS}/{up}/name") as f: m["package_name"] = f.read()
            c = config(src); m.update({k: c[k] for k in ("infer", "serve") if c.get(k)})
            if home: copy_site(home, f"{d}/job/site")
            if up and (how := plan(src))["reason"]: raise Bad(how["reason"])
            if up and how["mode"] != "direct":
                m["build"] = {"mode": how["mode"], "dockerfile": how["dockerfile"]}
                if how["mode"] == "compose": m["build"]["text"] = compose(config(src)["build"], body.get("base") or "")
        built = m.get("build"); root = f"{d}/ctx" if built else f"{d}/job/work"   # 要构建的：job/work 留空，由 Pod 用镜像里的工作目录填充
        with tarfile.open(f"{d}/code.tar") as t: t.extractall(root, filter="tar")
        base = {}
        if not body.get("from"):
            for rel, _ in files:                               # 按快照内容（而不是原目录）算指纹
                p = f"{root}/{rel}"
                h.update(rel.encode() + b"\0")
                if os.path.islink(p): h.update(os.readlink(p).encode()); continue
                with open(p, "rb") as f: h.update(hashlib.file_digest(f, "sha256").digest())
                if rel.endswith(".py") and not built:                        # 语法错误当场报，不用等到排上显存
                    try:
                        with open(p, "rb") as f: compile(f.read(), rel, "exec", dont_inherit=True)
                    except (SyntaxError, ValueError) as e: raise Bad(f"代码有语法错误：{rel} 第 {getattr(e, 'lineno', None) or '?'} 行，{getattr(e, 'msg', e)}") from e
            m["sha256"] = h.hexdigest()
        for b, _, names in os.walk(f"{d}/job/work"):
            for n in names:
                s = os.lstat(f"{b}/{n}"); base[os.path.relpath(f"{b}/{n}", f"{d}/job/work")] = [s.st_size, s.st_mtime_ns]
        m["base"] = base
        inp = f"{RUNS}/{ident(body['input'], 'up')}/input" if body.get("input") else f"{RUNS}/{body['from']}/job/input" if body.get("from") else ""
        if body.get("input") and not os.path.isdir(inp): raise Bad("上传的输入文件已过期，请重新上传", 404)
        m.pop("input", None)
        if inp and os.path.isdir(inp) and not os.path.islink(inp):   # 只放一个文件；重新运行时沿用
            os.mkdir(f"{d}/job/input")
            for n in os.listdir(inp)[:1]:
                if os.path.isfile(f"{inp}/{n}") and not os.path.islink(f"{inp}/{n}"): shutil.copyfile(f"{inp}/{n}", f"{d}/job/input/{n}"); m["input"] = n
        with open(f"{d}/manifest.json", "w") as f: json.dump(m, f)
        shutil.rmtree(f"{d}/ctx", ignore_errors=True)
        if built and not os.path.exists(f"{d}/build.json"): set_build(run, state="building"); start_build(run)
    except BaseException:
        shutil.rmtree(d, ignore_errors=True); raise
    return {k: v for k, v in m.items() if k != "base"}


def safe_open(run, rel):
    root = f"{RUNS}/{run}/job"; p = os.path.realpath(f"{root}/{rel}")
    if not inside(p, root) or not os.path.isfile(p): raise Bad("文件不存在", 404)
    return os.fdopen(os.open(p, os.O_RDONLY | os.O_NOFOLLOW), "rb")


def load(run, rel, default, limit=2**20):
    try:
        with safe_open(run, rel) as f: return json.loads(f.read(limit))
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
    with open(f"{d}/manifest.json") as f: m = json.load(f)
    base = load(run, "base.json", None, 32 * 2**20) if m.get("build") else m["base"]   # 构建的镜像：Pod 启动时记下初始文件
    if not isinstance(base, dict): base = {}
    out, work = [], f"{d}/job/work"
    for b, dirs, names in os.walk(work):
        dirs[:] = sorted(x for x in dirs if x not in ("__pycache__", ".ipynb_checkpoints"))
        for n in sorted(names):
            try: s = os.lstat(f"{b}/{n}")
            except OSError: continue
            rel = os.path.relpath(f"{b}/{n}", work)
            if not os.path.islink(f"{b}/{n}") and base.get(rel) != [s.st_size, s.st_mtime_ns]:
                out.append({"path": rel, "size": s.st_size, "mtime": s.st_mtime})
    return {"status": load(run, "status.json", {}), "metrics": points[-5000:], "files": out[:500], "files_total": len(out), "build": build_info(run), "model_path": find_model(out)}


# ------------------------------------------------------------------ 训练产出的模型（C-37）
def part(path):
    """模型目录里不要带上训练断点"""
    return not any(x.startswith("checkpoint-") for x in path.split("/"))


def find_model(files):
    """结果里最像最终模型的那个：最佳 > 最终 > 最新；有单独目录就连同配置、词表一起要整个目录"""
    w = [f for f in files if WEIGHTS.search(f["path"]) and not NOT_MODEL.search(f["path"]) and f["size"]]
    if not w: return None
    top = max(w, key=lambda f: (part(f["path"]), "best" in f["path"].lower(), "final" in f["path"].lower(), f["mtime"]))["path"]
    return os.path.dirname(top) or top


def model_dir(name, version):
    if not MODEL_NAME.fullmatch(name or "") or not re.fullmatch(r"\d{1,6}", str(version)): raise Bad("模型名称只能用文字、数字、点、横线和下划线")
    return f"{RUNS}/trained/{name}/v{version}"


def save_model(body):
    run = ident(body.get("run"), "run"); dst = model_dir(body.get("name"), body.get("version")); work = f"{RUNS}/{run}/job/work"
    rel = clean_name(body["path"]) if body.get("path") else detail(run)["model_path"]
    if not rel: raise Bad("结果文件里没有找到模型（.pt、.safetensors、.onnx、.pkl 等），可以手动指定路径" if not body.get("path") else "请指定模型文件或它所在的目录")
    src = f"{work}/{rel}"
    if not inside(src, work) or not os.path.exists(src): raise Bad(f"结果里没有 {rel}")
    src = os.path.realpath(src); files = []
    if os.path.isfile(src): files = [(src, os.path.basename(src))]
    else:
        for b, dirs, names in os.walk(src):
            dirs[:] = sorted(x for x in dirs if part(x) and x != "__pycache__")
            files += [(f"{b}/{n}", os.path.relpath(f"{b}/{n}", src)) for n in sorted(names) if os.path.isfile(f"{b}/{n}") and not os.path.islink(f"{b}/{n}")]
    if not files: raise Bad(f"{rel} 里没有文件")
    if len(files) > 2000: raise Bad(f"{rel} 里有 {len(files)} 个文件，请指定模型所在的目录")
    if os.path.exists(dst): raise Bad("这个版本已经存在", 409)
    tmp = f"{dst}.tmp"; shutil.rmtree(tmp, ignore_errors=True); h, total = hashlib.sha256(), 0
    try:
        for p, r in files:
            os.makedirs(os.path.dirname(f"{tmp}/{r}"), exist_ok=True); os.link(p, f"{tmp}/{r}"); total += os.path.getsize(p)
            with open(p, "rb") as f: h.update(r.encode() + b"\0" + hashlib.file_digest(f, "sha256").digest())
        os.rename(tmp, dst)
    except BaseException: shutil.rmtree(tmp, ignore_errors=True); raise
    weights = [r for _, r in files if WEIGHTS.search(r)]
    return {"source_path": rel, "files": len(files), "bytes": total, "sha256": h.hexdigest(), "main_file": weights[0] if len(weights) == 1 else None}


def delete_model(name, version):
    d = model_dir(name, version); shutil.rmtree(d, ignore_errors=True)
    try: os.rmdir(os.path.dirname(d))
    except OSError: pass


class Body:
    """请求体，最多读 n 字节"""
    def __init__(self, f, n): self.f, self.left = f, n
    def read(self, k): b = self.f.read(min(k, self.left)); self.left = self.left - len(b) if b else self.left; return b


class H(BaseHTTPRequestHandler):
    protocol_version, timeout = "HTTP/1.1", 120

    def reply(self, obj, code=200):
        b = json.dumps(obj, ensure_ascii=False).encode()
        self.send_response(code); self.send_header("Content-Type", "application/json"); self.send_header("Content-Length", str(len(b)))
        self.end_headers(); self.wfile.write(b)

    def route(self):
        u = urlsplit(self.path); q = {k: v[0] for k, v in parse_qs(u.query).items()}
        if u.path == "/health": return self.reply({"status": "ok"})
        n = int(self.headers.get("Content-Length") or 0)
        big = u.path in ("/packages", "/inputs"); raw = b"" if big else self.rfile.read(min(n, 65536))
        if big: self.close_connection = True                   # 出错时不再读剩下的内容
        if not hmac.compare_digest((self.headers.get("Authorization") or "").encode(), f"Bearer {TOKEN}".encode()): return self.reply({"message": "unauthorized"}, 401)
        try:
            if u.path == "/preview": return self.reply(preview(q.get("ws"), q.get("dir", "")))
            if big and self.command == "POST":
                if n > MAX_CODE: raise Bad("代码包超过 2 GB 上限；大数据请放到 /data/models 之类的共享目录")
                f = Body(self.rfile, n)
                try: return self.reply(receive(q.get("name", "")[:200], f, raw=u.path == "/inputs"), 201)
                finally:
                    while f.left and f.read(2**20): pass       # 读完再断开，对方才收得到错误原因
            if u.path == "/runs" and self.command == "POST":
                with lock: return self.reply(create(json.loads(raw)), 201)
            if u.path == "/models":
                if self.command == "POST": return self.reply(save_model(json.loads(raw)), 201)
                if self.command == "DELETE": delete_model(q.get("name"), q.get("version")); return self.reply({})
                return self.send_model(model_dir(q.get("name"), q.get("version")))
            _, root, run, *rest = [*u.path.split("/"), "", ""]
            if root != "runs": raise Bad("not found", 404)
            ident(run, "run")
            if self.command == "DELETE":
                remove(run, bool(q.get("keep_image"))); return self.reply({})
            if rest[0] == "cancel-build" and self.command == "POST": cancel_build(run); return self.reply({})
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

    def send_model(self, d):
        """一个文件就直接给，多个打成 tar 边打边传"""
        if not os.path.isdir(d): raise Bad("模型文件已删除", 404)
        files = [f"{b}/{n}" for b, _, names in os.walk(d) for n in names]
        if len(files) == 1: return self.send_open(open(files[0], "rb"))
        self.send_response(200); self.send_header("Content-Type", "application/x-tar"); self.send_header("Connection", "close"); self.end_headers()
        self.close_connection = True
        with tarfile.open(fileobj=self.wfile, mode="w|") as t: t.add(d, f"{os.path.basename(os.path.dirname(d))}-{os.path.basename(d)}")

    def send_file(self, run, q):
        self.send_open(open(f"{RUNS}/{run}/code.tar", "rb") if q.get("code") else safe_open(run, "work/" + q.get("path", "")))

    def send_open(self, f):
        with f:
            self.send_response(200); self.send_header("Content-Type", "application/octet-stream")
            self.send_header("Content-Length", str(os.fstat(f.fileno()).st_size)); self.end_headers()
            left = os.fstat(f.fileno()).st_size
            while left > 0 and (b := f.read(min(left, 2**20))): self.wfile.write(b); left -= len(b)
            if left: self.close_connection = True

    do_GET = do_POST = do_DELETE = route
    def log_message(self, *a): pass


if __name__ == "__main__":
    os.umask(0o022); os.makedirs(f"{RUNS}/trained", exist_ok=True); sys.stdout.reconfigure(line_buffering=True)
    ThreadingHTTPServer(("0.0.0.0", int(os.environ.get("PORT", "8010"))), H).serve_forever()
