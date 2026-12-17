"""正式运行的 Pod 入口（SPEC §17.7 C-35）：装依赖 → 试跑 → 正式运行，日志 / 指标 / 状态写到 /job。

代码包自带镜像时（C-36）：镜像里可能没有 Python，由 /opt/notebook/py 里自带的解释器执行本文件；
先以 `runjob.py seed` 把镜像工作目录复制到 /job/work，再由主容器把它挂回原来的路径，程序写出的文件就留得下来。

指标：标准输出里形如 {'loss': 1.2, 'epoch': 0.5} 的字典或 JSON 自动记录（transformers 的 Trainer 默认就这样打印），
自己的代码 print(json.dumps({"step": 10, "loss": 1.2})) 即可。

在线接口（C-38，RUN_SERVICE=1）也用它启动：同一个 /job 会反复启动，依赖和工作目录沿用，日志每次从头记。
"""
import ast, json, math, os, re, shlex, shutil, signal, stat, subprocess, sys, time

JOB = os.environ.get("JOB_DIR", "/job"); WORK = f"{JOB}/work"; CWD = os.environ.get("RUN_WORKDIR") or WORK
CMD, SMOKE, LIMIT = os.environ.get("RUN_COMMAND", ""), os.environ.get("RUN_SMOKE", "").strip(), float(os.environ.get("RUN_MAX_SECONDS", "43200"))
MAX_LOG, MAX_POINTS = 20 * 2**20, 5000
SERVICE = bool(os.environ.get("RUN_SERVICE"))
log = open(f"{JOB}/log.txt", "wb" if SERVICE and (sys.argv[1:2] == ["seed"] or not os.environ.get("RUN_SEEDED")) else "ab", buffering=0)
st = {"phase": "preparing", "started_at": time.time(), **({"start": os.environ.get("RUN_START")} if SERVICE else {})}
proc, stopping, points, saved = None, False, 0, 0.0


def save(force=True, **kw):
    global saved
    st.update(kw)
    if not force and time.time() - saved < 1: return
    saved = time.time(); st["updated_at"] = saved
    with open(f"{JOB}/status.json.tmp", "w") as f: json.dump(st, f, ensure_ascii=False)
    os.replace(f"{JOB}/status.json.tmp", f"{JOB}/status.json")


ANSI, BAR = re.compile(r"\x1b(\[[0-9;?]*[A-Za-z]|\][^\x07]*\x07)"), re.compile(r"^.{0,60}?(\d+)%\|.*\| *[\d.]+[kMG]?/")


def write(text):
    clean = ANSI.sub("", text).rstrip()
    if (not clean and text.strip()) or ((m := BAR.match(clean)) and m[1] != "100"): return   # 光标移动、没走完的进度条
    text = clean
    if log.tell() < MAX_LOG: log.write(text.encode(errors="replace") + b"\n")
    elif not st.get("log_full"): st["log_full"] = True; log.write("【平台】日志超过 20 MB，后面的不再保存\n".encode())
    print(text, flush=True)


def say(text): write(f"【平台】{time.strftime('%H:%M:%S')} {text}")


def metric(line):
    """取出一行里的数值字典"""
    global points
    if "{" not in line or len(line) > 20000 or points >= MAX_POINTS: return
    for m in re.findall(r"\{[^{}]*\}", line):
        try: d = json.loads(m)
        except ValueError:
            try: d = ast.literal_eval(m)
            except (ValueError, SyntaxError, MemoryError, RecursionError): continue
        if not isinstance(d, dict): continue
        # 全是整数 / 开关的多半是打印出来的配置，不是指标；带 step / epoch 的除外
        if not {"step", "epoch"} & set(d) and not any(isinstance(v, float) for v in d.values()): continue
        d = {k: float(v) for k, v in d.items() if isinstance(k, str) and len(k) < 60 and isinstance(v, (int, float))
             and not isinstance(v, bool) and math.isfinite(v)}
        if not set(d) - {"step", "epoch"}: continue
        points += 1
        with open(f"{JOB}/metrics.jsonl", "a") as f: f.write(json.dumps({"t": round(time.time(), 1), **d}) + "\n")


def run(cmd, cwd, main=False, deadline=None):
    """返回 (退出码, 最后几行)。进度条（\\r 刷新）只留最新一行，不写进日志。"""
    global proc
    tail, buf, timed_out = [], b"", False
    sh = next((x for x in ("bash", "sh") if shutil.which(x)), None)
    try: argv = [sh, "-c", cmd] if sh else shlex.split(cmd)
    except ValueError as e: return 2, [f"命令写得不对：{e}"]
    try: proc = start(argv, cwd)
    except OSError as e: return 127, [f"命令无法启动：{e}"]
    if stopping: kill(signal.SIGTERM)
    os.set_blocking(proc.stdout.fileno(), False)
    import select
    killed_at = None
    while True:
        ready, _, _ = select.select([proc.stdout], [], [], 1)
        b = proc.stdout.read(65536) if ready else None
        if b == b"": break
        if not b and proc.poll() is not None: break            # 主进程已退出，不等它留下的后台进程
        buf += b or b""
        while (i := buf.find(b"\n")) >= 0:
            line, buf = buf[:i].decode(errors="replace"), buf[i + 1:]
            parts = line.rstrip("\r").split("\r")
            if main: [metric(x) for x in parts]
            write(parts[-1]); tail = [*tail[-14:], parts[-1]]
        if b"\r" in buf:
            *_, last = [x for x in buf.split(b"\r") if x.strip()] or [b""]
            if m := re.search(r"(\d+)/(\d+) \[[^<\]]*<?((?:\d+:)?\d+:\d+)?", last.decode(errors="replace")):
                eta = sum(int(x) * 60 ** i for i, x in enumerate(reversed(m[3].split(":")))) if m[3] else None
                st["progress"] = {"done": int(m[1]), "total": int(m[2]), "eta_s": eta, "t": time.time()}
            if len(buf) > 2**20: buf = buf[-65536:]
        save(force=False)
        if deadline and time.time() > deadline and not timed_out: timed_out, killed_at = True, time.time(); kill(signal.SIGTERM)
        if killed_at and time.time() - killed_at > 45: kill(signal.SIGKILL)
    if buf.strip(): write(buf.decode(errors="replace").split("\r")[-1])
    code = proc.wait(); kill(signal.SIGKILL); proc = None
    return (124 if timed_out else code), tail


def start(argv, cwd):
    return subprocess.Popen(argv, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, start_new_session=True)


def kill(sig):
    try: os.killpg(proc.pid, sig)
    except (ProcessLookupError, PermissionError, AttributeError): pass


def on_term(*_):
    global stopping
    stopping = True; kill(signal.SIGTERM)


def why(code, tail):
    text = "\n".join(tail)
    if code == 124: return f"超过最长运行时间（{LIMIT / 3600:g} 小时），已停止"
    if re.search(r"out of memory|OutOfMemoryError", text, re.I): return "显存不足：请减小批大小，或提交时多申请一些显存"
    if code in (-9, 137): return "内存不足，进程被系统结束：请提交时多申请一些内存"
    if m := re.search(r"No module named '([^']+)'", text): return f"缺少依赖包 {m[1]}：写进 requirements.txt（自带 Dockerfile 的写进 Dockerfile）"
    last = next((x.strip() for x in reversed(tail) if x.strip()), "")
    return f"退出码 {code}：{last[:300]}" if last else f"退出码 {code}"


def step(phase, title, cmd, cwd, **kw):
    if stopping: end("terminated", "已停止")
    save(phase=phase); st.pop("progress", None); say(f"{title}：{cmd}")
    code, tail = run(cmd, cwd, **kw)
    if stopping: end("terminated", "已停止")
    if code: end("failed", f"{title}失败。{why(code, tail)}", code)


def end(phase, reason="", code=0):
    st.pop("progress", None); say("运行成功" if phase == "succeeded" else reason)
    save(failed_at=st["phase"] if phase == "failed" else None, phase=phase, reason=reason, exit_code=code, finished_at=time.time())
    sys.exit(0)                                                # 结果以 status.json 为准；Job 正常完成，资源归还


def seed(src):
    """镜像工作目录 → /job/work；记下初始文件，之后新增或改过的就是结果"""
    base, bad = {}, []
    for b, dirs, names in os.walk(src, onerror=lambda e: bad.append(e.filename)):
        rel = os.path.relpath(b, src); to = WORK if rel == "." else f"{WORK}/{rel}"
        os.makedirs(to, exist_ok=True)
        for n in [*names, *(d for d in dirs if os.path.islink(f"{b}/{d}"))]:
            p, q = f"{b}/{n}", f"{to}/{n}"
            try:
                if os.path.islink(p): os.symlink(os.readlink(p), q)
                elif not stat.S_ISREG(os.lstat(p).st_mode): continue
                else: shutil.copy2(p, q); os.chmod(q, os.stat(q).st_mode | 0o600)
            except PermissionError: bad.append(p); continue
            s = os.lstat(q); base[os.path.relpath(q, WORK)] = [s.st_size, s.st_mtime_ns]
    if bad: say(f"镜像里有 {len(bad)} 个文件普通用户读不了，已跳过（例如 {bad[0]}）；需要的话请在 Dockerfile 里 chmod a+r")
    with open(f"{JOB}/base.json", "w") as f: json.dump(base, f)


signal.signal(signal.SIGTERM, on_term)
if sys.argv[1:2] == ["seed"]:
    save()
    try: os.path.exists(f"{JOB}/base.json") and SERVICE or seed(sys.argv[2])
    except OSError as e: end("failed", f"准备代码目录失败：{e}", 1)
    sys.exit(0)
if os.environ.get("RUN_SEEDED"):
    with open(f"{JOB}/status.json") as f: before = json.load(f)
    if before.get("phase") == "failed": sys.exit(0)
save()
if not os.environ.get("RUN_SEEDED") and os.path.exists(f"{WORK}/requirements.txt"):
    step("preparing", "安装依赖", "pip install --no-cache-dir --disable-pip-version-check -q -r requirements.txt", WORK)
if shutil.which("pip"):
    with open(f"{JOB}/packages.txt", "w") as f: subprocess.run(["pip", "freeze"], stdout=f, stderr=subprocess.DEVNULL)
if SMOKE:                                                      # 在副本里试跑，不把试跑的产物混进正式结果
    shutil.copytree(WORK, f"{JOB}/smoke", symlinks=True)
    try: step("smoke", "试跑", SMOKE, f"{JOB}/smoke", deadline=time.time() + min(LIMIT, 1800))
    finally: shutil.rmtree(f"{JOB}/smoke", ignore_errors=True)
    say("试跑通过")
save(main_started_at=time.time())
if SERVICE:
    step("running", "启动服务", CMD, CWD)
    end("failed", "服务进程自己退出了：启动命令要一直运行，不能执行完就结束", 1)
step("running", "正式运行", CMD, CWD, main=True, deadline=time.time() + LIMIT)
end("succeeded")
