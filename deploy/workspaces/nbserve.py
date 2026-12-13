"""开发环境入口：启动 JupyterLab（:8889，令牌或密码登录），并在 :8000/health 向仲裁器自报“是否在用”。

在用 = 有内核在运行代码；或最近 IDLE_AFTER 秒内有页面操作 / 终端输出；或有后台进程（如终端里的训练）在消耗 CPU。
不在用一段时间后归还资源，/home/dev 下的文件保留。两种用法：
- 共用环境（notebook-n17）：仲裁器按 /health 的 active 回收；
- 平台分配的工作区（NB_EXIT_WHEN_IDLE=秒）：空闲这么久后自己正常退出，Job 随之完成。
"""
import datetime as dt, json, os, re, secrets, shutil, signal, subprocess, sys, threading, time, urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

PORT, IDLE_AFTER = int(os.environ.get("NB_PORT", "8889")), float(os.environ.get("NB_IDLE_AFTER", "1200"))
EXIT_IDLE = float(os.environ.get("NB_EXIT_WHEN_IDLE", "0"))
HOME = os.environ["HOME"]; LAB = shutil.which("jupyter-lab") or sys.exit("镜像里没有 jupyterlab")
access = os.environ.pop("NB_TOKEN", "")                    # 平台分配的访问令牌：平台“打开”时带上，不用密码
token = access or secrets.token_hex(24)                    # 没有分配时只供本进程读状态
pw = ""
if not access:
    with open("/etc/notebook/password-hash") as f: pw = f.read().strip()
ex, dst = f"{os.path.dirname(os.path.abspath(__file__))}/examples/{os.environ.get('NB_EXAMPLES', '')}", f"{HOME}/examples"
if os.environ.get("NB_EXAMPLES") and os.path.isdir(ex) and not os.path.exists(dst):   # 首次启动放入示例
    shutil.copytree(ex, dst, copy_function=shutil.copyfile)
conf = "/tmp/jupyter_server_config.json"
fd = os.open(conf, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
with os.fdopen(fd, "w") as f:
    json.dump({"ServerApp": {"ip": "0.0.0.0", "port": PORT, "port_retries": 0, "open_browser": False, "root_dir": HOME,
                             "allow_remote_access": True, "default_url": "/lab"},
               "IdentityProvider": {"token": token}, "PasswordIdentityProvider": {"hashed_password": pw, "allow_password_change": False},
               "LabApp": {"check_for_updates_class": "jupyterlab.NeverCheckForUpdate", "news_url": None}}, f)
jp = subprocess.Popen([LAB, f"--config={conf}"], cwd=HOME)
state = {"active": True, "why": "starting", "since": time.time(), "ready": False}


def api(path):
    q = urllib.request.Request(f"http://127.0.0.1:{PORT}{path}", headers={"Authorization": "token " + token})
    return json.load(urllib.request.build_opener(urllib.request.ProxyHandler({})).open(q, timeout=4))


def cpu_ticks():
    """除 Jupyter 服务和本进程外，所有进程累计的 CPU 时间"""
    out = {}
    for p in filter(str.isdigit, os.listdir("/proc")):
        if int(p) in (os.getpid(), jp.pid, 1): continue
        try:
            with open(f"/proc/{p}/stat") as f: v = f.read().rsplit(")", 1)[1].split()
            out[p] = int(v[11]) + int(v[12])
        except OSError: pass
    return out


def watch():
    last_seen, prev, t_prev = time.time(), cpu_ticks(), time.time()
    while True:
        time.sleep(5)
        try:
            st = api("/api/status"); state["ready"] = True
            ks = api("/api/kernels"); terms = api("/api/terminals")
        except Exception as e:
            state.update(ready=False, why=f"jupyter: {type(e).__name__}"); continue
        now, cur = time.time(), cpu_ticks()
        cores = sum(max(0, v - prev.get(p, v)) for p, v in cur.items()) / os.sysconf("SC_CLK_TCK") / max(1e-3, now - t_prev)
        prev, t_prev = cur, now
        for x in [*ks, *terms]:
            m = re.match(r"(.+?)(?:\.\d+)?Z?$", x.get("last_activity") or "")
            if m: last_seen = max(last_seen, min(now, dt.datetime.fromisoformat(m[1].replace("+00:00", "")).replace(tzinfo=dt.timezone.utc).timestamp()))
        busy = any(k.get("execution_state") == "busy" for k in ks)
        if busy or cores > 0.3: last_seen = now
        why = "code running" if busy else f"background process {cores:.1f} cores" if cores > 0.3 else f"last used {now - last_seen:.0f}s ago"
        if EXIT_IDLE and now - last_seen > EXIT_IDLE:
            print(f"空闲超过 {EXIT_IDLE:.0f}s，自动停止", flush=True); state["idle_exit"] = True; jp.terminate()
        state.update(active=now - last_seen < IDLE_AFTER, why=why, kernels=len(ks), terminals=len(terms))


class H(BaseHTTPRequestHandler):
    def do_GET(self):
        ok = state["ready"] and jp.poll() is None
        b = json.dumps({"status": "ready" if ok else "starting", **{k: state[k] for k in ("active", "why")},
                        "kernels": state.get("kernels", 0), "terminals": state.get("terminals", 0)}).encode()
        self.send_response(200 if ok else 503); self.send_header("Content-Type", "application/json"); self.end_headers(); self.wfile.write(b)
    def log_message(self, *a): pass


def stop(*_):
    jp.terminate()
signal.signal(signal.SIGTERM, stop)
threading.Thread(target=watch, daemon=True).start()
threading.Thread(target=ThreadingHTTPServer(("0.0.0.0", 8000), H).serve_forever, daemon=True).start()
code = jp.wait(); sys.exit(0 if state.get("idle_exit") else code)
