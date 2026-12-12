"""测试用的最小 gpu-arbiter：可编程的租约状态机（只实现 BioPulse 用到的接口）。"""
from __future__ import annotations

import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


class FakeArbiter:
    def __init__(self) -> None:
        self.leases: dict[str, dict] = {}
        self.calls: list[tuple[str, str]] = []
        self.on_poll = lambda lease: None          # GET /v1/leases/{id} 时可推进状态
        self.on_list = lambda: None                # GET /v1/leases 时可推进状态
        self.heartbeat_state = "ok"
        self.logs: dict[str, str] = {}
        self._n = 0
        fake = self

        class H(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def _send(self, code, obj):
                b = json.dumps(obj).encode()
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(b)))
                self.end_headers()
                self.wfile.write(b)

            def do_POST(self):
                fake.calls.append(("POST", self.path))
                body = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)) or b"{}")
                if self.path == "/v1/leases":
                    return self._send(200, fake.create(body))
                lid = self.path.split("/")[3]
                if lid not in fake.leases:
                    return self._send(404, {"detail": "lease not found"})
                return self._send(200, {"state": fake.heartbeat_state})

            def do_GET(self):
                fake.calls.append(("GET", self.path))
                path = self.path.split("?")[0]
                if path == "/v1/leases":
                    fake.on_list()
                    return self._send(200, {"items": list(fake.leases.values())})
                parts = path.split("/")
                lid = parts[3]
                if lid not in fake.leases:
                    return self._send(404, {"detail": "lease not found"})
                if path.endswith("/logs"):
                    return self._send(200, {"lease_id": lid, "log": fake.logs.get(lid, ""), "exit_code": 0})
                fake.on_poll(fake.leases[lid])
                return self._send(200, fake.leases[lid])

            def do_DELETE(self):
                fake.calls.append(("DELETE", self.path))
                lid = self.path.split("/")[3]
                fake.leases[lid].update(state="ENDED", end_reason="released")
                return self._send(200, fake.leases[lid])

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), H)
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def create(self, body: dict, state: str = "QUEUED") -> dict:
        self._n += 1
        lid = f"ls-{self._n}"
        self.leases[lid] = {"lease_id": lid, "holder": body.get("holder"), "state": state, "attempt": 1,
                            "created_at": time.time() + self._n, "body": body, "end_reason": None}
        return self.leases[lid]

    def close(self) -> None:
        self.server.shutdown()
