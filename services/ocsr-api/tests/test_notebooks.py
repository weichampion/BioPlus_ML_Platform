"""代码执行页面的后端转发（C-34）：只放行文件 / 会话 / 内核接口，Pod 令牌只在后端使用。"""
from __future__ import annotations

import json
import threading

import httpx
import pytest
from starlette.websockets import WebSocketDisconnect
from test_workspaces import env  # noqa: F401
from websockets.sync.server import serve


@pytest.fixture
def lab(env):  # noqa: F811
    api, cl, admin, img = env
    wid = api.client.post("/v1/workspaces", headers=admin,
                          json={"name": "a", "image_id": img["python"]}).json()["workspace_id"]
    key = next(e["value"] for e in cl.leases[0]["pod_template"]["spec"]["containers"][0]["env"]
               if e["name"] == "NB_TOKEN")
    return api, wid, key, api.state.workspace_runtime


def test_http_forwards_only_allowed_paths_with_pod_token(lab):
    api, wid, key, rt = lab
    seen = []

    def pod(req):
        seen.append(req)
        if req.url.path.endswith("/gone"):
            return httpx.Response(404, json={"message": "No such file"})
        if req.url.path.endswith("/denied"):
            return httpx.Response(401, json={"message": "nope"})
        return httpx.Response(200, json={"ok": True})
    rt.lab_transport = httpx.MockTransport(pod)
    base, bob = f"/v1/workspaces/{wid}/jupyter", api.token(sub="bob", roles=["ml-engineer"])
    r = api.client.put(f"{base}/contents/示例/a 1.ipynb?content=1", headers=bob, json={"x": 1})
    assert r.json() == {"ok": True}
    assert str(seen[0].url).startswith(f"http://{wid}.bp-dev.svc.cluster.local:8889/api/contents/")
    assert seen[0].url.path == "/api/contents/示例/a 1.ipynb" and seen[0].url.query == b"content=1"
    assert seen[0].headers["authorization"] == f"token {key}" and json.loads(seen[0].content) == {"x": 1}
    for bad in ("terminals", "contents/%2e%2e/terminals", "shutdown", "config/x"):
        assert api.client.post(f"{base}/{bad}", headers=bob).status_code == 404
    assert len(seen) == 1
    gone = api.client.get(f"{base}/contents/gone", headers=bob)
    assert gone.status_code == 404 and gone.json()["details"]["reason"] == "No such file"
    assert api.client.get(f"{base}/contents/denied", headers=bob).status_code == 503      # 不能让前端误判登录失效
    assert api.client.get(f"{base}/contents", headers=api.token(roles=["viewer"])).status_code == 403
    assert api.client.get(f"{base}/contents").status_code == 401


def _first(ws_cm, hello):
    with ws_cm as s:
        s.send_text(json.dumps(hello))
        return s.receive_text()


def test_kernel_channel_needs_login_then_relays(lab):
    api, wid, key, rt = lab
    seen = {}

    def kernel(conn):
        seen.update(path=conn.request.path, auth=conn.request.headers["Authorization"])
        for m in conn:
            conn.send(f"echo {m}")

    with serve(kernel, "127.0.0.1", 0) as srv:
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        rt.lab_url = lambda _: f"http://127.0.0.1:{srv.socket.getsockname()[1]}"
        url = f"/v1/workspaces/{wid}/kernels/k-1/channels?session_id=s-1"

        def tok(role):
            return api.token(roles=[role])["Authorization"].split()[1]
        for hello, code in (({"token": "bad"}, 4401), ({}, 4401), ({"token": tok("viewer")}, 4403)):
            with pytest.raises(WebSocketDisconnect) as e:
                _first(api.client.websocket_connect(url), hello)
            assert e.value.code == code
        assert not seen                                                  # 没通过验证时不连内核
        with api.client.websocket_connect(url) as s:
            s.send_text(json.dumps({"token": tok("ml-engineer")}))
            assert json.loads(s.receive_text()) == {"connected": True}
            s.send_text("hi")
            assert s.receive_text() == "echo hi"
        assert seen == {"path": "/api/kernels/k-1/channels?session_id=s-1", "auth": f"token {key}"}
        srv.shutdown()
    rt.lab_url = lambda _: "http://127.0.0.1:9"
    with pytest.raises(WebSocketDisconnect) as e:
        _first(api.client.websocket_connect(url), {"token": tok("ml-engineer")})
    assert e.value.code == 4503
