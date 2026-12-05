from __future__ import annotations

import io
import os
import uuid
from pathlib import Path

import pytest
from biopulse_core.config import Settings
from fastapi.testclient import TestClient
from ocsr_api.app import create_app
from ocsr_api.auth import issue_dev_token
from ocsr_api.backend import MockBackend
from ocsr_api.state import build_state
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[3]
os.environ.setdefault("OCSR_CHEM_INLINE", "1")
SECRET = "s3cret-for-tests-only-0123456789abcdef"


def png(seed: int = 0, size=(400, 300)) -> bytes:
    img = Image.new("RGB", size, (255, 255, 255))
    d = ImageDraw.Draw(img)
    d.line((20 + seed, 20, 200, 150 + seed % 50), fill=(0, 0, 0), width=3)
    d.ellipse((220, 60, 320 - seed % 30, 160), outline=(0, 0, 0), width=2)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def settings_for(tmp: Path) -> Settings:
    return Settings(pg_dsn=f"sqlite:///{tmp}/api.db", redis_url=f"fakeredis://api-{uuid.uuid4().hex}",
                    event_bus="redis", object_store="local", object_store_root=str(tmp / "objects"),
                    mock_inference=True, auth_mode="dev", auth_dev_secret=SECRET, taskspec_dir=str(ROOT / "tasks"),
                    internal_token="tok")


class Api:
    def __init__(self, tmp: Path, backend=None, controller_client=None):
        self.settings = settings_for(tmp)
        self.backend = backend or MockBackend()
        self.state = build_state(self.settings, backend=self.backend, start_background=False,
                                 controller_client=controller_client)
        self.client = TestClient(create_app(self.settings, state=self.state))
        self.client.__enter__()

    def token(self, sub="alice", tenant="acme", roles=("viewer", "annotator", "ml-engineer", "admin", "sre"),
              tenants=None) -> dict:
        return {"Authorization": "Bearer " + issue_dev_token(SECRET, sub, tenant, list(roles), tenants=tenants)}

    def infer(self, data: bytes, headers=None, task=None, options=None):
        path = "/v1/ocr/structure" if task is None else f"/v1/tasks/{task}/infer"
        files = {"image": ("x.png", data, "image/png")}
        form = {"options": options} if options else None
        return self.client.post(path, files=files, data=form, headers={**self.token(), **(headers or {})})

    def close(self):
        self.client.__exit__(None, None, None)


@pytest.fixture()
def api(tmp_path):
    a = Api(tmp_path)
    yield a
    a.close()
