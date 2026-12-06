"""异步任务 / 上传 / 复核 / 反馈 / RBAC。"""

from __future__ import annotations

from api_testkit import png
from biopulse_core.schema import review_items


def test_job_create_idempotent_get_cancel(api):
    h = {**api.token(), "Idempotency-Key": "job-1"}
    files = {"file": ("p.png", png(1), "image/png")}
    r1 = api.client.post("/v1/jobs", files=files, data={"task": "ocsr"}, headers=h)
    r2 = api.client.post("/v1/jobs", files=files, data={"task": "ocsr"}, headers=h)
    assert r1.status_code == 202 and r2.status_code == 202
    assert r1.json()["job_id"] == r2.json()["job_id"]                        # FR-API-01
    jid = r1.json()["job_id"]
    job = api.client.get(f"/v1/jobs/{jid}", headers=api.token()).json()
    assert job["status"] == "queued" and job["results_url"] is None
    assert api.client.get(f"/v1/jobs/{jid}", headers=api.token(tenant="evil")).status_code == 404   # 租户隔离
    assert api.client.delete(f"/v1/jobs/{jid}", headers=api.token()).status_code == 202
    assert api.client.get(f"/v1/jobs/{jid}", headers=api.token()).json()["status"] == "canceled"
    assert api.client.delete(f"/v1/jobs/{jid}", headers=api.token()).status_code == 409
    assert len(api.client.get("/v1/jobs", headers=api.token()).json()["items"]) == 1


def test_presigned_upload_flow(api):
    data = png(2)
    pre = api.client.post("/v1/uploads/presign", json={"filename": "page 1.png", "content_type": "image/png",
                                                        "size": len(data)}, headers=api.token()).json()
    path = pre["url"].split("localhost:8080", 1)[1]
    assert api.client.put(path, content=data).status_code == 200
    assert api.client.put(path.replace("sig=", "sig=0"), content=data).status_code == 403
    done = api.client.post(f"/v1/uploads/{pre['upload_id']}/complete", headers=api.token()).json()
    assert done["kind"] == "image" and len(done["sha256"]) == 64
    r = api.client.post("/v1/jobs", json={"upload_id": pre["upload_id"], "task": "ocsr"}, headers=api.token())
    assert r.status_code == 202


def seed_review(api, item_id="it-1", tenant="acme"):
    with api.state.engine.begin() as conn:
        conn.execute(review_items.insert().values(
            item_id=item_id, tenant=tenant, task_type="ocsr", task_name="ocsr", source="low_confidence",
            status="pending", prediction={"smiles": "C1CC", "confidence": 0.5, "valid": False},
            model_version="1.0.0", confidence=0.5))


def test_review_claim_and_feedback(api):
    seed_review(api)
    seed_review(api, "it-2")
    seed_review(api, "it-x", tenant="other")
    listed = api.client.get("/v1/review/items", headers=api.token()).json()
    assert {i["item_id"] for i in listed["items"]} == {"it-1", "it-2"}
    claimed = api.client.post("/v1/review/items/claim", json={"limit": 1}, headers=api.token()).json()["items"]
    assert len(claimed) == 1 and claimed[0]["status"] == "claimed"
    detail = api.client.get("/v1/review/items/it-1", headers=api.token()).json()
    assert detail["ui"]["renderer"] == "molecule" and "smiles" in detail["label_schema"]["properties"]

    bad = api.client.post("/v1/feedback", json={"item_id": "it-1", "verdict": "corrected",
                                                 "payload": {"smiles": 12}}, headers=api.token())
    assert bad.status_code == 422 and bad.json()["code"] == "validation_failed"          # FR-DATA-04
    ok = api.client.post("/v1/feedback", json={"item_id": "it-1", "verdict": "corrected",
                                                "payload": {"smiles": "C1CC1"}}, headers=api.token())
    assert ok.status_code == 202 and ok.json()["label_version"] == 1
    again = api.client.post("/v1/feedback", json={"item_id": "it-1", "verdict": "accepted"}, headers=api.token())
    assert again.json()["label_version"] == 2
    api.state.publisher.flush()
    ev = api.state.bus.consume("biopulse.feedback.v1", "t", "c", block_ms=0)
    assert [e.payload["verdict"] for _, e in ev] == ["corrected", "accepted"]
    assert api.client.get("/v1/review/items?status=corrected", headers=api.token()).json()["items"] == []
    accepted = api.client.get("/v1/review/items?status=accepted", headers=api.token()).json()["items"]
    assert accepted[0]["item_id"] == "it-1"


def test_rbac(api):
    viewer = api.token(sub="bob", roles=["viewer"])
    assert api.client.get("/v1/review/items", headers=viewer).status_code == 403
    assert api.client.post("/v1/tasks", json={}, headers=viewer).status_code == 403
    assert api.client.get("/v1/usage", headers=viewer).status_code == 403
    assert api.client.get("/v1/models", headers=viewer).status_code == 200


def test_tasks_and_training(api):
    tasks = api.client.get("/v1/tasks", headers=api.token()).json()["items"]
    assert {t["name"] for t in tasks} >= {"ocsr", "pathology-classification", "cifar10-classification"}
    bad = api.client.post("/v1/tasks", json={"name": "x", "taskType": "ocsr"}, headers=api.token())
    assert bad.status_code == 422
    spec = next(t for t in tasks if t["name"] == "ocsr")["spec"]
    created = api.client.post("/v1/tasks", json={**spec, "name": "ocsr-v2"}, headers=api.token())
    assert created.status_code == 201 and created.json()["version"] == 1
    tj = api.client.post("/v1/training-jobs", json={"task": "ocsr", "dataset_version": "ocsr-v1.3",
                                                    "config_uri": "s3://cfg.yaml"}, headers=api.token())
    assert tj.status_code == 202
    got = api.client.get(f"/v1/training-jobs/{tj.json()['training_job_id']}", headers=api.token()).json()
    assert got["status"] == "queued" and got["task_spec_version"] == 0


def test_usage_and_api_keys(api):
    key = api.client.post("/v1/admin/api-keys", json={"tenant_id": "acme", "roles": ["service"]},
                          headers=api.token()).json()["api_key"]
    r = api.client.post("/v1/ocr/structure", files={"image": ("x.png", png(3), "image/png")},
                        headers={"X-API-Key": key})
    assert r.status_code == 200
    assert api.client.get("/v1/models", headers={"Authorization": f"Bearer {key}x"}).status_code == 401
    usage = api.client.get("/v1/usage", headers=api.token()).json()
    assert any(i["tenant"] == "acme" for i in usage["items"])
