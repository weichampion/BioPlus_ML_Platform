"""训练产出的模型（C-37）：运行成功 → 自动存入模型库 → 用同一份代码加载它推理。"""
from __future__ import annotations

import io
import json
import tarfile

from test_code_packages import submit, upload, zipped
from test_code_runs import env, execute, rig  # noqa: F401

TRAIN = """import os
os.makedirs('out/best/checkpoint-5', exist_ok=True)
for p, t in {'out/last.pt': 'l', 'out/best/model.pt': 'BEST', 'out/best/vocab.json': '{}', 'out/best/optimizer.pt': 'o',
             'out/best/checkpoint-5/model.pt': 'c'}.items(): open(p, 'w').write(t)
print({'acc': 0.9})
"""
INFER = """import os
m = open(os.environ['M'] + '/model.pt').read()
open('pred.txt', 'w').write(m + open(os.environ['I']).read())
"""
YML = "command: python3 train.py\ninfer: python3 infer.py\nmodel: {name: demo}\n"


def run_env(tpl):
    return {x["name"]: x["value"] for x in tpl["spec"]["containers"][0]["env"]}


def train(api, cl, h, tmp, files=None, **kw):
    d = upload(api, h, zipped(files or {"train.py": TRAIN, "infer.py": INFER, "biopulse.yaml": YML})).json()
    rid = submit(api, h, d["package_id"], command="python3 train.py", **kw).json()["run_id"]
    execute(tmp, rid, cl.jobs[rid]["spec"]["template"])
    return rid, api.client.get(f"/v1/code-runs/{rid}", headers=h).json(), d


def test_train_save_and_infer(rig, monkeypatch):  # noqa: F811
    api, cl, h, _, _, tmp, _ = rig
    rid, got, d = train(api, cl, h, tmp, model_name="demo")
    assert d["config"]["model"] == {"name": "demo"} and d["config"]["infer"] == "python3 infer.py"
    assert got["status"] == "succeeded" and got["found_model"] == "out/best"
    assert [(m["name"], m["version"]) for m in got["saved_models"]] == [("demo", 1)]
    m = api.client.get("/v1/trained-models", headers=h).json()["items"][0]
    assert m["path"] == "/data/trained/demo/v1" and m["infer_command"] == "python3 infer.py"
    assert m["metrics"] == {"acc": 0.9}
    files = tmp / "runs" / "trained" / "demo" / "v1"
    assert sorted(str(f.relative_to(files)) for f in files.rglob("*")) == ["model.pt", "optimizer.pt", "vocab.json"]
    assert (files / "model.pt").stat().st_nlink == 2                                        # 硬链接，不多占空间
    api.client.get(f"/v1/code-runs/{rid}", headers=h)
    assert len(api.client.get("/v1/trained-models", headers=h).json()["items"]) == 1         # 不会重复保存
    for body in ({"name": "demo"}, {"name": "demo", "path": "out/best"}):     # 自动存过后再点“存入模型库”
        r = api.client.post(f"/v1/code-runs/{rid}/model", headers=h, json=body).json()
        assert (r["model_id"], r["version"], r["existing"]) == (m["model_id"], 1, True)
    assert len(api.client.get("/v1/trained-models", headers=h).json()["items"]) == 1

    inp = api.client.post("/v1/run-inputs", headers=h, params={"filename": "数据 1.csv"}, content=b"IN").json()
    r = api.client.post("/v1/code-runs", headers=h, json={"name": "推理", "from_run": rid, "model_id": m["model_id"],
                        "input_id": inp["package_id"], "command": "python3 infer.py", "gpumem_mb": 0})
    inf = r.json()["run_id"]
    tpl = cl.jobs[inf]["spec"]["template"]
    e, mounts = run_env(tpl), tpl["spec"]["containers"][0]["volumeMounts"]
    assert e["MODEL_DIR"] == "/data/trained/demo/v1" and e["INPUT_FILE"] == "/job/input/数据 1.csv"
    assert {"name": "runs", "mountPath": "/data/trained", "readOnly": True, "subPath": "trained"} in mounts
    claims = [v for v in tpl["spec"]["volumes"] if v["name"] == "runs"]
    assert len(claims) == 1 and claims[0]["persistentVolumeClaim"]["readOnly"] is False
    e.update(M=str(files), I=str(tmp / "runs" / inf / "job" / "input" / "数据 1.csv"))
    tpl["spec"]["containers"][0]["env"] = [{"name": f"RUN_{k}" if k in "MI" else k, "value": v} for k, v in e.items()]
    code = tmp / "runs" / inf / "job" / "work" / "infer.py"
    code.write_text(code.read_text().replace("'M'", "'RUN_M'").replace("'I'", "'RUN_I'"))
    execute(tmp, inf, tpl)
    got = api.client.get(f"/v1/code-runs/{inf}", headers=h).json()
    assert got["status"] == "succeeded" and got["used_model"] == {"name": "demo", "version": 1}
    assert (tmp / "runs" / inf / "job" / "work" / "pred.txt").read_text() == "BESTIN"

    again = api.client.post("/v1/code-runs", headers=h, json={"name": "x", "from_run": inf, "gpumem_mb": 0,
                            "model_id": m["model_id"], "command": "python3 infer.py"}).json()["run_id"]
    assert run_env(cl.jobs[again]["spec"]["template"])["INPUT_FILE"].endswith("数据 1.csv")   # 重新运行沿用输入
    plain = api.client.post("/v1/code-runs", headers=h, json={"name": "x", "from_run": inf, "gpumem_mb": 0,
                            "command": "python3 train.py"}).json()["run_id"]
    assert "MODEL_DIR" not in run_env(cl.jobs[plain]["spec"]["template"])

    assert api.client.delete(f"/v1/code-runs/{rid}", headers=h).status_code == 409           # 推理还要用它的代码
    assert api.client.delete(f"/v1/trained-models/{m['model_id']}", headers=h).status_code == 409    # 正在被使用
    for x in (again, plain):
        api.client.post(f"/v1/code-runs/{x}/cancel", headers=h)
    url = api.client.post(f"/v1/trained-models/{m['model_id']}/download", headers=h).json()["url"]
    got = api.client.get(url)
    with tarfile.open(fileobj=io.BytesIO(got.content)) as t:
        assert "demo-v1/model.pt" in t.getnames()
    assert api.client.get(url[:-1] + ("0" if url[-1] != "0" else "1")).status_code == 403
    other = api.token(roles=["ml-engineer"], sub="wang")
    assert api.client.delete(f"/v1/trained-models/{m['model_id']}", headers=other).status_code == 403
    assert api.client.delete(f"/v1/trained-models/{m['model_id']}", headers=h).status_code == 200
    assert not files.exists() and api.client.delete(f"/v1/code-runs/{rid}", headers=h).status_code == 200


def test_manual_save_and_no_model_found(rig):  # noqa: F811
    api, cl, h, _, _, tmp, _ = rig
    rid, got, _ = train(api, cl, h, tmp, {"train.py": "open('a.txt','w').write('x'); open('b.txt','w').write('y')\n"},
                        model_name="none")
    assert got["status"] == "succeeded" and got["saved_models"] == []
    reason = api.client.get(f"/v1/code-runs/{rid}", headers=h).json()["reason"]
    assert "没有自动存入模型库" in reason and "没有找到模型" in reason

    def save(**kw):
        return api.client.post(f"/v1/code-runs/{rid}/model", headers=h, json={"name": "手动", **kw})
    first = save(path="a.txt").json()
    assert first["version"] == 1 and not first["existing"]
    again = save(path="a.txt")                                   # 同一次运行、同名、同一位置：不再多存一份
    assert again.json() == {**first, "existing": True}
    assert save(path="b.txt").json()["version"] == 2             # 换了位置是另一个模型
    for bad in ("../../manifest.json", "nope"):
        assert save(path=bad).status_code == 422
    assert save(name="../x", path="a.txt").status_code == 422 and save(name=".x", path="a.txt").status_code == 422
    items = api.client.get("/v1/trained-models", headers=h).json()["items"]
    assert [x["version"] for x in items] == [2, 1]
    assert json.dumps(sorted(p.name for p in (tmp / "runs" / "trained").iterdir()), ensure_ascii=False) == '["手动"]'
    viewer = api.token(roles=["viewer"], sub="v")
    assert api.client.get("/v1/trained-models", headers=viewer).status_code == 403
