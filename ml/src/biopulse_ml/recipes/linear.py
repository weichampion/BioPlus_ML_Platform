"""linear_softmax：CPU 可跑的图像分类基线（numpy 训练 → ONNX 导出）。

用途：在没有 GPU 的环境里把"数据集 → 训练 → 评估 → 导出 → 门禁 → 发布 → 推理"全链路真实跑通。
- 特征：与在线完全相同的预处理（biopulse_chem_ops.preprocess，FR-SERVE-06）→ 每通道 pool×pool 平均池化；
- 模型：softmax 回归 + L2；验证集上拟合温度（校准，ECE 门禁）；
- 导出：ONNX 图 = Cast → AveragePool → Flatten → MatMul → Add → Mul(1/T)，与 numpy 前向逐算子对应，
  所以 G1（numpy vs ONNX）与 G2（ONNX vs 运行时）是真实计算的一致性门禁。
"""

from __future__ import annotations

import json
import threading
import time
from pathlib import Path

import numpy as np
import yaml
from biopulse_chem_ops.image import decode_image, preprocess
from biopulse_tasks import TaskSpec
from biopulse_tasks.metrics import expected_calibration_error, softmax
from biopulse_tasks.plugins.classification import preprocess_config

from . import RunContext


def featurize(spec: TaskSpec, images: list[bytes], pool: int) -> np.ndarray:
    cfg = preprocess_config(spec)
    x = np.stack([preprocess(decode_image(b).image, cfg) for b in images]).astype(np.float32)   # [N,3,H,W]
    n, c, h, w = x.shape
    x = x[:, :, : h - h % pool, : w - w % pool]
    x = x.reshape(n, c, h // pool, pool, w // pool, pool).mean(axis=(3, 5))
    return x.reshape(n, -1)


def _load(data, spec: TaskSpec, split: str, pool: int):
    ids, imgs, ys = [], [], []
    classes = list(spec.output.classes or [])
    for item_id, img, meta in data.samples(split):
        ids.append(item_id)
        imgs.append(img)
        ys.append(classes.index(meta["label"]["label"]))
    if not imgs:
        return ids, np.zeros((0, 1), np.float32), np.zeros(0, int)
    return ids, featurize(spec, imgs, pool), np.asarray(ys)


def _nll(logits: np.ndarray, y: np.ndarray, t: float) -> float:
    p = softmax(logits / t)
    return float(-np.mean(np.log(p[np.arange(len(y)), y] + 1e-12)))


class LinearSoftmaxRecipe:
    name = "linear_softmax"

    def fit(self, data, ctx: RunContext) -> dict:
        hp = {"pool": 14, "epochs": 60, "lr": 0.5, "weight_decay": 1e-4, "batch_size": 64, **ctx.hyperparams}
        spec = ctx.spec
        k = len(spec.output.classes or [])
        _, xtr, ytr = _load(data, spec, "train", hp["pool"])
        _, xva, yva = _load(data, spec, "val", hp["pool"])
        mu, sd = xtr.mean(0), xtr.std(0) + 1e-6
        rng = np.random.default_rng(ctx.seed)
        w = np.zeros((xtr.shape[1], k), np.float32)
        b = np.zeros(k, np.float32)
        steps_per_epoch = max(1, int(np.ceil(len(xtr) / hp["batch_size"])))
        total = hp["epochs"] * steps_per_epoch
        state = {"w": w, "b": b}
        order = rng.permutation(len(xtr))

        def save(path: Path, step: int) -> None:
            with open(path, "wb") as f:
                np.savez(f, w=state["w"], b=state["b"], step=step, mu=mu, sd=sd)

        def load(path: Path) -> int:
            z = np.load(path)
            state["w"], state["b"] = z["w"], z["b"]
            return int(z["step"])

        ctx.runner.save_fn, ctx.runner.load_fn = save, load
        xn = (xtr - mu) / sd
        for step in ctx.runner.steps(total):
            ep, i = divmod(step, steps_per_epoch)
            if i == 0:
                order = np.random.default_rng(ctx.seed + ep).permutation(len(xtr))
            idx = order[i * hp["batch_size"]:(i + 1) * hp["batch_size"]]
            xb, yb = xn[idx], ytr[idx]
            p = softmax(xb @ state["w"] + state["b"])
            p[np.arange(len(yb)), yb] -= 1
            lr = hp["lr"] * 0.5 * (1 + np.cos(np.pi * step / total))          # cosine（SPEC §8.4）
            state["w"] -= lr * (xb.T @ p / len(yb) + hp["weight_decay"] * state["w"])
            state["b"] -= lr * p.mean(0)
            if i == steps_per_epoch - 1 and len(xva):
                acc = float(((((xva - mu) / sd) @ state["w"] + state["b"]).argmax(1) == yva).mean())
                ctx.tracker.log_metrics({"val_top1": acc}, step=ep)
        # 温度校准（验证集 NLL 最小）
        logits_va = ((xva - mu) / sd) @ state["w"] + state["b"] if len(xva) else np.zeros((0, k))
        temp = 1.0
        if len(xva):
            grid = np.exp(np.linspace(np.log(0.5), np.log(10), 60))   # 下限 0.5：可分数据上 T→0 会极端过自信
            temp = float(min(grid, key=lambda t: _nll(logits_va, yva, t)))
        # 把标准化折进线性层：logits = ((x-mu)/sd)W + b = x(W/sd) + (b - (mu/sd)W)
        w_eff = (state["w"] / sd[:, None]).astype(np.float32)
        b_eff = (state["b"] - (mu / sd) @ state["w"]).astype(np.float32)
        np.savez(ctx.run_dir / "model.npz", w=w_eff, b=b_eff, temperature=temp, pool=hp["pool"],
                 dtype=np.asarray([preprocess_config(spec).dtype]))
        metrics = {"temperature": temp}
        if len(xva):
            pv = softmax(logits_va / temp)
            metrics.update(val_top1=float((pv.argmax(1) == yva).mean()),
                           val_ece=expected_calibration_error(pv.max(1), (pv.argmax(1) == yva).astype(float)))
        ctx.tracker.log_metrics(metrics)
        return metrics

    # ------------------------------------------------------------------ 推理（numpy 参考实现）
    @staticmethod
    def _model(run_dir: Path) -> dict:
        z = np.load(Path(run_dir) / "model.npz")
        out = {k: z[k] for k in z.files}
        if "dtype" in out:
            out["dtype"] = str(out["dtype"].item())
        return out

    def logits(self, run_dir: Path, spec: TaskSpec, images: list[bytes]) -> np.ndarray:
        m = self._model(run_dir)
        x = featurize(spec, images, int(m["pool"]))
        return (x @ m["w"] + m["b"]) / float(m["temperature"])

    def predict(self, run_dir: Path, spec: TaskSpec, samples) -> list[dict]:
        samples = list(samples)
        if not samples:
            return []
        probs = softmax(self.logits(run_dir, spec, [s[1] for s in samples]))
        classes = list(spec.output.classes or [])
        return [{"item_id": s[0], "label": classes[int(p.argmax())], "confidence": float(p.max())}
                for s, p in zip(samples, probs, strict=True)]

    # ------------------------------------------------------------------ 导出
    def onnx_model(self, run_dir: Path, spec: TaskSpec):
        import onnx  # noqa: PLC0415
        from onnx import TensorProto, helper, numpy_helper  # noqa: PLC0415

        m = self._model(run_dir)
        pool = int(m["pool"])
        _, h, w = spec.input.shape
        k = len(spec.output.classes or [])
        nodes = [
            helper.make_node("Cast", ["image"], ["x32"], to=TensorProto.FLOAT),
            helper.make_node("AveragePool", ["x32"], ["pooled"], kernel_shape=[pool, pool], strides=[pool, pool]),
            helper.make_node("Flatten", ["pooled"], ["flat"], axis=1),
            helper.make_node("MatMul", ["flat", "W"], ["mm"]),
            helper.make_node("Add", ["mm", "B"], ["raw"]),
            helper.make_node("Mul", ["raw", "inv_t"], ["logits"]),
        ]
        inits = [numpy_helper.from_array(m["w"].astype(np.float32), "W"),
                 numpy_helper.from_array(m["b"].astype(np.float32), "B"),
                 numpy_helper.from_array(np.asarray([1.0 / float(m["temperature"])], np.float32), "inv_t")]
        input_type = TensorProto.FLOAT16 if m.get("dtype", "float16") == "float16" else TensorProto.FLOAT
        graph = helper.make_graph(
            nodes, "classifier",
            [helper.make_tensor_value_info("image", input_type, ["batch", 3, h, w])],
            [helper.make_tensor_value_info("logits", TensorProto.FLOAT, ["batch", k])], inits)
        model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)], producer_name="biopulse")
        model.ir_version = 9
        onnx.checker.check_model(model)
        return model

    def export(self, run_dir: Path, spec: TaskSpec, out_dir: Path, golden_samples: list) -> dict:
        import onnxruntime as ort  # noqa: PLC0415

        out_dir = Path(out_dir)
        stage = spec.runtime.stage_of(spec.runtime.triton_models[0])
        (out_dir / stage).mkdir(parents=True, exist_ok=True)
        model_bytes = self.onnx_model(run_dir, spec).SerializeToString()
        (out_dir / stage / "model.onnx").write_bytes(model_bytes)

        # G1 / G2 parity：numpy 参考 vs ONNX（ORT CPU）vs 运行时（生产为 Triton ORT-CUDA/TRT，在 Gate Job 中替换）
        m = self._model(run_dir)
        cfg = preprocess_config(spec)
        imgs = [s[1] for s in golden_samples[:64]]
        tensors = np.stack([preprocess(decode_image(b).image, cfg) for b in imgs]).astype(cfg.dtype)
        ref = (featurize(spec, imgs, int(m["pool"])) @ m["w"] + m["b"]) / float(m["temperature"])
        sess = ort.InferenceSession(model_bytes, providers=["CPUExecutionProvider"])
        onnx_out = sess.run(["logits"], {"image": tensors})[0]
        (out_dir / "parity").mkdir(exist_ok=True)
        np.savez(out_dir / "parity" / "reference.npz", logits=ref.astype(np.float32))
        np.savez(out_dir / "parity" / "onnx.npz", logits=onnx_out)
        np.savez(out_dir / "parity" / "runtime.npz", logits=onnx_out)
        classes = list(spec.output.classes or [])
        with open(out_dir / "parity" / "e2e.jsonl", "w", encoding="utf-8") as f:
            for s, a, b in zip(golden_samples[:64], ref, onnx_out, strict=False):
                f.write(json.dumps({"item_id": s[0], "reference": classes[int(a.argmax())],
                                    "runtime": classes[int(b.argmax())]}) + "\n")

        # G3：本地 CPU 估算（perf_analyzer CSV 格式）；生产 Gate Job 用 perf_analyzer 在目标 GPU 上覆盖此文件
        (out_dir / "perf").mkdir(exist_ok=True)
        x1 = tensors[:1]
        rows = ["Concurrency,Inferences/Second,Client Send,p50 latency,p90 latency,p95 latency,p99 latency"]
        for conc in (1, 2, 4):
            lat: list[float] = []
            lock = threading.Lock()

            def worker(n=40):
                for _ in range(n):
                    t0 = time.perf_counter()
                    sess.run(["logits"], {"image": x1})
                    with lock:  # noqa: B023
                        lat.append((time.perf_counter() - t0) * 1e6)  # noqa: B023
            t0 = time.perf_counter()
            ts = [threading.Thread(target=worker) for _ in range(conc)]
            [t.start() for t in ts]
            [t.join() for t in ts]
            wall = time.perf_counter() - t0
            q = np.percentile(lat, [50, 90, 95, 99])
            rows.append(f"{conc},{len(lat) / wall:.1f},0,{q[0]:.0f},{q[1]:.0f},{q[2]:.0f},{q[3]:.0f}")
        (out_dir / "perf" / "perf_analyzer.csv").write_text("\n".join(rows) + "\n", encoding="utf-8")

        (out_dir / "preprocess.yaml").write_text(cfg.to_yaml(), encoding="utf-8")
        (out_dir / "postprocess.yaml").write_text(yaml.safe_dump({"type": "softmax_topk", "classes": classes}),
            encoding="utf-8")
        (out_dir / "resources.yaml").write_text(yaml.safe_dump({"gpu_mem_mb": {stage: 300}}), encoding="utf-8")
        n = int(np.prod(tensors.shape[1:]))
        (out_dir / stage / "warmup.json").write_text(json.dumps({"request": {"inputs": [
            {"name": "image", "shape": [1, *tensors.shape[1:]], "datatype": "FP16" if cfg.dtype == "float16"
             else "FP32", "data": [0.0] * n}]}}),
                encoding="utf-8")
        (out_dir / "model_card.md").write_text(
            f"# {spec.name} · linear_softmax\n\n- classes: {classes}\n- temperature: {float(m['temperature']):.3f}\n"
            "- 用途：全链路验证基线；生产精度以 SPEC §8.4 recipe 为准。\n", encoding="utf-8")
        return {"files": [f"{stage}/model.onnx"], "stage": stage}
