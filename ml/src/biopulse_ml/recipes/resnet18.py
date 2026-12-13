"""resnet18：真实图像分类 recipe（torchvision ResNet18 + ONNX Runtime 导出）。

用于真实数据案例（CIFAR-10）验证：数据集 → 训练 → 评估 → 导出 → 门禁 → 发布 → 推理。
- 预处理 MUST 与在线一致：`biopulse_chem_ops.image.preprocess`（FR-SERVE-06）；
- 支持预训练权重（默认），也支持 `pretrained: false` 从零训练；
- checkpoint / SIGTERM / 续训由 `TrainingRunner` 负责；
- 导出 FP32 ONNX，输入 `image`，输出 `logits`；同时生成 G1/G2/G3 需要的 parity 与 perf 文件。
"""

from __future__ import annotations

import json
import os
import threading
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import yaml
from biopulse_chem_ops.image import decode_image, preprocess
from biopulse_tasks import TaskSpec
from biopulse_tasks.metrics import confusion_matrix, expected_calibration_error, macro_f1, softmax
from biopulse_tasks.plugins.classification import preprocess_config
from torch.utils.data import DataLoader, Dataset, Sampler

from . import RunContext


def _num_workers(value: int) -> int:
    import os  # noqa: PLC0415

    return max(0, min(int(value), os.cpu_count() or 1))


class _ImageSamples(Dataset):
    """把 `LoadedDataset.samples()` 的 bytes 留在内存（CIFAR-10 60k × ~3KB ≈ 200MB），worker 内解码/预处理。"""

    def __init__(self, samples: list[tuple[str, bytes, dict]], spec: TaskSpec) -> None:
        self.samples = samples
        self.classes = list(spec.output.classes or [])
        self.cfg = preprocess_config(spec)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        _, data, meta = self.samples[idx]
        image = decode_image(data).image
        x = preprocess(image, self.cfg).astype(np.float32)
        label = meta.get("label", {}).get("label")
        return torch.from_numpy(x), self.classes.index(label)


class _ResumableSampler(Sampler[int]):
    """按 (seed, epoch) 确定性打乱，可从 epoch 中任一位置开始：续训时剩余样本与未中断时完全一致。"""

    def __init__(self, n: int, seed: int) -> None:
        self.n, self.seed, self.epoch, self.start = n, seed, 0, 0

    def __len__(self) -> int:
        return self.n - self.start

    def __iter__(self):
        g = torch.Generator()
        g.manual_seed(self.seed * 100_003 + self.epoch)
        return iter(torch.randperm(self.n, generator=g)[self.start:].tolist())


def _build_model(num_classes: int, *, pretrained: bool, device: torch.device) -> nn.Module:
    from torchvision.models import ResNet18_Weights, resnet18  # noqa: PLC0415

    # 权重取自 TORCH_HOME（训练镜像内置）；拿不到就失败，不静默退化成从零训练（指标会差很多且难以察觉）
    model = resnet18(weights=ResNet18_Weights.DEFAULT if pretrained else None)
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model.to(device)


@torch.no_grad()
def model_complexity(model: nn.Module, input_shape: tuple[int, ...], device: torch.device) -> dict:
    """参数量与单张图的乘加次数（MACs，只计卷积与全连接，与常见论文口径一致）。"""
    macs, hooks = 0, []

    def count(m, _inp, out) -> None:
        nonlocal macs
        if isinstance(m, nn.Conv2d):
            macs += m.weight[0].numel() * out.shape[1] * out.shape[2] * out.shape[3]
        else:
            macs += m.in_features * m.out_features

    was_training = model.training
    model.eval()                                         # 不更新 BN 统计量，不影响训练结果
    try:
        hooks = [m.register_forward_hook(count) for m in model.modules() if isinstance(m, (nn.Conv2d, nn.Linear))]
        model(torch.zeros(1, *input_shape, device=device))
    finally:
        for h in hooks:
            h.remove()
        model.train(was_training)
    params = sum(p.numel() for p in model.parameters())
    return {"params": params, "trainable_params": sum(p.numel() for p in model.parameters() if p.requires_grad),
            "macs": int(macs), "size_mb": round(params * 4 / 2**20, 1)}


class _ExportModel(nn.Module):
    def __init__(self, model: nn.Module, temperature: float) -> None:
        super().__init__()
        self.model = model
        self.temperature = float(temperature)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x) / self.temperature


def _load_checkpoint(run_dir: Path) -> dict:
    return torch.load(Path(run_dir) / "model.pt", map_location="cpu", weights_only=False)


def _temperature(logits: np.ndarray, labels: np.ndarray) -> float:
    best_t, best_nll = 1.0, float("inf")
    for t in np.exp(np.linspace(np.log(0.5), np.log(10), 80)):
        p = softmax(logits / t)
        nll = float(-np.mean(np.log(p[np.arange(len(labels)), labels] + 1e-12)))
        if nll < best_nll:
            best_t, best_nll = float(t), nll
    return best_t


class ResNet18Recipe:
    name = "resnet18"
    title = "ResNet18（ImageNet 预训练微调）"

    # ------------------------------------------------------------------ fit
    def fit(self, data, ctx: RunContext) -> dict:
        hp = {"epochs": 4, "batch_size": 64, "lr": 3e-4, "weight_decay": 1e-4, "workers": 8,
              "pretrained": True, **ctx.hyperparams}
        spec = ctx.spec
        classes = list(spec.output.classes or [])
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        train_samples = list(data.samples("train"))
        val_samples = list(data.samples("val")) if data.manifest["counts"].get("val") else []
        if not train_samples:
            raise RuntimeError("empty train split")
        train_ds, val_ds = _ImageSamples(train_samples, spec), _ImageSamples(val_samples, spec)
        workers = _num_workers(hp["workers"])
        torch.manual_seed(ctx.seed)
        sampler = _ResumableSampler(len(train_ds), ctx.seed)
        train_loader = DataLoader(train_ds, batch_size=int(hp["batch_size"]), sampler=sampler,
                                  num_workers=workers, pin_memory=device.type == "cuda", drop_last=False)
        val_loader = DataLoader(val_ds, batch_size=int(hp["batch_size"]) * 2, shuffle=False,
                                num_workers=min(workers, 4), pin_memory=device.type == "cuda")

        model = _build_model(len(classes), pretrained=bool(hp["pretrained"]), device=device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=float(hp["lr"]), weight_decay=float(hp["weight_decay"]))
        steps_per_epoch = max(1, int(np.ceil(len(train_ds) / int(hp["batch_size"]))))
        total = int(hp["epochs"]) * steps_per_epoch
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, total))
        scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
        loss_fn = nn.CrossEntropyLoss(label_smoothing=0.1)
        state = {"model": model, "optimizer": optimizer, "step": -1, "temperature": 1.0}

        def save(path: Path, step: int) -> None:
            torch.save({"state_dict": state["model"].state_dict(), "optimizer": state["optimizer"].state_dict(),
                        "scheduler": scheduler.state_dict(), "scaler": scaler.state_dict(), "step": step,
                        "temperature": state["temperature"], "classes": classes,
                        "input_shape": list(spec.input.shape)}, path)

        def load(path: Path) -> int:
            ckpt = torch.load(path, map_location=device, weights_only=False)
            state["model"].load_state_dict(ckpt["state_dict"])
            if ckpt.get("optimizer"):
                state["optimizer"].load_state_dict(ckpt["optimizer"])
            if ckpt.get("scheduler"):                    # 缺了它，续训会从初始学习率重新走一遍余弦
                scheduler.load_state_dict(ckpt["scheduler"])
            if ckpt.get("scaler"):
                scaler.load_state_dict(ckpt["scaler"])
            state["temperature"] = float(ckpt.get("temperature", 1.0))
            state["step"] = int(ckpt.get("step", 0))
            return state["step"]

        ctx.runner.save_fn, ctx.runner.load_fn = save, load

        def batch_stream(step: int):
            sampler.epoch, offset = divmod(step, steps_per_epoch)
            sampler.start = offset * int(hp["batch_size"])
            while True:
                yield from train_loader
                sampler.epoch, sampler.start = sampler.epoch + 1, 0

        stream, resumed_at = None, 0
        sample_shape = tuple(train_ds[0][0].shape)
        if hasattr(ctx.tracker, "set_info"):
            ctx.tracker.set_info(**model_complexity(model, sample_shape, device), input=list(sample_shape),
                                 classes=len(classes), train_n=len(train_ds), val_n=len(val_ds),
                                 optimizer="AdamW", lr_schedule="余弦退火", loss="交叉熵（标签平滑 0.1）",
                                 precision="混合精度 FP16" if device.type == "cuda" else "FP32", grad_clip=5.0)
        log_every = max(1, total // 100)
        seen, waited, window = 0, 0.0, time.perf_counter()       # 吞吐统计窗口（不含验证耗时）
        model.train()
        for step in ctx.runner.steps(total):
            if stream is None:                           # 首次进入时 checkpoint 才已加载，从实际起点取数据
                stream, resumed_at = batch_stream(step), step
            t_data = time.perf_counter()
            x, y = next(stream)
            waited += time.perf_counter() - t_data
            seen += len(x)
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
                logits = model(x)
                loss = loss_fn(logits, y)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            lr = optimizer.param_groups[0]["lr"]
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            if (step + 1) % log_every == 0:
                point = {"train_loss": float(loss.detach()), "lr": lr, "grad_norm": float(grad_norm)}
                elapsed = max(time.perf_counter() - window, 1e-6)      # float(loss) 已等待 GPU 完成
                point |= {"img_s": seen / elapsed, "data_wait_pct": 100 * waited / elapsed}
                if device.type == "cuda":
                    point["gpu_mem_mb"] = torch.cuda.max_memory_allocated() / 2**20
                # 混合精度偶发溢出时梯度为 inf（该步会被跳过），不是合法 JSON，不记录
                ctx.tracker.log_metrics({k: v for k, v in point.items() if np.isfinite(v)}, step=step)
                seen, waited, window = 0, 0.0, time.perf_counter()
            if (step + 1) % steps_per_epoch == 0 or step == total - 1:
                metrics = self._validate(model, val_loader, device, classes)
                ctx.tracker.log_metrics({"train_loss": float(loss.detach().cpu())}, step=step)
                ctx.tracker.log_metrics({f"val_{k}": v for k, v in metrics.items()}, step=step)
                model.train()                            # _validate 切到了 eval；不切回则后续 epoch 的 BN 被冻结
                seen, waited, window = 0, 0.0, time.perf_counter()

        # 温度校准：在 val 上最小化 NLL
        logits, labels = self._logits(model, val_loader, device)
        temperature = _temperature(logits, labels) if len(labels) else 1.0
        state["temperature"] = temperature
        metrics = self._metrics(logits / temperature, labels)
        metrics["temperature"] = temperature
        metrics["resumed_at_step"], metrics["total_steps"] = resumed_at, total
        torch.save({"state_dict": model.state_dict(), "optimizer": optimizer.state_dict(),
                    "temperature": temperature, "classes": classes, "input_shape": list(spec.input.shape)},
                   ctx.run_dir / "model.pt")
        ctx.tracker.log_metrics({f"val_{k}": v for k, v in metrics.items()})
        return metrics

    # ------------------------------------------------------------------ eval helpers
    @staticmethod
    @torch.inference_mode()
    def _logits(model, loader, device) -> tuple[np.ndarray, np.ndarray]:
        model.eval()
        out, ys = [], []
        for x, y in loader:
            out.append(model(x.to(device, non_blocking=True)).float().cpu().numpy())
            ys.append(y.numpy())
        return (np.concatenate(out) if out else np.zeros((0, 1), np.float32),
                np.concatenate(ys) if ys else np.zeros(0, int))

    @staticmethod
    def _metrics(logits: np.ndarray, labels: np.ndarray) -> dict:
        if not len(labels):
            return {"top1": 0.0, "macro_f1": 0.0, "ece": 1.0}
        probs = softmax(logits)
        pred = probs.argmax(1)
        k = probs.shape[1]
        cm = confusion_matrix(labels.tolist(), pred.tolist(), k)
        correct = (pred == labels).astype(float)
        return {"top1": float(correct.mean()), "macro_f1": macro_f1(cm),
                "ece": expected_calibration_error(probs.max(1), correct)}

    def _validate(self, model, loader, device, classes) -> dict:
        return self._metrics(*self._logits(model, loader, device))

    # ------------------------------------------------------------------ predict
    def predict(self, run_dir: Path, spec: TaskSpec, samples) -> list[dict]:
        ckpt = _load_checkpoint(run_dir)
        classes = list(ckpt.get("classes") or spec.output.classes or [])
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model = _build_model(len(classes), pretrained=False, device=device)
        model.load_state_dict(ckpt["state_dict"])
        model.eval()
        cfg = preprocess_config(spec)
        temperature = float(ckpt.get("temperature", 1.0))
        out: list[dict] = []
        batch_x, batch_meta = [], []

        def flush():
            if not batch_x:
                return
            x = torch.from_numpy(np.stack(batch_x)).float().to(device)
            with torch.inference_mode():
                probs = softmax((model(x) / temperature).float().cpu().numpy())
            for meta, p in zip(batch_meta, probs, strict=True):
                out.append({"item_id": meta[0], "label": classes[int(p.argmax())], "confidence": float(p.max())})
            batch_x.clear()
            batch_meta.clear()

        for item_id, data, meta in samples:
            image = decode_image(data).image
            batch_x.append(preprocess(image, cfg).astype(np.float32))
            batch_meta.append((item_id, meta))
            if len(batch_x) >= 64:
                flush()
        flush()
        return out

    # ------------------------------------------------------------------ export
    def export(self, run_dir: Path, spec: TaskSpec, out_dir: Path, golden_samples: list) -> dict:
        import onnxruntime as ort  # noqa: PLC0415

        out_dir = Path(out_dir)
        stage = spec.runtime.stage_of(spec.runtime.triton_models[0])
        (out_dir / stage).mkdir(parents=True, exist_ok=True)
        ckpt = _load_checkpoint(run_dir)
        classes = list(ckpt.get("classes") or spec.output.classes or [])
        temperature = float(ckpt.get("temperature", 1.0))
        device = torch.device("cpu")
        model = _build_model(len(classes), pretrained=False, device=device)
        model.load_state_dict(ckpt["state_dict"])
        export_model = _ExportModel(model.eval(), temperature).eval()
        _, h, w = spec.input.shape
        dummy = torch.zeros(1, 3, h, w, dtype=torch.float32)
        onnx_path = out_dir / stage / "model.onnx"
        torch.onnx.export(export_model, dummy, onnx_path.as_posix(), input_names=["image"], output_names=["logits"],
                          dynamic_axes={"image": {0: "batch"}, "logits": {0: "batch"}},
                          opset_version=17, do_constant_folding=True, dynamo=False)
        cfg = preprocess_config(spec)
        so = ort.SessionOptions()
        so.intra_op_num_threads = max(1, min(8, os.cpu_count() or 1))
        so.inter_op_num_threads = 1
        session = ort.InferenceSession(onnx_path.as_posix(), sess_options=so, providers=["CPUExecutionProvider"])

        # G1/G2 parity：torch 参考 vs ONNX Runtime（CPU）vs runtime（同 ONNX；生产 Triton 在 Gate Job 中替换）
        imgs = [s[1] for s in golden_samples[:64]]
        tensors = np.stack([preprocess(decode_image(b).image, cfg) for b in imgs]).astype(np.float32)
        with torch.inference_mode():
            ref = export_model(torch.from_numpy(tensors)).numpy()
        onnx_out = session.run(["logits"], {"image": tensors})[0]
        (out_dir / "parity").mkdir(exist_ok=True)
        np.savez(out_dir / "parity" / "reference.npz", logits=ref.astype(np.float32))
        np.savez(out_dir / "parity" / "onnx.npz", logits=onnx_out)
        np.savez(out_dir / "parity" / "runtime.npz", logits=onnx_out)
        with open(out_dir / "parity" / "e2e.jsonl", "w", encoding="utf-8") as f:
            for sample, a, b in zip(golden_samples[:64], ref, onnx_out, strict=False):
                f.write(json.dumps({"item_id": sample[0], "reference": classes[int(a.argmax())],
                                    "runtime": classes[int(b.argmax())]}) + "\n")

        # G3：真实 ONNX Runtime CPU 延迟曲线；生产由 Gate Job 用 perf_analyzer 在目标 GPU 上覆盖
        (out_dir / "perf").mkdir(exist_ok=True)
        x1 = tensors[:1]
        rows = ["Concurrency,Inferences/Second,Client Send,p50 latency,p90 latency,p95 latency,p99 latency"]
        for conc in (1, 2, 4, 8):
            lat: list[float] = []
            n = max(20, 160 // conc)
            barrier = threading.Barrier(conc)

            def worker(barrier=barrier, n=n, lat=lat, session=session, x1=x1) -> None:
                barrier.wait()
                for _ in range(n):
                    s = time.perf_counter()
                    session.run(["logits"], {"image": x1})
                    lat.append((time.perf_counter() - s) * 1e6)

            for _ in range(3):                       # 预热
                session.run(["logits"], {"image": x1})
            threads = [threading.Thread(target=worker) for _ in range(conc)]
            t0 = time.perf_counter()
            [t.start() for t in threads]
            [t.join() for t in threads]
            wall = time.perf_counter() - t0
            q = np.percentile(lat, [50, 90, 95, 99])
            rows.append(f"{conc},{len(lat) / wall:.1f},0,{q[0]:.0f},{q[1]:.0f},{q[2]:.0f},{q[3]:.0f}")
        (out_dir / "perf" / "perf_analyzer.csv").write_text("\n".join(rows) + "\n", encoding="utf-8")

        (out_dir / "preprocess.yaml").write_text(cfg.to_yaml(), encoding="utf-8")
        (out_dir / "postprocess.yaml").write_text(yaml.safe_dump({"type": "softmax_topk", "classes": classes}),
                                                  encoding="utf-8")
        # Triton 显存估算：ResNet18 fp32 权重 ~45MB，激活/运行时预留 ~1GB
        (out_dir / "resources.yaml").write_text(yaml.safe_dump({"gpu_mem_mb": {stage: 1024}}), encoding="utf-8")
        n = int(np.prod(tensors.shape[1:]))
        (out_dir / stage / "warmup.json").write_text(json.dumps({"request": {"inputs": [
            {"name": "image", "shape": [1, *tensors.shape[1:]], "datatype": "FP32", "data": [0.0] * n}]}}),
            encoding="utf-8")
        (out_dir / "model_card.md").write_text(
            f"# {spec.name} · resnet18\n\n- classes: {classes}\n- temperature: {temperature:.4f}\n"
            "- 训练：torchvision ResNet18（预训练可选）+ AdamW + cosine + AMP；导出 FP32 ONNX。\n",
            encoding="utf-8")
        return {"files": [f"{stage}/model.onnx"], "stage": stage}
