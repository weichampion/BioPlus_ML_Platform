"""ocsr_swin：OCSR v1 recipe（SPEC §8.3）—— Swin-B 384² 编码器 + 6 层 Transformer 解码器（d=512）。

⚠️ 需要 torch + timm + GPU，本仓库 CI 环境未安装，本文件**未经实测**（真机在 3090 上验证）。
已实现：bf16/fp16 AMP、梯度累积 2、分层学习率（encoder 2e-5 / decoder 3e-4，wd 0.05）、cosine + 5% warmup、
label smoothing 0.1、early stop 6、checkpoint 含 optimizer/scheduler/scaler/RNG（FR-TRAIN-01）、
导出 encoder→ONNX(FP16) + decoder→TorchScript（Triton Python backend 接口 init_state/step/reorder_kv，ADR-07）。
未实现：atom/bond BCE 与坐标 SmoothL1 辅助损失（需要分子图标注，数据管线补字段后加入）。
"""

from __future__ import annotations

import io
import json
import math
import random
import shutil
from pathlib import Path

import numpy as np
from biopulse_chem_ops.image import PreprocessConfig, decode_image, preprocess
from biopulse_tasks import TaskSpec
from biopulse_tasks.plugins.ocsr import BOS_ID, DEFAULT_VOCAB, EOS_ID, PAD_ID, decode_tokens, encode_smiles

from . import RunContext

MAX_LEN = 256
REPO_ROOT = Path(__file__).resolve().parents[4]


def _torch():
    import torch  # noqa: PLC0415

    return torch


def build_modules(hp: dict, vocab_size: int):
    torch = _torch()
    import timm  # noqa: PLC0415
    from torch import nn  # noqa: PLC0415

    class Encoder(nn.Module):
        def __init__(self):
            super().__init__()
            self.backbone = timm.create_model(hp.get("backbone", "swin_base_patch4_window12_384"),
                                              pretrained=hp.get("pretrained", True), num_classes=0)
            if hp.get("grad_checkpointing", True):
                self.backbone.set_grad_checkpointing(True)        # 3090 上 ~18.7GB（SPEC §8.3）

        def forward(self, image):
            f = self.backbone.forward_features(image)            # [B,12,12,1024]（NHWC）
            return f.reshape(f.shape[0], -1, f.shape[-1])          # [B,144,1024]

    class Decoder(nn.Module):
        """服务接口与 deploy/triton/ocsr_decoder_model.py 约定一致：init_state / step / reorder_kv。
        kv 这里缓存已生成 token（每步重算自注意力）；结果与真正的分层 KV cache 等价，性能优化留待后续。"""

        def __init__(self, d: int = 512, layers: int = 6, heads: int = 8, feat_dim: int = 1024):
            super().__init__()
            self.proj = nn.Linear(feat_dim, d)
            self.embed = nn.Embedding(vocab_size, d)
            self.pos = nn.Parameter(torch.zeros(1, MAX_LEN, d))
            layer = nn.TransformerDecoderLayer(d, heads, 4 * d, dropout=0.1, batch_first=True, norm_first=True)
            self.decoder = nn.TransformerDecoder(layer, layers)
            self.out = nn.Linear(d, vocab_size)

        def forward(self, tokens, features):
            memory = self.proj(features)
            n = tokens.shape[1]
            mask = torch.triu(torch.full((n, n), float("-inf"), device=tokens.device), diagonal=1)
            h = self.decoder(self.embed(tokens) + self.pos[:, :n], memory, tgt_mask=mask,
                             tgt_key_padding_mask=tokens.eq(PAD_ID))
            return self.out(h)

        @torch.jit.export
        def init_state(self, memory):
            return torch.zeros((memory.shape[0], 0), dtype=torch.long, device=memory.device)

        @torch.jit.export
        def step(self, token, memory, kv):
            seq = torch.cat([kv, token], dim=1)
            logits = self.forward(seq, memory.to(self.proj.weight.dtype))
            return logits[:, -1], seq

        @torch.jit.export
        def reorder_kv(self, kv, index):
            return kv.index_select(0, index)

    return Encoder(), Decoder(d=hp.get("d_model", 512), layers=hp.get("decoder_layers", 6))


def _batches(data, split: str, cfg: PreprocessConfig, batch: int, seed: int):
    torch = _torch()
    rows = list(data.samples(split))
    random.Random(seed).shuffle(rows)  # noqa: S311 - 非安全用途
    for i in range(0, len(rows) - batch + 1, batch):
        chunk = rows[i:i + batch]
        x = torch.from_numpy(np.stack([preprocess(decode_image(b).image, cfg) for _, b, _ in chunk]).astype(np.float32))
        toks = [encode_smiles(m["label"]["smiles"])[:MAX_LEN] for _, _, m in chunk]
        y = torch.full((len(toks), MAX_LEN), PAD_ID, dtype=torch.long)
        for j, t in enumerate(toks):
            y[j, :len(t)] = torch.tensor(t)
        yield x, y


class OcsrSwinRecipe:
    name = "ocsr_swin"

    def fit(self, data, ctx: RunContext) -> dict:  # pragma: no cover - 需要 GPU
        torch = _torch()
        hp = {"epochs": 40, "batch_size": 32, "grad_accum": 2, "lr_encoder": 2e-5, "lr_decoder": 3e-4,
              "weight_decay": 0.05, "warmup": 0.05, "label_smoothing": 0.1, "patience": 6, **ctx.hyperparams}
        torch.manual_seed(ctx.seed)
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        enc, dec = build_modules(hp, len(DEFAULT_VOCAB))
        enc, dec = enc.to(dev), dec.to(dev)
        opt = torch.optim.AdamW([{"params": enc.parameters(), "lr": hp["lr_encoder"]},
                                 {"params": dec.parameters(), "lr": hp["lr_decoder"]}],
                                weight_decay=hp["weight_decay"])
        n_train = data.manifest["counts"]["train"]
        steps_per_epoch = max(1, n_train // (hp["batch_size"] * hp["grad_accum"]))
        total = hp["epochs"] * steps_per_epoch
        warm = max(1, int(total * hp["warmup"]))
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / warm) * 0.5 *
                                                  (1 + math.cos(math.pi * min(1.0, s / total))))
        bf16 = dev.type == "cuda" and torch.cuda.is_bf16_supported()            # 3090 bf16；2080Ti fp16
        amp_dtype = torch.bfloat16 if bf16 else torch.float16
        scaler = torch.cuda.amp.GradScaler(enabled=dev.type == "cuda" and not bf16)
        loss_fn = torch.nn.CrossEntropyLoss(ignore_index=PAD_ID, label_smoothing=hp["label_smoothing"])
        _, h, w = ctx.spec.input.shape
        cfg = PreprocessConfig(size=(w, h), version=ctx.spec.input.preprocess)
        best = {"val_token_acc": -1.0, "bad_epochs": 0}

        def save(path: Path, step: int) -> None:
            buf = io.BytesIO()
            torch.save({"enc": enc.state_dict(), "dec": dec.state_dict(), "opt": opt.state_dict(),
                        "sched": sched.state_dict(), "scaler": scaler.state_dict(), "step": step, "best": best,
                        "rng": {"torch": torch.get_rng_state(), "np": np.random.get_state(),
                                "py": random.getstate()}}, buf)
            path.write_bytes(buf.getvalue())

        def load(path: Path) -> int:
            ck = torch.load(path, map_location=dev, weights_only=False)
            enc.load_state_dict(ck["enc"])
            dec.load_state_dict(ck["dec"])
            opt.load_state_dict(ck["opt"])
            sched.load_state_dict(ck["sched"])
            scaler.load_state_dict(ck["scaler"])
            best.update(ck["best"])
            torch.set_rng_state(ck["rng"]["torch"])
            np.random.set_state(ck["rng"]["np"])
            random.setstate(ck["rng"]["py"])
            return int(ck["step"])

        ctx.runner.save_fn, ctx.runner.load_fn = save, load
        ctx.runner.checkpoint_every = steps_per_epoch
        it, epoch = None, -1
        for step in ctx.runner.steps(total):
            ep = step // steps_per_epoch
            if ep != epoch:
                epoch, it = ep, _batches(data, "train", cfg, hp["batch_size"], ctx.seed + ep)
                for _ in range((step % steps_per_epoch) * hp["grad_accum"]):   # 续训：跳过本 epoch 已完成部分
                    next(it, None)
            enc.train()
            dec.train()
            for _ in range(hp["grad_accum"]):
                batch = next(it, None)
                if batch is None:
                    break
                x, y = batch[0].to(dev, non_blocking=True), batch[1].to(dev, non_blocking=True)
                with torch.autocast(dev.type, dtype=amp_dtype, enabled=dev.type == "cuda"):
                    logits = dec(y[:, :-1], enc(x))
                    loss = loss_fn(logits.reshape(-1, logits.shape[-1]), y[:, 1:].reshape(-1)) / hp["grad_accum"]
                scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_([*enc.parameters(), *dec.parameters()], 1.0)
            scaler.step(opt)
            scaler.update()
            opt.zero_grad(set_to_none=True)
            sched.step()
            if (step + 1) % steps_per_epoch == 0:
                acc = self._token_acc(enc, dec, data, cfg, dev)
                ctx.tracker.log_metrics({"train_loss": float(loss) * hp["grad_accum"], "val_token_acc": acc}, step=ep)
                if acc > best["val_token_acc"]:
                    best.update(val_token_acc=acc, bad_epochs=0)
                    torch.save({"enc": enc.state_dict(), "dec": dec.state_dict(), "hp": hp}, ctx.run_dir / "best.pt")
                else:
                    best["bad_epochs"] += 1
                    if best["bad_epochs"] >= hp["patience"]:                  # early stop
                        break
        return {"val_token_acc": best["val_token_acc"]}

    @staticmethod
    def _token_acc(enc, dec, data, cfg, dev) -> float:  # pragma: no cover
        torch = _torch()
        enc.eval()
        dec.eval()
        hit = tot = 0
        with torch.inference_mode():
            for x, y in _batches(data, "val", cfg, 32, 0):
                pred = dec(y[:, :-1].to(dev), enc(x.to(dev))).argmax(-1)
                tgt = y[:, 1:].to(dev)
                m = tgt.ne(PAD_ID)
                hit += int((pred.eq(tgt) & m).sum())
                tot += int(m.sum())
        return hit / max(tot, 1)

    def _load_best(self, run_dir: Path):  # pragma: no cover
        torch = _torch()
        ck = torch.load(Path(run_dir) / "best.pt", map_location="cpu", weights_only=False)
        enc, dec = build_modules({**ck["hp"], "pretrained": False}, len(DEFAULT_VOCAB))
        enc.load_state_dict(ck["enc"])
        dec.load_state_dict(ck["dec"])
        return enc.eval(), dec.eval()

    @staticmethod
    def greedy(dec, feats) -> tuple[str, float]:  # pragma: no cover
        """贪心解码（离线评估 / parity 用；线上由 Triton Python backend 做批量 beam）。"""
        torch = _torch()
        kv, tok, logp, ids = dec.init_state(feats), torch.tensor([[BOS_ID]], device=feats.device), [], [BOS_ID]
        for _ in range(MAX_LEN - 1):
            logits, kv = dec.step(tok, feats, kv)
            lp = torch.log_softmax(logits.float(), -1)
            nxt = int(lp.argmax(-1))
            logp.append(float(lp[0, nxt]))
            ids.append(nxt)
            if nxt == EOS_ID:
                break
            tok = torch.tensor([[nxt]], device=feats.device)
        smiles, _ = decode_tokens(ids)
        return smiles, float(np.exp(np.mean(logp))) if logp else 0.0

    def predict(self, run_dir: Path, spec: TaskSpec, samples) -> list[dict]:  # pragma: no cover
        torch = _torch()
        enc, dec = self._load_best(run_dir)
        cfg = PreprocessConfig(size=(spec.input.shape[2], spec.input.shape[1]), version=spec.input.preprocess)
        out = []
        with torch.inference_mode():
            for item_id, img, _ in samples:
                feats = enc(torch.from_numpy(preprocess(decode_image(img).image, cfg).astype(np.float32))[None])
                smiles, conf = self.greedy(dec, feats)
                out.append({"item_id": item_id, "smiles": smiles, "confidence": conf})
        return out

    def export(self, run_dir: Path, spec: TaskSpec, out_dir: Path, golden_samples: list) -> dict:  # pragma: no cover
        torch = _torch()
        enc, dec = self._load_best(run_dir)
        out_dir = Path(out_dir)
        (out_dir / "encoder").mkdir(parents=True, exist_ok=True)
        (out_dir / "decoder").mkdir(parents=True, exist_ok=True)
        dev = torch.device("cuda")
        enc_h = enc.to(dev).half()
        dummy = torch.zeros(1, 3, spec.input.shape[1], spec.input.shape[2], dtype=torch.float16, device=dev)
        torch.onnx.export(enc_h, dummy, (out_dir / "encoder" / "model.onnx").as_posix(), input_names=["image"],
                          output_names=["features"], dynamic_axes={"image": {0: "b"}, "features": {0: "b"}},
                          opset_version=17)
        torch.jit.script(dec.half().to(dev)).save(str(out_dir / "decoder" / "model.pt"))
        shutil.copy2(REPO_ROOT / "deploy" / "triton" / "ocsr_decoder_model.py", out_dir / "decoder" / "model.py")
        (out_dir / "decoder" / "decode_config.yaml").write_text("max_len: 256\nbeam: 3\nbeam_max: 5\ntimeout_s: 1.5\n",
            encoding="utf-8")
        (out_dir / "tokenizer").mkdir(exist_ok=True)
        (out_dir / "tokenizer" / "vocab.json").write_text(json.dumps(DEFAULT_VOCAB), encoding="utf-8")
        cfg = PreprocessConfig(size=(spec.input.shape[2], spec.input.shape[1]), version=spec.input.preprocess)
        (out_dir / "preprocess.yaml").write_text(cfg.to_yaml(), encoding="utf-8")
        # G1 parity：torch（fp16, CUDA）vs ONNX Runtime CUDA；G3 由 Gate Job 在目标 GPU 上用 perf_analyzer 产出
        import onnxruntime as ort  # noqa: PLC0415

        x = np.stack([preprocess(decode_image(b).image, cfg) for _, b, _ in golden_samples[:32]]).astype(np.float16)
        with torch.inference_mode():
            ref = enc_h(torch.from_numpy(x).to(dev)).float().cpu().numpy()
        sess = ort.InferenceSession(str(out_dir / "encoder" / "model.onnx"), providers=["CUDAExecutionProvider"])
        got = sess.run(["features"], {"image": x})[0].astype(np.float32)
        (out_dir / "parity").mkdir(exist_ok=True)
        np.savez(out_dir / "parity" / "reference.npz", features=ref)
        np.savez(out_dir / "parity" / "onnx.npz", features=got)
        np.savez(out_dir / "parity" / "runtime.npz", features=got)
        # G2 端到端：参考 = torch 编码器 + eager 解码器；运行时 = ONNX 编码特征 + TorchScript 解码器（线上同款）
        scripted = torch.jit.load(str(out_dir / "decoder" / "model.pt"), map_location=dev)
        dec_h = dec.half().to(dev)
        with open(out_dir / "parity" / "e2e.jsonl", "w", encoding="utf-8") as f, torch.inference_mode():
            for i, (item_id, _, _) in enumerate(golden_samples[:32]):
                ref_smiles, _ = self.greedy(dec_h, torch.from_numpy(ref[i:i + 1]).half().to(dev))
                rt_smiles, _ = self.greedy(scripted, torch.from_numpy(got[i:i + 1]).half().to(dev))
                f.write(json.dumps({"item_id": item_id, "reference": ref_smiles, "runtime": rt_smiles}) + "\n")
        return {"files": ["encoder/model.onnx", "decoder/model.pt"]}
