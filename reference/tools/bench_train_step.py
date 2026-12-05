#!/usr/bin/env python3
"""
bench_train_step.py —— 训练吞吐/显存校准（spec §5.4）

目的：把 spec 里的【估算】替换成【实测】。任何"单 epoch 25 分钟"的结论，
必须以本脚本在目标机器上的输出为准。

用法:
  python bench_train_step.py --batches 8,16,24,32 --ckpt both --steps 30

输出:
  bench_report.json: 每个 (batch, ckpt) 的 img/s、峰值显存、GPU 利用率
"""

from __future__ import annotations

import argparse
import json
import time

import torch
import torch.nn as nn


class DummyDecoder(nn.Module):
    """近似 6 层 d=512 decoder 的计算量，用于吞吐估算。"""

    def __init__(self, d: int = 512, layers: int = 6, vocab: int = 600):
        super().__init__()
        self.tok = nn.Embedding(vocab, d)
        self.blocks = nn.ModuleList(
            [nn.TransformerEncoderLayer(d, 8, 2048, dropout=0.1, batch_first=True) for _ in range(layers)]
        )
        self.head = nn.Linear(d, vocab)

    def forward(self, tokens: torch.Tensor, memory: torch.Tensor) -> torch.Tensor:
        x = self.tok(tokens)
        for blk in self.blocks:
            x = blk(x)
        return self.head(x)


def build_model(ckpt: bool):
    import timm  # noqa: PLC0415

    encoder = timm.create_model(
        "swin_base_patch4_window12_384", pretrained=False, num_classes=0, img_size=384
    )
    decoder = DummyDecoder()
    if ckpt:
        encoder.set_grad_checkpointing(True)  # type: ignore[attr-defined]
    return encoder, decoder


def run(batch: int, ckpt: bool, steps: int, device: str) -> dict:
    encoder, decoder = build_model(ckpt)
    encoder, decoder = encoder.to(device), decoder.to(device)
    opt = torch.optim.AdamW(list(encoder.parameters()) + list(decoder.parameters()), lr=1e-4)

    img = torch.randn(batch, 3, 384, 384, device=device)
    tokens = torch.randint(0, 600, (batch, 32), device=device)
    memory = torch.randn(batch, 144, 1024, device=device)

    # warmup
    for _ in range(3):
        feat = encoder(img)                    # [B, 1024]
        logits = decoder(tokens, memory[:, :1])
        loss = logits.mean() + feat.mean()
        loss.backward()
        opt.step()
        opt.zero_grad(set_to_none=True)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()

    t0 = time.perf_counter()
    for _ in range(steps):
        feat = encoder(img)
        logits = decoder(tokens, memory[:, :1])
        loss = logits.mean() + feat.mean()
        loss.backward()
        opt.step()
        opt.zero_grad(set_to_none=True)
    torch.cuda.synchronize()
    dt = time.perf_counter() - t0

    return {
        "batch": batch,
        "ckpt": ckpt,
        "steps": steps,
        "img_per_s": round(batch * steps / dt, 1),
        "peak_mem_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2),
        "ms_per_step": round(dt / steps * 1000, 1),
        "gpu": torch.cuda.get_device_name(0),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--batches", default="8,16,24,32")
    ap.add_argument("--ckpt", choices=["on", "off", "both"], default="both")
    ap.add_argument("--steps", type=int, default=30)
    ap.add_argument("--out", default="bench_report.json")
    args = ap.parse_args()

    if not torch.cuda.is_available():
        raise SystemExit("CUDA required")

    ckpts = {"on": [True], "off": [False], "both": [False, True]}[args.ckpt]
    results = []
    for b in [int(x) for x in args.batches.split(",")]:
        for c in ckpts:
            try:
                r = run(b, c, args.steps, "cuda")
                results.append(r)
                print(json.dumps(r))
            except torch.cuda.OutOfMemoryError:
                results.append({"batch": b, "ckpt": c, "oom": True})
                print(json.dumps({"batch": b, "ckpt": c, "oom": True}))
                torch.cuda.empty_cache()

    with open(args.out, "w") as f:
        json.dump(results, f, indent=2)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
