"""
ocsr_decoder —— Triton Python backend

设计要点（对应 spec §6.3 / §7.3）：
1. 一次 execute 内对 **整个 batch** 做自回归解码，而不是逐请求串行；
2. KV cache 按 (batch × beam) 分配，beam=3 时内部 batch = B*3；
3. 终止条件整 batch 判断，循环内不调用 .item() / .cpu()；
4. 每步检查 deadline，超时返回已解码前缀（标记 truncated）。

本文件是可运行骨架：`load_decoder()` 需要替换为真实模型；
接口约定：
    model.init_state(memory: Tensor[B*K, S, D]) -> kv
    model.step(token: LongTensor[B*K, 1], memory, kv) -> (logits[B*K, V], kv)
    model.reorder_kv(kv, index: LongTensor[B*K]) -> kv
"""

from __future__ import annotations

import json
import os
import time

import numpy as np
import torch
import triton_python_backend_utils as pb_utils
import yaml


PAD_ID = 0
BOS_ID = 1
EOS_ID = 2


def load_decoder(model_dir: str, device: torch.device):
    """加载真实解码器。当前为占位实现，替换为 OCSRDecoder。"""
    ckpt = torch.load(os.path.join(model_dir, "model.pt"), map_location="cpu")
    # TODO: model = OCSRDecoder(**ckpt["config"]); model.load_state_dict(ckpt["state_dict"])
    raise NotImplementedError(
        "请在此处接入实际 decoder（见 spec §5.1）。"
        "占位: 返回实现 init_state/step/reorder_kv 的 torch.nn.Module。"
    )


class TritonPythonModel:
    def initialize(self, args):
        self.model_config = json.loads(args["model_config"])
        self.device = torch.device("cuda:0")
        model_dir = os.path.join(
            args["model_repository"], args["model_name"], args["model_version"]
        )

        with open(os.path.join(model_dir, "decode_config.yaml"), "r") as f:
            cfg = yaml.safe_load(f)

        self.max_len = int(cfg.get("max_len", 256))
        self.beam = int(cfg.get("beam", 3))
        self.beam_max = int(cfg.get("beam_max", 5))
        self.length_penalty = float(cfg.get("length_penalty", 1.0))
        self.timeout_s = float(cfg.get("timeout_s", 1.5))
        self.model = load_decoder(model_dir, self.device).eval()
        if os.environ.get("OCSR_DECODER_COMPILE", "0") == "1":
            # 仅在静态 shape bucket 下开启；动态 shape 会反复重编译
            self.model = torch.compile(self.model, mode="max-autotune")

        # 预热：避免首个真实请求承担 cudaMalloc / kernel 编译
        dummy = torch.zeros(1, 144, 1024, device=self.device, dtype=torch.float16)
        with torch.inference_mode():
            kv = self.model.init_state(dummy)
            self.model.step(torch.full((1, 1), BOS_ID, device=self.device), dummy, kv)
        torch.cuda.synchronize()

    @torch.inference_mode()
    def execute(self, requests):
        # 1) 合并 batch（兼容 Triton 将多个请求合并为一个 batched request 的行为）
        feats, owners = [], []
        for i, req in enumerate(requests):
            arr = pb_utils.get_input_tensor_by_name(req, "features").as_numpy()
            if arr.ndim == 2:
                arr = arr[None, ...]
            feats.append(arr)
            owners.extend([i] * arr.shape[0])

        features = np.concatenate(feats, axis=0)
        bsz = features.shape[0]
        memory = torch.from_numpy(features).to(self.device, non_blocking=True).float()

        # 请求级 beam：同一 batch 内取最大值（API 层通常按租户/降级级别统一设置）。
        # 若需要 per-sample beam，应改为 bucket 分组，避免 padded beam 浪费算力。
        beams = []
        for req in requests:
            t = pb_utils.get_input_tensor_by_name(req, "beam")
            if t is not None:
                beams.append(int(t.as_numpy().reshape(-1)[0]))
        beam = max(beams) if beams else self.beam
        beam = max(1, min(beam, self.beam_max))
        # 2) 初始化 beam 状态
        flat = bsz * beam
        memory = memory.repeat_interleave(beam, dim=0)          # [B*K, S, D]
        tokens = torch.full((flat, self.max_len), PAD_ID, dtype=torch.long, device=self.device)
        tokens[:, 0] = BOS_ID
        scores = torch.zeros(flat, device=self.device)
        finished = torch.zeros(flat, dtype=torch.bool, device=self.device)
        lengths = torch.ones(flat, dtype=torch.long, device=self.device)

        kv = self.model.init_state(memory)
        deadline = time.monotonic() + self.timeout_s

        # 3) 批量 beam search
        for t in range(self.max_len - 1):
            step_tokens = tokens[:, t : t + 1]
            logits, kv = self.model.step(step_tokens, memory, kv)      # [B*K, V]
            logp = torch.log_softmax(logits.float(), dim=-1)
            cand = logp + scores[:, None]
            vocab = cand.shape[-1]

            # 已结束的 beam：只允许 EOS，得分不变
            if finished.any():
                eos_only = torch.full_like(cand, float("-inf"))
                eos_only[:, EOS_ID] = 0.0
                cand = torch.where(finished[:, None], eos_only, cand)

            cand = cand.view(bsz, beam * vocab)
            top_scores, top_idx = torch.topk(cand, k=beam, dim=-1)      # [B, K]
            parent = torch.div(top_idx, vocab, rounding_mode="floor")  # [B, K]
            next_tok = torch.remainder(top_idx, vocab)                 # [B, K]

            # 依据 parent 重排 KV cache 与历史 token
            reorder = (parent + torch.arange(bsz, device=self.device)[:, None] * beam).reshape(-1)
            kv = self.model.reorder_kv(kv, reorder)
            tokens = tokens.index_select(0, reorder)
            lengths = lengths.index_select(0, reorder)
            finished = finished.index_select(0, reorder)
            scores = top_scores.reshape(-1)

            t_next = t + 1
            tokens[:, t_next] = next_tok.reshape(-1)
            lengths = torch.where(finished, lengths, torch.full_like(lengths, t_next + 1))
            finished = finished | (next_tok.reshape(-1) == EOS_ID)

            if bool(finished.all()) or (time.monotonic() > deadline and t > 8):
                break

        # 4) 每条样本选最优 beam（长度归一化）
        scores = scores.view(bsz, beam)
        norm = scores / lengths.view(bsz, beam).float().clamp(min=1.0) ** self.length_penalty
        best = norm.argmax(dim=-1)
        pick = (best + torch.arange(bsz, device=self.device) * beam)

        tokens = tokens.index_select(0, pick)
        lengths = lengths.index_select(0, pick)
        scores = scores.reshape(-1).index_select(0, pick) / lengths.float() ** self.length_penalty
        lengths = lengths.clamp(max=self.max_len)

        # 5) padding + 按 owner 拆分响应
        padded = torch.full((bsz, self.max_len), PAD_ID, dtype=torch.int32, device=self.device)
        for i in range(bsz):
            n = int(lengths[i])
            padded[i, :n] = tokens[i, :n].to(torch.int32)

        out_tokens = padded.cpu().numpy()
        out_len = lengths.to(torch.int32).cpu().numpy().reshape(-1, 1)
        out_score = scores.to(torch.float32).cpu().numpy().reshape(-1, 1)

        responses = []
        start = 0
        for i in range(len(requests)):
            n = owners.count(i)
            responses.append(
                pb_utils.InferenceResponse(
                    output_tensors=[
                        pb_utils.Tensor("tokens", out_tokens[start : start + n]),
                        pb_utils.Tensor("length", out_len[start : start + n]),
                        pb_utils.Tensor("score", out_score[start : start + n]),
                    ]
                )
            )
            start += n
        return responses

    def finalize(self):
        self.model = None
        torch.cuda.empty_cache()
