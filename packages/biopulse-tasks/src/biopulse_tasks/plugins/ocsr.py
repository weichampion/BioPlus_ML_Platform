"""OCSR（分子结构识别）插件（SPEC §3.3 / §8.3 / §10.1）。

在线编排（ADR-06 分阶段调用，不用大 ensemble）：
    page → Triton detector → crop → Triton encoder（批）→ Triton decoder（Python backend 批量 beam）
    → RDKit 后处理（独立进程池，FR-SERVE-07）
"""

from __future__ import annotations

import hashlib
import math
import os
import re
import shutil
import threading
from pathlib import Path
from typing import Any

import numpy as np
from biopulse_chem_ops.chem import analyze_smiles, murcko_scaffold, tanimoto, to_molblock
from biopulse_chem_ops.image import PreprocessConfig, crop_normalized, preprocess
from biopulse_chem_ops.pool import ChemPool

from ..builders import GroupSplitDataBuilder
from ..common import ExpressionGateSuite, rows_to_csv, rows_to_jsonl
from ..metrics import bootstrap_ci, sliced
from ..registry import TaskPlugin
from ..spec import TaskSpec

# ---------------------------------------------------------------------------
# SMILES 分词与词表（vocab hash 进入 manifest，不匹配拒绝加载：SPEC §10.3）
# ---------------------------------------------------------------------------
SMILES_TOKEN_RE = re.compile(
    r"(\[[^\]]+]|Br?|Cl?|N|O|S|P|F|I|b|c|n|o|s|p|\(|\)|\.|=|#|-|\+|\\|/|:|~|@|\?|>|\*|\$|%[0-9]{2}|[0-9])")
SPECIALS = ["<pad>", "<bos>", "<eos>", "<unk>"]
PAD_ID, BOS_ID, EOS_ID, UNK_ID = 0, 1, 2, 3
BASE_TOKENS = [
    "C", "c", "N", "n", "O", "o", "S", "s", "P", "p", "F", "Cl", "Br", "I", "B", "b",
    "(", ")", "[", "]", "=", "#", "-", "+", "/", "\\", "@", "@@", ".", ":", "*",
    "1", "2", "3", "4", "5", "6", "7", "8", "9", "%10", "%11", "%12",
    "[nH]", "[NH]", "[NH2+]", "[NH3+]", "[O-]", "[N+]", "[C@H]", "[C@@H]", "[C@]", "[C@@]", "[S+]", "[Na+]",
]
DEFAULT_VOCAB = SPECIALS + BASE_TOKENS


def tokenize(smiles: str) -> list[str]:
    tokens = SMILES_TOKEN_RE.findall(smiles)
    if "".join(tokens) != smiles:
        raise ValueError(f"untokenizable SMILES: {smiles!r}")
    return tokens


def encode_smiles(smiles: str, vocab: list[str] = DEFAULT_VOCAB) -> list[int]:
    index = {t: i for i, t in enumerate(vocab)}
    return [BOS_ID, *[index.get(t, UNK_ID) for t in tokenize(smiles)], EOS_ID]


def decode_tokens(ids: list[int], vocab: list[str] = DEFAULT_VOCAB) -> tuple[str, bool]:
    """→ (smiles, terminated)。遇 EOS 结束；无 EOS 视为截断（warning: truncated）。"""
    out = []
    for i in ids:
        if i == BOS_ID or i == PAD_ID:
            continue
        if i == EOS_ID:
            return "".join(out), True
        out.append(vocab[i] if 0 <= i < len(vocab) else "?")
    return "".join(out), False


def vocab_sha256(vocab: list[str]) -> str:
    return hashlib.sha256("\n".join(vocab).encode()).hexdigest()


# ---------------------------------------------------------------------------
# 化学进程池（模块级单例；OCSR_CHEM_INLINE=1 时同进程执行，用于测试/单进程开发）
# ---------------------------------------------------------------------------
_pool: ChemPool | None = None
_pool_lock = threading.Lock()


def chem_pool() -> ChemPool:
    global _pool
    with _pool_lock:
        if _pool is None:
            inline = os.environ.get("OCSR_CHEM_INLINE", "0") == "1"
            _pool = ChemPool(workers=int(os.environ.get("OCSR_CHEM_WORKERS", "2")),
                             timeout_s=float(os.environ.get("OCSR_CHEM_TIMEOUT_S", "0.05")), inline=inline)
        return _pool


class OcsrPostprocessor:
    def __init__(self, spec: TaskSpec, vocab: list[str] = DEFAULT_VOCAB, analyzer=None) -> None:
        self.vocab = vocab
        self.threshold = spec.review.confidence_threshold
        self.analyzer = analyzer or analyze_smiles

    def decode(self, raw: Any) -> dict:
        truncated = False
        if "smiles" in raw:
            smiles = raw["smiles"]
        else:
            n = int(raw.get("length", len(raw["tokens"])))
            smiles, terminated = decode_tokens(list(raw["tokens"])[:n], self.vocab)
            truncated = not terminated
        score = float(raw.get("score", 0.0))
        # decoder 输出长度归一化 log-prob（≤0）；mock/外部可直接给概率
        confidence = math.exp(score) if score <= 0 else min(score, 1.0)
        chem = self.analyzer(smiles)
        warnings = []
        if confidence < self.threshold:
            warnings.append("low_confidence")
        if not chem.valid:
            warnings.append("rdkit_invalid")
        if truncated:
            warnings.append("truncated")
        return {
            "smiles": smiles,
            "smiles_canonical": chem.canonical or smiles,
            "inchikey": chem.inchikey,
            "confidence": round(confidence, 6),
            "valid": bool(chem.valid),
            "warnings": warnings,
        }


class OcsrEvaluator:
    """InChIKey match（主指标）/ exact / RDKit valid / Tanimoto（SPEC §8.6）。"""

    def __init__(self, spec: TaskSpec) -> None:
        self._slices = list(spec.metrics.slices)

    def slices(self) -> list[str]:
        return self._slices

    @staticmethod
    def _score(pairs: list[dict]) -> dict:
        if not pairs:
            return {"inchikey_match": 0.0, "exact_match": 0.0, "rdkit_valid": 0.0}
        return {
            "inchikey_match": float(np.mean([p["ik_ok"] for p in pairs])),
            "exact_match": float(np.mean([p["exact"] for p in pairs])),
            "rdkit_valid": float(np.mean([p["valid"] for p in pairs])),
        }

    def evaluate(self, predictions: list[dict], labels: list[dict]) -> dict:
        lab = {r["item_id"]: r for r in labels}
        pairs = []
        tanis = []
        for p in predictions:
            gt = lab.get(p["item_id"])
            if gt is None:
                continue
            pa, ga = analyze_smiles(p.get("smiles", "")), analyze_smiles(gt["smiles"])
            pair = {**gt,
                    "valid": bool(pa.valid),
                    "exact": bool(pa.canonical and pa.canonical == ga.canonical),
                    "ik_ok": bool(pa.inchikey and pa.inchikey == ga.inchikey)}
            pairs.append(pair)
            t = tanimoto(p.get("smiles", ""), gt["smiles"])
            if t is not None:
                tanis.append(t)
        out = self._score(pairs)
        lo, hi = bootstrap_ci(np.array([p["ik_ok"] for p in pairs], dtype=float))
        out.update({"inchikey_match_ci95": [lo, hi], "n": len(pairs),
                    "coverage": len(pairs) / max(len(labels), 1),
                    "tanimoto_mean": float(np.mean(tanis)) if tanis else None,
                    "slices": sliced(pairs, self._slices, self._score)})
        return out


class OcsrExporter:
    """encoder → ONNX，decoder → TorchScript（ADR-07）；需要 torch，在训练镜像中执行。"""

    def __init__(self, spec: TaskSpec) -> None:
        self.spec = spec

    def export(self, checkpoint: str, out_dir: str) -> dict:  # pragma: no cover - 需要 torch
        src = Path(checkpoint)
        out = Path(out_dir)
        files = []
        if src.is_dir():  # 训练侧已导出：收口拷贝
            for p in src.rglob("*"):
                if p.is_file():
                    dst = out / p.relative_to(src)
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(p, dst)
                    files.append(str(p.relative_to(src)))
        else:
            from biopulse_ml.export.onnx import export_ocsr  # noqa: PLC0415

            files = export_ocsr(checkpoint, out_dir, self.spec)
        (out / "tokenizer").mkdir(parents=True, exist_ok=True)
        (out / "tokenizer" / "vocab.json").write_text(__import__("json").dumps(DEFAULT_VOCAB), encoding="utf-8")
        return {"files": files, "vocab_sha256": vocab_sha256(DEFAULT_VOCAB)}


class MoleculeRenderer:
    name = "molecule"

    def schema(self) -> dict:
        return {
            "renderer": self.name,
            "result": {"type": "object", "properties": {
                "smiles": {"type": "string"}, "smiles_canonical": {"type": "string"},
                "inchikey": {"type": ["string", "null"]}, "confidence": {"type": "number"},
                "valid": {"type": "boolean"}, "bbox": {"type": "array"}}},
            "editor": {"type": "ketcher", "field": "smiles"},
        }


DETECTOR_CFG = PreprocessConfig(size=(1024, 1024), keep_aspect=False, version="detector-v1")
MAX_CROPS = 32


class OcsrServing:
    def __init__(self, spec: TaskSpec) -> None:
        self.spec = spec
        _, h, w = spec.input.shape
        self.crop_cfg = PreprocessConfig(size=(w, h), version=spec.input.preprocess)
        names = {spec.runtime.stage_of(n): n for n in spec.runtime.triton_models}
        self.detector, self.encoder, self.decoder = names["detector"], names["encoder"], names["decoder"]
        self.post = OcsrPostprocessor(spec)

    async def run(self, ctx, image) -> list[dict]:
        mode = ctx.options.get("mode", "page")
        if mode == "crop":
            boxes = [[0.0, 0.0, 1.0, 1.0, 1.0]]
        else:
            page = await ctx.run_cpu(preprocess, image.image, DETECTOR_CFG)
            det = await ctx.infer(self.detector, {"image": page[None, ...]})
            boxes = [b for b in np.asarray(det["boxes"]).reshape(-1, 5).tolist() if b[4] >= 0.3][:MAX_CROPS]
        if not boxes:
            return []

        def _crops() -> np.ndarray:
            return np.stack([preprocess(crop_normalized(image.image, b[:4]), self.crop_cfg) for b in boxes])

        batch = await ctx.run_cpu(_crops)
        enc = await ctx.infer(self.encoder, {"image": batch})
        beam = int(ctx.options.get("beam", 3))
        dec = await ctx.infer(self.decoder, {"features": np.asarray(enc["features"]),
                                             "beam": np.full((len(boxes), 1), beam, dtype=np.int32)})
        tokens, lengths, scores = (np.asarray(dec["tokens"]), np.asarray(dec["length"]).reshape(-1),
                                   np.asarray(dec["score"]).reshape(-1))
        pool = chem_pool()

        def _post() -> list[dict]:
            post = OcsrPostprocessor(self.spec, analyzer=pool.analyze)
            if "smiles" in dec:
                raw_smiles = [s.decode("utf-8") if isinstance(s, bytes | np.bytes_) else str(s)
                              for s in np.asarray(dec["smiles"]).reshape(-1)]
                return [post.decode({"smiles": raw_smiles[i], "score": float(scores[i])})
                        for i in range(len(boxes))]
            return [post.decode({"tokens": tokens[i].tolist(), "length": int(lengths[i]), "score": float(scores[i])})
                    for i in range(len(boxes))]

        results = await ctx.run_cpu(_post)
        return [{**r, "bbox": [round(float(v), 4) for v in b[:4]]} for r, b in zip(results, boxes, strict=True)]


def _ocsr_data_checks(records: list[dict]) -> list[dict]:
    """OCSR 特定数据门禁：RDKit 合法率 / InChIKey 可生成率 ≥ 99.5%（SPEC §7.6）。"""
    if not records:
        return []
    chem = [analyze_smiles(str(r.get("label", ""))) for r in records]
    valid = sum(bool(c.valid) for c in chem) / len(chem)
    ik = sum(bool(c.inchikey) for c in chem) / len(chem)
    out = []
    if valid < 0.995:
        out.append({"rule": "rdkit_valid_rate", "detail": f"{valid:.4f} < 0.995", "severity": "hard"})
    if ik < 0.995:
        out.append({"rule": "inchikey_rate", "detail": f"{ik:.4f} < 0.995", "severity": "hard"})
    return out


def _enrich_scaffold(r: dict) -> dict:
    if not r.get("scaffold_hash") and r.get("label"):
        scaf = murcko_scaffold(str(r["label"])) or ""
        r["scaffold_hash"] = hashlib.sha1(scaf.encode()).hexdigest()[:16]  # noqa: S324 - 非安全用途
    return r


_MOCK_SMILES = [
    "CC(=O)Oc1ccccc1C(=O)O",            # aspirin
    "Cn1cnc2c1c(=O)n(C)c(=O)n2C",       # caffeine
    "CC(C)Cc1ccc(cc1)C(C)C(=O)O",       # ibuprofen
    "CC(=O)Nc1ccc(O)cc1",               # paracetamol
    "c1ccccc1",                         # benzene
    "OC[C@H]1OC(O)[C@H](O)[C@@H](O)[C@@H]1O",  # glucose
    "C1CC",                             # 非法（未闭环）：用于演示复核队列
]


class OcsrPlugin(TaskPlugin):
    task_type = "ocsr"

    def data_builder(self, spec, loader=None):
        return GroupSplitDataBuilder(spec.data.group_key, spec.data.ratios, loader=loader, enrich=_enrich_scaffold)

    def data_checks(self):
        return [_ocsr_data_checks]

    def dataset_enrich(self, spec, record):
        """label = 规范 SMILES；补 inchikey（泄漏键）与 scaffold_hash（分组键，FR-DATA-03）。"""
        smiles = str((record.get("payload") or {}).get("smiles", ""))
        chem = analyze_smiles(smiles)
        record["label"] = chem.canonical or smiles
        record.setdefault("inchikey", chem.inchikey)
        record["rdkit_valid"] = bool(chem.valid)
        return _enrich_scaffold(record)

    def label_key(self, spec, payload):
        smiles = str(payload.get("smiles", ""))
        return analyze_smiles(smiles).canonical or smiles

    def evaluator(self, spec):
        return OcsrEvaluator(spec)

    def exporter(self, spec):
        return OcsrExporter(spec)

    def gate_suite(self, spec):
        return ExpressionGateSuite(spec, self.evaluator(spec))

    def postprocessor(self, spec):
        return OcsrPostprocessor(spec)

    def ui_renderer(self, spec):
        return MoleculeRenderer()

    def serving(self, spec):
        return OcsrServing(spec)

    def label_schema(self, spec):
        return spec.output.label_schema or {
            "type": "object", "required": ["smiles"], "additionalProperties": False,
            "properties": {"smiles": {"type": "string", "minLength": 1, "maxLength": 2048},
                           "note": {"type": "string", "maxLength": 1000}},
        }

    def mock_infer(self, spec, triton_name, inputs):
        stage = spec.runtime.stage_of(triton_name)
        if stage == "detector":
            arr = np.ascontiguousarray(inputs["image"])
            seed = int.from_bytes(hashlib.sha256(arr.tobytes()).digest()[:4], "big")
            n = 1 + seed % 2
            boxes = [[0.05, 0.05, 0.48, 0.6, 0.97], [0.52, 0.3, 0.95, 0.92, 0.91]][:n]
            return {"boxes": np.asarray([boxes], dtype=np.float32)}
        if stage == "encoder":
            arr = np.ascontiguousarray(inputs["image"])
            feats = np.zeros((arr.shape[0], 4, 8), dtype=np.float16)
            for i in range(arr.shape[0]):
                h = int.from_bytes(hashlib.sha256(arr[i].tobytes()).digest()[:4], "big")
                feats[i, 0, 0] = (h % 10_000) / 10_000
            return {"features": feats}
        if stage == "decoder":
            feats = np.asarray(inputs["features"], dtype=np.float32)
            n = feats.shape[0]
            max_len = 64
            tokens = np.zeros((n, max_len), dtype=np.int32)
            lengths = np.zeros((n, 1), dtype=np.int32)
            scores = np.zeros((n, 1), dtype=np.float32)
            for i in range(n):
                k = int(round(float(feats[i, 0, 0]) * 10_000))
                smiles = _MOCK_SMILES[k % len(_MOCK_SMILES)]
                ids = encode_smiles(smiles)
                tokens[i, : len(ids)] = ids
                lengths[i, 0] = len(ids)
                conf = 0.6 + 0.39 * ((k * 7919) % 100) / 100
                scores[i, 0] = math.log(conf)
            return {"tokens": tokens, "length": lengths, "score": scores}
        raise KeyError(f"mock has no stage {stage}")

    def export_formats(self):
        return ["jsonl", "csv", "sdf"]

    def export_rows(self, rows, fmt):
        if fmt == "jsonl":
            return rows_to_jsonl(rows), "application/x-ndjson"
        if fmt == "csv":
            cols = ["item_id", "job_id", "page_no", "smiles", "smiles_canonical", "inchikey", "confidence",
                    "valid", "bbox", "model_version", "warnings"]
            return rows_to_csv(rows, cols), "text/csv"
        if fmt == "sdf":
            parts = []
            for r in rows:
                block = to_molblock(r.get("smiles_canonical") or r.get("smiles", ""))
                if block is None:
                    continue
                props = "".join(f">  <{k}>\n{r.get(k)}\n\n" for k in ("item_id", "inchikey", "confidence",
                                                                      "model_version") if r.get(k) is not None)
                parts.append(f"{block}\n{props}$$$$\n")
            return "".join(parts).encode(), "chemical/x-mdl-sdfile"
        raise ValueError(f"unsupported export format {fmt}")


plugin = OcsrPlugin()
