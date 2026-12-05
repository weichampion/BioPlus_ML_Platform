"""制品打包 / 校验 / 签名 / 上传（SPEC §9.1）。

目录契约：
    models/{task_type}/{model}/{semantic_version}/
    ├── manifest.yaml            schema_version 3
    ├── manifest.sig             cosign（生产）/ HMAC（dev）签名，签的是 manifest.yaml 原始字节
    ├── model_card.md / preprocess.yaml / postprocess.yaml / tokenizer/vocab.json（如适用）
    ├── {stage}/model.onnx | model.pt | model.py
    ├── {stage}/arch/sm_75/model_fp16.plan, {stage}/arch/sm_86/model_fp16.plan（runtime=trt）
    └── gates/{layer}.json       门禁报告（打包之后由 Gate Job 写入，绑定 manifest hash）

FR-REL-07：manifest 记录每个文件 sha256，部署前校验；FR-REL-08：未签名/验签失败拒绝加载。
"""

from __future__ import annotations

import hashlib
import hmac
import os
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import yaml
from biopulse_core.storage import download_prefix

MODEL_FILES = ("model.onnx", "model.pt", "model.py", "model.plan", "model.savedmodel")
TRT_ARCHES = ("sm_75", "sm_86")
DEFAULT_GPU_MEM_MB = 2000
DEFAULT_ENV = {"cuda": "12.2", "tensorrt": "8.6.1", "triton": "24.05", "torch": "2.3.1"}


class ArtifactError(RuntimeError):
    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ---------------------------------------------------------------------------
# 签名
# ---------------------------------------------------------------------------
class Signer(Protocol):
    kind: str

    def sign(self, data: bytes) -> str: ...
    def verify(self, data: bytes, signature: str) -> bool: ...


class HmacSigner:
    """开发环境签名；生产必须用 CosignSigner（SPEC §14.2）。"""

    kind = "hmac-sha256"

    def __init__(self, secret: str) -> None:
        self.secret = secret.encode()

    def sign(self, data: bytes) -> str:
        return hmac.new(self.secret, data, hashlib.sha256).hexdigest()

    def verify(self, data: bytes, signature: str) -> bool:
        return hmac.compare_digest(self.sign(data), signature.strip())


class CosignSigner:  # pragma: no cover - 需要 cosign 二进制与密钥
    kind = "cosign"

    def __init__(self, key_ref: str = "env://COSIGN_PRIVATE_KEY", pub_ref: str = "env://COSIGN_PUBLIC_KEY") -> None:
        self.key_ref, self.pub_ref = key_ref, pub_ref

    def sign(self, data: bytes) -> str:
        with tempfile.NamedTemporaryFile() as f:
            f.write(data)
            f.flush()
            out = subprocess.run(["cosign", "sign-blob", "--yes", "--key", self.key_ref, f.name],
                                 check=True, capture_output=True, text=True)
        return out.stdout.strip()

    def verify(self, data: bytes, signature: str) -> bool:
        with tempfile.TemporaryDirectory() as d:
            blob, sig = Path(d) / "blob", Path(d) / "sig"
            blob.write_bytes(data)
            sig.write_text(signature, encoding="utf-8")
            res = subprocess.run(["cosign", "verify-blob", "--key", self.pub_ref, "--signature", str(sig), str(blob)],
                                 capture_output=True, text=True)
        return res.returncode == 0


def make_signer() -> Signer:
    if os.environ.get("ARTIFACT_SIGNER", "hmac") == "cosign":
        return CosignSigner()
    return HmacSigner(os.environ.get("ARTIFACT_HMAC_SECRET", os.environ.get("INTERNAL_TOKEN", "dev-signing-key")))


# ---------------------------------------------------------------------------
# 打包
# ---------------------------------------------------------------------------
@dataclass
class PackagedArtifact:
    root: Path
    manifest: dict
    manifest_sha256: str
    rel_path: str          # {task_type}/{model}/{semantic_version}


def _source_dir(source_uri: str, store=None, staging: Path | None = None) -> Path:
    """训练导出目录：本地路径，或对象存储前缀（s3:// / local://，训练写在 mlflow 桶，FR-TRAIN-03）。"""
    if source_uri.startswith(("s3://", "local://")):
        if store is None or staging is None:
            raise ArtifactError("UNSUPPORTED_SOURCE", f"object store not configured for {source_uri}")
        if staging.exists():
            shutil.rmtree(staging)
        if download_prefix(store, source_uri, staging) == 0:
            raise ArtifactError("SOURCE_MISSING", f"no objects under {source_uri}")
        return staging
    if "://" in source_uri:
        raise ArtifactError("UNSUPPORTED_SOURCE", f"unsupported source scheme: {source_uri}")
    p = Path(source_uri)
    if not p.is_dir():
        raise ArtifactError("SOURCE_MISSING", f"source dir not found: {source_uri}")
    return p


class ArtifactBuilder:
    def __init__(self, work_root: Path, signer: Signer, store=None, bucket: str = "models") -> None:
        self.work_root = Path(work_root)
        self.signer = signer
        self.store = store
        self.bucket = bucket

    def artifact_root(self, rel: dict) -> Path:
        return self.work_root / rel["task_type"] / rel["model"] / rel["semantic_version"]

    def package(self, rel: dict) -> PackagedArtifact:
        src = _source_dir(rel["source_uri"], self.store, self.work_root / "_sources" / rel["release_id"])
        root = self.artifact_root(rel)
        if (root / "manifest.yaml").exists():
            existing = yaml.safe_load((root / "manifest.yaml").read_text(encoding="utf-8"))
            if existing.get("release_id") != rel["release_id"]:
                raise ArtifactError("VERSION_EXISTS",
                                    f"{rel['semantic_version']} already packaged by {existing.get('release_id')}")
        if root.exists():
            shutil.rmtree(root)          # 同一 release 重入：确定性重建（FR-REL-01）
        root.mkdir(parents=True)
        for p in src.rglob("*"):
            if p.is_file() and p.parts[len(src.parts)] != "gates":
                dst = root / p.relative_to(src)
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(p, dst)

        problems = self._check_layout(root, rel)
        if problems:
            raise ArtifactError("ARTIFACT_INCOMPLETE", "; ".join(problems))

        manifest = self._manifest(root, rel)
        raw = yaml.safe_dump(manifest, sort_keys=False, allow_unicode=True).encode()
        (root / "manifest.yaml").write_bytes(raw)
        (root / "manifest.sig").write_text(self.signer.sign(raw), encoding="utf-8")
        rel_path = f"{rel['task_type']}/{rel['model']}/{rel['semantic_version']}"
        return PackagedArtifact(root, manifest, hashlib.sha256(raw).hexdigest(), rel_path)

    def _check_layout(self, root: Path, rel: dict) -> list[str]:
        problems = []
        for m in rel["models"]:
            stage_dir = root / m["stage"]
            if not stage_dir.is_dir():
                problems.append(f"missing stage dir {m['stage']}/")
                continue
            if not any((stage_dir / f).exists() for f in MODEL_FILES):
                problems.append(f"{m['stage']}/ has none of {MODEL_FILES}")
            # SPEC §9.8：TRT 发布不允许单架构 engine
            if rel["runtime"] == "trt" and (stage_dir / "model.onnx").exists():
                for arch in TRT_ARCHES:
                    if not (stage_dir / "arch" / arch / "model_fp16.plan").exists():
                        problems.append(f"{m['stage']}/arch/{arch}/model_fp16.plan missing (single-arch not allowed)")
        return problems

    def _manifest(self, root: Path, rel: dict) -> dict:
        def files_under(prefix: Path) -> list[dict]:
            return [{"path": str(p.relative_to(root)), "sha256": sha256_file(p)}
                    for p in sorted(prefix.rglob("*")) if p.is_file()]

        stages = {m["stage"] for m in rel["models"]}
        shared = [{"path": str(p.relative_to(root)), "sha256": sha256_file(p)} for p in sorted(root.rglob("*"))
                  if p.is_file() and p.relative_to(root).parts[0] not in stages
                  and p.name not in ("manifest.yaml", "manifest.sig")]
        resources = {}
        if (root / "resources.yaml").exists():
            resources = yaml.safe_load((root / "resources.yaml").read_text(encoding="utf-8")) or {}
        gpu_mem = resources.get("gpu_mem_mb", {})
        env = dict(DEFAULT_ENV)
        if (root / "env.yaml").exists():
            env.update(yaml.safe_load((root / "env.yaml").read_text(encoding="utf-8")) or {})
        pre = root / "preprocess.yaml"
        return {
            "schema_version": 3,
            "release_id": rel["release_id"],
            "task_type": rel["task_type"],
            "task_name": rel["task_name"],
            "model": rel["model"],
            "semantic_version": rel["semantic_version"],
            "runtime": rel["runtime"],
            "models": [
                {"stage": m["stage"], "triton_name": m["triton_name"], "triton_version": int(m["triton_version"]),
                 "files": files_under(root / m["stage"])}
                for m in rel["models"]
            ],
            "files": shared,
            "training": {"run_id": rel["training_run_id"], "mlflow_run_id": rel["mlflow_run_id"],
                         "dataset_version": rel["dataset_version"], "git_sha": rel["git_sha"],
                         "image_digest": rel.get("image_digest", "")},
            "env": env,
            "preprocess": {"package": "biopulse-chem-ops", "sha256": sha256_file(pre) if pre.exists() else None},
            "resources": {
                "gpu_mem_mb": {m["stage"]: int(gpu_mem.get(m["stage"], DEFAULT_GPU_MEM_MB)) for m in rel["models"]},
                "load_seconds": resources.get("load_seconds", {}),
            },
            "signature": {"type": self.signer.kind, "file": "manifest.sig"},
        }

    # ------------------------------------------------------------------ 校验
    def verify(self, root: Path, expected_manifest_sha256: str | None = None) -> list[str]:
        problems: list[str] = []
        mpath = root / "manifest.yaml"
        if not mpath.exists():
            return ["manifest_missing"]
        raw = mpath.read_bytes()
        if expected_manifest_sha256 and hashlib.sha256(raw).hexdigest() != expected_manifest_sha256:
            problems.append("manifest_hash_mismatch")
        sig = root / "manifest.sig"
        if not sig.exists():
            problems.append("unsigned")
        elif not self.signer.verify(raw, sig.read_text(encoding="utf-8")):
            problems.append("signature_invalid")
        manifest = yaml.safe_load(raw)
        entries = list(manifest.get("files", []))
        for m in manifest.get("models", []):
            entries.extend(m.get("files", []))
        for item in entries:
            p = root / item["path"]
            if not p.is_file():
                problems.append(f"missing:{item['path']}")
            elif sha256_file(p) != item["sha256"]:
                problems.append(f"hash:{item['path']}")
        return problems

    def upload(self, art: PackagedArtifact) -> str:
        """上传到 `models` 桶，同名不同内容拒绝覆盖（FR-DATA-01 / 对象锁）。"""
        if self.store is None:
            return f"file://{art.root}"
        for p in sorted(art.root.rglob("*")):
            if p.is_file() and p.relative_to(art.root).parts[0] != "gates":
                self.store.put_bytes(self.bucket, f"{art.rel_path}/{p.relative_to(art.root)}", p.read_bytes())
        return self.store.uri(self.bucket, art.rel_path)


def load_manifest(root: Path) -> dict:
    return yaml.safe_load((root / "manifest.yaml").read_text(encoding="utf-8"))
