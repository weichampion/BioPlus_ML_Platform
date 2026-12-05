"""
artifact.py —— 制品目录与 manifest 的构建/校验/上传（契约实现）

职责边界（见 docs/03 §5）：
  - 只做"把 run 的产物变成不可变目录"这件事；
  - 不决定流量、不调 Triton；
  - 重活（ONNX 导出、双架构 TRT）由 K8s Job 完成，本模块负责收口与校验。

实际部署时，package() 由 Builder Job 调用；Controller 只读 manifest。
"""

from __future__ import annotations

import hashlib
import json
import shutil
from dataclasses import dataclass, field
from pathlib import Path

import yaml


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


@dataclass
class BuildSpec:
    release_id: str
    model: str
    semantic_version: str
    mlflow_run_id: str
    dataset_version: str
    dataset_snapshot: int
    git_sha: str
    image_digest: str
    triton_versions: dict[str, int]
    source_dir: Path                 # MLflow artifact 下载目录 / 训练产出
    engine_dir: Path | None = None   # 双架构 engine 目录（可选，缺失则等待 Job）
    artifact_uri: str = ""


@dataclass
class Artifact:
    release_id: str
    root: Path
    manifest: dict = field(default_factory=dict)

    @property
    def manifest_path(self) -> Path:
        return self.root / "manifest.yaml"

    @property
    def manifest_sha256(self) -> str:
        return sha256_file(self.manifest_path)


REQUIRED = [
    "encoder/model.onnx",
    "encoder/arch/sm_75/model_fp16.plan",
    "encoder/arch/sm_86/model_fp16.plan",
    "decoder/model.pt",
    "decoder/decode_config.yaml",
    "tokenizer/vocab.json",
    "preprocess.yaml",
    "postprocess.yaml",
]

OPTIONAL = [
    "detector/model.onnx",
    "detector/arch/sm_75/model_fp16.plan",
    "detector/arch/sm_86/model_fp16.plan",
]


class ArtifactBuilder:
    def __init__(self, workdir: Path, bucket_uri: str):
        self.workdir = workdir
        self.bucket_uri = bucket_uri.rstrip("/")

    def package(self, spec: BuildSpec) -> Artifact:
        root = self.workdir / spec.release_id
        if root.exists():
            shutil.rmtree(root)
        root.mkdir(parents=True)

        self._copy_tree(spec.source_dir, root)
        if spec.engine_dir:
            self._copy_tree(spec.engine_dir, root)

        missing = [p for p in REQUIRED if not (root / p).is_file()]
        if missing:
            raise FileNotFoundError(f"missing required artifact files: {missing}")

        manifest = self._build_manifest(spec, root)
        (root / "manifest.yaml").write_text(yaml.safe_dump(manifest, sort_keys=False, allow_unicode=True))
        return Artifact(release_id=spec.release_id, root=root, manifest=manifest)

    def _copy_tree(self, src: Path, dst: Path) -> None:
        for p in src.rglob("*"):
            if p.is_file():
                target = dst / p.relative_to(src)
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(p, target)

    def _build_manifest(self, spec: BuildSpec, root: Path) -> dict:
        files = []
        for p in sorted(root.rglob("*")):
            if p.is_file() and p.name not in ("manifest.yaml", "manifest.sig"):
                files.append({"path": str(p.relative_to(root)), "sha256": sha256_file(p)})

        return {
            "schema_version": 2,
            "release_id": spec.release_id,
            "model": spec.model,
            "semantic_version": spec.semantic_version,
            "triton_versions": spec.triton_versions,
            "training_run_id": None,
            "mlflow_run_id": spec.mlflow_run_id,
            "dataset": {
                "version": spec.dataset_version,
                "snapshot": spec.dataset_snapshot,
                "split": "scaffold-v2",
            },
            "git_sha": spec.git_sha,
            "image_digest": spec.image_digest,
            "env": {
                "cuda": "12.2",
                "driver": "535.161",
                "tensorrt": "8.6.1",
                "triton": "24.05",
                "torch": "2.3.1",
            },
            "files": files,
            "signature": None,
        }

    def verify(self, root: Path) -> tuple[bool, list[str]]:
        manifest = yaml.safe_load((root / "manifest.yaml").read_text())
        bad = []
        for item in manifest.get("files", []):
            p = root / item["path"]
            if not p.is_file():
                bad.append(f"missing:{item['path']}")
            elif sha256_file(p) != item["sha256"]:
                bad.append(f"hash:{item['path']}")
        return not bad, bad

    def upload(self, artifact: Artifact) -> str:
        """
        生产实现用 mc/rclone/boto3 上传到 MinIO，并开启对象锁。
        这里给出接口，避免把 SDK 细节耦合进控制器。
        """
        uri = f"{self.bucket_uri}/{artifact.release_id}"
        # TODO: aws s3 cp --recursive --metadata ...
        return uri


def load_manifest(root: Path) -> dict:
    return yaml.safe_load((root / "manifest.yaml").read_text())


def manifest_index(manifest: dict) -> dict[str, dict]:
    return {item["path"]: item for item in manifest.get("files", [])}


def assert_report_binds_manifest(report: dict, manifest_sha256: str) -> None:
    """门禁报告必须绑定当前 manifest，防止复用旧报告。"""
    if report.get("artifact_manifest_sha256") != manifest_sha256:
        raise ValueError(
            f"gate report bound to {report.get('artifact_manifest_sha256')} != {manifest_sha256}"
        )
