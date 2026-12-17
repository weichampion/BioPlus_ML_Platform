"""对象存储抽象（SPEC §7.1）。

- 生产：MinIO（S3 协议，boto3），预签名 URL 直传（SPEC §2.1：前端只允许预签名 URL）；
- 本地：文件系统实现，预签名 URL 指向 API 的 dev 端点，用 HMAC 签名防篡改。

FR-DATA-01：对象内容寻址（sha256），禁止同名覆盖不同内容。
"""

from __future__ import annotations

import hashlib
import hmac
import time
from pathlib import Path
from typing import Protocol
from urllib.parse import quote

BUCKETS = (
    "bronze", "silver-pages", "silver-items", "gold-datasets", "gold-predictions",
    "models", "mlflow", "backups", "uploads",
)


class ObjectExistsError(RuntimeError):
    """同名对象已存在且内容不同（FR-DATA-01）。"""


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def content_key(sha256: str, ext: str = "", prefix: str = "") -> str:
    ext = ext if not ext or ext.startswith(".") else f".{ext}"
    base = f"sha256/{sha256[:2]}/{sha256[2:4]}/{sha256}{ext}"
    return f"{prefix.strip('/')}/{base}" if prefix else base


class ObjectStore(Protocol):
    def put_bytes(self, bucket: str, key: str, data: bytes, *, overwrite: bool = False,
                  content_type: str = "application/octet-stream") -> str: ...
    def get_bytes(self, bucket: str, key: str) -> bytes: ...
    def exists(self, bucket: str, key: str) -> bool: ...
    def size(self, bucket: str, key: str) -> int: ...
    def presign_put(self, bucket: str, key: str, expires: int = 900,
                    content_type: str = "application/octet-stream") -> dict: ...
    def presign_get(self, bucket: str, key: str, expires: int = 900) -> str: ...
    def uri(self, bucket: str, key: str) -> str: ...
    def list_prefix(self, bucket: str, prefix: str) -> list[str]: ...
    def delete_prefix(self, bucket: str, prefix: str) -> int: ...


def put_content_addressed(store: ObjectStore, bucket: str, data: bytes, ext: str = "",
                          prefix: str = "") -> tuple[str, str]:
    """按 sha256 存放；重复内容直接复用（幂等）。返回 (key, sha256)。"""
    digest = sha256_bytes(data)
    key = content_key(digest, ext, prefix)
    if not store.exists(bucket, key):
        store.put_bytes(bucket, key, data)
    return key, digest


def download_prefix(store: ObjectStore, uri: str, dest) -> int:
    """把 `s3://bucket/prefix/` 或 `local://bucket/prefix/` 下的对象镜像到本地目录，返回文件数。"""
    from pathlib import Path as _P  # noqa: PLC0415

    bucket, prefix = parse_uri(uri)
    prefix = prefix.rstrip("/") + "/" if prefix else ""
    n = 0
    for key in store.list_prefix(bucket, prefix):
        target = _P(dest) / key[len(prefix):]
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(store.get_bytes(bucket, key))
        n += 1
    return n


def upload_dir(store: ObjectStore, bucket: str, prefix: str, src) -> str:
    """上传目录到 `{bucket}/{prefix}/...`（同名不同内容拒绝覆盖），返回前缀 URI。"""
    from pathlib import Path as _P  # noqa: PLC0415

    src = _P(src)
    for p in sorted(src.rglob("*")):
        if p.is_file():
            store.put_bytes(bucket, f"{prefix.rstrip('/')}/{p.relative_to(src)}", p.read_bytes())
    return store.uri(bucket, prefix.rstrip("/"))


def parse_uri(uri: str) -> tuple[str, str]:
    """`s3://bucket/key` 或 `local://bucket/key` → (bucket, key)。"""
    for scheme in ("s3://", "local://"):
        if uri.startswith(scheme):
            bucket, _, key = uri[len(scheme):].partition("/")
            return bucket, key
    raise ValueError(f"unsupported object uri: {uri}")


class LocalObjectStore:
    def __init__(self, root: str | Path, *, signing_secret: str = "dev",  # noqa: S107 - 本地实现
                 public_base_url: str = "http://localhost:8080") -> None:
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.secret = signing_secret.encode()
        self.public_base_url = public_base_url.rstrip("/")

    def _path(self, bucket: str, key: str) -> Path:
        if bucket not in BUCKETS:
            raise ValueError(f"unknown bucket {bucket}")
        p = (self.root / bucket / key).resolve()
        if not str(p).startswith(str((self.root / bucket).resolve())):
            raise ValueError("path traversal")
        return p

    def put_bytes(self, bucket, key, data, *, overwrite=False, content_type="application/octet-stream"):
        p = self._path(bucket, key)
        if p.exists() and not overwrite:
            if sha256_bytes(p.read_bytes()) == sha256_bytes(data):
                return self.uri(bucket, key)
            raise ObjectExistsError(f"{bucket}/{key} exists with different content")
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(p.suffix + ".tmp")
        tmp.write_bytes(data)
        tmp.replace(p)
        return self.uri(bucket, key)

    def get_bytes(self, bucket, key):
        p = self._path(bucket, key)
        if not p.exists():
            raise FileNotFoundError(f"{bucket}/{key}")
        return p.read_bytes()

    def exists(self, bucket, key):
        return self._path(bucket, key).exists()

    def size(self, bucket, key):
        return self._path(bucket, key).stat().st_size

    # ---- 预签名（dev）----
    def _sign(self, method: str, bucket: str, key: str, exp: int) -> str:
        msg = f"{method}\n{bucket}\n{key}\n{exp}".encode()
        return hmac.new(self.secret, msg, hashlib.sha256).hexdigest()

    def presign_put(self, bucket, key, expires=900, content_type="application/octet-stream"):
        exp = int(time.time()) + expires
        sig = self._sign("PUT", bucket, key, exp)
        url = f"{self.public_base_url}/dev-objects/{bucket}/{quote(key)}?exp={exp}&sig={sig}"
        return {"url": url, "method": "PUT", "headers": {"Content-Type": content_type}, "expires_at": exp}

    def presign_get(self, bucket, key, expires=900):
        exp = int(time.time()) + expires
        sig = self._sign("GET", bucket, key, exp)
        return f"{self.public_base_url}/dev-objects/{bucket}/{quote(key)}?exp={exp}&sig={sig}"

    def verify_presigned(self, method: str, bucket: str, key: str, exp: int, sig: str) -> bool:
        if exp < time.time():
            return False
        return hmac.compare_digest(self._sign(method, bucket, key, exp), sig)

    def uri(self, bucket, key):
        return f"local://{bucket}/{key}"

    def list_prefix(self, bucket, prefix):
        base = self._path(bucket, "")
        root = self._path(bucket, prefix) if prefix else base
        if root.is_file():
            return [prefix]
        if not root.exists():
            return []
        return sorted(str(p.relative_to(base)) for p in root.rglob("*") if p.is_file() and not p.name.endswith(".tmp"))

    def delete_prefix(self, bucket, prefix):
        keys = self.list_prefix(bucket, prefix)
        for k in keys:
            self._path(bucket, k).unlink(missing_ok=True)
        return len(keys)


class S3ObjectStore:  # pragma: no cover - 需要 MinIO
    def __init__(self, endpoint: str, access_key: str, secret_key: str, bucket_prefix: str = "",
                 public_endpoint: str = "", max_pool_connections: int = 64) -> None:
        import boto3  # noqa: PLC0415
        from botocore.config import Config  # noqa: PLC0415

        cfg = Config(signature_version="s3v4", s3={"addressing_style": "path"},
                     max_pool_connections=max_pool_connections,
                     retries={"max_attempts": 3, "mode": "standard"})
        self.endpoint = endpoint.rstrip("/")
        self.public_endpoint = (public_endpoint or endpoint).rstrip("/")
        self.client = boto3.client("s3", endpoint_url=self.endpoint, aws_access_key_id=access_key,
                                   aws_secret_access_key=secret_key, config=cfg)
        self._presign_client = (self.client if self.public_endpoint == self.endpoint else
                                boto3.client("s3", endpoint_url=self.public_endpoint, aws_access_key_id=access_key,
                                             aws_secret_access_key=secret_key, config=cfg))
        self.prefix = bucket_prefix

    def _b(self, bucket: str) -> str:
        if self.prefix and bucket.startswith(self.prefix):
            return bucket
        return f"{self.prefix}{bucket}"

    def ensure_buckets(self, buckets: tuple[str, ...] = BUCKETS) -> list[str]:
        from botocore.exceptions import ClientError  # noqa: PLC0415

        created = []
        for b in buckets:
            real = self._b(b)
            try:
                self.client.head_bucket(Bucket=real)
            except ClientError:
                self.client.create_bucket(Bucket=real)
                created.append(real)
        return created

    def put_bytes(self, bucket, key, data, *, overwrite=False, content_type="application/octet-stream"):
        if not overwrite and self.exists(bucket, key):
            head = self.client.head_object(Bucket=self._b(bucket), Key=key)
            if head.get("Metadata", {}).get("sha256") != sha256_bytes(data):
                raise ObjectExistsError(f"{bucket}/{key} exists with different content")
            return self.uri(bucket, key)
        self.client.put_object(Bucket=self._b(bucket), Key=key, Body=data, ContentType=content_type,
                               Metadata={"sha256": sha256_bytes(data)})
        return self.uri(bucket, key)

    def get_bytes(self, bucket, key):
        try:
            return self.client.get_object(Bucket=self._b(bucket), Key=key)["Body"].read()
        except self.client.exceptions.NoSuchKey as exc:      # 与 LocalObjectStore 一致：单个源缺失不应让整个构建崩溃
            raise FileNotFoundError(f"{bucket}/{key}") from exc

    def exists(self, bucket, key):
        from botocore.exceptions import ClientError  # noqa: PLC0415

        try:
            self.client.head_object(Bucket=self._b(bucket), Key=key)
            return True
        except ClientError:
            return False

    def size(self, bucket, key):
        return int(self.client.head_object(Bucket=self._b(bucket), Key=key)["ContentLength"])

    def presign_put(self, bucket, key, expires=900, content_type="application/octet-stream"):
        url = self._presign_client.generate_presigned_url(
            "put_object", Params={"Bucket": self._b(bucket), "Key": key, "ContentType": content_type},
            ExpiresIn=expires)
        return {"url": url, "method": "PUT", "headers": {"Content-Type": content_type},
                "expires_at": int(time.time()) + expires}

    def presign_get(self, bucket, key, expires=900):
        return self._presign_client.generate_presigned_url(
            "get_object", Params={"Bucket": self._b(bucket), "Key": key}, ExpiresIn=expires)

    def uri(self, bucket, key):
        return f"s3://{self._b(bucket)}/{key}"

    def list_prefix(self, bucket, prefix):
        keys = []
        for page in self.client.get_paginator("list_objects_v2").paginate(Bucket=self._b(bucket), Prefix=prefix):
            keys.extend(o["Key"] for o in page.get("Contents", []))
        return sorted(keys)

    def delete_prefix(self, bucket, prefix):
        keys = self.list_prefix(bucket, prefix)
        for i in range(0, len(keys), 1000):
            self.client.delete_objects(Bucket=self._b(bucket), Delete={
                "Objects": [{"Key": k} for k in keys[i:i + 1000]], "Quiet": True})
        return len(keys)


def make_object_store(settings, public_base_url: str = "http://localhost:8080") -> ObjectStore:
    import os  # noqa: PLC0415

    if settings.object_store == "s3":
        store = S3ObjectStore(
            settings.minio_endpoint,
            settings.minio_access_key,
            settings.minio_secret_key,
            bucket_prefix=os.environ.get("S3_BUCKET_PREFIX", ""),
            public_endpoint=os.environ.get("S3_PUBLIC_ENDPOINT", ""),
            max_pool_connections=int(os.environ.get("S3_MAX_POOL_CONNECTIONS", "64")),
        )
        if os.environ.get("S3_AUTO_CREATE_BUCKETS", "0") == "1":
            store.ensure_buckets()
        return store
    return LocalObjectStore(settings.object_store_root, signing_secret=settings.internal_token,
                            public_base_url=public_base_url)
