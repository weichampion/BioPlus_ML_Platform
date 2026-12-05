"""WebDataset 分片（SPEC §7.3 pack 阶段 / §7.1 gold-datasets）。

每个样本两条 tar 成员：`{item_id}.png`（图像字节）与 `{item_id}.json`（标签 + 元数据）。
成员按 item_id 排序、mtime/uid 固定为 0 → 同样输入产出字节完全相同的 shard（内容哈希可复现）。
"""

from __future__ import annotations

import hashlib
import io
import json
import tarfile
from collections.abc import Iterable, Iterator


def write_shard(samples: Iterable[tuple[str, bytes, dict]]) -> tuple[bytes, int]:
    """samples: (item_id, image_bytes, meta) → (tar 字节, 样本数)。"""
    buf = io.BytesIO()
    n = 0
    with tarfile.open(fileobj=buf, mode="w", format=tarfile.USTAR_FORMAT) as tar:
        for item_id, image, meta in sorted(samples, key=lambda s: s[0]):
            for name, data in ((f"{item_id}.png", image),
                               (f"{item_id}.json", json.dumps(meta, sort_keys=True, ensure_ascii=False).encode())):
                info = tarfile.TarInfo(name)
                info.size = len(data)
                info.mtime = 0
                info.uid = info.gid = 0
                info.uname = info.gname = ""
                info.mode = 0o644
                tar.addfile(info, io.BytesIO(data))
            n += 1
    return buf.getvalue(), n


def read_shard(data: bytes) -> Iterator[tuple[str, bytes, dict]]:
    pending: dict[str, dict] = {}
    with tarfile.open(fileobj=io.BytesIO(data), mode="r") as tar:
        for m in tar.getmembers():
            if not m.isfile():
                continue
            stem, _, ext = m.name.rpartition(".")
            payload = tar.extractfile(m).read()
            entry = pending.setdefault(stem, {})
            entry[ext] = payload
            if "png" in entry and "json" in entry:
                yield stem, entry["png"], json.loads(entry["json"])
                pending.pop(stem)


def shard_sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()
