"""Binary snapshots of a whole index.

Layout (little-endian)::

    header    magic "BVEC", version, metric, dim, HNSW params, seed, count,
              entry point, max level, last WAL sequence number
    vectors   count * dim float32
    levels    count uint8
    links     per node, per layer: u16 n, then n u32 slots
    keys      per node: u16 length + UTF-8 key, u32 length + metadata bytes
    trailer   u32 CRC32 of everything above

A snapshot is written to a temporary file, flushed to disk, then renamed over
the old one with ``os.replace``. A crash at any point leaves either the old
snapshot or the new one, never a mix.
"""

import os
import struct
import zlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from boilervec.distance import Matrix, Metric
from boilervec.hnsw import HNSWParams
from boilervec.wal import fsync_dir

MAGIC = b"BVEC"
VERSION = 1

_HEADER = struct.Struct("<4sHBIIIIQIiiQ")
_METRIC_CODES = {Metric.COSINE: 1, Metric.L2: 2}
_METRICS = {code: metric for metric, code in _METRIC_CODES.items()}
_U16 = struct.Struct("<H")
_U32 = struct.Struct("<I")


class SnapshotError(ValueError):
    """The snapshot file is damaged or in an unknown format."""


@dataclass
class Snapshot:
    metric: Metric
    dim: int
    params: HNSWParams
    last_seq: int
    vectors: Matrix
    levels: list[int]
    links: list[list[list[int]]]
    entry_point: int | None
    max_level: int
    keys: list[str]
    metas: list[bytes]


def encode(snap: Snapshot) -> bytes:
    count = len(snap.keys)
    if not len(snap.vectors) == len(snap.levels) == len(snap.links) == count:
        raise ValueError("snapshot parts have different lengths")
    p = snap.params
    out = bytearray(
        _HEADER.pack(
            MAGIC,
            VERSION,
            _METRIC_CODES[snap.metric],
            snap.dim,
            p.m,
            p.ef_construction,
            p.ef_search,
            p.seed,
            count,
            -1 if snap.entry_point is None else snap.entry_point,
            snap.max_level,
            snap.last_seq,
        )
    )
    out += np.ascontiguousarray(snap.vectors, dtype="<f4").tobytes()
    out += np.asarray(snap.levels, dtype=np.uint8).tobytes()
    for layers in snap.links:
        for links in layers:
            out += _U16.pack(len(links))
            out += np.asarray(links, dtype="<u4").tobytes()
    for key, meta in zip(snap.keys, snap.metas, strict=True):
        raw = key.encode("utf-8")
        out += _U16.pack(len(raw)) + raw + _U32.pack(len(meta)) + meta
    out += _U32.pack(zlib.crc32(out))
    return bytes(out)


def decode(data: bytes) -> Snapshot:
    if len(data) < _HEADER.size + _U32.size:
        raise SnapshotError("file is too short")
    body, (crc,) = data[:-4], _U32.unpack(data[-4:])
    if zlib.crc32(body) != crc:
        raise SnapshotError("checksum mismatch")
    (
        magic,
        version,
        metric_code,
        dim,
        m,
        ef_construction,
        ef_search,
        seed,
        count,
        entry,
        max_level,
        last_seq,
    ) = _HEADER.unpack_from(body, 0)
    if magic != MAGIC:
        raise SnapshotError("not a BoilerVec snapshot")
    if version != VERSION:
        raise SnapshotError(f"unsupported snapshot version {version}")
    if metric_code not in _METRICS:
        raise SnapshotError(f"unknown metric code {metric_code}")
    try:
        offset = _HEADER.size
        nbytes = count * dim * 4
        vectors = (
            np.frombuffer(body, dtype="<f4", count=count * dim, offset=offset)
            .astype(np.float32)
            .reshape(count, dim)
        )
        offset += nbytes
        levels = np.frombuffer(body, dtype=np.uint8, count=count, offset=offset)
        offset += count
        links: list[list[list[int]]] = []
        for level in levels.tolist():
            layers: list[list[int]] = []
            for _ in range(level + 1):
                (n,) = _U16.unpack_from(body, offset)
                offset += _U16.size
                ids = np.frombuffer(body, dtype="<u4", count=n, offset=offset)
                layers.append(ids.tolist())
                offset += 4 * n
            links.append(layers)
        keys: list[str] = []
        metas: list[bytes] = []
        for _ in range(count):
            (key_len,) = _U16.unpack_from(body, offset)
            offset += _U16.size
            keys.append(body[offset : offset + key_len].decode("utf-8"))
            offset += key_len
            (meta_len,) = _U32.unpack_from(body, offset)
            offset += _U32.size
            metas.append(body[offset : offset + meta_len])
            offset += meta_len
    except (struct.error, ValueError, UnicodeDecodeError) as exc:
        raise SnapshotError(f"damaged snapshot body: {exc}") from exc
    if offset != len(body):
        raise SnapshotError("unexpected bytes after the last record")
    return Snapshot(
        metric=_METRICS[metric_code],
        dim=dim,
        params=HNSWParams(m, ef_construction, ef_search, seed),
        last_seq=last_seq,
        vectors=vectors,
        levels=levels.astype(int).tolist(),
        links=links,
        entry_point=None if entry < 0 else entry,
        max_level=max_level,
        keys=keys,
        metas=metas,
    )


def save(path: Path, snap: Snapshot) -> None:
    """Atomically replace ``path`` with ``snap``."""
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as f:
        f.write(encode(snap))
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)
    fsync_dir(path.parent)


def load(path: Path) -> Snapshot:
    return decode(path.read_bytes())
