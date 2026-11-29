"""Binary snapshots of a whole index.

Layout (little-endian)::

    header    magic "BVEC", version, metric, dim, HNSW params, seed, count,
              entry point, max level, last WAL sequence number
    vectors   count * dim float32
    levels    count uint8
    links     per node, per layer: u16 n, then n u32 slots
    keys      per node: u16 length + UTF-8 key, u32 length + metadata bytes
    trailer   u32 CRC32 of everything above

A custom binary format instead of pickle or JSON: pickle can run arbitrary
code when loaded, and JSON would store 4-byte floats as long decimal strings.
Vectors are written as one raw block, so loading them is a single copy.

A snapshot is written to a temporary file, flushed to disk, then renamed over
the old one with ``os.replace``. A crash at any point leaves either the old
snapshot or the new one, never a mix.
"""

import os
import struct
import zlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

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
    params = snap.params
    buf = bytearray(
        _HEADER.pack(
            MAGIC,
            VERSION,
            _METRIC_CODES[snap.metric],
            snap.dim,
            params.m,
            params.ef_construction,
            params.ef_search,
            params.seed,
            count,
            -1 if snap.entry_point is None else snap.entry_point,
            snap.max_level,
            snap.last_seq,
        )
    )
    buf += np.ascontiguousarray(snap.vectors, dtype="<f4").tobytes()
    buf += np.asarray(snap.levels, dtype=np.uint8).tobytes()
    for layers in snap.links:
        for links in layers:
            buf += _U16.pack(len(links))
            buf += np.asarray(links, dtype="<u4").tobytes()
    for key, meta in zip(snap.keys, snap.metas, strict=True):
        raw_key = key.encode("utf-8")
        buf += _U16.pack(len(raw_key)) + raw_key + _U32.pack(len(meta)) + meta
    buf += _U32.pack(zlib.crc32(buf))
    return bytes(buf)


@dataclass(frozen=True)
class _Header:
    metric: Metric
    dim: int
    params: HNSWParams
    count: int
    entry_point: int | None
    max_level: int
    last_seq: int


class _Reader:
    """Reads consecutive fields from a byte string, tracking the position."""

    def __init__(self, data: bytes) -> None:
        self._data = data
        self.offset = 0

    def unpack(self, layout: struct.Struct) -> tuple[Any, ...]:
        values = layout.unpack_from(self._data, self.offset)
        self.offset += layout.size
        return values

    def take(self, size: int) -> bytes:
        chunk = self._data[self.offset : self.offset + size]
        if len(chunk) != size:
            raise SnapshotError("snapshot ends in the middle of a field")
        self.offset += size
        return chunk

    def array(self, dtype: str, count: int) -> NDArray[Any]:
        width = np.dtype(dtype).itemsize
        return np.frombuffer(self.take(width * count), dtype=dtype)

    def at_end(self) -> bool:
        return self.offset == len(self._data)


def decode(data: bytes) -> Snapshot:
    """Parse and verify a snapshot; raises ``SnapshotError`` if it is damaged."""
    if len(data) < _HEADER.size + _U32.size:
        raise SnapshotError("file is too short")
    body, (crc,) = data[:-4], _U32.unpack(data[-4:])
    # Check the checksum before trusting any length field inside the file.
    if zlib.crc32(body) != crc:
        raise SnapshotError("checksum mismatch")
    reader = _Reader(body)
    try:
        header = _read_header(reader)
        count, dim = header.count, header.dim
        vectors = reader.array("<f4", count * dim).astype(np.float32)
        levels = reader.array("u1", count).astype(int).tolist()
        links = [_read_links(reader, level) for level in levels]
        keys, metas = _read_keys(reader, count)
    except (struct.error, ValueError, UnicodeDecodeError) as exc:
        raise SnapshotError(f"damaged snapshot body: {exc}") from exc
    if not reader.at_end():
        raise SnapshotError("unexpected bytes after the last record")
    return Snapshot(
        metric=header.metric,
        dim=dim,
        params=header.params,
        last_seq=header.last_seq,
        vectors=vectors.reshape(count, dim),
        levels=levels,
        links=links,
        entry_point=header.entry_point,
        max_level=header.max_level,
        keys=keys,
        metas=metas,
    )


def _read_header(reader: _Reader) -> _Header:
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
    ) = reader.unpack(_HEADER)
    if magic != MAGIC:
        raise SnapshotError("not a BoilerVec snapshot")
    if version != VERSION:
        raise SnapshotError(f"unsupported snapshot version {version}")
    if metric_code not in _METRICS:
        raise SnapshotError(f"unknown metric code {metric_code}")
    return _Header(
        metric=_METRICS[metric_code],
        dim=dim,
        params=HNSWParams(m, ef_construction, ef_search, seed),
        count=count,
        entry_point=None if entry < 0 else entry,
        max_level=max_level,
        last_seq=last_seq,
    )


def _read_links(reader: _Reader, level: int) -> list[list[int]]:
    """One node's neighbor lists, for layers 0 through ``level``."""
    layers: list[list[int]] = []
    for _ in range(level + 1):
        (n,) = reader.unpack(_U16)
        layers.append(reader.array("<u4", n).tolist())
    return layers


def _read_keys(reader: _Reader, count: int) -> tuple[list[str], list[bytes]]:
    keys: list[str] = []
    metas: list[bytes] = []
    for _ in range(count):
        (key_len,) = reader.unpack(_U16)
        keys.append(reader.take(key_len).decode("utf-8"))
        (meta_len,) = reader.unpack(_U32)
        metas.append(reader.take(meta_len))
    return keys, metas


def save(path: Path, snap: Snapshot) -> None:
    """Atomically replace ``path`` with ``snap``."""
    temp_path = path.with_name(path.name + ".tmp")
    with open(temp_path, "wb") as f:
        f.write(encode(snap))
        f.flush()
        os.fsync(f.fileno())
    os.replace(temp_path, path)
    # The rename lives in the directory entry, so the directory must be
    # fsynced too, or a power cut could forget the rename.
    fsync_dir(path.parent)


def load(path: Path) -> Snapshot:
    return decode(path.read_bytes())
