"""Write-ahead log: every change is made durable on disk before it is applied.

File layout: a sequence of records, each framed as::

    length  u32   number of payload bytes
    crc     u32   CRC32 of the payload
    payload       seq (u64), kind (u8), then kind-specific fields

All integers are little-endian. A crash in the middle of a write leaves a
partial or corrupt final record (a "torn tail"). Replay stops at the first
record that is incomplete or fails its checksum and cuts the file back to
the last good record, so new appends never follow garbage.
"""

import os
import struct
import sys
import zlib
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from enum import IntEnum
from pathlib import Path
from typing import BinaryIO

import numpy as np

from boilervec.distance import Vector

_FRAME = struct.Struct("<II")  # length, crc
_HEADER = struct.Struct("<QB")  # seq, kind
_U16 = struct.Struct("<H")
_U32 = struct.Struct("<I")

MAX_RECORD_BYTES = 64 * 1024 * 1024


class RecordKind(IntEnum):
    INSERT = 1  # a new key with its vector and metadata
    SET_META = 2  # replace the metadata of an existing key


@dataclass(frozen=True)
class WalRecord:
    """One logged change. ``vector`` is ``None`` for metadata-only records."""

    seq: int
    kind: RecordKind
    key: str
    meta: bytes
    vector: Vector | None = None


class WalCorruptionError(ValueError):
    """A record's bytes do not decode (used internally during replay)."""


def encode(record: WalRecord) -> bytes:
    """Frame a record: length, CRC32, then the payload."""
    key = record.key.encode("utf-8")
    if len(key) > 0xFFFF:
        raise ValueError("key is longer than 65535 bytes")
    parts = [
        _HEADER.pack(record.seq, record.kind),
        _U16.pack(len(key)),
        key,
        _U32.pack(len(record.meta)),
        record.meta,
    ]
    if record.kind is RecordKind.INSERT:
        if record.vector is None:
            raise ValueError("INSERT records need a vector")
        vector = np.ascontiguousarray(record.vector, dtype="<f4")
        parts += [_U32.pack(len(vector)), vector.tobytes()]
    payload = b"".join(parts)
    if len(payload) > MAX_RECORD_BYTES:
        raise ValueError("record is too large")
    return _FRAME.pack(len(payload), zlib.crc32(payload)) + payload


def decode_payload(payload: bytes) -> WalRecord:
    """Turn a checksum-verified payload back into a record."""
    try:
        seq, kind_value = _HEADER.unpack_from(payload, 0)
        kind = RecordKind(kind_value)
        offset = _HEADER.size
        (key_len,) = _U16.unpack_from(payload, offset)
        offset += _U16.size
        key = payload[offset : offset + key_len].decode("utf-8")
        offset += key_len
        (meta_len,) = _U32.unpack_from(payload, offset)
        offset += _U32.size
        meta = payload[offset : offset + meta_len]
        offset += meta_len
        vector: Vector | None = None
        if kind is RecordKind.INSERT:
            (dim,) = _U32.unpack_from(payload, offset)
            offset += _U32.size
            raw = payload[offset : offset + 4 * dim]
            if len(raw) != 4 * dim:
                raise WalCorruptionError("truncated vector")
            vector = np.frombuffer(raw, dtype="<f4").astype(np.float32)
            offset += 4 * dim
    except (struct.error, ValueError, UnicodeDecodeError) as exc:
        raise WalCorruptionError(str(exc)) from exc
    if offset != len(payload) or len(meta) != meta_len:
        raise WalCorruptionError("payload length mismatch")
    return WalRecord(seq, kind, key, meta, vector)


def scan(data: bytes) -> tuple[list[WalRecord], int]:
    """Decode every intact record; return them and the end of the last one."""
    records: list[WalRecord] = []
    offset = 0
    while offset + _FRAME.size <= len(data):
        length, crc = _FRAME.unpack_from(data, offset)
        start = offset + _FRAME.size
        end = start + length
        if length > MAX_RECORD_BYTES or end > len(data):
            break
        payload = data[start:end]
        if zlib.crc32(payload) != crc:
            break
        try:
            record = decode_payload(payload)
        except WalCorruptionError:
            break
        if records and record.seq <= records[-1].seq:
            break
        records.append(record)
        offset = end
    return records, offset


def fsync_dir(path: Path) -> None:
    """Make a rename or file creation inside ``path`` durable."""
    if sys.platform == "win32":
        return  # Windows can't open a directory as a file, so there is nothing to sync
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


class WriteAheadLog:
    """An append-only log file with group commit.

    ``append`` writes a whole batch with one ``write`` and one ``fsync``, so a
    batch of 100 records costs one trip to the disk instead of 100.
    """

    def __init__(self, path: Path | str) -> None:
        self.path = Path(path)
        created = not self.path.exists()
        self._file: BinaryIO = open(self.path, "ab")
        if created:
            fsync_dir(self.path.parent)

    def replay(self) -> Iterator[WalRecord]:
        """Yield every intact record and cut off any torn tail."""
        data = self.path.read_bytes()
        records, good_end = scan(data)
        if good_end < len(data):
            self._file.truncate(good_end)
            self._file.flush()
            os.fsync(self._file.fileno())
        yield from records

    def append(self, records: Sequence[WalRecord]) -> None:
        """Durably append ``records``; returns only after ``fsync``."""
        if not records:
            return
        self._file.write(b"".join(encode(record) for record in records))
        self._file.flush()
        os.fsync(self._file.fileno())

    def reset(self) -> None:
        """Empty the log once its contents are safe in a snapshot."""
        self._file.truncate(0)
        self._file.flush()
        os.fsync(self._file.fileno())

    def size(self) -> int:
        """Current length of the log file in bytes."""
        return self.path.stat().st_size

    def close(self) -> None:
        self._file.close()
