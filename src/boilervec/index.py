"""The durable index: HNSW search plus a write-ahead log and snapshots.

Every change is written to the WAL and fsynced before it touches the
in-memory graph, so anything ``upsert`` reported as done survives a crash.
On open, the index loads the newest snapshot and replays the WAL records
that came after it.

Compaction keeps the WAL from growing forever: it writes a snapshot that
covers every logged change, then empties the log. It runs automatically when
the log passes ``compact_wal_bytes`` and can be called directly.
"""

import fcntl
import json
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from types import TracebackType
from typing import Any, Self

from numpy.typing import ArrayLike

from boilervec import snapshot
from boilervec.distance import Metric, as_vector, prepare
from boilervec.hnsw import HNSWIndex
from boilervec.wal import RecordKind, WalRecord, WriteAheadLog

WAL_FILE = "wal.log"
SNAPSHOT_FILE = "index.snap"
LOCK_FILE = "lock"
BATCH_SIZE = 100
DEFAULT_COMPACT_WAL_BYTES = 64 * 1024 * 1024

Meta = Mapping[str, Any]


@dataclass(frozen=True)
class Item:
    """One thing to upsert: a unique key, its vector, and JSON metadata."""

    key: str
    vector: ArrayLike
    meta: Meta | None = None


@dataclass(frozen=True)
class SearchResult:
    key: str
    distance: float
    meta: dict[str, Any]


@dataclass(frozen=True)
class UpsertResult:
    inserted: int = 0
    updated: int = 0
    unchanged: int = 0


def _encode_meta(meta: Meta | None) -> bytes:
    return json.dumps(meta or {}, sort_keys=True, separators=(",", ":")).encode()


class Index:
    """A crash-safe vector index stored in one directory.

    Keys are strings. Upserting a key that already exists keeps its vector
    (HNSW graphs do not support moving a node) and only replaces its
    metadata if the metadata changed.
    """

    def __init__(
        self,
        path: Path | str,
        dim: int,
        metric: Metric | str = Metric.COSINE,
        *,
        m: int = 16,
        ef_construction: int = 100,
        ef_search: int = 50,
        seed: int = 0,
        compact_wal_bytes: int | None = DEFAULT_COMPACT_WAL_BYTES,
    ) -> None:
        self.path = Path(path)
        self.compact_wal_bytes = compact_wal_bytes
        self.path.mkdir(parents=True, exist_ok=True)
        self._lock = open(self.path / LOCK_FILE, "w")
        try:
            fcntl.flock(self._lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            self._lock.close()
            msg = f"{self.path} is already open in another process"
            raise RuntimeError(msg) from exc

        self._keys: list[str] = []
        self._metas: list[bytes] = []
        self._snapshot_seq = 0
        snap_path = self.path / SNAPSHOT_FILE
        if snap_path.exists():
            snap = snapshot.load(snap_path)
            if snap.dim != dim or snap.metric != Metric(metric):
                self._lock.close()
                raise ValueError(
                    f"index at {self.path} is {snap.metric} with dim {snap.dim}"
                )
            p = snap.params
            self._hnsw = HNSWIndex(
                dim,
                snap.metric,
                m=p.m,
                ef_construction=p.ef_construction,
                ef_search=p.ef_search,
                seed=p.seed,
            )
            self._hnsw.restore(
                snap.vectors, snap.levels, snap.links, snap.entry_point, snap.max_level
            )
            self._keys = snap.keys
            self._metas = snap.metas
            self._snapshot_seq = snap.last_seq
        else:
            self._hnsw = HNSWIndex(
                dim,
                metric,
                m=m,
                ef_construction=ef_construction,
                ef_search=ef_search,
                seed=seed,
            )
        self._slots = {key: slot for slot, key in enumerate(self._keys)}
        self._seq = self._snapshot_seq

        self._wal = WriteAheadLog(self.path / WAL_FILE)
        replayed = stale = 0
        for record in self._wal.replay():
            replayed += 1
            if record.seq > self._snapshot_seq:
                self._apply(record)
            else:
                stale += 1
        if replayed and stale == replayed:
            # A compaction wrote its snapshot but crashed before emptying the
            # log. Everything in the log is already in the snapshot.
            self._wal.reset()

    # ----- reading ----------------------------------------------------------

    @property
    def dim(self) -> int:
        return self._hnsw.dim

    @property
    def metric(self) -> Metric:
        return self._hnsw.metric

    @property
    def wal_bytes(self) -> int:
        """Size of the write-ahead log on disk."""
        return self._wal.size()

    @property
    def last_seq(self) -> int:
        """Sequence number of the newest durable change."""
        return self._seq

    def __len__(self) -> int:
        return len(self._keys)

    def __contains__(self, key: object) -> bool:
        return key in self._slots

    def get(self, key: str) -> dict[str, Any]:
        """Return a key's metadata; raises ``KeyError`` if it is missing."""
        meta: dict[str, Any] = json.loads(self._metas[self._slots[key]])
        return meta

    def keys(self) -> list[str]:
        return list(self._keys)

    def search(
        self, query: ArrayLike, k: int = 10, ef: int | None = None
    ) -> list[SearchResult]:
        """Return up to ``k`` nearest keys, closest first."""
        return [
            SearchResult(self._keys[slot], dist, json.loads(self._metas[slot]))
            for slot, dist in self._hnsw.search(query, k, ef)
        ]

    # ----- writing ----------------------------------------------------------

    def upsert(self, items: Iterable[Item]) -> UpsertResult:
        """Add new keys and refresh metadata of existing ones.

        Items are logged in batches of up to 100 with one fsync per batch.
        When this returns, every change is durable.
        """
        inserted = updated = unchanged = 0
        batch: list[WalRecord] = []
        pending: dict[str, bytes] = {}  # key -> metadata after this batch

        def flush() -> None:
            if batch:
                self._wal.append(batch)
                for record in batch:
                    self._apply(record)
                batch.clear()
                pending.clear()

        for item in items:
            meta = _encode_meta(item.meta)
            current = pending.get(item.key)
            if current is None and item.key in self._slots:
                current = self._metas[self._slots[item.key]]
            if current is None:
                vector = as_vector(item.vector, self.dim)
                prepare(vector, self.dim, self.metric)  # reject before logging
                kind, vec, inserted = RecordKind.INSERT, vector, inserted + 1
            elif current != meta:
                kind, vec, updated = RecordKind.SET_META, None, updated + 1
            else:
                unchanged += 1
                continue
            self._seq += 1
            batch.append(WalRecord(self._seq, kind, item.key, meta, vec))
            pending[item.key] = meta
            if len(batch) == BATCH_SIZE:
                flush()
        flush()
        if (
            self.compact_wal_bytes is not None
            and self.wal_bytes > self.compact_wal_bytes
        ):
            self.compact()
        return UpsertResult(inserted, updated, unchanged)

    def _apply(self, record: WalRecord) -> None:
        if record.kind is RecordKind.INSERT:
            if record.key in self._slots or record.vector is None:
                raise ValueError(f"bad INSERT record for {record.key!r}")
            slot = self._hnsw.add(record.vector)
            self._keys.append(record.key)
            self._metas.append(record.meta)
            self._slots[record.key] = slot
        else:
            self._metas[self._slots[record.key]] = record.meta
        self._seq = record.seq

    # ----- snapshots and lifecycle ------------------------------------------

    def save_snapshot(self) -> None:
        """Write every change so far into a new snapshot file."""
        h = self._hnsw
        snapshot.save(
            self.path / SNAPSHOT_FILE,
            snapshot.Snapshot(
                metric=h.metric,
                dim=h.dim,
                params=h.params,
                last_seq=self._seq,
                vectors=h.vectors,
                levels=h.levels,
                links=h.links,
                entry_point=h.entry_point,
                max_level=h.max_level,
                keys=self._keys,
                metas=self._metas,
            ),
        )
        self._snapshot_seq = self._seq

    def compact(self) -> None:
        """Fold the whole WAL into a fresh snapshot, then empty the WAL.

        The order makes it crash-safe: until the new snapshot is durably in
        place, the old snapshot plus the full log still describe everything.
        After that, any leftover log records are older than the snapshot and
        replay skips them.
        """
        self.save_snapshot()
        self._wal.reset()

    def close(self) -> None:
        self._wal.close()
        self._lock.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.close()
