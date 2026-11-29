"""WAL compaction: fold the log into a snapshot, then empty it, crash-safely."""

import random
import signal
import subprocess
import sys
import textwrap

import numpy as np

from boilervec import HNSWIndex, Index, Item
from boilervec.index import SNAPSHOT_FILE, WAL_FILE

DIM = 8


def vec(i: int) -> np.ndarray:
    return np.random.default_rng(i).standard_normal(DIM).astype(np.float32)


def items(start: int, stop: int, tag: str = "a") -> list[Item]:
    return [Item(f"key{i}", vec(i), {"i": i, "tag": tag}) for i in range(start, stop)]


def test_compact_empties_the_wal_and_keeps_every_key(tmp_path):
    with Index(tmp_path, DIM, compact_wal_bytes=None) as index:
        index.upsert(items(0, 200))
        index.upsert(items(0, 20, tag="b"))
        assert index.wal_bytes > 0
        index.compact()
        assert index.wal_bytes == 0
        index.upsert(items(200, 220))
    with Index(tmp_path, DIM) as index:
        assert len(index) == 220
        assert index.get("key5")["tag"] == "b"
        assert index.search(vec(210), k=1)[0].key == "key210"


def test_wal_stays_bounded_with_automatic_compaction(tmp_path):
    limit = 20_000
    sizes = []
    with Index(tmp_path, DIM, compact_wal_bytes=limit) as index:
        for start in range(0, 2000, 50):
            index.upsert(items(start, start + 50))
            sizes.append(index.wal_bytes)
    assert max(sizes) <= limit
    assert (tmp_path / SNAPSHOT_FILE).exists()
    with Index(tmp_path, DIM) as index:
        assert len(index) == 2000
        assert index.keys() == [f"key{i}" for i in range(2000)]


def test_crash_between_snapshot_and_truncate_is_finished_on_open(tmp_path):
    with Index(tmp_path, DIM, compact_wal_bytes=None) as index:
        index.upsert(items(0, 100))
        index.save_snapshot()  # the first half of compact(), then "crash"
    wal_before = (tmp_path / WAL_FILE).stat().st_size
    assert wal_before > 0
    with Index(tmp_path, DIM) as index:
        assert len(index) == 100  # stale records were skipped, not applied twice
        assert index.wal_bytes == 0  # and the interrupted compaction finished


def test_compacted_index_matches_a_fresh_build(tmp_path):
    reference = HNSWIndex(DIM)
    for i in range(500):
        reference.add(vec(i))
    with Index(tmp_path, DIM, compact_wal_bytes=5_000) as index:
        for start in range(0, 500, 25):
            index.upsert(items(start, start + 25))
    with Index(tmp_path, DIM) as index:
        assert index._hnsw.links == reference.links


WRITER = textwrap.dedent(
    """
    import sys
    import numpy as np
    from boilervec import Index, Item

    def vec(i):
        return np.random.default_rng(i).standard_normal(8).astype(np.float32)

    index = Index(sys.argv[1], 8, compact_wal_bytes=3_000)
    n = len(index)
    while True:
        index.upsert([Item(f"key{i}", vec(i), {"i": i}) for i in range(n, n + 13)])
        n += 13
        print(f"ACK {n}", flush=True)
    """
)


def test_sigkill_during_frequent_compactions_loses_nothing(tmp_path):
    rng = random.Random(42)
    acked = 0
    for _ in range(6):
        proc = subprocess.Popen(
            [sys.executable, "-c", WRITER, str(tmp_path)],
            stdout=subprocess.PIPE,
            text=True,
        )
        assert proc.stdout is not None
        target = rng.randint(1, 30)
        for seen, line in enumerate(proc.stdout, start=1):
            acked = int(line.split()[1])
            if seen >= target:
                break
        proc.send_signal(signal.SIGKILL)
        proc.wait()
        with Index(tmp_path, DIM) as index:
            keys = index.keys()
            assert len(keys) >= acked
            assert keys == [f"key{i}" for i in range(len(keys))]
            assert index.search(vec(len(keys) - 1), k=1, ef=100)[0].key == keys[-1]
            acked = len(keys)
