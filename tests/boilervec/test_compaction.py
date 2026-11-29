"""WAL compaction: fold the log into a snapshot, then empty it, crash-safely."""

import random
import sys

import pytest

from boilervec import HNSWIndex, Index
from boilervec.index import SNAPSHOT_FILE, WAL_FILE
from tests.helpers import assert_recovered, items, run_writer_then_kill, vector

# SIGKILL only exists on macOS and Linux.
posix_only = pytest.mark.skipif(sys.platform == "win32", reason="needs SIGKILL")

DIM = 8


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
        assert index.search(vector(210), k=1)[0].key == "key210"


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
        assert index.keys() == [f"key{i}" for i in range(2000)]


def test_crash_between_snapshot_and_truncate_is_finished_on_open(tmp_path):
    with Index(tmp_path, DIM, compact_wal_bytes=None) as index:
        index.upsert(items(0, 100))
        index.save_snapshot()  # the first half of compact(), then "crash"
    assert (tmp_path / WAL_FILE).stat().st_size > 0
    with Index(tmp_path, DIM) as index:
        assert len(index) == 100  # stale records were skipped, not applied twice
        assert index.wal_bytes == 0  # and the interrupted compaction finished


def test_compacted_index_matches_a_fresh_build(tmp_path):
    reference = HNSWIndex(DIM)
    for i in range(500):
        reference.add(vector(i))
    with Index(tmp_path, DIM, compact_wal_bytes=5_000) as index:
        for start in range(0, 500, 25):
            index.upsert(items(start, start + 25))
    with Index(tmp_path, DIM) as index:
        assert index.graph.links == reference.links


@posix_only
def test_sigkill_during_frequent_compactions_loses_nothing(tmp_path):
    rng = random.Random(42)
    acked = 0
    for _ in range(6):
        acked = run_writer_then_kill(
            tmp_path,
            rng.randint(1, 30),
            "--dim",
            str(DIM),
            "--batch",
            "13",
            "--compact-bytes",
            "3000",
        )
        acked = max(acked, assert_recovered(tmp_path, DIM, acked))
