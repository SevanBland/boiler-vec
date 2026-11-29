"""Fault injection: kill a writer with SIGKILL, or cut its WAL short, then recover."""

import random
import sys

import pytest

from boilervec import Index
from boilervec.index import SNAPSHOT_FILE, WAL_FILE
from tests.helpers import assert_recovered, items, run_writer_then_kill

# SIGKILL only exists on macOS and Linux.
posix_only = pytest.mark.skipif(sys.platform == "win32", reason="needs SIGKILL")

DIM = 16


@pytest.mark.parametrize("seed", range(4))
@posix_only
def test_sigkill_never_loses_acknowledged_writes(tmp_path, seed):
    rng = random.Random(seed)
    acked = 0
    for _ in range(3):  # crash, recover, keep writing, crash again
        acked = run_writer_then_kill(
            tmp_path, rng.randint(1, 12), "--dim", str(DIM), "--snapshot-every", "5"
        )
        acked = max(acked, assert_recovered(tmp_path, DIM, acked))


def test_truncating_the_wal_anywhere_recovers_a_prefix(tmp_path):
    with Index(tmp_path, DIM) as index:
        for start in range(0, 300, 30):
            index.upsert(items(start, start + 30, dim=DIM))
    wal = tmp_path / WAL_FILE
    full = wal.read_bytes()
    for cut in sorted(random.Random(0).sample(range(len(full)), 25)):
        wal.write_bytes(full[:cut])
        assert assert_recovered(tmp_path, DIM, acked=0) < 300
        assert wal.stat().st_size <= cut  # the torn tail was cut off
    assert not (tmp_path / SNAPSHOT_FILE).exists()
