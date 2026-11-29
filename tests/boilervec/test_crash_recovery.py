"""Fault injection: kill a writer with SIGKILL, or cut its WAL short, then recover."""

import random
import signal
import subprocess
import sys
import textwrap

import numpy as np
import pytest

from boilervec import Index
from boilervec.index import SNAPSHOT_FILE, WAL_FILE

DIM = 16

# The writer upserts batches forever and prints "ACK <n>" only after upsert()
# returns, so every key below <n> was promised to be durable. It also takes a
# snapshot now and then, so kills land during snapshot writes too.
WRITER = textwrap.dedent(
    """
    import sys
    import numpy as np
    from boilervec import Index, Item

    def vec(i):
        return np.random.default_rng(i).standard_normal(16).astype(np.float32)

    index = Index(sys.argv[1], 16)
    n = len(index)
    batch = 0
    while True:
        index.upsert([Item(f"key{i}", vec(i), {"i": i}) for i in range(n, n + 37)])
        n += 37
        batch += 1
        if batch % 5 == 0:
            index.save_snapshot()
        print(f"ACK {n}", flush=True)
    """
)


def vec(i: int) -> np.ndarray:
    return np.random.default_rng(i).standard_normal(DIM).astype(np.float32)


def check_recovered(path, acked: int) -> int:
    with Index(path, DIM) as index:
        keys = index.keys()
        # Everything acknowledged survived, and nothing appears out of order.
        assert len(keys) >= acked
        assert keys == [f"key{i}" for i in range(len(keys))]
        for i in range(0, len(keys), max(1, len(keys) // 20)):
            assert index.search(vec(i), k=1, ef=100)[0].key == f"key{i}"
            assert index.get(f"key{i}") == {"i": i}
        return len(keys)


@pytest.mark.parametrize("round_", range(4))
def test_sigkill_never_loses_acknowledged_writes(tmp_path, round_):
    rng = random.Random(round_)
    acked = 0
    for _ in range(3):  # crash, recover, keep writing, crash again
        proc = subprocess.Popen(
            [sys.executable, "-c", WRITER, str(tmp_path)],
            stdout=subprocess.PIPE,
            text=True,
        )
        assert proc.stdout is not None
        target = rng.randint(1, 12)
        seen = 0
        for line in proc.stdout:
            acked = int(line.split()[1])
            seen += 1
            if seen >= target:
                break
        proc.send_signal(signal.SIGKILL)
        proc.wait()
        acked = max(acked, check_recovered(tmp_path, acked))


def test_truncating_the_wal_anywhere_recovers_a_prefix(tmp_path):
    from boilervec import Item

    with Index(tmp_path, DIM) as index:
        for start in range(0, 300, 30):
            index.upsert(
                [Item(f"key{i}", vec(i), {"i": i}) for i in range(start, start + 30)]
            )
    wal = tmp_path / WAL_FILE
    full = wal.read_bytes()
    rng = random.Random(0)
    for cut in sorted(rng.sample(range(len(full)), 25)):
        wal.write_bytes(full[:cut])
        count = check_recovered(tmp_path, 0)
        assert count < 300
        assert wal.stat().st_size <= cut  # the torn tail was cut off
    assert not (tmp_path / SNAPSHOT_FILE).exists()
