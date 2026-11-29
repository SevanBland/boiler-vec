"""Helpers shared by the engine tests."""

import signal
import subprocess
import sys
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from boilervec import Index, Item

REPO_ROOT = Path(__file__).resolve().parents[1]


def vector(i: int, dim: int = 8) -> NDArray[np.float32]:
    """A random but repeatable vector: the same ``i`` always gives the same values.

    Tests can then check that the vector stored as ``key{i}`` is still
    findable after a crash without keeping a copy of it.
    """
    return np.random.default_rng(i).standard_normal(dim).astype(np.float32)


def items(start: int, stop: int, dim: int = 8, tag: str = "a") -> list[Item]:
    """Items ``key{start}`` through ``key{stop - 1}`` with repeatable vectors."""
    return [
        Item(f"key{i}", vector(i, dim), {"i": i, "tag": tag})
        for i in range(start, stop)
    ]


def run_writer_then_kill(path: Path, acks_before_kill: int, *writer_args: str) -> int:
    """Start ``crash_writer`` on ``path``, SIGKILL it, and return its last ACK.

    SIGKILL cannot be caught, so the writer gets no chance to flush or clean
    up. That is the harshest crash a process can have short of a power cut.
    """
    process = subprocess.Popen(
        [sys.executable, "-m", "tests.boilervec.crash_writer", str(path), *writer_args],
        cwd=REPO_ROOT,
        stdout=subprocess.PIPE,
        text=True,
    )
    assert process.stdout is not None
    acked = 0
    for seen, line in enumerate(process.stdout, start=1):
        acked = int(line.split()[1])
        if seen >= acks_before_kill:
            break
    process.send_signal(signal.SIGKILL)
    process.wait()
    return acked


def assert_recovered(path: Path, dim: int, acked: int) -> int:
    """Reopen the index and check nothing acknowledged was lost; return its size."""
    with Index(path, dim) as index:
        keys = index.keys()
        # Every acknowledged write survived, and nothing is out of order. Keys
        # past ``acked`` are fine: they were durable but not yet reported.
        assert len(keys) >= acked
        assert keys == [f"key{i}" for i in range(len(keys))]
        step = max(1, len(keys) // 20)
        for i in range(0, len(keys), step):
            assert index.search(vector(i, dim), k=1, ef=100)[0].key == f"key{i}"
            assert index.get(f"key{i}")["i"] == i
        return len(keys)
