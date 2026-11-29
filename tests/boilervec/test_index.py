import os

import numpy as np
import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from boilervec import HNSWIndex, Index, Item, SnapshotError
from boilervec.index import SNAPSHOT_FILE, WAL_FILE

DIM = 8


def vec(i: int) -> np.ndarray:
    return np.random.default_rng(i).standard_normal(DIM).astype(np.float32)


def items(start: int, stop: int, tag: str = "a") -> list[Item]:
    return [Item(f"key{i}", vec(i), {"i": i, "tag": tag}) for i in range(start, stop)]


def test_upsert_then_search(tmp_path):
    with Index(tmp_path, DIM) as index:
        result = index.upsert(items(0, 50))
        assert (result.inserted, result.updated, result.unchanged) == (50, 0, 0)
        top = index.search(vec(7), k=1)[0]
        assert top.key == "key7"
        assert top.meta == {"i": 7, "tag": "a"}
        assert top.distance == pytest.approx(0, abs=1e-5)


def test_existing_keys_only_refresh_metadata(tmp_path):
    with Index(tmp_path, DIM) as index:
        index.upsert(items(0, 10))
        result = index.upsert(items(5, 15, tag="b"))
        assert (result.inserted, result.updated, result.unchanged) == (5, 5, 0)
        assert index.get("key5")["tag"] == "b"
        assert index.upsert(items(5, 15, tag="b")).unchanged == 10
        assert len(index) == 15


def test_duplicate_keys_inside_one_batch(tmp_path):
    with Index(tmp_path, DIM) as index:
        result = index.upsert(
            [Item("x", vec(1), {"v": 1}), Item("x", vec(2), {"v": 2})]
        )
        assert (result.inserted, result.updated) == (1, 1)
        assert index.get("x") == {"v": 2}
    with Index(tmp_path, DIM) as index:
        assert index.get("x") == {"v": 2}
        assert len(index) == 1


def test_bad_vectors_are_rejected_before_logging(tmp_path):
    with Index(tmp_path, DIM) as index:
        with pytest.raises(ValueError):
            index.upsert([Item("zero", np.zeros(DIM))])
        with pytest.raises(ValueError):
            index.upsert([Item("short", [1.0, 2.0])])
    assert (tmp_path / WAL_FILE).stat().st_size == 0


def test_reopen_replays_the_wal(tmp_path):
    with Index(tmp_path, DIM) as index:
        index.upsert(items(0, 250))
        seq = index.last_seq
    with Index(tmp_path, DIM) as index:
        assert len(index) == 250
        assert index.last_seq == seq
        assert index.search(vec(123), k=1)[0].key == "key123"


def test_snapshot_plus_wal_recovers_everything(tmp_path):
    with Index(tmp_path, DIM) as index:
        index.upsert(items(0, 100))
        index.save_snapshot()
        index.upsert(items(100, 160))
        index.upsert(items(0, 10, tag="new"))
    with Index(tmp_path, DIM) as index:
        assert len(index) == 160
        assert index.get("key3")["tag"] == "new"
        assert index.search(vec(150), k=1)[0].key == "key150"


def test_recovery_rebuilds_the_identical_graph(tmp_path):
    reference = HNSWIndex(DIM)
    for i in range(300):
        reference.add(vec(i))
    with Index(tmp_path, DIM) as index:
        index.upsert(items(0, 120))
        index.save_snapshot()
        index.upsert(items(120, 300))
    with Index(tmp_path, DIM) as index:
        assert index._hnsw.links == reference.links
        assert index._hnsw.entry_point == reference.entry_point


@settings(
    max_examples=20,
    deadline=None,
    suppress_health_check=[HealthCheck.function_scoped_fixture],
)
@given(n=st.integers(0, 80), metric=st.sampled_from(["cosine", "l2"]))
def test_snapshot_round_trip(tmp_path_factory, n, metric):
    path = tmp_path_factory.mktemp("snap")
    with Index(path, DIM, metric) as index:
        index.upsert(items(0, n))
        index.save_snapshot()
        before = [index.search(vec(i), k=5) for i in range(0, n, 7)]
        links = index._hnsw.links
    os.remove(path / WAL_FILE)  # prove the snapshot alone is enough
    with Index(path, DIM, metric) as index:
        assert len(index) == n
        assert index._hnsw.links == links
        assert [index.search(vec(i), k=5) for i in range(0, n, 7)] == before


def test_damaged_snapshot_is_detected(tmp_path):
    with Index(tmp_path, DIM) as index:
        index.upsert(items(0, 20))
        index.save_snapshot()
    snap = tmp_path / SNAPSHOT_FILE
    data = bytearray(snap.read_bytes())
    data[len(data) // 2] ^= 0xFF
    snap.write_bytes(bytes(data))
    with pytest.raises(SnapshotError):
        Index(tmp_path, DIM)


def test_leftover_temp_snapshot_is_ignored(tmp_path):
    with Index(tmp_path, DIM) as index:
        index.upsert(items(0, 20))
        index.save_snapshot()
    (tmp_path / (SNAPSHOT_FILE + ".tmp")).write_bytes(b"half-written garbage")
    with Index(tmp_path, DIM) as index:
        assert len(index) == 20


def test_mismatched_settings_are_refused(tmp_path):
    with Index(tmp_path, DIM) as index:
        index.upsert(items(0, 3))
        index.save_snapshot()
    with pytest.raises(ValueError):
        Index(tmp_path, DIM + 1)


def test_one_process_at_a_time(tmp_path):
    with Index(tmp_path, DIM):
        with pytest.raises(RuntimeError):
            Index(tmp_path, DIM)
