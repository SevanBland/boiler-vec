import numpy as np
from hypothesis import given, settings
from hypothesis import strategies as st

from boilervec.wal import RecordKind, WalRecord, WriteAheadLog, encode, scan


def make_records(n: int, start: int = 1) -> list[WalRecord]:
    rng = np.random.default_rng(start)
    records: list[WalRecord] = []
    for i in range(n):
        seq = start + i
        if i % 3 == 2:
            records.append(WalRecord(seq, RecordKind.SET_META, f"k{i - 1}", b'{"x":2}'))
        else:
            vec = rng.standard_normal(4).astype(np.float32)
            records.append(WalRecord(seq, RecordKind.INSERT, f"k{i}", b"{}", vec))
    return records


def same(expected: WalRecord, actual: WalRecord) -> bool:
    fields = (expected.seq, expected.kind, expected.key, expected.meta)
    if fields != (actual.seq, actual.kind, actual.key, actual.meta):
        return False
    if expected.vector is None or actual.vector is None:
        return expected.vector is None and actual.vector is None
    return np.array_equal(expected.vector, actual.vector)


def test_records_round_trip():
    records = make_records(10)
    data = b"".join(encode(r) for r in records)
    decoded, end = scan(data)
    assert end == len(data)
    assert all(same(want, got) for want, got in zip(records, decoded, strict=True))


def test_unicode_keys_survive():
    vec = np.ones(2, dtype=np.float32)
    record = WalRecord(1, RecordKind.INSERT, "CS 18000 — Ü", '{"t":"é"}'.encode(), vec)
    (decoded,), _ = scan(encode(record))
    assert same(record, decoded)


@settings(max_examples=200)
@given(cut=st.integers(min_value=0, max_value=10_000))
def test_a_torn_tail_drops_only_incomplete_records(cut):
    records = make_records(12)
    frames = [encode(r) for r in records]
    data = b"".join(frames)
    cut = cut % (len(data) + 1)
    decoded, end = scan(data[:cut])
    complete = 0
    total = 0
    for frame in frames:
        if total + len(frame) > cut:
            break
        total += len(frame)
        complete += 1
    assert len(decoded) == complete
    assert end == total


def test_a_flipped_bit_stops_replay_at_that_record():
    records = make_records(6)
    frames = [encode(r) for r in records]
    data = bytearray(b"".join(frames))
    corrupt_at = len(frames[0]) + len(frames[1]) + 10  # inside record 3
    data[corrupt_at] ^= 0x01
    decoded, end = scan(bytes(data))
    assert [r.seq for r in decoded] == [1, 2]
    assert end == len(frames[0]) + len(frames[1])


def test_replay_truncates_the_torn_tail_so_appends_stay_readable(tmp_path):
    path = tmp_path / "wal.log"
    wal = WriteAheadLog(path)
    wal.append(make_records(5))
    wal.close()
    with open(path, "ab") as f:
        f.write(encode(make_records(1, start=6)[0])[:-3])  # half-written record

    wal = WriteAheadLog(path)
    assert [r.seq for r in wal.replay()] == [1, 2, 3, 4, 5]
    wal.append(make_records(2, start=6))
    wal.close()

    wal = WriteAheadLog(path)
    assert [r.seq for r in wal.replay()] == [1, 2, 3, 4, 5, 6, 7]
    wal.close()
