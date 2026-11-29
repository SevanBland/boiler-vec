"""A writer process for the crash tests. It upserts forever until killed.

Run as ``python -m tests.boilervec.crash_writer PATH [options]`` from the
repository root. It prints ``ACK <n>`` only after ``upsert()`` returns, so
every key below ``n`` was promised to be durable when the test kills it.
"""

import argparse

from boilervec import Index
from tests.helpers import items


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("path")
    parser.add_argument("--dim", type=int, default=16)
    parser.add_argument("--batch", type=int, default=37)
    parser.add_argument("--snapshot-every", type=int, default=0)
    parser.add_argument("--compact-bytes", type=int, default=None)
    args = parser.parse_args()

    index = Index(args.path, args.dim, compact_wal_bytes=args.compact_bytes)
    next_key = len(index)
    batches = 0
    while True:
        index.upsert(items(next_key, next_key + args.batch, dim=args.dim))
        next_key += args.batch
        batches += 1
        if args.snapshot_every and batches % args.snapshot_every == 0:
            index.save_snapshot()  # so some kills land in the middle of a snapshot
        print(f"ACK {next_key}", flush=True)


if __name__ == "__main__":
    main()
