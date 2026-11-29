"""Benchmark BoilerVec's HNSW against hnswlib and brute force on SIFT-128.

Measures recall@k and single-threaded queries per second at several ``ef``
settings, plus build time, then writes a JSON report and a chart.

Setup and run::

    curl -fLo data/sift-128-euclidean.hdf5 http://ann-benchmarks.com/sift-128-euclidean.hdf5
    uv run --group bench python bench/recall.py

Ground truth comes from BoilerVec's own exact ``BruteForceIndex`` over the
same subset of vectors, because the dataset's bundled answers are for all
one million vectors, not the 10K and 100K subsets measured here.

Both libraries run on one thread and answer one query at a time, so the
comparison measures the algorithms rather than parallelism.
"""

import argparse
import json
import platform
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import h5py
import hnswlib
import matplotlib
import numpy as np
from numpy.typing import NDArray

from boilervec import BruteForceIndex, HNSWIndex

matplotlib.use("Agg")  # render to a file; no display window needed
import matplotlib.pyplot as plt  # noqa: E402  (must come after matplotlib.use)

BOILERVEC = "BoilerVec HNSW"
HNSWLIB = "hnswlib"

# Colors come from a palette validated for color-blind readers. Each series
# also gets its own marker shape, so color is never the only difference.
SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_MUTED = "#52514e"
GRID = "#e4e3df"
COLORS = {BOILERVEC: "#2a78d6", HNSWLIB: "#eb6834"}
MARKERS = {BOILERVEC: "o", HNSWLIB: "s"}

Vectors = NDArray[np.float32]
SearchFn = Callable[[Vectors], list[int]]


def recall(found: list[list[int]], truth: list[list[int]]) -> float:
    """Fraction of the true nearest neighbors that the search returned."""
    hits = sum(len(set(f) & set(t)) for f, t in zip(found, truth, strict=True))
    return hits / sum(len(t) for t in truth)


def run_queries(search: SearchFn, queries: Vectors) -> tuple[list[list[int]], float]:
    """Run every query; return the answers and the queries per second."""
    start = time.perf_counter()
    found = [search(query) for query in queries]
    return found, len(queries) / (time.perf_counter() - start)


def build_boilervec(
    data: Vectors, m: int, ef_construction: int
) -> tuple[HNSWIndex, float]:
    index = HNSWIndex(data.shape[1], "l2", m=m, ef_construction=ef_construction, seed=0)
    start = time.perf_counter()
    for vector in data:
        index.add(vector)
    return index, time.perf_counter() - start


def build_hnswlib(data: Vectors, m: int, ef_construction: int) -> tuple[Any, float]:
    index = hnswlib.Index(space="l2", dim=data.shape[1])
    index.init_index(
        max_elements=len(data), M=m, ef_construction=ef_construction, random_seed=0
    )
    index.set_num_threads(1)
    start = time.perf_counter()
    index.add_items(data, np.arange(len(data)))
    return index, time.perf_counter() - start


def boilervec_search(index: HNSWIndex, k: int, ef: int) -> SearchFn:
    return lambda query: [slot for slot, _ in index.search(query, k, ef=ef)]


def hnswlib_search(index: Any, k: int, ef: int) -> SearchFn:
    index.set_ef(ef)  # hnswlib keeps ef as index state, not a per-query argument
    return lambda query: index.knn_query(query, k)[0][0].tolist()


def run_size(
    train: Vectors,
    queries: Vectors,
    n: int,
    k: int,
    efs: list[int],
    m: int,
    ef_construction: int,
) -> dict[str, Any]:
    """Benchmark all three methods on the first ``n`` training vectors."""
    data = train[:n]
    print(f"\n== {n:,} vectors, {len(queries):,} queries ==", flush=True)

    brute = BruteForceIndex(data.shape[1], "l2")
    for vector in data:
        brute.add(vector)
    truth, brute_qps = run_queries(
        lambda query: [slot for slot, _ in brute.search(query, k)], queries
    )
    print(f"brute force: {brute_qps:,.0f} q/s", flush=True)

    ours, ours_build = build_boilervec(data, m, ef_construction)
    print(f"BoilerVec build: {ours_build:.1f} s", flush=True)
    theirs, theirs_build = build_hnswlib(data, m, ef_construction)
    print(f"hnswlib build: {theirs_build:.2f} s", flush=True)

    sweeps: dict[str, list[dict[str, float]]] = {BOILERVEC: [], HNSWLIB: []}
    for ef in efs:
        searches = {
            BOILERVEC: boilervec_search(ours, k, ef),
            HNSWLIB: hnswlib_search(theirs, k, ef),
        }
        for name, search in searches.items():
            found, qps = run_queries(search, queries)
            sweeps[name].append({"ef": ef, "recall": recall(found, truth), "qps": qps})
        summary = " | ".join(
            f"{name} {runs[-1]['recall']:.3f} @ {runs[-1]['qps']:,.0f} q/s"
            for name, runs in sweeps.items()
        )
        print(f"ef={ef:>4}: {summary}", flush=True)
    return {
        "n": n,
        "brute_force_qps": brute_qps,
        "build_seconds": {BOILERVEC: ours_build, HNSWLIB: theirs_build},
        "sweeps": sweeps,
    }


def plot(results: list[dict[str, Any]], k: int, out: Path) -> None:
    """One recall-vs-speed panel per dataset size, side by side."""
    fig, axes = plt.subplots(
        1,
        len(results),
        figsize=(6.2 * len(results), 4.6),
        facecolor=SURFACE,
        squeeze=False,
    )
    for ax, result in zip(axes[0], results, strict=True):
        _draw_panel(ax, result, k)
    fig.suptitle(
        "Recall vs. speed as ef grows: BoilerVec (pure Python) vs. hnswlib (C++)",
        color=INK,
        fontsize=13,
        x=0.01,
        ha="left",
    )
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150, facecolor=SURFACE)
    print(f"\nwrote {out}")


def _draw_panel(ax: Any, result: dict[str, Any], k: int) -> None:
    ax.set_facecolor(SURFACE)
    for name, points in result["sweeps"].items():
        recalls = [point["recall"] for point in points]
        speeds = [point["qps"] for point in points]
        ax.plot(
            recalls,
            speeds,
            color=COLORS[name],
            marker=MARKERS[name],
            markersize=7,
            linewidth=2,
            markeredgecolor=SURFACE,
            markeredgewidth=1.5,
            label=name,
            zorder=3,
        )
        # Label each line at its low-ef end, where the lines are far apart;
        # the high-recall corner is too crowded for text.
        ax.annotate(
            name,
            (recalls[0], speeds[0]),
            xytext=(4, -16),
            textcoords="offset points",
            fontsize=9,
            color=INK,
        )
    ax.plot(
        [1.0],
        [result["brute_force_qps"]],
        marker="D",
        markersize=8,
        color=INK_MUTED,
        markeredgecolor=SURFACE,
        linestyle="none",
        label="Brute force (exact)",
        zorder=3,
    )
    # Log scale: the speeds span two orders of magnitude.
    ax.set_yscale("log")
    ax.set_title(f"{result['n']:,} SIFT vectors", color=INK, fontsize=12, loc="left")
    ax.set_xlabel(f"Recall@{k} (higher is better)", color=INK_MUTED)
    ax.set_ylabel("Queries per second, one thread (log scale)", color=INK_MUTED)
    ax.grid(True, which="major", color=GRID, linewidth=0.8)
    ax.tick_params(colors=INK_MUTED, labelsize=9)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.legend(frameon=False, fontsize=9, labelcolor=INK, loc="lower left")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--data", type=Path, default=Path("data/sift-128-euclidean.hdf5")
    )
    parser.add_argument("--sizes", type=int, nargs="+", default=[10_000, 100_000])
    parser.add_argument("--queries", type=int, default=1_000)
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--ef", type=int, nargs="+", default=[10, 20, 40, 80, 160, 320])
    parser.add_argument("--m", type=int, default=16)
    parser.add_argument("--ef-construction", type=int, default=100)
    parser.add_argument(
        "--report", type=Path, default=Path("bench/results/sift-128.json")
    )
    parser.add_argument(
        "--chart", type=Path, default=Path("docs/charts/recall-vs-speed.png")
    )
    parser.add_argument(
        "--plot-only", action="store_true", help="redraw the chart from --report"
    )
    args = parser.parse_args()

    if args.plot_only:
        saved = json.loads(args.report.read_text())
        plot(saved["results"], saved["k"], args.chart)
        return
    if not args.data.exists():
        raise SystemExit(
            f"{args.data} not found. Download it first (see the top of this file)."
        )

    with h5py.File(args.data, "r") as f:
        train = np.asarray(f["train"][: max(args.sizes)], dtype=np.float32)
        queries = np.asarray(f["test"][: args.queries], dtype=np.float32)

    results = [
        run_size(train, queries, n, args.k, args.ef, args.m, args.ef_construction)
        for n in args.sizes
    ]
    report = {
        "dataset": "sift-128-euclidean (ann-benchmarks)",
        "k": args.k,
        "queries": args.queries,
        "m": args.m,
        "ef_construction": args.ef_construction,
        "machine": {
            "platform": platform.platform(terse=True),
            "processor": platform.machine(),
            "python": platform.python_version(),
            "hnswlib": "0.8.0",
            "numpy": np.__version__,
        },
        "results": results,
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2) + "\n")
    print(f"wrote {args.report}")
    plot(results, args.k, args.chart)


if __name__ == "__main__":
    main()
