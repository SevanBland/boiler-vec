"""Benchmark BoilerVec's HNSW against hnswlib and brute force on SIFT-128.

Measures recall@k and single-threaded queries per second at several ``ef``
settings, plus build time, then writes a JSON report and a chart.

Setup and run::

    curl -fLo data/sift-128-euclidean.hdf5 http://ann-benchmarks.com/sift-128-euclidean.hdf5
    uv run --group bench python bench/recall.py

Ground truth comes from BoilerVec's own exact ``BruteForceIndex`` over the
same subset of vectors (the dataset's bundled answers cover all 1M vectors).
"""

import argparse
import json
import platform
import time
from pathlib import Path
from typing import Any

import h5py
import hnswlib
import matplotlib
import numpy as np
from numpy.typing import NDArray

from boilervec import BruteForceIndex, HNSWIndex

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# Validated categorical slots 1 and 2 on a light surface; gray for the
# single exact reference point.
SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_MUTED = "#52514e"
GRID = "#e4e3df"
COLORS = {"BoilerVec HNSW": "#2a78d6", "hnswlib": "#eb6834"}
MARKERS = {"BoilerVec HNSW": "o", "hnswlib": "s"}


def recall(found: list[list[int]], truth: list[list[int]]) -> float:
    hits = sum(len(set(f) & set(t)) for f, t in zip(found, truth, strict=True))
    return hits / sum(len(t) for t in truth)


def timed_queries(
    search: Any, queries: NDArray[np.float32]
) -> tuple[list[list[int]], float]:
    start = time.perf_counter()
    found = [search(q) for q in queries]
    return found, len(queries) / (time.perf_counter() - start)


def run_size(
    train: NDArray[np.float32],
    queries: NDArray[np.float32],
    n: int,
    k: int,
    efs: list[int],
    m: int,
    ef_construction: int,
) -> dict[str, Any]:
    data = train[:n]
    dim = data.shape[1]
    print(f"\n== {n:,} vectors, {len(queries):,} queries ==", flush=True)

    brute = BruteForceIndex(dim, "l2")
    for v in data:
        brute.add(v)
    truth, brute_qps = timed_queries(
        lambda q: [s for s, _ in brute.search(q, k)], queries
    )
    print(f"brute force: {brute_qps:,.0f} q/s", flush=True)

    ours = HNSWIndex(dim, "l2", m=m, ef_construction=ef_construction, seed=0)
    start = time.perf_counter()
    for v in data:
        ours.add(v)
    ours_build = time.perf_counter() - start
    print(f"BoilerVec build: {ours_build:.1f} s", flush=True)

    theirs = hnswlib.Index(space="l2", dim=dim)
    theirs.init_index(
        max_elements=n, M=m, ef_construction=ef_construction, random_seed=0
    )
    theirs.set_num_threads(1)
    start = time.perf_counter()
    theirs.add_items(data, np.arange(n))
    theirs_build = time.perf_counter() - start
    print(f"hnswlib build: {theirs_build:.2f} s", flush=True)

    sweeps: dict[str, list[dict[str, float]]] = {name: [] for name in COLORS}
    for ef in efs:
        found, qps = timed_queries(
            lambda q, ef=ef: [s for s, _ in ours.search(q, k, ef=ef)], queries
        )
        sweeps["BoilerVec HNSW"].append(
            {"ef": ef, "recall": recall(found, truth), "qps": qps}
        )
        theirs.set_ef(ef)
        found, qps = timed_queries(
            lambda q: theirs.knn_query(q, k)[0][0].tolist(), queries
        )
        sweeps["hnswlib"].append({"ef": ef, "recall": recall(found, truth), "qps": qps})
        ours_p, theirs_p = sweeps["BoilerVec HNSW"][-1], sweeps["hnswlib"][-1]
        print(
            f"ef={ef:>4}: BoilerVec {ours_p['recall']:.3f} @ {ours_p['qps']:,.0f} q/s"
            f" | hnswlib {theirs_p['recall']:.3f} @ {theirs_p['qps']:,.0f} q/s",
            flush=True,
        )
    return {
        "n": n,
        "brute_force_qps": brute_qps,
        "build_seconds": {"BoilerVec HNSW": ours_build, "hnswlib": theirs_build},
        "sweeps": sweeps,
    }


def plot(results: list[dict[str, Any]], k: int, out: Path) -> None:
    fig, axes = plt.subplots(
        1,
        len(results),
        figsize=(6.2 * len(results), 4.6),
        facecolor=SURFACE,
        squeeze=False,
    )
    for ax, result in zip(axes[0], results, strict=True):
        ax.set_facecolor(SURFACE)
        for name, points in result["sweeps"].items():
            xs = [p["recall"] for p in points]
            ys = [p["qps"] for p in points]
            ax.plot(
                xs,
                ys,
                color=COLORS[name],
                marker=MARKERS[name],
                markersize=7,
                linewidth=2,
                markeredgecolor=SURFACE,
                markeredgewidth=1.5,
                label=name,
                zorder=3,
            )
            ax.annotate(
                name,
                (xs[0], ys[0]),
                xytext=(4, -16),
                textcoords="offset points",
                ha="left",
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
        ax.set_yscale("log")
        ax.set_title(
            f"{result['n']:,} SIFT vectors", color=INK, fontsize=12, loc="left"
        )
        ax.set_xlabel(f"Recall@{k} (higher is better)", color=INK_MUTED)
        ax.set_ylabel("Queries per second, one thread (log scale)", color=INK_MUTED)
        ax.grid(True, which="major", color=GRID, linewidth=0.8)
        ax.tick_params(colors=INK_MUTED, labelsize=9)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(GRID)
        ax.legend(frameon=False, fontsize=9, labelcolor=INK, loc="lower left")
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
