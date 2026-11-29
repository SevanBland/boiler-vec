"""Vector database engine with HNSW search and write-ahead log crash recovery."""

import importlib.metadata

from boilervec.brute import BruteForceIndex, Hit
from boilervec.distance import Metric
from boilervec.hnsw import HNSWIndex, HNSWParams
from boilervec.index import Index, Item, SearchResult, UpsertResult
from boilervec.snapshot import SnapshotError

__version__ = importlib.metadata.version("boilervec")

__all__ = [
    "BruteForceIndex",
    "HNSWIndex",
    "HNSWParams",
    "Hit",
    "Index",
    "Item",
    "Metric",
    "SearchResult",
    "SnapshotError",
    "UpsertResult",
    "__version__",
]
