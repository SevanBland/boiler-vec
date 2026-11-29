"""Vector database engine with HNSW search and write-ahead log crash recovery."""

import importlib.metadata

from boilervec.brute import BruteForceIndex, Hit
from boilervec.distance import Metric
from boilervec.hnsw import HNSWIndex, HNSWParams

__version__ = importlib.metadata.version("boilervec")

__all__ = [
    "BruteForceIndex",
    "HNSWIndex",
    "HNSWParams",
    "Hit",
    "Metric",
    "__version__",
]
