"""Hierarchical Navigable Small World (HNSW) graph index.

Implements Malkov and Yashunin, "Efficient and robust approximate nearest
neighbor search using Hierarchical Navigable Small World graphs" (2018):
Algorithm 1 (insert), Algorithm 2 (search one layer), Algorithm 4 (the
neighbor-selection heuristic), and Algorithm 5 (k-NN search).
"""

import heapq
import math
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike

from boilervec.brute import Hit
from boilervec.distance import Matrix, Metric, Vector, distance, prepare
from boilervec.store import VectorStore

# (distance, slot) pairs, the unit every search step works with.
Scored = tuple[float, int]


@dataclass(frozen=True)
class HNSWParams:
    """Construction and search settings.

    ``m`` is the number of links a node gets per layer (layer 0 allows twice
    as many), ``ef_construction`` and ``ef_search`` are the beam widths used
    while inserting and searching, and ``seed`` makes level sampling
    reproducible.
    """

    m: int = 16
    ef_construction: int = 100
    ef_search: int = 50
    seed: int = 0

    def __post_init__(self) -> None:
        if self.m < 2:
            raise ValueError("m must be at least 2")
        if self.ef_construction < 1 or self.ef_search < 1:
            raise ValueError("ef values must be positive")
        if self.seed < 0:
            raise ValueError("seed must be non-negative")

    @property
    def m_max0(self) -> int:
        """Link limit on layer 0."""
        return 2 * self.m

    @property
    def level_mult(self) -> float:
        """The paper's mL = 1 / ln(M)."""
        return 1.0 / math.log(self.m)


class HNSWIndex:
    """Approximate k-nearest-neighbor search over a layered proximity graph.

    Vectors get consecutive integer slots in insertion order. Level sampling
    depends only on ``seed`` and the slot, so inserting the same vectors in
    the same order always builds the same graph. Crash recovery relies on
    that.
    """

    def __init__(
        self,
        dim: int,
        metric: Metric | str = Metric.COSINE,
        *,
        m: int = 16,
        ef_construction: int = 100,
        ef_search: int = 50,
        seed: int = 0,
    ) -> None:
        self.metric = Metric(metric)
        self.dim = dim
        self.params = HNSWParams(m, ef_construction, ef_search, seed)
        self._store = VectorStore(dim, self.metric)
        self._levels: list[int] = []
        # _links[slot][layer] is that node's neighbor list on that layer.
        self._links: list[list[list[int]]] = []
        self.entry_point: int | None = None
        self.max_level = -1

    def __len__(self) -> int:
        return len(self._store)

    # ----- graph state, used by snapshots -----------------------------------

    @property
    def vectors(self) -> Matrix:
        return self._store.vectors

    @property
    def levels(self) -> list[int]:
        return self._levels

    @property
    def links(self) -> list[list[list[int]]]:
        return self._links

    def restore(
        self,
        vectors: Matrix,
        levels: list[int],
        links: list[list[list[int]]],
        entry_point: int | None,
        max_level: int,
    ) -> None:
        """Replace the whole graph with previously saved state."""
        if not len(vectors) == len(levels) == len(links):
            raise ValueError("vectors, levels and links must have the same length")
        self._store.load(vectors)
        self._levels = levels
        self._links = links
        self.entry_point = entry_point
        self.max_level = max_level

    # ----- insert (Algorithm 1) ---------------------------------------------

    def level_for(self, slot: int) -> int:
        """Sample a node's top layer: floor(-ln(U) * mL), U uniform in (0, 1]."""
        rng = np.random.default_rng((self.params.seed, slot))
        u = 1.0 - float(rng.random())
        return int(-math.log(u) * self.params.level_mult)

    def add(self, vector: ArrayLike) -> int:
        """Insert a vector and return its slot."""
        q = prepare(vector, self.dim, self.metric)
        slot = self._store.append(q)
        level = self.level_for(slot)
        self._levels.append(level)
        self._links.append([[] for _ in range(level + 1)])

        if self.entry_point is None:
            self.entry_point = slot
            self.max_level = level
            return slot

        ep = self.entry_point
        ep_dist = self._dist(q, ep)
        for layer in range(self.max_level, level, -1):
            ep, ep_dist = self._greedy(q, ep, ep_dist, layer)

        entry: list[Scored] = [(ep_dist, ep)]
        for layer in range(min(level, self.max_level), -1, -1):
            found = self._search_layer(q, entry, self.params.ef_construction, layer)
            neighbors = self._select(found, self.params.m)
            self._links[slot][layer] = neighbors
            limit = self.params.m_max0 if layer == 0 else self.params.m
            for nb in neighbors:
                nb_links = self._links[nb][layer]
                nb_links.append(slot)
                if len(nb_links) > limit:
                    self._shrink(nb, layer, limit)
            entry = found

        if level > self.max_level:
            self.entry_point = slot
            self.max_level = level
        return slot

    def _shrink(self, node: int, layer: int, limit: int) -> None:
        """Cut a node's links on one layer back down to ``limit``."""
        links = self._links[node][layer]
        dists = self._store.distances_to(self._store.get(node), links)
        scored = sorted(zip(dists.tolist(), links, strict=True))
        self._links[node][layer] = self._select(scored, limit)

    # ----- neighbor selection (Algorithm 4) ---------------------------------

    def _select(self, candidates: list[Scored], m: int) -> list[int]:
        """Pick up to ``m`` diverse neighbors from candidates sorted by distance.

        A candidate is kept only if it is closer to the base node than to
        every neighbor already kept. That favors links pointing in different
        directions over many links into one tight cluster.
        """
        if len(candidates) <= m:
            return [node for _, node in candidates]
        selected: list[int] = []
        for dist, node in candidates:
            if len(selected) == m:
                break
            if selected:
                to_selected = self._store.distances_to(self._store.get(node), selected)
                if dist >= float(to_selected.min()):
                    continue
            selected.append(node)
        return selected

    # ----- search (Algorithms 2 and 5) --------------------------------------

    def search(self, query: ArrayLike, k: int = 10, ef: int | None = None) -> list[Hit]:
        """Return up to ``k`` ``(slot, distance)`` pairs, closest first.

        ``ef`` is the beam width on layer 0 (default ``ef_search``). Larger
        values find more of the true nearest neighbors but take longer.
        """
        if k <= 0:
            raise ValueError("k must be positive")
        if self.entry_point is None:
            return []
        q = prepare(query, self.dim, self.metric)
        beam = max(ef if ef is not None else self.params.ef_search, k)
        ep = self.entry_point
        ep_dist = self._dist(q, ep)
        for layer in range(self.max_level, 0, -1):
            ep, ep_dist = self._greedy(q, ep, ep_dist, layer)
        found = self._search_layer(q, [(ep_dist, ep)], beam, 0)
        return [(node, dist) for dist, node in found[:k]]

    def _dist(self, q: Vector, node: int) -> float:
        return distance(self.metric, q, self._store.get(node))

    def _greedy(
        self, q: Vector, ep: int, ep_dist: float, layer: int
    ) -> tuple[int, float]:
        """Walk to the closest reachable node on one layer (search with ef = 1)."""
        while True:
            links = self._links[ep][layer]
            if not links:
                return ep, ep_dist
            dists = self._store.distances_to(q, links)
            best = int(np.argmin(dists))
            if float(dists[best]) >= ep_dist:
                return ep, ep_dist
            ep, ep_dist = links[best], float(dists[best])

    def _search_layer(
        self, q: Vector, entry: list[Scored], ef: int, layer: int
    ) -> list[Scored]:
        """Beam search on one layer; returns up to ``ef`` nodes, closest first."""
        visited = {node for _, node in entry}
        candidates = list(entry)  # min-heap: closest unexpanded node first
        heapq.heapify(candidates)
        results = [(-dist, node) for dist, node in entry]  # max-heap of the best
        heapq.heapify(results)
        while len(results) > ef:
            heapq.heappop(results)

        while candidates:
            dist, node = heapq.heappop(candidates)
            if dist > -results[0][0]:
                break
            fresh = [nb for nb in self._links[node][layer] if nb not in visited]
            if not fresh:
                continue
            visited.update(fresh)
            worst = -results[0][0]
            dists = self._store.distances_to(q, fresh)
            for d, nb in zip(dists.tolist(), fresh, strict=True):
                if len(results) < ef or d < worst:
                    heapq.heappush(candidates, (d, nb))
                    heapq.heappush(results, (-d, nb))
                    if len(results) > ef:
                        heapq.heappop(results)
                    worst = -results[0][0]
        return sorted((-neg, node) for neg, node in results)
