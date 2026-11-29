"""Hierarchical Navigable Small World (HNSW) graph index.

Implements Malkov and Yashunin, "Efficient and robust approximate nearest
neighbor search using Hierarchical Navigable Small World graphs" (2018):
Algorithm 1 (insert), Algorithm 2 (search one layer), Algorithm 4 (the
neighbor-selection heuristic), and Algorithm 5 (k-NN search).

The graph has several layers. Every node lives on layer 0; a few also live
on higher, sparser layers. A search starts at the top, takes long hops on
the sparse layers to get near the target, then does a careful local search
on layer 0.
"""

import heapq
import math
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike

from boilervec.brute import Hit
from boilervec.distance import Matrix, Metric, Vector, distance, prepare
from boilervec.store import VectorStore

# A (distance, slot) pair. Distance comes first so heaps and sorts order
# candidates by closeness without a key function.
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
            raise ValueError("m must be at least 2")  # ln(1) = 0 would break mL
        if self.ef_construction < 1 or self.ef_search < 1:
            raise ValueError("ef values must be positive")
        if self.seed < 0:
            raise ValueError("seed must be non-negative")

    @property
    def max_links_layer0(self) -> int:
        # The paper recommends 2*M on layer 0: every node lives there, so it
        # carries most of the search and benefits from denser links.
        return 2 * self.m

    @property
    def level_multiplier(self) -> float:
        """The paper's mL = 1 / ln(M), which makes each layer about M times sparser."""
        return 1.0 / math.log(self.m)


class HNSWIndex:
    """Approximate k-nearest-neighbor search over a layered proximity graph.

    Vectors get consecutive integer slots in insertion order.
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
        # Plain lists beat a NumPy adjacency matrix here: lists change size
        # on every insert, and most nodes only exist on layer 0.
        self._links: list[list[list[int]]] = []
        self.entry_point: int | None = None
        self.max_level = -1

    def __len__(self) -> int:
        return len(self._store)

    # Read-only views and a restore hook, used by snapshots.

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

    # Insert (Algorithm 1)

    def level_for(self, slot: int) -> int:
        """Sample a node's top layer: floor(-ln(U) * mL), with U uniform in (0, 1].

        The random draw is seeded by (seed, slot) instead of one shared
        generator. That makes a node's level depend only on its position, so
        replaying the write-ahead log after a crash rebuilds exactly the same
        graph. A shared generator's state would be lost in the crash.
        """
        rng = np.random.default_rng((self.params.seed, slot))
        u = 1.0 - float(rng.random())  # random() can return 0.0, and ln(0) is undefined
        return int(-math.log(u) * self.params.level_multiplier)

    def add(self, vector: ArrayLike) -> int:
        """Insert a vector and return its slot."""
        query = prepare(vector, self.dim, self.metric)
        slot = self._store.append(query)
        level = self.level_for(slot)
        self._levels.append(level)
        self._links.append([[] for _ in range(level + 1)])

        if self.entry_point is None:
            self.entry_point = slot
            self.max_level = level
            return slot

        # Above the new node's level, one greedy hop per layer is enough to
        # get close to where it belongs; it only needs links from its own
        # level down.
        entry = self._descend(query, stop_at=level)
        candidates: list[Scored] = [entry]
        for layer in range(min(level, self.max_level), -1, -1):
            candidates = self._search_layer(
                query, candidates, self.params.ef_construction, layer
            )
            self._connect(slot, candidates, layer)

        if level > self.max_level:
            self.entry_point = slot
            self.max_level = level
        return slot

    def _connect(self, slot: int, candidates: list[Scored], layer: int) -> None:
        """Link a new node to its chosen neighbors in both directions."""
        neighbors = self._select(candidates, self.params.m)
        self._links[slot][layer] = neighbors
        limit = self.params.max_links_layer0 if layer == 0 else self.params.m
        for neighbor in neighbors:
            neighbor_links = self._links[neighbor][layer]
            neighbor_links.append(slot)
            if len(neighbor_links) > limit:
                self._shrink(neighbor, layer, limit)

    def _shrink(self, node: int, layer: int, limit: int) -> None:
        """Cut a node's links on one layer back down to ``limit``.

        Re-running the same diversity heuristic, instead of dropping the
        farthest link, keeps links that bridge to other regions of the graph.
        """
        links = self._links[node][layer]
        dists = self._store.distances_to(self._store.get(node), links)
        scored = sorted(zip(dists.tolist(), links, strict=True))
        self._links[node][layer] = self._select(scored, limit)

    # Neighbor selection (Algorithm 4)

    def _select(self, candidates: list[Scored], m: int) -> list[int]:
        """Pick up to ``m`` diverse neighbors from candidates sorted by distance.

        A candidate is kept only if it is closer to the base node than to
        every neighbor already kept. Keeping only the m closest would spend
        every link inside one tight cluster and leave the graph poorly
        connected between clusters. This rule spreads links in different
        directions, which is what lets searches escape a cluster.
        """
        if len(candidates) <= m:
            return [node for _, node in candidates]
        selected: list[int] = []
        for dist, node in candidates:
            if len(selected) == m:
                break
            if selected:
                node_vector = self._store.get(node)
                to_selected = self._store.distances_to(node_vector, selected)
                if dist >= float(to_selected.min()):
                    continue  # an already-kept neighbor covers this direction
            selected.append(node)
        return selected

    # Search (Algorithms 2 and 5)

    def search(self, query: ArrayLike, k: int = 10, ef: int | None = None) -> list[Hit]:
        """Return up to ``k`` ``(slot, distance)`` pairs, closest first.

        ``ef`` is the beam width on layer 0 (default ``ef_search``). Larger
        values find more of the true nearest neighbors but take longer.
        """
        if k <= 0:
            raise ValueError("k must be positive")
        if self.entry_point is None:
            return []
        query_vector = prepare(query, self.dim, self.metric)
        beam = max(ef if ef is not None else self.params.ef_search, k)
        entry = self._descend(query_vector, stop_at=0)
        found = self._search_layer(query_vector, [entry], beam, 0)
        return [(node, dist) for dist, node in found[:k]]

    def _descend(self, query: Vector, stop_at: int) -> Scored:
        """Walk greedily from the top layer down to ``stop_at`` (exclusive)."""
        assert self.entry_point is not None
        node = self.entry_point
        dist = distance(self.metric, query, self._store.get(node))
        for layer in range(self.max_level, stop_at, -1):
            node, dist = self._greedy(query, node, dist, layer)
        return dist, node

    def _greedy(
        self, query: Vector, node: int, dist: float, layer: int
    ) -> tuple[int, float]:
        """Hop to whichever neighbor is closer until none is (search with ef = 1)."""
        while True:
            links = self._links[node][layer]
            if not links:
                return node, dist
            dists = self._store.distances_to(query, links)
            best = int(np.argmin(dists))
            if float(dists[best]) >= dist:
                return node, dist
            node, dist = links[best], float(dists[best])

    def _search_layer(
        self, query: Vector, entry: list[Scored], ef: int, layer: int
    ) -> list[Scored]:
        """Beam search on one layer; returns up to ``ef`` nodes, closest first.

        Two heaps: ``candidates`` (min-heap) is the frontier still to expand,
        and ``results`` (a max-heap, via negated distances) holds the best
        ``ef`` found so far, so its worst member is always at the top.
        """
        visited = {node for _, node in entry}
        candidates = list(entry)
        heapq.heapify(candidates)
        results = [(-dist, node) for dist, node in entry]
        heapq.heapify(results)
        while len(results) > ef:
            heapq.heappop(results)

        while candidates:
            dist, node = heapq.heappop(candidates)
            # Every remaining candidate is farther than our worst result, so
            # expanding them cannot improve the answer.
            if dist > -results[0][0]:
                break
            unvisited = [n for n in self._links[node][layer] if n not in visited]
            if not unvisited:
                continue
            visited.update(unvisited)
            # One vectorized distance call per expanded node, rather than one
            # Python-level call per neighbor, is the main speed trick here.
            dists = self._store.distances_to(query, unvisited)
            worst = -results[0][0]
            for neighbor_dist, neighbor in zip(dists.tolist(), unvisited, strict=True):
                if len(results) < ef or neighbor_dist < worst:
                    heapq.heappush(candidates, (neighbor_dist, neighbor))
                    heapq.heappush(results, (-neighbor_dist, neighbor))
                    if len(results) > ef:
                        heapq.heappop(results)
                    worst = -results[0][0]
        return sorted((-neg_dist, node) for neg_dist, node in results)
