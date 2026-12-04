"""Component 1: Uniform-Cost Search and A* on the city graph.

Heuristics (estimate of remaining travel time in minutes)
---------------------------------------------------------
h_euclid(n) = euclid(n, goal) / v_max * MIN_CONGESTION_MULT
    Admissible: every road is a straight segment, so any path from n to goal
    is at least euclid(n, goal) km long; nothing drives faster than v_max and
    no congestion multiplier is below 1, so the true time is >= h.
    Consistent: for an edge (n, m), euclid(n, g) <= len(n, m) + euclid(m, g)
    (triangle inequality in the plane); dividing by v_max gives
    h(n) <= len(n,m)/v_max + h(m) <= c(n, m) + h(m).

h_alt(n) = max over landmarks L of |d(L, goal) - d(L, n)|
    d(.,.) are shortest-path times on the BASE (uncongested, unblocked) graph,
    precomputed once per landmark with Dijkstra.
    Triangle inequality on base distances: d(L, g) <= d(L, n) + d(n, g) and
    d(L, n) <= d(L, g) + d(g, n), so |d(L, g) - d(L, n)| <= d(n, g) on the
    base graph. Current costs are >= base costs (multipliers >= 1, blocks are
    infinite), so d_base(n, g) <= d_now(n, g): admissible.
    Consistent: |d(L,g) - d(L,n)| - |d(L,g) - d(L,m)| <= |d(L,n) - d(L,m)|
    <= d_base(n, m) <= base_time(n, m) <= c(n, m), per landmark, so the max
    over landmarks also satisfies h(n) <= c(n, m) + h(m).

Where they can fail: if a congestion multiplier below 1 existed (a "fast
lane"), or if landmark distances were computed on a CONGESTED snapshot that
later cleared, both bounds could overestimate. We prevent both by design.

Weighted A* (f = g + w*h with w > 1) is exposed for the challenge round; it is
no longer guaranteed optimal.
"""
from __future__ import annotations

import heapq
import math
import time
from dataclasses import dataclass, field
from typing import Callable

from .city import City, MIN_CONGESTION_MULT

Heuristic = Callable[[int], float]


@dataclass
class SearchResult:
    algorithm: str
    start: int
    goal: int
    path: list[int] | None
    cost: float
    expanded: int
    generated: int
    max_frontier: int
    runtime_ms: float
    # trace[i] = one expansion: {"node", "g", "h", "f", "pushed": [(v, g, h), ...]}
    trace: list[dict] = field(default_factory=list)

    @property
    def found(self) -> bool:
        return self.path is not None

    def summary(self) -> dict:
        return {"algorithm": self.algorithm, "cost": round(self.cost, 4),
                "expanded": self.expanded, "generated": self.generated,
                "max_frontier": self.max_frontier,
                "runtime_ms": round(self.runtime_ms, 3),
                "path_len": len(self.path) if self.path else 0}


# --------------------------------------------------------------- heuristics
def h_zero(goal: int) -> Heuristic:
    return lambda n: 0.0


def h_euclid(city: City, goal: int) -> Heuristic:
    vmax = city.v_max_km_per_min
    g = city.coords[goal]
    coords = city.coords

    def h(n: int) -> float:
        dx, dy = coords[n] - g
        return math.hypot(dx, dy) / vmax * MIN_CONGESTION_MULT
    return h


def dijkstra_base(city: City, source: int) -> list[float]:
    """Shortest base travel time from source to every node (ignores congestion
    and blocks). Used only to precompute landmark tables."""
    dist = [math.inf] * city.n
    dist[source] = 0.0
    pq = [(0.0, source)]
    while pq:
        d, u = heapq.heappop(pq)
        if d > dist[u]:
            continue
        for v in city.adj[u]:
            nd = d + city.base_time(u, v)
            if nd < dist[v]:
                dist[v] = nd
                heapq.heappush(pq, (nd, v))
    return dist


class Landmarks:
    """ALT preprocessing: base shortest-path tables from k landmark nodes.

    Landmarks are picked by farthest-point selection (start from the node
    farthest from node 0, then repeatedly add the node that maximises its
    minimum distance to the chosen set), which spreads them to the city's
    periphery where they give the tightest bounds.
    """

    def __init__(self, city: City, k: int = 3, landmarks: list[int] | None = None):
        self.city = city
        if landmarks is None:
            landmarks = self.select(city, k)
        self.nodes = list(landmarks)
        self.table = {L: dijkstra_base(city, L) for L in self.nodes}

    @staticmethod
    def select(city: City, k: int) -> list[int]:
        d0 = dijkstra_base(city, 0)
        chosen = [max(range(city.n), key=lambda i: d0[i])]
        mind = dijkstra_base(city, chosen[0])
        while len(chosen) < k:
            nxt = max(range(city.n), key=lambda i: mind[i])
            chosen.append(nxt)
            dn = dijkstra_base(city, nxt)
            mind = [min(a, b) for a, b in zip(mind, dn)]
        return chosen

    def heuristic(self, goal: int) -> Heuristic:
        rows = [(self.table[L][goal], self.table[L]) for L in self.nodes]

        def h(n: int) -> float:
            return max(abs(dg - t[n]) for dg, t in rows)
        return h


def make_heuristic(name: str, city: City, goal: int,
                   landmarks: Landmarks | None = None) -> Heuristic:
    if name in ("zero", "ucs", "none"):
        return h_zero(goal)
    if name == "euclid":
        return h_euclid(city, goal)
    if name == "alt":
        if landmarks is None:
            landmarks = Landmarks(city)
        return landmarks.heuristic(goal)
    raise ValueError(f"unknown heuristic {name!r}")


# ----------------------------------------------------------------- search
def best_first(city: City, start: int, goal: int, h: Heuristic,
               weight: float = 1.0, name: str = "A*",
               trace: bool = False) -> SearchResult:
    """Graph-search A* (UCS when h == 0).

    Counting conventions (identical for every algorithm so they are comparable):
      generated    = nodes pushed onto the frontier (including the start)
      expanded     = nodes popped and expanded (stale duplicates are skipped
                     and not counted)
      max_frontier = largest heap size observed
    Ties on f are broken by larger g (deeper first), then insertion order.
    """
    t0 = time.perf_counter()
    g_best = {start: 0.0}
    parent: dict[int, int | None] = {start: None}
    closed: set[int] = set()
    counter = 0
    h0 = h(start)
    frontier = [(weight * h0, -0.0, counter, start)]
    generated, expanded, max_frontier = 1, 0, 1
    steps: list[dict] = []

    while frontier:
        f, neg_g, _, u = heapq.heappop(frontier)
        if u in closed:
            continue
        g = -neg_g
        closed.add(u)
        expanded += 1
        step = {"node": u, "g": g, "h": h(u), "f": g + weight * h(u), "pushed": []} if trace else None
        if u == goal:
            if trace:
                steps.append(step)
            path = _reconstruct(parent, goal)
            return SearchResult(name, start, goal, path, g, expanded, generated,
                                max_frontier, (time.perf_counter() - t0) * 1e3, steps)
        for v, c in city.neighbors(u):
            if v in closed:
                continue
            ng = g + c
            if ng < g_best.get(v, math.inf):
                g_best[v] = ng
                parent[v] = u
                counter += 1
                hv = h(v)
                heapq.heappush(frontier, (ng + weight * hv, -ng, counter, v))
                generated += 1
                if trace:
                    step["pushed"].append((v, ng, hv))
        max_frontier = max(max_frontier, len(frontier))
        if trace:
            steps.append(step)

    return SearchResult(name, start, goal, None, math.inf, expanded, generated,
                        max_frontier, (time.perf_counter() - t0) * 1e3, steps)


def _reconstruct(parent: dict[int, int | None], goal: int) -> list[int]:
    path, n = [], goal
    while n is not None:
        path.append(n)
        n = parent[n]
    return path[::-1]


def ucs(city: City, start: int, goal: int, trace: bool = False) -> SearchResult:
    return best_first(city, start, goal, h_zero(goal), name="UCS", trace=trace)


def astar(city: City, start: int, goal: int, heuristic: str = "alt",
          landmarks: Landmarks | None = None, weight: float = 1.0,
          trace: bool = False) -> SearchResult:
    h = make_heuristic(heuristic, city, goal, landmarks)
    label = f"A*({heuristic}{'' if weight == 1.0 else f', w={weight}'})"
    return best_first(city, start, goal, h, weight=weight, name=label, trace=trace)


def plan(city: City, start: int, goal: int, algorithm: str = "alt",
         landmarks: Landmarks | None = None, weight: float = 1.0,
         trace: bool = False) -> SearchResult:
    """Single entry point used by the simulator: algorithm in
    {"ucs", "euclid", "alt"}."""
    if algorithm == "ucs":
        return ucs(city, start, goal, trace)
    return astar(city, start, goal, algorithm, landmarks, weight, trace)


# --------------------------------------------------------- consistency check
def consistency_violations(city: City, h: Heuristic, goal: int,
                           eps: float = 1e-9) -> list[tuple[int, int, float]]:
    """Empirical check on the CURRENT costs: every directed edge (u, v) must
    satisfy h(u) <= c(u, v) + h(v), and h(goal) must be 0. Returns the list of
    violating edges with the size of the violation."""
    bad = []
    if abs(h(goal)) > eps:
        bad.append((goal, goal, h(goal)))
    for u in range(city.n):
        for v, c in city.neighbors(u):
            gap = h(u) - (c + h(v))
            if gap > eps:
                bad.append((u, v, gap))
    return bad


def route_to_incident_and_hospital(city: City, start: int, incident: int,
                                   hospitals: list[int], algorithm: str = "alt",
                                   landmarks: Landmarks | None = None,
                                   weight: float = 1.0):
    """Two-leg dispatch route: start -> incident -> nearest (by current travel
    time) hospital from the given list of hospitals with free beds.
    Returns (leg1, leg2) SearchResults; leg2 is None if no hospital reachable."""
    leg1 = plan(city, start, incident, algorithm, landmarks, weight)
    best = None
    for hsp in hospitals:
        r = plan(city, incident, hsp, algorithm, landmarks, weight)
        if r.found and (best is None or r.cost < best.cost):
            best = r
    return leg1, best
