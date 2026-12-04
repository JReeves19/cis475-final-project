"""Weighted city graph for the dispatch domain.

Model
-----
* Intersections sit on a jittered rows x cols grid (default 5 x 8 = 40 nodes),
  coordinates in kilometres.
* Roads are straight segments, so an edge's length equals the Euclidean
  distance between its endpoints.
* Each road has a speed limit (km/h). Base travel time in minutes is
  length / speed * 60.
* Each road has a congestion level (low / medium / high) that MULTIPLIES the
  base time by 1.0 / 1.5 / 2.5. Multipliers are never below 1, so congestion
  can only make a road slower; this is what keeps both A* heuristics
  admissible during an episode (see search.py).
* An adversary may BLOCK an edge (infinite cost); blocking also only raises
  costs.
* The city is split into 4 zones (quadrants) used by the staging MDP.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field

import numpy as np

CONGESTION_MULT = {"low": 1.0, "medium": 1.5, "high": 2.5}
MIN_CONGESTION_MULT = min(CONGESTION_MULT.values())   # = 1.0, used by heuristics
ARTERIAL_SPEED = 60.0   # km/h
LOCAL_SPEEDS = (30.0, 40.0)
N_ZONES = 4


@dataclass
class City:
    coords: np.ndarray                         # (n, 2) km
    speed: dict[tuple[int, int], float]        # undirected edge (u<v) -> km/h
    congestion: dict[tuple[int, int], str]     # edge -> "low"/"medium"/"high"
    hospitals: dict[int, int]                  # node -> bed capacity
    stations: list[int]
    blocked: set[tuple[int, int]] = field(default_factory=set)
    adj: dict[int, list[int]] = field(init=False)
    zone: list[int] = field(init=False)

    def __post_init__(self) -> None:
        self.adj = {i: [] for i in range(self.n)}
        for (u, v) in self.speed:
            self.adj[u].append(v)
            self.adj[v].append(u)
        for u in self.adj:
            self.adj[u].sort()
        self.zone = [self._zone_of(i) for i in range(self.n)]

    # ---------------------------------------------------------------- basics
    @property
    def n(self) -> int:
        return len(self.coords)

    @property
    def edges(self) -> list[tuple[int, int]]:
        return sorted(self.speed)

    @property
    def v_max_km_per_min(self) -> float:
        return max(self.speed.values()) / 60.0

    @staticmethod
    def key(u: int, v: int) -> tuple[int, int]:
        return (u, v) if u < v else (v, u)

    def length(self, u: int, v: int) -> float:
        return float(np.linalg.norm(self.coords[u] - self.coords[v]))

    def euclid(self, u: int, v: int) -> float:
        return self.length(u, v)

    def base_time(self, u: int, v: int) -> float:
        """Uncongested, unblocked travel time in minutes."""
        return self.length(u, v) / self.speed[self.key(u, v)] * 60.0

    def cost(self, u: int, v: int) -> float:
        """Current travel time in minutes (congestion applied, inf if blocked)."""
        k = self.key(u, v)
        if k in self.blocked:
            return math.inf
        return self.base_time(u, v) * CONGESTION_MULT[self.congestion[k]]

    def neighbors(self, u: int):
        """Yield (v, current_cost) for every passable road out of u."""
        for v in self.adj[u]:
            c = self.cost(u, v)
            if c < math.inf:
                yield v, c

    def _zone_of(self, i: int) -> int:
        mx, my = self.coords.mean(axis=0)
        x, y = self.coords[i]
        return (1 if x >= mx else 0) + (2 if y >= my else 0)

    def nodes_in_zone(self, z: int) -> list[int]:
        return [i for i in range(self.n) if self.zone[i] == z]

    # ------------------------------------------------------- dynamic changes
    def set_congestion(self, rng: np.random.Generator,
                       p_medium: float, p_high: float) -> None:
        for e in self.speed:
            r = rng.random()
            self.congestion[e] = ("high" if r < p_high
                                  else "medium" if r < p_high + p_medium
                                  else "low")

    def is_connected(self, ignore_blocked: bool = False) -> bool:
        seen, stack = {0}, [0]
        while stack:
            u = stack.pop()
            for v in self.adj[u]:
                if v in seen:
                    continue
                if not ignore_blocked and self.key(u, v) in self.blocked:
                    continue
                seen.add(v)
                stack.append(v)
        return len(seen) == self.n

    def copy(self) -> "City":
        return City(self.coords.copy(), dict(self.speed), dict(self.congestion),
                    dict(self.hospitals), list(self.stations), set(self.blocked))

    # --------------------------------------------------------------- map I/O
    def to_dict(self) -> dict:
        return {
            "nodes": self.coords.round(4).tolist(),
            "edges": [[u, v, self.speed[(u, v)], self.congestion[(u, v)]]
                      for (u, v) in self.edges],
            "hospitals": {str(k): v for k, v in self.hospitals.items()},
            "stations": self.stations,
        }

    def save(self, path: str) -> None:
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=1)

    @classmethod
    def from_dict(cls, d: dict) -> "City":
        coords = np.array(d["nodes"], dtype=float)
        speed, cong = {}, {}
        for u, v, s, c in d["edges"]:
            k = cls.key(int(u), int(v))
            speed[k] = float(s)
            cong[k] = c
        hospitals = {int(k): int(v) for k, v in d["hospitals"].items()}
        return cls(coords, speed, cong, hospitals, [int(s) for s in d["stations"]])

    @classmethod
    def load(cls, path: str) -> "City":
        with open(path, encoding="utf-8") as f:
            return cls.from_dict(json.load(f))


def generate_city(seed: int, rows: int = 5, cols: int = 8, spacing: float = 1.0,
                  jitter: float = 0.3, p_remove: float = 0.12,
                  p_diag: float = 0.15, n_hospitals: int = 3,
                  n_stations: int = 2) -> City:
    """Build a reproducible random city from a seed.

    Grid edges are removed with probability p_remove (only if the graph stays
    connected); one diagonal per grid cell is added with probability p_diag.
    The middle row and middle column are 60 km/h arterials; other roads are
    30 or 40 km/h. Hospitals are placed one per zone (3 zones), stations near
    the centre-left and centre-right.
    """
    rng = np.random.default_rng(seed)
    idx = lambda r, c: r * cols + c  # noqa: E731
    coords = np.array([[c * spacing + rng.uniform(-jitter, jitter),
                        r * spacing + rng.uniform(-jitter, jitter)]
                       for r in range(rows) for c in range(cols)])

    arterial_row, arterial_col = rows // 2, cols // 2
    speed: dict[tuple[int, int], float] = {}

    def road_speed(r1, c1, r2, c2) -> float:
        if (r1 == r2 == arterial_row) or (c1 == c2 == arterial_col):
            return ARTERIAL_SPEED
        return float(rng.choice(LOCAL_SPEEDS))

    for r in range(rows):
        for c in range(cols):
            if c + 1 < cols:
                speed[City.key(idx(r, c), idx(r, c + 1))] = road_speed(r, c, r, c + 1)
            if r + 1 < rows:
                speed[City.key(idx(r, c), idx(r + 1, c))] = road_speed(r, c, r + 1, c)
            if r + 1 < rows and c + 1 < cols and rng.random() < p_diag:
                if rng.random() < 0.5:
                    speed[City.key(idx(r, c), idx(r + 1, c + 1))] = float(rng.choice(LOCAL_SPEEDS))
                else:
                    speed[City.key(idx(r, c + 1), idx(r + 1, c))] = float(rng.choice(LOCAL_SPEEDS))

    # random road closures that keep the network connected (never arterials)
    for e in list(speed):
        if speed[e] == ARTERIAL_SPEED or rng.random() >= p_remove:
            continue
        s = speed.pop(e)
        trial = City(coords, speed, {k: "low" for k in speed}, {}, [])
        if not trial.is_connected():
            speed[e] = s

    congestion = {e: "low" for e in speed}
    city = City(coords, speed, congestion, {}, [])

    # hospitals: one in each of zones 1..n_hospitals, closest to zone centroid
    hospitals: dict[int, int] = {}
    for z in range(1, 1 + n_hospitals):
        members = city.nodes_in_zone(z % N_ZONES)
        centroid = coords[members].mean(axis=0)
        h = min(members, key=lambda i: np.linalg.norm(coords[i] - centroid))
        hospitals[h] = int(rng.integers(2, 5))          # 2-4 beds
    # stations on the arterial row, at 1/4 and 3/4 of the width
    stations = []
    for frac in np.linspace(0, 1, n_stations + 2)[1:-1]:
        c = int(round(frac * (cols - 1)))
        s = idx(arterial_row, c)
        while s in hospitals or s in stations:
            s += 1
        stations.append(s)

    city.hospitals = hospitals
    city.stations = stations
    return city
