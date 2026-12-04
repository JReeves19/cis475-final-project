"""Search optimality and heuristic tests (Component 1)."""
import math

import numpy as np
import pytest

from dispatch.city import generate_city
from dispatch.config import DIFFICULTY
from dispatch.search import (Landmarks, astar, consistency_violations,
                             h_euclid, ucs)

N_INSTANCES = 20


def instances(level: str):
    """20 randomized (city, start, goal) instances for a difficulty level."""
    prof = DIFFICULTY[level]
    rng = np.random.default_rng(1000 + prof["seed"])
    for i in range(N_INSTANCES):
        city = generate_city(seed=int(rng.integers(1_000_000)))
        city.set_congestion(rng, prof["p_medium"], prof["p_high"])
        s, g = rng.choice(city.n, size=2, replace=False)
        yield city, int(s), int(g)


@pytest.mark.parametrize("level", list(DIFFICULTY))
def test_astar_matches_ucs_cost(level):
    for city, s, g in instances(level):
        lm = Landmarks(city, k=3)
        base = ucs(city, s, g)
        assert base.found
        for hname in ("euclid", "alt"):
            r = astar(city, s, g, hname, landmarks=lm)
            assert math.isclose(r.cost, base.cost, rel_tol=1e-9), (level, hname)
            assert r.expanded <= base.expanded


@pytest.mark.parametrize("level", list(DIFFICULTY))
def test_heuristics_consistent(level):
    for city, s, g in instances(level):
        lm = Landmarks(city, k=3)
        assert consistency_violations(city, h_euclid(city, g), g) == []
        assert consistency_violations(city, lm.heuristic(g), g) == []


def test_alt_stays_admissible_when_edges_blocked():
    """Adversary blocks raise costs, so base-graph landmarks stay admissible."""
    rng = np.random.default_rng(7)
    city = generate_city(seed=42)
    lm = Landmarks(city, k=4)
    for _ in range(20):
        e = city.edges[int(rng.integers(len(city.edges)))]
        city.blocked.add(e)
        if not city.is_connected():
            city.blocked.discard(e)
    for g in range(0, city.n, 5):
        h = lm.heuristic(g)
        for s in range(city.n):
            true = ucs(city, s, g).cost
            assert h(s) <= true + 1e-9
        assert consistency_violations(city, h, g) == []


def test_path_cost_matches_edge_sum():
    city = generate_city(seed=5)
    r = astar(city, 0, city.n - 1, "alt")
    total = sum(city.cost(a, b) for a, b in zip(r.path, r.path[1:]))
    assert math.isclose(total, r.cost)


def test_weighted_astar_never_better_than_optimal():
    for city, s, g in instances("hard"):
        opt = ucs(city, s, g).cost
        w = astar(city, s, g, "euclid", weight=1.5).cost
        assert w >= opt - 1e-9


def test_map_roundtrip(tmp_path):
    city = generate_city(seed=9)
    p = tmp_path / "map.json"
    city.save(str(p))
    from dispatch.city import City
    c2 = City.load(str(p))
    assert c2.edges == city.edges and c2.hospitals == city.hospitals
    assert math.isclose(ucs(c2, 0, 39).cost, ucs(city, 0, 39).cost, rel_tol=1e-3)  # coords rounded to 0.1 m in JSON
