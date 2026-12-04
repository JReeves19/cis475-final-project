"""Component 3: MDP planning -- generic solvers + the ambulance staging MDP.

Generic MDP representation
--------------------------
    states        list of hashable states
    actions[s]    list of actions available in s (empty for terminal states)
    T[(s, a)]     list of (probability, next_state, reward) outcomes
    terminal_value[s]  fixed value of a terminal state (default 0)
Bellman backup used everywhere (same form as MDP Explorer):
    Q(s, a) = sum_{s'} T(s, a, s') [ R(s, a, s') + gamma V(s') ]
    V(s)    = max_a Q(s, a)

Staging MDP (Option 1, Module 4)
--------------------------------
State   (counts, demand): counts[z] = idle ambulances staged in zone z
        (4 units over 4 zones -> C(7,3) = 35 splits), demand in {0 low, 1 high}
        -> 70 states.
Action  "stay", or (i, j): move one unit from zone i to zone j (needs counts[i] > 0).
Step    1. the move happens: reward -= move_cost * D[i][j]
        2. with prob 1 - lam[d] no incident; with prob lam[d] * w[d][z] an
           incident appears in zone z. The nearest staged unit k (smallest
           D[k][z]) responds: reward -= D[k][z] (response minutes). After the
           job, that unit is back in the zone of the hospital nearest z.
        3. demand switches: P(d' | d) = P_DEMAND[d][d'].
D[k][z] = base travel time between zone representative nodes on the city
graph (D[z][z] = mean time from the representative to the zone's nodes), so
the MDP uses the same map as the search component.
Abstraction: busy time is folded into the step (a responding unit reappears
at a hospital zone), so the state never tracks individual vehicle positions.
"""
from __future__ import annotations

import itertools
import math
import time
from dataclasses import dataclass, field

import numpy as np

STAY = "stay"


# ======================================================== generic MDP
@dataclass
class MDP:
    states: list
    actions: dict
    T: dict
    gamma: float = 0.9
    terminal_value: dict = field(default_factory=dict)

    def __post_init__(self):
        self.index = {s: i for i, s in enumerate(self.states)}
        for s in self.states:
            for a in self.actions[s]:
                p = sum(o[0] for o in self.T[(s, a)])
                assert abs(p - 1.0) < 1e-9, f"T({s},{a}) sums to {p}"

    def is_terminal(self, s) -> bool:
        return not self.actions[s]

    def q(self, V: dict, s, a) -> float:
        return sum(p * (r + self.gamma * V[s2]) for p, s2, r in self.T[(s, a)])

    def q_values(self, V: dict, s) -> dict:
        return {a: self.q(V, s, a) for a in self.actions[s]}

    def greedy(self, V: dict, tol: float = 1e-9) -> dict:
        """argmax_a Q(s,a); ties broken by the order of actions[s]."""
        pi = {}
        for s in self.states:
            if self.is_terminal(s):
                pi[s] = None
                continue
            qs = self.q_values(V, s)
            best = max(qs.values())
            pi[s] = next(a for a in self.actions[s] if qs[a] >= best - tol)
        return pi

    def initial_values(self) -> dict:
        return {s: (self.terminal_value.get(s, 0.0) if self.is_terminal(s) else 0.0)
                for s in self.states}


@dataclass
class SolveResult:
    method: str
    V: dict
    policy: dict
    iterations: int
    runtime_ms: float
    history: list = field(default_factory=list)   # VI: V after each sweep; PI: (policy, V) per step
    deltas: list = field(default_factory=list)


def value_iteration(mdp: MDP, theta: float = 1e-6, max_iter: int = 10_000,
                    record: bool = True) -> SolveResult:
    """Synchronous VI: V_{k+1}(s) = max_a sum T [R + gamma V_k(s')].
    Stops when max_s |V_{k+1}(s) - V_k(s)| < theta."""
    t0 = time.perf_counter()
    V = mdp.initial_values()
    hist = [dict(V)] if record else []
    deltas = []
    k = 0
    for k in range(1, max_iter + 1):
        newV = {}
        for s in mdp.states:
            if mdp.is_terminal(s):
                newV[s] = V[s]
            else:
                newV[s] = max(mdp.q(V, s, a) for a in mdp.actions[s])
        delta = max(abs(newV[s] - V[s]) for s in mdp.states)
        V = newV
        deltas.append(delta)
        if record:
            hist.append(dict(V))
        if delta < theta:
            break
    return SolveResult("VI", V, mdp.greedy(V), k, (time.perf_counter() - t0) * 1e3, hist, deltas)


def value_iteration_step(mdp: MDP, V: dict) -> dict:
    """One synchronous sweep (used by the visualizer's 'step' button)."""
    return {s: (V[s] if mdp.is_terminal(s) else max(mdp.q(V, s, a) for a in mdp.actions[s]))
            for s in mdp.states}


def evaluate_policy(mdp: MDP, pi: dict) -> dict:
    """Exact policy evaluation: solve (I - gamma P_pi) V = R_pi."""
    n = len(mdp.states)
    A = np.eye(n)
    b = np.zeros(n)
    for s in mdp.states:
        i = mdp.index[s]
        if mdp.is_terminal(s):
            b[i] = mdp.terminal_value.get(s, 0.0)
            continue
        for p, s2, r in mdp.T[(s, pi[s])]:
            A[i, mdp.index[s2]] -= mdp.gamma * p
            b[i] += p * r
    v = np.linalg.solve(A, b)
    return {s: float(v[mdp.index[s]]) for s in mdp.states}


def policy_iteration(mdp: MDP, max_iter: int = 1000, record: bool = True) -> SolveResult:
    """Policy Iteration: exact evaluation, then greedy improvement. The policy
    only changes in a state if a strictly better action exists (by more than
    1e-9), so it cannot cycle between tied actions. Starts from 'first action'."""
    t0 = time.perf_counter()
    pi = {s: (mdp.actions[s][0] if mdp.actions[s] else None) for s in mdp.states}
    hist = []
    k = 0
    for k in range(1, max_iter + 1):
        V = evaluate_policy(mdp, pi)
        if record:
            hist.append((dict(pi), dict(V)))
        stable = True
        for s in mdp.states:
            if mdp.is_terminal(s):
                continue
            qs = mdp.q_values(V, s)
            best = max(qs.values())
            if qs[pi[s]] < best - 1e-9:
                pi[s] = next(a for a in mdp.actions[s] if qs[a] >= best - 1e-9)
                stable = False
        if stable:
            break
    V = evaluate_policy(mdp, pi)
    return SolveResult("PI", V, dict(pi), k, (time.perf_counter() - t0) * 1e3, hist)


def policy_agreement(mdp: MDP, pi1: dict, pi2: dict, V: dict | None = None,
                     tol: float = 1e-6) -> float:
    """Fraction of non-terminal states where the policies agree. If V is
    given, an action counts as agreeing when it is tied-optimal under V
    (Q within tol of the max), so ties do not count as disagreements."""
    states = [s for s in mdp.states if not mdp.is_terminal(s)]
    same = 0
    for s in states:
        if pi1[s] == pi2[s]:
            same += 1
        elif V is not None:
            qs = mdp.q_values(V, s)
            best = max(qs.values())
            if qs[pi1[s]] >= best - tol and qs[pi2[s]] >= best - tol:
                same += 1
    return same / len(states)


# ===================================================== staging MDP
P_DEMAND = ((0.8, 0.2), (0.3, 0.7))


@dataclass
class StagingParams:
    D: list                         # zone travel-time matrix (minutes)
    return_zone: list               # zone a unit ends up in after an incident in zone z
    n_units: int = 4
    gamma: float = 0.9
    move_cost: float = 0.2          # reward units per minute of repositioning drive (see DECISIONS D15)
    lam: tuple = (0.4, 0.8)         # P(an incident this step | demand low / high)
    zone_w: tuple = ((0.25, 0.25, 0.25, 0.25),     # low demand: spread out
                     (0.40, 0.15, 0.15, 0.30))     # high demand: zone 0 and 3 hot spots
    p_demand: tuple = P_DEMAND

    @property
    def n_zones(self) -> int:
        return len(self.D)


def zone_geometry(city) -> tuple[list, list, list]:
    """(D matrix, return_zone, zone representative nodes) from the city graph,
    using BASE travel times (staging is a long-horizon decision, so we plan on
    typical, uncongested times)."""
    from .search import dijkstra_base
    nz = 4
    reps = []
    for z in range(nz):
        members = city.nodes_in_zone(z)
        cen = city.coords[members].mean(axis=0)
        reps.append(min(members, key=lambda i: float(((city.coords[i] - cen) ** 2).sum())))
    dist = {r: dijkstra_base(city, r) for r in reps}
    D = [[0.0] * nz for _ in range(nz)]
    for k in range(nz):
        for z in range(nz):
            if k == z:
                D[k][z] = float(np.mean([dist[reps[z]][i] for i in city.nodes_in_zone(z)]))
            else:
                D[k][z] = dist[reps[k]][reps[z]]
    hosp_dist = {h: dijkstra_base(city, h) for h in city.hospitals}
    return_zone = []
    for z in range(nz):
        h = min(city.hospitals, key=lambda h: hosp_dist[h][reps[z]])
        return_zone.append(city.zone[h])
    return [[round(x, 3) for x in row] for row in D], return_zone, reps


def staging_states(n_units: int = 4, n_zones: int = 4) -> list:
    splits = [c for c in itertools.product(range(n_units + 1), repeat=n_zones)
              if sum(c) == n_units]
    return [(c, d) for d in (0, 1) for c in splits]


def staging_actions(counts: tuple) -> list:
    acts = [STAY]
    for i in range(len(counts)):
        if counts[i] == 0:
            continue
        for j in range(len(counts)):
            if j != i:
                acts.append((i, j))
    return acts


def apply_move(counts: tuple, a) -> tuple:
    if a == STAY:
        return counts
    i, j = a
    c = list(counts)
    c[i] -= 1
    c[j] += 1
    return tuple(c)


def responder(counts: tuple, z: int, D: list) -> int:
    """Zone of the nearest staged unit to an incident in zone z (ties -> lowest zone)."""
    return min((k for k in range(len(counts)) if counts[k] > 0), key=lambda k: (D[k][z], k))


def build_staging_mdp(p: StagingParams) -> MDP:
    states = staging_states(p.n_units, p.n_zones)
    actions = {s: staging_actions(s[0]) for s in states}
    T = {}
    for s in states:
        counts, d = s
        for a in actions[s]:
            c1 = apply_move(counts, a)
            move_r = 0.0 if a == STAY else -p.move_cost * p.D[a[0]][a[1]]
            outcomes = {}
            events = [(1.0 - p.lam[d], None)] + [(p.lam[d] * p.zone_w[d][z], z) for z in range(p.n_zones)]
            for pe, z in events:
                if pe <= 0:
                    continue
                if z is None:
                    c2, r = c1, move_r
                else:
                    k = responder(c1, z, p.D)
                    c2 = list(c1)
                    c2[k] -= 1
                    c2[p.return_zone[z]] += 1
                    c2, r = tuple(c2), move_r - p.D[k][z]
                for d2 in (0, 1):
                    pd = p.p_demand[d][d2]
                    if pd <= 0:
                        continue
                    key = ((c2, d2), round(r, 9))
                    outcomes[key] = outcomes.get(key, 0.0) + pe * pd
            T[(s, a)] = [(prob, s2, r) for (s2, r), prob in outcomes.items()]
    return MDP(states, actions, T, gamma=p.gamma)


def make_staging(city, **overrides) -> tuple[MDP, StagingParams]:
    D, rz, _ = zone_geometry(city)
    p = StagingParams(D=D, return_zone=rz, **overrides)
    return build_staging_mdp(p), p


# ---------------------------------------------------------- baselines
def return_to_base_policy(mdp: MDP, base: tuple) -> dict:
    """Naive baseline: if the split differs from the home split `base`, move
    one unit from the most over-staffed zone to the most under-staffed zone;
    otherwise stay. Ignores demand."""
    pi = {}
    for s in mdp.states:
        counts, _ = s
        diff = [c - b for c, b in zip(counts, base)]
        if all(x == 0 for x in diff):
            pi[s] = STAY
        else:
            i = max(range(len(diff)), key=lambda z: diff[z])
            j = min(range(len(diff)), key=lambda z: diff[z])
            pi[s] = (i, j)
    return pi


def never_move_policy(mdp: MDP) -> dict:
    return {s: STAY for s in mdp.states}


def station_base(city) -> tuple:
    """Home split: units divided evenly between the station zones."""
    zs = [city.zone[s] for s in city.stations]
    base = [0, 0, 0, 0]
    for i in range(4):
        base[zs[i % len(zs)]] += 1
    return tuple(base)


def mean_value(mdp: MDP, V: dict, start_dist: dict | None = None) -> float:
    """Average V over states (uniform), or under a given start distribution."""
    if start_dist is None:
        return float(np.mean([V[s] for s in mdp.states]))
    return float(sum(p * V[s] for s, p in start_dist.items()))


def sensitivity(city, param: str, values, base_overrides: dict | None = None) -> list[dict]:
    """Re-solve the staging MDP for each value of one parameter and compare
    with the baseline policy. param in {"gamma", "move_cost", "p_up", "lam_high"}:
      p_up      = P(demand low -> high)
      lam_high  = P(incident | high demand)
    Returns rows with % of states whose optimal action changed, % of states
    that reposition, and the mean optimal value."""
    base_overrides = base_overrides or {}
    base_mdp, _ = make_staging(city, **base_overrides)
    base_pi = value_iteration(base_mdp).policy
    rows = []
    for v in values:
        kw = dict(base_overrides)
        if param == "p_up":
            kw["p_demand"] = ((1 - v, v), P_DEMAND[1])
        elif param == "lam_high":
            kw["lam"] = (StagingParams.lam[0], v)
        else:
            kw[param] = v
        mdp, _ = make_staging(city, **kw)
        vi = value_iteration(mdp)
        changed = sum(vi.policy[s] != base_pi[s] for s in mdp.states)
        moving = sum(vi.policy[s] != STAY for s in mdp.states)
        rows.append({"param": param, "value": v, "iterations": vi.iterations,
                     "changed_pct": 100 * changed / len(mdp.states),
                     "moving_pct": 100 * moving / len(mdp.states),
                     "mean_V": mean_value(mdp, vi.V)})
    return rows


def policy_label(a) -> str:
    return "stay" if a == STAY else f"{a[0]}->{a[1]}"
