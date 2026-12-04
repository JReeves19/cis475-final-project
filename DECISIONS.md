# Design Decision Log

Working log; the submitted one-page version is condensed from this. Each entry:
decision, alternatives considered, evidence.

## D1. Synthetic jittered-grid city of 40 intersections
- **Decision:** 5 x 8 grid with +/-0.3 km jitter, ~12% random closures (connectivity kept), ~15% diagonals, middle row/column as 60 km/h arterials, other roads 30/40 km/h. 3 hospitals (2-4 beds), 2 stations, 4 quadrant zones.
- **Alternatives:** real OpenStreetMap extract (too large, needs extra libraries); random geometric graph (crossing edges, unrealistic, harder to read on screen).
- **Evidence:** 40 nodes / ~65 edges keeps every search under a millisecond, so 20+ instances per level and 100-episode experiments run in seconds; the spec warns against graphs too large for fast experiments.

## D2. Congestion multipliers are always >= 1 (1.0 / 1.5 / 2.5); the adversary can only block
- **Decision:** congestion and blocking can only slow a road down, never speed it up.
- **Alternatives:** allow a "fast lane" multiplier < 1, then scale every heuristic by the minimum multiplier.
- **Evidence:** both heuristic proofs rely on current cost >= base cost. The spec lists multipliers < 1 as a common pitfall. Test `test_alt_stays_admissible_when_edges_blocked` checks admissibility against the true cost after 20 random blocks.

## D3. Heuristic 1: Euclidean distance / max speed
- **Decision:** h = straight-line km / (60 km/h) in minutes.
- **Alternatives:** Manhattan distance (NOT admissible here: diagonals and jitter make some roads shorter than the Manhattan distance).
- **Evidence:** zero consistency violations on all 60 test instances. It is loose (most roads are 30-40 km/h, not 60), so it expands ~50% of UCS's nodes.

## D4. Heuristic 2: ALT landmarks on the BASE graph, farthest-point selection
- **Decision:** precompute base-cost Dijkstra tables from k landmarks once per map; h = max_L |d(L,g) - d(L,n)|.
- **Alternatives:** recompute landmark tables on the current congested graph each tick (tighter, but becomes inadmissible when congestion clears); random landmark placement (looser bounds).
- **Evidence (20 instances per level, mean nodes expanded):**

  | level | UCS | Euclid | ALT k=2 | ALT k=4 |
  |---|---|---|---|---|
  | easy | 22.8 | 11.3 | 8.8 | 7.0 |
  | medium | 19.8 | 10.1 | 8.5 | 7.2 |
  | hard | 20.8 | 13.0 | 9.1 | 8.3 |

  ALT's advantage shrinks on "hard" because congestion pushes the true cost further above the base-graph bound.

## D5. Identical counting conventions for all search algorithms
- **Decision:** one `best_first` routine serves UCS (h = 0) and A*. generated = frontier pushes, expanded = non-stale pops, max_frontier = peak heap size; ties broken by larger g.
- **Alternatives:** separate UCS and A* implementations (risk of counting differences making the comparison unfair).
- **Evidence:** the comparison measures only the effect of the heuristic.

## D6. Weighted-A* knob (`h_weight`) exposed
- **Decision:** f = g + w*h, default w = 1.
- **Rationale:** the challenge round may multiply a heuristic by 1.5. With w = 1.5, A* can return a suboptimal route but expands fewer nodes; test `test_weighted_astar_never_better_than_optimal` checks it never beats UCS.

## D7. No graph library
- **Decision:** our own adjacency lists and Dijkstra.
- **Alternatives:** networkx (convenient, but the course forbids pre-built search libraries for core algorithms, and it adds a dependency to the clean-checkout demo).
