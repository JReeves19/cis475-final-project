"""MDP Explorer validation adapters.

MDP Explorer (course tool) has no import, so we cannot paste our 70-state
staging MDP into it. Instead we validate OUR generic solver (the exact code
that solves the staging MDP) by reproducing the tool's own models and
comparing V_k and the policy at every iteration:

  classic   Gridworld preset "Classic Book Grid (3x4)": wall (1,1),
            +1 at (0,3), -1 at (1,3), noise 0.2, living reward 0, gamma 0.9
  dispatch  our city-themed grid (build it in the tool with the click tools):
            an ambulance must reach the incident (+1) while avoiding a pileup
            (-1); walls are closed roads; living reward -0.04 = cost of time
  racing    the tool's Racing MDP (Cool / Warm / Overheated)

Gridworld terminal conventions (we support both, to find which one the tool
uses -- this was a real discrepancy to resolve):
  "fixed"  terminal cells are absorbing with V = their reward from k = 0
  "exit"   (Berkeley CS188) terminal cells have one action, EXIT, that pays
           the reward and moves to an absorbing DONE state; values reach the
           neighbours one iteration later

Usage:
  python -m dispatch.mdp_explorer classic --k 5
  python -m dispatch.mdp_explorer racing --k 5 --gamma 0.9
"""
from __future__ import annotations

import argparse

from .mdp import MDP, policy_iteration, value_iteration

DIRS = {"N": (-1, 0), "S": (1, 0), "W": (0, -1), "E": (0, 1)}
PERP = {"N": ("W", "E"), "S": ("W", "E"), "W": ("N", "S"), "E": ("N", "S")}
DONE = "DONE"

GRIDS = {
    "classic": dict(rows=3, cols=4, walls={(1, 1)}, terminals={(0, 3): 1.0, (1, 3): -1.0},
                    noise=0.2, living=0.0, gamma=0.9),
    # city-themed: incident at top-right, pileup in the middle, two closed roads
    "dispatch": dict(rows=3, cols=4, walls={(1, 1), (0, 1)},
                     terminals={(0, 3): 1.0, (1, 2): -1.0},
                     noise=0.2, living=-0.04, gamma=0.9),
}


def gridworld(rows, cols, walls, terminals, noise=0.2, living=0.0, gamma=0.9,
              convention="fixed") -> MDP:
    cells = [(r, c) for r in range(rows) for c in range(cols) if (r, c) not in walls]
    states = list(cells)
    actions, T, tv = {}, {}, {}

    def move(s, d):
        r, c = s[0] + DIRS[d][0], s[1] + DIRS[d][1]
        if 0 <= r < rows and 0 <= c < cols and (r, c) not in walls:
            return (r, c)
        return s                                     # bump: stay put

    for s in cells:
        if s in terminals:
            if convention == "fixed":
                actions[s] = []
                tv[s] = terminals[s]
            else:
                actions[s] = ["EXIT"]
                T[(s, "EXIT")] = [(1.0, DONE, terminals[s])]
            continue
        actions[s] = list(DIRS)                      # tie order N, S, W, E (as the tool shows)
        for a in DIRS:
            outs = {}
            for d, p in [(a, 1 - noise), (PERP[a][0], noise / 2), (PERP[a][1], noise / 2)]:
                if p > 0:
                    s2 = move(s, d)
                    outs[s2] = outs.get(s2, 0.0) + p
            T[(s, a)] = [(p, s2, living) for s2, p in outs.items()]
    if convention == "exit":
        states.append(DONE)
        actions[DONE] = []
        tv[DONE] = 0.0
    return MDP(states, actions, T, gamma=gamma, terminal_value=tv)


def racing(gamma=0.9) -> MDP:
    states = ["Cool", "Warm", "Overheated"]
    actions = {"Cool": ["Slow", "Fast"], "Warm": ["Slow", "Fast"], "Overheated": []}
    T = {
        ("Cool", "Slow"): [(1.0, "Cool", 1.0)],
        ("Cool", "Fast"): [(0.5, "Cool", 2.0), (0.5, "Warm", 2.0)],
        ("Warm", "Slow"): [(0.5, "Cool", 1.0), (0.5, "Warm", 1.0)],
        ("Warm", "Fast"): [(1.0, "Overheated", -10.0)],
    }
    return MDP(states, actions, T, gamma=gamma, terminal_value={"Overheated": 0.0})


def table(mdp: MDP, k: int) -> str:
    """V_0..V_k and the greedy policy at each k, formatted for comparison."""
    vi = value_iteration(mdp, theta=0.0, max_iter=k, record=True)
    lines = []
    for i, V in enumerate(vi.history):
        pi = mdp.greedy(V)
        cells = []
        for s in mdp.states:
            if s == DONE:
                continue
            a = pi[s] or "-"
            cells.append(f"{s}:{V[s]:+.4f}({a})")
        lines.append(f"k={i:<3d} " + "  ".join(cells))
    return "\n".join(lines)


def converged_report(mdp: MDP, theta: float = 1e-6) -> str:
    vi = value_iteration(mdp, theta=theta)
    pi = policy_iteration(mdp)
    out = [f"VI converged in {vi.iterations} sweeps (theta={theta}); PI in {pi.iterations} improvements"]
    for s in mdp.states:
        if s == DONE:
            continue
        out.append(f"  {str(s):<12} V*={vi.V[s]:+.4f}  pi_VI={vi.policy[s]}  pi_PI={pi.policy[s]}")
    return "\n".join(out)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("case", choices=["classic", "dispatch", "racing"])
    ap.add_argument("--k", type=int, default=5, help="iterations to print")
    ap.add_argument("--gamma", type=float, default=None)
    ap.add_argument("--noise", type=float, default=None)
    ap.add_argument("--living", type=float, default=None)
    ap.add_argument("--convention", choices=["fixed", "exit"], default="fixed")
    args = ap.parse_args(argv)
    if args.case == "racing":
        mdp = racing(args.gamma if args.gamma is not None else 0.9)
    else:
        g = dict(GRIDS[args.case])
        for key in ("gamma", "noise", "living"):
            if getattr(args, key) is not None:
                g[key] = getattr(args, key)
        mdp = gridworld(**g, convention=args.convention)
    print(table(mdp, args.k))
    print(converged_report(mdp))


if __name__ == "__main__":
    main()
