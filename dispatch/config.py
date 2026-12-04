"""Difficulty profiles and default parameters.

Every parameter the instructor might change during the challenge round lives
here (or is a keyword argument with the same default), so it can be changed
from the command line / Streamlit without editing algorithm code.
"""
from __future__ import annotations

DIFFICULTY = {
    #            congestion mix        incident arrivals per tick   adversary
    "easy":   {"p_medium": 0.10, "p_high": 0.00, "arrival_rate": 0.15, "adversary_blocks": 0,
               "seed": 1},
    "medium": {"p_medium": 0.20, "p_high": 0.10, "arrival_rate": 0.25, "adversary_blocks": 1,
               "seed": 2},
    "hard":   {"p_medium": 0.30, "p_high": 0.20, "arrival_rate": 0.40, "adversary_blocks": 1,
               "seed": 3},
}

DEFAULTS = {
    # search
    "heuristic": "alt",          # "ucs" | "euclid" | "alt"
    "h_weight": 1.0,             # challenge round: e.g. 1.5 -> weighted A*, not optimal
    "n_landmarks": 3,
}
