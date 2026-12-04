"""Autonomous Emergency Dispatch and Triage Coordinator (CIS475 capstone, Option 1).

Algorithm modules (no external AI/search/CSP/RL/BN libraries are used):
    city    - weighted city graph, zones, hospitals, congestion, map I/O
    search  - UCS, A*, Euclidean and ALT (landmark) heuristics
    csp     - vehicle/crew/hospital assignment (BT, MRV, FC, AC-3)
    games   - Minimax, alpha-beta, Expectimax, risk-neutral vs risk-averse utility
    mdp     - ambulance staging MDP, Value Iteration, Policy Iteration
    rl      - tabular Q-learning on the staging problem (model hidden)
    bayes   - Bayesian network, Variable Elimination, decision network, VPI
    sim     - the single episode loop wiring all five components together
    events  - structured event log consumed by the Streamlit visualizer
"""
