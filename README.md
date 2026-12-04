# Autonomous Emergency Dispatch and Triage Coordinator

CIS475 Intro to AI capstone, Option 1. One agent that combines search, constraint
satisfaction, game trees, MDP planning, reinforcement learning and Bayesian
reasoning with value of information, all running in a single episode loop.

## Setup (Windows, Python 3.11)

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

## Commands

| What | Command |
|---|---|
| Run unit tests | `.\.venv\Scripts\python.exe -m pytest -q` |
| Reproduce all results (fixed seeds) | `.\.venv\Scripts\python.exe run_experiments.py` *(coming)* |
| Interactive visualization | `.\.venv\Scripts\streamlit.exe run app.py` *(coming)* |

## Layout

```
dispatch/
  city.py     weighted city graph, zones, hospitals, congestion, map JSON I/O
  search.py   UCS, A*, Euclidean + ALT landmark heuristics, consistency check
  config.py   difficulty profiles (easy / medium / hard) and default parameters
  events.py   structured event log the visualizer reads
tests/        pytest suites, one per component
DECISIONS.md  design decision log
```

## Status

- [x] Component 1: Search (UCS, A*, Euclidean + ALT heuristics)
- [ ] Component 2: CSP + game trees
- [ ] Component 3: MDP staging (VI / PI, MDP Explorer validation)
- [ ] Component 4: Q-learning
- [ ] Component 5: Bayes net, VE, decision network, VPI
- [ ] Integration loop, Streamlit app, experiments
