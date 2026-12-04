"""Structured event log.

Every algorithm reports what it did through an EventLog. The Streamlit app only
*reads* these events (and the detailed traces returned by each algorithm), so
everything shown on screen comes from the real algorithm output, never from a
separately scripted animation.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field, asdict
from typing import Any, Iterable


@dataclass
class Event:
    t: int            # simulation tick when the event happened
    module: str       # "bayes", "vpi", "csp", "search", "games", "mdp", "rl", "sim"
    kind: str         # short event name, e.g. "route_planned"
    data: dict[str, Any] = field(default_factory=dict)


class EventLog:
    def __init__(self) -> None:
        self.events: list[Event] = []
        self.t = 0

    def emit(self, module: str, kind: str, **data: Any) -> Event:
        ev = Event(self.t, module, kind, data)
        self.events.append(ev)
        return ev

    def filter(self, module: str | None = None, kind: str | None = None,
               t: int | None = None) -> list[Event]:
        return [e for e in self.events
                if (module is None or e.module == module)
                and (kind is None or e.kind == kind)
                and (t is None or e.t == t)]

    def to_jsonl(self, path: str) -> None:
        with open(path, "w", encoding="utf-8") as f:
            for e in self.events:
                f.write(json.dumps(asdict(e), default=_json_default) + "\n")

    def __len__(self) -> int:
        return len(self.events)

    def __iter__(self) -> Iterable[Event]:
        return iter(self.events)


class NullLog(EventLog):
    """Drop-in log that records nothing (used by fast experiment runs)."""

    def emit(self, module: str, kind: str, **data: Any) -> Event:  # noqa: D401
        return Event(self.t, module, kind, {})


def _json_default(o: Any) -> Any:
    if isinstance(o, (set, frozenset, tuple)):
        return list(o)
    if hasattr(o, "item"):          # numpy scalars
        return o.item()
    if hasattr(o, "tolist"):        # numpy arrays
        return o.tolist()
    return str(o)
