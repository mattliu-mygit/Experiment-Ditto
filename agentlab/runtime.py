"""Cost-metered execution and exact, opt-in, in-memory prefix memoization."""
from __future__ import annotations

from collections import Counter, defaultdict
from .api import AgentAdapter, Candidate, Step, Task, Usage


class BudgetExhausted(Exception):
    pass


class Ledger:
    def __init__(self, limit: int | None):
        self.limit = limit
        self.units = 0
        self.by_phase = defaultdict(Counter)

    def afford(self, units: int) -> bool:
        return self.limit is None or self.units + units <= self.limit

    def book(self, phase: str, use: Usage, hits: int = 0) -> None:
        if not self.afford(use.units):
            raise BudgetExhausted(phase)
        self.units += use.units
        bucket = self.by_phase[phase]
        bucket.update(vars(use))
        bucket["cache_hits"] += hits
        bucket["events"] += 1

    def summary(self):
        return {"cap_units": self.limit, "spent_units": self.units,
                "phases": {p: dict(b) for p, b in self.by_phase.items()}}


class Engine:
    def __init__(self, agent: AgentAdapter, ledger: Ledger, cache: bool):
        self.agent = agent
        self.ledger = ledger
        self.cache_enabled = cache and agent.replayable
        self.cache = {}

    def advance(self, phase: str, cfg: Candidate, task: Task, seed: int,
                start: int, end: int, state: bytes) -> list[Step]:
        if not 0 <= start < end <= len(self.agent.stages):
            raise ValueError("invalid stage range")
        steps = []
        for i in range(start, end):
            # Include all prior projections even when two upstream snapshots have equal bytes.
            key = None
            if self.cache_enabled:
                deps = tuple(self.agent.dependencies(j, cfg) for j in range(i + 1))
                key = (self.agent.version, self.agent.model.version, self.agent.stages, task,
                       seed, i, state, deps)
            if key is not None and key in self.cache:
                step = self.cache[key]
                self.ledger.book(phase, Usage(0), hits=1)
            else:
                ceiling = self.agent.quote(i, cfg)
                if type(ceiling) is not int or ceiling < 0:
                    raise ValueError("invalid step quote")
                if not self.ledger.afford(ceiling):
                    raise BudgetExhausted(phase)
                try:
                    step = self.agent.step(i, cfg, task, seed, state)
                    if not isinstance(step.state, bytes) or not 0 <= step.proxy <= 1:
                        raise ValueError("invalid adapter result")
                    if step.usage.units > ceiling:
                        raise ValueError("adapter exceeded its quoted ceiling")
                except Exception:
                    self.ledger.book(phase, Usage(ceiling))
                    self.ledger.by_phase[phase]["failed_steps"] += 1
                    raise
                self.ledger.book(phase, step.usage)
                if key is not None:
                    self.cache[key] = step
            steps.append(step)
            state = step.state
        return steps
