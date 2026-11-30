"""Prospective design, pre-treatment task draws and arm-specific feedback."""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from random import Random
from statistics import fmean
from .api import Candidate, Evidence, Proposal, Task, Usage, seed_for


@dataclass(frozen=True)
class Design:
    calibration_n: int = 96
    pool_n: int = 120
    pilot_n: int = 10
    entrants: int = 6
    rungs: tuple[int, ...] = (16, 28, 54)
    gate_n: int = 64
    hidden_n: int = 96
    reference_n: int = 160
    repeats: int = 2
    audit_rate: float = .30
    candidate_audit_rate: float = .30
    candidate_audit_n: int = 32
    min_flagged: int = 16
    risk: float = .18
    alpha: float = .05
    min_rho: float = .65
    target_mix: float = .50
    practical_delta: float = .03
    search_cap: int = 30000
    component_n: int = 48
    cache: bool = True

    def __post_init__(self):
        object.__setattr__(self, "rungs", tuple(self.rungs))
        sizes = (self.calibration_n,self.pool_n,self.pilot_n,self.entrants,self.gate_n,
                 self.hidden_n,self.reference_n,self.repeats,self.candidate_audit_n,
                 self.min_flagged,self.search_cap,self.component_n,*self.rungs)
        if any(type(x) is not int or x < 1 for x in sizes):
            raise ValueError("sample sizes and budget must be positive integers")
        if (len(self.rungs) < 2 or any(x >= y for x,y in zip(self.rungs,self.rungs[1:]))
                or not 2 <= self.entrants or type(self.cache) is not bool):
            raise ValueError("need >=2 entrants and strictly increasing fidelity sizes")
        if not all(0 < x <= 1 for x in (self.audit_rate, self.candidate_audit_rate, self.risk)):
            raise ValueError("invalid audit probability or risk")
        if not (0 < self.alpha < 1 and 0 <= self.target_mix < 1 and -1 <= self.min_rho <= 1
                and 0 <= self.practical_delta <= 1):
            raise ValueError("invalid design threshold")


@dataclass(frozen=True)
class Draw:
    task: Task
    seed: int
    p: float
    q: float

    @property
    def weight(self):
        return self.p/self.q


def sample(tasks, tags, n, mixture, seed):
    """Uniform target on a finite pool; targeted mixture samples with replacement."""
    rng = Random(seed)
    hits = [t for t in tasks if t.tag in tags]
    mix = mixture if hits else 0.
    p = 1/len(tasks)
    draws = []
    for i in range(n):
        task = rng.choice(hits if rng.random() < mix else tasks)
        q = (1-mix)*p + (mix/len(hits) if task.tag in tags and hits else 0.)
        draws.append(Draw(task, seed_for(seed, "rollout", i), p, q))
    return draws


def panel(tasks, seed, repeats=1):
    return [Draw(t,seed_for(seed,t.uid,j),1/len(tasks),1/len(tasks))
            for t in tasks for j in range(repeats)]


class LocalHeuristic:
    version = "finite-menu-v1"

    def quote(self, remaining, history):
        return 1

    def propose(self, remaining, history, seed):
        return Proposal(self.select(remaining, history, seed), Usage(1, latency_ms=1))


class RandomOptimizer(LocalHeuristic):
    def select(self, remaining, history, seed):
        return Random(seed).choice(remaining)


class OutcomeOptimizer(LocalHeuristic):
    def select(self, remaining, history, seed):
        if not history:
            return Random(seed).choice(remaining)
        anchor = max(history, key=lambda obs: obs.target_mean)
        hints = Counter(anchor.failure_signals)

        def score(cfg):
            # Both feedback arms use this predictor and candidate menu.
            weights = []
            for obs in history:
                distance = sum(x != y for x, y in zip(cfg.settings, obs.candidate.settings))
                weights.append(1 / (1 + distance)**2)
            prediction = sum(w * obs.target_mean for w, obs in zip(weights, history)) / sum(weights)
            edits = [(k, v - anchor.candidate.get(k)) for k, v in cfg.settings
                     if v != anchor.candidate.get(k)]
            hint = sum(hints[k] * direction for k, direction in edits)
            bonus = hint / (max(1, len(edits)) * max(1, len(anchor.outcomes)))
            return prediction + .45 * bonus, seed_for(seed, cfg.name)

        return max(remaining, key=score)


class TraceOptimizer(OutcomeOptimizer):
    """Same proposal rule. The trace-visible arm also receives structured preterminal events."""


def feedback(cfg, rows, visibility, seed):
    outcomes = tuple((r["task"], r["tag"], r["outcome"]) for r in rows)
    traces = []
    failures = []
    if visibility in ("trace", "shuffled"):
        traces = [r["trace"] for r in rows]
        if visibility == "shuffled":
            Random(seed).shuffle(traces)
        for trace, outcome in zip(traces, outcomes):
            if outcome[-1] == 0:
                signal = trace[-1][-1]
                failures.append("verify" if signal == "ready" else signal)
    return Evidence(cfg, fmean(r["estimate"] for r in rows), outcomes, tuple(traces), tuple(failures))


OPTIMIZERS = {"random": RandomOptimizer, "outcome": OutcomeOptimizer,
              "trace": TraceOptimizer, "shuffled": TraceOptimizer}
