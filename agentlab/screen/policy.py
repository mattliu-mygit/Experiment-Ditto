"""Decision logic over measured prefixes and terminal predictions. No holdout input."""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from statistics import fmean
from ..api import seed_for
from ..statistics import spearman


@dataclass(frozen=True)
class Cell:
    confidence: float
    prediction: str
    prefix_ops: tuple[str, ...]
    tail_ops: tuple[str, ...] = ()


@dataclass
class Case:
    uid: str
    family: str
    truth: str
    cells: dict[str, Cell]
    costs: dict[str, int]


class Meter:
    def __init__(self):
        self.seen = set()
        self.labels = set()
        self.grade_reads = set()
        self.phases = Counter()

    def read(self, cases, names, phase, complete):
        scores = {}
        for name in names:
            observed = []
            for case in cases:
                cell = case.cells[name]
                operations = cell.prefix_ops + (cell.tail_ops if complete else ())
                for op in operations:
                    key = (case.uid, op)
                    if key not in self.seen:
                        self.seen.add(key)
                        self.phases[phase] += case.costs[op]
                if complete:
                    self.labels.add(case.uid)
                    self.grade_reads.add((case.uid, name))
                    observed.append(cell.prediction == case.truth)
                else:
                    observed.append(cell.confidence)
            scores[name] = fmean(observed)
        return scores


def choose(arm, calibration, screen, gate, seed, spec):
    """Seal one decision. Audit cases are a preselected random subset of screen cases."""
    if arm not in {"full","proxy","historic","mini8","check4","check8","check16","rescue8"}:
        raise ValueError(f"unknown policy {arm}")
    if min(len(screen),len(gate),len(calibration)) == 0:
        raise ValueError("empty phase")
    if len({c.uid for c in [*calibration,*screen,*gate]}) != len(calibration)+len(screen)+len(gate):
        raise ValueError("calibration, screen, and gate cases must be distinct")
    names = tuple(sorted(screen[0].cells))
    meter = Meter()

    def rank(scores):
        return sorted(scores, key=lambda name: (-scores[name], seed_for(seed, "tie", name)))

    keep = (len(names)+1)//2
    rho = None
    shortlist = list(names)
    use_proxy = arm not in ("full", "mini8")
    if arm == "historic":
        early = meter.read(calibration,names,"calibration",False)
        final = meter.read(calibration,names,"calibration",True)
        rho = spearman(list(early.values()),list(final.values()))
        use_proxy = rho is not None and rho >= spec["rank_floor"]
    proposed_drop = []
    if use_proxy:
        ordered = rank(meter.read(screen,names,"proxy",False))
        shortlist, proposed_drop = ordered[:keep], ordered[keep:]
    audit_n = {"check4":4, "check8":8, "check16":16, "rescue8":8, "mini8":8}.get(arm,0)
    restored = []
    audit_scores = {}
    if audit_n:
        if len(screen) < audit_n:
            raise ValueError("audit is larger than the screen")
        audit_scores = meter.read(screen[:audit_n],names,"audit",True)
        if arm == "mini8":
            shortlist = rank(audit_scores)[:keep]
        else:
            challenger = rank({n:audit_scores[n] for n in proposed_drop})[0]
            gap = audit_scores[challenger] - min(audit_scores[n] for n in shortlist)
            if gap >= spec["audit_gap"]:
                restored = [challenger] if arm == "rescue8" else proposed_drop
                shortlist += restored
    gate_scores = meter.read(gate,shortlist,"gate",True)
    return dict(winner=rank(gate_scores)[0],shortlist=shortlist,proxy_drop=proposed_drop,
                restored=restored,audit_scores=audit_scores,gate_scores=gate_scores,rho=rho,
                cost=sum(meter.phases.values()),by_phase=dict(meter.phases),
                labeled_cases=len(meter.labels),graded_pairs=len(meter.grade_reads))


def score_locked(decision, cases, margin):
    names = tuple(cases[0].cells)
    rates = {n:fmean(c.cells[n].prediction==c.truth for c in cases) for n in names}
    gap = max(rates.values())-max(rates[n] for n in decision["shortlist"])
    return dict(success=rates[decision["winner"]], shortlist_gap=gap,
                material_loss=int(gap+1e-12>=margin), menu_best=max(rates.values()))
