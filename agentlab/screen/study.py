"""Freeze all selection decisions before producing the independently scored panel."""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import asdict
import gzip
import hashlib
import json
import platform
from pathlib import Path
import random
from statistics import fmean
from time import perf_counter

from .policy import Case, Cell, choose, score_locked
from .workloads import Digits, simulation
from ..api import canonical, seed_for
from ..cli import write_csv, write_json
from ..statistics import bootstrap


def case_dump(path,cases):
    with gzip.open(path,"wt") as handle:
        for case in cases:
            handle.write(json.dumps(asdict(case),separators=(",",":"))+"\n")


def case_load(path):
    with gzip.open(path,"rt") as handle:
        for line in handle:
            data = json.loads(line)
            data["cells"] = {name: Cell(c["confidence"],c["prediction"],tuple(c["prefix_ops"]),
                                        tuple(c["tail_ops"])) for name,c in data["cells"].items()}
            yield Case(**data)


def digest(value):
    return hashlib.sha256(canonical(value)).hexdigest()


def partition(cases, seed, spec, with_calibration):
    shuffled = list(cases)
    random.Random(seed_for("partition",seed)).shuffle(shuffled)
    cal_n = spec["calibration_n"] if with_calibration else 0
    edge = cal_n+spec["proxy_n"]
    if len(cases) < edge+spec["gate_n"]:
        raise ValueError("development pool too small for disjoint panels")
    return shuffled[:cal_n],shuffled[cal_n:edge],shuffled[edge:edge+spec["gate_n"]]


def select_all(study,spec,dev):
    decisions = []
    cases_used = {}
    for seed in spec["seeds"]:
        if dev is None:
            calibration = simulation(study,seed,"cal",spec["calibration_n"])
            cases = simulation(study,seed,"dev",spec["proxy_n"]+spec["gate_n"])
            _,screen,gate = partition(cases,seed,spec,False)
        else:
            calibration,screen,gate = partition(dev,seed,spec,True)
        cases_used[str(seed)] = {k:[c.uid for c in group] for k,group in
                                 (("calibration",calibration),("screen",screen),("gate",gate))}
        for arm in spec["arms"]:
            d = choose(arm,calibration,screen,gate,seed,spec)
            decisions.append(dict(study=study,seed=seed,arm=arm,**d))
    return decisions,cases_used


def crossed_interval(pairs, hidden, seed, draws=1000):
    # The same holdout cases are reused by every development draw. Resample both factors.
    rng = random.Random(seed)
    vectors = {(a,b):[int(c.cells[a].prediction==c.truth)-int(c.cells[b].prediction==c.truth)
                      for c in hidden] for a,b in set(pairs)}
    values = []
    for _ in range(draws):
        counts = Counter(rng.choices(pairs,k=len(pairs)))
        effects = [sum(weight*row for weight,row in zip(counts.values(),col))/len(pairs)
                   for col in zip(*(vectors[p] for p in counts))]
        values.append(fmean(rng.choices(effects,k=len(hidden))))
    values.sort()
    return [values[int(.025*draws)],values[int(.975*draws)-1]]


def analyze(records,hidden=None,contrasts=None):
    groups = defaultdict(dict)
    for row in records:
        groups[row["arm"]][row["seed"]] = row
    summary,paired = [],[]
    for arm,rows in groups.items():
        rs = list(rows.values())
        n = len(rs)
        summary.append(dict(arm=arm,development_draws=n,success=fmean(r["success"] for r in rs),
                            shortlist_losses=sum(r["material_loss"] for r in rs),
                            mean_shortlist_gap=fmean(r["shortlist_gap"] for r in rs),
                            work=fmean(r["cost"] for r in rs),labeled_cases=fmean(r["labeled_cases"] for r in rs),
                            graded_pairs=fmean(r["graded_pairs"] for r in rs),
                            restorations=sum(bool(r["restored"]) for r in rs),
                            mean_survivors=fmean(len(r["shortlist"]) for r in rs)))
    if contrasts is None:
        contrasts = [(a,"full") for a in groups if a!="full"] + [("check8","proxy"),("check8","mini8"),
                                                               ("rescue8","check8")]
    for arm,base in contrasts:
        a,b = groups[arm],groups[base]
        seeds = sorted(a)
        if set(a)!=set(b):
            raise ValueError("unpaired development seeds")
        diffs = [a[s]["success"]-b[s]["success"] for s in seeds]
        costs = [a[s]["cost"]-b[s]["cost"] for s in seeds]
        boot_seed = seed_for("interval",arm,base)
        if hidden is None:
            ci = bootstrap(diffs,boot_seed)
        else:
            pairs = [(a[s]["winner"],b[s]["winner"]) for s in seeds]
            ci = crossed_interval(pairs,hidden,boot_seed)
        paired.append(dict(arm=arm,baseline=base,accuracy_delta=fmean(diffs),accuracy_lo95=ci[0],
                           accuracy_hi95=ci[1],work_delta=fmean(costs),
                           work_ratio=sum(a[s]["cost"] for s in seeds)/sum(b[s]["cost"] for s in seeds),
                           work_delta_seed_interval=bootstrap(costs,boot_seed)))
    return summary,paired


def execute(folder, kind, spec, source=None):
    started = perf_counter()
    write_json(folder/"protocol.json",spec)
    studies = spec["simulations"] if kind=="sim" else [kind]
    for study in studies:
        out = folder/study
        out.mkdir()
        if kind=="sim":
            dev = None
            meta = dict(units="synthetic execution units",workload=study)
        elif source:
            dev = list(case_load(source/study/"dev.jsonl.gz"))
            meta = json.loads((source/study/"metadata.json").read_text())
        else:
            if kind=="ocr":
                from .ocr import OCR
                workload = OCR(spec)
            elif kind=="digits":
                workload = Digits(spec)
            else:
                raise ValueError(kind)
            dev = workload.panel("dev")
            meta = workload.meta
        if dev is not None:
            case_dump(out/"dev.jsonl.gz",dev)
        decisions,assignments = select_all(study,spec,dev)
        # Selection record is persisted and verified before any holdout panel is requested.
        lock = dict(protocol_digest=digest(spec),decisions=decisions,assignments=assignments)
        lock["digest"] = digest(lock)
        write_json(out/"frozen.json",lock)
        locked = json.loads((out/"frozen.json").read_text())
        key = locked.pop("digest")
        if key != digest(locked):
            raise RuntimeError("selection commit mismatch")
        held = None
        if dev is not None:
            held = (list(case_load(source/study/"hidden.jsonl.gz")) if source else workload.panel("hidden"))
            if {c.uid for c in dev} & {c.uid for c in held}:
                raise ValueError("scorecard overlaps development IDs")
            case_dump(out/"hidden.jsonl.gz",held)
        records = []
        previous = None
        for decision in locked["decisions"]:
            seed = decision["seed"]
            if seed != previous and dev is None:
                held = simulation(study,seed,"hidden",spec["simulation_hidden"])
            previous = seed
            records.append({**decision,**score_locked(decision,held,spec["material_loss"])})
        summary,paired = analyze(records,None if dev is None else held)
        write_csv(out/"summary.csv",summary)
        write_csv(out/"paired.csv",paired)
        with gzip.open(out/"runs.jsonl.gz","wt") as f:
            for r in records:
                f.write(json.dumps(r,separators=(",",":"))+"\n")
        meta.update(protocol_digest=digest(spec),commit=key,study=study,python=platform.python_version(),
                    hidden_cases_per_draw=len(held),dev_pool_size=len(dev) if dev is not None else None)
        write_json(out/"metadata.json",meta)
    write_json(folder/"execution.json",dict(mode="measured" if source is None else "offline panel replay",
               elapsed_wall_seconds=perf_counter()-started,external_inference_calls=0,kind=kind))
