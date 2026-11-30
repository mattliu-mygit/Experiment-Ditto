"""Command-line entry points for offline experiments and paired seed-level analysis."""
from __future__ import annotations

import argparse
import csv
import gzip
import json
import platform
import tempfile
from collections import defaultdict
from contextlib import contextmanager
from pathlib import Path
from statistics import fmean
from .api import seed_for
from .components import evaluate_components
from .runtime import BudgetExhausted, Engine, Ledger
from .design import Design, OPTIMIZERS
from .experiment import run_world
from .sim import KNOBS, MENU, SCENARIOS, SyntheticAgent, make_tasks
from .statistics import bootstrap, wilson

POLICIES = ("full", "aggressive", "guarded")


def load(path):
    spec = json.loads(Path(path).read_text())
    allowed = {"design","seeds","scenarios","strategies","arms","incumbent"}
    if extras := spec.keys()-allowed:
        raise ValueError(f"unknown keys {sorted(extras)}")
    design = Design(**spec["design"])
    for key,choices in (("scenarios",SCENARIOS),("strategies",POLICIES),("arms",OPTIMIZERS)):
        items = spec[key]
        if not isinstance(items,list) or not items or len(set(items))!=len(items) or set(items)-set(choices):
            raise ValueError(f"invalid {key}")
    seeds = spec["seeds"]
    if not isinstance(seeds,list) or not seeds or any(type(s) is not int for s in seeds) or len(set(seeds))!=len(seeds):
        raise ValueError("invalid seeds")
    candidates = {c.name:c for c in MENU}
    incumbent = spec.get("incumbent","000")
    if incumbent not in candidates or design.entrants>len(MENU):
        raise ValueError("invalid candidate menu")
    return spec,design,candidates[incumbent]


def write_json(path,value):
    path.write_text(json.dumps(value,indent=2,sort_keys=True,allow_nan=False)+"\n")


@contextmanager
def destination(path):
    path = Path(path)
    if path.exists():
        raise ValueError(f"choose a new output path: {path}")
    path.parent.mkdir(parents=True,exist_ok=True)
    # Atomic publication of a complete new directory on the same filesystem.
    with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
        stage = Path(tmp)/"complete"
        stage.mkdir()
        yield stage
        if path.exists():
            raise FileExistsError(path)
        stage.rename(path)


def write_csv(path,records):
    if not records:
        return
    with path.open("w",newline="") as f:
        writer = csv.DictWriter(f,fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def measures(r):
    costs = r["costs"]["discovery"]["spent_units"]
    h = r["hidden"]
    return dict(hidden_success=h["success"],hidden_delta=h["paired_delta_family_macro"],
                discovery_units=costs,selection_regret=r["risk"]["selection_regret"],
                material_loss=int(r["risk"]["material_shortlist_loss"]))


def analyze(runs):
    groups = defaultdict(dict)
    signature = None
    for r in runs:
        c = r["config"]
        current = [c["design"],c["incumbent"],c["menu"],c["evidence"],c["model"]]
        if signature is not None and current != signature:
            raise ValueError("cannot pool different designs, candidate menus, models or incumbents")
        signature = current
        key = (c["scenario"],c["strategy"],c["arm"])
        if c["seed"] in groups[key]:
            raise ValueError("duplicate world in group")
        groups[key][c["seed"]] = r
    summary,paired = [],[]
    for (scenario,policy,arm),by_seed in groups.items():
        rs = list(by_seed.values())
        m = [measures(r) for r in rs]
        n = len(rs)
        item = dict(scenario=scenario,strategy=policy,arm=arm,worlds=n)
        item.update({name:fmean(row[name] for row in m) for name in m[0]})
        losses = sum(row["material_loss"] for row in m)
        flagged = sum(r["search"]["trajectory_audit"]["flagged"] for r in rs)
        recovered = sum(r["risk"]["trajectory_shadow"]["recoveries"] for r in rs)
        audited = sum(r["search"]["trajectory_audit"]["audited"] for r in rs)
        seen = sum(r["search"]["trajectory_audit"]["recoveries"] for r in rs)
        item.update(material_losses=losses,loss_wilson95=wilson(losses,n),
                    best_entrant_race_losses=sum(r["risk"]["best_entrant_lost_in_race"] for r in rs),
                    proxy_enabled_worlds=sum(r["search"]["proxy_enabled"] for r in rs),
                    flagged=flagged,audited=audited,audited_recoveries=seen,
                    observed_audit_recovery_rate=seen/audited if audited else None,
                    full_shadow_recovery_rate=recovered/flagged if flagged else None,
                    skipped_successes=sum(r["risk"]["trajectory_shadow"]["successes_actually_skipped"] for r in rs),
                    audit_alarms=sum(len(r["search"]["trajectory_alarms"]) for r in rs))
        summary.append(item)
        comparisons = [("policy_vs_full",(scenario,"full",arm)),
                       ("feedback_vs_outcome",(scenario,policy,"outcome"))]
        if arm == "trace":
            comparisons.append(("trace_vs_shuffled",(scenario,policy,"shuffled")))
        for label,base in comparisons:
            if base not in groups or base==(scenario,policy,arm):
                continue
            other = groups[base]
            if set(by_seed)!=set(other):
                raise ValueError("paired arms need identical seed sets")
            for metric in m[0]:
                diffs = [measures(by_seed[s])[metric]-measures(other[s])[metric] for s in sorted(by_seed)]
                ci = bootstrap(diffs,seed_for(label,scenario,policy,arm,metric))
                paired.append(dict(scenario=scenario,strategy=policy,arm=arm,comparison=label,
                                   metric=metric,worlds=n,mean_paired_difference=fmean(diffs),
                                   lo95=ci[0] if ci else None,hi95=ci[1] if ci else None))
    return summary,paired


def write_analysis(folder,runs):
    if not runs:
        raise ValueError("empty study")
    summary, paired = analyze(runs)
    write_json(folder/"summary.json",summary)
    write_csv(folder/"summary.csv",summary)
    write_csv(folder/"paired.csv",paired)


def run_cli(args):
    if args.cmd=="analyze":
        with gzip.open(args.runs,"rt") as stream:
            runs = [json.loads(line) for line in stream if line.strip()]
        with destination(args.out) as folder:
            write_analysis(folder,runs)
        print(f"Paired synthetic analysis written to {args.out}")
        return
    spec,design,incumbent = load(args.config)
    with destination(args.out) as folder:
        write_json(folder/"config.json",spec)
        if args.cmd == "components":
            engine = Engine(SyntheticAgent(args.scenario), Ledger(design.search_cap), design.cache)
            pool = make_tasks(args.seed, "components", design.pool_n)
            rows = evaluate_components(engine, MENU, incumbent, pool, dict(zip(KNOBS, range(3))),
                                       design.component_n, design.target_mix, args.seed,
                                       local_only=args.mode == "local")
            write_json(folder/"components.json", dict(scenario=args.scenario,seed=args.seed,
                       mode=args.mode,effects=rows,costs=engine.ledger.summary(),evidence="synthetic"))
        elif args.cmd=="run":
            with gzip.open(folder/"events.jsonl.gz","wt") as stream:
                def log(kind,row):
                    stream.write(json.dumps({"event":kind,**row},separators=(",",":"))+"\n")
                result = run_world(design,args.seed,args.scenario,args.strategy,args.arm,
                                   incumbent=incumbent,log=log)
            write_json(folder/"run.json",result)
        else:
            runs = []
            with gzip.open(folder/"runs.jsonl.gz","wt") as stream:
                for scenario in spec["scenarios"]:
                    for seed in spec["seeds"]:
                        for arm in spec["arms"]:
                            for policy in spec["strategies"]:
                                r = run_world(design,seed,scenario,policy,arm,incumbent=incumbent)
                                stream.write(json.dumps(r,separators=(",",":"))+"\n")
                                runs.append(r)
            write_analysis(folder,runs)
        write_json(folder/"runtime.json",{"python":platform.python_version(),"evidence":"synthetic",
                                        "schema_version":1})
    print(f"Synthetic results written to {args.out}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="cmd",required=True)
    analysis = subs.add_parser("analyze")
    analysis.add_argument("--runs",required=True)
    analysis.add_argument("--out",required=True)
    for name in ("run","study","components"):
        sub = subs.add_parser(name)
        sub.add_argument("--config",default="configs/smoke.json")
        sub.add_argument("--out",required=True)
        if name in ("run", "components"):
            sub.add_argument("--seed",type=int,default=1)
            sub.add_argument("--scenario",choices=SCENARIOS,default="aligned")
        if name=="components":
            sub.add_argument("--mode", choices=("local","paired"), default="local")
        if name=="run":
            sub.add_argument("--strategy",choices=POLICIES,default="guarded")
            sub.add_argument("--arm",choices=tuple(OPTIMIZERS),default="trace")
    args = parser.parse_args(argv)
    try:
        run_cli(args)
    except (ValueError, OSError, KeyError, TypeError, BudgetExhausted) as e:
        parser.exit(2,f"{parser.prog}: {e}\n")
