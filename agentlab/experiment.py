"""Search, freeze, unblind and synthetic counterfactual diagnostics."""
from __future__ import annotations

import hashlib
import math
import random
from dataclasses import asdict, dataclass
from statistics import fmean
from .api import Candidate, Usage, canonical, manifest, seed_for
from .components import evaluate_components
from .design import Design, OPTIMIZERS, feedback, panel, sample
from .runtime import Engine, Ledger
from .sim import BASE, MENU, KNOBS, SyntheticAgent, make_tasks
from .statistics import paired_panel, spearman, upper_binomial


@dataclass(frozen=True)
class Frozen:
    winner: Candidate
    digest: str


def evaluate(engine, phase, cfg, draws, depth, log, eligible=False, audit_rate=1., coin_seed=0):
    """One prespecified checkpoint directly precedes the terminal stage."""
    a = engine.agent
    last = len(a.stages)-1
    rows = []
    for index,d in enumerate(draws):
        spent_before = engine.ledger.units
        prefix = engine.advance(phase,cfg,d.task,d.seed,0,last,d.task.payload)
        proxy = prefix[-1].proxy
        signal = prefix[-1].signal if prefix[-1].signal != "ready" else "verify"
        flagged = depth == "full" and eligible and proxy == 0
        pi = audit_rate if flagged else 1.
        continued = depth == "full" and (not flagged or
            random.Random(seed_for(coin_seed,phase,cfg.name,index)).random() < pi)
        y = None
        latency = sum(s.usage.latency_ms for s in prefix)
        logical = sum(s.usage.units for s in prefix)
        if continued:
            step, = engine.advance(phase,cfg,d.task,d.seed,last,last+1,prefix[-1].state)
            y = a.grade(d.task,step.state)
            if y not in (0,1):
                raise ValueError("expected a binary external grade")
            latency += step.usage.latency_ms
            logical += step.usage.units
        estimate = proxy if depth == "proxy" else (y/pi if continued else 0.)
        row = dict(phase=phase,candidate=cfg.name,task=d.task.uid,family=d.task.family,
                   tag=d.task.tag,seed=d.seed,depth=depth,target_p=d.p,draw_q=d.q,
                   signal=signal,proxy=proxy,
                   trace=tuple((name,s.proxy,s.signal) for name,s in zip(a.stages,prefix)),
                   eligible=flagged,continue_p=pi if depth=="full" else None,
                   continued=continued,outcome=y,estimate=d.weight*estimate,
                   logical_units=logical,logical_ms=latency,billed_units=engine.ledger.units-spent_before)
        rows.append(row)
        log("rollout", row)
    return rows


def full_cost(engine, cfg, depth="full"):
    end = len(engine.agent.stages)-(depth=="proxy")
    return sum(engine.agent.quote(i,cfg) for i in range(end))


def calibrate(engine, menu, draws, design, log):
    cells,proxy,truth = {},[],[]
    for cfg in menu:
        rows = evaluate(engine,"calibration",cfg,draws,"full",log)
        flagged = [r["outcome"] for r in rows if r["proxy"] == 0]
        upper = upper_binomial(sum(flagged),len(flagged),design.alpha/len(menu))
        cells[cfg.name] = dict(n=len(flagged),recoveries=sum(flagged),upper=upper,
                               enable=len(flagged)>=design.min_flagged and upper<=design.risk)
        proxy.append(fmean(r["proxy"] for r in rows))
        truth.append(fmean(r["outcome"] for r in rows))
    return {"cells":cells, "proxy_full_rho":spearman(proxy,truth)}


class Holdout:
    """Protocol boundary for trusted local code. Only open after a selection is committed."""
    def __init__(self, factory):
        self._factory = factory
        self.used = False
        self._registration = None

    def freeze(self, cfg, record):
        if self._registration is not None:
            raise RuntimeError("selection is already locked")
        self._registration = Frozen(cfg,hashlib.sha256(canonical([manifest(cfg),record])).hexdigest())
        return self._registration

    def open(self, frozen):
        if frozen is None or frozen is not self._registration or self.used:
            raise RuntimeError("a fresh committed selection is required")
        self.used = True
        return self._factory()


def search(engine, d, menu, incumbent, tasks, seed, strategy, arm, optimizer, log):
    """No hidden or reference tasks enter this function. Ranking ties use a fixed manifest ID."""
    ledger = engine.ledger
    notes, stages, proposals, eliminated, audit_rows = [],[],[],[],[]
    max_cost = max(full_cost(engine,c) for c in menu)
    gate_reserve = min(3,d.entrants)*max_cost*d.gate_n
    # Reserve a deterministic ceiling. If advance audit draws changed the search budget,
    # their inclusion probability conditional on elimination could differ from the logged rate.
    max_drops = max(0, d.entrants - 2) if strategy != "full" else 0
    audit_reserve = max_drops * max_cost * d.candidate_audit_n
    audits_funded = max_drops > 0 and ledger.afford(gate_reserve + audit_reserve)
    if not audits_funded:
        audit_reserve = 0
        if max_drops:
            notes.append("Candidate audit panel unfunded under this cap.")
    def room(units):
        return ledger.afford(units+gate_reserve+audit_reserve)
    cal = {"cells":{}, "proxy_full_rho":None}
    if strategy == "guarded":
        charge = d.calibration_n*sum(full_cost(engine,c) for c in menu)
        if room(charge):
            cal = calibrate(engine,menu,panel(tasks("cal",d.calibration_n),seed),d,log)
        else:
            notes.append("Calibration unfunded. Proxy pruning and trajectory stopping disabled.")
    rho = cal["proxy_full_rho"]
    proxy_ok = strategy=="aggressive" or (strategy=="guarded" and rho is not None and rho>=d.min_rho)
    history = []
    remaining = list(menu)
    pilot = panel(tasks("pilot",d.pilot_n),seed)
    proposed = []
    for i in range(d.entrants):
        quote = optimizer.quote(tuple(remaining),tuple(history)) if i else 0
        if type(quote) is not int or quote < 0:
            raise ValueError("invalid optimizer quote")
        if not room(len(pilot)*max_cost + quote):
            notes.append("Pilot stopped at a completed proposal boundary.")
            break
        if i == 0:
            choice = incumbent
        else:
            try:
                proposal = optimizer.propose(tuple(remaining),tuple(history),seed_for(seed,"proposal",i))
                choice = proposal.candidate
                if choice not in remaining or proposal.usage.units > quote:
                    raise ValueError("invalid or over-budget optimizer proposal")
            except Exception:
                ledger.book("optimizer",Usage(quote))
                raise
            ledger.book("optimizer",proposal.usage)
        rows = evaluate(engine,"pilot",choice,pilot,"full",log)
        history.append(feedback(choice,rows,arm,seed_for(seed,i,"shuffle")))
        proposals.append(choice.name)
        log("proposal",{"ordinal":i,"candidate":choice.name,"pilot_mean":history[-1].target_mean})
        remaining.remove(choice)
        proposed.append(choice)
    active = proposed[:] or [incumbent]
    pilot_scores = {h.candidate.name:h.target_mean for h in history}
    ranking = sorted(active,key=lambda c:(-pilot_scores.get(c.name,0),c.name))
    counts = dict(flagged=0,audited=0,recoveries=0,skipped=0)
    disabled = set()
    alarms = []
    for j,n in enumerate(d.rungs):
        final = j==len(d.rungs)-1
        if strategy=="full" and not final:
            continue
        depth = "proxy" if j==0 and strategy!="full" else "full"
        if depth=="proxy" and not proxy_ok:
            stages.append({"rung":j,"action":"bypass_unvalidated_proxy","survivors":[c.name for c in active]})
            continue
        ceiling = n*sum(full_cost(engine,c,depth) for c in active)
        if not room(ceiling):
            notes.append(f"Rung {j} unfunded. Kept the last complete ranking.")
            break
        if depth=="proxy":
            # Use common draws for the whole race. The leading challenger's edits identify tags.
            leader = next((c for c in ranking if c!=incumbent),incumbent)
            tags = {k for k,v in leader.settings if v!=incumbent.get(k)}
            draws = sample(tasks("pool",d.pool_n),tags,n,d.target_mix,seed_for(seed,"draw",j))
        else:
            draws = panel(tasks(f"rung-{j}",n),seed)
        scores = {}
        for cfg in active:
            eligible = strategy=="guarded" and cfg.name not in disabled and cal["cells"].get(cfg.name,{}).get("enable",False)
            # Aggressive control deliberately trusts the same uncalibrated checkpoint.
            eligible |= strategy=="aggressive"
            rows = evaluate(engine,f"rung-{j}",cfg,draws,depth,log,eligible,d.audit_rate,seed)
            scores[cfg.name] = fmean(r["estimate"] for r in rows)
            flags = [r for r in rows if r["eligible"]]
            counts["flagged"] += len(flags)
            counts["audited"] += sum(r["continued"] for r in flags)
            counts["recoveries"] += sum(r["outcome"] or 0 for r in flags)
            counts["skipped"] += sum(not r["continued"] for r in flags)
            audited = [r["outcome"] for r in flags if r["continued"]]
            if strategy=="guarded" and audited:
                tail = d.alpha/(len(menu)*len(d.rungs))
                lower = 1-upper_binomial(len(audited)-sum(audited),len(audited),tail)
                if lower > d.risk:
                    disabled.add(cfg.name)
                    alarm = dict(rung=j,candidate=cfg.name,audit_n=len(audited),lower=lower)
                    alarms.append(alarm)
                    log("trajectory_alarm",alarm)
        ranking = sorted(active,key=lambda c:(-scores[c.name],c.name))
        keep = min(2,len(active)) if final else max(2,math.ceil(len(active)/2))
        dropped = ranking[keep:]
        eliminated.extend(c.name for c in dropped)
        active = ranking[:keep]
        stages.append(dict(rung=j,action=depth,n=n,scores=scores,survivors=[c.name for c in active],
                           dropped=[c.name for c in dropped]))
        log("rung",stages[-1])
    finalists = list(dict.fromkeys([incumbent,*ranking[:2]]))
    gate = {}
    if ledger.afford(d.gate_n*sum(full_cost(engine,c) for c in finalists)+audit_reserve):
        draws = panel(tasks("gate",d.gate_n),seed)
        for cfg in finalists:
            rows = evaluate(engine,"gate",cfg,draws,"full",log)
            gate[cfg.name] = fmean(r["outcome"] for r in rows)
    else:
        notes.append("Gate unfunded. Returned the incumbent.")
    # Require the preregistered practical margin on gate. Ties favor the incumbent.
    winner = max(finalists,key=lambda c:gate.get(c.name,0))
    if not gate or gate[winner.name]-gate[incumbent.name] < d.practical_delta:
        winner = incumbent
    scheduled_audits = []
    if audits_funded:
        for name in sorted(set(eliminated)):
            coin = random.Random(seed_for(seed, "candidate-audit", name))
            if coin.random() < d.candidate_audit_rate:
                scheduled_audits.append(name)
    return winner,dict(proposals=proposals,stages=stages,calibration=cal,proxy_enabled=proxy_ok,
                       trajectory_audit=counts,trajectory_alarms=alarms,candidate_audits=audit_rows,
                       scheduled_audits=scheduled_audits,eliminated=eliminated,
                       finalists=[c.name for c in finalists],gate=gate,notes=notes)


def run_world(d: Design, seed=1, scenario="aligned", strategy="guarded", arm="trace", *,
              agent=None, optimizer=None, menu=MENU, incumbent=BASE, task_factory=make_tasks,
              log=lambda kind,row:None, evidence_type="synthetic", diagnostics=True):
    if strategy not in ("full","aggressive","guarded") or arm not in OPTIMIZERS:
        raise ValueError("unknown study arm")
    if (not 2<=d.entrants<=len(menu) or incumbent not in menu
            or len({c.name for c in menu})!=len(menu)):
        raise ValueError("invalid candidate menu or entrant count")
    if diagnostics and evidence_type!="synthetic":
        raise ValueError("set diagnostics=False for a custom adapter")
    if evidence_type=="synthetic" and (agent is not None or task_factory is not make_tasks):
        raise ValueError("label custom adapter runs explicitly")
    agent = SyntheticAgent(scenario) if agent is None else agent
    if len(agent.stages)<2:
        raise ValueError("checkpoint requires at least two stages")
    optimizer = OPTIMIZERS[arm]() if optimizer is None else optimizer
    task_index = {}
    seen_families = set()
    pools = {}
    def tasks(split,n):
        if (split,n) not in pools:
            batch = tuple(task_factory(seed,split,n))
            if len(batch)!=n or len({t.uid for t in batch})!=n:
                raise ValueError("task factory returned wrong size or duplicate IDs")
            if any(t.uid in task_index for t in batch):
                raise ValueError("overlapping task IDs across splits")
            if split=="hidden" and seen_families.intersection(t.family for t in batch):
                raise ValueError("hidden families overlap development families")
            if split!="hidden":
                seen_families.update(t.family for t in batch)
            task_index.update((t.uid,t) for t in batch)
            pools[split,n] = batch
        return pools[split,n]
    flagged_rows = []
    def record(kind,row):
        if diagnostics and kind=="rollout" and row["eligible"]:
            flagged_rows.append(row)
        log(kind,row)
    lock = Holdout(lambda:tasks("hidden",d.hidden_n))
    search_engine = Engine(agent,Ledger(d.search_cap),d.cache)
    cfg, details = search(search_engine,d,menu,incumbent,tasks,seed,strategy,arm,optimizer,record)
    config = dict(design=asdict(d),seed=seed,scenario=scenario,strategy=strategy,arm=arm,
                  agent=agent.version,model=agent.model.version,incumbent=incumbent.name,
                  optimizer=type(optimizer).__module__+"."+type(optimizer).__qualname__,
                  optimizer_version=getattr(optimizer,"version","unversioned"),menu=[manifest(c) for c in menu],
                  evidence=evidence_type)
    frozen = lock.freeze(cfg,[config,details["gate"]])
    log("freeze",{"winner":cfg.name,"commit":frozen.digest})
    for variant in menu:
        if variant.name in details["scheduled_audits"]:
            audits = evaluate(search_engine,"candidate-audit",variant,
                              panel(tasks("candidate-audit",d.candidate_audit_n),seed),"full",log)
            details["candidate_audits"].append(dict(candidate=variant.name,inclusion_p=d.candidate_audit_rate,
                            n=len(audits),full_mean=fmean(r["outcome"] for r in audits)))
    score_engine = Engine(agent,Ledger(None),False)  # Deployment-cost panel is always cold.
    draws = panel(lock.open(frozen),seed,d.repeats)
    control = evaluate(score_engine,"incumbent",incumbent,draws,"full",log)
    chosen = evaluate(score_engine,"winner",cfg,draws,"full",log)
    rows = [dict(family=d0.task.family,task=d0.task.uid,seed=d0.seed,
                 winner=b["outcome"],incumbent=a["outcome"]) for d0,a,b in zip(draws,control,chosen)]
    hidden = paired_panel(rows,seed)
    hidden["success"] = fmean(r["winner"] for r in rows)
    hidden["incumbent_success"] = fmean(r["incumbent"] for r in rows)
    groups = {}
    for r in rows:
        groups.setdefault(r["task"],[]).append(r["winner"])
    hidden["pass_all_repeats"] = fmean(all(group) for group in groups.values())
    hidden["repeat_count"] = d.repeats
    hidden["units_per_task_execution"] = fmean(r["logical_units"] for r in chosen)
    wins = sum(r["winner"] for r in rows)
    hidden["units_per_success"] = sum(r["logical_units"] for r in chosen)/wins if wins else None
    hidden["p95_logical_ms"] = sorted(r["logical_ms"] for r in chosen)[math.ceil(.95*len(chosen))-1]
    audit_engine = Engine(agent,Ledger(None),d.cache)
    risk,component = None,[]
    if diagnostics:
        reference = panel(tasks("reference",d.reference_n),seed)
        means = {c.name:fmean(r["outcome"] for r in evaluate(audit_engine,"reference",c,reference,
                                                              "full",log)) for c in menu}
        best = max(means.values())
        entered = details["proposals"] or [incumbent.name]
        entered_best = max(means[n] for n in entered)
        # Incumbent can always return at gate; count its protection in the deployable set.
        finalists = details["finalists"]
        final_best = max(means[n] for n in finalists)
        dropped = set(details["eliminated"])
        reference_best = {n for n in entered if means[n]==entered_best}
        race_lost = reference_best.issubset(dropped)
        risk = dict(panel_means=means,reference_best=sorted(n for n,v in means.items() if v==best),
                    best_entrant_lost_in_race=race_lost,
                    proposal_regret=best-entered_best,shortlist_regret=entered_best-final_best,
                    material_shortlist_loss=entered_best-final_best>=d.practical_delta and entered_best>final_best,
                    selection_regret=best-means[cfg.name],gate_regret=final_best-means[cfg.name])
        # Post-freeze counterfactual for flagged rollouts, including those actually skipped.
        by_name = {c.name:c for c in menu}
        rescued = missed = 0
        for row in flagged_rows:
            variant = by_name[row["candidate"]]
            t = task_index[row["task"]]
            path = audit_engine.advance("shadow-continuation",variant,t,row["seed"],0,len(agent.stages),t.payload)
            value = agent.grade(t,path[-1].state)
            if row["continued"] and value != row["outcome"]:
                raise RuntimeError("synthetic counterfactual replay mismatch")
            rescued += value
            missed += value * (not row["continued"])
        counts = details["trajectory_audit"]
        risk["trajectory_shadow"] = dict(flagged=len(flagged_rows),recoveries=rescued,
                    successes_actually_skipped=missed,
                    audit_estimated_total_recoveries=counts["recoveries"]/d.audit_rate,
                    audit_estimated_skipped_successes=counts["recoveries"]*(1-d.audit_rate)/d.audit_rate)
        component = evaluate_components(audit_engine,menu,incumbent,tasks("components",d.pool_n),
                                        dict(zip(KNOBS,range(len(KNOBS)))),d.component_n,
                                        d.target_mix,seed,log=log)
    return dict(schema_version=1,config=config,winner=cfg.name,commit=frozen.digest,search=details,
                hidden=hidden,risk=risk,component=component,
                costs=dict(discovery=search_engine.ledger.summary(),holdout=score_engine.ledger.summary(),
                           diagnostics=audit_engine.ledger.summary()))
