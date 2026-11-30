"""Paired single-edit probes using a pre-intervention task tag and fresh downstream runs."""
from __future__ import annotations

from statistics import fmean
from .api import seed_for
from .design import sample


def evaluate_components(engine, menu, incumbent, pool, stage_for_setting, n, mixture, seed,
                        *, local_only=False, log=lambda kind, row: None):
    """Return target-population effects. Supply a semantic stage mapping for any adapter.

    The component proxy measures the edited stage. At the terminal stage use the external
    grade. In local_only mode, intermediate components stop at their own stage boundary.
    """
    if not pool or n < 1 or not 0 <= mixture < 1:
        raise ValueError("invalid component sampling design")
    stage_count = len(engine.agent.stages)
    output = []
    base = dict(incumbent.settings)
    for candidate in menu:
        settings = dict(candidate.settings)
        if settings.keys() != base.keys():
            raise ValueError("all candidates must use the same named settings")
        changes = [name for name in base if base[name] != settings[name]]
        if len(changes) != 1 or changes[0] not in stage_for_setting:
            continue
        name, = changes
        stage = stage_for_setting[name]
        if not 0 <= stage < stage_count:
            raise ValueError("component stage is out of range")
        end = stage + 1 if local_only else stage_count
        draws = sample(pool, {name}, n, mixture, seed_for(seed, name))
        pairs = []
        start_units = engine.ledger.units
        for draw in draws:
            observations = []
            for variant in (incumbent, candidate):
                task = draw.task
                steps = engine.advance("component", variant, task, draw.seed, 0, end, task.payload)
                final = engine.agent.grade(task, steps[-1].state) if end == stage_count else None
                local = final if stage == stage_count - 1 else steps[stage].proxy
                observations.append((local, final))
            control, treatment = observations
            pairs.append((draw, control, treatment))
            log("component_pair", dict(edit=name, task=draw.task.uid, seed=draw.seed,
                                       target_p=draw.p, draw_q=draw.q,
                                       control=control, treatment=treatment))
        output.append(dict(
            edit=name, candidate=candidate.name, n=n, target_pool=len(pool),
            target_fraction=fmean(t.tag == name for t in pool),
            drawn_fraction=fmean(d.task.tag == name for d in draws),
            local_delta=fmean(d.weight * (b[0]-a[0]) for d,a,b in pairs),
            final_delta=(fmean(d.weight * (b[1]-a[1]) for d,a,b in pairs)
                         if end == stage_count else None),
            new_harm=(fmean(d.weight * (a[1]==1 and b[1]==0) for d,a,b in pairs)
                      if end == stage_count else None),
            billed_units=engine.ledger.units-start_units,
        ))
    return output
