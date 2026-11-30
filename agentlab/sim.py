"""Synthetic fixture. All model responses, times, tokens and prices are fabricated."""
from __future__ import annotations

import itertools
import random
from .api import Candidate, Reply, Step, Task, Usage, seed_for

KNOBS = ("retrieve", "plan", "verify")
MENU = tuple(Candidate("".join(map(str, bits)), tuple(zip(KNOBS, bits)))
             for bits in itertools.product((0, 1), repeat=3))
BASE = MENU[0]
SCENARIOS = ("aligned", "late_recovery", "shift", "null")
FAMILIES = ("lookup", "compose", "check", "route")
HIDDEN_FAMILIES = ("unseen-archive", "unseen-queue", "unseen-ledger", "unseen-mail")


class SyntheticModel:
    version = "keyed-uniform-v1"

    def generate(self, request: bytes, seed: int) -> Reply:
        # Named common random numbers couple paired configurations without call-order effects.
        value = seed_for(request.hex(), seed) / 2**64
        return Reply(value.hex().encode(), Usage(1, 32, 4, 2, 25))


class SyntheticAgent:
    stages = ("retrieve", "plan", "answer")
    replayable = True

    def __init__(self, scenario: str, model=None):
        if scenario not in SCENARIOS:
            raise ValueError(scenario)
        self.scenario = scenario
        self.version = "synthetic-v2/" + scenario
        self.model = SyntheticModel() if model is None else model

    def dependencies(self, stage, cfg):
        return tuple(cfg.settings[:stage + 1])  # Earlier results are also in the key.

    def quote(self, stage, cfg):
        return (1, 2, 4)[stage] + cfg.get(KNOBS[stage])

    def step(self, stage, cfg, task, seed, state):
        reply = self.model.generate((task.uid + "/" + self.stages[stage]).encode(), seed)
        u = float.fromhex(reply.content.decode())
        level, answer = map(int, task.payload.split(b","))
        hard = level / 100
        retrieval, planning, verify = (cfg.get(k) for k in KNOBS)
        late = self.scenario == "late_recovery" or (
            self.scenario == "shift" and not task.uid.startswith("cal/"))
        if self.scenario == "null":
            retrieval = planning = verify = 0
        if stage == 0:
            p = .64 - .30 * hard + retrieval * (.34 if task.tag == "retrieve" else .12)
            good = u < p
            new = b"1" if good else b"0"
            signal = "ready" if good else "retrieve"
        elif stage == 1:
            p = (.75 if state == b"1" else .17) - .12 * hard
            p += planning * (.35 if task.tag == "plan" else .12)
            if late:
                p -= .40 * planning + .22 * retrieval
            good = u < p
            new = state + (b"1" if good else b"0")
            signal = "ready" if good else ("plan" if state == b"1" else "retrieve")
        else:
            ready = state[-1:] == b"1"
            p = (.89 - .10 * hard if ready else .014)
            if late:
                p = (.55 if ready else .09) + .29 * planning + .15 * retrieval
                p += verify * (.35 if not ready else .08)
            else:
                p += verify * ((.08 if task.tag == "verify" else .025) if ready else .008)
            good = u < min(.995, p)
            new = str(answer if good else answer + 1).encode()
            signal = "submitted"
        units = self.quote(stage, cfg)
        usage = Usage(units, reply.usage.input_tokens * units, reply.usage.output_tokens * units,
                      reply.usage.micro_usd * units, reply.usage.latency_ms * units)
        return Step(new, float(good) if stage < 2 else 0., signal, usage)

    def grade(self, task, final):
        return int(final == task.payload.split(b",")[1])


def make_tasks(seed: int, split: str, n: int) -> tuple[Task, ...]:
    rng = random.Random(seed_for(seed, "tasks", split))
    families = HIDDEN_FAMILIES if split == "hidden" else FAMILIES
    tasks = []
    for i in range(n):
        # Hidden panel is balanced across new family IDs. Each family has a distinct case mix.
        f = i % len(families) if split == "hidden" else rng.randrange(len(families))
        tag = KNOBS[f % 3] if rng.random() < .58 else rng.choice(KNOBS)
        level = rng.randrange(15, 101) if split == "hidden" else rng.randrange(101)
        answer = rng.randrange(100000)
        tasks.append(Task(f"{split}/{seed}/{i}", families[f], tag, f"{level},{answer}".encode()))
    return tuple(tasks)
