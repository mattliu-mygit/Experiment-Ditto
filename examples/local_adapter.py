"""Offline plug-in example: extract two amounts and calculate their sum."""
from __future__ import annotations

import json
import random
from agentlab.api import Candidate, Reply, Step, Task, Usage, seed_for
from agentlab.design import Design
from agentlab.experiment import run_world

OPTIONS = tuple(Candidate(f"reader-{a}-sum-{b}", (("parse_spaces", a), ("sum_all", b)))
                for a in (0, 1) for b in (0, 1))


class LocalArithmetic:
    version = "python-integer-sum-v1"

    def generate(self, request: bytes, seed: int) -> Reply:
        values = json.loads(request)
        return Reply(str(sum(values)).encode(), Usage(1))


class ReceiptAgent:
    version = "receipt-fixture-v1"
    replayable = True
    stages = ("read", "sum")

    def __init__(self, model):
        self.model = model

    def dependencies(self, stage, cfg):
        return cfg.settings[:stage + 1]

    def quote(self, stage, cfg):
        return 1

    def step(self, stage, cfg, task, seed, state):
        if stage == 0:
            fields = task.payload.decode().split("|")
            values = [int(v) for v in fields if cfg.get("parse_spaces") or v.isdigit()]
            return Step(json.dumps(values).encode(), float(len(values) == 2), "parse_spaces", Usage(1))
        values = json.loads(state)
        request = json.dumps(values if cfg.get("sum_all") else values[:1]).encode()
        reply = self.model.generate(request, seed)
        return Step(reply.content, 0, "submitted", reply.usage)

    def grade(self, task, final):
        return int(int(final) == sum(map(int, task.payload.split(b"|"))))


def receipts(seed, split, n):
    rng = random.Random(seed_for(seed, split))
    tasks = []
    for i in range(n):
        a, b = rng.randrange(1, 99), rng.randrange(1, 99)
        field = f" {b}" if rng.random() < .5 else str(b)
        family = ("held-" if split=="hidden" else "dev-") + str(i%4)
        tasks.append(Task(f"{split}/{i}", family, "parse_spaces", f"{a}|{field}".encode()))
    return tuple(tasks)


def demo():
    return run_world(Design(entrants=4), agent=ReceiptAgent(LocalArithmetic()), task_factory=receipts,
                     menu=OPTIONS, incumbent=OPTIONS[0], evidence_type="local arithmetic fixture",
                     diagnostics=False)


if __name__ == "__main__":
    result = demo()
    print(json.dumps({k:result[k] for k in ("winner", "commit", "hidden")},indent=2))
