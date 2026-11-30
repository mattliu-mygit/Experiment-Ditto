"""Locally executed workloads and synthetic stress fixtures."""
from __future__ import annotations

import hashlib
import random

from .policy import Case, Cell
from ..api import seed_for
from ..sim import MENU, SyntheticAgent, make_tasks


def simulation(scenario, seed, split, n):
    agent = SyntheticAgent(scenario)
    cases = []
    for task in make_tasks(seed,split,n):
        cells, costs, cache = {}, {}, {}
        rollout_seed = seed_for("screen-v2", seed, task.uid)
        for cfg in MENU:
            state = task.payload
            ops = []
            for i in range(3):
                op = f"{i}/{cfg.name[:i+1]}"
                if op not in cache:
                    cache[op] = agent.step(i,cfg,task,rollout_seed,state)
                step = cache[op]
                costs[op] = step.usage.units
                state = step.state
                ops.append(op)
                if i == 1:
                    confidence = step.proxy
            cells[cfg.name] = Cell(confidence,state.decode(),tuple(ops[:2]),tuple(ops[2:]))
        cases.append(Case(task.uid,task.family,task.payload.split(b",")[1].decode(),cells,costs))
    return cases


class Digits:
    def __init__(self, spec):
        import numpy as np
        import sklearn
        from sklearn.datasets import load_digits
        self.np = np
        ds = load_digits()
        # Exact-image deduplication before splitting. Record file-independent content digest.
        ids = list(range(len(ds.data)))
        random.Random(197213).shuffle(ids)
        unique, seen = [], set()
        for i in ids:
            key = ds.data[i].tobytes()
            if key not in seen:
                seen.add(key)
                unique.append(i)
        train = unique[:spec["digits_train"]]
        stop = len(train)+spec["digits_dev"]
        self.splits = {"dev":unique[len(train):stop], "hidden":unique[stop:]}
        self.x, self.y = ds.data, ds.target
        self.train_data = self.x[train]
        self.train_labels = self.y[train]
        self.spec = spec["digits"]
        self.prototypes = {}
        for scale in ("coarse","fine"):
            x = self.features(self.train_data,scale)
            for k in (1,4):
                prototypes = [group.mean(axis=0) for label in range(10)
                              for group in np.array_split(x[self.train_labels==label],k)]
                self.prototypes[scale,k] = np.array(prototypes)
        self.meta = dict(implementation="nearest-prototype cascade with optional five-neighbor fallback",
                         sklearn=sklearn.__version__,numpy=np.__version__,training_cases=len(train),
                         dataset_sha256=hashlib.sha256(ds.data.tobytes()+ds.target.tobytes()).hexdigest(),
                         split_sizes={k:len(v) for k,v in self.splits.items()},removed_duplicates=len(ids)-len(unique),
                         units="scalar coordinate distances examined; excludes fitting and array overhead")

    def features(self, x, scale):
        if scale == "fine":
            return x
        return x.reshape(-1,4,2,4,2).mean(axis=(2,4)).reshape(-1,16)

    def panel(self, split):
        np = self.np
        out = []
        for i in self.splits[split]:
            costs, cells = {}, {}
            fallback = None
            for (scale,k), prototypes in self.prototypes.items():
                name = f"{scale}-{k}"
                x = self.features(self.x[i:i+1],scale)[0]
                dist = ((prototypes-x)**2).sum(axis=1).reshape(10,k).min(axis=1)
                order = np.argsort(dist,kind="stable")
                first, second = order[:2]
                margin = float((dist[second]-dist[first])/max(1e-12,dist[second]))
                costs[name] = int(prototypes.size)
                cells[name+"/plain"] = Cell(margin,str(first),(name,))
                if margin < self.spec["retry_margin"]:
                    if fallback is None:
                        dist_all = ((self.train_data-self.x[i])**2).sum(axis=1)
                        nearest = np.argsort(dist_all,kind="stable")[:self.spec["neighbors"]]
                        fallback = str(np.bincount(self.train_labels[nearest],minlength=10).argmax())
                        costs["knn"] = int(self.train_data.size)
                    cells[name+"/retry"] = Cell(margin,fallback,(name,),("knn",))
                else:
                    cells[name+"/retry"] = cells[name+"/plain"]
            out.append(Case(f"digit/{i}", "handwriting", str(self.y[i]), cells, costs))
        return out
