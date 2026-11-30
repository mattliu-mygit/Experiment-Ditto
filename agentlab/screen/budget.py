"""Fresh development draws under the same number of labeled tasks and a hard work ceiling."""
from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path
import random
from time import perf_counter

from .policy import Meter, score_locked
from .study import analyze, case_dump, case_load, digest
from ..api import seed_for
from ..cli import destination, write_csv, write_json


def decide(cases, n, seed):
    if not 0 <= n < len(cases) or len({c.uid for c in cases}) != len(cases):
        raise ValueError("invalid fixed-label panel")
    names = sorted(cases[0].cells)
    def ranked(scores):
        return sorted(scores,key=lambda x:(-scores[x],seed_for(seed,"tie",x)))
    ledger = Meter()
    if n:
        first = ledger.read(cases[:n],names,"screen",True)
        shortlist = ranked(first)[:(len(names)+1)//2]
    else:
        shortlist = names
    scores = ledger.read(cases[n:],shortlist,"gate",True)
    return dict(winner=ranked(scores)[0],shortlist=shortlist,restored=[],gate_scores=scores,
                cost=sum(ledger.phases.values()),by_phase=dict(ledger.phases),
                labeled_cases=len(ledger.labels),graded_pairs=len(ledger.grade_reads))


def study(folder, source, original, spec, replay=None):
    start = perf_counter()
    write_json(folder/"protocol.json",spec)
    for kind in spec["studies"]:
        out = folder/kind
        out.mkdir()
        dev = list(case_load(source/kind/kind/"dev.jsonl.gz"))
        decisions,assignments = [],{}
        for seed in spec["seeds"]:
            panel = random.Random(seed_for("fixed-labels",seed)).sample(dev,spec["total_cases"])
            assignments[str(seed)] = [c.uid for c in panel]
            full = decide(panel,0,seed)
            for n in spec["early_sizes"]:
                arm = f"first{n}" if n else "full"
                d = decide(panel,n,seed) if n else full
                if d["cost"]>full["cost"] or d["labeled_cases"]!=spec["total_cases"]:
                    raise RuntimeError("violated paired resource ceiling")
                decisions.append(dict(arm=arm,seed=seed,study=kind,**d))
        lock = dict(decisions=decisions,assignments=assignments,protocol_digest=digest(spec))
        lock["digest"] = digest(lock)
        write_json(out/"frozen.json",lock)
        locked = json.loads((out/"frozen.json").read_text())
        commitment = locked.pop("digest")
        if digest(locked)!=commitment:
            raise RuntimeError("frozen selection mismatch")
        if kind=="ocr" and replay is None:
            from .ocr import OCR
            workload = OCR(original)
            hidden = workload.panel("hidden",spec["ocr_hidden_offset"],spec["ocr_hidden_n"])
            meta = workload.meta
        elif kind=="ocr":
            hidden = list(case_load(replay/kind/"hidden.jsonl.gz"))
            meta = json.loads((replay/kind/"metadata.json").read_text())
        else:
            hidden = list(case_load(source/kind/kind/"hidden.jsonl.gz"))
            meta = {"panel":"reused initial digits holdout"}
        if kind=="ocr":
            prior_ids = {c.uid for c in case_load(source/kind/kind/"hidden.jsonl.gz")}
            if prior_ids & {c.uid for c in hidden}:
                raise RuntimeError("follow-up OCR reused original scorecard cases")
            case_dump(out/"hidden.jsonl.gz",hidden)
        records = [{**d,**score_locked(d,hidden,spec["material_loss"])} for d in locked["decisions"]]
        contrasts = [(f"first{n}","full") for n in spec["early_sizes"] if n]
        summary,paired = analyze(records,hidden,contrasts)
        write_csv(out/"summary.csv",summary)
        write_csv(out/"paired.csv",paired)
        with gzip.open(out/"runs.jsonl.gz","wt") as f:
            for r in records:
                f.write(json.dumps(r,separators=(",",":"))+"\n")
        write_json(out/"metadata.json",dict(meta,commit=commitment,hidden_n=len(hidden)))
    write_json(folder/"execution.json",dict(wall_seconds=perf_counter()-start,
               mode="replay" if replay is not None else "fresh OCR; stored digit outcomes"))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",required=True)
    p.add_argument("--source",type=Path,default=Path("results/pass2"))
    p.add_argument("--protocol",type=Path,default=Path("protocols/fixed-labels.json"))
    p.add_argument("--replay",type=Path,help="read stored follow-up OCR outputs")
    args = p.parse_args()
    original = json.loads((args.source/"ocr"/"protocol.json").read_text())
    spec = json.loads(args.protocol.read_text())
    if args.replay and json.loads((args.replay/"protocol.json").read_text())!=spec:
        p.error("replay protocol mismatch")
    with destination(args.out) as folder:
        study(folder,args.source,original,spec,args.replay)
    print(f"Completed fixed-label study in {args.out}")


if __name__=="__main__":
    main()
