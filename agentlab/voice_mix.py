"""Check target-language sampling against English-only selection on the same task IDs."""
import argparse
import csv
import gzip
import hashlib
import json
from collections import defaultdict
from pathlib import Path
import random
from statistics import fmean

from .api import canonical, seed_for
from .cli import destination,write_csv,write_json
from .voice_archive import ROOT,SOURCE,SPEC,choose,crossed_interval,read_panel


def balanced(n,languages,rng):
    order = list(languages)
    rng.shuffle(order)
    result = (order*(n//len(order)+1))[:n]
    rng.shuffle(result)
    return result


def run(source,spec,mix,output):
    with (source/"outcomes.csv").open() as f:
        panels,models,_=read_panel(list(csv.DictReader(f)),spec)
    decisions=[]
    for d,cases in panels.items():
        for seed in mix["seeds"]:
            ids=sorted(cases)
            random.Random(seed_for("mix-folds",d,seed)).shuffle(ids)
            for k in range(5):
                test=ids[k::5]
                test_set=set(test)
                train=[i for i in ids if i not in test_set]
                rng=random.Random(seed_for("mix-training",d,k,seed))
                rng.shuffle(train)
                order=list(models)
                rng.shuffle(order)
                langs=balanced(8,mix["target"],rng)+balanced(32,mix["target"],rng)
                choices={}
                for prefix,ls in (("en",["en"]*40),("mix",langs)):
                    rows=[cases[t][l] for t,l in zip(train,ls)]
                    for arm in ("full","first8"):
                        choices[prefix+"_"+arm]=choose(rows,models,arm,order)
                decisions.append(dict(domain=d,seed=seed,fold=k,train=train,test=test,
                                      languages=langs,choices=choices))
    with destination(output) as out:
        digest=hashlib.sha256(canonical([mix,decisions])).hexdigest()
        with gzip.open(out/"choices.json.gz","wt") as f:
            json.dump(dict(digest=digest,folds=decisions),f)
        with gzip.open(out/"choices.json.gz","rt") as f:
            locked=json.load(f)
        if locked["digest"]!=hashlib.sha256(canonical([mix,locked["folds"]])).hexdigest():
            raise RuntimeError("choice digest mismatch")
        results=[]
        for d,cases in panels.items():
            ds=[f for f in locked["folds"] if f["domain"]==d]
            for arm,base in (("mix_first8","en_first8"),("mix_full","en_full"),("mix_first8","mix_full")):
                by_seed=defaultdict(dict)
                values,refs=[],[]
                for f in ds:
                    a,b=[f["choices"][n]["winner"] for n in (arm,base)]
                    for t in f["test"]:
                        x,y=[fmean(cases[t][l][m] or 0 for l in mix["target"]) for m in (a,b)]
                        by_seed[f["seed"]][t]=x-y
                        values.append(x)
                        refs.append(y)
                mat=[[by_seed[s][t] for t in sorted(cases)] for s in mix["seeds"]]
                lo,hi=crossed_interval(mat,seed_for("mix-ci",d,arm,base))
                results.append(dict(domain=d,arm=arm,baseline=base,target_success=fmean(values),
                                    baseline_target_success=fmean(refs),delta=fmean(map(fmean,mat)),
                                    lo95=lo,hi95=hi))
        write_csv(out/"comparisons.csv",results)
        write_json(out/"audit.json",dict(selections=len(decisions)*4,digest=digest,new_calls=0))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source",type=Path,default=SOURCE)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    run(a.source,json.loads(SPEC.read_text()),json.loads((ROOT/"protocols/voice-language-mix.json").read_text()),a.out)


if __name__=="__main__":
    main()
