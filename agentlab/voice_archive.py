"""Verify the public voice-v2 scorecards, reduce to outcomes, and replay search policies."""
from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import random
from collections import Counter, defaultdict
from pathlib import Path
from statistics import fmean
from urllib.request import urlopen

from .api import canonical, seed_for
from .cli import destination, write_csv, write_json

ROOT = Path(__file__).resolve().parent.parent
SPEC = ROOT/"protocols/voice-replay.json"
SOURCE = ROOT/"results/pass3/voice/source"


def parse_scorecards(spec, manifest, local=None):
    rows, frame, models = [], None, set()
    for source in manifest:
        docs = {}
        for name in ("benchmark-submission.json","benchmark-metadata.json"):
            item = source[name]
            if local:
                raw = (local/(source["stem"]+"-"+name)).read_bytes()
            else:
                url = f"https://raw.githubusercontent.com/{spec['source']}/{spec['revision']}/{item['path']}"
                with urlopen(url,timeout=45) as response:
                    raw = response.read()
            github_id = hashlib.sha1(b"blob "+str(len(raw)).encode()+b"\0"+raw).hexdigest()
            if github_id != item["sha"] or len(raw) != item["bytes"]:
                raise ValueError("upstream blob failed identity check")
            docs[name] = json.loads(raw)
        package, meta = docs["benchmark-submission.json"], docs["benchmark-metadata.json"]
        model = meta["model_name"]
        if model in models or meta["evidence"] != spec["evidence"]:
            raise ValueError("duplicate model or incompatible release cohort")
        models.add(model)
        current = package["frame"]
        if current["revision"] != spec["frame_revision"] or current["trials"] != [0]:
            raise ValueError("unexpected frame revision or trial count")
        if frame is not None and frame != current:
            raise ValueError("benchmark frames or task bindings differ")
        frame = current
        expected = {(c["language"],c["domain"],str(t)):c["binding_revision"]
                    for c in frame["cells"] for t in c["canonical_task_ids"]}
        seen = set()
        for row in package["trials"]:
            key = row["language"],row["domain"],str(row["canonical_task_id"])
            if key in seen or key not in expected or expected[key] != row["binding_revision"] or row["trial"]!=0:
                raise ValueError("trial ID, task binding or coverage mismatch")
            seen.add(key)
            status, reward = row["status"],row["reward"]
            if not ((status=="error" and reward is None) or (status=="scored" and reward in (0,1))):
                raise ValueError("unknown status or nonbinary reward")
            rows.append(dict(model=model,language=key[0],domain=key[1],task=key[2],status=status,
                             reward="" if reward is None else int(reward)))
        if seen!=set(expected):
            raise ValueError("incomplete frame")
    return rows


def read_panel(rows,spec):
    panels = defaultdict(dict)
    errors = Counter()
    models = sorted({r["model"] for r in rows})
    if len(models)!=3:
        raise ValueError("protocol requires three matched configurations")
    for r in rows:
        d,t,lang = r["domain"],str(r["task"]),r["language"]
        if d not in spec["domains"] or lang not in spec["languages"]:
            raise ValueError("unknown domain/language")
        cell = panels[d].setdefault(t,{}).setdefault(lang,{})
        if r["model"] in cell:
            raise ValueError("duplicated observations")
        if r["status"]=="error" and r["reward"]=="":
            value = None
            errors[d,lang,r["model"]]+=1
        elif r["status"]=="scored" and str(r["reward"]) in {"0","1"}:
            value = int(r["reward"])
        else:
            raise ValueError("invalid score record")
        cell[r["model"]] = value
    for domain in spec["domains"]:
        cases=panels[domain]
        if len(cases)!=50 or any(set(c)!=set(spec["languages"]) or
                                 any(sorted(vals)!=models for vals in c.values()) for c in cases.values()):
            raise ValueError("unbalanced benchmark frame")
    return panels,models,errors


def choose(training, models, arm, tie_order, random_menu=None):
    """Training consists solely of the 40 English result vectors."""
    if len(training)!=40 or len(tie_order)!=len(models) or set(tie_order)!=set(models):
        raise ValueError("invalid 40-case panel or tie order")
    episodes = 0
    def ranking(items, rows):
        nonlocal episodes
        episodes += len(items)*len(rows)
        return sorted(items,key=lambda m:(-sum(row[m] or 0 for row in rows),tie_order.index(m)))
    if arm=="full":
        kept = list(models)
        winner = ranking(kept,training)[0]
    elif arm=="random32":
        if random_menu is None or sorted(random_menu) != sorted(models):
            raise ValueError("random control needs an independent ordering")
        kept = random_menu[:2]
        winner = ranking(kept,training[8:])[0]
    else:
        n = {"first4":4,"first8":8,"first16":16}[arm]
        kept = ranking(models,training[:n])[:2]
        winner = ranking(kept,training[n:])[0]
    return dict(winner=winner,retained=kept,episodes=episodes)


def selections(panels,models,spec):
    folds=[]
    for d,cases in panels.items():
        for seed in spec["seeds"]:
            ids = sorted(cases)
            random.Random(seed_for("voice-folds",d,seed)).shuffle(ids)
            for k in range(spec["folds"]):
                test = ids[k::spec["folds"]]
                test_set = set(test)
                train = [x for x in ids if x not in test_set]
                random.Random(seed_for("voice-train",d,seed,k)).shuffle(train)
                order = list(models)
                random.Random(seed_for("voice-ties",d,seed,k)).shuffle(order)
                # An independent random shortlist is distinct from the tie-break draw.
                random_menu = list(models)
                random.Random(seed_for("voice-random-menu",d,seed,k)).shuffle(random_menu)
                rows = [cases[x]["en"] for x in train]
                choices = {a:choose(rows,models,a,order,random_menu) for a in spec["controls"]}
                folds.append(dict(domain=d,seed=seed,fold=k,train=train,test=test,choices=choices))
    return folds


def crossed_interval(matrix,seed,draws=1000):
    rng = random.Random(seed)
    n,p=len(matrix),len(matrix[0])
    vals=[]
    for _ in range(draws):
        schedules=Counter(rng.choices(range(n),k=n))
        means=[sum(matrix[i][j]*w for i,w in schedules.items())/n for j in range(p)]
        vals.append(fmean(rng.choices(means,k=p)))
    vals.sort()
    return vals[int(.025*draws)],vals[int(.975*draws)-1]


def summarize(folds,panels,models,spec):
    summary=[]
    for d,cases in panels.items():
        ds=[f for f in folds if f["domain"]==d]
        ids=sorted(cases)
        for scope,langs in (("English",["en"]),("Other five languages",[l for l in spec["languages"] if l!="en"])):
            for a in spec["controls"]:
                effects=defaultdict(dict)
                answers, reference, score_only, gaps = [],[],[],[]
                for f in ds:
                    pick=f["choices"][a]
                    opt=pick["winner"]
                    base=f["choices"]["full"]["winner"]
                    vals=Counter()
                    for t in f["test"]:
                        scores,ref=[],[]
                        for lang in langs:
                            obs=cases[t][lang]
                            scores.append(obs[opt] or 0)
                            ref.append(obs[base] or 0)
                            if all(obs[m] is not None for m in models):
                                score_only.append(obs[opt]-obs[base])
                            for m in models:
                                vals[m]+=obs[m] or 0
                        answers.extend(scores)
                        reference.extend(ref)
                        if t in effects[f["seed"]]:
                            raise ValueError("task evaluated twice in one repeat")
                        effects[f["seed"]][t]=fmean(scores)-fmean(ref)
                    gaps.append((max(vals.values())-max(vals[m] for m in pick["retained"]))/
                                (len(f["test"])*len(langs)))
                matrix=[[effects[s][t] for t in ids] for s in spec["seeds"]]
                lo,hi=crossed_interval(matrix,seed_for(d,scope,a))
                summary.append(dict(domain=d,language_panel=scope,policy=a,success=fmean(answers),
                             full_success=fmean(reference),delta=fmean(map(fmean,matrix)),
                             delta_lo95=lo,delta_hi95=hi,episodes_per_search=ds[0]["choices"][a]["episodes"],
                             scored_only_delta=fmean(score_only) if score_only else None,
                             all_scored_cells_per_repeat=len(score_only)//len(spec["seeds"]),
                             material_shortlist_loss_folds=sum(g>=.03 for g in gaps),folds=len(ds)))
    return summary


def replay(source,spec,output):
    with (source/"outcomes.csv").open() as stream:
        panels,models,errors=read_panel(list(csv.DictReader(stream)),spec)
    with destination(output) as out:
        folds=selections(panels,models,spec)
        stamp=hashlib.sha256(canonical([spec,folds])).hexdigest()
        with gzip.open(out/"choices.json.gz","wt") as f:
            json.dump(dict(digest=stamp,folds=folds),f)
        with gzip.open(out/"choices.json.gz","rt") as f:
            locked=json.load(f)
        if hashlib.sha256(canonical([spec,locked["folds"]])).hexdigest()!=locked["digest"]:
            raise RuntimeError("frozen choices changed")
        summary=summarize(locked["folds"],panels,models,spec)
        write_csv(out/"summary.csv",summary)
        write_json(out/"audit.json",dict(models=models,original_calls=sum(len(x)*len(models)*len(spec["languages"])
                      for x in panels.values()),distinct_canonical_tasks=sum(map(len,panels.values())),
                      errors=[dict(domain=d,language=l,model=m,n=n) for (d,l,m),n in sorted(errors.items())],
                      selections=len(folds)*len(spec["controls"]),digest=stamp,external_inference_calls=0))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=["extract","replay"])
    p.add_argument("--protocol",type=Path,default=SPEC)
    p.add_argument("--source",type=Path,default=SOURCE)
    p.add_argument("--originals",type=Path,help="directory of pinned files named STEM-benchmark-*.json")
    p.add_argument("--out",type=Path,required=True)
    args=p.parse_args()
    spec=json.loads(args.protocol.read_text())
    if args.action=="replay":
        replay(args.source,spec,args.out)
    else:
        manifest=json.loads((args.source/"manifest.json").read_text())
        rows=parse_scorecards(spec,manifest,args.originals)
        read_panel(rows,spec)
        with destination(args.out) as out:
            write_csv(out/"outcomes.csv",rows)
            write_json(out/"manifest.json",manifest)


if __name__=="__main__":
    main()
