"""Paired two-hop lookup retries with a shared first attempt and separate model profiles."""
import argparse
import hashlib
import json
import random
import re
import time
from collections import Counter
from itertools import islice
from pathlib import Path

from .routing.panel import fingerprint
from .routing.study import LocalGGUF, file_hash, store_json

ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / "protocols/search-repair.json"
NAMES = ("Anna", "Ben", "Ella", "Jack", "Lily", "Mary", "Sam", "Tom")
ITEMS = (("rabbit", "bunny"), ("boat", "ship"), ("rock", "stone"), ("cup", "mug"),
         ("bag", "sack"), ("hat", "cap"), ("kite", "glider"), ("coin", "penny"))
COLORS = ("red", "blue", "green", "pink")
ARMS = ("reflection", "repair")
SYSTEM = "Use the local catalog. Follow the response format. An item can have an old name."
SPEC = json.loads(PROTOCOL.read_text())


def make_case(i, split="pilot"):
    case_id = hashlib.sha256(f"ditto-repair:{SPEC['seed']}:{split}:{i}".encode()).hexdigest()
    rng = random.Random(int(case_id, 16))
    names = rng.sample(NAMES, 3)
    (item, alias), (other, _), (fourth, _) = rng.sample(ITEMS, 3)
    old, shared = bool(i % 2), bool(i // 2 % 2)
    owner = names[0]
    pairs = [(owner, item), (names[1], item), (owner if shared else names[2], other), (names[2], fourth)]
    ids, colors = rng.sample(list("ABCD"), 4), rng.sample(COLORS, 4)
    records = [dict(id=ids[k], owner=o, item=t, shelf=colors[k]) for k, (o,t) in enumerate(pairs)]
    target = records[0]
    rng.shuffle(records)
    return dict(id=case_id, owner=owner, title=alias if old else item, target=target["id"],
                correct_shelf=target["shelf"], records=records,
                cell=("alias" if old else "familiar") + ("_shared" if shared else "_unique"))


def words(text):
    return re.findall(r"[a-z]+", text.lower())


def search(case, query):
    terms = set(words(query))
    return [{k:r[k] for k in ("id", "owner", "item")} for r in case["records"]
            if terms and terms <= {r["owner"].lower(), r["item"]}]


def open_record(case, hits, choice):
    if choice not in {r["id"] for r in hits}:
        return None
    return next(r for r in case["records"] if r["id"] == choice)


def render_hits(hits):
    return ", ".join(f"{r['id']}={r['owner']} {r['item']}" for r in hits) or "none"


def parse_query(reply):
    lines = [s.strip() for s in reply.strip().splitlines() if s.strip()]
    for line in reversed(lines):
        if line.lower().startswith("query:"):
            return line.split(":", 1)[1].strip()
    return ""


def parse_choice(reply, options):
    raw = reply.strip().strip(" .\"'").lower()
    return next((opt for opt in options if opt.lower() == raw), None)


class InstructionModel(LocalGGUF):
    def __init__(self, path, threads):
        super().__init__(path, threads)
        self.identity = {**self.identity, "profile":"instruction", "prompt_format":"explicit ChatML"}

    def decide(self, prompt, options):
        # Feed exact token IDs so prompt accounting and the limit use the same tokenizer.
        chat = f"<|im_start|>system\n{SYSTEM}<|im_end|>\n<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n"
        tokens = self.model.tokenize(chat.encode(), add_bos=False, special=True)
        if len(tokens) > SPEC["max_input_tokens_per_call"]:
            raise ValueError("request exceeds frozen prompt cap")
        self.model.reset()
        stop_ids = {self.model.token_eos()}
        for marker in (b"<|im_end|>", b"<|im_start|>"):
            encoded = self.model.tokenize(marker, add_bos=False, special=True)
            if len(encoded) == 1:
                stop_ids.add(encoded[0])
        visible = []
        sampled = 0
        stream = self.model.generate(tokens, temp=0, repeat_penalty=1.0, reset=True)
        for token in islice(stream, SPEC["max_output_tokens_per_call"]):
            sampled += 1
            if token in stop_ids:
                break
            visible.append(token)
        text = self.model.detokenize(visible, prev_tokens=tokens).decode("utf-8", errors="replace")
        return text, dict(prompt_tokens=len(tokens), completion_tokens=sampled)



class ConstrainedModel:
    def __init__(self, assets):
        from .story_model import StoryReader
        import numpy as np
        artifacts = json.loads((ROOT/"protocols/story-evidence.json").read_text())["artifacts"]
        hashes = {n:file_hash(assets/n) for n in artifacts}
        if any(hashes[n] != artifacts[n]["sha256"] for n in artifacts):
            raise ValueError("unexpected diagnostic checkpoint or tokenizer")
        self.reader = StoryReader(assets/"qat_int4.npz", assets/"tok512.bin")
        self.identity = {"profile":"constrained", "model":"stories260K QwenPU int4",
                         "artifacts":hashes, "numpy":np.__version__}

    def decide(self, prompt, options):
        # Both profiles receive the same public task information. Only this diagnostic
        # is given a menu of possible responses to the query-planning instruction.
        choices = [" "+s for s in options]
        prefix = self.reader.tokenizer.encode(prompt)
        joined = [self.reader.tokenizer.encode(prompt+s) for s in choices]
        lengths = [len(j)-len(prefix) for j in joined]
        if len(choices)>4 or any(len(j)-1>256 or n<1 for j,n in zip(joined,lengths)):
            raise ValueError("diagnostic model exceeded its scoring budget")
        scores, positions = self.reader.score(prompt,choices)
        normalized = [s/n for s,n in zip(scores,lengths)]
        best = max(range(len(options)),key=normalized.__getitem__)
        return options[best], dict(passes=len(options), positions=positions,
                                   continuation_tokens_scored=sum(lengths), mean_logp=normalized)


def history(first):
    opened = first["opened"]
    seen = f"{opened['id']} on {opened['shelf']}" if opened else "none"
    return (f"Prior query={first['query']}; hits={render_hits(first['hits'])}; "
            f"opened={seen}; answer={first['answer'] or 'none'}; failed.")


def episode(case, arm, ask, first=None):
    title, owner = case["title"], case["owner"]
    task = f"Where is {owner}'s {title}? Find its shelf."
    query, raw_plan = title, None
    if arm != "first":
        labels = [owner,title,owner+" "+title]
        random.Random(case["id"]+"query").shuffle(labels)
        if arm == "repair":
            instruction = "Repair the failed search. Return only QUERY: followed by new catalog terms."
            plans = ["QUERY: "+s for s in labels]
        else:
            instruction = "Explain the failed attempt briefly. End with QUERY: and catalog terms on a new line."
            notes = {owner:"The title may be old.", title:"The title may still work.",
                     owner+" "+title:"The owner and title may narrow it down."}
            plans = [notes[s]+"\nQUERY: "+s for s in labels]
        raw_plan = ask("plan",f"{task}\n{history(first)}\n{instruction}\nResponse:",plans)
        query = parse_query(raw_plan)
    hits = search(case,query)
    selected = opened = answer = None
    if hits:
        choices = [r["id"] for r in hits]
        raw = ask("open",f"{task}\nFound: {render_hits(hits)}. Choose one record. Reply with its letter only:",choices)
        selected = parse_choice(raw,choices)
        opened = open_record(case,hits,selected)
        if opened:
            options = list(COLORS)
            random.Random(case["id"]+"shelf").shuffle(options)
            raw = ask("answer",f"{task}\nRecord: {opened['owner']} {opened['item']}, shelf {opened['shelf']}. Reply with one shelf color:",options)
            answer = parse_choice(raw,options)
    correct = bool(opened and opened["id"] == case["target"] and answer == case["correct_shelf"])
    return dict(query=query, raw_plan=raw_plan, hits=hits, requested_id=selected, opened=opened,
                target_returned=case["target"] in {r["id"] for r in hits},
                target_opened=opened is not None and opened["id"] == case["target"],
                answer=answer, success=correct, searches=1, opens=int(bool(hits)),
                invalid_format=(raw_plan is not None and not query) or (bool(hits) and selected is None)
                               or (opened is not None and answer is None))


def reference(case):
    hits = search(case,case["owner"])
    canonical = dict((alias,word) for word,alias in ITEMS).get(case["title"],case["title"])
    match = next((r for r in hits if (r["owner"],r["item"]) == (case["owner"],canonical)),None)
    rec = open_record(case,hits,match["id"]) if match else None
    return bool(rec and rec["id"] == case["target"] and rec["shelf"] == case["correct_shelf"])


def account(calls):
    fields = ("prompt_tokens","completion_tokens","passes","positions","continuation_tokens_scored","wall_seconds","cpu_seconds")
    return {f:sum(c.get(f,0) for c in calls) for f in fields if any(f in c for c in calls)}


def collect(model, out):
    out.mkdir(parents=True,exist_ok=True)
    cases = [make_case(i) for i in range(SPEC["n_cases"])]
    manifest = dict(protocol_sha256=file_hash(PROTOCOL), implementation_sha256=file_hash(Path(__file__)),
                    panel_sha256=fingerprint(cases), case_ids=[c["id"] for c in cases],
                    model=model.identity, initial_search="supplied title", inference_provider_usd=0)
    manifest_file = out/"manifest.json"
    if manifest_file.exists():
        if json.loads(manifest_file.read_text()) != manifest:
            raise ValueError("existing run differs in model, protocol, code or cases")
    else:
        store_json(manifest_file,manifest,exclusive=True)
    rows = []
    for case in cases:
        home = out/"receipts"/case["id"]
        home.mkdir(parents=True,exist_ok=True)
        def run(arm,first=None):
            calls = []
            def ask(stage,prompt,options):
                path = home/f"{arm}-{stage}.json"
                request = dict(stage=stage,prompt=prompt,options=options)
                if path.exists():
                    row = json.loads(path.read_text())
                    if row["request"] != request:
                        raise ValueError("receipt belongs to a different request")
                else:
                    wall,cpu = time.perf_counter(),time.process_time()
                    reply,usage = model.decide(prompt,options)
                    row = dict(request=request,reply=reply,wall_seconds=time.perf_counter()-wall,
                               cpu_seconds=time.process_time()-cpu,**usage)
                    store_json(path,row,exclusive=True)
                calls.append(row)
                return row["reply"]
            result = episode(case,arm,ask,first)
            return dict(**result,model_calls=len(calls),usage=account(calls))
        first = run("first")
        paths = {arm:"first" for arm in ARMS}
        executed = {"first": first}
        if not first["success"]:
            order = list(ARMS) if not first["hits"] else ["reflection"]
            if len(order)==2:
                random.Random(case["id"]+"order").shuffle(order)
            for arm in order:
                executed[arm] = run(arm,first)
            paths = dict(reflection="reflection",repair="repair" if not first["hits"] else "reflection")
        rows.append(dict(id=case["id"],cell=case["cell"],reference_success=reference(case),paths=paths,
                         executed=executed,success={a:executed[k]["success"] for a,k in paths.items()}))
    return rows,manifest


def summarize(rows,profile):
    if len(rows) != SPEC["n_cases"] or len({r["id"] for r in rows}) != len(rows):
        raise ValueError("expected the full fixed panel")
    joint = Counter(tuple(r["success"][a] for a in ARMS) for r in rows)
    correct = {a:sum(r["success"][a] for r in rows) for a in ARMS}
    def costs(phases):
        return {**{k:sum(p[k] for p in phases) for k in ("model_calls","searches","opens")},
                **account([p["usage"] for p in phases])}
    eligible = [r for r in rows if not r["executed"]["first"]["hits"]]
    wins = {"reflection":joint[True,False],"repair":joint[False,True]}
    model_steps = {}
    for arm in ARMS:
        branches = [r["executed"][r["paths"][arm]] for r in eligible]
        model_steps[arm] = {key:sum(bool(p[key]) for p in branches)
                            for key in ("query","target_returned","target_opened","success")}
    return dict(profile=profile,cases=len(rows),miss_recovery_steps=model_steps,reference_correct=sum(r["reference_success"] for r in rows),
                first_correct=sum(r["executed"]["first"]["success"] for r in rows),first_misses=len(eligible),
                correct=correct,correct_on_first_misses={a:sum(r["success"][a] for r in eligible) for a in ARMS},
                wins=wins,both=joint[True,True],neither=joint[False,False],
                per_case_oracle=len(rows)-joint[False,False],headroom_over_best_fixed=min(wins.values()),
                cell_correct={cell:{a:sum(r["success"][a] for r in rows if r["cell"]==cell) for a in ARMS}
                              for cell in sorted({r["cell"] for r in rows})},
                physical_cost=costs([p for r in rows for p in r["executed"].values()]),
                standalone_cost={a:costs([p for r in rows for k,p in r["executed"].items()
                                          if k in ("first",r["paths"][a])]) for a in ARMS},
                invalid_format_by_phase={a:sum(r["executed"][a]["invalid_format"] for r in rows if a in r["executed"])
                                         for a in ("first",*ARMS)},provider_usd=0,
                selector_gate=("pending instruction-model pilot" if profile!="instruction" else
                               "proceed on fresh tasks" if min(wins.values())>=2 else "stop at fixed recipes"))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument("--gguf",type=Path,help="Pinned SmolLM2-1.7B-Instruct Q4_K_M")
    source.add_argument("--story-assets",type=Path,help="Pass 4 weights and tokenizer for the constrained diagnostic")
    p.add_argument("--out",required=True,type=Path)
    p.add_argument("--threads",type=int,default=2)
    args = p.parse_args()
    if args.threads < 1:
        p.error("threads must be positive")
    backend = InstructionModel(args.gguf,args.threads) if args.gguf else ConstrainedModel(args.story_assets)
    resumed = (args.out/"manifest.json").exists()
    wall, cpu = time.perf_counter(), time.process_time()
    data,manifest = collect(backend,args.out)
    report = summarize(data,manifest["model"]["profile"])
    timing = args.out/"execution.json"
    if not timing.exists():
        store_json(timing,dict(started_with_existing_manifest=resumed,
            scope="collection and analysis after model loading, before writing consolidated outputs",
            wall_seconds=time.perf_counter()-wall, cpu_seconds=time.process_time()-cpu),exclusive=True)
    store_json(args.out/"cases.json",data)
    store_json(args.out/"summary.json",report)
    print(json.dumps(report,indent=2))
