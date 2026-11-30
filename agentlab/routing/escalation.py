"""Calibrate and evaluate selective second opinions against disjoint CLINC150 splits."""
import argparse
import hashlib
import itertools
import json
import math
import platform
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import sklearn

from ..api import canonical, seed_for
from ..cli import destination, write_json
from ..story_model import StoryReader
from .baselines import fit_classifier
from .escalation_data import PROTOCOL, ROOT, SOURCE, read_part
from .recovery import LexicalIndex, ascii_text, card_score

SPEC = json.loads(PROTOCOL.read_text())
READER_SPEC = json.loads((ROOT / "protocols/support-shortlist-recovery.json").read_text())
CLASSIFIER_FIRST, KEYWORD_FIRST = SPEC["cascades"]


def sha(obj):
    return hashlib.sha256(canonical(obj)).hexdigest()


def pick_gate(rows):
    """Never split a score tie. The zero-call policy is always feasible."""
    limit = math.floor(len(rows) * SPEC["validation_call_fraction"])
    best = {"threshold": None, "calls": 0, "net": 0}
    quarter = best
    used = net = 0
    for margin, tied in itertools.groupby(sorted(rows, key=lambda r: r["margin"]), key=lambda r: r["margin"]):
        group = list(tied)
        if used + len(group) > limit:
            break
        used += len(group)
        net += sum(int(r["second"] == r["gold"]) - int(r["first"] == r["gold"]) for r in group)
        quarter = {"threshold": margin, "calls": used, "net": net}
        if net > best["net"]:
            best = quarter
    return {"adaptive": best, "quarter": quarter, "validation_cases": len(rows)}


def escalates(margin, rule):
    return rule["threshold"] is not None and margin <= rule["threshold"]


def audit_selected(uid, domain, cascade):
    return seed_for(SPEC["seed"], "audit", uid, domain, cascade) < int(SPEC["audit_rate"] * 2**64)


def record_call(ledger, stage, method, fn):
    start, cpu = time.perf_counter(), time.process_time()
    answer, passes, positions = fn()
    ledger[stage].update(calls=1, **{method: 1}, forward_passes=passes, token_positions=positions,
                         wall_s=time.perf_counter()-start, cpu_s=time.process_time()-cpu)
    return answer


class DomainRouter:
    def __init__(self, data, model):
        training = defaultdict(list)
        for row in data:
            training[row["label"]].append(row["text"])
        self.classifier = fit_classifier(training)
        self.index = LexicalIndex(training)
        self.model = model
        self.conditions = {}
        for label, texts in training.items():
            first, second = sorted(texts, key=lambda t: seed_for(SPEC["seed"], label, t))[:2]
            text = READER_SPEC["context_template"].format(title=label.replace("_", " "), first=first, second=second)
            self.conditions[label] = model.tokenizer.encode(ascii_text(text))[:READER_SPEC["max_condition_tokens"]]

    def first(self, cascade, text):
        if cascade == CLASSIFIER_FIRST:
            scores = dict(zip(self.classifier.classes_, self.classifier.decision_function([text])[0]))
        else:
            scores = self.index.scores(text)
        a, b = sorted(scores, key=lambda name: (-scores[name], name))[:2]
        margin = float(scores[a] - scores[b])
        if cascade == KEYWORD_FIRST:
            magnitude = scores[a] + scores[b]
            margin = margin / magnitude if magnitude else 0.0
        return (str(a), str(b), margin), 0, 0

    def second(self, cascade, text, first, runner_up):
        if cascade == KEYWORD_FIRST:
            return str(self.classifier.predict([text])[0]), 0, 0
        query = self.model.tokenizer.encode(ascii_text(text))[1:][:READER_SPEC["max_question_tokens"]]
        scores, positions = {}, 0
        for label in (first, runner_up):
            scores[label], count = card_score(self.model, self.conditions[label], query)
            positions += count
        return min(scores, key=lambda name: (-scores[name], name)), 2, positions


def setup(assets):
    model_spec = json.loads((ROOT / "protocols/story-evidence.json").read_text())
    weights = {name: hashlib.sha256((assets / name).read_bytes()).hexdigest() for name in model_spec["artifacts"]}
    if weights != {k: v["sha256"] for k,v in model_spec["artifacts"].items()}:
        raise ValueError("wrong local checkpoint or tokenizer")
    train = read_part(SOURCE, "train")
    start, cpu = time.perf_counter(), time.process_time()
    model = StoryReader(assets / "qat_int4.npz", assets / "tok512.bin")
    routers = {d: DomainRouter([row for row in train if row["domain"] == d], model) for d in SPEC["domains"]}
    implementations = [Path(__file__), Path(__file__).with_name("baselines.py"), Path(__file__).with_name("recovery.py"),
                       Path(__file__).with_name("escalation_data.py"), ROOT / "agentlab/story_model.py",
                       ROOT / "agentlab/api.py", Path(__file__).with_name("panel.py")]
    identity = {"spec_sha256": sha(SPEC), "small_reader_protocol_sha256": sha(READER_SPEC),
                "weights_sha256": weights, "training_sha256": sha(train),
                "implementation_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in implementations},
                "python": platform.python_version(), "numpy": np.__version__, "sklearn": sklearn.__version__}
    return routers, identity, {"wall_s": time.perf_counter()-start, "cpu_s": time.process_time()-cpu}


def group(domain, cascade):
    return domain + "/" + cascade


def stages(cascade):
    return ("svm", "tiny_lm") if cascade == CLASSIFIER_FIRST else ("bm25", "svm")


def calibrate(assets, out):
    routers, identity, setup_time = setup(assets)
    validation = read_part(SOURCE, "val")
    groups, ledgers = defaultdict(list), defaultdict(lambda: defaultdict(Counter))
    for case in validation:
        d, text = case["domain"], case["text"]
        for c in SPEC["cascades"]:
            key = group(d, c)
            first_method, second_method = stages(c)
            a, b, margin = record_call(ledgers[key], "calibration_first", first_method, lambda: routers[d].first(c, text))
            second = record_call(ledgers[key], "calibration_second", second_method, lambda: routers[d].second(c, text, a, b))
            groups[key].append(dict(id=case["id"], first=a, runner_up=b, second=second, margin=margin, gold=case["label"]))
    gates = {key: pick_gate(rows) for key, rows in groups.items()}
    with destination(out) as stage:
        write_json(stage / "frozen.json", {"identity": identity, "validation_sha256": sha(validation), "gates": gates})
        write_json(stage / "validation_outcomes.json", groups)
        write_json(stage / "meter.json", {"setup": setup_time, "ledgers": ledgers})


def effects(gold, direct, candidate):
    won = int(direct != gold and candidate == gold)
    lost = int(direct == gold and candidate != gold)
    return won, lost


def summarize(rows, frozen, seed):
    fixes = losses = calls = audit_n = audit_fixes = audit_losses = bypass_fixes = bypass_losses = 0
    direct_ok = always_ok = quarter_ok = quarter_calls = 0
    by_label = defaultdict(list)
    for row in rows:
        gold, first, second = row["gold"], row["first"], row["diagnostic_second"]
        won, lost = effects(gold, first, second)
        direct_ok += int(first == gold)
        always_ok += int(second == gold)
        if row["escalated"]:
            fixes += won
            losses += lost
            calls += 1
        else:
            bypass_fixes += won
            bypass_losses += lost
        if row["audited"]:
            audit_n += 1
            audit_fixes += won
            audit_losses += lost
        quarter = escalates(row["margin"], frozen["quarter"])
        quarter_calls += int(quarter)
        quarter_ok += int((second if quarter else first) == gold)
        by_label[gold].append(int(row["served"] == gold) - int(first == gold))
    n = len(rows)
    rng = np.random.default_rng(seed)
    reps = np.zeros(SPEC["bootstrap_draws"])
    for label in sorted(by_label):
        deltas = by_label[label]
        reps += rng.choice(deltas, size=(len(reps),len(deltas))).sum(axis=1)
    return {"n": n, "first_correct": direct_ok, "second_always_correct": always_ok,
            "adaptive_correct": direct_ok + fixes - losses, "adaptive_calls": calls,
            "adaptive_fixes": fixes, "adaptive_regressions": losses,
            "adaptive_delta_pp": 100*(fixes-losses)/n, "conditional_interval95_pp": np.quantile(100*reps/n,[0.025,0.975]).tolist(),
            "quarter_correct": quarter_ok, "quarter_calls": quarter_calls,
            "random_expected_correct": direct_ok + (calls/n)*(always_ok-direct_ok),
            "audited": audit_n, "audit_fixes": audit_fixes, "audit_regressions": audit_losses,
            "all_bypassed": n-calls, "all_bypassed_fixes": bypass_fixes, "all_bypassed_regressions": bypass_losses}


def evaluate(assets, calibration, out):
    frozen = json.loads((calibration / "frozen.json").read_text())
    routers, identity, setup_time = setup(assets)
    source_manifest = json.loads((SOURCE / "manifest.json").read_text())
    if identity != frozen["identity"] or frozen["validation_sha256"] != source_manifest["parts_sha256"]["val"]:
        raise ValueError("calibration and evaluation inputs differ")
    queries = read_part(SOURCE, "test")
    ledgers = defaultdict(lambda: defaultdict(Counter))
    with destination(out) as stage:
        live = []
        for case in queries:
            d, text = case["domain"], case["text"]
            for c in SPEC["cascades"]:
                key = group(d, c)
                first_method, second_method = stages(c)
                a,b,margin = record_call(ledgers[key], "served_first", first_method, lambda: routers[d].first(c, text))
                gate = escalates(margin, frozen["gates"][key]["adaptive"])
                audit = not gate and audit_selected(case["id"], d, c)
                second = None
                if gate or audit:
                    stage_name = "served_second" if gate else "audit_second"
                    second = record_call(ledgers[key], stage_name, second_method, lambda: routers[d].second(c, text, a, b))
                live.append(dict(id=case["id"], domain=d, cascade=c, first=a, runner_up=b, margin=margin, escalated=gate,
                                 audited=audit, observed_second=second, served=second if gate else a))
        write_json(stage / "served.json", live)
        sealed = sha(live)
        texts = {r["id"]: r["text"] for r in queries}
        labels = read_part(SOURCE, "test_labels")
        observations = defaultdict(list)
        for row in live:
            c, d, uid = row["cascade"], row["domain"], row["id"]
            key = group(d, c)
            second = record_call(ledgers[key], "postfreeze_second", stages(c)[1],
                                 lambda: routers[d].second(c, texts[uid], row["first"], row["runner_up"]))
            if row["observed_second"] is not None and row["observed_second"] != second:
                raise ValueError("deterministic model output changed during full diagnostic")
            observations[key].append(dict(**row, diagnostic_second=second, gold=labels[uid]))
        summary = {key: summarize(rows, frozen["gates"][key], seed_for(SPEC["seed"],key)) for key, rows in observations.items()}
        write_json(stage / "scored.json", observations)
        write_json(stage / "summary.json", summary)
        write_json(stage / "receipt.json", {"setup": setup_time, "ledgers": ledgers, "served_sha256": sealed,
                   "frozen_sha256": sha(frozen), "test_queries_sha256": sha(queries), "test_labels_sha256": sha(labels),
                   "model_weights": identity["weights_sha256"], "external_inference_usd": 0, "local_infrastructure_usd": None,
                   "instruction_model_calls": 0})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="phase", required=True)
    for command in ("calibrate", "evaluate"):
        sub = subs.add_parser(command)
        sub.add_argument("--assets", type=Path, required=True)
        sub.add_argument("--out", type=Path, required=True)
        if command == "evaluate":
            sub.add_argument("--calibration", type=Path, required=True)
    args = parser.parse_args()
    if args.phase == "calibrate":
        calibrate(args.assets, args.out)
    else:
        evaluate(args.assets, args.calibration, args.out)
