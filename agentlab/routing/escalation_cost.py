"""Time the actual keyword cascade beside the classifier alone, including recalibration."""
import argparse
import json
import statistics
import time
from collections import defaultdict
from pathlib import Path

from ..cli import destination, write_json
from .baselines import fit_classifier
from .escalation import KEYWORD_FIRST, SPEC, audit_selected, escalates, group, pick_gate, sha
from .escalation_data import SOURCE, read_part
from .recovery import LexicalIndex


def lookup(index, text):
    scores = index.scores(text)
    a, b = sorted(scores, key=lambda label: (-scores[label], label))[:2]
    denominator = scores[a] + scores[b]
    return a, (scores[a] - scores[b]) / denominator if denominator else 0.0


def benchmark(arm, train, validation, test, rules):
    start = time.perf_counter()
    models = {d: fit_classifier(records) for d, records in train.items()}
    indices = {d: LexicalIndex(records) for d, records in train.items()} if arm == "gated" else {}
    build_s = time.perf_counter() - start
    calibration_s = 0.0
    if arm == "gated":
        start = time.perf_counter()
        rows = defaultdict(list)
        for case in validation:
            d, text = case["domain"], case["text"]
            first, margin = lookup(indices[d], text)
            second = str(models[d].predict([text])[0])
            rows[d].append(dict(first=first, second=second, margin=margin, gold=case["label"]))
        local_rules = {d: pick_gate(v)["adaptive"] for d,v in rows.items()}
        if local_rules != rules:
            raise ValueError("standalone timing run produced a different validation rule")
        calibration_s = time.perf_counter() - start
    start = time.perf_counter()
    answers, skipped = {}, []
    calls = 0
    for case in test:
        d, uid, text = case["domain"], case["id"], case["text"]
        if arm == "gated":
            first, margin = lookup(indices[d], text)
            if not escalates(margin, rules[d]):
                answers[uid] = first
                skipped.append(case)
                continue
        answers[uid] = str(models[d].predict([text])[0])
        calls += 1
    serve_s = time.perf_counter() - start
    audit_s, audits = 0.0, 0
    if arm == "gated":
        start = time.perf_counter()
        for case in skipped:
            if audit_selected(case["id"], case["domain"], KEYWORD_FIRST):
                models[case["domain"]].predict([case["text"]])
                audits += 1
        audit_s = time.perf_counter() - start
    return {"fit_s": build_s, "calibration_s": calibration_s, "serve_s": serve_s, "audit_s": audit_s,
            "total_s": build_s+calibration_s+serve_s+audit_s, "served_calls": calls, "audits": audits,
            "answers_sha256": sha(answers)}


def run(calibration, evaluation, out, repeats=6):
    if repeats < 2 or repeats % 2:
        raise ValueError("choose an even repeat count of at least two for balanced run order")
    frozen = json.loads((calibration / "frozen.json").read_text())
    records = json.loads((evaluation / "scored.json").read_text())
    rules = {d: frozen["gates"][group(d, KEYWORD_FIRST)]["adaptive"] for d in SPEC["domains"]}
    expected = {arm: {} for arm in ("direct", "gated")}
    for d in SPEC["domains"]:
        for row in records[group(d, KEYWORD_FIRST)]:
            expected["direct"][row["id"]] = row["diagnostic_second"]
            expected["gated"][row["id"]] = row["served"]
    train = defaultdict(lambda: defaultdict(list))
    for row in read_part(SOURCE, "train"):
        train[row["domain"]][row["label"]].append(row["text"])
    val, test = read_part(SOURCE, "val"), read_part(SOURCE, "test")
    times = []
    for repeat in range(repeats):
        order = ("direct","gated") if repeat % 2 == 0 else ("gated","direct")
        pair = {}
        for arm in order:
            report = benchmark(arm, train, val, test, rules)
            if report["answers_sha256"] != sha(expected[arm]):
                raise ValueError("standalone answers differ from the measured experiment")
            pair[arm] = report
        times.append(pair)
    measures = ["fit_s", "calibration_s", "serve_s", "audit_s", "total_s"]
    medians = {arm: {m: statistics.median(p[arm][m] for p in times) for m in measures} for arm in expected}
    with destination(out) as stage:
        write_json(stage / "comparison.json", {"n": len(test), "repeats": repeats, "unit": "wall seconds",
                   "median": medians, "paired_total_s_difference_gated_minus_direct":
                   statistics.median(p["gated"]["total_s"]-p["direct"]["total_s"] for p in times), "runs": times})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("calibration", "evaluation", "out"):
        parser.add_argument("--" + arg, type=Path, required=True)
    run(**vars(parser.parse_args()))
