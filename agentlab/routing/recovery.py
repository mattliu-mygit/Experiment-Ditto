"""Matched-supervision retrieval and measured cold causal-LM card scoring."""
import argparse
import hashlib
import json
import math
import platform
import time
import unicodedata
from collections import Counter
from pathlib import Path

import numpy as np

from ..api import seed_for
from ..cli import destination, write_json
from ..story_model import StoryReader, logsumexp
from .baselines import fit_classifier
from .panel import ROOT, fingerprint, make_panel, words
from .study import comparison

PROTOCOL = ROOT / "protocols" / "support-shortlist-recovery.json"


class LexicalIndex:
    def __init__(self, training):
        self.counts = {label: Counter(words(" ".join([label.replace("_", " "), *texts])))
                       for label, texts in training.items()}
        n = len(self.counts)
        length = {label: sum(c.values()) for label, c in self.counts.items()}
        mean_length = sum(length.values()) / n
        self.penalty = {label: 1.2 * (0.25 + 0.75 * size / mean_length) for label, size in length.items()}
        frequencies = Counter(token for counts in self.counts.values() for token in counts)
        self.idf = {word: math.log1p((n - df + 0.5) / (df + 0.5)) for word, df in frequencies.items()}

    def scores(self, question):
        query = sorted(set(words(question)) & self.idf.keys())
        return {label: sum(self.idf[w] * 2.2 * counts[w] / (counts[w] + self.penalty[label])
                           for w in query) for label, counts in self.counts.items()}


def ascii_text(text):
    return "".join(c if c.isascii() else " " for c in unicodedata.normalize("NFKD", text)
                   if not unicodedata.combining(c))


def card_score(reader, condition, query):
    tokens = condition + query[:-1]
    logits = reader.logits(tokens)[len(condition) - 1:].astype(np.float64)
    score = (logits[np.arange(len(query)), query] - logsumexp(logits)).sum()
    if not np.isfinite(score):
        raise ValueError("nonfinite queue score")
    return float(score), len(tokens)


def choose(cards, scores, k):
    return sorted(cards, key=lambda c: -scores[c["title"].replace(" ", "_")])[:k]


def compare_coverage(rows, left, right, spec):
    records = [{"id": row["id"], "category": row["category"], "arm": arm,
                "correct": row["policies"][arm]["covered"]} for row in rows for arm in (left, right)]
    return comparison(records, left, right, spec["seed"], spec["bootstrap_draws"])


def summarize(rows, spec):
    metrics = {}
    for arm in spec["reader_arms"]:
        entries = [r["policies"][arm] for r in rows]
        fields = ["covered", "reader_correct", "passes", "positions", "selector_wall_s", "reader_wall_s"]
        if arm != "all_records":
            fields.append("first_correct")
        metrics[arm] = {key: sum(e[key] for e in entries) for key in fields}
    return {"n": len(rows), "policies": metrics,
            "matched_coverage": compare_coverage(rows, *spec["primary_coverage"], spec),
            "original_coverage": compare_coverage(rows, *spec["original_comparison"], spec),
            "few_example_coverage": compare_coverage(rows, "svm_two", "bm25_two", spec),
            "lm_top_two_coverage": sum(r["lm_top_two_covered"] for r in rows),
            "query_truncated": sum(r["query_truncated"] for r in rows)}


def run(assets, out, *, transfer=False):
    import sklearn
    spec = json.loads(PROTOCOL.read_text())
    pretrained = json.loads((ROOT / "protocols/story-evidence.json").read_text())
    hashes = {name: hashlib.sha256((assets / name).read_bytes()).hexdigest() for name in pretrained["artifacts"]}
    if any(hashes[name] != artifact["sha256"] for name, artifact in pretrained["artifacts"].items()):
        raise ValueError("incorrect checkpoint or tokenizer")
    model = StoryReader(assets / "qat_int4.npz", assets / "tok512.bin")
    transfer_protocol = ROOT / "protocols/support-shortlist-transfer.json"
    categories = json.loads(transfer_protocol.read_text())["categories"] if transfer else None
    _, training, examples, main = make_panel(categories=categories)
    if transfer:
        panels = {"transfer": main}
    else:
        _, _, _, remaining = make_panel(remaining=True)
        panels = {"primary": main, "remainder": remaining}
    condition_tokens = {}
    trunc_conditions = []
    for c in main[0]["cards"]:
        condition = spec["context_template"].format(title=c["title"], first=c["examples"][0], second=c["examples"][1])
        ids = model.tokenizer.encode(ascii_text(condition))
        if len(ids) > spec["max_condition_tokens"]:
            trunc_conditions.append(c["title"])
        condition_tokens[c["title"]] = ids[:spec["max_condition_tokens"]]
    selectors, build = {}, {}
    for arm in spec["selectors"]:
        start = time.perf_counter()
        data = examples if arm.endswith("_two") else training
        selectors[arm] = LexicalIndex(data) if arm.startswith("bm25_") else fit_classifier(data)
        build[arm] = time.perf_counter() - start
    with destination(out) as stage:
        start_wall, start_cpu = time.perf_counter(), time.process_time()
        results = {}
        for split, cases in panels.items():
            rows = []
            with (stage / (split + ".jsonl")).open("w") as log:
                for case in cases:
                    query = model.tokenizer.encode(ascii_text(case["question"]))[1:]
                    row = {"id": case["id"], "category": case["category"], "gold_id": case["gold_id"],
                           "query_truncated": len(query) > spec["max_question_tokens"], "policies": {}}
                    query = query[:spec["max_question_tokens"]]
                    if not query:
                        raise ValueError("empty customer question")
                    full_scores = {}
                    arms = sorted(spec["reader_arms"], key=lambda arm: seed_for(spec["seed"], case["id"], arm))
                    for arm in arms:
                        cards = case["cards"]
                        entry = {"selector_wall_s": 0.0}
                        if arm != "all_records":
                            start = time.perf_counter()
                            selector = selectors[arm]
                            if isinstance(selector, LexicalIndex):
                                scores = selector.scores(case["question"])
                            else:
                                values = selector.decision_function([case["question"]])[0]
                                scores = dict(zip(selector.classes_, values))
                            cards = choose(cards, scores, spec["k"])
                            entry["selector_wall_s"] = time.perf_counter() - start
                            entry["first_correct"] = cards[0]["id"] == case["gold_id"]
                        start = time.perf_counter()
                        likelihoods = {}
                        positions = 0
                        for card in cards:
                            value, count = card_score(model, condition_tokens[card["title"]], query)
                            likelihoods[card["id"]] = value
                            positions += count
                        ranking = sorted(cards, key=lambda c: (-likelihoods[c["id"]], c["id"]))
                        answer = ranking[0]
                        entry.update(reader_wall_s=time.perf_counter() - start,
                                     evidence=[c["id"] for c in cards], covered=case["gold_id"] in likelihoods,
                                     reader_correct=answer["code"] == case["gold_code"], answer=answer["code"],
                                     passes=len(cards), positions=positions)
                        if arm == "all_records":
                            full_scores = likelihoods
                            row["lm_top_two_covered"] = case["gold_id"] in [c["id"] for c in ranking[:2]]
                        row["policies"][arm] = entry
                    row["all_card_logp"] = full_scores
                    log.write(json.dumps(row, sort_keys=True, allow_nan=False) + "\n")
                    rows.append(row)
            results[split] = summarize(rows, spec)
        write_json(stage / "summary.json", results)
        write_json(stage / "receipt.json", {"python": platform.python_version(), "sklearn": sklearn.__version__,
                   "numpy": np.__version__, "checkpoint_hashes": hashes, "spec_sha256": hashlib.sha256(PROTOCOL.read_bytes()).hexdigest(),
                   "code_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                   "panel_sha256": {k: fingerprint(v) for k,v in panels.items()}, "truncated_card_titles": trunc_conditions,
                   "transfer_protocol_sha256": hashlib.sha256(transfer_protocol.read_bytes()).hexdigest() if transfer else None,
                   "training_rows": sum(map(len, training.values())),
                   "card_examples": sum(map(len, examples.values())), "build_wall_s": build, "wall_s_evaluation_and_summary": time.perf_counter()-start_wall,
                   "cpu_s_evaluation_and_summary": time.process_time()-start_cpu, "paid_inference_usd": 0,
                   "local_infrastructure_usd": None, "instruction_model_calls": 0,
                   "tiny_lm_forward_passes": sum(arm["passes"] for p in results.values() for arm in p["policies"].values())})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--transfer", action="store_true", help="evaluate the 12 additional queue types")
    args = parser.parse_args()
    run(args.assets, args.out, transfer=args.transfer)
