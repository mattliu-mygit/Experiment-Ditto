"""Create independent per-case codebooks from the released BANKING77 splits."""
import csv
import gzip
import hashlib
import io
import json
import math
import random
import re
from collections import Counter

from pathlib import Path
from ..api import canonical, seed_for

ROOT = Path(__file__).resolve().parents[2]
PROTOCOL = ROOT / "protocols" / "support-routing.json"
SOURCE = ROOT / "results" / "pass5" / "source"


def fingerprint(obj):
    return hashlib.sha256(canonical(obj)).hexdigest()


def words(text):
    return re.findall(r"[a-z0-9]+", text.casefold())


def normalized(text):
    return " ".join(words(text))


def read_split(split, spec):
    raw = gzip.decompress((SOURCE / (split + ".csv.gz")).read_bytes())
    if hashlib.sha256(raw).hexdigest() != spec["sha256"][split]:
        raise ValueError(f"source digest mismatch: {split}")
    return list(csv.DictReader(io.StringIO(raw.decode("utf-8"))))


def make_panel(*, remaining=False, categories=None):
    spec = json.loads(PROTOCOL.read_text())
    if categories is not None:
        spec = {**spec, "categories": list(categories)}
    train, test = (read_split(s, spec) for s in ("train", "test"))
    train_texts = {normalized(row["text"]) for row in train}
    used, fit, examples, selected = set(), {}, {}, []
    for name in spec["categories"]:
        unique = {}
        for row in train:
            if row["category"] == name:
                unique.setdefault(normalized(row["text"]), row["text"])
        texts = sorted(unique.values(), key=lambda t: seed_for(spec["seed"], "card", name, t))
        fit[name] = texts
        examples[name] = texts[:spec["examples_per_card"]]
        matches = [(i, row["text"]) for i, row in enumerate(test) if row["category"] == name]
        matches.sort(key=lambda item: seed_for(spec["seed"], "panel", name, *item))
        n = 0
        for index, question in matches:
            key = normalized(question)
            if key in train_texts or key in used:
                continue
            used.add(key)
            selected.append((index, name, question))
            n += 1
            if n == spec["test_per_class"]:
                break
        if n != spec["test_per_class"]:
            raise ValueError(f"too few disjoint test questions for {name}")
    if remaining:
        selected = []
        for index, row in enumerate(test):
            category, question = row["category"], row["text"]
            key = normalized(question)
            if category in fit and key not in train_texts and key not in used:
                used.add(key)
                selected.append((index, category, question))
    panel = []
    for index, gold, question in selected:
        rng = random.Random(seed_for(spec["seed"], "layout", index))
        names = rng.sample(spec["categories"], len(spec["categories"]))
        codes = rng.sample(range(16 ** 6), len(names))
        cards = [{"id": f"D{slot:02}", "title": name.replace("_", " "),
                  "examples": examples[name], "code": f"Q-{code:06X}"}
                 for slot, (name, code) in enumerate(zip(names, codes), 1)]
        answer = cards[names.index(gold)]
        panel.append({"id": f"test-{index}", "category": gold, "question": question,
                      "cards": cards, "gold_id": answer["id"], "gold_code": answer["code"]})
    panel.sort(key=lambda c: seed_for(spec["seed"], "order", c["id"]))
    return spec, fit, examples, panel


def bm25(case):
    cards = case["cards"]
    query = set(words(case["question"]))
    counts = [Counter(words(" ".join([c["title"], *c["examples"]]))) for c in cards]
    lengths = [sum(c.values()) for c in counts]
    mean_length = sum(lengths) / len(lengths)
    weights = {}
    for word in query:
        freq = sum(word in c for c in counts)
        weights[word] = math.log1p((len(cards) - freq + 0.5) / (freq + 0.5))
    scores = []
    for counts_i, length in zip(counts, lengths):
        penalty = 1.2 * (0.25 + 0.75 * length / mean_length)
        scores.append(sum(weights[word] * 2.2 * counts_i[word] / (counts_i[word] + penalty)
                          for word in sorted(query)))
    return [cards[i]["id"] for i in sorted(range(len(cards)), key=lambda i: (-scores[i], i))]
