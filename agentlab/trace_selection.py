"""Select one retry recipe per fold using equal calibration and probe exposures."""
import argparse
import json
import math
import random
from pathlib import Path
from statistics import mean

from .trace_archive import digest

ARMS = ("outcome", "matched", "shuffled")


def observed(row):
    return {k: row[k] for k in ("id", "question", "first", "trace")}


def design(rows, arm, seed):
    rows = sorted(rows, key=lambda r: r["id"])
    traces = [r["trace"] for r in rows]
    if arm == "shuffled":
        rng = random.Random(seed)
        for status in (0, 1):
            indices = [i for i, r in enumerate(rows) if r["first"] == status]
            vectors = [traces[i] for i in indices]
            rng.shuffle(vectors)
            for i, vec in zip(indices, vectors):
                traces[i] = vec
    return [[r["first"], *r["question"], *(traces[i] if arm != "outcome" else [])]
            for i, r in enumerate(rows)]


def solve(matrix, rhs):
    # The ridge penalty makes this Gram matrix positive definite.
    a = [row + [y] for row, y in zip(matrix, rhs)]
    for j in range(len(a)):
        pivot = max(range(j, len(a)), key=lambda i: abs(a[i][j]))
        a[j], a[pivot] = a[pivot], a[j]
        d = a[j][j]
        a[j] = [v / d for v in a[j]]
        for i, row in enumerate(a):
            if i != j:
                f = row[j]
                a[i] = [v - f * w for v, w in zip(row, a[j])]
    return [row[-1] for row in a]


def choose(train, probes, arm, fold):
    if arm not in ARMS:
        raise ValueError("unknown feedback arm")
    train = sorted(train, key=lambda r: r["id"])
    x = design(train, arm, 7700 + 10 * fold)
    q = design(probes, arm, 7701 + 10 * fold)
    y = [r["reflection"] - r["plain"] for r in train]
    avg = mean(y)
    cols = list(zip(*x))
    centers = [mean(col) for col in cols]
    scales = [math.sqrt(mean((v-c)**2 for v in col)) or 1 for col, c in zip(cols, centers)]
    z = [[(v-c)/s for v, c, s in zip(row, centers, scales)] for row in x]
    zcols = list(zip(*z))
    gram = [[sum(a*b for a, b in zip(za, zb)) + 10*(i == j)
             for j, zb in enumerate(zcols)] for i, za in enumerate(zcols)]
    weights = solve(gram, [sum(v*(t-avg) for v, t in zip(col, y)) for col in zcols])
    delta = avg + mean(sum(b*(v-c)/s for b, v, c, s in zip(weights, row, centers, scales)) for row in q)
    return ("reflection" if delta > 0 else "plain"), delta


def fold_interval(fold_deltas):
    rng = random.Random(2401)
    means = sorted(mean(rng.choices(fold_deltas, k=5)) for _ in range(10000))
    return [means[249], means[9749]]


def analyze(rows):
    if len(rows) != 100 or len({r["id"] for r in rows}) != 100:
        raise ValueError("expected 100 unique cases")
    for r in rows:
        if any(r[k] not in (0, 1) for k in ("first", "plain", "reflection")):
            raise ValueError("expected binary outcomes")
        if len(r["question"]) != 4 or len(r["trace"]) != 7:
            raise ValueError("incorrect feature dimension")
    ordered = sorted(rows, key=lambda r: digest("ditto-v1:" + r["id"]))
    folds = [ordered[i:i+20] for i in range(0, 100, 20)]
    receipts, scores = [], {}
    for k, test in enumerate(folds):
        p = (k+1)%5
        train = [r for i, rows_ in enumerate(folds) if i not in (k, p) for r in rows_]
        probes = [observed(r) for r in folds[p]]
        decisions = {arm: choose(train, probes, arm, k) for arm in ARMS}
        empirical = "reflection" if sum(r["reflection"]-r["plain"] for r in train) > 0 else "plain"
        recipes = {a: d[0] for a, d in decisions.items()}
        recipes.update(empirical=empirical, fixed_plain="plain", fixed_reflection="reflection")
        # Evaluation can read test labels only after all implementable choices are fixed.
        oracle = "reflection" if sum(r["reflection"]-r["plain"] for r in test) > 0 else "plain"
        recipes["fold_oracle"] = oracle
        fold_correct = {}
        for arm, recipe in recipes.items():
            values = [r[recipe] for r in test]
            scores.setdefault(arm, []).extend(values)
            fold_correct[arm] = sum(values)
        receipts.append(dict(fold=k, test_ids=[r["id"] for r in test], probe_ids=[r["id"] for r in probes],
                             recipes=recipes, predicted_advantage={a: v[1] for a, v in decisions.items()},
                             correct=fold_correct))
    comparisons = {}
    for other in ("outcome", "shuffled"):
        differences = [a-b for a, b in zip(scores["matched"],scores[other])]
        by_fold = [mean(differences[i:i+20]) for i in range(0,100,20)]
        comparisons["matched_minus_"+other] = dict(gain=mean(differences), wins=differences.count(1),
                losses=differences.count(-1), ties=differences.count(0),
                descriptive_fold_interval=fold_interval(by_fold))
    return dict(cases=len(rows), correct={a: sum(v) for a, v in scores.items()},
                paired=comparisons, folds=receipts)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cases", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    panel = [json.loads(line) for line in args.cases.read_text().splitlines()]
    result = analyze(panel)
    missing = [r for r in panel if not r.get("reflection_status_present", True)]
    if len(missing) == 1:
        changed = [dict(r, reflection=1) if r["id"] == missing[0]["id"] else r for r in panel]
        result["sensitivity_missing_as_success"] = analyze(changed)["correct"]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, sort_keys=True)+"\n")
