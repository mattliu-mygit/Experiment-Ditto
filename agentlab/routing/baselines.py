"""Observed local classifiers and lexical recall. Does not call a language model."""
import argparse
import platform
import time
from collections import Counter
from pathlib import Path

from ..cli import destination, write_json
from .panel import bm25, fingerprint, make_panel


def fit_classifier(training):
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.pipeline import FeatureUnion, make_pipeline
    from sklearn.svm import LinearSVC

    features = FeatureUnion([
        ("words", TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)),
        ("chars", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True)),
    ])
    model = make_pipeline(features, LinearSVC(C=1.0, dual=True, random_state=0, max_iter=3000))
    rows = [(text, label) for label, texts in training.items() for text in texts]
    model.fit([text for text, _ in rows], [label for _, label in rows])
    return model


def predictions(training, panel):
    return fit_classifier(training).predict([case["question"] for case in panel])


def run(out, *, remaining=False):
    import sklearn
    spec, fit, examples, panel = make_panel(remaining=remaining)
    start, cpu = time.perf_counter(), time.process_time()
    few, full = predictions(examples, panel), predictions(fit, panel)
    rows, totals, by_class = [], Counter(), {}
    for case, small, large in zip(panel, few, full):
        ranked = bm25(case)
        cards = {c["title"]: c for c in case["cards"]}
        def code_for(label):
            return cards[label.replace("_", " ")]["code"]
        scores = dict(bm25_top1=ranked[0] == case["gold_id"],
                      bm25_top2_coverage=case["gold_id"] in ranked[:spec["top_k"]],
                      supervised_two_examples=code_for(small) == case["gold_code"],
                      supervised_all_training=code_for(large) == case["gold_code"])
        totals.update(scores)
        by_class.setdefault(case["category"], Counter()).update(scores)
        rows.append({"id": case["id"], "category": case["category"], "bm25_top2": ranked[:2],
                     "gold_id": case["gold_id"], "two_example_prediction": str(small),
                     "all_training_prediction": str(large), "scores": scores})
    elapsed, cpu_used = time.perf_counter() - start, time.process_time() - cpu
    with destination(out) as stage:
        write_json(stage / "predictions.json", rows)
        write_json(stage / "summary.json", {"cases": len(panel), "panel_sha256": fingerprint(panel),
                   "counts": totals, "by_class": by_class, "two_example_training_size": sum(map(len, examples.values())),
                   "full_training_size": sum(map(len, fit.values())), "expected_random_top2_coverage": 2 / len(fit)})
        write_json(stage / "receipt.json", {"python": platform.python_version(), "sklearn": sklearn.__version__,
                   "wall_seconds_fit_and_predict": elapsed, "cpu_seconds_fit_and_predict": cpu_used,
                   "instruction_model_calls": 0, "external_inference_usd": 0, "local_infrastructure_usd": None})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--remaining", action="store_true", help="all other eligible released test messages in the 12 categories")
    args = parser.parse_args()
    run(args.out, remaining=args.remaining)
