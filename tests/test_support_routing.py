import json
import tempfile
import unittest
from collections import Counter
from pathlib import Path

from agentlab.routing.panel import ROOT, bm25, fingerprint, make_panel, normalized
from agentlab.routing.study import LocalGGUF, episode, run, shortlist


class Fixture:
    """Tests only. Never used to produce research scores."""
    identity = {"engine": "test-fixture"}

    def __init__(self):
        self.calls = []
        self.fail_at = None

    def chat(self, messages, options):
        data = json.loads(messages[1]["content"])
        self.calls.append(data)
        if len(self.calls) == self.fail_at:
            raise RuntimeError("fixture interruption")
        if "catalog" in data:
            text = "D01 D02"
        else:
            text = data["cards"][0]["code"] if data["cards"] else "UNKNOWN"
        return text, {"prompt_tokens": 15, "completion_tokens": 2}


class RoutingTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.spec, cls.fit, cls.examples, cls.panel = make_panel()

    def test_source_separation_and_stored_panels(self):
        _, _, _, remainder = make_panel(remaining=True)
        train = {normalized(t) for group in self.fit.values() for t in group}
        selected = {normalized(c["question"]) for c in self.panel}
        other = {normalized(c["question"]) for c in remainder}
        self.assertEqual(len(selected), 96)
        self.assertEqual(len(other), len(remainder))
        self.assertFalse(train & (selected | other))
        self.assertFalse(selected & other)
        for study, cases in (("baselines", self.panel), ("remainder", remainder)):
            directory = ROOT / "results/pass5" / study
            summary = json.loads((directory / "summary.json").read_text())
            rows = json.loads((directory / "predictions.json").read_text())
            self.assertEqual(summary["panel_sha256"], fingerprint(cases))
            self.assertEqual(len(cases), len(rows))
            counts = Counter()
            for case, row in zip(cases, rows):
                self.assertEqual(case["id"], row["id"])
                self.assertEqual(row["bm25_top2"], bm25(case)[:2])
                self.assertEqual(row["scores"]["supervised_all_training"], row["all_training_prediction"] == case["category"])
                self.assertEqual(row["scores"]["bm25_top2_coverage"], case["gold_id"] in row["bm25_top2"])
                counts.update(row["scores"])
            self.assertEqual(dict(counts), summary["counts"])

    def test_shortlist_and_hidden_labels(self):
        case = self.panel[0]
        self.assertEqual(shortlist("D13 D07 D07 D02 D05", case["cards"], 2), ["D07", "D02"])
        fixture = Fixture()
        with tempfile.TemporaryDirectory() as tmp:
            row = episode(case, "model_chosen", self.spec, fixture, Path(tmp))
        catalog, answer = fixture.calls
        self.assertEqual(len(catalog["catalog"]), 12)
        self.assertTrue(all(set(card) == {"id", "title", "examples"} for card in catalog["catalog"]))
        self.assertEqual(set(answer), {"question", "cards"})
        self.assertEqual([c["id"] for c in answer["cards"]], ["D01", "D02"])
        self.assertEqual(row["model_calls"], 2)

    def test_invalid_choice_cannot_guess_hidden_code(self):
        case = self.panel[0]
        class Guesser(Fixture):
            def chat(self, messages, options):
                data = json.loads(messages[1]["content"])
                text = "no match" if "catalog" in data else case["gold_code"]
                return text, {"prompt_tokens": 10, "completion_tokens": 3}
        with tempfile.TemporaryDirectory() as tmp:
            row = episode(case, "model_chosen", self.spec, Guesser(), Path(tmp))
        self.assertEqual(row["evidence"], [])
        self.assertFalse(row["correct"])
        self.assertFalse(row["format_valid"])

    def test_checkpoint_reuse_and_cost(self):
        panel = self.panel[:2]
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            backend = Fixture()
            backend.fail_at = 4
            with self.assertRaises(RuntimeError):
                run(backend, out, self.spec, panel)
            backend.fail_at = None
            summary = run(backend, out, self.spec, panel)
            self.assertEqual(len(backend.calls), 9)  # eight successful calls and one injected failure
            self.assertEqual(summary["totals"]["model_chosen"]["prompt_tokens"], 60)
            self.assertEqual(summary["totals"]["all_records"]["model_calls"], 2)
            self.assertEqual(summary, run(backend, out, self.spec, panel))
            self.assertEqual(len(backend.calls), 9)
            with self.assertRaises(ValueError):
                run(backend, out, self.spec, panel[:1])

    def test_wrong_weights_rejected_before_loading_optional_runtime(self):
        with tempfile.TemporaryDirectory() as tmp:
            f = Path(tmp) / "weights.gguf"
            f.write_bytes(b"wrong")
            with self.assertRaisesRegex(ValueError, "pinned"):
                LocalGGUF(f, 2)
