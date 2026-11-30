import hashlib
import json
import unittest
from collections import Counter
from pathlib import Path

from agentlab.story_probe import PROTOCOL, compare, panel, prompt_for

STUDY = Path(__file__).resolve().parents[1] / "results" / "pass4" / "story"


class StoryEvidenceTest(unittest.TestCase):
    def setUp(self):
        self.spec = json.loads(PROTOCOL.read_text())
        self.cases = list(panel(self.spec))

    def test_factorial_panel_and_keyed_baseline(self):
        self.assertEqual(self.cases, json.loads((STUDY / "cases.json").read_text()))
        self.assertEqual(len({(c["world"], c["target"]) for c in self.cases}), 96)
        for name in self.spec["names"]:
            gold = Counter(c["records"][name] for c in self.cases if c["target"] == name)
            self.assertEqual(gold, dict.fromkeys(self.spec["colors"], 6))
        for c in self.cases:
            _, right = prompt_for(self.spec, c, "keyed_lookup")
            _, wrong = prompt_for(self.spec, c, "wrong_lookup")
            self.assertEqual(right, [c["target"]])
            self.assertNotEqual(c["records"][wrong[0]], c["records"][right[0]])

    def test_receipt_and_summaries_reconstruct_from_predictions(self):
        path = STUDY / "predictions.jsonl"
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        receipt = json.loads((STUDY / "receipt.json").read_text())
        summary = json.loads((STUDY / "summary.json").read_text())
        self.assertEqual(receipt["prediction_sha256"], hashlib.sha256(path.read_bytes()).hexdigest())
        self.assertEqual(receipt["protocol_sha256"], hashlib.sha256(PROTOCOL.read_bytes()).hexdigest())
        cases = {(c["world"], c["target"]): c for c in self.cases}
        self.assertEqual(len({(r["world"], r["target"], r["arm"]) for r in rows}), 384)
        for row in rows:
            case = cases[row["world"], row["target"]]
            self.assertEqual(prompt_for(self.spec, case, row["arm"]), (row["prompt"], row["keys_read"]))
            self.assertEqual(row["gold"], case["records"][row["target"]])
            winner = max(self.spec["colors"], key=row["answer_logp"].__getitem__)
            self.assertEqual(row["prediction"], winner)
            self.assertEqual(row["correct"], winner == row["gold"])
        for key in ("primary", "control"):
            self.assertEqual(summary[key], compare(rows, *self.spec[key]))
        for arm, counts in summary["arms"].items():
            answers = [r for r in rows if r["arm"] == arm]
            self.assertEqual(counts["correct"], sum(r["correct"] for r in answers))
            self.assertEqual(counts["token_positions"], sum(r["positions"] for r in answers))
        self.assertEqual(receipt["forward_passes"], len(rows) * len(self.spec["colors"]))
