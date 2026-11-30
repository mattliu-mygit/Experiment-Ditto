import json
import unittest
from collections import Counter

from agentlab.routing.panel import ROOT, fingerprint, make_panel, normalized


class ShortlistRecoveryTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.spec = json.loads((ROOT / "protocols/support-shortlist-recovery.json").read_text())
        cls.transfer = json.loads((ROOT / "protocols/support-shortlist-transfer.json").read_text())
        _, _, _, first = make_panel()
        _, _, _, second = make_panel(remaining=True)
        _, _, _, other = make_panel(categories=cls.transfer["categories"])
        cls.panels = {"primary": first, "remainder": second, "transfer": other}

    def test_transfer_support_and_disjointness(self):
        initial, other = self.panels["primary"], self.panels["transfer"]
        self.assertFalse({c["category"] for c in initial} & {c["category"] for c in other})
        self.assertEqual(Counter(c["category"] for c in other), dict.fromkeys(self.transfer["categories"], 8))
        original = {normalized(c["question"]) for c in initial + self.panels["remainder"]}
        self.assertFalse(original & {normalized(c["question"]) for c in other})

    def test_measured_arms_and_paired_recovery(self):
        for split, cases in self.panels.items():
            directory = ROOT / "results/pass6" / ("new-categories" if split == "transfer" else "original")
            summary = json.loads((directory / "summary.json").read_text())[split]
            receipt = json.loads((directory / "receipt.json").read_text())
            self.assertEqual(receipt["panel_sha256"][split], fingerprint(cases))
            rows = [json.loads(s) for s in (directory / (split + ".jsonl")).read_text().splitlines()]
            self.assertEqual([r["id"] for r in rows], [c["id"] for c in cases])
            for row, case in zip(rows, cases):
                cards = {c["id"]: c for c in case["cards"]}
                likelihoods = row["all_card_logp"]
                self.assertEqual(likelihoods.keys(), cards.keys())
                for arm, r in row["policies"].items():
                    ids = r["evidence"]
                    self.assertEqual(len(set(ids)), 12 if arm == "all_records" else 2)
                    self.assertEqual(r["passes"], len(ids))
                    self.assertEqual(r["covered"], case["gold_id"] in ids)
                    expected = min(ids, key=lambda i: (-likelihoods[i], i))
                    self.assertEqual(r["answer"], cards[expected]["code"])
                    self.assertEqual(r["reader_correct"], r["answer"] == case["gold_code"])
                    if arm != "all_records":
                        self.assertEqual(r["first_correct"], ids[0] == case["gold_id"])
            for field in ("matched_coverage", "original_coverage", "few_example_coverage"):
                effect = summary[field]
                result = [int(r["policies"][effect["left"]]["covered"]) -
                          int(r["policies"][effect["right"]]["covered"]) for r in rows]
                self.assertEqual((effect["wins"], effect["losses"], effect["ties"]),
                                 (result.count(1), result.count(-1), result.count(0)))

    def test_original_controls_reproduce_previous_experiment(self):
        for split, old in (("primary", "baselines"), ("remainder", "remainder")):
            previous = json.loads((ROOT / "results/pass5" / old / "predictions.json").read_text())
            rows = [json.loads(s) for s in (ROOT / "results/pass6/original" / (split + ".jsonl")).read_text().splitlines()]
            for old_row, row in zip(previous, rows):
                self.assertEqual(row["id"], old_row["id"])
                self.assertEqual(row["policies"]["bm25_two"]["evidence"], old_row["bm25_top2"])
                self.assertEqual(row["policies"]["svm_all"]["first_correct"], old_row["scores"]["supervised_all_training"])
