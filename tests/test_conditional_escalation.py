import hashlib
import importlib.util
import json
import unittest
from collections import Counter

from agentlab.api import canonical, seed_for
from agentlab.routing.escalation_data import PROTOCOL, ROOT, SOURCE, read_part
from agentlab.routing.panel import normalized

RESULTS = ROOT / "results/pass7"


def load(name):
    return json.loads((RESULTS / name).read_text())


class ConditionalEscalationTest(unittest.TestCase):
    def test_data_splits_and_test_label_boundary(self):
        seen = set()
        for split in ("train", "val", "test"):
            rows = read_part(SOURCE, split)
            unique = {normalized(r["text"]) for r in rows}
            self.assertEqual(len(unique), len(rows))
            self.assertFalse(seen & unique)
            seen.update(unique)
            self.assertTrue(all(("label" in r) == (split != "test") for r in rows))
        truth = read_part(SOURCE, "test_labels")
        self.assertEqual(set(truth), {r["id"] for r in rows})
        self.assertEqual(len(truth), 900)

    @unittest.skipUnless(importlib.util.find_spec("numpy") and importlib.util.find_spec("sklearn"), "optional numeric dependencies")
    def test_ties_budget_and_never_policy(self):
        from agentlab.routing.escalation import pick_gate
        make = lambda margin, second: dict(first="wrong", second=second, gold="right", margin=margin)
        rows = [make(0.1, "right")] * 3 + [make(0.2, "wrong")] * 5
        self.assertIsNone(pick_gate(rows)["quarter"]["threshold"])
        rows = [make(0.1, "wrong"), make(0.2, "wrong")] + [make(0.3, "right")] * 6
        self.assertIsNone(pick_gate(rows)["adaptive"]["threshold"])
        self.assertEqual(pick_gate(rows)["quarter"]["calls"], 2)

    def test_gate_reconstructed_from_validation_only(self):
        frozen = load("calibration/frozen.json")
        groups = load("calibration/validation_outcomes.json")
        self.assertEqual(frozen["validation_sha256"], hashlib.sha256(canonical(read_part(SOURCE, "val"))).hexdigest())
        for key, rows in groups.items():
            candidates = [(0, 0, None)]
            for threshold in sorted({r["margin"] for r in rows}):
                active = [r for r in rows if r["margin"] <= threshold]
                if len(active) > len(rows) // 4:
                    continue
                net = sum(int(r["second"] == r["gold"]) - int(r["first"] == r["gold"]) for r in active)
                candidates.append((net, len(active), threshold))
            best = max(candidates, key=lambda t: (t[0], -t[1]))
            gate = frozen["gates"][key]["adaptive"]
            self.assertEqual(best, (gate["net"], gate["calls"], gate["threshold"]))

    def test_served_answers_and_metering(self):
        spec = json.loads(PROTOCOL.read_text())
        receipt = load("evaluation/receipt.json")
        live = load("evaluation/served.json")
        self.assertEqual(receipt["served_sha256"], hashlib.sha256(canonical(live)).hexdigest())
        self.assertEqual(len(live), 1800)
        self.assertTrue(all("gold" not in r and "diagnostic_second" not in r for r in live))
        frozen = load("calibration/frozen.json")
        truth = read_part(SOURCE, "test_labels")
        scored = load("evaluation/scored.json")
        summaries = load("evaluation/summary.json")
        for k, rows in scored.items():
            totals = Counter()
            self.assertEqual(len(rows), 450)
            for r in rows:
                self.assertEqual(r["gold"], truth[r["id"]])
                a = frozen["gates"][k]["adaptive"]["threshold"]
                gate = a is not None and r["margin"] <= a
                lottery = seed_for(spec["seed"], "audit", r["id"], r["domain"], r["cascade"]) < int(spec["audit_rate"] * 2**64)
                self.assertEqual((r["escalated"], r["audited"]), (gate, not gate and lottery))
                self.assertEqual(r["served"], r["diagnostic_second"] if gate else r["first"])
                self.assertTrue(r["observed_second"] == r["diagnostic_second"] if gate or lottery else r["observed_second"] is None)
                totals.update(calls=gate, audits=r["audited"], correct=r["served"] == r["gold"])
            s = summaries[k]
            self.assertEqual((totals["calls"], totals["audits"], totals["correct"]), (s["adaptive_calls"], s["audited"], s["adaptive_correct"]))
            met = receipt["ledgers"][k]
            for stage, count in (("served_first",450), ("postfreeze_second",450), ("served_second", totals["calls"]), ("audit_second", totals["audits"])):
                stage_meter = met.get(stage,{})
                self.assertEqual(stage_meter.get("calls",0),count)
                self.assertEqual(stage_meter.get("forward_passes",0), 2 * stage_meter.get("tiny_lm",0))
            self.assertEqual(s["first_correct"] + s["adaptive_fixes"] - s["adaptive_regressions"], s["adaptive_correct"])
