import json
import tempfile
import unittest
from pathlib import Path

from agentlab.parcel_agent import attempt, case_at, collect
from agentlab.trace_archive import count_trace
from agentlab.trace_selection import analyze, choose, design, observed

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT/"results"/"trace_selection"


class TraceStudy(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = [json.loads(s) for s in (DATA/"cases.jsonl").read_text().splitlines()]

    def test_release_replay_and_folds(self):
        result = analyze(self.rows)
        published = json.loads((DATA/"analysis.json").read_text())
        self.assertEqual(result, {k:v for k,v in published.items() if k != "sensitivity_missing_as_success"})
        test_ids = set()
        for fold in result["folds"]:
            ids = set(fold["test_ids"])
            self.assertFalse(ids & test_ids or ids & set(fold["probe_ids"]))
            test_ids.update(ids)
        self.assertEqual(len(test_ids), 100)
        self.assertEqual(sum(not r["reflection_status_present"] for r in self.rows), 1)

    def test_probe_labels_unused_and_shuffle_preserves_strata(self):
        train, probe = self.rows[:60], self.rows[60:80]
        for arm in ("outcome", "matched", "shuffled"):
            self.assertEqual(choose(train, probe, arm, 0), choose(train, list(map(observed,probe)), arm, 0))
        a, b = design(train, "matched", 7), design(train, "shuffled", 7)
        self.assertNotEqual(a, b)
        for first in (0, 1):
            for start, stop in [(0,5),(5,12)]:
                self.assertEqual(sorted(r[start:stop] for r in a if r[0] == first),
                                 sorted(r[start:stop] for r in b if r[0] == first))

    def test_external_counts_and_parcel_grading(self):
        self.assertEqual(count_trace(["Search[A]", "Search[A]", "Finish[B]"],["Could not find A","B","OK"]),
                         [3,2,0,1,1,3,1])
        c = case_at(1)
        def script(ops):
            it = iter(ops)
            return lambda messages: json.dumps(next(it))
        submit = {"tool":"answer","code":c["code"]}
        self.assertEqual(attempt(c,script([submit]))["success"],0)
        first = [{"tool":"open","id":c["key"]},{"tool":"open","id":c["bin"]},submit]
        self.assertEqual(attempt(c,script(first))["success"],1)
        self.assertEqual(attempt(c,lambda _: "bad JSON")["model_calls"],4)
        self.assertEqual(len({case_at(i)["id"] for i in range(100)}),100)

    def test_collector_reuses_identical_first_and_resumes(self):
        class Script:
            identity = {"fixture":True}
            calls = 0
            def chat(self, messages, decoding):
                self.calls += 1
                return '{"tool":"answer","code":"invalid"}', {"prompt_tokens":2,"completion_tokens":3}
        with tempfile.TemporaryDirectory() as t:
            model = Script()
            rows = collect(model,Path(t))
            self.assertEqual(model.calls,300)
            self.assertEqual(len(rows),100)
            self.assertEqual(collect(model,Path(t)),rows)
            self.assertEqual(model.calls,300)
            self.assertTrue(all(set(r["episodes"]) == {"first","guided_retry","plain_retry"} for r in rows))
