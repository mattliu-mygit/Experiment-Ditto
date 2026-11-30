import unittest
from agentlab.screen.budget import decide
from agentlab.screen.policy import Case,Cell


class FixedLabelChecks(unittest.TestCase):
    def setUp(self):
        self.cases = [Case(str(i),"fixture","ok",{
            n:Cell(.5,"ok" if n=="good" else "bad",("shared",),(n,)) for n in ("a","b","good","d")},
            {"shared":1,"a":2,"b":5,"good":3,"d":8}) for i in range(40)]

    def test_equal_label_count_and_work_ceiling(self):
        full = decide(self.cases,0,201)
        for size in (4,8,16):
            d = decide(self.cases,size,201)
            self.assertEqual(d["winner"],"good")
            self.assertEqual(d["labeled_cases"],40)
            self.assertEqual(d["graded_pairs"],size*4+(40-size)*2)
            self.assertLess(d["cost"],full["cost"])

    def test_gate_cases_are_fresh(self):
        panel = self.cases[:]
        for c in panel[:8]:
            c.truth="bad"
        d = decide(panel,8,201)
        self.assertTrue(all(score==0 for score in d["gate_scores"].values()))

    def test_invalid_panel_rejected(self):
        for n in (-1,40):
            with self.assertRaises(ValueError):
                decide(self.cases,n,201)
        with self.assertRaises(ValueError):
            decide(self.cases[:10]*2,4,201)
