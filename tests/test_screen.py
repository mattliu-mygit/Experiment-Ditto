import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from agentlab.screen.policy import Case, Cell, Meter, choose, score_locked
from agentlab.screen.study import case_dump, case_load, crossed_interval, execute, partition
from agentlab.screen.workloads import simulation

SPEC = json.loads(Path("protocols/screen-v2.json").read_text())


def fixture(split,n):
    cases = []
    for i in range(n):
        cells = {}
        for j, name in enumerate(("a","b","c","d")):
            # High proxy for a/b but only c succeeds as a terminal action.
            cells[name] = Cell(1-j/4, "yes" if name=="c" else "no", ("shared",), (name,))
        cases.append(Case(f"{split}/{i}","test","yes",cells,
                          {"shared":1,"a":3,"b":3,"c":3,"d":3}))
    return cases


class ScreenChecks(unittest.TestCase):
    def setUp(self):
        self.panels = [fixture("cal",32), fixture("screen",16), fixture("gate",40)]

    def decide(self, arm, panels=None):
        return choose(arm,*(panels or self.panels),103,SPEC)

    def test_inversion_and_one_slot_rescue(self):
        proxy = self.decide("proxy")
        self.assertEqual(proxy["shortlist"],["a","b"])
        guarded = self.decide("check8")
        rescue = self.decide("rescue8")
        self.assertCountEqual(guarded["shortlist"],["a","b","c","d"])
        self.assertEqual(rescue["restored"],["c"])
        self.assertEqual(rescue["winner"],guarded["winner"])
        self.assertEqual(self.decide("historic")["winner"],"c")
        self.assertEqual(self.decide("mini8")["winner"],"c")

    def test_audit_queries_are_exact_and_do_not_double_charge_prefix(self):
        a = self.decide("check8")
        self.assertEqual(a["by_phase"]["proxy"],16)
        self.assertEqual(a["by_phase"]["audit"],8*4*3)
        self.assertEqual(a["by_phase"]["gate"],40*13)
        self.assertEqual(a["labeled_cases"],48)
        self.assertEqual(a["graded_pairs"],8*4+40*4)

    def test_unaudited_terminal_labels_cannot_change_selection(self):
        orig = self.decide("check8")
        for c in self.panels[1][8:]:
            c.truth = "no"
        self.assertEqual(orig,self.decide("check8"))

    def test_no_restoration_when_audit_agrees(self):
        for c in self.panels[1]:
            c.truth = "no"
        self.assertEqual(self.decide("check8")["restored"],[])

    def test_finite_holdout_regret_and_ties(self):
        s = score_locked(self.decide("proxy"),fixture("hidden",4),.03)
        self.assertEqual(s["material_loss"],1)
        self.assertEqual(s["shortlist_gap"],1)
        self.assertEqual(score_locked(self.decide("check8"),fixture("hidden",4),.03)["material_loss"],0)

    def test_partition_disjoint_and_shared_across_arms(self):
        parts = partition(fixture("dev",100),42,SPEC,True)
        ids = [c.uid for p in parts for c in p]
        self.assertEqual(len(set(ids)),88)
        self.assertEqual(parts,partition(fixture("dev",100),42,SPEC,True))
        with self.assertRaisesRegex(ValueError,"distinct"):
            choose("full",parts[0],parts[1],parts[1],1,SPEC)

    def test_costs_count_shared_fallback_once_per_case(self):
        m = Meter()
        c = Case("id","fam","y",{"a":Cell(.9,"y",("x",),("fallback",)),
                                   "b":Cell(.7,"y",("z",),("fallback",))},
                 {"x":1,"z":1,"fallback":5})
        m.read([c],["a","b"],"reveal",True)
        self.assertEqual(m.phases["reveal"],7)
        self.assertEqual(len(m.labels),1)
        self.assertEqual(len(m.grade_reads),2)

    def test_archive_preserves_opaque_predictions(self):
        cases = fixture("data",2)
        with tempfile.TemporaryDirectory() as tmp:
            file = Path(tmp)/"cases.gz"
            case_dump(file,cases)
            self.assertEqual(list(case_load(file)),cases)

    def test_crossed_bootstrap_reuses_case_indices_for_paired_winners(self):
        pairs = [("c","a"),("c","b")]
        self.assertEqual(crossed_interval(pairs,fixture("hidden",5),1,80),[1.,1.])
        self.assertEqual(crossed_interval([("c","c")],fixture("hidden",5),1,80),[0.,0.])

    def test_commit_precedes_hidden_materialization(self):
        spec = dict(SPEC,simulations=["aligned"],seeds=[1,2],simulation_hidden=5)
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            def observed(study,seed,split,n):
                if split=="hidden":
                    locked = json.loads((folder/study/"frozen.json").read_text())
                    self.assertEqual(len(locked["decisions"]),len(spec["arms"])*len(spec["seeds"]))
                return simulation(study,seed,split,n)
            with patch("agentlab.screen.study.simulation",side_effect=observed):
                execute(folder,"sim",spec)
