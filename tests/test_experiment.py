import unittest
from dataclasses import replace
from agentlab.api import Proposal, Usage
from agentlab.cli import analyze
from agentlab.design import Design, RandomOptimizer
from agentlab.experiment import Holdout, run_world
from agentlab.sim import BASE, MENU, make_tasks
from examples.local_adapter import demo


class SchedulerChecks(unittest.TestCase):
    def test_reproducibility_and_cache_equivalence(self):
        d = Design()
        a = run_world(d)
        self.assertEqual(a,run_world(d))
        b = run_world(replace(d,cache=False))
        for key in ("winner","search","risk","hidden"):
            self.assertEqual(a[key],b[key])
        for warm,cold in zip(a["component"],b["component"]):
            self.assertEqual({k:v for k,v in warm.items() if k!="billed_units"},
                             {k:v for k,v in cold.items() if k!="billed_units"})
            self.assertLessEqual(warm["billed_units"],cold["billed_units"])
        self.assertLess(a["costs"]["discovery"]["spent_units"],b["costs"]["discovery"]["spent_units"])

    def test_cap_and_reproducible_incumbent_fallback(self):
        for cap in (1,1000,4500,8200):
            r = run_world(Design(search_cap=cap))
            ledger = r["costs"]["discovery"]
            self.assertLessEqual(ledger["spent_units"],cap)
            self.assertEqual(ledger["spent_units"],sum(v["units"] for v in ledger["phases"].values()))
            if cap==1:
                self.assertEqual(r["winner"],BASE.name)
                self.assertTrue(r["search"]["notes"])
                self.assertEqual(r["hidden"]["paired_delta_family_macro"],0)

    def test_proxy_guard_and_distribution_shift(self):
        base = run_world(Design(),1,"late_recovery")
        shifted = run_world(Design(),1,"shift")
        self.assertFalse(base["search"]["proxy_enabled"])
        self.assertEqual(base["search"]["stages"][0]["action"],"bypass_unvalidated_proxy")
        self.assertTrue(shifted["search"]["proxy_enabled"])
        self.assertGreater(shifted["risk"]["trajectory_shadow"]["successes_actually_skipped"],0)

    def test_audit_lottery_cannot_influence_selection_under_tight_caps(self):
        a = run_world(Design(search_cap=9000,candidate_audit_rate=.05),4)
        b = run_world(Design(search_cap=9000,candidate_audit_rate=1.),4)
        self.assertEqual(a["winner"],b["winner"])
        for name in ("proposals","stages","eliminated","gate","calibration"):
            self.assertEqual(a["search"][name],b["search"][name])

    def test_full_audit_reproduces_every_flagged_terminal(self):
        r = run_world(Design(audit_rate=1,candidate_audit_rate=1),1,"shift","aggressive")
        counts = r["search"]["trajectory_audit"]
        self.assertGreater(counts["flagged"],0)
        self.assertEqual(counts["skipped"],0)
        self.assertEqual(counts["flagged"],counts["audited"])
        shadow = r["risk"]["trajectory_shadow"]
        self.assertEqual(shadow["recoveries"],counts["recoveries"])
        self.assertEqual(shadow["successes_actually_skipped"],0)
        self.assertCountEqual(r["search"]["eliminated"],[a["candidate"] for a in r["search"]["candidate_audits"]])

    def test_censored_results_are_missing_and_audits_are_weighted(self):
        flagged = []
        def capture(kind,r):
            if kind=="rollout" and r["eligible"]:
                flagged.append(r)
        r = run_world(Design(),1,"shift","aggressive",log=capture)
        self.assertTrue(any(not a["continued"] for a in flagged))
        for a in flagged:
            if a["continued"]:
                self.assertAlmostEqual(a["estimate"],a["outcome"]/a["continue_p"])
            else:
                self.assertIsNone(a["outcome"])
                self.assertEqual(a["estimate"],0)
        self.assertEqual(len(flagged),r["risk"]["trajectory_shadow"]["flagged"])

    def test_all_ties_preserve_incumbent_and_zero_regret(self):
        r = run_world(Design(),3,"null","aggressive")
        self.assertEqual(r["winner"],BASE.name)
        self.assertEqual(r["risk"]["selection_regret"],0)
        self.assertFalse(r["risk"]["material_shortlist_loss"])
        self.assertFalse(r["risk"]["best_entrant_lost_in_race"])

    def test_regret_decomposition_and_components(self):
        r = run_world(Design(),4,"shift")
        risk = r["risk"]
        self.assertAlmostEqual(risk["selection_regret"],sum(risk[x] for x in
            ("proposal_regret","shortlist_regret","gate_regret")))
        self.assertEqual(len(r["component"]),3)
        self.assertTrue(all(row["n"]==48 for row in r["component"]))

    def test_holdout_capability_and_event_order(self):
        lock = Holdout(lambda:"private")
        with self.assertRaises(RuntimeError):
            lock.open(None)
        f = lock.freeze(BASE,{})
        self.assertEqual(lock.open(f),"private")
        with self.assertRaises(RuntimeError):
            lock.open(f)
        with self.assertRaises(RuntimeError):
            lock.freeze(BASE,{})
        events = []
        def log(kind,row):
            if kind=="freeze" or row.get("phase") in ("winner","reference","candidate-audit"):
                events.append(kind)
        run_world(Design(),log=log)
        self.assertEqual(events[0],"freeze")

    def test_optimizer_cannot_see_scorecard_and_quotes_are_enforced(self):
        class Spy(RandomOptimizer):
            def select(self, remaining, history, seed):
                for evidence in history:
                    assert all(obs[0].startswith("pilot/") for obs in evidence.outcomes)
                    assert not evidence.traces and not evidence.failure_signals
                return super().select(remaining,history,seed)
        run_world(Design(),arm="outcome",optimizer=Spy())
        class Bad(Spy):
            def propose(self, remaining, history, seed):
                return Proposal(remaining[0],Usage(9))
        with self.assertRaisesRegex(ValueError,"over-budget"):
            run_world(Design(),arm="outcome",optimizer=Bad())

    def test_custom_task_family_overlap_fails(self):
        def factory(seed,split,n):
            batch = make_tasks(seed,split,n)
            return tuple(replace(t,family="common") for t in batch)
        with self.assertRaisesRegex(ValueError,"families overlap"):
            run_world(Design(),task_factory=factory,diagnostics=False,evidence_type="test fixture")

    def test_runnable_external_adapter_example(self):
        r = demo()
        self.assertEqual(r["winner"],"reader-1-sum-1")
        self.assertEqual(r["hidden"]["success"],1.)
        self.assertIsNone(r["risk"])

    def test_paired_study_requires_identical_seeds(self):
        d = Design()
        full = run_world(d,1,strategy="full")
        guard = run_world(d,1,strategy="guarded")
        summary,paired = analyze([full,guard])
        self.assertEqual(len(summary),2)
        self.assertEqual(len(paired),5)
        with self.assertRaisesRegex(ValueError,"duplicate"):
            analyze([full,full])
        guard["config"]["seed"]=2
        with self.assertRaisesRegex(ValueError,"identical"):
            analyze([full,guard])
