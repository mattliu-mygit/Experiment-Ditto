import unittest
from dataclasses import replace
from agentlab.api import Usage
from agentlab.runtime import BudgetExhausted, Engine, Ledger
from agentlab.sim import BASE, MENU, SyntheticAgent, make_tasks


class RuntimeChecks(unittest.TestCase):
    def setUp(self):
        self.agent = SyntheticAgent("aligned")
        self.ledger = Ledger(1000)
        self.engine = Engine(self.agent, self.ledger, True)
        self.task, = make_tasks(1,"demo",1)

    def execute(self, cfg=BASE, seed=2, task=None):
        t = task or self.task
        return self.engine.advance("test",cfg,t,seed,0,3,t.payload)

    def test_downstream_edit_reuses_exact_prefix(self):
        first = self.execute()
        other = self.execute(MENU[1])
        self.assertEqual(first[:2],other[:2])
        self.assertEqual(self.ledger.by_phase["test"]["cache_hits"],2)
        self.assertEqual(self.ledger.units,7+5)

    def test_upstream_edit_invalidates_every_suffix(self):
        self.execute()
        self.execute(MENU[4])
        self.assertEqual(self.ledger.by_phase["test"]["cache_hits"],0)

    def test_scope_seed_environment_model_reset_state_and_family(self):
        self.execute()
        self.execute(seed=3)
        self.execute(task=replace(self.task,payload=b"70,3"))
        self.execute(task=replace(self.task,family="changed"))
        self.agent.version += "changed"
        self.execute()
        self.agent.model.version = "new-model"
        self.execute()
        self.assertEqual(self.ledger.by_phase["test"]["cache_hits"],0)

    def test_nonreplayable_opt_out(self):
        self.agent.replayable = False
        self.engine = Engine(self.agent,self.ledger,True)
        self.assertEqual(self.execute(),self.execute())
        self.assertEqual(self.ledger.units,14)

    def test_budget_cut_precedes_next_step(self):
        self.ledger.limit = 3
        with self.assertRaises(BudgetExhausted):
            self.execute()
        self.assertEqual(self.ledger.units,3)
        self.assertEqual(len(self.engine.cache),2)

    def test_error_charged_without_inserting_invalid_state(self):
        def fail(*args):
            raise RuntimeError("fixture")
        self.agent.step = fail
        with self.assertRaises(RuntimeError):
            self.execute()
        self.assertEqual(self.ledger.units,1)
        self.assertFalse(self.engine.cache)
        self.assertEqual(self.ledger.by_phase["test"]["failed_steps"],1)

    def test_invalid_usage_rejected(self):
        for v in (-1,1.5,True):
            with self.assertRaises(ValueError):
                Usage(v)
