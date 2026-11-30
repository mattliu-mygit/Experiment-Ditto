import math
import unittest
from statistics import fmean
from agentlab.design import Design, feedback, sample
from agentlab.sim import BASE, make_tasks
from agentlab.statistics import paired_panel, spearman, upper_binomial, wilson


class DesignChecks(unittest.TestCase):
    def test_exact_bound_and_familywise_error_allocation(self):
        self.assertAlmostEqual(upper_binomial(0,20,.05),1-.05**(1/20),places=10)
        self.assertEqual(upper_binomial(0,0,.05),1)
        self.assertEqual(upper_binomial(5,5,.05),1)
        self.assertGreater(upper_binomial(2,30,.05/8),upper_binomial(2,30,.05))
        n = 20
        for p in (.01,.12,.30,.7,.95):
            below = sum(math.comb(n,k)*p**k*(1-p)**(n-k) for k in range(n+1)
                        if upper_binomial(k,n,.05)<p)
            self.assertLessEqual(below,.05+1e-10)

    def test_tied_ranks(self):
        self.assertAlmostEqual(spearman([0,1,1],[0,2,2]),1)
        self.assertAlmostEqual(spearman([1,2,3],[3,2,1]),-1)
        self.assertIsNone(spearman([1,1],[0,1]))

    def test_targeted_draws_retain_support_and_correct_target(self):
        tasks = make_tasks(3,"pool",70)
        draws = sample(tasks,{"verify"},4000,.75,8)
        target = fmean(t.tag=="verify" for t in tasks)
        self.assertGreater(fmean(d.task.tag=="verify" for d in draws),target+.2)
        self.assertAlmostEqual(fmean(d.weight*(d.task.tag=="verify") for d in draws),target,delta=.015)
        self.assertEqual({d.task.uid for d in draws},{t.uid for t in tasks})
        for d in draws:
            expected = .25/len(tasks) + (.75/sum(t.tag=="verify" for t in tasks)
                                            if d.task.tag=="verify" else 0)
            self.assertAlmostEqual(d.q,expected)
        self.assertTrue(all(d.weight==1 for d in sample(tasks,{"absent"},10,.95,8)))

    def test_repeated_observations_cluster_at_family(self):
        rows = [dict(family="A",winner=1,incumbent=0)]*20 + [dict(family="B",winner=0,incumbent=1)]
        stats = paired_panel(rows,1)
        self.assertEqual(stats["families"],2)
        self.assertEqual(stats["paired_delta_family_macro"],0)
        self.assertEqual(stats["family_bootstrap_95"],[-1,1])
        self.assertIsNone(wilson(0,0))

    def test_information_ablation(self):
        rows = [dict(task=str(i),tag="x",outcome=i%2,estimate=i%2,
                     trace=(("s",float(i%2),str(i)),)) for i in range(12)]
        blind = feedback(BASE,rows,"outcome",1)
        trace = feedback(BASE,rows,"trace",1)
        shuffled = feedback(BASE,rows,"shuffled",1)
        self.assertEqual(blind.outcomes,trace.outcomes)
        self.assertEqual(blind.traces,())
        self.assertEqual(blind.failure_signals,())
        self.assertEqual(blind.target_mean,trace.target_mean)
        self.assertNotEqual(shuffled.traces,trace.traces)
        self.assertCountEqual(shuffled.traces,trace.traces)
        self.assertEqual(shuffled.outcomes,trace.outcomes)

    def test_invalid_config(self):
        for kw in ({"audit_rate":0},{"target_mix":1},{"rungs":[20,5]},{"search_cap":0}):
            with self.assertRaises(ValueError):
                Design(**kw)
