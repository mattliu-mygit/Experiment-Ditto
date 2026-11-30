import csv
import json
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from random import Random

from agentlab.voice_archive import SOURCE, SPEC, choose, crossed_interval, parse_scorecards, read_panel, selections
from agentlab.voice_mix import balanced


class VoiceReplayTests(unittest.TestCase):
    def setUp(self):
        self.models = ["a","b","c"]
        self.rows = [dict(a=1,b=0,c=0)]*8 + [dict(a=0,b=1,c=1)]*32
        self.order = ["c","b","a"]

    def test_cost_per_policy_and_two_stage_choice(self):
        full = choose(self.rows,self.models,"full",self.order)
        first = choose(self.rows,self.models,"first8",self.order)
        self.assertEqual(full["episodes"],120)
        self.assertEqual(first["episodes"],88)
        self.assertEqual(first["retained"],["a","c"])
        self.assertEqual(first["winner"],"c")

    def test_random_control_separates_draw_and_tie_break(self):
        d = choose(self.rows,self.models,"random32",self.order,["b","c","a"])
        self.assertEqual(d["retained"],["b","c"])
        self.assertEqual(d["winner"],"c")
        self.assertEqual(d["episodes"],64)

    def test_error_is_missing_in_input_and_zero_for_operational_success(self):
        rows = [dict(a=None,b=1,c=0)]*40
        self.assertEqual(choose(rows,self.models,"full",self.order)["winner"],"b")

    def test_indices_have_no_cross_language_leakage(self):
        spec = json.loads(SPEC.read_text())
        spec["seeds"]=[301]
        with (SOURCE/"outcomes.csv").open() as f:
            panels,models,errors=read_panel(list(csv.DictReader(f)),spec)
        self.assertEqual(len(models),3)
        folds=selections(panels,models,spec)
        for domain in spec["domains"]:
            observed=[]
            for f in folds:
                if f["domain"]!=domain:
                    continue
                self.assertFalse(set(f["test"]) & set(f["train"]))
                self.assertEqual(len(f["train"]),40)
                observed.extend(f["test"])
            self.assertEqual(len(set(observed)),50)
            self.assertEqual(len(observed),50)

    def test_archive_integrity_fails_on_altered_file(self):
        manifest=json.loads((SOURCE/"manifest.json").read_text())[:1]
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/(manifest[0]["stem"]+"-benchmark-submission.json")
            p.write_text("{}")
            with self.assertRaisesRegex(ValueError,"identity check"):
                parse_scorecards(json.loads(SPEC.read_text()),manifest,Path(tmp))

    def test_balanced_language_sampling_and_repeated_task_bootstrap(self):
        for n in [8,32]:
            mix=balanced(n,["a","b","c","d","e"],Random(1))
            self.assertEqual(len(mix),n)
            counts=Counter(mix).values()
            self.assertLessEqual(max(counts)-min(counts),1)
        self.assertEqual(crossed_interval([[0.,0.],[0.,0.]],42,40),(0.,0.))
