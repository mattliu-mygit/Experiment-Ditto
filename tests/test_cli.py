import argparse
import gzip
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from dataclasses import replace
from io import StringIO
from pathlib import Path
from agentlab.cli import run_cli
from agentlab.components import evaluate_components
from agentlab.runtime import Engine, Ledger
from agentlab.sim import BASE, KNOBS, MENU, SyntheticAgent, make_tasks


class EntryPointChecks(unittest.TestCase):
    def test_component_boundary_has_no_terminal_credit(self):
        pool = make_tasks(1,"component",40)
        def trial(local_only):
            engine = Engine(SyntheticAgent("late_recovery"),Ledger(10000),True)
            rows = evaluate_components(engine,MENU,BASE,pool,dict(zip(KNOBS,range(3))),
                                       30,.5,4,local_only=local_only)
            return {r["edit"]:r for r in rows},engine.ledger.units
        local,u = trial(True)
        full,v = trial(False)
        self.assertLess(u,v)
        for k in KNOBS:
            self.assertEqual(local[k]["local_delta"],full[k]["local_delta"])
        self.assertIsNone(local["plan"]["final_delta"])
        self.assertIsNotNone(full["plan"]["final_delta"])
        self.assertEqual(local["verify"]["final_delta"],full["verify"]["final_delta"])

    def test_cli_events_are_complete_and_no_overwrite(self):
        with tempfile.TemporaryDirectory() as root, redirect_stdout(StringIO()):
            out = Path(root)/"trial"
            args = argparse.Namespace(config="configs/smoke.json",out=str(out),cmd="run",
                                      arm="trace",strategy="guarded",scenario="shift",seed=1)
            run_cli(args)
            result = json.loads((out/"run.json").read_text())
            with gzip.open(out/"events.jsonl.gz","rt") as f:
                events = [json.loads(line) for line in f]
            frozen, = [r for r in events if r["event"]=="freeze"]
            self.assertEqual(frozen["commit"],result["commit"])
            billed = sum(r["billed_units"] for r in events if r.get("phase")=="gate")
            self.assertEqual(billed,result["costs"]["discovery"]["phases"]["gate"]["units"])
            with self.assertRaisesRegex(ValueError,"new output path"):
                run_cli(args)

    def test_cli_study_analysis_roundtrip(self):
        with tempfile.TemporaryDirectory() as root, redirect_stdout(StringIO()):
            root = Path(root)
            spec = json.loads(Path("configs/smoke.json").read_text())
            spec.update(seeds=[1,2],scenarios=["null"])
            cfg = root/"small.json"
            cfg.write_text(json.dumps(spec))
            dest = root/"study"
            run_cli(argparse.Namespace(config=str(cfg),cmd="study",out=str(dest)))
            out = root/"analysis"
            run_cli(argparse.Namespace(cmd="analyze",runs=str(dest/"runs.jsonl.gz"),out=str(out)))
            for name in ["summary.csv","summary.json","paired.csv"]:
                self.assertEqual((dest/name).read_bytes(),(out/name).read_bytes())
