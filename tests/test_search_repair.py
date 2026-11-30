import json
import tempfile
import unittest
from pathlib import Path

from agentlab.search_repair import (
    ARMS, SPEC, InstructionModel, collect, episode, make_case, open_record,
    parse_query, reference, search, summarize,
)


class Fixture:
    identity = {"profile":"scripted test"}
    def __init__(self):
        self.calls = 0

    def decide(self,prompt,options):
        self.calls += 1
        return options[0], {"prompt_tokens":12,"completion_tokens":2}


class PairedPilot(unittest.TestCase):
    def test_panel_search_grading_and_holdout_separation(self):
        panel = [make_case(i) for i in range(40)]
        self.assertEqual(len({c["id"] for c in panel}),40)
        self.assertEqual(sum(not search(c,c["title"]) for c in panel),20)
        self.assertEqual({c["cell"]:sum(a["cell"]==c["cell"] for a in panel) for c in panel},
            dict(alias_shared=10,alias_unique=10,familiar_shared=10,familiar_unique=10))
        self.assertTrue(all(reference(c) for c in panel))
        self.assertFalse({c["id"] for c in panel} & {make_case(i,"followup")["id"] for i in range(40)})
        c=panel[1]
        self.assertIsNone(open_record(c,[],c["target"]))
        self.assertEqual(search(c,""),[])
        self.assertEqual(parse_query('An explanation without a query'),"")

    def test_retries_reset_and_enforce_observed_evidence(self):
        c=make_case(1)
        def no_call(*args):
            self.fail("empty initial search must use no model call")
        first=episode(c,"first",no_call)
        def ask(stage,prompt,options):
            return {"plan":"New name?\nQUERY: "+c["owner"],"open":c["target"],"answer":c["correct_shelf"]}[stage]
        for arm in ARMS:
            result=episode(c,arm,ask,first)
            self.assertTrue(result["success"])
        wrong=episode(c,"repair",lambda *args:"QUERY: missing",first)
        self.assertFalse(wrong["success"])
        self.assertEqual(wrong["opens"],0)
        invalid=episode(c,"repair",lambda stage,*rest:"QUERY: "+c["owner"] if stage=="plan" else "Z",first)
        self.assertTrue(invalid["invalid_format"])
        self.assertIsNone(invalid["opened"])

    def test_real_usage_contract_with_fake_tokenizer(self):
        class Runtime:
            def tokenize(self, data, add_bos, special):
                if data in (b"<|im_end|>", b"<|im_start|>"):
                    return [1]
                self.prompt=data.decode()
                return list(range(70))
            def reset(self): pass
            def token_eos(self): return 2
            def generate(self, tokens, **kwargs):
                self.sampled=0
                for _ in range(100):
                    self.sampled+=1
                    yield 5
            def detokenize(self, visible, prev_tokens):
                return b"QUERY: Lily"
        backend=InstructionModel.__new__(InstructionModel)
        backend.model=Runtime()
        reply,usage=backend.decide("Where is the kite?",["secret fixture menu"])
        self.assertEqual(reply,"QUERY: Lily")
        self.assertEqual(usage["prompt_tokens"],70)
        self.assertEqual(backend.model.sampled,SPEC["max_output_tokens_per_call"])
        self.assertEqual(usage["completion_tokens"],backend.model.sampled)
        self.assertNotIn("secret fixture menu",backend.model.prompt)

    def test_pairing_receipts_and_resumption(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder)
            controller=Fixture()
            rows,_=collect(controller,root)
            report=summarize(rows,"scripted test")
            self.assertEqual(report["physical_cost"]["model_calls"],controller.calls)
            for r in rows:
                f=r["executed"]["first"]
                if f["success"]:
                    self.assertEqual(set(r["paths"].values()),{"first"})
                elif f["hits"]:
                    self.assertEqual(set(r["paths"].values()),{"reflection"})
                else:
                    self.assertEqual(set(r["paths"].values()),set(ARMS))
            self.assertEqual(report["first_misses"],20)
            self.assertEqual(report["selector_gate"],"pending instruction-model pilot")
            n=controller.calls
            self.assertEqual(collect(controller,root)[0],rows)
            self.assertEqual(controller.calls,n)
            metadata=json.loads((root/"manifest.json").read_text())
            metadata["protocol_sha256"]="different"
            (root/"manifest.json").write_text(json.dumps(metadata))
            with self.assertRaises(ValueError):
                collect(controller,root)
