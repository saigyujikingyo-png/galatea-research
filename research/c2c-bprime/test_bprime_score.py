"""Run signed-operator synthetic controls via the normal B-prime command line."""
import argparse
import json
from pathlib import Path
import tempfile
import unittest

import bprime_score as cli
from bprime_score_fixture import Study, lines, put, stamped


class Scoring(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.s = Study(Path(cls.tmp.name), cls.config)
        cls.results = {n:cls.s.seed_cli(n,"score-"+str(n)) for n in (42,43,44)}

    def aggregate(self, refs, out):
        args=["three","--operator",str(self.s.operator),"--upstream",str(self.s.upstream),
              "--producer",str(self.s.producer),"--out",str(self.s.root/out)]
        for r in refs:
            args.extend(["--result",r["path"],r["sha256"]])
        cli.main(args)
        return json.loads((self.s.root/out).read_bytes())

    def test_three_independent_raw_returns_and_denominators(self):
        result = self.aggregate([stamped(p) for p in self.results.values()],"three.json")
        self.assertTrue(result["prefix16_passed"])
        self.assertFalse(result["B1_passed"])
        self.assertTrue(result["prefix16_relative_positive"])
        self.assertTrue(result["all_budgets_within_five_percent"])
        self.assertEqual((result["N0"],result["N_eq"]),(13,12))
        self.assertFalse(result["seeds"]["44"]["direct_positive"])
        seed=json.loads(self.results[42].read_bytes())
        self.assertEqual(seed["same_questions"]["sign"]["two_sided_p"],2/4096)
        self.assertEqual(seed["same_questions"]["difference_counts"]["1"],12)
        self.assertEqual(seed["native_and_zero_controls"]["N0"]["base"]["prefill_virtual_positions"],0)
        self.assertEqual(seed["native_and_zero_controls"]["N0"]["neutral"]["prefill_virtual_positions"],26*16)
        self.assertEqual(seed["training_budget"]["prefix16"]["observed_training_counts"]["virtual_tokens"],129*16)

    def test_paired_gains_ties_losses_with_two_step_differences(self):
        from bprime_score_rows import compare_questions
        panel=self.s.panel[:6]
        old=[]
        new={c:{} for c in ("matched","swapped")}
        # Marginally both arms win equally often. The per-question differences can be +/-2.
        margins=[(1,-1),(-1,1),(1,1),(0,-1),(0,1),(0,0)]
        for q,(b,p) in zip(panel,margins,strict=True):
            for m in (0,1):
                for c,which in (("matched",1),("swapped",-1)):
                    old.append({"pair":q["pair"],"member":m,"condition":c,"strict_correct":b==which})
                    new[c][q["pair"],m]={"strict_correct":p==which}
        score=compare_questions(panel,old,new)
        self.assertEqual(score["difference_counts"],{"-2":1,"-1":1,"0":2,"1":1,"2":1})
        self.assertEqual((score["gains"],score["losses"],score["ties"]),(2,2,2))
        self.assertEqual(score["sign"]["two_sided_p"],1)

    def test_three_replays_originals_and_rejects_stale_or_duplicate_votes(self):
        wrong=json.loads(self.results[44].read_bytes())
        wrong["prefix16"]["grade"]["passed"]=True
        path=self.s.root/"fake-summary.json"
        put(path,wrong)
        normal=[stamped(self.results[n]) for n in (42,43)]
        for candidate in (stamped(path),stamped(self.results[42])):
            with self.subTest(source=candidate),self.assertRaises(ValueError):
                self.aggregate(normal+[candidate],"wrong-three.json")

    def altered(self, label, change):
        from shutil import copytree
        original=Path(self.s.seeds[42]["prefix"]["path"]).parent
        new=self.s.root/label
        copytree(original,new)
        calls=json.loads((new/"calls.json").read_bytes())
        complete=json.loads((new/"complete.json").read_bytes())
        rows=[json.loads(i) for i in (new/"rows.jsonl").read_bytes().splitlines()]
        change(calls,complete,rows)
        put(new/"calls.json",calls)
        signature=cli.sha(new/"calls.json")
        for row in rows:
            row["calls_sha256"]=signature
        lines(new/"rows.jsonl",rows)
        complete.update(calls_sha256=signature,rows_sha256=cli.sha(new/"rows.jsonl"))
        put(new/"complete.json",complete)
        return stamped(new/"complete.json")

    def test_wrong_physical_inputs_and_raw_generation(self):
        def check_answer(row):
            row["source"]["generated_token_ids"]=[]
        changes=(
            ("insert",lambda r:r["prefix_layout"].update(insert_at=0)),
            ("position",lambda r:r["prefix_layout"]["cache_positions"].reverse()),
            ("decoder_input",lambda r:r["prefix_layout"].update(decoder_input_ids_sha256="0"*64)),
            ("generation",check_answer),
            ("reparsed",lambda r:r.update(strict_correct=not r["strict_correct"])),
            ("prefix_mismatch",lambda r:r["prefix_layout"].update(prefix_bf16_sha256="0"*64)),
            ("logical_receiver",lambda r:r["receiver_physical_ids"].append(812)),
            ("wrong_slots",lambda r:r["source"].update(sender_slots_bf16_sha256="0"*64)),
            ("wrong_slot_shape",lambda r:r["source"].update(sender_slots_shape=[16,8])),
            ("wrong_sender",lambda r:r["source"].update(actual_sender_token_sha256="0"*64)),
            ("decode_position",lambda r:r["prefix_layout"].update(decode_cache_positions=[2])),
        )
        for label,change in changes:
            with self.subTest(label=label):
                ref=self.altered(label,lambda a,b,rs:change(next(r for r in rs if r["condition"]=="matched")))
                with self.assertRaises(ValueError):
                    self.s.seed_cli(42,"bad-"+label,prefix=ref)

    def test_wrong_control_seed_source_timing_and_fit(self):
        controls=(
            ("zero",lambda a,b,rs:next(r for r in rs if r["condition"]=="neutral")["prefix_layout"].update(prefix_bf16_sha256="0"*64)),
            ("base_count",lambda a,b,rs:b["condition_counts"].update(base=0)),
            ("side",lambda a,b,rs:a.update(arm="B1")),
            ("wrong_seed",lambda a,b,rs:b.update(seed=43)),
            ("timing",lambda a,b,rs:a.update(timing_only=True)),
            ("fit",lambda a,b,rs:a["fit"]["identity"].update(a1_fit_sha256="1"*64)),
            ("row_fit",lambda a,b,rs:next(r for r in rs if r["condition"]=="swapped").update(fit_sha256="1"*64)),
        )
        for label,change in controls:
            with self.subTest(label=label):
                ref=self.altered(label,change)
                with self.assertRaises(ValueError):
                    self.s.seed_cli(42,"bad-"+label,prefix=ref)
        with self.assertRaises(ValueError):
            self.s.seed_cli(42,"foreign-weight",prefix_fit=self.s.seeds[43]["prefix_fit"])

    def test_real_microbatch_evidence_including_final_partial_group(self):
        import torch
        from bprime_score_fits import trace,compare_budget,B1_WEIGHTS
        folder=self.s.root/"micro-controls"
        folder.mkdir()
        path=self.s.seeds[42]["b1_fit"]
        ident=json.loads((path/"fit.json").read_bytes())["identity"]
        state=torch.load(path/"bridge.pt",weights_only=True,map_location="cpu")["state"]
        rows=[json.loads(line) for line in (path/"training.jsonl").read_bytes().splitlines()]
        declared=dict(ident,microbatch=128)
        # The receiver checks the declared microbatch against both actual collect calls and the other arm.
        lines(folder/"training.jsonl",rows)
        with self.assertRaisesRegex(ValueError,"microbatch"):
            trace(folder,declared,B1_WEIGHTS,state,False)
        rows[0]["micros_preclip_grad_norm"]=[1.]
        rows[1]["micros_preclip_grad_norm"]=[]
        lines(folder/"training.jsonl",rows)
        with self.assertRaisesRegex(ValueError,"microbatch"):
            trace(folder,declared,B1_WEIGHTS,state,False)
        rows[1]["micros_preclip_grad_norm"]=[1.]
        lines(folder/"training.jsonl",rows)
        order,_=trace(folder,declared,B1_WEIGHTS,state,False)
        self.assertEqual(list(map(len,order)),[128,1])
        with self.assertRaisesRegex(ValueError,"different training"):
            compare_budget((ident,order,{}),(declared,order,{}))

    def test_budget_threshold_is_inclusive_and_separate_from_grade(self):
        from bprime_score_fits import compare_budget,SHARED_TRAINING
        a={k:k for k in SHARED_TRAINING}
        for count,want in ((105,True),(106,False),(95,True),(94,False)):
            with self.subTest(count=count):
                out=compare_budget((a,[[12]],{"parameters":100}),(dict(a,b1_trainable_params=100),[[12]],{"parameters":count}))
                self.assertIs(out["within_five_percent"],want)
        with self.assertRaisesRegex(ValueError,"different training"):
            compare_budget((a,[[1,2]],{}),(a,[[2,1]],{}))


def run():
    parser=argparse.ArgumentParser(description=__doc__)
    for item in ("operator","upstream","tokenizer"):
        parser.add_argument("--"+item,required=True,type=Path)
    parser.add_argument("--producer",type=Path,help="frozen producer directory; otherwise generate a synthetic source identity")
    Scoring.config=parser.parse_args()
    with tempfile.TemporaryDirectory() as work:
        class Root:
            name=work
        Scoring.tmp=Root()
        result=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(Scoring))
    return 0 if result.wasSuccessful() else 1


if __name__=="__main__":
    raise SystemExit(run())
