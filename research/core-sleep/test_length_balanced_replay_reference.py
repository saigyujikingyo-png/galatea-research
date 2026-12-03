"""Run KernelTests (zero updates) separately from ConsumerTests (three ONCE).

ConsumerTests requires LB_REPLAY_MICRO_EVIDENCE_ROOT, a pre-indexed external run
root. Preserve failed results and count optimizer attempts before any new run.
"""
from __future__ import annotations

import copy
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import torch

import length_balanced_replay as core
import length_balanced_replay_reference as worker
import fp32_absorption_reference as previous
from fp32_absorption import tensor_record


def models():
    torch.manual_seed(worker.SEEDS[0])
    student = previous.DtypeTinyCausal().float().eval()
    teacher = previous.load_state(previous.state_records(student))
    return student, teacher


def gradients(student):
    return torch.cat([p.grad.flatten() for p in (student.adapter_a, student.adapter_b)]).detach().clone()


class KernelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        previous.configure_cpu()
        previous.check_temp()

    def test_exact_frozen_rows_budgets_and_independent_generator_families(self):
        train, dev = core.make_rows("train"), core.make_rows("dev")
        self.assertEqual(len(train), 18)
        self.assertEqual(len(dev), 36)
        usage = core.usage(train)
        self.assertEqual((usage["attendedTokens"], usage["responseTokens"], usage["ceTokens"], usage["klTokens"]),
                         (222, 168, 84, 168))
        self.assertEqual((usage["oldAttendedTokens"], usage["newAttendedTokens"], usage["forwardPositionsPerModel"]), (111, 111, 204))
        self.assertFalse({r["family"] for r in train} & {r["family"] for r in dev})
        self.assertFalse({core.digest((r["prefixIds"], r["completionIds"])) for r in train}
                         & {core.digest((r["prefixIds"], r["completionIds"])) for r in dev})
        self.assertEqual({r["family"].split(":")[0] for r in train}, {"ascending"})
        self.assertEqual({r["family"].split(":")[0] for r in dev}, {"descending", "interleaved"})
        # Generator bodies actually differ within matching cells, not just IDs.
        for row in train:
            for other in dev:
                if core.cell(row) == core.cell(other):
                    self.assertNotEqual(row["completionIds"], other["completionIds"])
        formal = worker.profile("formal")
        self.assertEqual(len(formal["seeds"]) * len(formal["arms"]) * formal["stepsPerArm"], 288)
        self.assertEqual(formal["outerWallSeconds"], 600)

    def test_denominators_and_equal_language_length_mass_are_explicit(self):
        rows = core.make_rows("train")
        for arm in core.ARMS:
            plan = core.make_plan(rows, arm)
            mass_ce = math.fsum(w * sum(r["ceMask"]) for w, r in zip(plan.ce_weights, plan.rows))
            mass_kl = math.fsum(w * sum(r["klMask"]) for w, r in zip(plan.kl_weights, plan.rows))
            self.assertAlmostEqual(mass_ce, .5 if arm == "A" else 1.)
            self.assertAlmostEqual(mass_kl, 1.)
            if arm == "C":
                for row, cw, kw in zip(plan.rows, plan.ce_weights, plan.kl_weights):
                    self.assertAlmostEqual(cw * sum(row["ceMask"]), 1 / 9 if row["kind"] == "NEW" else 0.)
                    self.assertAlmostEqual(kw * sum(row["klMask"]), 1 / 18)
        # Equal row quality: B gives a 16-token row four times a 4-token row's
        # KL mass. C gives both equal mass without changing tokens or selection.
        b, c = core.make_plan(rows, "B"), core.make_plan(rows, "C")
        self.assertAlmostEqual(b.kl_weights[2] * 16 / (b.kl_weights[0] * 4), 4.)
        self.assertAlmostEqual(c.kl_weights[2] * 16 / (c.kl_weights[0] * 4), 1.)

    def test_missing_cells_invalid_masks_and_mutated_bound_rows_fail(self):
        rows = core.make_rows("train")
        with self.assertRaisesRegex(ValueError, "MISSING_STRATUM"):
            core.make_plan(rows[:-1], "C")
        for key, change in (("klMask", [2, 1, 1, 1]), ("responseMask", [0, 1, 1, 1]),
                            ("completionIds", [15, 6, 7, 15])):
            changed = copy.deepcopy(rows)
            changed[0][key] = change
            with self.assertRaises(ValueError):
                core.make_plan(changed, "B")
        plan = core.make_plan(rows, "C")
        rows[0]["completionIds"][0] = 14
        self.assertNotEqual(plan.rows[0]["completionIds"], rows[0]["completionIds"])
        plan.rows[0]["completionIds"][0] = 14
        student, teacher = models()
        with self.assertRaisesRegex(ValueError, "PLAN_ROWS_CHANGED"):
            core.objective(student, teacher, plan)

    def test_reverse_kl_value_gradient_direction_and_frozen_teacher(self):
        q = torch.tensor([[math.log(.8), math.log(.2)]], dtype=torch.float64, requires_grad=True)
        p = torch.tensor([[math.log(.5), math.log(.5)]], dtype=torch.float64, requires_grad=True)
        kl = core.candidate_to_teacher_kl(q, p).sum()
        expected = .8 * math.log(1.6) + .2 * math.log(.4)
        self.assertAlmostEqual(float(kl.detach()), expected, places=13)
        kl.backward()
        want = torch.tensor([[.8 * (math.log(1.6) - expected), .2 * (math.log(.4) - expected)]], dtype=torch.float64)
        torch.testing.assert_close(q.grad, want, rtol=1e-12, atol=1e-12)
        self.assertIsNone(p.grad)
        same = p.detach().clone().requires_grad_(True)
        zero = core.candidate_to_teacher_kl(same, p).sum()
        zero.backward()
        self.assertLess(abs(float(zero.detach())), 1e-14)
        self.assertLess(float(same.grad.abs().max()), 1e-14)

    def test_masked_tail_padding_preserves_actual_loss_and_adapter_gradients(self):
        rows = core.make_rows("train")
        padded = copy.deepcopy(rows)
        for row in padded:
            row["completionIds"] += [0, 1, 2]
            for key in ("responseMask", "ceMask", "klMask"):
                row[key] += [0, 0, 0]
        for arm in core.ARMS:
            student, teacher = models()
            before = previous.state_records(teacher)
            loss, _ = core.objective(student, teacher, core.make_plan(rows, arm))
            loss.backward()
            old_gradient = gradients(student)
            student.zero_grad(set_to_none=True)
            after, _ = core.objective(student, teacher, core.make_plan(padded, arm))
            after.backward()
            self.assertTrue(torch.equal(loss.detach(), after.detach()))
            self.assertTrue(torch.equal(old_gradient, gradients(student)))
            self.assertEqual(previous.state_records(teacher), before)
            self.assertTrue(all(p.grad is None for p in teacher.parameters()))

    def test_nonfirst_active_response_position_has_the_actual_logit_gradient(self):
        class Trace(previous.DtypeTinyCausal):
            def forward(self, ids, use_cycle_adapter=True):
                result = super().forward(ids, use_cycle_adapter)
                result.retain_grad()
                self.last = result
                return result
        torch.manual_seed(worker.SEEDS[0])
        student = Trace().float()
        teacher = previous.load_state(previous.state_records(student))
        row = core.make_rows("train")[0]
        row["ceMask"] = row["klMask"] = [0, 0, 1, 0]
        loss, _ = core.objective(student, teacher, core.make_plan([row], "B"))
        loss.backward()
        active = len(row["prefixIds"]) - 1 + 2
        self.assertGreater(float(student.last.grad[active].abs().sum()), 0)
        self.assertEqual(float(student.last.grad[:active].abs().sum()), 0.)
        self.assertEqual(float(student.last.grad[active + 1:].abs().sum()), 0.)

    def test_a_b_c_change_real_gradients_without_optimizer_or_teacher_changes(self):
        rows = core.make_rows("train")
        results = {}
        for arm in core.ARMS:
            student, teacher = models()
            before = previous.state_records(student)
            loss, parts = core.objective(student, teacher, core.make_plan(rows, arm))
            loss.backward()
            results[arm] = gradients(student)
            self.assertEqual(previous.state_records(student), before)
            self.assertGreater(float(results[arm].abs().sum()), 0.)
            self.assertEqual(parts["direction"], "CANDIDATE_TO_FIXED_CYCLE")
        torch.testing.assert_close(results["B"], results["A"] * 2, rtol=2e-5, atol=2e-8)
        self.assertGreater(float((results["C"] - results["B"]).abs().max()), 1e-6)

    def test_length_metrics_keep_caps_full_denominators_and_matching_prompts(self):
        rows = core.make_rows("dev")
        base = [{"sampleId": r["sampleId"], "language": r["language"], "cell": ":".join(map(str, core.cell(r))),
                 "bodyLength": 32, "emittedTokens": 32, "eos": False, "capped": True, "tokens": [1] * 32} for r in rows]
        result = worker.length_summary(base)
        self.assertEqual(result["all"]["prompts"], 36)
        self.assertEqual(result["all"]["capRate"], 1.)
        self.assertEqual(worker.length_comparison(base, base)["all"]["wasserstein1"], 0.)
        changed = copy.deepcopy(base)
        changed[0].update(bodyLength=0, emittedTokens=1, eos=True, capped=False, tokens=[15])
        comparison = worker.length_comparison(changed, base)
        self.assertAlmostEqual(comparison["all"]["wasserstein1"], 32 / 36)
        self.assertAlmostEqual(comparison["all"]["normalizedWasserstein1"], 1 / 36)
        self.assertEqual(comparison["all"]["prompts"], 36)
        with self.assertRaisesRegex(ValueError, "LENGTH_ALIGNMENT"):
            worker.length_comparison(changed[:-1], base)


class ConsumerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        previous.configure_cpu()
        previous.check_temp()

    def test_three_once_updates_actual_absorption_and_separate_process_reload(self):
        root = previous.external_path(os.environ["LB_REPLAY_MICRO_EVIDENCE_ROOT"])
        self.assertTrue((root / "INDEX.json").is_file())
        folder = root / "micro-run"
        self.assertFalse(folder.exists(), "Do not replay a consumed or failed micro run")
        report = worker.run("micro", folder)
        self.assertEqual((report["attemptedUpdates"], report["completedUpdates"]), (3, 3))
        self.assertEqual(report["quality"], "QUALITY_NOT_EVALUATED")
        self.assertEqual(report["originalTrainAdapter"], "NOT_CONNECTED")
        self.assertEqual(report["exposures"]["attendedTokens"], 666)
        self.assertEqual(len({r["trainedStateDigest"] for r in report["arms"]}), 3)
        for arm in report["arms"]:
            saved = previous.read_json(folder / arm["checkpoint"], report["files"][arm["checkpoint"]])
            self.assertEqual(saved["master"]["dtype"], "torch.float32")
            self.assertEqual(saved["serving"]["dtype"], "torch.bfloat16")
            self.assertEqual(saved["probes"]["serving"]["forwardDtype"], "torch.bfloat16")
            self.assertEqual(saved["probes"]["serving"]["all"]["samples"], 36)
        receipt_hash = previous.sha((folder / "receipt.json").read_bytes())
        output = root / "cold-reload.json"
        command = [sys.executable, "-I", "-B", str(Path(worker.__file__).resolve()), "reload",
                   "--run", str(folder), "--receipt-sha256", receipt_hash, "--output", str(output)]
        with (root / "reload.stdout.log").open("xb") as stdout, (root / "reload.stderr.log").open("xb") as stderr:
            result = subprocess.run(command, stdout=stdout, stderr=stderr, timeout=600, check=False)
        previous.write_json(root / "reload-process.json", {"exitCode": result.returncode, "optimizerUpdates": 0})
        self.assertEqual(result.returncode, 0, "Read preserved cold-reload logs; do not rerun training")
        reloaded = previous.read_json(output)
        self.assertEqual(reloaded["status"], "COLD_RELOAD_MATCH")
        self.assertEqual((reloaded["checkpoints"], reloaded["optimizerUpdates"]), (3, 0))
        previous.write_json(root / "micro-result.json", {"status": "THREE_UPDATE_MECHANISM_PASS",
                            "attemptedUpdates": 3, "completedUpdates": 3, "coldReload": reloaded,
                            "receiptSha256": receipt_hash, "quality": "QUALITY_NOT_EVALUATED",
                            "formal288": "NOT_RUN", "GPU": "NOT_RUN"})


if __name__ == "__main__":
    unittest.main()
