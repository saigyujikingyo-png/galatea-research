"""Mechanism checks only; the two preregistered 64-step runs are separate CLI calls."""
import copy
import math
import unittest

import torch

import kl_anchor_reference as ref


class KlReferenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        ref.configure()
        cls.frozen = ref.make_input()

    def models(self):
        return (ref.load_model(self.frozen["initialState"], True),
                ref.load_model(self.frozen["cycleTeacherState"]))

    def test_identical_condition_exact_zero_and_independent_two_symbol_oracle(self):
        p = torch.tensor([[math.log(.75), math.log(.25)]])
        same = p.clone().requires_grad_()
        zero = ref.forward_kl(p, same).sum()
        self.assertEqual(float(zero.detach()), 0.0)
        self.assertTrue(torch.equal(torch.autograd.grad(zero, same)[0], torch.zeros_like(same)))
        q = torch.tensor([[math.log(.5), math.log(.5)]], requires_grad=True)
        forward = ref.forward_kl(p, q).sum()
        self.assertAlmostEqual(float(forward.detach()), 0.13081203594113697, delta=1e-10)
        self.assertAlmostEqual(float(ref.forward_kl(q.detach(), p)), 0.14384103622589042, delta=1e-10)
        gradient = torch.autograd.grad(.15 * forward, q)[0]
        self.assertLessEqual(float((gradient - torch.tensor([[-.0375, .0375]])).abs().max()), 1e-10)
        # T^2 convention yields dL/dz = weight * T * (q_T - p_T).
        q2 = q.detach().clone().requires_grad_()
        actual = torch.autograd.grad(.15 * ref.forward_kl(p, q2, 2).sum(), q2)[0]
        expected = .3 * (torch.softmax(q2.detach() / 2, -1) - torch.softmax(p / 2, -1))
        self.assertLessEqual(float((actual - expected).abs().max()), 1e-10)

    def test_causal_completion_alignment_and_context_difference(self):
        student, teacher = self.models()
        row = self.frozen["rows"][0]
        q = ref.completion_logits(student, row["studentPrefixIds"], row["completionIds"])
        for position in range(4):
            expected = student(row["studentPrefixIds"] + row["completionIds"][:position])[-1]
            self.assertTrue(torch.equal(q[position], expected))
        p = ref.completion_logits(teacher, row["teacherPrefixIds"], row["completionIds"], False)
        self.assertGreater(float(ref.forward_kl(p, q).sum().detach()), 0)
        same = ref.completion_logits(teacher, row["studentPrefixIds"], row["completionIds"], False)
        self.assertTrue(torch.equal(ref.forward_kl(same, q), torch.zeros(4)))
        same_gradient = torch.autograd.grad(ref.forward_kl(same, q).sum(), q)[0]
        self.assertTrue(torch.equal(same_gradient, torch.zeros_like(q)))
        changed = row["completionIds"].copy()
        changed[0] = (changed[0] + 1) % 16
        changed_logits = ref.completion_logits(student, row["studentPrefixIds"], changed)
        self.assertTrue(torch.equal(q[0], changed_logits[0]))
        self.assertFalse(torch.equal(q[1], changed_logits[1]))

    def test_dream_ce_zero_but_dream_kl_updates_current_adapter(self):
        student, teacher = self.models()
        with torch.no_grad():
            student.adapter_b.fill_(.1)
        row = self.frozen["rows"][6]
        frozen = ref.digest(ref.frozen_parameters(student))
        teacher_before = ref.digest(ref.state_records(teacher))
        before = student.adapter_b.detach().clone()
        ce, kl, logits = ref.loss_parts(student, teacher, row)
        self.assertEqual(float(ce.detach()), 0)
        self.assertTrue(torch.equal(torch.autograd.grad(ce, logits, retain_graph=True)[0], torch.zeros_like(logits)))
        kl_gradient = torch.autograd.grad(kl, logits, retain_graph=True)[0]
        self.assertGreater(float(kl_gradient.abs().max()), 0)
        optimizer = torch.optim.SGD([student.adapter_a, student.adapter_b], lr=.05, foreach=False)
        (ce + kl).backward()
        optimizer.step()
        self.assertFalse(torch.equal(student.adapter_b, before))
        self.assertEqual(ref.digest(ref.frozen_parameters(student)), frozen)
        self.assertEqual(ref.digest(ref.state_records(teacher)), teacher_before)
        self.assertTrue(all(p.grad is None for p in teacher.parameters()))

    def test_new_style_and_ce_replay_identity_have_positive_ce_gradients(self):
        student, teacher = self.models()
        ce_plan = ref.make_input("CE")
        ref.validate_input(ce_plan)
        for index in (0, 3):
            row = ce_plan["rows"][index]
            self.assertIn(row["familyId"], ("synthetic-style", "synthetic-identity"))
            ce, kl, logits = ref.loss_parts(student, teacher, row)
            self.assertGreater(float(ce.detach()), 0)
            if row["kind"] == "REPLAY":
                self.assertEqual(float(kl.detach()), 0)
            gradient = torch.autograd.grad(ce, logits)[0]
            self.assertTrue(all(float(position.abs().max()) > 0 for position in gradient))

    def test_only_current_adapter_is_disabled_and_teacher_storage_is_independent(self):
        student, teacher = self.models()
        for name, value in teacher.named_parameters():
            self.assertFalse(value.requires_grad)
            self.assertNotEqual(value.data_ptr(), dict(student.named_parameters())[name].data_ptr())
        prefix = [0, 1, 4, 10]
        before = teacher(prefix, False).detach().clone()
        bare = copy.deepcopy(teacher)
        with torch.no_grad():
            bare.old_plastic.zero_()
            student.adapter_b.fill_(.3)
        self.assertFalse(torch.equal(before, bare(prefix, False)))
        self.assertTrue(torch.equal(before, teacher(prefix, False)))
        self.assertTrue(torch.equal(before, student(prefix, False)))
        self.assertFalse(torch.equal(before, student(prefix, True)))

    def test_four_reverse_kl_groups_counts_and_distinct_night_anchor(self):
        student, teacher = self.models()
        night = ref.load_model(self.frozen["nightAuditState"])
        audits = ref.audit_all(student, teacher, night, self.frozen)
        self.assertEqual(set(audits), set(ref.GROUPS))
        for group in audits.values():
            self.assertEqual(group["cycle"]["sum"], 0)
            self.assertGreater(group["night"]["sum"], 0)
            for metric in group.values():
                self.assertEqual(metric["sampleCount"], 3)
                self.assertEqual(metric["tokenCount"], 12)
                self.assertEqual(metric["direction"], "CANDIDATE_TO_ANCHOR")
                self.assertEqual(metric["temperature"], 1)
                self.assertEqual(metric["tokenMean"], metric["sum"] / 12)
                self.assertTrue(all(x["tokenCount"] == 4 for x in metric["languages"].values()))
        changed = copy.deepcopy(self.frozen)
        del changed["audits"]["general"]
        unknown = ref.audit_all(student, teacher, night, changed)["general"]["cycle"]
        self.assertEqual(unknown["status"], "UNKNOWN")
        self.assertNotIn("tokenMean", unknown)
        malformed = [{"sampleId": "incomplete"}]
        self.assertEqual(ref.audit_group(student, teacher, malformed, "reference")["status"], "UNKNOWN")
        for invalid in (1, "group", {"rows": []}):
            self.assertEqual(ref.audit_group(student, teacher, invalid, "reference")["status"], "UNKNOWN")
        for invalid_catalog in (None, 1, "groups", []):
            changed["audits"] = invalid_catalog
            unknown_groups = ref.audit_all(student, teacher, night, changed)
            self.assertTrue(all(metric["status"] == "UNKNOWN"
                                for group in unknown_groups.values() for metric in group.values()))

    def test_input_binding_rejects_dream_ce_and_on_policy(self):
        ref.validate_input(self.frozen)
        for key in ("dream-ce", "on-policy", "row-bytes", "vocabulary"):
            changed = copy.deepcopy(self.frozen)
            if key == "dream-ce":
                row = changed["rows"][6]
                row["ceMask"] = [1] * 4
                row["rowDigest"] = ref.digest({k: v for k, v in row.items() if k != "rowDigest"})
                changed["rowsDigest"] = ref.digest(changed["rows"])
            elif key == "on-policy":
                changed["config"]["lambdaOnPolicy"] = .5
            elif key == "vocabulary":
                changed["vocabularyDigest"] = "0" * 64
            else:
                changed["rows"][0]["completionIds"][0] = 0
            changed["inputDigest"] = ref.digest({k: v for k, v in changed.items() if k != "inputDigest"})
            with self.subTest(key=key), self.assertRaises(ValueError):
                ref.validate_input(changed)

    def test_frozen_preparation_and_tensor_roundtrip(self):
        other = ref.make_input()
        self.assertEqual(ref.canonical(other), ref.canonical(self.frozen))
        # This check verifies the preparer; A/B consume one saved input, never call it.
        model = ref.load_model(self.frozen["initialState"])
        self.assertEqual(ref.state_records(model), self.frozen["initialState"])
        self.assertNotEqual(self.frozen["cycleTeacherDigest"], self.frozen["nightAuditAnchorDigest"])
        self.assertEqual(sum(sum(r["responseMask"]) for r in self.frozen["rows"]), 36)
        self.assertEqual(sum(sum(r["ceMask"]) for r in self.frozen["rows"]), 12)
        self.assertFalse(torch.cuda.is_initialized())


if __name__ == "__main__":
    unittest.main(verbosity=2)
