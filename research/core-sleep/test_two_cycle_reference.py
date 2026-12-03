"""New task/fold/progression checks only; never run the 512-step warmup or matrix."""
import copy
import io
from pathlib import Path
import tempfile
import time
import unittest
from unittest import mock

import torch

import two_cycle_reference as experiment
import two_cycle_tasks as tasks
from kl_anchor_reference import state_records, tensor_record


class TwoCycleTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        experiment.configure_cpu()
        cls.data = tasks.build_data()
        cls.probes = sum((cls.data["fit"][task] for task in tasks.TASKS), [])

    def test_support_v2_registration_and_legacy_data_are_distinct(self):
        legacy = tasks.build_data()
        self.assertEqual(tasks.digest(legacy), "b5b26aa29c20b75a6662da41424bc5fd2acb41bd6a25d49c29737621544262de")
        data = tasks.build_data("support-v2")
        expected_fit = [(0, 0), (0, 1), (1, 0), (0, 2), (2, 0), (0, 3), (3, 0), (1, 1)]
        expected_dev = [(x, y) for x in range(4) for y in range(4) if (x, y) not in expected_fit]
        for task in tasks.TASKS:
            fit, dev = data["fit"][task], data["development"][task]
            self.assertEqual([(row["x"], row["y"]) for row in fit], expected_fit)
            self.assertEqual([(row["x"], row["y"]) for row in dev], expected_dev)
            fit_families = {row["familyId"] for row in fit}
            dev_families = {row["familyId"] for row in dev}
            self.assertEqual((len(fit_families), len(dev_families)), (5, 5))
            self.assertFalse(fit_families & dev_families)
        self.assertEqual(sum(x != 2 * (x // 2) + y % 2 for x, y in expected_fit), 4)
        for cycle in (1, 2):
            rows = tasks.batch_rows(data, cycle)
            self.assertEqual(sum(len(row["completionIds"]) for row, _ in rows), 48)
            self.assertEqual(sum(2 for _, ce in rows if ce), 16)
            self.assertTrue(all(row["familyId"] in dev_families
                                for group in tasks.audit_rows(data, cycle).values() for row in group))
        v1, v2 = tasks.make_manifest(), tasks.make_manifest("support-v2")
        self.assertEqual(v1["plan"], v2["plan"])
        self.assertEqual(v1["version"], 1)
        self.assertNotIn("namespace", v1)
        self.assertEqual(v2["version"], 2)
        self.assertEqual(v2["namespace"], "SUPPORT_DIAGNOSTIC_V2")
        tasks.validate_manifest(v1)
        tasks.validate_manifest(v2)
        changed = copy.deepcopy(v2)
        changed["namespace"] = "PARITY_V1"
        with self.assertRaises(ValueError):
            tasks.validate_manifest(changed)

    def test_initial_snapshot_observes_six_base_updates_without_mutating_state(self):
        model = experiment.initial_model()
        before = state_records(model)
        rng = tensor_record(torch.get_rng_state())
        initial = experiment.initial_state_evidence(model, "support-v2-mechanism")
        self.assertEqual(initial["model"], before)
        self.assertEqual(initial["initialStateDigest"], tasks.digest(before))
        self.assertEqual(set(initial["baseParameterDigests"]), set(experiment.BASE_NAMES))
        self.assertEqual(state_records(model), before)
        self.assertEqual(tensor_record(torch.get_rng_state()), rng)
        unchanged = experiment.base_update_evidence(initial, model)
        self.assertFalse(unchanged["anyBaseParameterChanged"])
        optimizer = experiment.optimizer_for(model, experiment.BASE_NAMES)
        loss = experiment.training_loss(model, [(row, True) for row in tasks.build_data("support-v2")["fit"]["O"]])
        loss.backward()
        optimizer.step()
        after, rng_after = state_records(model), tensor_record(torch.get_rng_state())
        evidence = experiment.base_update_evidence(initial, model)
        self.assertTrue(evidence["baseParameters"]["output_weight"]["bytesChanged"])
        self.assertGreater(evidence["baseParameters"]["output_weight"]["l2Change"], 0)
        self.assertEqual(evidence["baseParameters"]["output_weight"]["afterDigest"], tasks.digest(after["output_weight"]))
        self.assertEqual(state_records(model), after)
        self.assertEqual(tensor_record(torch.get_rng_state()), rng_after)
        self.assertEqual(evidence["use"], "UPDATE_OBSERVATION_ONLY_NOT_A_LEARNING_GATE")

    def test_family_isolation_complete_orientations_and_budget(self):
        fit_families, dev_families = set(), set()
        for task in tasks.TASKS:
            fit, dev = self.data["fit"][task], self.data["development"][task]
            self.assertEqual((len(fit), len(dev)), (8, 8))
            self.assertEqual(len({row["familyId"] for row in fit}), 6)
            self.assertEqual(len({row["familyId"] for row in dev}), 4)
            fit_families.update(row["familyId"] for row in fit)
            dev_families.update(row["familyId"] for row in dev)
            self.assertEqual({row["x"] for row in fit}, {0, 1, 2, 3})
            self.assertEqual({row["y"] for row in fit}, {0, 1, 2, 3})
        self.assertFalse(fit_families & dev_families)
        for cycle in (1, 2):
            rows = tasks.batch_rows(self.data, cycle)
            self.assertEqual(len(rows), 24)
            self.assertEqual(sum(len(row["completionIds"]) for row, _ in rows), 48)
            self.assertEqual(sum(2 for _, ce in rows if ce), 16)
            self.assertTrue(all(row["familyId"] in fit_families for row, _ in rows))
            self.assertTrue(all(row["familyId"] in dev_families
                                for group in tasks.audit_rows(self.data, cycle).values() for row in group))
        c2_replay = [row for row, ce in tasks.batch_rows(self.data, 2) if not ce and row["task"] == "N1"]
        self.assertEqual(len(c2_replay), 8)
        self.assertTrue(any(row["x"] != row["y"] for row in c2_replay))

    def test_actual_base_step_then_fold_and_teacher_progression(self):
        model = experiment.initial_model()
        before = state_records(model)
        optimizer = experiment.optimizer_for(model, experiment.BASE_NAMES)
        loss = experiment.training_loss(model, [(row, True) for row in self.data["fit"]["O"]])
        loss.backward()
        optimizer.step()
        self.assertNotEqual(before["output_weight"], state_records(model)["output_weight"])
        for name in ("old_plastic", "adapter_a", "adapter_b"):
            self.assertEqual(before[name], state_records(model)[name])
        self.assertEqual(int(torch.count_nonzero(model.old_plastic)), 0)
        night = experiment.snapshot_teacher(model)
        night_before = state_records(night)
        experiment.reset_adapter(model, 2337)
        teacher = experiment.snapshot_teacher(model)
        optimizer = experiment.optimizer_for(model, experiment.ADAPTER_NAMES)
        loss = experiment.training_loss(model, tasks.batch_rows(self.data, 1), teacher, .15)
        loss.backward()
        optimizer.step()
        folded = experiment.fold(model, self.probes, next_seed=3337)
        self.assertGreater(folded["nonzeroDeltaElements"], 0)
        self.assertLessEqual(folded["maxLogitError"], 1e-12)
        teacher2 = experiment.snapshot_teacher(model)
        self.assertEqual(experiment.effective_digest(teacher2), experiment.effective_digest(model))
        self.assertNotEqual(experiment.effective_digest(teacher2), experiment.effective_digest(night))
        self.assertEqual(state_records(night), night_before)
        self.assertFalse(any(p.requires_grad for p in teacher2.parameters()))
        self.assertGreater(int(torch.count_nonzero(model.adapter_a)), 0)
        self.assertEqual(int(torch.count_nonzero(model.adapter_b)), 0)
        self.assertTrue(torch.equal(model([0, 2, 6, 4, 7]), teacher2([0, 2, 6, 4, 7], False)))
        fresh_optimizer = experiment.optimizer_for(model, experiment.ADAPTER_NAMES)
        self.assertEqual(fresh_optimizer.state_dict()["state"], {})

    def test_checkpoint_reconstructs_new_model_and_does_not_reapply_delta(self):
        model = experiment.initial_model()
        experiment.reset_adapter(model, 2337)
        with torch.no_grad():
            model.adapter_b.fill_(.05)
        experiment.fold(model, self.probes, next_seed=3337)
        optimizer = experiment.optimizer_for(model, experiment.ADAPTER_NAMES)
        checkpoint = experiment.checkpoint(model, optimizer, experiment.ADAPTER_NAMES, "C1", 1,
                                           "mechanism-only", self.probes, [1.0])
        # Preserve this bounded scratch checkpoint even if a check fails.
        root = Path(tempfile.mkdtemp(prefix="two-cycle-checkpoint-"))
        path = root / "checkpoint.json"
        experiment.write_json(path, checkpoint)
        loaded, _ = experiment.reload_checkpoint(path, self.probes, "mechanism-only")
        self.assertEqual(state_records(loaded), state_records(model))
        self.assertNotEqual(loaded.old_plastic.data_ptr(), model.old_plastic.data_ptr())
        self.assertEqual(int(torch.count_nonzero(loaded.adapter_b)), 0)
        with self.assertRaises(ValueError):
            experiment.reload_checkpoint(path, self.probes, "wrong-input")

    def test_quality_gates_require_correct_answers_not_end_or_loss(self):
        rows = self.data["development"]["O"]
        truth = {row["sampleId"]: row["completionIds"] for row in rows}
        perfect = tasks.score_predictions(rows, truth)
        wrong = tasks.score_predictions(rows, {key: [0, 5] for key in truth})
        self.assertEqual(wrong["endCorrect"], 8)
        self.assertEqual(wrong["answerCorrect"], 0)
        self.assertFalse(tasks.old_skill_gate(perfect, wrong))
        self.assertTrue(tasks.old_skill_gate(perfect, perfect))
        self.assertEqual(tasks.learning_gate(wrong, perfect)["status"], "PASS")
        self.assertEqual(tasks.learning_gate(wrong, wrong)["status"], "NOT_LEARNED")
        self.assertEqual(tasks.learning_gate(perfect, perfect)["status"], "CEILING_LIMITED")

    def test_newly_correct_items_do_not_cancel_forgetting(self):
        before = dict(correctAnswerIds=["a", "b", "c"])
        after = dict(correctAnswerIds=["b", "c", "d"])
        result = tasks.forgetting(before, after)
        self.assertEqual(result["lost"], ["a"])
        self.assertEqual(result["newlyCorrect"], ["d"])
        self.assertEqual(result["lostCount"], 1)
        self.assertEqual(tasks.forgetting(before, after, ["b", "c"])["lostCount"], 0)
        self.assertEqual(tasks.forgetting(before, after, [])["status"], "UNKNOWN")

    def test_hypotheses_are_separate_and_require_common_cohort(self):
        def metric(count):
            return dict(answerCorrect=count, sequenceCorrect=count,
                        correctAnswerIds=[f"id{i}" for i in range(count)])
        c0 = {task: metric(8 if task == "O" else 0) for task in tasks.TASKS}
        arms = {}
        for arm, old_count, n1_count in (("rolling", 8, 7), ("fixed-night", 8, 5), ("noKL", 7, 6)):
            arms[arm] = dict(cycles={
                "1": dict(newSkill=dict(status="PASS"), development=dict(O=metric(8), N1=metric(7), N2=metric(0))),
                "2": dict(newSkill=dict(status="PASS"), development=dict(O=metric(old_count), N1=metric(n1_count), N2=metric(7)))})
        result = tasks.compare_hypotheses(c0, arms)
        self.assertEqual(result["H1"]["status"], "SUPPORTED_ON_THIS_FIXTURE")
        self.assertEqual(result["H2"]["status"], "SUPPORTED_ON_THIS_FIXTURE")
        changed = copy.deepcopy(arms)
        changed["noKL"]["cycles"]["1"]["development"]["N1"] = metric(5)
        self.assertEqual(tasks.compare_hypotheses(c0, changed)["H2"]["status"], "UNINFORMATIVE")
        changed["rolling"]["cycles"]["2"]["newSkill"]["status"] = "NOT_LEARNED"
        self.assertEqual(tasks.compare_hypotheses(c0, changed)["H1"]["status"], "NOT_SUPPORTED")

    def test_stage_preparation_clears_prior_updates_and_snapshot(self):
        context = dict(activeStage="noKL-C2", activeArm="noKL", activeCycle=2, completedInStage=256,
                       activeModel=object(), activeOptimizer=object(), stepInFlight=True)
        experiment.enter_stage(context, "fixed-night-C1-prepare", "fixed-night", 1)
        self.assertEqual(context["activeArm"], "fixed-night")
        self.assertEqual(context["activeStage"], "fixed-night-C1-prepare")
        self.assertEqual(context["completedInStage"], 0)
        self.assertFalse(context["stepInFlight"])
        self.assertNotIn("activeModel", context)
        self.assertNotIn("activeOptimizer", context)
        experiment.enter_stage(context, "fixed-night-C2-prepare", "fixed-night", 2)
        self.assertEqual(context["completedInStage"], 0)
        self.assertEqual(experiment.worker_deadline(1000.), 995.)
        with self.assertRaises(TimeoutError):
            experiment.check_time(dict(deadline=time.monotonic() - 1))

    def test_nonfinite_gradient_and_last_update_have_different_counts(self):
        def context():
            root = Path(tempfile.mkdtemp(prefix="two-cycle-nonfinite-"))
            value = dict(start=time.monotonic(), deadline=time.monotonic() + 30,
                         output=root, trace=io.StringIO())
            experiment.enter_stage(value, "controlled-fault")
            return value
        model = experiment.initial_model()
        experiment.reset_adapter(model, 2337)
        optimizer = experiment.optimizer_for(model, experiment.ADAPTER_NAMES)
        with torch.no_grad():
            model.adapter_a[0, 0] = 0
        before_step = context()
        with mock.patch.object(experiment, "training_loss", side_effect=lambda *args: torch.sqrt(model.adapter_a[0, 0])):
            with self.assertRaisesRegex(RuntimeError, "gradient before step"):
                experiment.optimize(model, optimizer, [], 1, None, 0, "gradient-fault", before_step)
        self.assertEqual(before_step["completedInStage"], 0)
        self.assertFalse(before_step["stepInFlight"])
        model = experiment.initial_model()
        experiment.reset_adapter(model, 2337)
        optimizer = experiment.optimizer_for(model, experiment.ADAPTER_NAMES)
        def injected_step():
            with torch.no_grad():
                model.adapter_b[0, 0] = float("inf")
        after_step = context()
        with mock.patch.object(experiment, "training_loss", side_effect=lambda *args: model.adapter_a.sum() * 0 + 1):
            with mock.patch.object(optimizer, "step", side_effect=injected_step):
                with self.assertRaisesRegex(RuntimeError, "parameters after completed step"):
                    experiment.optimize(model, optimizer, [], 1, None, 0, "parameter-fault", after_step)
        self.assertEqual(after_step["completedInStage"], 1)
        self.assertFalse(after_step["stepInFlight"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
