"""Small synthetic mechanisms only: never invoke run() or a 512-update cell."""
import copy
import io
import json
from pathlib import Path
import tempfile
import time
import unittest
from unittest import mock

import torch

import memory_mechanism_reference as experiment
import memory_mechanism_tasks as tasks
from kl_anchor_reference import state_records, tensor_record


class MemoryMechanismTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        experiment.configure_cpu()
        cls.data = tasks.build_data()

    def context(self, directory):
        context = dict(output=Path(directory), start=time.monotonic(), deadline=time.monotonic() + 60,
                       trace=io.StringIO())
        experiment.begin_stage(context, "small-check", "synthetic")
        return context

    def test_registration_family_closure_and_exact_exposures(self):
        fit_union = set()
        for support, fit in self.data["fit"].items():
            self.assertEqual(len(fit["rows"]), 32)
            for batch in fit["batches"]:
                self.assertEqual(sorted(r["x"] for r in batch), list(range(8)))
                self.assertEqual(sorted(r["y"] for r in batch), list(range(8)))
            schedule = [r for i in range(512) for r in fit["batches"][i % 4]]
            self.assertEqual(sum(len(r["completionIds"]) for r in schedule), 8192)
            self.assertEqual(sum(len(r["prefixIds"]) + 1 for r in schedule), 28672)
            fit_union |= {r["familyId"] for r in fit["rows"]}
            token_ids = {token for r in schedule for token in r["prefixIds"] + r["completionIds"][:-1]}
            self.assertEqual(token_ids, {0, 4, 22, *range(6, 22)})
            self.assertEqual(len(token_ids), 19)
            for x in range(8):
                parity = {r["y"] % 2 for r in fit["rows"] if r["x"] == x}
                self.assertEqual(parity, {0, 1} if support == "crossed" else {1 - x % 2})
        seen = set(fit_union)
        for role in ("gate", "calibration", "probe"):
            families = {r["familyId"] for rows in self.data[role].values() for r in rows}
            self.assertFalse(seen & families)
            seen |= families
            for rows in self.data[role].values():
                self.assertEqual({r["x"] for r in rows}, set(range(8)))
                self.assertTrue(all(max(r["x"], r["y"]) >= 4 for r in rows))
                self.assertTrue(all(r["completionIds"] == [14 + r["x"], 5] for r in rows))
        manifest = tasks.make_manifest()
        tasks.validate_manifest(manifest)
        for key in ("steps", "ridgeLambda", "seed"):
            changed = copy.deepcopy(manifest)
            changed["plan"][key] += 1
            with self.assertRaises(ValueError):
                tasks.validate_manifest(changed)
        self.assertEqual(tasks.cell_order(), [(k, s) for k in tasks.KINDS for s in tasks.SUPPORTS])

    def test_three_cells_shared_initial_state_and_exact_operator_controls(self):
        rng = tensor_record(torch.get_rng_state())
        models = [experiment.MemoryCell(k) for k in tasks.KINDS]
        self.assertEqual(tensor_record(torch.get_rng_state()), rng)
        records = state_records(models[0])
        for model in models:
            self.assertEqual(state_records(model), records)
            self.assertEqual(sum(p.numel() for p in model.parameters()), 1400)
        embedding = torch.linspace(-.3, .4, 8)
        hidden = torch.linspace(-.4, .6, 16)
        with torch.no_grad():
            model = models[0]
            candidate = torch.tanh(model.input_weight @ embedding + model.recurrent @ hidden + model.bias)
            q = model.aux_input @ embedding + model.aux_recurrent @ hidden + model.aux_bias
            dual = (candidate + torch.tanh(q)) / 2
            gate = torch.sigmoid(q)
            expected = [dual, .5 * hidden + .5 * dual, gate * hidden + (1 - gate) * candidate]
            for model, value in zip(models, expected):
                self.assertTrue(torch.equal(model.step(embedding, hidden)[0], value))
            learned = models[2]
            with self.assertRaises(ValueError):
                learned.step(embedding, hidden, "drop_carry_term")
            experiment.freeze(learned)
            dropped = learned.step(embedding, hidden, "drop_carry_term")[0]
            self.assertTrue(torch.equal(dropped, (1 - gate) * candidate))
            self.assertFalse(torch.equal(dropped, candidate))
            fixed = learned.step(embedding, hidden, torch.full((16,), .25))[0]
            self.assertTrue(torch.equal(fixed, .25 * hidden + .75 * candidate))
            with self.assertRaises(ValueError):
                learned.step(embedding, hidden, torch.full((16,), 2.))

    def test_response_alignment_and_three_single_updates(self):
        rows = self.data["fit"]["crossed"]["batches"][0]
        unused = sorted(set(range(24)) - {0, 4, 22, *range(6, 22)})
        with tempfile.TemporaryDirectory() as directory:
            for kind in tasks.KINDS:
                model = experiment.MemoryCell(kind)
                before = state_records(model)
                optimizer = experiment.optimizer_for(model)
                item = rows[0]
                one = model(item["prefixIds"] + [14])
                two = model(item["prefixIds"] + [15])
                self.assertTrue(torch.equal(one[-2], two[-2]))
                self.assertFalse(torch.equal(one[-1], two[-1]))
                manual = sum(-torch.log_softmax(model(r["prefixIds"] + r["completionIds"][:-1])[-2:], -1)
                             .gather(1, torch.tensor(r["completionIds"])[:, None]).sum() for r in rows) / 16
                self.assertTrue(torch.equal(experiment.training_loss(model, rows), manual))
                context = self.context(directory)
                loss = experiment.one_update(model, optimizer, rows, context)
                self.assertTrue(torch.isfinite(torch.tensor(loss)))
                self.assertEqual(context["completedUpdates"], 1)
                self.assertFalse(context["stepInFlight"])
                self.assertFalse(torch.count_nonzero(model.embedding.grad[unused]))
                self.assertGreater(float(model.aux_input.grad.abs().sum()), 0)
                self.assertGreater(float(model.aux_recurrent.grad.abs().sum()), 0)
                self.assertNotEqual(state_records(model), before)
                path = Path(directory) / (kind + ".json")
                saved = experiment.checkpoint(model, optimizer, 1, "small-only", tasks.digest(before), [loss])
                experiment.write_json(path, saved)
                restored, _, reread = experiment.reload_checkpoint(path, "small-only")
                self.assertEqual(saved, reread)
                self.assertTrue(torch.equal(model(item["prefixIds"]), restored(item["prefixIds"])))
                with self.assertRaises(ValueError):
                    experiment.reload_checkpoint(path, "different-input")

    def test_readout_known_signal_and_quality_gate_are_separate(self):
        cal, probe = self.data["calibration"]["1"], self.data["probe"]["1"]
        cal_features = torch.eye(16)[[r["x"] for r in cal]]
        probe_features = torch.eye(16)[[r["x"] for r in probe]]
        for classes in (8, 2):
            labels = [r["x"] if classes == 8 else r["x"] % 2 for r in cal]
            targets = [r["x"] if classes == 8 else r["x"] % 2 for r in probe]
            fitted = experiment.ridge_fit(cal_features, labels, classes)
            score = experiment.ridge_score(fitted, probe_features, targets, classes)
            self.assertEqual(score["correct"], 12)
            self.assertEqual(score["macroAccuracy"], 1)
            failed = experiment.ridge_score(torch.zeros_like(fitted), probe_features, targets, classes)
            self.assertEqual(failed["interpretation"], "UNIDENTIFIED")
            features = torch.cat((cal_features, torch.ones((10, 1))), 1)
            residual = features @ fitted - torch.eye(classes)[labels]
            penalty_gradient = fitted.clone() * .001
            penalty_gradient[-1] = 0
            self.assertLess(float((features.T @ residual / 10 + penalty_gradient).abs().max()), 1e-12)
        def perfect(rows):
            return tasks.score(rows, {r["sampleId"]: r["completionIds"] for r in rows})
        fit = perfect(self.data["fit"]["crossed"]["rows"])
        dev = {d: perfect(rows) for d, rows in self.data["gate"].items()}
        self.assertTrue(tasks.old_skill_gate(fit, dev))
        dev["3"]["sequenceCorrect"] = 7
        self.assertFalse(tasks.old_skill_gate(fit, dev))

    def test_frozen_observers_sham_and_ood_do_not_change_training_state(self):
        model = experiment.MemoryCell("learned_gate")
        optimizer = experiment.optimizer_for(model)
        experiment.freeze(model)
        before, rng, opt = state_records(model), tensor_record(torch.get_rng_state()), copy.deepcopy(optimizer.state_dict())
        output = experiment.observe(model, self.data)
        self.assertEqual(before, state_records(model))
        self.assertEqual(rng, tensor_record(torch.get_rng_state()))
        self.assertEqual(opt, optimizer.state_dict())
        self.assertTrue(all(p.grad is None and not p.requires_grad for p in model.parameters()))
        self.assertEqual(output["ood7"]["interventions"], "NOT_RUN")
        self.assertEqual(output["ood7"]["fittedReadouts"], "NOT_RUN")
        for delay in ("1", "3"):
            observed = output["delays"][delay]
            self.assertEqual(observed["native"], observed["interventions"]["sham"]["behavior"])
            self.assertEqual(observed["readout"], observed["interventions"]["sham"]["readout"])
            self.assertEqual(len(observed["calibrationGateMeans"]), int(delay) + 1)
            self.assertEqual(len(observed["contrasts"]), 4)
        model.train()
        with self.assertRaises(ValueError):
            experiment.observe(model, self.data)

    def test_partial_observations_and_unknown_failure_receipts(self):
        result = dict(warmup={"status": "NOT_RUN"}, cells={"synthetic": dict(
            status="RUNNING", updates=0, observations="NOT_RUN")})
        context = dict(stage="training", cellId="synthetic", completedUpdates=0, stepInFlight=True)
        experiment.record_failure(result, context, RuntimeError("partial first optimizer step"))
        self.assertEqual(result["warmup"]["status"], "PARTIAL_OR_FAILED")
        self.assertTrue(result["failure"]["inFlightUpdateUnknown"])
        self.assertEqual(result["cells"]["synthetic"]["observations"], "NOT_RUN")
        context.update(stage="observations", completedUpdates=512, stepInFlight=False)
        result["cells"]["synthetic"].update(status="RUNNING", observations="RUNNING", oldSkillGate="ESTABLISHED")
        experiment.record_failure(result, context, TimeoutError("observation deadline"))
        self.assertEqual(result["cells"]["synthetic"]["observations"], "PARTIAL_OR_FAILED")
        self.assertEqual(result["cells"]["synthetic"]["oldSkillGate"], "ESTABLISHED")
        self.assertEqual(result["failure"]["completedUpdates"], 512)
        model = experiment.MemoryCell("learned_gate")
        experiment.freeze(model)
        before, rng = state_records(model), tensor_record(torch.get_rng_state())
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "observations.json"
            def deadline():
                if path.exists() and json.loads(path.read_bytes())["delays"].get("1", {}).get("status") == "COMPLETED":
                    raise TimeoutError("after completed delay1, before delay3")
            with self.assertRaises(TimeoutError):
                experiment.observe(model, self.data, deadline,
                                   lambda value: experiment.write_json(path, value, replace=True))
            partial = json.loads(path.read_bytes())
            self.assertEqual(partial["status"], "PARTIAL")
            self.assertEqual(set(partial["delays"]), {"1"})
            self.assertEqual(partial["delays"]["1"]["status"], "COMPLETED")
            self.assertEqual(set(partial["delays"]["1"]["interventions"]), {"sham", "mean_gate", "drop_carry_term"})
            self.assertEqual(partial["delays"]["1"]["native"]["count"], 12)
        self.assertEqual(state_records(model), before)
        self.assertEqual(tensor_record(torch.get_rng_state()), rng)

    def test_failure_accounting_preserves_completed_and_unknown_steps(self):
        rows = self.data["fit"]["shortcut"]["batches"][0]
        with tempfile.TemporaryDirectory() as directory:
            model = experiment.MemoryCell("dual_tanh")
            optimizer = experiment.optimizer_for(model)
            context = self.context(directory)
            with mock.patch.object(experiment, "training_loss", return_value=torch.tensor(float("nan"))):
                with self.assertRaisesRegex(RuntimeError, "Nonfinite loss"):
                    experiment.one_update(model, optimizer, rows, context)
            self.assertEqual(context["completedUpdates"], 0)
            self.assertFalse(context["stepInFlight"])
            hook = model.bias.register_hook(lambda grad: torch.full_like(grad, float("nan")))
            with self.assertRaisesRegex(RuntimeError, "gradient"):
                experiment.one_update(model, optimizer, rows, context)
            hook.remove()
            self.assertEqual(context["completedUpdates"], 0)
            def partial():
                with torch.no_grad():
                    model.bias.add_(1)
                raise RuntimeError("simulated in-flight failure")
            with mock.patch.object(optimizer, "step", side_effect=partial):
                with self.assertRaisesRegex(RuntimeError, "in-flight"):
                    experiment.one_update(model, optimizer, rows, context)
            self.assertTrue(context["stepInFlight"])
            self.assertEqual(context["completedUpdates"], 0)
            context.update(model=model, optimizer=optimizer)
            experiment.begin_stage(context, "next-unstarted", "next")
            self.assertNotIn("model", context)
            self.assertNotIn("optimizer", context)
            self.assertFalse(context["stepInFlight"])
            def nonfinite():
                with torch.no_grad():
                    model.bias[0] = float("inf")
            with mock.patch.object(optimizer, "step", side_effect=nonfinite):
                with self.assertRaisesRegex(RuntimeError, "after completed"):
                    experiment.one_update(model, optimizer, rows, context)
            self.assertEqual(context["completedUpdates"], 1)
            self.assertFalse(context["stepInFlight"])
            self.assertFalse(json.loads(context["trace"].getvalue().splitlines()[-1])["parametersFinite"])
            context["deadline"] = time.monotonic() - 1
            with mock.patch.object(experiment, "training_loss") as loss:
                with self.assertRaises(TimeoutError):
                    experiment.one_update(model, optimizer, rows, context)
                loss.assert_not_called()


if __name__ == "__main__":
    unittest.main()
