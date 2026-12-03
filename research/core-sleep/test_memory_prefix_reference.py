"""Portable small checks only: two new single SGD steps, never formal run()."""
import copy
import hashlib
import io
import json
import math
from pathlib import Path
import tempfile
import time
import unittest
from unittest import mock

import torch

import memory_prefix_reference as experiment
import memory_prefix_tasks as tasks


class PrefixSupervisionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        experiment.base.configure_cpu()
        cls.data = tasks.original.build_data()

    def context(self, directory):
        value = dict(output=Path(directory), start=time.monotonic(), deadline=time.monotonic() + 60,
                     trace=io.StringIO())
        experiment.base.begin_stage(value, "small-check", "synthetic")
        return value

    def perfect(self, rows):
        return tasks.original.score(rows, {r["sampleId"]: r["completionIds"] for r in rows})

    def evaluation(self, support):
        return dict(fit=self.perfect(self.data["fit"][support]["rows"]),
                    development={d: self.perfect(rows) for d, rows in self.data["gate"].items()},
                    oldSkillGate="ESTABLISHED")

    def baseline_fixture(self, root):
        # Entirely synthetic objects, not copied from any real baseline artifact.
        contract = copy.deepcopy(tasks.BASELINE)
        model_records = {"syntheticOnly": dict(shape=[1], dtype="torch.float64", data="0000000000000000")}
        contract["initialStateDigest"] = tasks.digest(model_records)
        prior = tasks.original.make_manifest()
        initial = dict(model=model_records, initialStateDigest=contract["initialStateDigest"],
                       manifestDigest=prior["manifestDigest"])
        result = dict(namespace=tasks.original.NAMESPACE, manifestDigest=prior["manifestDigest"],
                      status="COMPLETED", cells={})
        documents = {"input.json": prior, "matrix/initial-state.json": initial, "matrix/result.json": result}
        for support in tasks.original.SUPPORTS:
            stem = f"matrix/learned_gate/{support}/"
            checkpoint = dict(namespace=tasks.original.NAMESPACE, kind="learned_gate", cursor=512,
                model=model_records, manifestDigest=prior["manifestDigest"], initialStateDigest=contract["initialStateDigest"])
            evaluation = self.evaluation(support)
            documents[stem + "C0.json"] = checkpoint
            documents[stem + "evaluation.json"] = evaluation
            documents[stem + "observations.json"] = dict(status="COMPLETED", syntheticFixture=True)
            result["cells"]["learned_gate/" + support] = dict(status="COMPLETED", updates=512,
                initialStateDigest=contract["initialStateDigest"], checkpointDigest=tasks.digest(checkpoint),
                oldSkillGate=evaluation["oldSkillGate"])
        contract["files"] = {}
        for name, value in documents.items():
            path = Path(root) / name
            path.parent.mkdir(parents=True, exist_ok=True)
            raw = tasks.canonical(value)
            path.write_bytes(raw)
            contract["files"][name] = hashlib.sha256(raw).hexdigest()
        return contract

    def test_exact_losses_prefix_positions_and_gradients(self):
        for delay in (1, 3):
            item = tasks.original.row(3, 6, delay)
            length = len(item["prefixIds"]) + 1
            answer_position = len(item["prefixIds"]) - 1
            for arm in tasks.ARMS:
                logits = torch.zeros((length, 24), requires_grad=True)
                parts = experiment.loss_parts(logits, item, arm)
                self.assertAlmostEqual(float(parts["response"].detach()), math.log(24), places=14)
                self.assertAlmostEqual(float(parts["auxiliary"].detach()), .5 * math.log(24), places=14)
                parts["total"].backward()
                expected = torch.zeros_like(logits)
                weights = {answer_position: 1. if arm == "FINAL_WEIGHT" else .5, answer_position + 1: .5}
                if arm == "PREFIX_CONTENT":
                    weights.update({j: .5 / (delay + 1) for j in range(2, 3 + delay)})
                for position, weight in weights.items():
                    expected[position] = weight / 24
                    expected[position, 5 if position == answer_position + 1 else 17] -= weight
                self.assertLess(float((logits.grad - expected).abs().max()), 1e-14)
                self.assertEqual(int(torch.count_nonzero(logits.grad[:2])), 0)

    def test_single_forward_and_batch_mean_without_l0_training(self):
        rows = [tasks.original.row(0, 1, 1), tasks.original.row(2, 7, 3)]
        values = {tuple(r["prefixIds"] + r["completionIds"][:-1]):
                  torch.sin(torch.arange((len(r["prefixIds"]) + 1) * 24, dtype=torch.float64).reshape(-1, 24))
                  for r in rows}
        class LogitsOnly:
            def __init__(self):
                self.calls = []
            def __call__(self, ids):
                self.calls.append(tuple(ids))
                return values[tuple(ids)]
        for arm in tasks.ARMS:
            model = LogitsOnly()
            actual = experiment.training_loss(model, rows, arm)
            expected_rows = []
            for row in rows:
                raw = values[tuple(row["prefixIds"] + row["completionIds"][:-1])]
                ce = torch.logsumexp(raw, -1) - raw[:, 14 + row["x"]]
                answer_index = len(row["prefixIds"]) - 1
                end = torch.logsumexp(raw[-1], 0) - raw[-1, 5]
                extra = ce[answer_index] if arm == "FINAL_WEIGHT" else sum(ce[j] for j in range(2, 3 + row["delay"])) / (row["delay"] + 1)
                expected_rows.append((ce[answer_index] + end) / 2 + .5 * extra)
            self.assertLess(float((actual - sum(expected_rows) / 2).abs()), 1e-14)
            self.assertEqual(model.calls, list(values))
        untouched = LogitsOnly()
        with self.assertRaises(ValueError):
            experiment.training_loss(untouched, rows, "L0")
        self.assertEqual(untouched.calls, [])

    def test_frozen_registration_and_distinct_auxiliary_counts(self):
        manifest = tasks.make_manifest()
        tasks.validate_manifest(manifest)
        self.assertEqual(manifest["dataDigest"], tasks.BASELINE["dataDigest"])
        self.assertEqual(manifest["data"], self.data)
        self.assertEqual(tasks.cell_order(), [(arm, support) for arm in tasks.ARMS for support in tasks.original.SUPPORTS])
        for arm, support in tasks.cell_order():
            counts = tasks.exposure_counts(arm, support)
            self.assertEqual(counts["responseExposures"], 8192)
            self.assertEqual(counts["inputPositions"], 28672)
            self.assertEqual(counts["additionalLossTerms"], 4096 if arm == "FINAL_WEIGHT" else 12288)
            self.assertEqual(counts["totalLossTerms"], 12288 if arm == "FINAL_WEIGHT" else 20480)
        changed = copy.deepcopy(manifest)
        changed["plan"]["auxiliaryWeight"] = 1
        with self.assertRaises(ValueError):
            tasks.validate_manifest(changed)
        self.assertEqual(tasks.exposure_counts("PREFIX_CONTENT", "shortcut", 1)["additionalLossTerms"], 16)

    def test_baseline_is_byte_only_bound_and_never_new_training(self):
        with tempfile.TemporaryDirectory() as directory:
            contract = self.baseline_fixture(directory)
            before = {name: (Path(directory) / name).read_bytes() for name in contract["files"]}
            with mock.patch.object(tasks, "BASELINE", contract):
                baseline = tasks.load_baseline(directory)
                self.assertEqual(baseline["status"], "REUSED_FROZEN_EVIDENCE")
                self.assertEqual(baseline["zeroNewUpdates"], 0)
                self.assertEqual(baseline["zeroNewInference"], 0)
                self.assertNotIn("torch", vars(tasks))
                for support, cell in baseline["cells"].items():
                    self.assertEqual(cell["sourceCell"]["updates"], 512)
                    self.assertEqual(cell["zeroNewUpdates"], 0)
                    self.assertEqual(cell["zeroNewInference"], 0)
                    self.assertEqual(cell["evaluation"], self.evaluation(support))
                self.assertEqual(before, {name: (Path(directory) / name).read_bytes() for name in contract["files"]})
                path = Path(directory) / "matrix/learned_gate/shortcut/observations.json"
                path.write_bytes(path.read_bytes() + b"\n")
                with self.assertRaisesRegex(ValueError, "hash differs"):
                    tasks.load_baseline(directory)
                path.write_bytes(before["matrix/learned_gate/shortcut/observations.json"])
                contract["initialStateDigest"] = "0" * 64
                with self.assertRaisesRegex(ValueError, "initial model-state"):
                    tasks.load_baseline(directory)

    def test_two_new_single_updates_and_checkpoint_arm_binding(self):
        rows = self.data["fit"]["crossed"]["batches"][0]
        with tempfile.TemporaryDirectory() as directory:
            for arm in tasks.ARMS:
                model = experiment.base.MemoryCell("learned_gate")
                initial = experiment.base.state_records(model)
                self.assertEqual(tasks.digest(initial), tasks.BASELINE["initialStateDigest"])
                optimizer = experiment.base.optimizer_for(model)
                context = self.context(directory)
                loss = experiment.one_update(model, optimizer, rows, arm, context)
                self.assertEqual(context["completedUpdates"], 1)
                self.assertFalse(context["stepInFlight"])
                self.assertNotEqual(experiment.base.state_records(model), initial)
                entry = json.loads(context["trace"].getvalue())
                self.assertEqual(entry["batchAdditionalLossTerms"], 8 if arm == "FINAL_WEIGHT" else 16)
                path = Path(directory) / (arm + ".json")
                saved = experiment.checkpoint(model, optimizer, 1, "synthetic-new-manifest", [loss], arm, "crossed")
                experiment.base.write_json(path, saved)
                restored, _, reread = experiment.reload_checkpoint(path, "synthetic-new-manifest", arm, "crossed")
                self.assertEqual(reread, saved)
                self.assertTrue(torch.equal(restored(rows[0]["prefixIds"]), model(rows[0]["prefixIds"])))
                with self.assertRaises(ValueError):
                    experiment.reload_checkpoint(path, "synthetic-new-manifest", "L0", "crossed")

    def test_unknown_nonfinite_and_observer_partial_closure(self):
        rows = self.data["fit"]["shortcut"]["batches"][0]
        model = experiment.base.MemoryCell("learned_gate")
        optimizer = experiment.base.optimizer_for(model)
        with tempfile.TemporaryDirectory() as directory:
            context = self.context(directory)
            with mock.patch.object(experiment, "training_loss", return_value=torch.tensor(float("nan"))):
                with self.assertRaisesRegex(RuntimeError, "Nonfinite loss"):
                    experiment.one_update(model, optimizer, rows, "PREFIX_CONTENT", context)
            hook = model.bias.register_hook(lambda grad: torch.full_like(grad, float("nan")))
            with self.assertRaisesRegex(RuntimeError, "gradient"):
                experiment.one_update(model, optimizer, rows, "PREFIX_CONTENT", context)
            hook.remove()
            self.assertEqual(context["completedUpdates"], 0)
            def partial_step():
                with torch.no_grad():
                    model.bias.add_(1)
                raise RuntimeError("in-flight injected failure")
            with mock.patch.object(optimizer, "step", side_effect=partial_step):
                with self.assertRaisesRegex(RuntimeError, "in-flight"):
                    experiment.one_update(model, optimizer, rows, "PREFIX_CONTENT", context)
            result = dict(warmup={"status": "NOT_RUN"}, cells={"synthetic": dict(updates=0, observations="NOT_RUN")})
            experiment.base.record_failure(result, context, RuntimeError("in-flight"))
            self.assertEqual(result["warmup"]["status"], "PARTIAL_OR_FAILED")
            self.assertTrue(result["failure"]["inFlightUpdateUnknown"])
            experiment.base.begin_stage(context, "nonfinite-injection", "synthetic")
            def nonfinite_step():
                with torch.no_grad():
                    model.bias[0] = float("inf")
            with mock.patch.object(optimizer, "step", side_effect=nonfinite_step):
                with self.assertRaisesRegex(RuntimeError, "after completed"):
                    experiment.one_update(model, optimizer, rows, "PREFIX_CONTENT", context)
            self.assertEqual(context["completedUpdates"], 1)
            self.assertFalse(context["stepInFlight"])
            self.assertFalse(json.loads(context["trace"].getvalue().splitlines()[-1])["parametersFinite"])
            model = experiment.base.MemoryCell("learned_gate")
            optimizer = experiment.base.optimizer_for(model)
            experiment.base.begin_stage(context, "synthetic-observation", "synthetic")
            context["completedUpdates"] = 512
            experiment.base.freeze(model)
            state, rng = experiment.base.state_records(model), experiment.base.tensor_record(torch.get_rng_state())
            path = Path(directory) / "observations.json"
            def interrupted_observer(unused_model, unused_data, check_time, publish):
                check_time()
                publish(dict(status="PARTIAL", delays={"1": dict(status="COMPLETED", syntheticFixture=True)}))
                raise TimeoutError("after saved fragment")
            with self.assertRaises(TimeoutError) as raised:
                experiment.observe_cell(model, optimizer, self.data, path, context, result["cells"]["synthetic"], interrupted_observer)
            experiment.base.record_failure(result, context, raised.exception)
            self.assertEqual(result["cells"]["synthetic"]["observations"], "PARTIAL_OR_FAILED")
            self.assertEqual(json.loads(path.read_bytes())["delays"]["1"]["status"], "COMPLETED")
            self.assertEqual(state, experiment.base.state_records(model))
            self.assertEqual(rng, experiment.base.tensor_record(torch.get_rng_state()))

    def test_paired_gains_losses_and_missing_cells_do_not_choose_winner(self):
        rows = self.data["gate"]["1"]
        reference_predictions = {r["sampleId"]: r["completionIds"] for r in rows}
        candidate_predictions = copy.deepcopy(reference_predictions)
        reference_predictions[rows[0]["sampleId"]] = [5, 5]
        candidate_predictions[rows[1]["sampleId"]] = [5, 5]
        pairs = tasks.paired_scores(tasks.original.score(rows, reference_predictions),
                                    tasks.original.score(rows, candidate_predictions))
        for metric in pairs["metrics"].values():
            self.assertEqual(metric["gained"], [rows[0]["sampleId"]])
            self.assertEqual(metric["lost"], [rows[1]["sampleId"]])
            self.assertEqual(metric["gainedCount"], 1)
            self.assertEqual(metric["lostCount"], 1)
            self.assertEqual(metric["bothCorrect"], 6)
            self.assertEqual(metric["bothWrong"], 0)
        self.assertEqual(tasks.paired_comparison(None, self.evaluation("shortcut"))["status"], "UNAVAILABLE")
        result = dict(baseline=dict(cells={s: dict(evaluation=self.evaluation(s)) for s in tasks.original.SUPPORTS}),
                      cells={a + "/" + s: dict(status="NOT_RUN", updates=0) for a, s in tasks.cell_order()})
        compared = experiment.comparisons(result, {"FINAL_WEIGHT/shortcut": self.evaluation("shortcut")})
        self.assertEqual(compared["shortcut"]["primaryPrefixVsFinal"]["status"], "UNAVAILABLE")
        self.assertEqual(compared["shortcut"]["prefixVsL0"]["status"], "UNAVAILABLE")
        self.assertEqual(compared["shortcut"]["finalVsL0"]["status"], "RECORDED_NO_WINNER_THRESHOLD")
        self.assertEqual(sum(c["updates"] for c in result["cells"].values()), 0)


if __name__ == "__main__":
    unittest.main()
