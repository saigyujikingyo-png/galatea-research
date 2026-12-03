"""Zero-update mechanisms except one test with exactly three real SGD attempts.

No test invokes run(), old trained-model inference, or a real baseline directory.
Do not rerun failures automatically; the parent owns the global six-attempt cap.
"""
import copy
import io
import json
import math
from pathlib import Path
import tempfile
import time
import unittest
from unittest import mock

import torch

from causal_kv_core import CausalKV, DRAW_ORDER, MODEL
import causal_kv_reference as experiment


def synthetic_embedding():
    return torch.sin(torch.arange(192, dtype=torch.float64) / 7).reshape(24, 8) * .2


class CausalKVTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        experiment.common.configure_cpu()
        cls.data = experiment.prior.original.build_data()
        cls.new_data = experiment.new_task_data(cls.data)

    def context(self, directory):
        value = dict(output=Path(directory), start=time.monotonic(), deadline=time.monotonic() + 60, trace=io.StringIO())
        experiment.common.begin_stage(value, "synthetic-check", "synthetic")
        return value

    def assert_registered_close(self, actual, expected, gradients=False):
        torch.testing.assert_close(actual, expected,
            atol=MODEL["gradientsAtol" if gradients else "logitsAtol"],
            rtol=MODEL["gradientsRtol" if gradients else "logitsRtol"])

    def perfect_evaluation(self, data, support="shortcut", task="O"):
        def score(rows):
            return experiment.prior.original.score(rows, {r["sampleId"]: r["completionIds"] for r in rows})
        result = dict(task=task, fit=score(data["fit"][support]["rows"]),
                      development={d: score(rows) for d, rows in data["gate"].items()})
        if task == "O":
            result["oldSkillGate"] = "ESTABLISHED"
        return result

    def test_initialization_count_rng_position_and_shared_bytes(self):
        embedding = synthetic_embedding()
        rng = experiment.common.tensor_record(torch.get_rng_state())
        model, other = CausalKV(embedding), CausalKV(embedding)
        self.assertEqual(experiment.common.tensor_record(torch.get_rng_state()), rng)
        self.assertEqual(sum(p.numel() for p in model.parameters()), 1386)
        self.assertEqual(experiment.common.state_records(model), experiment.common.state_records(other))
        self.assertTrue(torch.equal(model.embedding, embedding))
        self.assertNotEqual(model.embedding.data_ptr(), model.head_weight.data_ptr())
        generator = torch.Generator(device="cpu").manual_seed(1337)
        self.assertTrue(torch.equal(model.layers[0].q_weight, torch.randn((8, 8), generator=generator) * .2))
        self.assertTrue(torch.equal(model.layers[0].q_bias, torch.randn((8,), generator=generator) * .05))
        self.assertEqual(len(DRAW_ORDER), 26)
        self.assertTrue(torch.equal(model.position_encoding[0, 0::2], torch.zeros(4)))
        self.assertTrue(torch.equal(model.position_encoding[0, 1::2], torch.ones(4)))
        for i in range(4):
            self.assertAlmostEqual(float(model.position_encoding[3, 2 * i]), math.sin(3 / 10000 ** (2 * i / 8)), places=14)
        with self.assertRaises(ValueError):
            model([0] * 17)

    def test_batch_incremental_logits_and_full_parameter_gradients(self):
        batch_model, incremental = CausalKV(synthetic_embedding()), CausalKV(synthetic_embedding())
        ids = torch.tensor([[0, 22, 6, 4, 7, 14], [0, 22, 8, 4, 9, 16]])
        parallel_logits = batch_model(ids)
        cache = incremental.new_cache(batch_size=2)
        incremental_logits = torch.stack([incremental.step(ids[:, position], cache) for position in range(ids.shape[1])], dim=1)
        self.assert_registered_close(incremental_logits, parallel_logits)
        self.assertEqual(cache.scalars, 32 * 2 * 6)
        self.assertTrue(all(value.requires_grad and value.grad_fn is not None for value in cache.keys + cache.values))
        weights = torch.linspace(.1, .9, parallel_logits.numel()).reshape_as(parallel_logits)
        (parallel_logits * weights).sum().backward()
        (incremental_logits * weights).sum().backward()
        for (name, left), (other_name, right) in zip(batch_model.named_parameters(), incremental.named_parameters()):
            self.assertEqual(name, other_name)
            self.assertIsNotNone(left.grad)
            self.assertIsNotNone(right.grad)
            # k_bias can have exactly zero theoretical gradient; no activity assertion.
            self.assert_registered_close(left.grad, right.grad, gradients=True)

    def test_causal_future_target_and_observation_modes(self):
        model = CausalKV(synthetic_embedding())
        ids = [0, 22, 6, 4, 7, 14]
        changed = ids[:-1] + [15]
        logits, changed_logits = model(ids), model(changed)
        self.assertTrue(torch.equal(logits[:-1], changed_logits[:-1]))
        logits[-2].sum().backward()
        self.assertEqual(int(torch.count_nonzero(model.embedding.grad[14])), 0)
        with self.assertRaisesRegex(ValueError, "frozen-eval"):
            model(ids, mode="self_only")
        experiment.common.freeze(model)
        state, rng = experiment.common.state_records(model), experiment.common.tensor_record(torch.get_rng_state())
        with torch.no_grad():
            self.assertTrue(torch.equal(model(ids), model(ids, mode="sham")))
            altered_prefix = [1, 23, 8, 4, 7, 14]
            self.assertTrue(torch.equal(model(ids, mode="self_only")[-1], model(altered_prefix, mode="self_only")[-1]))
            cache = model.new_cache(mode="self_only")
            stepped = torch.stack([model.step([token], cache)[0] for token in ids])
            self.assert_registered_close(stepped, model(ids, mode="self_only"))
            self.assertEqual(cache.scalars, 32 * len(ids))
        self.assertEqual(state, experiment.common.state_records(model))
        self.assertEqual(rng, experiment.common.tensor_record(torch.get_rng_state()))

    def test_cache_reset_overflow_foreign_load_and_autograd_context(self):
        model = CausalKV(synthetic_embedding())
        cache = model.new_cache()
        for _ in range(16):
            model.step([4], cache)
        previous = cache.keys[0]
        with self.assertRaisesRegex(ValueError, "OVERFLOW"):
            model.step([4], cache)
        self.assertEqual(cache.length, 16)
        self.assertIs(cache.keys[0], previous)
        model.reset_cache(cache)
        self.assertEqual(cache.length, 0)
        self.assertEqual(cache.scalars, 0)
        self.assert_registered_close(model.step([6], cache)[0], model([6])[0])
        with torch.no_grad():
            model.head_bias.add_(.01)
        with self.assertRaisesRegex(ValueError, "STALE"):
            model.step([7], cache)
        model.reset_cache(cache)
        model.step([6], cache)
        model.load_state_dict(model.state_dict())
        with self.assertRaisesRegex(ValueError, "STALE"):
            model.step([7], cache)
        with self.assertRaisesRegex(ValueError, "FOREIGN"):
            CausalKV(synthetic_embedding()).step([7], cache)
        with torch.no_grad():
            detached = model.new_cache()
            model.step([6], detached)
        with self.assertRaisesRegex(ValueError, "STALE"):
            model.step([7], detached)
        model.reset_cache(detached)
        self.assertTrue(model.step([6], detached).requires_grad)
        with torch.inference_mode():
            inference_cache = model.new_cache()
            model.step([6], inference_cache)
        with torch.no_grad():
            with self.assertRaisesRegex(ValueError, "STALE"):
                model.step([7], inference_cache)
            model.reset_cache(inference_cache)
            model.step([6], inference_cache)

    def test_task_isolation_loss_weights_forward_counts_and_exposures(self):
        manifest = experiment.make_manifest()
        experiment.validate_manifest(manifest)
        self.assertEqual(len(manifest["sources"]), 19)
        self.assertEqual(experiment.digest(manifest["data"]), experiment.prior.BASELINE["dataDigest"])
        old_rows = self.data["fit"]["shortcut"]["batches"][0]
        new_rows = self.new_data["fit"]["shortcut"]["batches"][0]
        for new, old in zip(new_rows, old_rows):
            self.assertEqual(new["familyId"], old["familyId"])
            self.assertNotEqual(new["prefixIds"], old["prefixIds"])
            self.assertEqual(new["prefixIds"][1], 23)
            self.assertEqual(new["completionIds"], [14 + old["y"], 5])
        class LogitsOnly:
            def __init__(self):
                self.calls = []
            def __call__(self, ids):
                self.calls.append(ids)
                self.logits = torch.zeros((len(ids), len(ids[0]), 24), requires_grad=True)
                return self.logits
        for arm in experiment.ARMS:
            model = LogitsOnly()
            loss = experiment.c1_loss(model, new_rows, old_rows, arm)
            self.assertEqual(len(model.calls), 1)
            self.assertEqual(len(model.calls[0]), 16)
            self.assertAlmostEqual(float(loss.detach()), math.log(24) * (.5 if arm == "NEW_ONLY" else 1), places=14)
            loss.backward()
            new_gradient = model.logits.grad[:8].clone()
            if arm == "NEW_ONLY":
                no_replay_new_gradient = new_gradient
                self.assertEqual(int(torch.count_nonzero(model.logits.grad[8:])), 0)
            else:
                self.assertTrue(torch.equal(new_gradient, no_replay_new_gradient))
            count = experiment.exposures(arm, 256)
            self.assertEqual(count["responseForwardPositions"], 8192)
            self.assertEqual(count["activeNewPositions"], 4096)
            self.assertEqual(count["activeOldPositions"], 0 if arm == "NEW_ONLY" else 4096)
            self.assertEqual(count["inputPositions"], 28672)
        model = LogitsOnly()
        self.assertAlmostEqual(float(experiment.c0_loss(model, old_rows).detach()), math.log(24), places=14)
        self.assertEqual(len(model.calls[0]), 8)
        self.assertEqual(2 * experiment.exposures("C0", 512)["responseForwardPositions"] +
                         4 * experiment.exposures("NEW_ONLY", 256)["responseForwardPositions"], 49152)

    def test_three_registered_single_sgd_attempts(self):
        """The ONLY real optimization site in this suite: 3 calls, no retries."""
        old_rows = self.data["fit"]["shortcut"]["batches"][0]
        new_rows = self.new_data["fit"]["shortcut"]["batches"][0]
        with tempfile.TemporaryDirectory() as directory:
            for stage in ("C0", "NEW_ONLY", "NEW_PLUS_REPLAY"):
                model = CausalKV(synthetic_embedding())
                optimizer = experiment.optimizer_for(model)
                before = experiment.common.state_records(model)
                cache = model.new_cache()
                model.step([0], cache)
                context = self.context(directory)
                experiment.one_update(model, optimizer, old_rows, stage, context,
                                      None if stage == "C0" else new_rows)
                self.assertEqual(context["completedUpdates"], 1)
                self.assertFalse(context["stepInFlight"])
                self.assertNotEqual(before, experiment.common.state_records(model))
                with self.assertRaisesRegex(ValueError, "STALE"):
                    model.step([22], cache)
                unused = [1, 2, 3, 5] + ([23] if stage == "C0" else [])
                self.assertEqual(int(torch.count_nonzero(model.embedding.grad[unused])), 0)

    def test_new_checkpoint_binding_and_zero_update_failure_receipts(self):
        model = CausalKV(synthetic_embedding())
        optimizer = experiment.optimizer_for(model)
        records = experiment.common.state_records(model)
        manifest = dict(manifestDigest="synthetic", sources={"synthetic": "source"})
        binding = experiment.binding_for(manifest, experiment.digest(records), records, "synthetic-parent", "C0", "shortcut")
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "checkpoint.json"
            saved = experiment.checkpoint(model, optimizer, binding, 0, [])
            experiment.common.write_json(path, saved)
            restored, _, reread = experiment.reload_checkpoint(path, binding)
            self.assertIsInstance(restored, CausalKV)
            self.assertEqual(saved, reread)
            self.assertTrue(torch.equal(restored([0, 22, 6]), model([0, 22, 6])))
            with self.assertRaises(ValueError):
                experiment.reload_checkpoint(path, {**binding, "parentCheckpointDigest": "different"})
            context = self.context(directory)
            context["deadline"] = time.monotonic() - 1
            with mock.patch.object(optimizer, "step") as forbidden:
                with self.assertRaises(TimeoutError):
                    experiment.one_update(model, optimizer, self.data["fit"]["shortcut"]["batches"][0], "C0", context)
                forbidden.assert_not_called()
            result = dict(warmup={"status": "NOT_RUN"}, cells={"synthetic": dict(updates=0, observations="NOT_RUN")})
            context["stepInFlight"] = True
            experiment.common.record_failure(result, context, RuntimeError("synthetic in-flight flag; no SGD called"))
            self.assertEqual(result["warmup"]["status"], "PARTIAL_OR_FAILED")
            self.assertTrue(result["failure"]["inFlightUpdateUnknown"])
            with torch.no_grad():
                model.head_bias[0] = float("inf")
            with self.assertRaisesRegex(RuntimeError, "after completed"):
                experiment.complete_update(model, 0., context)
            self.assertEqual(context["completedUpdates"], 1)  # accounting fixture, zero SGD attempts
            self.assertFalse(context["stepInFlight"])
            self.assertFalse(json.loads(context["trace"].getvalue().splitlines()[-1])["parametersFinite"])

    def test_strict_quality_ceiling_parent_cohorts_and_replay_rule(self):
        parent = self.perfect_evaluation(self.data)
        baseline = self.perfect_evaluation(self.new_data, task="N_LAST")
        after = self.perfect_evaluation(self.new_data, task="N_LAST")
        for row in baseline["development"].values():
            row["answerCorrect"] = 5
        self.assertEqual(experiment.new_quality(baseline, after)["status"], "ESTABLISHED")
        baseline["development"]["1"]["answerCorrect"] = 7
        self.assertEqual(experiment.new_quality(baseline, after)["status"], "CEILING_LIMITED")
        baseline["development"]["1"]["answerCorrect"] = 5
        after["development"]["3"]["sequenceCorrect"] = 6
        self.assertEqual(experiment.new_quality(baseline, after)["status"], "NEW_SKILL_NOT_ESTABLISHED")
        after["development"]["3"]["sequenceCorrect"] = 8
        damaged = copy.deepcopy(parent)
        row = damaged["development"]["1"]["rows"][0]
        row.update(prediction=[5, 5], answerCorrect=False, sequenceCorrect=False)
        damaged["development"]["1"].update(answerCorrect=7, sequenceCorrect=7)
        damaged["oldSkillGate"] = "OLD_SKILL_NOT_ESTABLISHED"
        no_replay = experiment.continuation_outcome(parent, baseline, damaged, after)
        replay = experiment.continuation_outcome(parent, baseline, parent, after)
        self.assertEqual(no_replay["oldGateSequenceLoss"], 1)
        self.assertFalse(no_replay["simultaneouslyUsable"])
        self.assertEqual(experiment.replay_comparison(no_replay, replay)["status"], "LOCAL_REPLAY_BENEFIT")
        replay["newQuality"]["delays"]["1"]["sequence"] = 7
        self.assertEqual(experiment.replay_comparison(no_replay, replay)["status"], "TRADEOFF")
        self.assertEqual(experiment.replay_comparison(None, replay)["status"], "UNAVAILABLE")

    def test_partial_observation_units_and_ineligible_branch_reporting(self):
        model = CausalKV(synthetic_embedding())
        optimizer = experiment.optimizer_for(model)
        experiment.common.freeze(model)
        before, rng = experiment.common.state_records(model), experiment.common.tensor_record(torch.get_rng_state())
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "observations.json"
            context = self.context(directory)
            def controlled_evaluate(unused_model, rows, task="O", mode="native"):
                if path.exists():
                    raise TimeoutError("synthetic interruption after first published unit")
                scores = experiment.prior.original.score(rows, {r["sampleId"]: r["completionIds"] for r in rows})
                return scores, {r["sampleId"]: torch.zeros((2, 24)) for r in rows}, 32 * 6
            with mock.patch.object(experiment, "evaluate", side_effect=controlled_evaluate):
                with self.assertRaises(TimeoutError):
                    experiment.observe(model, optimizer, self.data, "shortcut", path, context)
            partial = json.loads(path.read_bytes())
            self.assertEqual(partial["status"], "PARTIAL")
            self.assertIn("fit", partial["tasks"]["O"]["native"])
        self.assertEqual(before, experiment.common.state_records(model))
        self.assertEqual(rng, experiment.common.tensor_record(torch.get_rng_state()))
        result = dict(cells={f"C1/{support}/{arm}": dict(status="NOT_RUN", updates=0, eligibility="PARENT_C0_NOT_ESTABLISHED")
                            for support in experiment.SUPPORTS for arm in experiment.ARMS})
        self.assertTrue(all(value["status"] == "UNAVAILABLE" for value in experiment.replay_summaries(result, {}).values()))


if __name__ == "__main__":
    unittest.main()
