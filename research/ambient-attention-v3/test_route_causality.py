"""Small synthetic route oracles; no prior data/checkpoint or device experiment."""
import json
import math
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from config_v3 import C, CLASSES
from loss_v3 import base_loss, objective
from model_v3 import AmbientNet
from route_causality_v3 import RouteCausalityNet, PROFILES, PARAMETERS, parity_fixture
from test_gradient_diagnostic import fixture
from train_small_v3 import state_sha
import train_route_causality_v3 as trial


def paired_fixture():
    original, _ = fixture()
    data = {k: v[:1].repeat(4, *([1]*(v.ndim-1))).numpy() for k, v in original.items()}
    episodes = []
    for i in range(4):
        retained, asked = bool(i//2), bool(i%2)
        if not retained:
            data["presence"][i, :, 0] = 0
            data["passive"][i, :, 0] = 0
        data["query"][i] = 0
        if asked:
            data["query"][i, :, 0] = 1
        data["active"][i] = data["query"][i]*data["presence"][i]
        episodes.append(dict(group=0, seed=trial.SPLITS["train"][0], split="train",
            target=0, targetPresent=retained, queryOn=asked, pcmSha256="synthetic-"+str(retained)))
    return data, episodes


class RouteCausalityOracles(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_equal_parameter_shapes_and_actual_initial_values(self):
        torch.manual_seed(9)
        original = AmbientNet("N5").state_dict()
        previous = None
        for seed in (73, 101):
            models = []
            for profile in PROFILES:
                model = RouteCausalityNet(profile)
                model.load_state_dict(original)
                backbone = state_sha(trial.state_subset(model))
                model.reset_routes(seed)
                self.assertEqual(model.parameter_counts(), PARAMETERS)
                self.assertEqual(set(model.state_dict()), set(original))
                self.assertEqual(state_sha(trial.state_subset(model)), backbone)
                model.train()
                self.assertFalse(model.encoder.training)
                self.assertFalse(model.cell.training)
                self.assertTrue(model.routes.training)
                models.append(model)
            self.assertEqual(state_sha(models[0].state_dict()), state_sha(models[1].state_dict()))
            current = state_sha(trial.state_subset(models[0], True))
            if previous is not None:
                self.assertNotEqual(current, previous)
            previous = current
            with torch.no_grad():
                a, ah = models[0](parity_fixture())
                b, bh = models[1](parity_fixture())
            for name in a:
                self.assertTrue(torch.equal(a[name], b[name]), name)
            self.assertTrue(torch.equal(ah, bh))
            self.assertTrue(torch.equal(a["passive"], .5*a["presence"]))

    def test_shared_factorization_matches_old_module_and_classification(self):
        torch.manual_seed(23)
        original = AmbientNet("N5").eval()
        with torch.no_grad():
            original.presence.bias.fill_(math.log(4))
        shared = RouteCausalityNet("S_SHARED")
        shared.load_state_dict(original.state_dict())
        batch, _ = fixture()
        h = torch.linspace(-.2, .2, len(batch["x"])*48).reshape(-1, 48)
        with torch.no_grad():
            a, ah = original(batch, h.clone())
            b, bh = shared(batch, h.clone())
        for name in a:
            self.assertLessEqual(float((a[name]-b[name]).abs().max()), 2e-5)
            if name in ("presence", "active", "passive"):
                self.assertTrue(torch.equal(a[name] >= .5, b[name] >= .5), name)
        self.assertLessEqual(float((ah-bh).abs().max()), 2e-5)

    def test_analytic_query_counterexample_in_original_and_profiles(self):
        models = [AmbientNet("N5"), RouteCausalityNet("S_SHARED"),
                  RouteCausalityNet("P_QUERY_INDEPENDENT")]
        for model in models:
            with torch.no_grad():
                for p in model.parameters():
                    p.zero_()
                model.presence.bias.fill_(math.log(4))
                model.routes[0].weight[0, 84] = 1
                model.routes[2].weight[4, 0] = 1
            batch = parity_fixture()
            batch["valid"].fill_(1)
            batch["query"].zero_()
            with torch.no_grad():
                off, _ = model(batch)
                batch["query"][..., 0] = 1
                on, _ = model(batch)
            self.assertAlmostEqual(float(off["passive"][0, 0, 0]), .4, places=6)
            if getattr(model, "profile", "") == "P_QUERY_INDEPENDENT":
                self.assertTrue(torch.equal(off["passive"], on["passive"]))
            else:
                self.assertAlmostEqual(float(on["passive"][0, 0, 0]), .5400300219, places=6)
                self.assertLess(float(off["passive"][0, 0, 0]), .5)
                self.assertGreater(float(on["passive"][0, 0, 0]), .5)

    def test_six_query_schedules_leave_passive_and_acoustic_history_unchanged(self):
        torch.manual_seed(41)
        state = AmbientNet("N5").state_dict()
        for profile in PROFILES:
            model = RouteCausalityNet(profile)
            model.load_state_dict(state)
            reference = None
            for schedule in range(6):
                batch = parity_fixture()
                batch["query"].zero_()
                if 1 <= schedule <= 4:
                    batch["query"][..., schedule-1] = 1
                elif schedule == 5:
                    for i in range(8):
                        batch["query"][0, i, i % C] = i % 2
                with torch.no_grad():
                    out, h = model(batch, torch.full((1, 48), .125))
                if reference is None:
                    reference = (out, h)
                else:
                    names = ("presence", "masks", "future")
                    if profile == "P_QUERY_INDEPENDENT":
                        names += ("passive",)
                    for name in names:
                        self.assertTrue(torch.equal(reference[0][name], out[name]), (profile, name))
                    self.assertTrue(torch.equal(reference[1], h))
                self.assertEqual(float(out["passive"][0, 4].abs().sum()), 0)

    def test_prefix_and_streaming_do_not_read_future_queries(self):
        torch.manual_seed(46)
        for profile in PROFILES:
            model = RouteCausalityNet(profile)
            batch = parity_fixture()
            with torch.no_grad():
                full, last = model(batch)
                changed = {k: v.clone() for k, v in batch.items()}
                changed["query"][:, 4:] = 0
                changed["query"][:, 4:, 1] = 1
                alternate, alt_h = model(changed)
                h, pieces = None, []
                for i in range(8):
                    out, h = model.step({k: v[:, i] for k, v in batch.items()}, h)
                    pieces.append(out)
            for name in full:
                self.assertTrue(torch.equal(full[name][:, :4], alternate[name][:, :4]))
                actual = torch.stack([x[name] for x in pieces], dim=1)
                self.assertLessEqual(float((actual-full[name]).abs().max()), 2e-5)
            self.assertTrue(torch.equal(last, alt_h))
            self.assertLessEqual(float((last-h).abs().max()), 2e-5)

    def test_pure_loss_gradient_paths_and_frozen_backbone(self):
        torch.manual_seed(52)
        original = AmbientNet("N5").state_dict()
        batch, _ = fixture()
        for profile in PROFILES:
            model = RouteCausalityNet(profile)
            model.load_state_dict(original)
            outputs, _ = model(batch)
            base_loss(outputs, batch)["passive"].backward()
            grad = model.routes[0].weight.grad
            self.assertGreater(float(grad[:, :84].abs().sum()), 0)
            if profile == "P_QUERY_INDEPENDENT":
                self.assertEqual(float(grad[:, 84:].abs().sum()), 0)
            else:
                self.assertGreater(float(grad[:, 84:].abs().sum()), 0)
            self.assertEqual(float(model.routes[2].weight.grad[:C].abs().sum()), 0)
            self.assertEqual(float(model.routes[2].bias.grad[:C].abs().sum()), 0)
            self.assertTrue(all(p.grad is None for p in model.parameters() if not p.requires_grad))
            model.zero_grad(set_to_none=True)
            outputs, _ = model(batch)
            base_loss(outputs, batch)["active"].backward()
            self.assertEqual(float(model.routes[2].weight.grad[C:].abs().sum()), 0)
            self.assertEqual(float(model.routes[2].bias.grad[C:].abs().sum()), 0)
            before = state_sha(trial.state_subset(model))
            model.zero_grad(set_to_none=True)
            outputs, _ = model(batch)
            objective(outputs, batch, "N5")[0].backward()
            self.assertEqual(before, state_sha(trial.state_subset(model)))
            self.assertTrue(all(p.grad is None for p in model.parameters() if not p.requires_grad))
            self.assertGreater(sum(float(p.grad.abs().sum()) for p in model.routes.parameters() if p.grad is not None), 0)

    def test_numeric_initial_artifact_loads_exactly_and_detects_tamper(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            base = RouteCausalityNet("S_SHARED")
            base.reset_routes(73)
            state = base.state_dict()
            arrays = {"73::"+k: v.numpy().copy() for k, v in state.items()}
            manifest = dict(initials={"73": dict(full=state_sha(state),
                backbone=state_sha(trial.state_subset(base)), route=state_sha(trial.state_subset(base, True)))})
            np.savez_compressed(root/"initial-states.npz", **arrays)
            for profile in PROFILES:
                loaded = trial.load_initial(root, manifest, profile, 73)
                self.assertEqual(state_sha(loaded.state_dict()), state_sha(state))
            arrays["73::routes.2.bias"][0] = 1
            np.savez_compressed(root/"initial-states.npz", **arrays)
            with self.assertRaisesRegex(ValueError, "INITIAL_STATE_HASH"):
                trial.load_initial(root, manifest, "S_SHARED", 73)

    def test_pair_validation_rejects_passive_or_pcm_change(self):
        data, episodes = paired_fixture()
        trial.validate_pairs(data, episodes, "train", [0])
        changed = {k: v.copy() for k, v in data.items()}
        changed["passive"][1, 0, 0] = 1-changed["passive"][1, 0, 0]
        with self.assertRaisesRegex(ValueError, "PAIR_ACOUSTICS"):
            trial.validate_pairs(changed, episodes, "train", [0])
        other = [dict(x) for x in episodes]
        other[1]["pcmSha256"] = "different"
        with self.assertRaisesRegex(ValueError, "PAIR_PCM"):
            trial.validate_pairs(data, other, "train", [0])

    def test_pair_effect_reports_query_changes_without_new_data(self):
        data, episodes = paired_fixture()
        outputs = {k: np.full_like(data["presence"], .4) for k in trial.PROBABILITIES}
        same = trial.paired_effect(outputs, data, episodes)
        self.assertTrue(all(v["maxAbs"] == 0 and v["thresholdFlips"] == 0 for v in same.values()))
        outputs["passive"][1, :, 0] = .6
        result = trial.paired_effect(outputs, data, episodes)
        self.assertAlmostEqual(result[CLASSES[0]]["maxAbs"], .2, places=6)
        self.assertGreater(result[CLASSES[0]]["thresholdFlips"], 0)

    def test_measure_uses_original_n5_loss_and_all_forty_gates(self):
        arrays, episodes = paired_fixture()
        batch = {k: torch.from_numpy(v) for k, v in arrays.items()}
        model = RouteCausalityNet("P_QUERY_INDEPENDENT")
        with patch.object(trial, "objective", wraps=objective) as original:
            report, arrays = trial.measure(model, batch, episodes, "cpu")
        self.assertEqual(original.call_count, 1)
        self.assertEqual(original.call_args.args[2], "N5")
        self.assertEqual(sum(report["qualityGates"]["counts"].values()), 40)
        self.assertTrue(all(v["maxAbs"] == 0 for v in report["queryPairs"].values()))

    def test_unavailable_event_is_not_passed_and_latency_regression_is_listed(self):
        batch, episodes = fixture()
        model = RouteCausalityNet("P_QUERY_INDEPENDENT")
        with torch.no_grad():
            outputs, _ = model(batch)
        data = {k: v.numpy() for k, v in batch.items()}
        a = trial.score({k: v.numpy() for k, v in outputs.items()}, data, episodes)
        b = json.loads(json.dumps(a))
        name = CLASSES[0]
        a["classes"][name]["activeOnset"]["opportunities"] = 0
        gate = trial.quality_gates(a)
        self.assertEqual(gate["classes"][name]["activeOnset"]["status"], "UNAVAILABLE")
        # Independently specified latency fields preserve the same opportunities.
        for d, lag in ((a, 2), (b, 3)):
            d["classes"][name]["activeOnset"].update(opportunities=1, p95Windows=lag,
                misses=0, deadlinePass=True, excluded=[], events=[dict(lagWindows=lag)])
        changes = trial.class_changes(a, b)
        self.assertIn(name+"/activeOnset", changes["regressions"])

    def test_scope_and_cpu_training_refusal(self):
        trial.check_plan()
        with self.assertRaisesRegex(ValueError, "ROUTE_PROFILE"):
            RouteCausalityNet("N5_QUERY_ACTIVE")
        with patch.object(trial.torch.cuda, "is_available", return_value=False):
            with self.assertRaisesRegex(RuntimeError, "NO_CPU_FIT"):
                trial.fit("missing", "none", "S_SHARED", 73, "unused")
        with self.assertRaisesRegex(ValueError, "FIT_PROFILE_SEED"):
            trial.fit("missing", "none", "S_SHARED", 137, "unused")
        self.assertEqual(trial.PLAN["maximumTotalUpdates"], 640)
        self.assertEqual(trial.PLAN["fullEvaluationSceneBudget"], 512)


if __name__ == "__main__":
    unittest.main()
