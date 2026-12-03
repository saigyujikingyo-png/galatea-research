"""Synthetic CPU mechanism tests. No encoder weights, optimizer or device use."""
from dataclasses import replace
import io
import unittest

import torch

from temporal import Config, Frame, Observation, TemporalVision, masked_gaussian_nll

torch.set_num_threads(1)


def observation(shape, *, seed=1, known=True, fresh=True):
    generator = torch.Generator(device="cpu").manual_seed(seed)
    return Observation(torch.randn(shape, generator=generator),
                       torch.full(shape, known, dtype=torch.bool),
                       torch.full(shape[:-1], 0.1),
                       torch.ones(shape[:-1], dtype=torch.bool),
                       torch.full(shape[:-1], fresh, dtype=torch.bool))


def frame(config, *, ids=(("one", "two", None),), seed=1, dt=0.5):
    b, k = len(ids), len(ids[0])
    return Frame(config.feature_version, ids, torch.full((b,), dt),
                 observation((b, k, config.visual_dim), seed=seed),
                 observation((b, config.visual_dim), seed=seed+5),
                 observation((b, k, config.geometry_dim), seed=seed+1),
                 observation((b, config.auditory_dim), seed=seed+2),
                 observation((b, config.body_dim), seed=seed+3),
                 torch.randn((b, config.visual_dim), generator=torch.Generator().manual_seed(seed+4)),
                 torch.ones(b, dtype=torch.bool))


def absent(obs):
    return replace(obs, values=torch.full_like(obs.values, float("nan")),
                   known=torch.zeros_like(obs.known), age_seconds=torch.full_like(obs.age_seconds, float("nan")),
                   age_known=torch.zeros_like(obs.age_known), fresh=torch.zeros_like(obs.fresh))


def reorder_obs(obs, order):
    return Observation(*(value[:, order] for value in
                         (obs.values, obs.known, obs.age_seconds, obs.age_known, obs.fresh)))


class TemporalMechanisms(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(731)
        self.config = Config("synthetic/dino-384-fixture-v1", visual_dim=8, geometry_dim=3,
                             auditory_dim=4, body_dim=2, hidden=8, fused_dim=5)
        self.model = TemporalVision(self.config).eval()
        self.first = frame(self.config)

    def test_default_384_dim_profile_forward(self):
        config = Config("synthetic/dino-384-fixture-v1")
        model = TemporalVision(config).eval()
        with torch.no_grad():
            out, state = model(frame(config))
        self.assertEqual(out["fusion"].shape, (1, 32))
        self.assertEqual(state.objects.shape, (1, 3, 64))
        self.assertTrue(torch.isfinite(out["fusion"]).all())
        self.assertFalse(out["observed_now"][0, 2])

    def test_query_changes_only_active_outputs_and_not_state(self):
        first, state = self.model(self.first)
        changed, changed_state = self.model(replace(self.first, query=-7*self.first.query))
        for key in ("fusion", "passive_salience", "scene_salience", "prediction_mean",
                    "prediction_log_variance", "global_prediction_mean", "global_prediction_log_variance"):
            torch.testing.assert_close(first[key], changed[key], rtol=0, atol=0)
        torch.testing.assert_close(state.objects, changed_state.objects, rtol=0, atol=0)
        torch.testing.assert_close(state.scene, changed_state.scene, rtol=0, atol=0)
        self.assertGreater((first["active_relevance"]-changed["active_relevance"]).abs().max().item(), 1e-6)

    def test_active_loss_does_not_train_perception(self):
        out, _ = self.model(self.first)
        (out["active_relevance"].sum() + out["search_priority"].sum()).backward()
        for name, parameter in self.model.named_parameters():
            if name.startswith(("active_head.", "search_head.", "query_encoder.")):
                continue
            self.assertIsNone(parameter.grad, name)
        self.assertGreater(self.model.query_encoder.weight.grad.abs().sum().item(), 0)
        self.assertGreater(self.model.active_head[0].weight.grad.abs().sum().item(), 0)

    def test_track_reordering_preserves_object_and_scene_results(self):
        _, prior = self.model(self.first)
        second = frame(self.config, seed=21)
        expected, expected_state = self.model(second, prior)
        order = [1, 2, 0]
        changed_frame = replace(second, track_ids=(("two", None, "one"),),
                                visual=reorder_obs(second.visual, order),
                                geometry=reorder_obs(second.geometry, order))
        actual, actual_state = self.model(changed_frame, prior)
        torch.testing.assert_close(actual_state.objects, expected_state.objects[:, order])
        torch.testing.assert_close(actual_state.scene, expected_state.scene)
        torch.testing.assert_close(actual["passive_salience"], expected["passive_salience"][:, order])
        torch.testing.assert_close(actual["fusion"], expected["fusion"])

    def test_no_new_observation_is_decay_only_and_not_a_measured_zero(self):
        _, prior = self.model(self.first)
        silent = replace(self.first, dt_seconds=torch.tensor([30.0]),
                         visual=absent(self.first.visual), global_visual=absent(self.first.global_visual),
                         geometry=absent(self.first.geometry),
                         auditory=absent(self.first.auditory), body=absent(self.first.body))
        out, state = self.model(silent, prior)
        torch.testing.assert_close(state.objects, prior.objects * 0.5, atol=1e-7, rtol=1e-6)
        torch.testing.assert_close(state.scene, prior.scene * 0.5, atol=1e-7, rtol=1e-6)
        self.assertFalse(out["observed_now"].any())
        self.assertFalse(out["evidence_available"].any())
        self.assertTrue(torch.isfinite(out["fusion"]).all())
        measured_zero = replace(silent,
                                visual=replace(self.first.visual, values=torch.zeros_like(self.first.visual.values)))
        _, zero_state = self.model(measured_zero, prior)
        self.assertGreater((zero_state.objects-state.objects).abs().max().item(), 1e-6)

    def test_repeated_measurement_with_no_fresh_flags_does_not_assimilate(self):
        _, prior = self.model(self.first)
        repeat = replace(self.first, dt_seconds=torch.zeros(1),
                         visual=replace(self.first.visual, fresh=torch.zeros_like(self.first.visual.fresh)),
                        global_visual=replace(self.first.global_visual, fresh=torch.zeros_like(self.first.global_visual.fresh)),
                         geometry=replace(self.first.geometry, fresh=torch.zeros_like(self.first.geometry.fresh)),
                         auditory=replace(self.first.auditory, fresh=torch.zeros_like(self.first.auditory.fresh)),
                         body=replace(self.first.body, fresh=torch.zeros_like(self.first.body.fresh)))
        out, state = self.model(repeat, prior)
        torch.testing.assert_close(state.objects, prior.objects, rtol=0, atol=0)
        torch.testing.assert_close(state.scene, prior.scene, rtol=0, atol=0)
        self.assertFalse(out["observed_now"].any())

    def test_unknown_nan_placeholders_and_absent_query_have_no_effect(self):
        missing = replace(self.first, visual=absent(self.first.visual), global_visual=absent(self.first.global_visual),
                          geometry=absent(self.first.geometry),
                          auditory=absent(self.first.auditory), body=absent(self.first.body),
                          query=torch.full_like(self.first.query, float("nan")), query_known=torch.zeros(1, dtype=torch.bool))
        out, state = self.model(missing)
        self.assertFalse(state.object_seen.any())
        self.assertFalse(state.scene_seen.any())
        torch.testing.assert_close(out["fusion"], torch.zeros_like(out["fusion"]), rtol=0, atol=0)
        for key in ("passive_salience", "scene_salience", "active_relevance", "search_priority"):
            self.assertEqual(out[key].count_nonzero().item(), 0)

    def test_auditory_update_does_not_rewrite_visual_object_belief(self):
        _, prior = self.model(self.first)
        for dt in (0.0, 2.0):
            with self.subTest(dt=dt):
                event = replace(
                    self.first, dt_seconds=torch.full((1,), dt),
                    visual=replace(self.first.visual, fresh=torch.zeros_like(self.first.visual.fresh)),
                    global_visual=replace(self.first.global_visual,
                                          fresh=torch.zeros_like(self.first.global_visual.fresh)),
                    geometry=replace(self.first.geometry, fresh=torch.zeros_like(self.first.geometry.fresh)),
                    body=replace(self.first.body, fresh=torch.zeros_like(self.first.body.fresh)))
                stale = replace(event, auditory=replace(
                    event.auditory, fresh=torch.zeros_like(event.auditory.fresh)))
                out, state = self.model(event, prior)
                _, control = self.model(stale, prior)
                # With the same elapsed time, only new sound can change the scene.
                torch.testing.assert_close(state.objects, control.objects, rtol=0, atol=0)
                self.assertGreater((state.scene-control.scene).abs().max().item(), 1e-6)
                self.assertFalse(out["observed_now"].any())
                self.assertFalse(out["global_observed_now"].any())
                if dt == 0.0:
                    torch.testing.assert_close(control.objects, prior.objects, rtol=0, atol=0)
                    torch.testing.assert_close(control.scene, prior.scene, rtol=0, atol=0)
                else:
                    self.assertLess(control.objects.norm().item(), prior.objects.norm().item())
                    self.assertLess(control.scene.norm().item(), prior.scene.norm().item())

    def test_empty_object_scene_still_observes_background(self):
        background = replace(self.first, track_ids=((None, None, None),),
                             auditory=absent(self.first.auditory), body=absent(self.first.body))
        out, state = self.model(background)
        self.assertFalse(state.object_seen.any())
        self.assertTrue(out["global_observed_now"].all())
        self.assertTrue(out["fusion_has_history"].all())
        self.assertGreater(state.scene.abs().sum().item(), 0)
        self.assertEqual(out["passive_salience"].count_nonzero().item(), 0)
        self.assertEqual(out["active_relevance"].count_nonzero().item(), 0)
        self.assertGreater(out["scene_salience"].item(), 0)
        target = torch.ones_like(out["global_prediction_mean"])
        loss = masked_gaussian_nll(out["global_prediction_mean"], out["global_prediction_log_variance"],
                                   target, torch.ones_like(target, dtype=torch.bool)).mean()
        loss.backward()
        self.assertGreater(self.model.global_encoder.weight.grad.abs().sum().item(), 0)
        self.assertGreater(self.model.global_prediction.weight.grad.abs().sum().item(), 0)

    def test_prediction_backward_reaches_temporal_gain_and_decay(self):
        _, prior = self.model(self.first)
        out, _ = self.model(frame(self.config, seed=31, dt=2.0), prior)
        target = torch.ones_like(out["prediction_mean"])
        known = out['history_valid'][..., None].expand_as(target)
        loss = masked_gaussian_nll(out["prediction_mean"], out["prediction_log_variance"], target, known).mean()
        loss.backward()
        for name in ("visual_encoder.weight", "global_encoder.weight", "geometry_encoder.weight",
                     "object_cell.cell.weight_ih", "object_cell.gain.weight", "object_cell.raw_rate",
                     "scene_cell.cell.weight_ih", "scene_cell.gain.weight", "scene_cell.raw_rate",
                     "prediction.weight"):
            grad = dict(self.model.named_parameters())[name].grad
            self.assertIsNotNone(grad, name)
            self.assertTrue(torch.isfinite(grad).all(), name)
            self.assertGreater(grad.abs().sum().item(), 0, name)

    def test_state_reset_control_and_feature_version_are_explicit(self):
        _, prior = self.model(self.first)
        later = frame(self.config, seed=15)
        reset, _ = self.model(later, prior, carry_state=False)
        fresh, _ = self.model(later)
        torch.testing.assert_close(reset["fusion"], fresh["fusion"], rtol=0, atol=0)
        with self.assertRaises(ValueError):
            self.model(replace(later, feature_version="different-encoder"), prior)
        with self.assertRaises(ValueError):
            self.model(replace(later, dt_seconds=torch.tensor([-0.1])), prior)
        with self.assertRaises(ValueError):
            self.model(replace(later, track_ids=(("one", "one", None),)), prior)

    def test_unknown_prediction_targets_do_not_add_loss_or_gradient(self):
        mean = torch.tensor([[[1., 2.]], [[3., 4.]]], requires_grad=True)
        logv = torch.zeros_like(mean, requires_grad=True)
        target = torch.tensor([[[2., float("nan")]], [[float("nan"), float("nan")]]])
        known = torch.tensor([[[True, False]], [[False, False]]])
        result = masked_gaussian_nll(mean, logv, target, known)
        torch.testing.assert_close(result, torch.tensor([0.5, 0.]))
        result.sum().backward()
        torch.testing.assert_close(mean.grad, torch.tensor([[[-1., 0.]], [[0., 0.]]]))

    def test_same_process_weight_reload_reproduces_prefix_outputs(self):
        buffer = io.BytesIO()
        torch.save(self.model.state_dict(), buffer)
        buffer.seek(0)
        loaded = TemporalVision(self.config).eval()
        loaded.load_state_dict(torch.load(buffer, map_location="cpu", weights_only=True))
        left = right = None
        for i in range(4):
            item = frame(self.config, seed=50+i, dt=0.1*(i+1))
            expected, left = self.model(item, left)
            actual, right = loaded(item, right)
            for key in expected:
                torch.testing.assert_close(actual[key], expected[key], rtol=0, atol=0)


if __name__ == "__main__":
    assert not torch.cuda.is_available(), "this mechanism runner must hide CUDA"
    unittest.main()
