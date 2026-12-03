"""CPU loss/causality checks. No optimizer step, DINO weights or edge execution."""
from copy import deepcopy
import unittest

import numpy as np
import torch

from corpus import make_scene
from experiment import (TrainingModel, PLAN, batch_window, event_at, losses,
                        masked_bce, summarize_scene)


def fixture(seed=83, frames=12):
    scene = make_scene(seed, "approach", frames=frames)
    rng = np.random.default_rng(seed)
    def unit(shape):
        values = rng.normal(size=shape).astype(np.float32)
        return values/np.maximum(np.linalg.norm(values, axis=-1, keepdims=True), 1e-8)
    scene.update(global_values=unit((frames, 384)), region_values=unit((frames, 2, 384)),
                 region_known=scene["known"].copy(), query=unit((384,)))
    scene["global_values"][~scene["observed"]] = np.nan
    scene["region_values"][~scene["known"]] = np.nan
    return scene


class ExperimentMechanisms(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(73)
        self.model = TrainingModel("fixture").eval()

    def test_future_data_cannot_change_current_state_or_outputs(self):
        a = fixture()
        b = deepcopy(a)
        for key in ("geometry", "global_values", "region_values", "passive_target", "active_target"):
            b[key][5:] = 99.
        first = batch_window([a], [0], [0], 10, "cpu")
        changed = batch_window([b], [0], [0], 10, "cpu")
        sa = sb = None
        for t in range(5):
            oa, sa = self.model(event_at(first, t, "fixture"), sa)
            ob, sb = self.model(event_at(changed, t, "fixture"), sb)
            for key in oa:
                torch.testing.assert_close(oa[key], ob[key], rtol=0, atol=0)

    def test_training_objective_reaches_exported_fusion_and_both_routers(self):
        batch = batch_window([fixture(), fixture(97)], [0, 1], [0, 0], 10, "cpu")
        state, total = None, 0.
        for t in range(8):
            out, state = self.model(event_at(batch, t, "fixture"), state)
            total = total+losses(out, batch, t).mean()
        total.backward()
        for name in ("core.fusion_head.weight", "core.passive_head.0.weight",
                     "core.active_head.0.weight", "core.query_encoder.weight",
                     "core.object_cell.gain.weight", "core.scene_cell.gain.weight",
                     "fusion_decoder.weight"):
            grad = dict(self.model.named_parameters())[name].grad
            self.assertIsNotNone(grad, name)
            self.assertTrue(torch.isfinite(grad).all(), name)
            self.assertGreater(grad.abs().sum().item(), 0, name)

    def test_unknown_next_visual_targets_do_not_produce_nan_gradients(self):
        scene = fixture()
        scene["observed"][4] = False
        scene["known"][4] = False
        scene["region_known"][4] = False
        scene["global_values"][4] = np.nan
        scene["geometry"][4] = np.nan
        batch = batch_window([scene], [0], [0], 10, "cpu")
        out, _ = self.model(event_at(batch, 3, "fixture"))
        loss = losses(out, batch, 3).mean()
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        for name, parameter in self.model.named_parameters():
            if parameter.grad is not None:
                self.assertTrue(torch.isfinite(parameter.grad).all(), name)

    def test_initial_parameter_tensors_match_across_encoder_version_strings(self):
        torch.manual_seed(1701)
        a = TrainingModel("v2")
        torch.manual_seed(1701)
        b = TrainingModel("v3")
        for key, value in a.state_dict().items():
            torch.testing.assert_close(value, b.state_dict()[key], rtol=0, atol=0)

    def test_false_focus_counts_transitions_instead_of_each_video_frame(self):
        base = {"dt": .2, "observed": True, "known": np.array([True, True]),
                "passive": np.array([.9, .1]), "active": np.array([.1, .1]),
                "passive_target": np.array([0., 0.]), "active_target": np.array([0., 0.]),
                "query_known": True, "geometry_mse": None}
        summary = summarize_scene([deepcopy(base) for _ in range(10)])
        self.assertAlmostEqual(summary["false_focus_per_minute"], 30.)
        self.assertEqual(summary["unsupported_query_selection_rate"], 0.)
        self.assertIsNone(summary["miss_rate"])


    def test_missing_frames_do_not_reset_focus_or_count_as_absence(self):
        base = {"dt": .2, "observed": True, "known": np.array([True, True]),
                "passive": np.array([.9, .1]), "active": np.array([.9, .1]),
                "passive_target": np.array([0., 0.]), "active_target": np.array([0., 0.]),
                "query_known": True, "geometry_mse": None}
        missing = deepcopy(base)
        missing["known"][:] = False
        missing["observed"] = False
        summary = summarize_scene([base, missing, base])
        self.assertAlmostEqual(summary["false_focus_per_minute"], 150.)
        self.assertEqual(summary["unsupported_query_frames"], 2)
        self.assertEqual(summary["unsupported_query_selection_rate"], 1.)


    def test_search_target_is_unknown_when_current_visual_frame_is_missing(self):
        scene = fixture()
        t = 3
        scene["observed"][t] = False
        scene["known"][t] = False
        scene["region_known"][t] = False
        batch = batch_window([scene], [0], [0], 10, "cpu")
        out, _ = self.model(event_at(batch, t, "fixture"))
        batch["search_target"][:, t] = 0.
        absent_loss = losses(out, batch, t)
        batch["search_target"][:, t] = 1.
        present_loss = losses(out, batch, t)
        torch.testing.assert_close(absent_loss, present_loss, rtol=0, atol=0)
        torch.testing.assert_close(absent_loss, torch.zeros_like(absent_loss), rtol=0, atol=0)

    def test_masked_classification_preserves_per_scene_weighting(self):
        prob = torch.tensor([[.8, .2], [.8, .2]])
        target = torch.tensor([[1., 0.], [1., 0.]])
        known = torch.tensor([[True, True], [True, False]])
        each = masked_bce(prob, target, known)
        torch.testing.assert_close(each[0], each[1])


if __name__ == "__main__":
    torch.set_num_threads(1)
    unittest.main()
