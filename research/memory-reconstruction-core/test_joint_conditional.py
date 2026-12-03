"""Pure mechanism tests. No training, original examples, or old checkpoints."""
import unittest
import numpy as np
import reconstruct as base
import joint_conditional as joint


def synthetic_batch(step=0):
    """Four hand-authored rows; deliberately not make_examples or a fit slice."""
    schema = base.synthetic_schema()
    cues = {"switch_a": "off", "switch_b": "off", "zone": "z0",
            "season": "s0", "beacon": "b1"}
    mask = {v.key: v.key in ("region", "phase", "badge") for v in schema.fields}
    xs, ys = [], []
    for row in range(4):
        mode = row % 2
        target = [mode, mode, 0, 0, (row + step) % 8, 0]
        values = {v.key: v.categories[target[j]] for j, v in enumerate(schema.fields)}
        xs.append(base.encode(values, mask, cues, schema))
        ys.append(target)
    return np.stack(xs), np.asarray(ys, dtype=np.int64), np.tile(
        np.asarray([not mask[v.key] for v in schema.fields], dtype=bool), (4, 1))


class JointMechanisms(unittest.TestCase):
    def setUp(self):
        self.schema = base.synthetic_schema()
        self.states = joint.state_table(self.schema)
        self.values = np.zeros((2, 6), dtype=np.int64)
        self.known = np.zeros((2, 6), dtype=bool)
        self.known[:, 2:4] = True
        self.logits = np.random.default_rng(511).normal(size=(2, 512))

    def test_schema_cartesian_not_generator_support(self):
        self.assertEqual(self.states.shape, (512, 6))
        self.assertEqual(len(set(map(tuple, self.states))), 512)
        self.assertEqual(self.states[-1].tolist(), [1, 3, 1, 1, 7, 1])
        self.assertFalse(self.states.flags.writeable)
        self.assertTrue(any(row[1] != row[0] + 2*row[2] for row in self.states))
        with self.assertRaises(ValueError):
            joint.state_table(base.synthetic_schema(True))

    def test_normalization_and_structural_zeros(self):
        result = joint.condition_logits(self.logits, self.values, self.known, self.schema)
        np.testing.assert_allclose(np.exp(result.joint_log_probabilities).sum(1), 1, atol=1e-14)
        compatible = ((self.states[None] == self.values[:, None]) | ~self.known[:, None]).all(2)
        self.assertTrue(np.isneginf(result.joint_log_probabilities[~compatible]).all())
        base._check_prediction(result, self.schema, 2)
        offset = 0
        for j, k in enumerate(joint.CARDS):
            if self.known[0, j]:
                np.testing.assert_array_equal(result.probabilities[:, offset:offset+k], [[1., 0.]]*2)
            offset += k

    def test_large_logit_shift_is_stable(self):
        original = joint.condition_logits(self.logits, self.values, self.known, self.schema)
        shifted = joint.condition_logits(self.logits+10000, self.values, self.known, self.schema)
        np.testing.assert_allclose(original.probabilities, shifted.probabilities, atol=1e-12, rtol=0)

    def test_second_conditioning_matches_direct(self):
        first = joint.condition_logits(self.logits, self.values, self.known, self.schema)
        extra = self.known.copy()
        extra[:, 0] = True
        values = self.values.copy()
        values[1, 0] = 1
        twice = joint.condition_log_probabilities(first.joint_log_probabilities, values, extra, self.schema)
        direct = joint.condition_logits(self.logits, values, extra, self.schema)
        np.testing.assert_allclose(twice.joint_log_probabilities, direct.joint_log_probabilities, atol=2e-14)
        np.testing.assert_allclose(twice.probabilities, direct.probabilities, atol=2e-14)

    def test_correlated_bimodal_joint_is_not_product_of_marginals(self):
        weights = np.full((1, 512), -np.inf)
        weights[0, [0, 320]] = np.log(.5)  # (round,t0) and (square,t1)
        known = np.zeros((1, 6), dtype=bool)
        values = np.zeros((1, 6), dtype=np.int64)
        result = joint.condition_log_probabilities(weights, values, known, self.schema)
        np.testing.assert_array_equal(result.probabilities[0, :4], [.5, .5, .5, .5])
        p = np.exp(result.joint_log_probabilities[0])
        illegal = (self.states[:, 0] != self.states[:, 1])
        self.assertEqual(float(p[illegal].sum()), 0.)
        self.assertEqual(float(result.probabilities[0, 0]*result.probabilities[0, 3]
                               + result.probabilities[0, 1]*result.probabilities[0, 2]), .5)
        known[0, 0] = True
        clamped = joint.condition_log_probabilities(weights, values, known, self.schema)
        np.testing.assert_array_equal(clamped.probabilities[0, 2:6], [1., 0., 0., 0.])

    def test_empty_support_and_nonfinite_inputs_rejected(self):
        with self.assertRaises(ValueError):
            joint.condition_log_probabilities(np.full((2, 512), -np.inf), self.values, self.known, self.schema)
        for value in (np.nan, np.inf, -np.inf):
            invalid = self.logits.copy()
            invalid[0, 0] = value
            with self.assertRaises(ValueError):
                joint.condition_logits(invalid, self.values, self.known, self.schema)
        with self.assertRaises(ValueError):
            joint.condition_logits(self.logits, self.values.astype(float), self.known, self.schema)

    def test_unknown_payload_not_a_feature(self):
        mask = {v.key: v.key == "phase" for v in self.schema.fields}
        a = base.encode({"phase": "p0", "inscription": "i0"}, mask, {}, self.schema)
        b = base.encode({"phase": "p0", "inscription": object()}, mask, {}, self.schema)
        np.testing.assert_array_equal(a, b)
        corrupted = a.copy()
        corrupted[0] = 1
        with self.assertRaises(ValueError):
            joint.visible_arrays(corrupted[None], self.schema)

    def test_target_masks_and_known_values_are_checked(self):
        x, y, missing = synthetic_batch()
        joint._targets(x, y, missing, self.schema)
        changed = y.copy()
        changed[:, 2] = 1
        with self.assertRaises(ValueError):
            joint._targets(x, changed, missing, self.schema)
        changed_mask = missing.copy()
        changed_mask[:, 2] = True
        with self.assertRaises(ValueError):
            joint._targets(x, y, changed_mask, self.schema)
        changed[:, 2] = 0
        changed[:, 4] = 8
        with self.assertRaises(ValueError):
            joint._targets(x, changed, missing, self.schema)

    def test_all_observed_and_empty_batch(self):
        fully = joint.condition_logits(self.logits, self.values, np.ones((2, 6), bool), self.schema)
        self.assertTrue(np.all(np.exp(fully.joint_log_probabilities[:, 0]) == 1))
        empty = joint.condition_logits(np.empty((0, 512)), np.empty((0, 6), np.int64),
                                       np.empty((0, 6), bool), self.schema)
        self.assertEqual(empty.probabilities.shape, (0, 20))


class JointLossNumerics(unittest.TestCase):
    """Explicit zero-update loss/backward regression, separate from pure tests."""
    diagnostic_counts = {"loss_calls": 0, "backward_calls": 0, "optimizer_calls": 0,
                         "finite_difference_losses": 0, "network_forwards": 0}

    def test_large_common_logit_shifts_preserve_loss_and_gradient(self):
        torch = base._torch()
        schema = base.synthetic_schema()
        x, y, missing = synthetic_batch()
        _, values, known, _ = joint.visible_arrays(x, schema)
        compatible = ((joint.state_table(schema)[None] == values[:, None]) | ~known[:, None]).all(2)
        self.assertTrue(np.all(compatible.sum(1) == 64))
        expected_gradient = compatible.astype(np.float64)/64
        expected_gradient[np.arange(4), np.ravel_multi_index(y.T, joint.CARDS)] -= 1
        expected_gradient /= missing.sum()
        expected_loss = np.log(64)/3
        for shift in (0., float(2**25), -float(2**25)):
            logits = torch.full((4, 512), shift, dtype=torch.float32, requires_grad=True)
            self.diagnostic_counts["loss_calls"] += 1
            loss = joint.joint_nll(logits, x, y, missing, schema)
            self.diagnostic_counts["backward_calls"] += 1
            loss.backward()
            with self.subTest(shift=shift, check="loss"):
                np.testing.assert_allclose(float(loss.detach()), expected_loss, atol=2e-7, rtol=0)
            with self.subTest(shift=shift, check="gradient"):
                np.testing.assert_allclose(logits.grad.numpy(), expected_gradient, atol=2e-8, rtol=0)


if __name__ == "__main__":
    unittest.main()
