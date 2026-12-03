"""CPU checks for the full-vocabulary native replay comparator."""
import unittest
from types import SimpleNamespace

import numpy as np

from native_replay import comparison, full_row, ids_sha


def logprobs(probabilities):
    with np.errstate(divide="ignore"):
        return np.log(np.asarray(probabilities, dtype=np.float64))


def as_entries(row):
    return {i: SimpleNamespace(logprob=float(value)) for i, value in enumerate(row)}


class ReplayComparatorTest(unittest.TestCase):
    def test_aligned_distribution(self):
        probabilities = logprobs([0.50, 0.30, 0.20, 0.0])
        actual = full_row(as_entries(probabilities), 4)
        result = comparison(probabilities, actual)
        self.assertTrue(result["within_tolerance"])
        self.assertEqual(result["tv"], 0.0)

    def test_top_one_can_hide_a_changed_tail(self):
        result = comparison(logprobs([0.6, 0.25, 0.15]), logprobs([0.6, 0.15, 0.25]))
        self.assertTrue(result["same_top1"])
        self.assertFalse(result["within_tolerance"])
        self.assertAlmostEqual(result["tv"], 0.10)

    def test_missing_support_is_observable(self):
        result = comparison(logprobs([0.6, 0.4, 0.0]), logprobs([0.6, 0.39, 0.01]))
        self.assertFalse(result["same_support"])
        self.assertFalse(result["within_tolerance"])

    def test_invalid_and_truncated_rows(self):
        for values, size in (([0.6, 0.4], 3), ([0.4, 0.4], 2), ([0.9, np.nan], 2)):
            with self.subTest(values=values), self.assertRaises(ValueError):
                full_row(as_entries(logprobs(values)), size)

    def test_prefix_identity_preserves_order_and_length(self):
        self.assertNotEqual(ids_sha([2, 1]), ids_sha([1, 2]))
        self.assertNotEqual(ids_sha([1, 2]), ids_sha([1, 2, 0]))


if __name__ == "__main__":
    unittest.main()
