"""Synthetic statistics only; no Core, network, model, or device imports."""
import copy
from fractions import Fraction
import inspect
import itertools
import math
import random
import unittest

import analysis as a

ARMS = ("B0", "MTP5")
LABELS = {"S-xg": ("city-a", "city-b", "city-c"), "S-gd": ("city-a", "city-b", "city-c")}
CASES = tuple(f"case-{i:02}" for i in range(16))
SEEDS = tuple(range(6100, 6108))


def city_rows(shift=False):
    rows = []
    for name, categories in LABELS.items():
        for arm in ARMS:
            for seed in a.SENTINEL_SEEDS:
                j = (0 if arm == ARMS[0] else 1) if shift else seed % 3
                rows.append(dict(sentinel=name, arm=arm, seed=seed, valid=True, category=categories[j]))
    return rows


def v6_rows(shift=False):
    return [dict(case=case, arm=arm, seed=seed, valid=True,
                 z=[20.0 if j == (0 if arm == ARMS[0] else 1) else 0.0 for j in range(7)]
                 if shift else [float((seed + j) % 5) for j in range(7)])
            for case in CASES for arm in ARMS for seed in SEEDS]


def v6(rows, permutations=31):
    return a.analyze_v6(rows, cases=CASES, seeds=SEEDS, arms=ARMS, permutations=permutations)


class CityMathTests(unittest.TestCase):
    def test_pearson_df2_and_total_variation(self):
        result = a.city_test([[250, 150, 100], [150, 150, 200]])
        statistic = 2 * (2500 / 200 + 2500 / 150)
        self.assertAlmostEqual(result['statistic'], statistic)
        self.assertAlmostEqual(result['p_value'], math.exp(-statistic / 2), places=25)
        self.assertEqual(result['df'], 2)
        self.assertAlmostEqual(result['total_variation'], 0.2)

    def test_zero_declared_column_is_kept_and_only_df_changes(self):
        result = a.city_test([[300, 200, 0], [200, 300, 0]])
        self.assertEqual(result['counts'], [[300, 200, 0], [200, 300, 0]])
        self.assertEqual(result['column_totals'], [500, 500, 0])
        self.assertEqual(result['active_columns_for_df'], [0, 1])
        self.assertEqual(result['df'], 1)
        self.assertEqual(result['statistic'], 40)
        self.assertEqual(result['p_value'], math.erfc(math.sqrt(20)))

    def test_sparse_two_category_exact_known_tail(self):
        result = a.city_test([[4, 0, 0], [0, 4, 0]])
        self.assertEqual(result['method'], 'FIXED_MARGIN_EXACT_PEARSON_TAIL')
        self.assertEqual(result['p_value'], 2 / 70)
        self.assertEqual(result['exact']['tail_numerator'], '2')
        self.assertEqual(result['exact']['denominator'], '70')
        self.assertEqual(result['exact']['tables_enumerated'], 5)

    def test_sparse_three_category_tail_matches_individual_assignment_oracle(self):
        # Independent exhaustive labelled-subject reference, not the same table loop.
        labels = [0, 0, 0, 1, 1, 1, 2, 2]
        target = [[3, 0, 1], [0, 3, 1]]
        def pearson(first):
            second = [labels.count(j) - first[j] for j in range(3)]
            return sum((Fraction(row[j]) - Fraction(labels.count(j), 2)) ** 2
                       / Fraction(labels.count(j), 2) for row in (first, second) for j in range(3))
        score = pearson(target[0])
        exceed = sum(pearson([sum(labels[i] == j for i in subset) for j in range(3)]) >= score
                     for subset in itertools.combinations(range(8), 4))
        result = a.city_test(target)
        self.assertEqual(result['p_value'], exceed / math.comb(8, 4))
        for order in itertools.permutations(range(3)):
            moved = [[row[j] for j in order] for row in target]
            self.assertEqual(a.city_test(moved)['p_value'], result['p_value'])
        self.assertEqual(a.city_test(target[::-1])['p_value'], result['p_value'])

    def test_expected_five_boundary_and_real_plan_sparse_counts(self):
        at_five = a.city_test([[10, 490, 0], [0, 500, 0]])
        below = a.city_test([[9, 491, 0], [0, 500, 0]])
        self.assertEqual(at_five['minimum_active_expected'], 5)
        self.assertEqual(at_five['method'], 'PEARSON_CHI_SQUARE_DF_1')
        self.assertEqual(below['minimum_active_expected'], 4.5)
        self.assertEqual(below['method'], 'FIXED_MARGIN_EXACT_PEARSON_TAIL')
        self.assertEqual(below['p_value'], 2 * math.comb(991, 491) / math.comb(1000, 500))

    def test_degenerate_and_no_observed_shift(self):
        result = a.city_test([[0, 500, 0], [0, 500, 0]])
        self.assertEqual(result['p_value'], 1)
        self.assertEqual(result['df'], 0)
        self.assertEqual(result['counts'], [[0, 500, 0], [0, 500, 0]])
        self.assertEqual(a.city_test([[2, 2, 0], [2, 2, 0]])['p_value'], 1)

    def test_holm_order_stop_monotonicity_and_boundary(self):
        both = a.holm_two({'second': 0.0009, 'first': 0.0004})
        self.assertTrue(all(x['rejected'] for x in both.values()))
        self.assertEqual(both['first']['holm_adjusted_p'], 0.0008)
        self.assertEqual(both['second']['holm_adjusted_p'], 0.0009)
        neither = a.holm_two({'second': 0.0007, 'first': 0.0006})
        self.assertFalse(any(x['rejected'] for x in neither.values()))
        self.assertEqual(neither['second']['holm_adjusted_p'], 0.0012)
        self.assertTrue(all(x['rejected'] for x in a.holm_two({'a': 0.0005, 'b': 0.0005}).values()))
        values = {'b': 0.0009, 'a': 0.0004}
        self.assertEqual(a.holm_two(dict(reversed(list(values.items())))), a.holm_two(values))

    def test_bad_tables_and_probabilities_rejected(self):
        for counts in ([[True, 1, 1], [1, 1, 1]], [[-1, 1, 1], [1, 1, 1]],
                       [[0, 0, 0], [1, 1, 1]], [[1, 2], [1, 2]]):
            with self.assertRaises(ValueError):
                a.city_test(counts)
        for values in ({'a': 0.1}, {'a': float('nan'), 'b': 0.2}, {'a': True, 'b': 0.2}):
            with self.assertRaises(ValueError):
                a.holm_two(values)


class CompletenessTests(unittest.TestCase):
    def test_complete_sentinel_null_and_shift_without_equivalence(self):
        null = a.analyze_sentinels(city_rows(), categories_by_sentinel=LABELS)
        self.assertEqual(null['status'], 'EVALUATED')
        self.assertEqual(null['decision'], 'NO_DETECTED_SHIFT_ON_FIXED_SUITE')
        self.assertFalse(null['equivalence_test'])
        self.assertEqual(null['audit']['received_rows'], 2000)
        self.assertEqual(null['sentinels']['S-xg']['counts'], [[167, 167, 166]] * 2)
        shifted = a.analyze_sentinels(city_rows(True), categories_by_sentinel=LABELS)
        self.assertEqual(shifted['decision'], 'SHIFT_DETECTED')
        self.assertEqual(shifted['sentinels']['S-gd']['test']['total_variation'], 1)

    def test_sentinel_bad_missing_duplicate_and_extra_never_green(self):
        base = city_rows()
        bad = copy.deepcopy(base); bad[0]['valid'] = False
        missing = base[1:]
        duplicate = base + [base[0]]
        unknown = copy.deepcopy(base); unknown[0]['category'] = 'not-planned'
        extra = base + [dict(sentinel='extra', arm=ARMS[0], seed=0, valid=True, category='city-a')]
        for rows in (bad, missing, duplicate, unknown, extra):
            result = a.analyze_sentinels(rows, categories_by_sentinel=LABELS)
            self.assertEqual(result['status'], 'NOT_EVALUABLE')
            self.assertIsNone(result['decision']); self.assertIsNone(result['holm'])
            self.assertTrue(result['audit']['issues'])
            self.assertEqual(result['audit']['received_rows'], len(rows))
        result = a.analyze_sentinels(duplicate, categories_by_sentinel=LABELS)
        self.assertEqual(sum(result['sentinels']['S-xg']['counts'][0]), 501)
        self.assertEqual(result['audit']['groups'][0]['duplicate_seeds'], [{'seed': 0, 'rows': 2}])

    def test_v6_incomplete_invalid_and_misbound_seed_are_not_evaluable(self):
        base = v6_rows()
        variants = [base[1:], base + [base[0]]]
        for key, value in [('valid', False), ('valid', 1), ('z', [0.0] * 6),
                           ('z', [float('inf')] + [0] * 6), ('z', [False] + [0] * 6),
                           ('seed', 7100), ('seed', True), ('arm', 'unexpected')]:
            rows = copy.deepcopy(base); rows[0][key] = value; variants.append(rows)
        for rows in variants:
            result = v6(rows)
            self.assertEqual(result['status'], 'NOT_EVALUABLE')
            self.assertIsNone(result['p_value']); self.assertIsNone(result['decision'])
            self.assertEqual(result['permutations_evaluated'], 0)
            self.assertEqual(result['audit']['received_rows'], len(rows))
        # One invalid case does not erase the remaining descriptive case effects.
        self.assertIsNone(v6(base[1:])['case_effects'][0]['squared_l2'])
        self.assertIsNotNone(v6(base[1:])['case_effects'][1]['squared_l2'])

    def test_plan_requires_exact_cases_seeds_categories_and_distinct_arms(self):
        for cases, seeds in [(CASES[:-1], SEEDS), (CASES, SEEDS[:-1]),
                             (CASES, SEEDS[:-1] + (SEEDS[0],))]:
            with self.assertRaises(ValueError):
                a.analyze_v6([], cases=cases, seeds=seeds)
        with self.assertRaises(ValueError):
            a.analyze_v6([], cases=CASES, seeds=SEEDS, arms=('same', 'same'))
        with self.assertRaises(ValueError):
            a.analyze_sentinels([], categories_by_sentinel={'one': ('a', 'b', 'c')})
        with self.assertRaises(ValueError):
            a.analyze_sentinels([], categories_by_sentinel={'one': ('a', 'b', 'c'), 'two': ('a', 'a', 'c')})


class V6Tests(unittest.TestCase):
    def test_projection_translation_extreme_finite_and_ties(self):
        z = [-3, 2, 0, 1, -5, 0.25, 0.5]
        for x, y in zip(a.softmax_projection(z), a.softmax_projection([v + 100 for v in z])):
            self.assertAlmostEqual(x, y, places=14)
        extreme = float.fromhex('0x1.fffffffffffffp+1023')
        for row in ([extreme] + [-extreme] * 6, [extreme] * 7, [-extreme] * 7):
            projection = a.softmax_projection(row)
            self.assertTrue(all(math.isfinite(x) and 0 <= x <= 1 for x in projection))
            self.assertAlmostEqual(math.fsum(projection), 1)
        self.assertEqual(a.softmax_projection([extreme] + [-extreme] * 6), (1, 0, 0, 0, 0, 0, 0))
        rows = v6_rows()
        for row in rows: row['z'] = [0.0] * 7
        result = v6(rows, 7)
        self.assertEqual(result['case_effects'][0]['argmax_counts'][ARMS[0]], [8, 0, 0, 0, 0, 0, 0])
        self.assertEqual(result['case_effects'][0]['argmax_tie_rows'][ARMS[0]], 8)

    def test_known_no_shift_and_clear_shift_plus_one(self):
        null = v6(v6_rows(), 99)
        shifted = v6(v6_rows(True), 199)
        self.assertEqual(null['statistic'], 0); self.assertEqual(null['p_value'], 1)
        self.assertEqual(shifted['tail_count'], 0)
        self.assertEqual(shifted['p_value'], 1 / 200)
        self.assertGreater(shifted['statistic'], 1.99)
        self.assertIsNone(shifted['decision'])  # Small-B checks cannot masquerade as the formal test.
        self.assertEqual(shifted['mode'], 'SYNTHETIC_REDUCED_PERMUTATIONS')

    def test_primary_statistic_is_case_mean_of_squared_vector_distance(self):
        rows = v6_rows(True)
        for row in rows:
            if row['case'] != CASES[0]: row['z'] = [0.0] * 7
        result = v6(rows, 11)
        self.assertAlmostEqual(result['statistic'], result['case_effects'][0]['squared_l2'] / 16)
        self.assertTrue(all(x['squared_l2'] == 0 for x in result['case_effects'][1:]))
        self.assertEqual(result['actions'], list(a.ACTIONS))

    def test_fixed_seed_canonical_rows_and_no_input_mutation(self):
        rows = v6_rows(True); original = copy.deepcopy(rows)
        first = v6(rows, 23)
        self.assertEqual(rows, original)
        random.Random(7).shuffle(rows)
        second = v6(rows, 23)
        self.assertEqual(first, second)
        self.assertEqual(first['analysis_seed'], 20261116)
        self.assertEqual(first['permutations_evaluated'], 23)
        self.assertEqual(first['p_value'], (first['tail_count'] + 1) / 24)

    def test_formal_default_really_runs_9999_and_cannot_claim_equivalence(self):
        self.assertEqual(inspect.signature(a.analyze_v6).parameters['permutations'].default, 9999)
        result = a.analyze_v6(v6_rows(), cases=CASES, seeds=SEEDS)
        self.assertEqual(result['permutations_evaluated'], 9999)
        self.assertEqual(result['tail_count'], 9999)
        self.assertEqual(result['p_value'], 1)
        self.assertEqual(result['decision'], 'NO_DETECTED_SHIFT_ON_FIXED_SUITE')
        self.assertFalse(result['equivalence_test'])
        for bad in (0, True, 10000):
            with self.assertRaises(ValueError):
                v6([], bad)


if __name__ == '__main__':
    unittest.main()
