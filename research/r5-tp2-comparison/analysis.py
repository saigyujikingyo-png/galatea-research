"""Offline, standard-library R5 statistics; no Core decoder or request execution."""
from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
import math
import random

ACTIONS = ("THINK", "RECALL", "SPEAK", "ASK", "ACT", "REST", "SILENT")
SENTINEL_SEEDS = tuple(range(500))
SENTINEL_ALPHA = 0.001
V6_ALPHA = 0.01
PERMUTATIONS = 9999
ANALYSIS_SEED = 20261116


def _names(values: Sequence[str], size: int, name: str) -> tuple[str, ...]:
    result = tuple(values)
    if (len(result) != size or any(not isinstance(x, str) or not x for x in result)
            or len(set(result)) != size):
        raise ValueError(f"{name}: expected {size} unique nonempty strings")
    return result


def _seeds(values: Sequence[int], size: int) -> tuple[int, ...]:
    result = tuple(values)
    if (len(result) != size or any(type(x) is not int for x in result)
            or len(set(result)) != size):
        raise ValueError(f"expected {size} unique integer replicate seeds")
    return result


def softmax_projection(z: Sequence[float]) -> tuple[float, ...]:
    """Analysis-only softmax(z / .7), not the Host's masked/biased selection."""
    if not isinstance(z, (list, tuple)) or len(z) != 7:
        raise ValueError("expected seven decoded finite z values")
    if any(type(x) not in (int, float) for x in z):
        raise ValueError("z values must be numeric, not booleans")
    try:
        values = tuple(float(x) for x in z)
    except (ValueError, OverflowError) as exc:
        raise ValueError("z must be finite") from exc
    if not all(math.isfinite(x) for x in values):
        raise ValueError("z must be finite")
    top = max(values)
    # Subtract before dividing. A finite extreme difference may become -inf;
    # exp(-inf)=0 is the correct saturated weight, never inf/inf or NaN.
    weights = tuple(math.exp((x - top) / 0.7) for x in values)
    total = math.fsum(weights)
    return tuple(x / total for x in weights)


def city_test(counts: Sequence[Sequence[int]]) -> dict:
    """Pearson upper tail for a 2x3 table, preserving all declared columns."""
    table = [list(row) for row in counts]
    if (len(table) != 2 or any(len(row) != 3 for row in table)
            or any(type(x) is not int or x < 0 for row in table for x in row)):
        raise ValueError("expected a 2x3 nonnegative integer table")
    sizes = [sum(row) for row in table]
    if min(sizes) <= 0:
        raise ValueError("both arms must have observations")
    total = sum(sizes)
    columns = [table[0][j] + table[1][j] for j in range(3)]
    active = [j for j, c in enumerate(columns) if c]
    expected = [[n * c / total for c in columns] for n in sizes]
    df = len(active) - 1
    # Integer score has a common denominator for every fixed-margin table.
    # Exact-tail ties are therefore exact, not a floating-point tolerance rule.
    common = math.lcm(*(columns[j] for j in active))
    def score(first: Sequence[int]) -> int:
        return sum((total * first[j] - sizes[0] * columns[j]) ** 2
                   * (common // columns[j]) for j in active)
    observed = score(table[0])
    statistic = observed / (sizes[0] * sizes[1] * common)
    minimum = min(expected[i][j] for i in range(2) for j in active)
    exact = None
    if df == 0:
        probability, method = 1.0, "DEGENERATE_ONE_POOLED_CATEGORY"
    elif minimum >= 5:
        probability = (math.exp(-statistic / 2) if df == 2
                       else math.erfc(math.sqrt(statistic / 2)))
        method = f"PEARSON_CHI_SQUARE_DF_{df}"
    else:
        # P(X=x | column totals, row totals) = product C(c_j,x_j) / C(N,n_A).
        # All feasible tables are included. No category merging or MC fallback.
        denominator = math.comb(total, sizes[0])
        tail = tables = 0
        c0, c1, c2 = columns
        for x0 in range(max(0, sizes[0] - c1 - c2), min(c0, sizes[0]) + 1):
            remainder = sizes[0] - x0
            for x1 in range(max(0, remainder - c2), min(c1, remainder) + 1):
                x2 = remainder - x1
                tables += 1
                if score((x0, x1, x2)) >= observed:
                    tail += math.comb(c0, x0) * math.comb(c1, x1) * math.comb(c2, x2)
        probability, method = tail / denominator, "FIXED_MARGIN_EXACT_PEARSON_TAIL"
        exact = {"tail_numerator": str(tail), "denominator": str(denominator),
                 "tables_enumerated": tables}
    return {"counts": table, "arm_totals": sizes, "column_totals": columns,
            "active_columns_for_df": active, "df": df, "expected_counts": expected,
            "minimum_active_expected": minimum, "statistic": statistic,
            "method": method, "p_value": probability, "exact": exact,
            "total_variation": 0.5 * math.fsum(abs(table[0][j] / sizes[0]
                                                   - table[1][j] / sizes[1]) for j in range(3))}


def holm_two(p_values: Mapping[str, float]) -> dict:
    """The two preregistered sentinel tests, family-wise alpha .001."""
    if len(p_values) != 2:
        raise ValueError("Holm family must contain both sentinel p-values")
    for value in p_values.values():
        if type(value) not in (int, float) or not math.isfinite(value) or not 0 <= value <= 1:
            raise ValueError("invalid p-value")
    result, previous, open_step = {}, 0.0, True
    for rank, (name, value) in enumerate(sorted(p_values.items(), key=lambda item: (item[1], item[0]))):
        multiplier = 2 - rank
        adjusted = min(1.0, max(previous, multiplier * value))
        threshold = SENTINEL_ALPHA / multiplier
        rejected = open_step and value <= threshold
        open_step = rejected
        result[name] = {"p_value": value, "holm_adjusted_p": adjusted,
                        "step_threshold": threshold, "rejected": rejected}
        previous = adjusted
    return result


def _collect(rows: Iterable[Mapping], field: str, ids: tuple[str, ...],
             seeds: tuple[int, ...], arms: tuple[str, ...], convert) -> tuple[dict, dict, dict]:
    """Audit every supplied row; never drop failures and then test survivors."""
    groups = {(name, arm): {"received_rows": 0, "valid_rows": 0,
                           "seed_counts": {}, "values": {}} for name in ids for arm in arms}
    issues, received = [], 0
    for index, row in enumerate(rows):
        received += 1
        if not isinstance(row, Mapping):
            issues.append({"row": index, "reason": "ROW_NOT_MAPPING"})
            continue
        name, arm, seed = row.get(field), row.get("arm"), row.get("seed")
        if not isinstance(name, str) or not isinstance(arm, str) or (name, arm) not in groups:
            issues.append({"row": index, "reason": "UNPLANNED_CASE_OR_ARM"})
            continue
        group = groups[(name, arm)]
        group["received_rows"] += 1
        if type(seed) is not int or seed not in seeds:
            issues.append({"row": index, "reason": "UNPLANNED_REPLICATE_SEED"})
            continue
        group["seed_counts"][seed] = group["seed_counts"].get(seed, 0) + 1
        if row.get("valid") is not True:
            issues.append({"row": index, "reason": "UPSTREAM_NOT_VALID"})
            continue
        try:
            value = convert(name, row)
        except (TypeError, ValueError, OverflowError):
            issues.append({"row": index, "reason": "INVALID_ANALYSIS_VALUE"})
            continue
        group["valid_rows"] += 1
        group["values"].setdefault(seed, []).append(value)
    audit_groups, values = [], {}
    for (name, arm), group in groups.items():
        missing = [s for s in seeds if s not in group["seed_counts"]]
        duplicate = [{"seed": s, "rows": group["seed_counts"][s]}
                     for s in seeds if group["seed_counts"].get(s, 0) > 1]
        if missing or duplicate:
            issues.append({field: name, "arm": arm, "reason": "MISSING_OR_DUPLICATE_SEEDS",
                           "missing_seeds": missing, "duplicate_seeds": duplicate})
        audit_groups.append({field: name, "arm": arm, "expected_rows": len(seeds),
                             "received_rows": group["received_rows"], "valid_rows": group["valid_rows"],
                             "missing_seeds": missing, "duplicate_seeds": duplicate})
        # Duplicates are retained for descriptive counts, never silently deduplicated.
        values[(name, arm)] = [v for s in seeds for v in group["values"].get(s, [])]
    audit = {"expected_rows": len(ids) * len(arms) * len(seeds), "received_rows": received,
             "groups": audit_groups, "issues": issues}
    return audit, values, groups


def analyze_sentinels(rows: Iterable[Mapping], *, categories_by_sentinel: Mapping[str, Sequence[str]],
                      arms: Sequence[str] = ("B0", "MTP5")) -> dict:
    ids = _names(tuple(categories_by_sentinel), 2, "sentinels")
    labels = {name: _names(categories_by_sentinel[name], 3, "categories") for name in ids}
    arms = _names(arms, 2, "arms")
    def convert(name, row):
        category = row.get("category")
        if not isinstance(category, str) or category not in labels[name]:
            raise ValueError("category is not one of the three preregistered labels")
        return labels[name].index(category)
    audit, values, _ = _collect(rows, "sentinel", ids, SENTINEL_SEEDS, arms, convert)
    complete = not audit["issues"]
    tests = {}
    for name in ids:
        counts = [[values[(name, arm)].count(j) for j in range(3)] for arm in arms]
        tests[name] = {"categories": list(labels[name]), "counts": counts,
                       "test": city_test(counts) if complete else None}
    holm = holm_two({name: tests[name]["test"]["p_value"] for name in ids}) if complete else None
    decision = None if not complete else ("SHIFT_DETECTED" if any(x["rejected"] for x in holm.values())
                                         else "NO_DETECTED_SHIFT_ON_FIXED_SUITE")
    return {"status": "EVALUATED" if complete else "NOT_EVALUABLE", "decision": decision,
            "arms": list(arms), "seeds": list(SENTINEL_SEEDS), "audit": audit, "sentinels": tests,
            "holm": holm, "family_alpha": SENTINEL_ALPHA, "equivalence_test": False}


def _mean(vectors: Sequence[Sequence[float]]) -> list[float]:
    return [math.fsum(row[j] for row in vectors) / len(vectors) for j in range(7)]


def _distance(first: Sequence[Sequence[float]], second: Sequence[Sequence[float]]) -> float:
    a, b = _mean(first), _mean(second)
    return math.fsum((b[j] - a[j]) ** 2 for j in range(7))


def analyze_v6(rows: Iterable[Mapping], *, cases: Sequence[str], seeds: Sequence[int],
               arms: Sequence[str] = ("B0", "MTP5"), permutations: int = PERMUTATIONS) -> dict:
    """16-case conditional reference test; reduced B is explicitly synthetic only."""
    cases, seeds, arms = _names(cases, 16, "cases"), _seeds(seeds, 8), _names(arms, 2, "arms")
    if type(permutations) is not int or not 1 <= permutations <= PERMUTATIONS:
        raise ValueError("permutations must be 1..9999; only 9999 is the formal plan")
    def convert(_name, row):
        z = row.get("z")
        projection = softmax_projection(z)
        top = max(z)
        return projection, z.index(top), sum(x == top for x in z)
    audit, values, groups = _collect(rows, "case", cases, seeds, arms, convert)
    complete = not audit["issues"]
    summaries, pooled = [], []
    for name in cases:
        by_arm = {arm: values[(name, arm)] for arm in arms}
        item = {"case": name,
                "valid_row_counts": {a: len(by_arm[a]) for a in arms},
                "argmax_counts": {a: [sum(x[1] == j for x in by_arm[a]) for j in range(7)] for a in arms},
                "argmax_tie_rows": {a: sum(x[2] > 1 for x in by_arm[a]) for a in arms},
                "means": None, "delta_second_minus_first": None, "squared_l2": None,
                "mean_vector_total_variation": None}
        case_complete = all(groups[(name, a)]["received_rows"] == len(seeds)
                            and all(groups[(name, a)]["seed_counts"].get(s) == 1
                                    and len(groups[(name, a)]["values"].get(s, [])) == 1
                                    for s in seeds) for a in arms)
        if case_complete:
            first, second = [[x[0] for x in by_arm[a]] for a in arms]
            ma, mb = _mean(first), _mean(second)
            delta = [mb[j] - ma[j] for j in range(7)]
            item.update(means={arms[0]: ma, arms[1]: mb}, delta_second_minus_first=delta,
                        squared_l2=_distance(first, second),
                        mean_vector_total_variation=0.5 * math.fsum(abs(x) for x in delta))
            pooled.append(first + second)
        summaries.append(item)
    formal = permutations == PERMUTATIONS
    result = {"status": "EVALUATED" if complete else "NOT_EVALUABLE", "decision": None,
              "mode": "FORMAL_FIXED_SUITE" if formal else "SYNTHETIC_REDUCED_PERMUTATIONS",
              "arms": list(arms), "actions": list(ACTIONS), "cases": list(cases), "seeds": list(seeds),
              "temperature_for_analysis_only": 0.7, "audit": audit, "case_effects": summaries,
              "statistic": None, "p_value": None, "alpha": V6_ALPHA,
              "permutations_requested": permutations, "permutations_evaluated": 0,
              "tail_count": None, "analysis_seed": ANALYSIS_SEED, "equivalence_test": False}
    if not complete:
        return result
    observed = math.fsum(x["squared_l2"] for x in summaries) / len(cases)
    rng, tail = random.Random(ANALYSIS_SEED), 0
    for _ in range(permutations):
        distances = []
        for vectors in pooled:
            order = list(range(16))
            rng.shuffle(order)
            distances.append(_distance([vectors[i] for i in order[:8]], [vectors[i] for i in order[8:]]))
        tail += math.fsum(distances) / len(cases) >= observed
    probability = (tail + 1) / (permutations + 1)
    result.update(statistic=observed, p_value=probability, tail_count=tail,
                  permutations_evaluated=permutations)
    if formal:
        result["decision"] = "SHIFT_DETECTED" if probability <= V6_ALPHA else "NO_DETECTED_SHIFT_ON_FIXED_SUITE"
    return result
