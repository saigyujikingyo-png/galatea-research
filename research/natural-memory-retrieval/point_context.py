"""Compare point-valued time cues and uncertain attribute support in a four-source simulation.

Run with standard-library Python 3.10+. Output is JSON on stdout.
"""
import json
import math
import random

HALF_LIVES = (0.2, 2.0, 16.0)
ORIGINAL_AGE_LIMITS = (1.0, 8.0, 48.0)
SLOTS = 4
WORD_RELIABILITY = 0.55
ATTRIBUTE_PRIOR = 0.65
FALSE_POSITIVE = 0.15
FALSE_NEGATIVE = 0.15
ADOPT_AT = 0.60
SEEDS = (6231117, 6231118)
EPISODES_PER_SEED = 1200


def interval_baseline(low, high, kind):
    """Original positive-width integral. Its zero-width branch discards a point observation."""
    half = HALF_LIVES[kind]
    end = min(high, ORIGINAL_AGE_LIMITS[kind])
    if low >= end:
        return 0.0
    return half * (2 ** (-low / half) - 2 ** (-end / half)) / ((high - low) * math.log(2))


def likelihood(observed, predicted, retained):
    return (1 - retained) / 4 + retained * (observed == predicted)


def sample_symbol(rng, target, retained):
    if target is not None and rng.random() < retained:
        return target
    return rng.randrange(4)


def reliability(low, high, kind):
    """Mean survival over the original age interval, including point observations."""
    if not all(math.isfinite(v) for v in (low, high)) or not 0 <= low <= high:
        raise ValueError("age must be an ordered, finite, nonnegative interval")
    limit = ORIGINAL_AGE_LIMITS[kind]
    if low >= limit:
        return 0.0
    rate = math.log(2) / HALF_LIVES[kind]
    at_start = math.exp(-rate * low)
    if low == high:
        return at_start
    duration = min(high, limit) - low
    exponent = rate * duration
    mean_decay = 1.0 if exponent == 0 else -math.expm1(-exponent) / exponent
    return at_start * (duration / (high - low)) * mean_decay


def support_given_flag(flag):
    positive = 1 - FALSE_NEGATIVE if flag else FALSE_NEGATIVE
    negative = FALSE_POSITIVE if flag else 1 - FALSE_POSITIVE
    return ATTRIBUTE_PRIOR * positive / (ATTRIBUTE_PRIOR * positive + (1 - ATTRIBUTE_PRIOR) * negative)


def episode_weights(records, word, observations, age_rule):
    # Candidate order, simultaneous sources and the outside-pool prior match the frozen pilot.
    weights = [likelihood(word, record["word"], WORD_RELIABILITY)
               for record in records]
    outside = 0.25
    for cue in observations:
        kind = cue["class"]
        retained = age_rule(*cue["age"], kind)
        for index, record in enumerate(records):
            weights[index] *= likelihood(cue["symbol"], record["cues"][kind], retained)
        outside *= 0.25
    total = sum(weights) + outside
    return [value / total for value in weights], outside / total


def supported_posterior(identity, support):
    in_pool, outside = identity
    answer = [p * s for p, s in zip(in_pool, support, strict=True)]
    lacks_attribute = sum(p * (1 - s) for p, s in zip(in_pool, support, strict=True))
    return answer, lacks_attribute, outside


def episode(rng, flag_rng, index):
    slots = SLOTS
    records, contains_answer, observed_flags = [], [], []
    for _ in range(slots):
        records.append({"word": rng.randrange(4), "cues": [rng.randrange(4) for _ in HALF_LIVES]})
        enough = rng.random() < ATTRIBUTE_PRIOR
        contains_answer.append(enough)
        flag_probability = 1 - FALSE_NEGATIVE if enough else FALSE_POSITIVE
        observed_flags.append(flag_rng.random() < flag_probability)

    source = index % (slots + 1)
    record = records[source] if source < slots else None
    word = sample_symbol(rng, record["word"] if record else None,
                                  WORD_RELIABILITY)
    observations = []
    for kind, half_life in enumerate(HALF_LIVES):
        age = rng.uniform(0.12, 1.9) * half_life
        # Data generation uses the point model directly, independently of either scoring routine.
        chance = 2 ** (-age / half_life) if age < ORIGINAL_AGE_LIMITS[kind] else 0.0
        symbol = sample_symbol(rng, record["cues"][kind] if record else None, chance)
        observations.append({"class": kind, "age": (age, age), "symbol": symbol})
    return records, word, observations, source, contains_answer, observed_flags


def blank_counts():
    return dict(answerable=0, correct=0, wrong=0, abstain_answerable=0,
                lacks_attribute=0, false_lacks_attribute=0, outside=0, false_outside=0,
                brier_sum=0.0)


def score(counts, weights, source, flags):
    answers, unsupported, outside = weights
    probabilities = [*answers, unsupported + outside]
    winner = max(range(len(probabilities)), key=probabilities.__getitem__)
    accepted = winner < SLOTS and probabilities[winner] >= ADOPT_AT
    answerable = source < SLOTS and flags[source]
    if answerable:
        counts["answerable"] += 1
        label = "abstain_answerable" if not accepted else ("correct" if winner == source else "wrong")
        counts[label] += 1
    else:
        reason = "outside" if source == SLOTS else "lacks_attribute"
        counts[reason] += 1
        counts["false_" + reason] += int(accepted)
    truth = source if answerable else SLOTS
    counts["brier_sum"] += sum((p - int(i == truth)) ** 2 for i, p in enumerate(probabilities))


def run_seed(seed):
    rng = random.Random(seed)
    flag_rng = random.Random(seed ^ 0xB530)
    counts = {}
    for index in range(EPISODES_PER_SEED):
        records, word, cues, source, gold_flags, noisy = episode(rng, flag_rng, index)
        fixed = episode_weights(records, word, cues, reliability)
        old = episode_weights(records, word, cues, interval_baseline)
        arms = {
            "time_only_no_slot_check": (fixed, [1.0] * SLOTS),
            "frozen_point_rule_oracle_flags": (old, gold_flags),
            "point_fix_oracle_flags": (fixed, gold_flags),
            "point_fix_hard_noisy_flags": (fixed, noisy),
            "point_fix_soft_noisy_flags": (fixed, [support_given_flag(f) for f in noisy]),
        }
        for name, (identity, evidence) in arms.items():
            if name not in counts:
                counts[name] = blank_counts()
            score(counts[name], supported_posterior(identity, evidence), source, gold_flags)
    return counts


def report(counts):
    result = dict(counts)
    n = result["answerable"] + result["lacks_attribute"] + result["outside"]
    result["brier5"] = round(result.pop("brier_sum") / n, 6)
    assert result["correct"] + result["wrong"] + result["abstain_answerable"] == result["answerable"]
    return result


def verify_boundaries():
    for kind, (half, limit) in enumerate(zip(HALF_LIVES, ORIGINAL_AGE_LIMITS, strict=True)):
        assert interval_baseline(half, half, kind) == 0
        assert math.isclose(reliability(half, half, kind), 0.5)
        assert math.isclose(reliability(half, math.nextafter(half, math.inf), kind), 0.5)
        assert reliability(0, 0, kind) == 1
        assert reliability(0, math.nextafter(0, math.inf), kind) == 1
        assert reliability(limit, limit, kind) == reliability(limit, limit + half, kind) == 0
        for low, high in ((0, half), (half / 3, half), (limit - half, limit + half)):
            assert math.isclose(reliability(low, high, kind), interval_baseline(low, high, kind),
                                rel_tol=1e-12)
    for low, high in ((-1, 0), (1, 0), (0, math.inf), (math.nan, 1)):
        try:
            reliability(low, high, 0)
        except ValueError:
            continue
        raise AssertionError((low, high))
    assert 0 < support_given_flag(False) < support_given_flag(True) < 1


def main():
    verify_boundaries()
    raw = {seed: run_seed(seed) for seed in SEEDS}
    combined = {}
    for arm in raw[SEEDS[0]]:
        combined[arm] = {key: sum(metrics[arm][key] for metrics in raw.values())
                         for key in blank_counts()}
    print(json.dumps({
        "by_seed": {seed: {k: report(v) for k, v in values.items()} for seed, values in raw.items()},
        "combined": {arm: report(values) for arm, values in combined.items()},
    }, indent=2))


if __name__ == "__main__":
    main()
