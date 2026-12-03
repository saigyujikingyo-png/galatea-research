"""Validate B-prime decoder observations and score paired questions from strict answers."""
from collections import Counter
import hashlib
import json
import math

from ab_custody import check_generated
from ab_results import member_row, score_ab
from provenance import token_sha
from scores import exact_sign

STAGE = "Bprime"
ARM = "prefix16"
CONDITIONS = ["base", "matched", "swapped", "neutral"]


def integer(value):
    return type(value) is int


def tokens(value):
    return isinstance(value, list) and all(integer(i) and i >= 0 for i in value)


def is_sha(value):
    return isinstance(value, str) and len(value) == 64 and all(c in "0123456789abcdef" for c in value)


def layout_for(row, item, header, width, zero_sha):
    member = row["member"]
    ids = row["receiver_physical_ids"]  # Original token IDs supplied to HF generate.
    source = row["source"]
    generated = source["generated_token_ids"]
    layout = row["prefix_layout"]
    original = item["receiver_token_sha256"][member]
    if (not tokens(ids) or ids[:len(header)] != header or len(ids) != item["receiver_tokens"][member]
            or token_sha(ids) != original or layout["decoder_input_ids_sha256"] != original):
        raise ValueError("logical receiver words or decoder word witness differs from the panel")
    if not tokens(generated) or not 1 <= len(generated) <= 64:
        raise ValueError("an original generation must contain 1 to 64 emitted token IDs")
    condition = row["condition"]
    virtual = 0 if condition == "base" else 16
    n = len(ids) + virtual
    fields = (("virtual_tokens", virtual), ("insert_at", len(header)), ("physical_prefill_tokens", n),
              ("consumed_prefixes", int(virtual > 0)))
    if any(not integer(layout[k]) or layout[k] != value for k, value in fields):
        raise ValueError("prefix insertion boundary, count or prefill length differs")
    for key, expected in (("cache_positions", range(n)), ("decode_cache_positions", range(n, n+len(generated)-1)),
                          ("decode_input_ids", generated[:-1])):
        if not tokens(layout[key]) or layout[key] != list(expected):
            raise ValueError("physical prefill/decode position or actual generated prefix differs")
    signature, count = layout["prefix_bf16_sha256"], layout["prefix_nonzero"]
    if not integer(count) or not 0 <= count <= virtual * width:
        raise ValueError("invalid prefix nonzero count")
    if virtual == 0:
        if signature is not None or count != 0:
            raise ValueError("native base consumed a prefix")
    elif (not is_sha(signature) or condition == "neutral" and count != 0
          or count > 0 and signature == zero_sha
          or condition == "neutral" and signature != zero_sha):
        raise ValueError("wrong physical prefix for this condition")
    return signature, count


def physical_answer(row):
    source = row["source"]
    for key in ("generated_token_ids", "finish", "actual_sender_token_sha256"):
        if key not in row or row[key] != source[key]:
            raise ValueError("physical return differs from the scored generation or sender")
    if (not tokens(source["generated_token_ids"]) or not 1 <= len(source["generated_token_ids"]) <= 64
            or row["sender_tokens"] != source["actual_sender_tokens"]):
        raise ValueError("incomplete physical generation or sender length")


def raw_rows(path):
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            yield json.loads(line)


def read_prefix(panel, complete, rows_file, seed, fit_sha, decode, extract, header, width, sender_width):
    registered = {q["pair"]: q for q in panel}
    by_condition = {c: {} for c in CONDITIONS}
    event = {}
    zero_sha = hashlib.sha256(bytes(16 * width * 2)).hexdigest()
    for row in raw_rows(rows_file):
        c, pair, m = row["condition"], row["pair"], row["member"]
        if (c not in by_condition or pair not in registered or not integer(m) or m not in (0, 1)
                or (pair, m) in by_condition[c] or row["calls_sha256"] != complete["calls_sha256"]):
            raise ValueError("duplicate, foreign or unbound B-prime member")
        p = registered[pair]
        sender = m if c == "matched" else 1-m if c == "swapped" else None
        if row["source"]["kind"] != "actual_generate" or row["fit_sha256"] != (None if c == "base" else fit_sha):
            raise ValueError("B-prime row belongs to a different fit or generation")
        expected = member_row(p, m, c, row["generated"], extract, stage=STAGE, seed=seed, arm=ARM,
                              sender=sender, source=row["source"])
        if (any(k not in row or row[k] != v for k, v in expected.items())
                or type(row["strict_correct"]) is not bool or type(row["seed"]) is not int):
            raise ValueError("row does not reproduce its strict answer, condition or member")
        check_generated(row["source"], p, sender, "full_prompt", row["generated"], decode)
        physical_answer(row)
        observed = layout_for(row, p, header, width, zero_sha)
        wall = row["generation_seconds"]
        if type(wall) not in (int, float) or not math.isfinite(wall) or wall < 0:
            raise ValueError("invalid per-request wall clock")
        expected["generation_seconds"] = wall
        slots_sha = row["source"]["sender_slots_bf16_sha256"]
        shape = row["source"]["sender_slots_shape"]
        if sender is None:
            if slots_sha is not None or shape is not None:
                raise ValueError("source-free control records a sender")
        else:
            if not is_sha(slots_sha) or shape != [8, sender_width]:
                raise ValueError("invalid physical eight-slot sender observation")
            observed = (*observed, slots_sha)
            key = pair, sender
            if key in event and event[key] != observed:
                raise ValueError("matched and swapped projections differ for the same sender input")
            event[key] = observed
        # Persist for statistics only the fields consumed by the frozen score and neutral comparison.
        by_condition[c][pair, m] = expected

    eq = {q["pair"] for q in panel if q["receiver_tokens"][0] == q["receiver_tokens"][1]}
    for c, rows in by_condition.items():
        expected = {(p, m) for p in (eq if c == "swapped" else registered) for m in (0, 1)}
        if rows.keys() != expected:
            raise ValueError("missing or extra prefix conditions or physical members")
    if sum(map(len, by_condition.values())) != complete["rows"]:
        raise ValueError("returned B-prime row count differs")
    main = [r for c in ("base", "matched", "swapped") for r in by_condition[c].values()]
    score = score_ab(panel, main, stage=STAGE, arm=ARM, seed=seed, extract=extract)
    return score, by_condition


def flags(by_condition, condition, pair):
    return tuple(by_condition[condition][pair, m]["strict_correct"] for m in (0, 1))


def summary(differences):
    counts = Counter(differences)
    gains = sum(v for k, v in counts.items() if k > 0)
    losses = sum(v for k, v in counts.items() if k < 0)
    return {"pairs": sum(counts.values()), "gains": gains, "losses": losses, "ties": counts[0],
            "sum_differences": sum(k*v for k, v in counts.items()),
            "difference_counts": {str(i): counts[i] for i in range(-2, 3)},
            "sign": exact_sign(gains, losses)}


def compare_questions(panel, b1_rows, prefix):
    b1 = {c: {} for c in ("base", "matched", "swapped")}
    for row in b1_rows:
        b1[row["condition"]][row["pair"], row["member"]] = row
    records = []
    for q in panel:
        if q["receiver_tokens"][0] != q["receiver_tokens"][1]:
            continue
        pair = q["pair"]
        record = {"pair": pair}
        for name, table in (("B1", b1), (ARM, prefix)):
            matched, swapped = (all(flags(table, c, pair)) for c in ("matched", "swapped"))
            record[name] = {"matched_both": matched, "swapped_both": swapped, "net": int(matched) - int(swapped)}
        record["difference"] = record[ARM]["net"] - record["B1"]["net"]
        records.append(record)
    counts = summary(r["difference"] for r in records)
    for key in ("matched_both", "swapped_both"):
        counts[key] = summary(int(r[ARM][key]) - int(r["B1"][key]) for r in records)
    counts["by_question"] = records
    return counts


def controls(panel, prefix):
    def part(selected):
        result = {}
        for c, v in (("base", 0), ("neutral", 16), ("matched", 16)):
            pairs = [flags(prefix, c, q["pair"]) for q in selected]
            result[c] = {"pairs": len(pairs), "members": 2 * len(pairs),
                         "both_correct": sum(map(all, pairs)), "member_correct": sum(sum(p) for p in pairs),
                         "prefill_virtual_positions": 2 * len(pairs) * v,
                         "generated_token_count": sum(len(prefix[c][q["pair"],m]["source"]["generated_token_ids"])
                                                      for q in selected for m in (0,1)),
                         "generation_wall_seconds": sum(prefix[c][q["pair"],m]["generation_seconds"]
                                                        for q in selected for m in (0,1))}
        for first, second in (("matched", "neutral"), ("neutral", "base")):
            result[first + "_minus_" + second] = summary(
                int(all(flags(prefix, first, q["pair"]))) - int(all(flags(prefix, second, q["pair"]))) for q in selected)
        return result
    return {"N0": part(panel), "N_eq": part([q for q in panel if q["receiver_tokens"][0] == q["receiver_tokens"][1]]),
            "timing_scope": "synchronized producer generation wall time including the prefix and observations; emitted lengths may differ"}
