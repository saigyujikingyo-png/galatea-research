"""CPU readback of the fit-12 teacher/receiver cross, from externally bound inputs and rows."""
from collections import Counter
import re
import struct

from fixed_o300_records import require
from receiver_order_data import CONDITIONS, ORDERS
from receiver_order_score import LETTERS, pair_state, sign, tally, validated_input

WIRES = (*ORDERS, "mean", "stem")
KINDS = ("detail", "environment", "preference", "revision", "spatial", "tracking")
SITES = [6, 12, 18, 24, 30]
VOCAB = 262144
MAX_BF16 = float.fromhex("0x1.fep127")
PARENT_FIELDS = ("teacher_modes", "teacher_uids", "layer_sha256", "parent_wire_sha256",
                 "teacher_input_sha256", "teacher_body_sha256")


def _digest(value):
    return isinstance(value, str) and re.fullmatch("[0-9a-f]{64}", value) is not None


def _check_sources(inp, used_uids):
    registered = inp["registered_sources"]
    require(set(registered) == set(WIRES), "different registered teacher modes")
    for wire in WIRES:
        sources = registered[wire]
        modes = list(ORDERS) if wire == "mean" else [wire]
        require(len(sources) == 2, "missing registered source member")
        for member in (0, 1):
            src = sources[member]
            require(src["pair"] == inp["pair"] and src["event"] == inp["events"][member]
                    and type(src["member"]) is int and src["member"] == member
                    and _digest(src["wire_sha256"]), "wrong registered wire or event member")
            require(src["teacher_modes"] == modes and all(isinstance(src[f], list)
                    and len(src[f]) == len(modes) for f in PARENT_FIELDS), "wrong teacher parent order or count")
            require(all(isinstance(uid, str) and uid.strip() for uid in src["teacher_uids"])
                    and all(isinstance(layers, list) and len(layers) == 2 and all(map(_digest, layers))
                            for layers in src["layer_sha256"])
                    and all(_digest(h) for f in ("parent_wire_sha256", "teacher_input_sha256", "teacher_body_sha256")
                            for h in src[f]), "invalid teacher UID, layer, wire or input digest")
            if wire != "mean":
                uid, = src["teacher_uids"]
                require(uid not in used_uids and src["parent_wire_sha256"] == [src["wire_sha256"]],
                        "reused native teacher read or wrong root wire")
                used_uids.add(uid)
    for member in (0, 1):
        for field in ("teacher_input_sha256", "teacher_body_sha256"):
            require(len({registered[w][member][field][0] for w in (*ORDERS, "stem")}) == 3,
                    "teacher layouts reuse the same input or body")
        mean = registered["mean"][member]
        parents = [registered[order][member] for order in ORDERS]
        for field in PARENT_FIELDS:
            require(mean[field] == [p[field][0] for p in parents], "different same-member mean parents: " + field)


def _check_input(inp):
    require(set(inp["orders"]) == set(ORDERS) and isinstance(inp["historical_question_uid"], str)
            and inp["historical_question_uid"].strip() and isinstance(inp["events"], list)
            and all(isinstance(e, str) and e for e in inp["events"])
            and all(type(t) is int for t in inp["original_truth"]), "invalid receiver input identity")
    for view in inp["orders"].values():
        ids = view["ids"]
        require(ids and all(type(t) is int and 0 <= t < VOCAB for t in ids)
                and type(view["boundary"]) is int and 0 <= view["boundary"] < len(ids)
                and type(view["last_position"]) is int and type(view["last_token"]) is int
                and _digest(view["rendered_sha256"]) and all(type(x) is int for x in view["expected_letters"])
                and all(type(o["token"]) is int and type(o["original_content_index"]) is int for o in view["options"]),
                "invalid word IDs, target or receiver positions")
    require(inp["orders"]["original"]["rendered_sha256"] != inp["orders"]["reversed"]["rendered_sha256"],
            "unchanged rendered question after reversal")
    # Recompute both byte encodings of the IDs, text hashes, reversal and the physical last token.
    validated_input(inp)


def _read_row(row, inp, checkpoint):
    wire, order, condition, member = (row[k] for k in ("wire", "order", "condition", "member"))
    view = inp["orders"][order]
    source_member = member if condition == "matched" else 1 - member
    src = inp["registered_sources"][wire][source_member]
    target = view["expected_letters"][member]
    require(row["source"] == src and type(row["source"]["member"]) is int
            and row["target_event"] == inp["events"][member] and type(row["expected_letter"]) is int
            and row["expected_letter"] == target and row["target_text_sha256"] == view["options"][target]["text_sha256"]
            and row["input_ids_sha256"] == view["input_ids_sha256"] and row["checkpoint_sha256"] == checkpoint
            and row.get("historical_question_uid", inp["historical_question_uid"]) == inp["historical_question_uid"],
            "different registered source, receiver input, target or checkpoint")

    physical = row["physical"]
    digest = src["wire_sha256"]
    require(physical["condition"] == condition and physical["stock"] is False and physical["wire_sha256"] == digest
            and type(physical["read_position"]) is int and physical["read_position"] == view["last_position"]
            and type(physical["first_affected"]) is int and physical["first_affected"] == view["boundary"]
            and physical["caps"] == [1.0] * 5 and all(type(x) in (int, float) for x in physical["caps"])
            and physical["external_rope_positions"] == [max(0, view["boundary"] - 1)] * 8
            and all(type(x) is int for x in physical["external_rope_positions"]), "wrong physical receiver positions or policy")
    # single_call returns (site, digest) tuples. JSONL preserves the same observations as lists.
    maps = physical["observed_maps"]
    require(physical["sites"] == SITES and all(type(x) is int for x in physical["sites"])
            and len(maps) == len(SITES) and all(isinstance(obs, (list, tuple)) and len(obs) == 2
            and type(obs[0]) is int and tuple(obs) == (site, digest) for site, obs in zip(SITES, maps)),
            "five receiver maps did not observe the registered wire")

    candidate = row["candidate"]
    require(row["candidate_ids"] == LETTERS and all(type(t) is int for t in row["candidate_ids"])
            and type(row["vocab_size"]) is int and row["vocab_size"] == VOCAB
            and row["logits_dtype"] == "torch.bfloat16" and _digest(row["logits_sha256"])
            and isinstance(candidate, (list, tuple)) and len(candidate) == 2
            and all(type(v) in (float, int) and abs(v) <= MAX_BF16 for v in candidate),
            "invalid BF16 vocabulary or contextual A/B scores")
    sign(candidate)  # Check exact BF16 representability, including in both swapped reads.
    return {"candidate": tuple(candidate), "logits_sha256": row["logits_sha256"],
            "input_ids_sha256": row["input_ids_sha256"], "wire_sha256": digest}


def _check_mirrors(facts, candidates_by_digest):
    require(len(facts) == len(ORDERS) * len(CONDITIONS) * 2, "incomplete receiver grid")
    for order in ORDERS:
        for member in (0, 1):
            matched = facts[order, "matched", member]
            mirror = facts[order, "swapped", 1 - member]
            candidate_bytes = struct.pack("<2f", *matched["candidate"])
            require(matched["logits_sha256"] == mirror["logits_sha256"]
                    and candidate_bytes == struct.pack("<2f", *mirror["candidate"])
                    and matched["input_ids_sha256"] == mirror["input_ids_sha256"]
                    and matched["wire_sha256"] == mirror["wire_sha256"],
                    f"{order}, member {member}: mirror differs in full vocabulary, candidate bytes, receiver input or source")
            require(candidates_by_digest.setdefault(matched["logits_sha256"], candidate_bytes) == candidate_bytes,
                    "one full-vocabulary digest has contradictory candidate bytes")


def _pair_choices(inp, facts):
    result = {}
    for order in ORDERS:
        votes = {(c, m): sign(facts[order, c, m]["candidate"]) for c in CONDITIONS for m in (0, 1)}
        state = pair_state(votes, inp["orders"][order]["expected_letters"])
        matched = [votes["matched", m] for m in (0, 1)]
        labels = ["tie" if v is None else "AB"[v] for v in matched]
        if labels[0] == labels[1] and labels[0] != "tie":
            state = "constant_" + labels[0]
        result[order] = {"matched": labels, "state": state}
    return result


def _wire_counts(panel, wire, inputs, facts):
    # Use the original four-read strict partition. Only its matched member table is independent.
    counts = tally([(inputs[p["pair"]], facts[p["pair"], wire]) for p in panel])
    states, letters = {}, {}
    for order in ORDERS:
        per_letter = Counter(dict.fromkeys(("A", "B", "tie"), 0))
        for pair in panel:
            per_letter.update(pair["by_wire"][wire][order]["matched"])
        letters[order] = dict(per_letter)
        by_state = Counter(dict.fromkeys(("strict", "reverse", "constant_A", "constant_B", "mixed", "tie"), 0))
        by_state.update(p["by_wire"][wire][order]["state"] for p in panel)
        states[order] = dict(by_state)
    constants = {"A": 0, "B": 0}
    for pair in panel:
        before, after = (pair["by_wire"][wire][o]["matched"] for o in ORDERS)
        letter = before[0]
        if letter in constants and before == after == [letter, letter]:
            constants[letter] += 1
    matched = counts["members"]["matched"]
    return {"pairs": len(panel), "matched_members": 2 * len(panel), "paired": counts["paired"],
            "states_by_receiver_order": states, "constant_pairs_both_orders": constants,
            "matched_letters_by_receiver_order": letters,
            "same_wire_member_pairs": sum(inputs[p["pair"]]["registered_sources"][wire][0]["wire_sha256"]
                                          == inputs[p["pair"]]["registered_sources"][wire][1]["wire_sha256"] for p in panel),
            "matched_transitions": {"same_letter": matched.get("keeps_old_letter", 0),
                                    "same_chosen_content": matched.get("follows_same_chosen_content", 0),
                                    "any_tie": matched.get("any_tie", 0),
                                    "original_correct": matched.get("original_correct", 0),
                                    "correct_in_both_orders": matched.get("original_correct_and_reversed_correct", 0)}}


def _teacher_counts(panel, order):
    changes = {"same_letter": 0, "changed_letter": 0, "any_tie": 0}
    outcomes = ("correct", "wrong", "tie")
    # Rows are the original teacher's outcome, columns the reversed teacher's, at fixed receiver order.
    correctness = {outcome: dict.fromkeys(outcomes, 0) for outcome in outcomes}

    def outcome(letter, target):
        if letter == "tie":
            return "tie"
        return "correct" if letter == target else "wrong"

    for pair in panel:
        original, reversed_ = (pair["by_wire"][w][order]["matched"] for w in ORDERS)
        for a, b, target in zip(original, reversed_, pair["expected_letters"][order], strict=True):
            if "tie" in (a, b):
                changes["any_tie"] += 1
            elif a == b:
                changes["same_letter"] += 1
            else:
                changes["changed_letter"] += 1
            correctness[outcome(a, target)][outcome(b, target)] += 1
    return {"pairs": len(panel), "matched_members": 2 * len(panel), **changes,
            "correctness_original_by_reversed": correctness}


def score_rows(inputs, rows, keys, checkpoint, *, run=None) -> dict:
    """Score 384 physical receiver records against the caller's signed fit-12 order and checkpoint.

    The caller binds the presentations and registered sources to its signed input and capture.
    With a signed run, every call_id must identify that ticket and the exact receiver cell.
    Mirrored swapped rows verify replay. Per-member counts and the by_pair choices use matched rows.
    In each wire's paired table, original_strict is the denominator for follows_content,
    keeps_old_letters, mixed and any_tie. An originally strict pair that becomes constant A/B
    is mixed. The per-order states name the constant letter, and by_pair retains the two votes.
    """
    keys = list(keys)
    inputs = list(inputs)
    require(len(keys) == 12 and all(isinstance(k, str) and k for k in keys) and len(set(keys)) == 12
            and all(isinstance(p, dict) for p in inputs) and [p.get("pair") for p in inputs] == keys
            and _digest(checkpoint), "wrong fit-12 order or checkpoint digest")
    kinds = [p.get("kind") for p in inputs]
    require(all(k in KINDS for k in kinds) and Counter(kinds) == dict.fromkeys(KINDS, 2),
            "expected two pairs in each of six classes")
    by_key = {p["pair"]: p for p in inputs}
    used_uids = set()
    for inp in inputs:
        try:
            _check_input(inp)
            _check_sources(inp, used_uids)
        except (KeyError, IndexError, TypeError, ValueError) as exc:
            raise ValueError(f"input {inp['pair']}: {exc}") from exc
    require(len({event for p in inputs for event in p["events"]}) == 24, "repeated registered event")

    facts = {(key, wire): {} for key in keys for wire in WIRES}
    for row in rows:
        require(isinstance(row, dict), "missing receiver record")
        key, wire, order, condition, member = (row.get(k) for k in ("pair", "wire", "order", "condition", "member"))
        require(isinstance(key, str) and key in by_key and wire in WIRES and order in ORDERS and condition in CONDITIONS
                and type(member) is int and member in (0, 1), "unregistered receiver cell")
        if run is not None:
            expected_call_id = "/".join((run, key, wire, condition, str(member), order))
            require(row.get("call_id") == expected_call_id, f"receiver call_id must equal {expected_call_id}")
        cells = facts[key, wire]
        cell = (order, condition, member)
        require(cell not in cells, "duplicate receiver cell")
        try:
            cells[cell] = _read_row(row, by_key[key], checkpoint)
        except (KeyError, IndexError, TypeError, ValueError) as exc:
            raise ValueError(f"{key}/{wire}/{order}/{condition}/{member}: {exc}") from exc

    candidates_by_digest = {}
    for (key, wire), cells in facts.items():
        try:
            _check_mirrors(cells, candidates_by_digest)
        except ValueError as exc:
            raise ValueError(f"{key}/{wire}: {exc}") from exc

    by_pair = []
    for key, inp in by_key.items():
        letters = {o: ["AB"[t] for t in inp["orders"][o]["expected_letters"]] for o in ORDERS}
        choices = {w: _pair_choices(inp, facts[key, w]) for w in WIRES}
        by_pair.append({"pair": key, "kind": inp["kind"], "events": list(inp["events"]),
                        "expected_letters": letters, "by_wire": choices})
    panels = {k: [p for p in by_pair if p["kind"] == k] for k in KINDS}

    def grouped(report, *args):
        return {"all": report(by_pair, *args),
                "by_kind": {k: report(panel, *args) for k, panel in panels.items()}}

    return {"format": "galatea.o300.teacher-cross.receiver-score.v1", "checkpoint_sha256": checkpoint,
            "pairs": len(keys), "matched_members": 2 * len(keys), "receiver_rows": sum(map(len, facts.values())),
            "by_wire": {w: grouped(_wire_counts, w, by_key, facts) for w in WIRES},
            "teacher_order_by_receiver": {o: grouped(_teacher_counts, o) for o in ORDERS},
            "by_pair": by_pair}
