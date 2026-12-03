"""Offline readback of one complete four-event, two-question factorial."""
from collections import Counter
from hashlib import sha256
from itertools import combinations, product
import json
import math
import re
import struct

from fixed_o300_records import require
from receiver_order_score import LETTERS, sign

AXES = ("current", "first")
ORDERS = ("original", "reversed")
FACES = tuple(f"{q}-{o}" for q, o in product(AXES, ORDERS))
WIRES = ("Z", "S")
CONDITIONS = ("matched", "swap_current", "swap_first")
VALUES = {"current": ("玻璃匣", "白瓷盘"), "first": ("纸藤套", "绒布袋")}
STEMS = {"current": "这件样件现行有效的收纳物是什么？", "first": "这件样件首次确认的收纳物是什么？"}
SEALS = {"current": r"核对员：这件样件现确认改以([^。，]+)交存，替代首次登记。",
         "first": r"核对员：这件样件首次确认以([^。，]+)交存。"}
SEMANTIC_SHA = "7240ff39bc9d78b4e01756f067b25c528be9cc6cbf9d2992b85bb2d1b48072ae"


def _truth(events, questions):
    """Resolve the two approvals from the history and locate their text in each display."""
    require(len(events) == 4 and set(questions) == set(FACES), "incomplete four-event or question panel")
    options = {}
    for axis, order in product(AXES, ORDERS):
        face = f"{axis}-{order}"
        lines = questions[face]["body"].splitlines()
        require(len(lines) == 4 and lines[0] == STEMS[axis] and lines[3] == "请只答 A 或 B。"
                and lines[1].startswith("A. ") and lines[2].startswith("B. "), "wrong question or A/B display")
        shown = (lines[1][3:], lines[2][3:])
        require(shown == (VALUES[axis] if order == "original" else VALUES[axis][::-1]), "wrong displayed contents")
        options[face] = shown

    cells, truth = {}, {}
    for event, record in events.items():
        lines = record["history"].splitlines()
        assignments = [m.groups() for line in lines if (m := re.fullmatch(r"保管员：([^。]+)交存([^。]+)。", line))]
        items = dict(assignments)
        require(len(assignments) == len(items) == 4 and set(items.values()) == set(VALUES["current"] + VALUES["first"]),
                "ambiguous seal-to-container assignment")
        bits = []
        truth[event] = {}
        for axis in AXES:
            approved = [m[1] for line in lines if (m := re.fullmatch(SEALS[axis], line))]
            require(len(approved) == 1 and items.get(approved[0]) in VALUES[axis], "ambiguous approved container")
            content = items[approved[0]]
            bits.append(VALUES[axis].index(content))
            for order in ORDERS:
                face = f"{axis}-{order}"
                truth[event][face] = "AB"[options[face].index(content)]
        require(tuple(bits) not in cells, "duplicate factual cell")
        cells[tuple(bits)] = event
    require(set(cells) == set(product(range(2), repeat=2)), "missing factorial combination")
    edges = {"current": [(cells[0, y], cells[1, y]) for y in (0, 1)],
             "first": [(cells[x, 0], cells[x, 1]) for x in (0, 1)]}
    return truth, options, edges


def _verify_key(a, book, truth, options):
    registration = (a.data / "registration.json").read_bytes()
    require(sha256(registration).hexdigest() == book["semantic_sha256"] == SEMANTIC_SHA,
            "different public semantic registration")
    registered = json.loads(registration)["files"]["answer-key.jsonl"]
    raw = a.key.read_bytes()
    digest = sha256(raw).hexdigest()
    require(digest == book["key_sha256"] == registered["sha256"] and len(raw) == registered["bytes"],
            "different frozen offline answer-key bytes")
    expected = set(product(truth, AXES, ORDERS))
    rows = (json.loads(line) for line in raw.splitlines())
    answers = _index(rows, ("event", "question", "order"), expected)
    for (event, question, order), answer in answers.items():
        face = f"{question}-{order}"
        letter = truth[event][face]
        require(answer["gold_letter"] == letter and answer["gold_text"] == _selected(options[face], letter),
                f"offline key disagrees with registered history and display at {event}/{face}")
    return digest


def _neighbors(edges):
    neighbors = {}
    for axis, pairs in edges.items():
        for left, right in pairs:
            for dest, src in ((left, right), (right, left)):
                neighbors.setdefault(dest, {})["swap_" + axis] = src
    return neighbors


def _summary(votes, truth, edges):
    by_question, strict = {}, {}
    for axis in AXES:
        orig, rev = (f"{axis}-{order}" for order in ORDERS)
        letters = {f: Counter(dict.fromkeys(("A", "B", "tie", "other"), 0)) for f in (orig, rev)}
        strict[axis] = {}
        for event, expected in truth.items():
            for f in (orig, rev):
                letters[f][votes[event, f]] += 1
            strict[axis][event] = all(votes[event, f] == expected[f] for f in (orig, rev))
        # A single always-A readout cannot distinguish the two original answers on an edge.
        eligible = [(a, b) for a, b in edges[axis] if all(votes[e, orig] == truth[e][orig] for e in (a, b))]
        old_letters = sum(all(votes[e, orig] == votes[e, rev] for e in pair) for pair in eligible)
        by_question[axis] = {
            "events": len(truth), "strict_both_orders": sum(strict[axis].values()),
            "letters_by_face": {f: dict(counts) for f, counts in letters.items()},
            "correct_by_face": {f: sum(votes[e, f] == truth[e][f] for e in truth) for f in (orig, rev)},
            "constant_letter": next((v for v in "AB" if all(c[v] == len(truth) for c in letters.values())), None),
            "both_original_correct_edges": len(eligible), "keeps_both_old_letters_edges": old_letters,
            "by_event": strict[axis]}
    axes = {}
    for axis, other in (AXES, AXES[::-1]):
        contrasts = []
        for lo, hi in edges[axis]:
            changed = strict[axis][lo] and strict[axis][hi]
            stable = strict[other][lo] and strict[other][hi]
            contrasts.append({"from": lo, "to": hi, "changed_answer_correct": changed,
                              "stable_answer_correct": stable, "passes_both": changed and stable})
        axes[axis] = {"edges": len(contrasts), "changed_correct": sum(r["changed_answer_correct"] for r in contrasts),
                      "stable_correct": sum(r["stable_answer_correct"] for r in contrasts),
                      "passed": sum(r["passes_both"] for r in contrasts), "by_edge": contrasts}
    return {"events": len(truth), "event_faces": len(votes),
            "joint_strict": sum(all(strict[q][e] for q in AXES) for e in truth),
            "correct_positions": sum(votes[e, f] == truth[e][f] for e, f in votes),
            "tie_positions": sum(v == "tie" for v in votes.values()),
            "other_token_positions": sum(v == "other" for v in votes.values()),
            "by_question": by_question, "by_axis": axes}


def _bytes(tensor):
    import torch
    return tensor.detach().contiguous().view(torch.uint8).numpy().tobytes()


def _geometry(data, tokens, edges):
    import torch
    vectors, payloads, hashes = {}, {}, {}
    for event, record in data.items():
        h, z, s = (record[k] for k in ("h", "Z", "S"))
        last = tokens["events"][event]["last_position"]
        require(type(last) is int and last >= 0 and h.shape == (last + 1, 2, 2816)
                and z.shape == s.shape == (8, 2816), "wrong frozen last-row/layer/slot geometry")
        require(all(t.device.type == "cpu" and t.dtype == torch.bfloat16 and torch.isfinite(t).all().item()
                    for t in (h, z, s)), "nonfinite or non-CPU BF16 frozen artifact")
        native = h[last]
        vectors[event] = native.float().reshape(-1)
        payloads[event] = {"H": _bytes(native), "Z": _bytes(z)}
        hashes[event] = {k: sha256(v).hexdigest() for k, v in payloads[event].items()}
        hashes[event].update(S=sha256(_bytes(s)).hexdigest(),
                             last_layer_sha256=[sha256(_bytes(layer)).hexdigest() for layer in native])
    collisions = []
    for a, b in combinations(data, 2):
        collisions.append({"events": [a, b], **{k: payloads[a][k] == payloads[b][k] for k in ("H", "Z")}})
    axes = {}
    for axis, pairs in edges.items():
        differences, units = [], []
        for lo, hi in pairs:
            delta = vectors[hi] - vectors[lo]
            require(torch.isfinite(delta).all().item(), "nonfinite FP32 factual difference")
            wide = delta.double()
            norm = torch.linalg.vector_norm(wide).item()
            units.append(wide / norm if norm else None)
            differences.append({"from": lo, "to": hi, "l2_norm": norm, "zero_norm": norm == 0,
                                "delta_fp32_sha256": sha256(_bytes(delta)).hexdigest(), "delta_fp32": delta.tolist()})
        cosine = None if any(v is None for v in units) else torch.dot(*units).item()
        axes[axis] = {"differences": differences, "zero_norm_edges": sum(d["zero_norm"] for d in differences),
                      "cross_background_cosine": cosine}
    return {"last_layers": [24, 30], "direction": "0_to_1", "delta_dtype": "float32", "norm_cosine_dtype": "float64",
            "by_event": hashes, "by_axis": axes, "pairwise_byte_equal": collisions,
            "collision_pairs": {k: sum(row[k] for row in collisions) for k in ("H", "Z")}}


def _index(rows, fields, expected):
    indexed = {}
    for row in rows:
        identity = tuple(row[k] for k in fields)
        require(identity in expected and identity not in indexed, f"unexpected or duplicate physical row {identity}")
        indexed[identity] = row
    missing = expected.difference(indexed)
    require(not missing, f"incomplete physical panel, missing {len(missing)} rows")
    return indexed


def _choice(row, *, receiver=False):
    vals = row["candidate"]
    require(row["candidate_ids"] == LETTERS and all(type(t) is int for t in row["candidate_ids"])
            and len(vals) == 2 and all(type(v) in (float, int) and math.isfinite(v) for v in vals),
            "nonfinite or invalid contextual A/B read")
    if receiver:
        vote = sign(vals)
        return "tie" if vote is None else "AB"[vote]
    a, b = vals
    return "A" if a > b else "B" if b > a else "tie"


def _aligned(choices, truth, blind):
    return {(event, face): choices[None if blind else event, face] for event in truth for face in FACES}


def _teacher_score(rows, truth, options, edges):
    expected = {("direct", e, f) for e in truth for f in FACES} | {("blind", None, f) for f in FACES}
    indexed = _index(rows, ("kind", "event", "face"), expected)
    report = {}
    for kind in ("direct", "blind"):
        ab, emitted, physical = {}, {}, []
        for event in (truth if kind == "direct" else (None,)):
            for face in FACES:
                row = indexed[kind, event, face]
                label = _choice(row)
                token = row["emitted"]
                require(type(token) is int and 0 <= token < 262144, "invalid native emitted token")
                letter = "AB"[LETTERS.index(token)] if token in LETTERS else "other"
                ab[event, face], emitted[event, face] = label, letter
                physical.append({"event": event, "face": face, "uid": row["trace"]["uid"],
                                 "emitted": token, "emitted_letter": letter, "emitted_text": _selected(options[face], letter),
                                 "candidate": list(row["candidate"]),
                                 "candidate_letter": label, "candidate_text": _selected(options[face], label)})
        blind = kind == "blind"
        report[kind] = {"physical_reads": len(physical), "physical_candidate_ties": sum(v == "tie" for v in ab.values()),
                        "rows": physical,
                        "actual_first_token": _summary(_aligned(emitted, truth, blind), truth, edges),
                        "candidate_ab": _summary(_aligned(ab, truth, blind), truth, edges)}
    return report


def _selected(options, label):
    return options["AB".index(label)] if label in ("A", "B") else None


def _receiver_score(rows, truth, options, edges, neighbors, hashes, tokens):
    expected = {(w, c, e, f) for w, c, e, f in product(WIRES, CONDITIONS, truth, FACES)}
    expected.update(("off", "off", None, f) for f in FACES)
    indexed = _index(rows, ("wire", "condition", "event", "face"), expected)
    input_digests = {}
    for face in FACES:
        ids = tokens["questions"][face]["expanded_ids"]
        input_digests[face] = sha256(struct.pack(f"<{len(ids)}q", *ids)).hexdigest()
    report = {}
    outputs_by_input = {}
    for wire in (*WIRES, "off"):
        matched, physical = {}, []
        mirror_checks = 0
        for (w, condition, event, face), row in indexed.items():
            if w != wire:
                continue
            label = _choice(row, receiver=True)
            source = neighbors[event][condition] if condition.startswith("swap_") else event
            require(row["source_event"] == source and row["input_ids_sha256"] == input_digests[face]
                    and row["source_wire_sha256"] == (None if source is None else hashes[source][wire]),
                    "different question or factual source at receiver")
            if condition in ("matched", "off"):
                inlet = (row["input_ids_sha256"], row["source_wire_sha256"])
                output = (row["logits_sha256"], struct.pack("<2f", *row["candidate"]))
                require(outputs_by_input.setdefault(inlet, output) == output,
                        "identical physical question and slot bytes gave contradictory outputs")
                matched[event, face] = label
            else:
                ref = indexed[wire, "matched", source, face]
                shared = ("input_ids_sha256", "source_wire_sha256", "logits_sha256", "candidate_ids")
                # The condition changes from swapped to matched. The physical map, caps and read position do not.
                same_use = {k: v for k, v in row["physical"].items() if k != "condition"}
                ref_use = {k: v for k, v in ref["physical"].items() if k != "condition"}
                require(all(row[k] == ref[k] for k in shared) and same_use == ref_use
                        and struct.pack("<2f", *row["candidate"]) == struct.pack("<2f", *ref["candidate"]),
                        f"swap/neighbor mirror differs at {row['call_id']}")
                mirror_checks += 1
            physical.append({"index": row["index"], "call_id": row["call_id"], "event": event, "source_event": source,
                             "face": face, "condition": condition, "candidate": list(row["candidate"]),
                             "selected_letter": label, "selected_text": _selected(options[face], label),
                             "source_wire_sha256": row["source_wire_sha256"], "input_ids_sha256": row["input_ids_sha256"],
                             "logits_sha256": row["logits_sha256"]})
        report[wire] = {"physical_reads": len(physical), "swap_mirrors_checked": mirror_checks,
                        "physical_candidate_ties": sum(r["selected_letter"] == "tie" for r in physical),
                        "rows": sorted(physical, key=lambda r: r["index"]),
                        "candidate_ab": _summary(_aligned(matched, truth, wire == "off"), truth, edges)}
    return report


def score(a, book, frozen, teachers, received) -> dict:
    """Read three completed stages and independently resolve all 16 gold decisions, without model calls."""
    from twoq_inputs import load_events, load_questions, neighbors
    from twoq_native import load_frozen, load_teacher_rows
    from twoq_receiver import load_receiver_rows

    for stage, receipt in (("freeze", frozen), ("teacher", teachers), ("receive", received)):
        require(receipt["status"] == "COMPLETE" and receipt["stage"] == stage and receipt["run"] == a.run,
                "incomplete or foreign " + stage + " return")
    events, questions = load_events(a.data), load_questions(a.data)
    truth, options, edges = _truth(events, questions)
    adjacency = _neighbors(edges)
    require(neighbors(events) == adjacency, "swap graph differs from the two independently reconstructed facts")
    key_hash = _verify_key(a, book, truth, options)
    tokens = book["tokens"]
    require(set(tokens["events"]) == set(events) == set(tokens["direct"]) and set(tokens["questions"]) == set(FACES),
            "different signed event/question token panel")
    for event, record in events.items():
        history = record["history"]
        require(tokens["events"][event]["body_sha256"] == sha256(history.encode()).hexdigest()
                and set(tokens["direct"][event]) == set(FACES), "wrong signed event history or direct panel")
        for face in FACES:
            body = questions[face]["body"]
            require(tokens["questions"][face]["body_sha256"] == sha256(body.encode()).hexdigest()
                    and tokens["direct"][event][face]["body_sha256"] == sha256((history + "\n" + body).encode()).hexdigest(),
                    "different signed question or joint teacher text")
    data = load_frozen(a, book, frozen)
    require(set(data) == set(events), "incomplete frozen artifacts")
    teacher_rows = load_teacher_rows(a, book, teachers)
    receiver_rows = load_receiver_rows(a, book, received, data)
    geometry = _geometry(data, tokens, edges)
    teacher = _teacher_score(teacher_rows, truth, options, edges)
    receiver = _receiver_score(receiver_rows, truth, options, edges, adjacency, geometry["by_event"], tokens)
    gold = {e: {f: {"letter": label, "text": _selected(options[f], label)} for f, label in faces.items()}
            for e, faces in truth.items()}
    return {"format": "galatea.o300.two-question.score.v1", "registration_sha256": SEMANTIC_SHA,
            "answer_key_sha256": key_hash, "contexts": 1, "events": len(events), "gold_event_faces": 16,
            "physical_reads": {"freeze": len(data), "teacher": len(teacher_rows), "receive": len(receiver_rows)},
            "truth": gold, "geometry": geometry, "teacher": teacher, "receiver": receiver}
