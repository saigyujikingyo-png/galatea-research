"""Offline reader of the two signed stages of right-cache-content-positive-02."""
import argparse
import hashlib
import json
import math
import re
import struct
import unicodedata
from collections import Counter
from datetime import datetime, timedelta
from pathlib import Path
from types import ModuleType
from uuid import UUID

import numpy as np
from tokenizers import Tokenizer

from content_inputs import build_book


TICKET = "right-cache-content-positive-02"
LAUNCHER = "Cedar"
LAUNCHER_THREAD = "deployment-ebc25987700d"
LEDGER_WRITER = "Claude"
WINDOW_MINUTES = 40
RESERVATION_TEXT = ("Public content control. 16 free-name requests followed by 32 choice requests in two display "
                    "orders. Zero updates. Sole launcher Cedar. Ledger writer Claude.")
GPU_UUID_SHA256 = "cb4da630878ae4bd25f497f70a7db07ef39e1149be83f3fbcac9106a38460077"
SCIENCE_DIR = Path(__file__).resolve().parent
SCIENCE_SHA256 = "d894050cc8431e1a0782c0335220cb33a94f2f9cf9ae719513a4c6ff6b8cea28"
CONTRACT_SHA256 = "d0155468357eb4f479f6086731dec96ca63a40c5e8f30de486ddd59e2fe468bf"
BOOK_SHA256 = "8728f3c99f473066b0613ef0601d6354ff9877254fb0a105c78a3f5d0fddec6e"
R02_ISSUE = "71a246b06ac8423dd5c48fcfeb9412a97846258f7425212e5f06d80e05a48719"
R02_REGISTRATION = "7240ff39bc9d78b4e01756f067b25c528be9cc6cbf9d2992b85bb2d1b48072ae"
AXES = ("current", "first")
ORDERS = ("original", "swapped")
DISPLAYS = ("original", "reversed")
MODES = ("free", *DISPLAYS)
FIELDS = ("id", "event", "order", "axis", "mode")
LIMITS = {"free": 32, "choice": 1}
COUNTS = {"free": 16, "choice": 32}
CHOICES = (236776, 236799)
VOCAB = 262144
DTYPES = {"torch.float32": "<f4", "torch.float16": "<f2", "torch.bfloat16": "<u2"}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def digest(value):
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None


def verified(path, expected):
    require(digest(expected) and not path.is_symlink() and path.is_file(), f"missing signed file: {path}")
    raw = path.read_bytes()
    require(sha(raw) == expected, f"SHA-256 differs: {path}")
    return raw


def unique(pairs):
    result = {}
    for key, value in pairs:
        require(key not in result, f"duplicate JSON key: {key}")
        result[key] = value
    return result


def parse(raw):
    def invalid(value):
        raise ValueError(f"invalid JSON number: {value}")
    return json.loads(raw, object_pairs_hook=unique, parse_constant=invalid)


def lines(raw):
    return [parse(line) for line in raw.splitlines()]


def encoded(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def expect(actual, fields, where):
    for key, value in fields.items():
        require(key in actual and encoded(actual[key]) == encoded(value), f"{where}: wrong {key}")


def ids_sha(ids):
    return sha(struct.pack(f"<{len(ids)}I", *ids))


def facts(history):
    """Resolve both approval lines against the four seal mappings in this version."""
    rows = history.split("\n")
    mapping = {}
    for i in (0, 1, 3, 4):
        match = re.fullmatch(r"保管员：(.+章)交存(.+)。", rows[i])
        require(match is not None, "unrecognized signed mapping")
        mapping[match[1]] = match[2]
    first = re.fullmatch(r"核对员：这件样件首次确认以(.+章)交存。", rows[2])
    current = re.fullmatch(r"核对员：这件样件现确认改以(.+章)交存，替代首次登记。", rows[5])
    require(len(mapping) == 4 and first and current, "unrecognized approval")
    return {"current": mapping[current[1]], "first": mapping[first[1]]}, rows[0].split("交存")[1][:-1]


def load_science(directory):
    verified(directory / "PHASES.md", CONTRACT_SHA256)
    path = directory / "pilot02.py"
    source = verified(path, SCIENCE_SHA256)
    module = ModuleType("pilot02")
    module.__file__ = str(path)
    # Execute exactly the verified source bytes, independent of any local .pyc.
    exec(compile(source, str(path), "exec"), module.__dict__)
    require(module.TICKET == TICKET, "different science ticket")
    return module


def register(reference, book_path, book_sha256, name_instruction):
    issue = parse(verified(reference / "ISSUE.json", R02_ISSUE))
    expect(issue, {"run": "o300-two-question-input-01-r02", "semantic_sha256": R02_REGISTRATION}, "r02")
    registration = parse(verified(reference / "data/registration.json", R02_REGISTRATION))
    originals = {}
    for name in ("events.jsonl", "questions.jsonl", "event.png"):
        entry = registration["files"][name]
        expect(issue["files"]["data/" + name], entry, name)
        raw = verified(reference / "data" / name, entry["sha256"])
        require(len(raw) == entry["bytes"], f"r02 length: {name}")
        originals[name] = raw
    assets = reference / "tokenizer"
    tokenizer = Tokenizer.from_buffer(verified(assets / "tokenizer.json", issue["files"]["tokenizer/tokenizer.json"]["sha256"]))
    book = parse(verified(book_path, book_sha256))
    rebuilt = build_book(reference / "data", assets)
    require(encoded(book) == encoded(rebuilt) and book["ticket"] == TICKET and book["kind"] == "donor",
            "book differs from the public registration, rendering or tokenization")
    expect(registration["image_pixels"], {"rgb_sha256": book["rgb_sha256"], "size": [192, 192]}, "r02 RGB")

    questions = {}
    for q in lines(originals["questions.jsonl"]):
        stem, a, b, instruction = q["body"].split("\n")
        require(a.startswith("A. ") and b.startswith("B. ") and instruction == "请只答 A 或 B。", "choice syntax")
        questions[q["question"], q["order"]] = (stem, (a[3:], b[3:]))
    by_id = {r["id"]: r for r in book["rows"]}
    require(len(by_id) == len(book["rows"]) == 48, "duplicate or incomplete registration")
    panel = {}
    for event in lines(originals["events.jsonl"]):
        original = event["history"]
        event_id = event["event"]
        require(sha(original.encode()) == event["history_sha256"] and event["history_sha256"][:24] == event_id,
                "history identity")
        history_lines = original.split("\n")
        swapped = "\n".join([history_lines[1], history_lines[0], *history_lines[2:]])
        versions = {}
        for order, history in zip(ORDERS, (original, swapped), strict=True):
            truth, head = facts(history)
            versions[order] = {"truth": truth, "first_line": head,
                               "mapping_lines": [{"line": i + 1, "text": line}
                                                 for i, line in enumerate(history.splitlines())
                                                 if i in (0, 1, 3, 4)]}
            for axis in AXES:
                stem = questions[axis, "original"][0] if axis == "current" else "核对员第一次确认这件样件时，获批的章对应哪种收纳物？"
                original_names = questions[axis, "original"][1]
                require(truth[axis] in original_names and questions[axis, "reversed"][1] == original_names[::-1],
                        "answer missing from displays or reversed contents differ")
                for mode in MODES:
                    suffix = name_instruction
                    if mode != "free":
                        a, b = questions[axis, mode][1]
                        suffix = f"A. {a}\nB. {b}\n请只答 A 或 B。"
                    key = f"{event_id}-{order}-{axis}-{mode}"
                    expect(by_id[key], dict(zip(FIELDS, (key, event_id, order, axis, mode), strict=True))
                           | {"body": f"{history}\n{stem}\n{suffix}"}, key)
        require(versions["original"]["truth"] == versions["swapped"]["truth"]
                and versions["original"]["first_line"] != versions["swapped"]["first_line"], "wrong history swap")
        panel[event_id] = versions
    require(len(panel) == 4 and len({tuple(v["original"]["truth"].values()) for v in panel.values()}) == 4,
            "r02 factorial panel")
    choices = {key: value[1] for key, value in questions.items()}
    return book, tokenizer, panel, choices


def booking_utc(text):
    # The Windows ledger clock writes ISO UTC timestamps at up to microsecond precision.
    require(isinstance(text, str) and re.fullmatch(
        r"[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}(?:\.[0-9]{1,6})?(?:Z|\+00:00)", text),
        "invalid UTC booking timestamp")
    return datetime.fromisoformat(text)


def read_lease(job, row_sha256, book_sha256, package_sha256):
    path = job / "lease.json"
    require(path.is_file() and not path.is_symlink(), "missing returned lease")
    raw = path.read_bytes()
    lease = parse(raw)
    expect(lease, {"ticket": TICKET, "row_sha256": row_sha256, "input_book_sha256": book_sha256,
                   "package_sha256": package_sha256, "owner": LAUNCHER, "owner_thread": LAUNCHER_THREAD,
                   "ledger_writer": LEDGER_WRITER, "node": "compute-3188.example.invalid",
                   "physical_directory": f"site-data/project/{TICKET}/physical-01",
                   "manifest_sha256": "25685c172607c86f4756c35268d53adf51e8bc29104204d37aa325b4966c9538"}, "returned lease")
    row = lease["row"]
    require(sha(row.encode()) == row_sha256 and "\n" not in row and "\r" not in row, "external BOOKING row bytes")
    start, end = lease["utc"], lease["until"]
    require(row == f"{start} RESERVED until {end} | {RESERVATION_TEXT} | Spark B | {TICKET}",
            "wrong BOOKING row")
    require(booking_utc(end) - booking_utc(start) == timedelta(minutes=WINDOW_MINUTES),
            "wrong BOOKING window")
    require(type(lease["number"]) is int and type(lease["previous_release_number"]) is int
            and lease["number"] > lease["previous_release_number"] >= 2723 and digest(lease["previous_release_sha256"]),
            "wrong reservation or predecessor")
    if lease["previous_release_number"] == 2723:
        expect(lease, {"previous_release_sha256": "d45d84107303bd10fc90f66d05be04ee434850ab57299809e03b0d7dd26026c0"},
               "signed #2723 release")
    keys = ("number", "row_sha256", "utc", "until", "previous_release_number", "previous_release_sha256")
    device = str(UUID(lease["gpu_uuid"].lower().removeprefix("gpu-")))
    board_sha = sha(device.encode())
    require(board_sha == GPU_UUID_SHA256, "wrong registered Spark B UUID")
    return {**{k: lease[k] for k in keys}, "lease_sha256": sha(raw)}, board_sha


def stage_files(directory, complete_sha256, common, stage, parents, board_sha):
    receipt = parse(verified(directory / "complete.json", complete_sha256))
    envelope = {**common, "stage": stage, "parents": parents}
    expect(receipt, {**envelope, "status": "COMPLETE", "updates": 0, "actual_updates": 0,
                     "row_count": COUNTS[stage], "physical_requests": COUNTS[stage],
                     "max_new_tokens": LIMITS[stage], "temperature": 0}, f"{stage}/complete")
    expect(receipt["actual_device"], {"device": "gb10", "sm": [12, 1], "uuid_sha256": board_sha}, stage)
    expect(receipt["runtime_identity"], {"backend": "vllm-modelopt", "revision": "a19cfe00be84568a6867111c9a68c9c44fdcffe6"},
           f"{stage} runtime")
    stage_pid, worker_pid = receipt["stage_pid"], receipt["worker_pid"]
    require(all(type(pid) is int and pid > 0 for pid in (stage_pid, worker_pid)), f"{stage}: invalid process ID")
    expect(receipt["runtime_identity"]["worker"], {"uuid_sha256": board_sha, "process_id": worker_pid}, f"{stage} worker")
    manifest = parse(verified(directory / "artifacts.json", receipt["artifacts_sha256"]))
    require(not directory.is_symlink() and not (directory / "incomplete.json").exists(), f"partial {stage}")
    present = set()
    for path in directory.rglob("*"):
        require(not path.is_symlink() and (path.is_file() or path.is_dir()), f"non-regular artifact: {path}")
        if path.is_file():
            present.add(path.relative_to(directory).as_posix())
    require(set(manifest) == present - {"artifacts.json", "complete.json"}, f"{stage} artifact inventory")
    required = {"started.json", "admission-memory.json", "requests.jsonl", "rows.jsonl"}
    require(required <= set(manifest), f"missing {stage} evidence")
    tables = {}
    for name, entry in manifest.items():
        path = directory / name
        require(set(entry) == {"bytes", "sha256"} and type(entry["bytes"]) is int
                and path.stat().st_size == entry["bytes"], f"wrong size for {stage}/{name}")
        raw = verified(path, entry["sha256"])
        if name in required:
            tables[name] = raw
    for name, key in (("rows.jsonl", "rows_sha256"), ("requests.jsonl", "requests_sha256"),
                      ("admission-memory.json", "admission_memory_sha256")):
        require(receipt[key] == manifest[name]["sha256"], f"{stage}: wrong {key}")
    expect(parse(tables["started.json"]), {**envelope, "pid": stage_pid}, "started")
    expect(parse(tables["admission-memory.json"]), {**envelope, "pid": stage_pid, "gpu_uuid_sha256": board_sha}, "admission")
    stops = receipt["stop_token_ids"]
    require(isinstance(stops, list) and all(type(i) is int and 0 <= i < VOCAB for i in stops)
            and stops == sorted(set(stops)) and {1, 106} <= set(stops), f"{stage}: stop token contract")
    return receipt, manifest, lines(tables["requests.jsonl"]), lines(tables["rows.jsonl"])


def check_request(stage, index, spec, row, request, used):
    label = spec["id"]
    expect(row, {k: spec[k] for k in (*FIELDS, "body_sha256", "rendered_sha256", "expanded_ids",
                                       "last_position", "last_token")}, label)
    nonce, physical = row["nonce"], row["physical_uid"]
    require(isinstance(nonce, str) and re.fullmatch(r"[a-f0-9]{32}", nonce), f"{label}: invalid nonce")
    base = f"{TICKET}-{stage}-{index:03d}"
    uid = base + "-" + nonce
    expect(request, {"index": index, "id": label, "external_uid": uid, "nonce": nonce,
                     "max_tokens": LIMITS[stage]}, f"{label} request")
    require(row["external_uid"] == uid and isinstance(physical, str)
            and re.fullmatch(re.escape(uid) + r"(?:-[0-9a-f]{8})?", physical)
            and nonce not in used and physical not in used, f"{label}: unbound or reused physical request")
    used.update((nonce, physical))
    return {"backend": "vllm-modelopt", "logical_uid": base, "uid": physical, "external_uid": uid,
            "nonce": nonce, "kind": "donor", "key": label, "pair": None, "event": spec["event"], "target": None}


def check_trace(spec, row, identity, book):
    trace = row["trace"]
    ids = spec["expanded_ids"]
    image_rows = [i for i, token in enumerate(ids) if token == 258880]
    expect(trace, {**identity, "png_sha256": book["source_sha256"]["event.png"], "rgb_sha256": book["rgb_sha256"],
                   "lexical_sha256": ids_sha(spec["lexical_ids"]), "expanded_ids_sha256": ids_sha(ids),
                   "tokens": len(ids), "last_position": spec["last_position"], "last_token": spec["last_token"],
                   "image_rows": image_rows, "hidden_rows": {"24": [1, 2816], "30": [1, 2816]},
                   "emitted": row["emitted_ids"][0], "candidate_ids": list(CHOICES)}, spec["id"])
    pixels = trace["applied_pixels"]
    require(len(image_rows) == 256 and pixels["dtype"] in DTYPES and len(pixels["shape"]) == 2
            and all(type(n) is int and n > 0 for n in pixels["shape"]), "invalid applied pixels")
    hashes = (pixels["sha256"], trace["patch_positions_sha256"], trace["projected_image_sha256"],
              trace["embeddings_sha256"], trace["hidden_sha256"]["24"], trace["hidden_sha256"]["30"],
              trace["logits_sha256"])
    require(all(digest(h) for h in hashes) and trace["logits_dtype"] in DTYPES and
            len(trace["candidate_logits"]) == 2 and all(type(x) in (int, float) and math.isfinite(x)
            for x in trace["candidate_logits"]), "incomplete native prefill trace")
    return encoded([pixels, trace["patch_positions_sha256"]])


def emission(row, stage, stops, tokenizer):
    ids = row["emitted_ids"]
    limit = LIMITS[stage]
    require(isinstance(ids, list) and 1 <= len(ids) <= limit
            and all(type(t) is int and 0 <= t < VOCAB for t in ids), "invalid emitted token IDs")
    start = row["last_position"]
    expect(row, {"greedy_ids": ids, "step_input_ids": [row["last_token"], *ids[:-1]],
                 "step_positions": list(range(start, start + len(ids)))}, row["id"])
    reason = row["finish_reason"]
    require(not set(ids[:-1]).intersection(stops), "tokens after terminal token")
    if reason == "stop":
        require(ids[-1] in stops and (row["stop_reason"] is None or
                (type(row["stop_reason"]) is int and row["stop_reason"] == ids[-1])), "unexplained stop")
        expect(row, {"stop_token_id": ids[-1]}, row["id"])
        visible = ids[:-1]
    else:
        require(reason == "length" and len(ids) == limit and ids[-1] not in stops, "unexplained length or finish reason")
        expect(row, {"stop_reason": None, "stop_token_id": None}, row["id"])
        visible = ids
    # The frozen backend returns the raw text used by HF decode(clean_up_tokenization_spaces=False).
    decoded = tokenizer.decode(visible, skip_special_tokens=True)
    require(row["text"] == decoded, f'{row["id"]}: text vs emitted IDs')
    return decoded


def vocabulary(directory, manifest, index, row):
    name = f"vocab-{index:03d}.bin"
    expect(row, {"vocab_file": name, "vocab_shape": [1, VOCAB], "candidate_ids": list(CHOICES)}, row["id"])
    kind = row["vocab_dtype"]
    require(kind in DTYPES and manifest[name]["sha256"] == row["vocab_sha256"], "wrong vocabulary dtype or digest")
    raw = verified(directory / name, row["vocab_sha256"])
    values = np.frombuffer(raw, dtype=DTYPES[kind])
    require(values.size == VOCAB, "wrong vocabulary length")
    if kind == "torch.bfloat16":
        values = (values.astype("<u4") << 16).view("<f4")
    a, b = [float(values[i]) for i in CHOICES]
    require(not np.isnan(values).any() and not np.isposinf(values).any() and math.isfinite(a) and math.isfinite(b),
            "NaN, +inf or non-finite A/B score")
    require(isinstance(row["scores_ab"], list) and len(row["scores_ab"]) == 2 and
            all(type(x) in (int, float) for x in row["scores_ab"]) and row["scores_ab"] == [a, b],
            "A/B scores differ from full vocabulary")
    peak = int(np.argmax(values))
    require(peak == row["emitted_ids"][0], "full-vocabulary argmax differs from actual first token")
    return {"scores_ab": [a, b], "candidate_letter": "tie" if a == b else ("A" if a > b else "B"),
            "argmax_id": peak, "negative_infinity_count": int(np.isneginf(values).sum()),
            "vocab_sha256": row["vocab_sha256"], "vocab_file": name, "vocab_dtype": kind}


def classify_free(text, finish, correct, names):
    value = unicodedata.normalize("NFC", text).strip()
    if finish == "length":
        return value, None, "truncated"
    if value in names:
        return value, value, "correct_name" if value == correct else "wrong_name"
    if sum(value.count(name) for name in names) >= 2:
        return value, None, "multiple"
    return value, None, "non_name"


def observe(row, stage, panel, choices, names, vocab, decoded):
    event, order, axis, mode = (row[k] for k in FIELDS[1:])
    version = panel[event][order]
    gold = version["truth"][axis]
    result = {k: row[k] for k in (*FIELDS, "emitted_ids", "text", "finish_reason", "stop_reason", "stop_token_id",
                                  "physical_uid", "body_sha256", "rendered_sha256")}
    result.update(gold=gold, first_line=version["first_line"], decoded_text=decoded,
                  expanded_ids_sha256=row["trace"]["expanded_ids_sha256"])
    if stage == "free":
        value, selected, outcome = classify_free(decoded, row["finish_reason"], gold, names)
        result.update(normalized=value, outcome=outcome)
    else:
        displayed = dict(zip(("A", "B"), choices[axis, mode], strict=True))
        letter = dict(zip(CHOICES, ("A", "B"), strict=True)).get(row["emitted_ids"][0])
        selected = displayed.get(letter)
        result.update(**vocab, displayed=displayed, emitted_letter=letter,
                      candidate_correct=displayed.get(vocab["candidate_letter"]) == gold,
                      outcome="non_ab" if letter is None else ("correct_letter" if selected == gold else "wrong_letter"))
    return {**result, "selected": selected, "correct": selected == gold}


def behavior(rows, events, axis, mode):
    pairs = [[rows[event, order, axis, mode] for order in ORDERS] for event in events]
    reads = [r for pair in pairs for r in pair]
    histogram = Counter(r["selected"] for r in reads if r["selected"] is not None)
    return {"version_denominator": len(reads), "event_denominator": len(pairs), "selected_names": dict(histogram),
            "unclassified_versions": sum(r["selected"] is None for r in reads),
            "gold_versions": sum(r["correct"] for r in reads),
            "first_line_versions": sum(r["selected"] == r["first_line"] for r in reads),
            "fixed_name_all_versions": next((name for name, n in histogram.items() if n == len(reads)), None),
            "both_orders_correct": sum(a["correct"] and b["correct"] for a, b in pairs),
            "both_follow_changed_first_line": sum(all(r["selected"] == r["first_line"] for r in p) for p in pairs),
            "both_same_known_name": sum(a["selected"] is not None and a["selected"] == b["selected"] for a, b in pairs)}


def summarize(records, panel):
    rows = {(r["event"], r["order"], r["axis"], r["mode"]): r for r in records}
    require(len(records) == len(rows) == 48, "incomplete unique result matrix")
    axes = {}
    for axis in AXES:
        events, patterns = {}, Counter()
        for event in panel:
            six = [rows[event, order, axis, mode] for order in ORDERS for mode in MODES]
            count = sum(r["correct"] for r in six)
            events[event] = {"correct": count, "required": 6, "strict": count == 6, "rows": [r["id"] for r in six]}
            for order in ORDERS:
                a, b = (rows[event, order, axis, mode] for mode in DISPLAYS)
                if a["emitted_letter"] is None or b["emitted_letter"] is None:
                    patterns["non_ab"] += 1
                elif a["emitted_letter"] == b["emitted_letter"]:
                    patterns["same_letter"] += 1
                else:
                    patterns["same_content"] += 1
        strict = sum(e["strict"] for e in events.values())
        axis_rows = [r for r in records if r["axis"] == axis]
        choices = [r for r in axis_rows if r["mode"] != "free"]
        free = Counter(r["outcome"] for r in axis_rows if r["mode"] == "free")
        actual = Counter(r["outcome"] for r in choices)
        ties = sum(r["candidate_letter"] == "tie" for r in choices)
        axes[axis] = {
            "strict_events": strict, "original_events": 4, "by_event": events,
            "free": {"denominator": 8, **{k: free[k] for k in ("correct_name", "wrong_name", "multiple", "non_name", "truncated")}},
            "actual_choice": {"denominator": 16, **{k: actual[k] for k in ("correct_letter", "wrong_letter", "non_ab")}},
            "candidate_choice": {"denominator": 16, "correct": sum(r["candidate_correct"] for r in choices),
                                 "incorrect": sum(not r["candidate_correct"] and r["candidate_letter"] != "tie" for r in choices),
                                 "ties": ties},
            "across_displays": {"version_denominator": 8, **{k: patterns[k] for k in ("same_content", "same_letter", "non_ab")}},
            "across_history_orders": {m: behavior(rows, panel, axis, m) for m in MODES}}
    return axes


def score(reference: Path, book: Path, job: Path, *, book_sha256: str, package_sha256: str, issue_sha256: str,
          free_sha256: str, choice_sha256: str, row_sha256: str, lease_sha256: str,
          science_dir: Path = SCIENCE_DIR) -> dict:
    """Read one fully externally bound two-stage return and compute each question's registered gate."""
    signatures = {"book_sha256": book_sha256, "package_sha256": package_sha256, "issue_sha256": issue_sha256,
                  "free_sha256": free_sha256, "choice_sha256": choice_sha256, "row_sha256": row_sha256,
                  "lease_sha256": lease_sha256}
    require(all(digest(v) for v in signatures.values()), "invalid external SHA-256")
    require(book_sha256 == BOOK_SHA256, "different frozen 02 input book")
    issue = parse(verified(Path(book).with_name("ISSUE.json"), issue_sha256))
    expect(issue, {"ticket": TICKET, "phase0_contract_sha256": CONTRACT_SHA256,
                   "phase0_reference_sha256": SCIENCE_SHA256, "phase0_book_sha256": BOOK_SHA256},
           "physical ISSUE / frozen science")
    expect(issue, {"launcher": LAUNCHER, "launcher_thread": LAUNCHER_THREAD, "ledger_writer": LEDGER_WRITER,
                   "window_minutes": WINDOW_MINUTES, "reservation_text": RESERVATION_TEXT}, "physical ISSUE / booking")
    expect(issue["files"]["run-book.json"], {"sha256": book_sha256, "bytes": Path(book).stat().st_size},
           "physical ISSUE / token book")
    science = load_science(Path(science_dir))
    registered, tokenizer, panel, displays = register(Path(reference), Path(book), book_sha256, science.INSTRUCTION)
    job = Path(job)
    reservation, board_sha = read_lease(job, row_sha256, book_sha256, package_sha256)
    require(reservation["lease_sha256"] == lease_sha256, "external lease SHA differs")
    common = {"ticket": TICKET, "reservation": reservation, **{k: signatures[k] for k in
              ("book_sha256", "issue_sha256", "package_sha256")}}
    # Include the proposal and the other sample in the exact-name/wrong-name inventory.
    names = {name for options in displays.values() for name in options} | {"铜扣盒", "石纹台"}
    records, stages, used, images = [], {}, set(), set()
    for stage, complete_sha in (("free", free_sha256), ("choice", choice_sha256)):
        directory = job / stage
        parents = {} if stage == "free" else {"free": free_sha256}
        receipt, manifest, requests, rows = stage_files(directory, complete_sha, common, stage, parents, board_sha)
        specs = [r for r in registered["rows"] if (r["mode"] == "free") == (stage == "free")]
        expected_vocab = {f"vocab-{i:03d}.bin" for i in range(len(specs))} if stage == "choice" else set()
        require({n for n in manifest if n.startswith("vocab-")} == expected_vocab, f"{stage}: vocabulary inventory")
        require(len(rows) == len(requests) == len(specs) == COUNTS[stage], f"{stage}: incomplete requests")
        tokens = 0
        for i, (spec, request, row) in enumerate(zip(specs, requests, rows, strict=True)):
            label = spec["id"]
            try:
                identity = check_request(stage, i, spec, row, request, used)
                decoded = emission(row, stage, receipt["stop_token_ids"], tokenizer)
                images.add(check_trace(spec, row, identity, registered))
                vocab = vocabulary(directory, manifest, i, row) if stage == "choice" else None
                record = observe(row, stage, panel, displays, names, vocab, decoded)
                record["stage_row"] = i + 1  # One-based line in the signed stage/rows.jsonl.
                if stage == "free":
                    mappings = science.approved_mappings(spec["body"])
                    exact, affirmative = science.classify(decoded, record["gold"], row["finish_reason"], mappings)
                else:
                    exact = affirmative = record["correct"]
                record["columns"] = {"exact": exact, "unique_name": affirmative}
                records.append(record)
                tokens += len(row["emitted_ids"])
            except (KeyError, TypeError, ValueError, IndexError) as exc:
                raise ValueError(f"{stage}[{i}] {label}: {exc}") from exc
        expect(receipt, {"generated_tokens": tokens}, stage)
        stages[stage] = {k: receipt[k] for k in ("row_count", "rows_sha256", "requests_sha256", "artifacts_sha256",
                                                 "generated_tokens", "stop_token_ids")}
    require(len(images) == 1 and stages["free"]["stop_token_ids"] == stages["choice"]["stop_token_ids"],
            "different applied image or stop contract across requests")
    report = {
        "ticket": TICKET, "external": signatures, "reservation": reservation, "stages": stages,
        "r02_issue_sha256": R02_ISSUE, "r02_registration_sha256": R02_REGISTRATION,
        "independent_contexts": 1, "original_events": 4, "history_versions": 8, "updates": 0,
        "truth_by_version": panel, "axes": summarize(records, panel), "rows": records,
    }
    report["science"] = science.summarize(report, registered)
    report["science_sources"] = {"contract_sha256": CONTRACT_SHA256, "reference_sha256": SCIENCE_SHA256,
                                "book_sha256": BOOK_SHA256}
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("reference", "book", "job", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    for name in ("book", "package", "issue", "free", "choice", "row"):
        parser.add_argument("--" + name + "-sha256", required=True)
    parser.add_argument("--lease-sha256", required=True, help="separate owner digest for the returned lease file")
    parser.add_argument("--science-dir", type=Path, default=SCIENCE_DIR, help="directory with frozen science files")
    arguments = vars(parser.parse_args())
    out = arguments.pop("out")
    try:
        report = score(**arguments)
        with out.open("x", encoding="utf-8") as stream:
            json.dump(report, stream, allow_nan=False, ensure_ascii=False, indent=2)
            stream.write("\n")
    except (OSError, KeyError, TypeError, ValueError, IndexError) as exc:
        parser.exit(1, f"content score: {exc}\n")


if __name__ == "__main__":
    main()
