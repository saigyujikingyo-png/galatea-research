"""Issue and run the four-event O300 two-question experiment in three separately receipted processes."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import socket
from uuid import UUID

from fixed_o300_records import KIT_SHA, REGISTRATIONS, require, sha, source_kit, verified, write


SEMANTIC_RUN = "o300-two-question-input-01"
RUN = "o300-two-question-input-01-r02"
SEMANTIC = "7240ff39bc9d78b4e01756f067b25c528be9cc6cbf9d2992b85bb2d1b48072ae"
SENDER = "9acdd8093ef2dccfe757a660d2c9dd6ad741b15cd0ac7f0549cf13a678314862"
O300 = "7c62284724362a2482f07f81ce903d0cd6cfc52939035c0249ffbc3b414e04b3"
TRAIN = "948668c09c4cf91d3b14fbf76ea20a81f61b1e09e4788526a61ae2833948c59f"
REVISION = "a19cfe00be84568a6867111c9a68c9c44fdcffe6"
KIT_ZIP = "f3009614503459a025d6beda648ece589d3132521cf53c5b936e87240d515a42"
HOST_SHA = "3188f573bb3c222a7bed1e7763629a02e58ecbc4f561a9f6b9519b0b4d9cc4fa"
BOARD = "cb4da630878ae4bd25f497f70a7db07ef39e1149be83f3fbcac9106a38460077"
JOB_SHA = "ba1715b74b5491a03fa29ea7aefe52f7bd2bd14bce3613418e49dbb811168d27"
TOKENIZER = {"tokenizer.json": "cc8d3a0ce36466ccc1278bf987df5f71db1719b9ca6b4118264f45cb627bfe0f",
             "chat_template.jinja": "94899c0f917d93f6fe81c95744d1e8ddab2d21d39228d2e4aec1fb2a25bff413"}
MODEL_FILES = {"pilot": "d9bf9bfa46e5835e303c530fd76880c138626af66bc9e47690bb529421cc3ca4",
               "decoder": "691d7ec32ff4c09c3ec40244778e9abdf4b4d018957bf0681e6b0e05425ad376",
               "transformers_wheel": "829c2820aff91730b8ec45a4b8ff4be07f586a140b68a9073998b36fa35297dc"}
PROGRAM = ("two_question.py", "twoq_inputs.py", "twoq_native.py", "twoq_receiver.py", "twoq_score.py",
           "fixed_o300_records.py", "fixed_o300.py", "cross_native.py", "cross_panel.py", "cross_anchors.py",
           "cross_lexical.py", "cross_score.py", "teacher_cross.py", "receiver_order.py",
           "receiver_order_data.py", "receiver_order_score.py", "run-two-question-stage.sh")
COUNTS = {"contexts": 1, "events": 4, "facts": 2, "edges_per_axis": 2, "faces": 4,
          "event_reads": 4, "direct": 16, "question_only": 4, "matched_or_swapped": 96, "bridge_off": 4,
          "receiver_calls": 100, "updates": 0}
STAGES = ("freeze", "teacher", "receive")


def string_sha(s):
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def normalized_uuid(s):
    return str(UUID(s.lower().removeprefix("gpu-")))


def registration_header(a):
    doc = verified(a.data / "registration.json", SEMANTIC)
    require(doc["ticket"] == SEMANTIC_RUN and doc["status"] == "SEMANTIC_INPUTS_FROZEN", "wrong public registration")
    names = ("events.jsonl", "event.png") if a.stage == "freeze" else ("events.jsonl", "event.png", "questions.jsonl")
    for name in names:
        f = a.data / name
        require(f.stat().st_size == doc["files"][name]["bytes"] and sha(f) == doc["files"][name]["sha256"],
                "changed public input: " + name)
    require(all(sha(a.assets / name) == digest for name, digest in TOKENIZER.items()), "changed tokenizer or template")
    return {"run": RUN, "semantic_ticket": SEMANTIC_RUN, "semantic_sha256": SEMANTIC, "protocol_sha256": doc["prospective_protocol_sha256"],
            "key_sha256": doc["files"]["answer-key.jsonl"]["sha256"], "counts": COUNTS,
            "program_sha256": {name: sha(Path(__file__).with_name(name)) for name in PROGRAM},
            "kit_zip_sha256": KIT_ZIP, "kit_manifest_sha256": KIT_SHA, "checkpoint_sha256": O300,
            "sender_sha256": SENDER, "model_revision": REVISION, "tokenizer_sha256": TOKENIZER,
            "physical_inputs": {**MODEL_FILES, "plan": REGISTRATIONS["physical"]["plan"], "train": TRAIN,
                                "index": REGISTRATIONS["physical"]["index"]},
            "physical_assignment": {"host_sha256": HOST_SHA, "gpu_uuid_sha256": BOARD,
                                    "job_path_sha256": JOB_SHA, "last_known_line": 2715}}


def check_lease(lease_path, digest, at=None, *, book_sha256, package_sha256):
    raw = lease_path.read_bytes()
    lease = json.loads(raw)
    row = lease["row"]
    fields = [field.strip() for field in row.split("|")]
    require("\n" not in row and "\r" not in row and len(fields) == 4 and fields[1]
            and fields[0] == f'{lease["utc"]} RESERVED until {lease["until"]}'
            and fields[2:] == ["Spark B", RUN], "wrong reservation row or equipment")
    start, until = (datetime.fromisoformat(lease[key]) for key in ("utc", "until"))
    require(start.utcoffset() is not None and until.utcoffset() is not None and start < until,
            "invalid reservation window")
    require(lease["ticket"] == RUN and string_sha(lease["node"]) == HOST_SHA and type(lease["number"]) is int
            and lease["number"] > 2715 and string_sha(normalized_uuid(lease["gpu_uuid"])) == BOARD
            and string_sha(row) == lease["row_sha256"] == digest, "wrong new reservation, raw digest or hardware")
    require(lease["input_book_sha256"] == book_sha256 and lease["package_sha256"] == package_sha256
            and lease["manifest_sha256"] == KIT_SHA and len(package_sha256) == 64
            and all(c in "0123456789abcdef" for c in package_sha256), "lease has a different issued book, package or source kit")
    directory = lease.get("physical_directory")
    require(isinstance(directory, str) and string_sha(directory) == JOB_SHA, "different owner-declared physical directory")
    if at is not None:
        require(start <= at < until, "owner lease expired or has not started")
    return {"number": lease["number"], "row_sha256": digest, "utc": lease["utc"], "until": lease["until"],
            "lease_sha256": hashlib.sha256(raw).hexdigest(), "package_sha256": package_sha256, "input_book_sha256": book_sha256}


def active_reservation(a):
    require(string_sha(socket.gethostname().split(".", 1)[0].lower()) == HOST_SHA
            and a.job.is_absolute() and a.job == a.job.resolve(strict=True) and string_sha(str(a.job)) == JOB_SHA
            and string_sha(normalized_uuid(a.expected_uuid)) == BOARD, "wrong owner host, GPU or canonical job path")
    return check_lease(a.job / "lease.json", a.reservation_sha256, datetime.now(timezone.utc),
                       book_sha256=a.book_sha256, package_sha256=a.package_sha256)


def record_admission_memory(a):
    import torch
    from cross_native import _board
    board = _board(a)
    free, total = torch.cuda.mem_get_info(0)
    host = {}
    for line in Path("/proc/meminfo").read_text().splitlines():
        name, _, fields = line.partition(":")
        if name in ("MemFree", "MemAvailable", "Cached"):
            value, unit = fields.split()
            require(unit == "kB", "unexpected Linux memory unit")
            host[name] = int(value)
    require(set(host) == {"MemFree", "MemAvailable", "Cached"}, "missing host memory observation")
    floor = a.reserve_mib * 1024**2
    record = {"run": RUN, "stage": a.stage, "reservation_sha256": a.reservation_sha256,
              "utc": datetime.now(timezone.utc).isoformat(), "pid": os.getpid(), "gpu_uuid_sha256": board["uuid_sha256"],
              "cuda_free_bytes": free, "cuda_total_bytes": total, "floor_bytes": floor, "host_kib": host}
    path = a.out / "admission-memory.json"
    write(path, record)
    require(free >= floor, f"CUDA free={free} bytes, total={total} bytes, required={floor} bytes before stage")
    return sha(path)


def check_memory_receipt(a, stage, digest, reservation):
    memory = verified(a.job / stage / "admission-memory.json", digest)
    stored_utc = memory.get("utc")
    require(isinstance(stored_utc, str) and type(memory.get("pid")) is int and memory["pid"] > 0,
            "incomplete memory sample process or time")
    sampled = datetime.fromisoformat(stored_utc)
    require(sampled.utcoffset() is not None and datetime.fromisoformat(reservation["utc"]) <= sampled
            < datetime.fromisoformat(reservation["until"]), "memory sample outside the owner window")
    host = memory.get("host_kib")
    require(isinstance(host, dict) and set(host) == {"MemFree", "MemAvailable", "Cached"}
            and all(type(v) is int and v >= 0 for v in host.values()), "invalid host KiB observations")
    require(all(type(memory.get(k)) is int for k in ("cuda_total_bytes", "cuda_free_bytes", "floor_bytes")),
            "invalid CUDA byte observations")
    require(memory["run"] == RUN and memory["stage"] == stage and memory["reservation_sha256"] == a.reservation_sha256
            and memory["gpu_uuid_sha256"] == BOARD and memory["floor_bytes"] == 12288 * 1024**2
            and memory["cuda_total_bytes"] >= memory["cuda_free_bytes"] >= memory["floor_bytes"], "different stage memory admission")


def validate_result(stage, value):
    board = value["actual_device"]
    actual_uuid = string_sha(normalized_uuid(board["uuid"])) if "uuid" in board else board["uuid_sha256"]
    require(actual_uuid == BOARD and board["device"] == "gb10" and board["sm"] == [12, 1], "wrong measured GPU")
    if stage == "freeze":
        require(value["native_event_calls"] == 4 and len(value["events"]) == 4 and value["sender_sha256"] == SENDER,
                "incomplete event freeze or wrong real sender")
    elif stage == "teacher":
        require(value["native_teacher_calls"] == 20, "incomplete direct or blind teacher return")
    else:
        require(value["receiver_calls"] == 100 and value["actual_updates"] == 0 and value["checkpoint_sha256"] == O300
                and value["adapter_before"] == value["adapter_after"], "incomplete or changed frozen receiver")


def prior_returns(a, book, reservation):
    results, parents = {}, {}
    for stage in STAGES[:STAGES.index(a.stage) if a.stage in STAGES else len(STAGES)]:
        digest = getattr(a, stage + "_sha256")
        doc = verified(a.job / stage / "complete.json", digest)
        require(doc["status"] == "COMPLETE" and doc["run"] == RUN and doc["stage"] == stage
                and doc["book_sha256"] == a.book_sha256 and doc["program_sha256"] == book["program_sha256"]
                and doc["reservation"] == reservation and doc["parents"] == parents,
                "different event barrier, ticket, source, lease or return sequence")
        validate_result(stage, doc)
        check_memory_receipt(a, stage, doc["admission_memory_sha256"], reservation)
        results[stage] = doc
        parents[stage] = digest
    return results, parents


def options():
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="stage", required=True)
    for stage in ("register", *STAGES, "score"):
        p = subs.add_parser(stage)
        for name in ("data", "assets", "source-kit"):
            p.add_argument("--" + name, type=Path, required=True)
        if stage in ("register", "score"):
            p.add_argument("--out", type=Path, required=True)
        if stage != "register":
            p.add_argument("--book", type=Path, required=True)
            p.add_argument("--book-sha256", required=True)
            p.add_argument("--job", type=Path, required=True)
            p.add_argument("--reservation-sha256", required=True)
            p.add_argument("--package-sha256", required=True)
        if stage in STAGES:
            p.add_argument("--expected-uuid", required=True)
            p.add_argument("--model", type=Path, required=True)
        if stage == "freeze":
            p.add_argument("--sender", type=Path, required=True)
        if stage in ("freeze", "receive"):
            p.add_argument("--plan", type=Path, required=True)
        if stage == "receive":
            for name in ("index", "train", "o", "s", "pilot", "decoder", "transformers-wheel"):
                p.add_argument("--" + name, type=Path, required=True)
        if stage == "score":
            p.add_argument("--key", type=Path, required=True)
        seen = STAGES[:STAGES.index(stage)] if stage in STAGES else STAGES if stage == "score" else ()
        for name in seen:
            p.add_argument("--" + name + "-sha256", required=True)
    return parser.parse_args()


def execute(a):
    a.run, a.device_class, a.cpu_fixture, a.panel = RUN, "gb10", False, "all"
    a.reserve_mib, a.expert_cache_mib = 12288, 512
    expected = registration_header(a)
    if a.stage != "freeze":
        from twoq_inputs import build_tokens
        expected["tokens"] = build_tokens(a.data, a.assets)
    if a.stage == "register":
        a.out.mkdir(parents=True, exist_ok=False)
        write(a.out / "run-book.json", expected)
        return
    book = verified(a.book, a.book_sha256)
    if a.stage == "freeze":
        require({k: v for k, v in book.items() if k != "tokens"} == expected, "different event freeze contract")
        # Only the four signed event-side read points are available to the native producer.
        book = {**expected, "tokens": {"events": book["tokens"]["events"]}}
    else:
        require(expected == book, "signed book differs from the issued program, inputs or prospective token positions")
    if a.stage in STAGES:
        reservation = active_reservation(a)
        a.out = a.job / a.stage
        if a.stage in ("freeze", "receive"):
            require(sha(a.plan) == book["physical_inputs"]["plan"], "different public Stage 1 plan")
        if a.stage == "freeze":
            require(sha(a.sender) == SENDER, "wrong frozen sender source")
        if a.stage == "receive":
            for key, digest in MODEL_FILES.items():
                require(sha(getattr(a, key)) == digest, "different receiver input: " + key)
    else:
        require(sha(a.key) == book["key_sha256"], "different offline answer key")
        reservation = check_lease(a.job / "lease.json", a.reservation_sha256,
                                  book_sha256=a.book_sha256, package_sha256=a.package_sha256)
    previous, parents = prior_returns(a, book, reservation)
    a.out.mkdir(parents=True, exist_ok=False)
    header = {"stage": a.stage, "run": RUN, "reservation": reservation, "parents": parents,
              "book_sha256": a.book_sha256, "program_sha256": book["program_sha256"]}
    write(a.out / "started.json", header)
    try:
        if a.stage in STAGES:
            header["admission_memory_sha256"] = record_admission_memory(a)
        if a.stage == "freeze":
            from twoq_native import freeze
            value = freeze(a, book)
        elif a.stage == "teacher":
            from twoq_native import teacher
            value = teacher(a, book, previous["freeze"])
        elif a.stage == "receive":
            from twoq_receiver import receive
            value = receive(a, book, previous["freeze"])
        else:
            from twoq_score import score
            value = score(a, book, previous["freeze"], previous["teacher"], previous["receive"])
        if a.stage in STAGES:
            validate_result(a.stage, value)
            require(active_reservation(a) == reservation, "reservation changed during stage")
        write(a.out / "complete.json", {**value, **header, "status": "COMPLETE"})
    except BaseException as exc:
        write(a.out / "incomplete.json", {**header, "error": repr(exc)})
        raise


def main():
    a = options()
    source_kit(a.source_kit)
    if a.stage == "receive":
        require(sha(a.transformers_wheel) == MODEL_FILES["transformers_wheel"], "different receiver wheel")
        from campaign_overlay import training_transformers
        with training_transformers(a.transformers_wheel):
            execute(a)
    else:
        execute(a)


if __name__ == "__main__":
    main()
