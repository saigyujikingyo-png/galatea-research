"""Verify, register and execute the two native phases of the content teacher control."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import socket
import sys
from uuid import UUID
from zipfile import ZipFile


RUN = "right-cache-content-positive-01"
SITE = "compute-3188.example.invalid"
GPU = "cb4da630878ae4bd25f497f70a7db07ef39e1149be83f3fbcac9106a38460077"
MODEL_REVISION = "a19cfe00be84568a6867111c9a68c9c44fdcffe6"
KIT = "25685c172607c86f4756c35268d53adf51e8bc29104204d37aa325b4966c9538"
KIT_ZIP = "f3009614503459a025d6beda648ece589d3132521cf53c5b936e87240d515a42"
JOB = Path("site-data/project") / RUN / "physical-01"
FLOOR_MIB = 12288
STAGE_COUNTS = {"free": 16, "choice": 32}
IDENTITY = ("id", "event", "order", "axis", "mode")
BASE = Path(__file__).resolve().parent


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def text_sha(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def digest(value):
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None


def read_verified(path, expected):
    data = path.read_bytes()
    require(digest(expected) and hashlib.sha256(data).hexdigest() == expected, f"wrong file: {path.name}")
    return json.loads(data)


def json_bytes(value):
    return (json.dumps(value, allow_nan=False, sort_keys=True, ensure_ascii=False, separators=(",", ":")) + "\n").encode()


def save(path, value):
    with path.open("xb") as stream:
        stream.write(json_bytes(value))
        stream.flush()
        os.fsync(stream.fileno())


def file_set(directory):
    require(directory.is_dir() and not directory.is_symlink(), f"expected real directory: {directory}")
    files = {}
    for path in sorted(directory.rglob("*")):
        require(not path.is_symlink(), f"symlink in evidence tree: {path}")
        if path.is_file():
            files[path.relative_to(directory).as_posix()] = path
    return files


def verify_bundle(a):
    require(sha(a.archive) == a.package_sha256 and digest(a.package_sha256), "external ZIP digest")
    issue = read_verified(BASE / "ISSUE.json", a.issue_sha256)
    require(issue["ticket"] == RUN and issue["kit_manifest_sha256"] == KIT, "different issue or native kit")
    expected = issue["files"]
    actual = file_set(BASE)
    require(set(actual) == set(expected) | {"ISSUE.json"}, "overlay missing or has extra files")
    with ZipFile(a.archive) as z:
        require(len(z.namelist()) == len(actual) and set(z.namelist()) == set(actual), "ZIP inventory")
        require(z.read("ISSUE.json") == (BASE / "ISSUE.json").read_bytes(), "wrong unbundled ISSUE")
        for name, entry in expected.items():
            path = actual[name]
            require(z.getinfo(name).file_size == path.stat().st_size == entry["bytes"], f"wrong size: {name}")
            with z.open(name) as member:
                archive_digest = hashlib.file_digest(member, "sha256").hexdigest()
            require(archive_digest == sha(path) == entry["sha256"], f"wrong packaged or unpacked bytes: {name}")
    require(expected["run-book.json"]["sha256"] == a.book_sha256 and
            expected["oracle-source.zip"]["sha256"] == KIT_ZIP, "external book / original kit digest")
    # Start with -I -B. Only allow overlay modules after checking the entire read-only folder.
    sys.path.insert(0, str(BASE))
    from fixed_o300_records import source_kit
    source_kit(a.kit)
    from content_inputs import build_book
    book = read_verified(BASE / "run-book.json", a.book_sha256)
    rebuilt = build_book(BASE / "data", BASE / "tokenizer")
    require(rebuilt == book and json_bytes(rebuilt) == (BASE / "run-book.json").read_bytes(),
            "signed registration does not reproduce byte-for-byte")
    require(book["ticket"] == RUN and issue["model"]["revision"] == MODEL_REVISION, "wrong run or model revision")
    rows = book["rows"]
    require(len(rows) == 48 and len({row["id"] for row in rows}) == 48, "input denominator")
    events = {row["event"] for row in rows}
    require(len(events) == 4 and all(row["mode"] == "free" for row in rows[:16]), "different free block")
    cells = {(r["event"], r["order"], r["axis"], r["mode"]) for r in rows}
    require(cells == {(e, o, a, m) for e in events for o in ("original","swapped")
                      for a in ("current","first") for m in ("free","original","reversed")}, "different physical matrix")
    return book


def checked_lease(path, row_sha, book_sha, zip_sha, expected_uuid, at=None):
    raw = path.read_bytes()
    lease = json.loads(raw)
    row = lease["row"]
    fields = [v.strip() for v in row.split("|")]
    require("\n" not in row and "\r" not in row and len(fields) == 4 and fields[1] and
            fields[0] == f'{lease["utc"]} RESERVED until {lease["until"]}' and fields[2:] == ["Spark B", RUN],
            "wrong original reservation row")
    start, until = [datetime.fromisoformat(lease[k]) for k in ("utc", "until")]
    require(all(t.utcoffset() is not None for t in (start, until)) and start < until, "invalid times")
    if at is not None:
        require(start <= at < until, "outside the protected window")
    number, previous = lease["number"], lease["previous_release_number"]
    require(type(number) is int and type(previous) is int and number > previous >= 2719 and
            digest(lease["previous_release_sha256"]), "missing fresh predecessor readback")
    if previous == 2719:
        require(lease["previous_release_sha256"] == "f6c94d20427031b9e947fb6ac2d86fca8eaf77bec8c495c63d3b69a5c41e329a",
                "incorrect historical #2719 predecessor digest")
    actual_uuid = str(UUID(lease["gpu_uuid"].lower().removeprefix("gpu-")))
    request_uuid = str(UUID(expected_uuid.lower().removeprefix("gpu-")))
    require(lease["owner"] == "Hopper" and lease["node"] == SITE and lease["ticket"] == RUN and
            actual_uuid == request_uuid and text_sha(actual_uuid) == GPU and lease["physical_directory"] == str(JOB),
            "different launcher, host, device, ticket or physical root")
    require(digest(row_sha) and text_sha(row) == lease["row_sha256"] == row_sha and
            lease["input_book_sha256"] == book_sha and lease["package_sha256"] == zip_sha and
            lease["manifest_sha256"] == KIT, "lease missing current row, registration or package binding")
    return {"number": number, "row_sha256": row_sha, "lease_sha256": hashlib.sha256(raw).hexdigest(),
            "utc": lease["utc"], "until": lease["until"], "previous_release_number": previous,
            "previous_release_sha256": lease["previous_release_sha256"]}


def active(a):
    require(socket.gethostname().split(".", 1)[0].lower() == SITE and a.job == JOB and
            a.job.resolve(strict=True) == JOB, "wrong physical host or new work directory")
    path = a.job / "lease.json"
    require(not path.is_symlink(), "symlink in lease")
    witnessed = checked_lease(path, a.row_sha256, a.book_sha256, a.package_sha256,
                              a.expected_uuid, datetime.now(timezone.utc))
    require(witnessed["lease_sha256"] == a.lease_sha256, "lease differs from owner's external SHA")
    return witnessed


def admission(a, envelope):
    import torch
    require(torch.cuda.is_available() and torch.cuda.device_count() == 1, "expected one GB10")
    prop = torch.cuda.get_device_properties(0)
    board = text_sha(str(UUID(str(prop.uuid).lower().removeprefix("gpu-"))))
    require(board == GPU and "gb10" in prop.name.lower() and (prop.major, prop.minor) == (12, 1), "wrong actual GPU")
    free, total = torch.cuda.mem_get_info(0)
    kib = {}
    for line in Path("/proc/meminfo").read_text().splitlines():
        name, _, value = line.partition(":")
        if name in ("MemFree", "MemAvailable", "Cached"):
            quantity, unit = value.split()
            require(unit == "kB", "host memory units")
            kib[name] = int(quantity)
    require(len(kib) == 3, "missing host memory observations")
    path = a.out / "admission-memory.json"
    save(path, {**envelope, "gpu_uuid_sha256": board, "cuda_free_bytes": free, "cuda_total_bytes": total,
                "floor_bytes": a.reserve_mib*1024**2, "host_kib": kib,
                "utc": datetime.now(timezone.utc).isoformat(), "pid": os.getpid()})
    require(total >= free >= a.reserve_mib*1024**2,
            f"CUDA free={free}, total={total}, required={a.reserve_mib*1024**2} before stage")
    return sha(path)


def stage_rows(path, book, stage):
    expected = {r["id"]: tuple(r[k] for k in IDENTITY) for r in book["rows"] if (r["mode"] == "free") == (stage == "free")}
    seen = set()
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            ident = row["id"]
            require(ident not in seen and ident in expected and tuple(row[k] for k in IDENTITY) == expected[ident],
                    "duplicate or unregistered physical row")
            seen.add(ident)
    require(seen == set(expected) and len(seen) == STAGE_COUNTS[stage], "incomplete stage output")
    return sha(path)


def evidence(directory):
    excluded = {"complete.json", "artifacts.json"}
    return {name: {"bytes": path.stat().st_size, "sha256": sha(path)}
            for name, path in file_set(directory).items() if name not in excluded}


def verify_choice_vocabulary(directory, index, row):
    import numpy as np
    filename = f"vocab-{index:03d}.bin"
    path = directory / filename
    require(row["vocab_file"] == filename and list(row["vocab_shape"]) == [1, 262144] and
            row["candidate_ids"] == [236776, 236799] and not path.is_symlink(), "wrong native vocabulary binding")
    dtype = row["vocab_dtype"]
    raw_type = {"torch.float32": "<f4", "torch.float16": "<f2", "torch.bfloat16": "<u2"}[dtype]
    raw = path.read_bytes()
    require(len(raw) == 262144 * np.dtype(raw_type).itemsize and
            hashlib.sha256(raw).hexdigest() == row["vocab_sha256"], "missing or changed full-vocabulary bytes")
    values = np.frombuffer(raw, dtype=raw_type)
    if dtype == "torch.bfloat16":
        values = (values.astype("<u4") << 16).view("<f4")
    ab = values[row["candidate_ids"]]
    require(not np.isnan(values).any() and not np.isposinf(values).any() and np.isfinite(ab).all() and
            ab.tolist() == row["scores_ab"] and int(values.argmax()) == row["emitted_ids"][0],
            "returned vocabulary disagrees with sampled token or scored A/B entries")


def verify_native_evidence(directory, measured, envelope, book):
    stage = envelope["stage"]
    require(directory.is_dir() and not directory.is_symlink(), "expected physical stage directory")
    required = ("started.json", "admission-memory.json", "rows.jsonl", "requests.jsonl")
    require(all((directory / name).is_file() and not (directory / name).is_symlink() for name in required),
            "missing or indirect native stage evidence")
    started = json.loads((directory / "started.json").read_bytes())
    mem = read_verified(directory / "admission-memory.json", measured["admission_memory_sha256"])
    require(all(started[k] == v == mem[k] for k, v in envelope.items()) and
            type(mem["pid"]) is int and mem["pid"] > 0 and mem["pid"] == started["pid"] == measured["stage_pid"],
            "wrong actual stage process")
    earlier, later = (datetime.fromisoformat(doc["utc"]) for doc in (started, mem))
    start, end = (datetime.fromisoformat(envelope["reservation"][k]) for k in ("utc", "until"))
    kib = mem["host_kib"]
    require(start <= earlier <= later < end and set(kib) == {"MemFree", "MemAvailable", "Cached"} and
            all(type(v) is int and v >= 0 for v in kib.values()) and
            all(type(mem[k]) is int for k in ("cuda_total_bytes", "cuda_free_bytes", "floor_bytes")) and
            mem["gpu_uuid_sha256"] == GPU and mem["cuda_total_bytes"] >= mem["cuda_free_bytes"] >=
            mem["floor_bytes"] == FLOOR_MIB * 1024**2, "wrong timestamp, host or CUDA memory admission")
    worker_pid = measured["worker_pid"]
    require(type(worker_pid) is int and worker_pid > 0 and
            measured["runtime_identity"]["worker"]["process_id"] == worker_pid, "missing actual native worker PID")
    require(measured["actual_device"]["uuid_sha256"] == GPU and measured["actual_device"]["sm"] == [12, 1] and
            measured["runtime_identity"]["revision"] == MODEL_REVISION and measured["actual_updates"] == 0 and
            measured["row_count"] == measured["physical_requests"] == STAGE_COUNTS[stage],
            "wrong measured model, microarchitecture, requests or updates")
    reqpath, rowpath = directory / "requests.jsonl", directory / "rows.jsonl"
    require(sha(reqpath) == measured["requests_sha256"] and stage_rows(rowpath, book, stage) == measured["rows_sha256"],
            "changed native request or output rows")
    limit = 32 if stage == "free" else 1
    stops = measured["stop_token_ids"]
    require(isinstance(stops, list) and {1, 106}.issubset(stops) and
            all(type(t) is int and 0 <= t < 262144 for t in stops), "missing native termination contract")
    total, uids = 0, set()
    expected = (r for r in book["rows"] if (r["mode"] == "free") == (stage == "free"))
    with reqpath.open(encoding="utf-8") as reqs, rowpath.open(encoding="utf-8") as outputs:
        for index, (reqline, line, spec) in enumerate(zip(reqs, outputs, expected, strict=True)):
            req, row = json.loads(reqline), json.loads(line)
            nonce = row["nonce"]
            uid = f"{RUN}-{stage}-{index:03d}-{nonce}"
            require(req == {"index": index, "id": spec["id"], "external_uid": uid, "nonce": nonce, "max_tokens": limit}
                    and row["id"] == spec["id"] and row["external_uid"] == uid and
                    re.fullmatch(r"[0-9a-f]{32}", nonce) and nonce not in uids and
                    re.fullmatch(re.escape(uid) + r"(?:-[0-9a-f]{8})?", row["physical_uid"]),
                    "incorrect physical request or order")
            uids.add(nonce)
            tokens = row["emitted_ids"]
            require(isinstance(tokens, list) and 1 <= len(tokens) <= limit and
                    all(type(n) is int and 0 <= n < 262144 for n in tokens) and
                    row["greedy_ids"] == tokens and isinstance(row["text"], str) and
                    row["expanded_ids"] == spec["expanded_ids"] and row["last_position"] == spec["last_position"] and
                    row["last_token"] == spec["last_token"], "incomplete actual emission, input or read position")
            reason, stop_id, stop_reason = row["finish_reason"], row["stop_token_id"], row["stop_reason"]
            require(row["step_input_ids"] == [spec["last_token"], *tokens[:-1]] and
                    row["step_positions"] == list(range(spec["last_position"], spec["last_position"] + len(tokens))),
                    "returned decode steps do not follow actual prefill and generated IDs")
            require(not set(tokens[:-1]).intersection(stops) and
                    ((reason == "stop" and stop_id == tokens[-1] and stop_id in stops and
                      (stop_reason is None or stop_reason == stop_id)) or
                     (reason == "length" and tokens[-1] not in stops and len(tokens) == limit and stop_reason is None and stop_id is None)),
                    "unbound stop reason or tokens after stop")
            if stage == "choice":
                verify_choice_vocabulary(directory, index, row)
            total += len(tokens)
    if stage == "choice":
        require(len(list(directory.glob("vocab-*.bin"))) == STAGE_COUNTS[stage], "different vocabulary count")
    require(measured["generated_tokens"] == total and measured["max_new_tokens"] == limit,
            "different generated-token count or limit")


def parent_return(a, book, common):
    free = a.job / "free"
    prior = read_verified(free / "complete.json", a.free_sha256)
    require(all(prior[k] == v for k, v in common.items()) and prior["stage"] == "free" and
            prior["status"] == "COMPLETE" and prior["updates"] == 0 and prior["row_count"] == 16 and
            prior["parents"] == {} and prior["rows_sha256"] == stage_rows(free / "rows.jsonl", book, "free"),
            "free-stage external receipt belongs to a different run or did not complete")
    require(read_verified(free / "artifacts.json", prior["artifacts_sha256"]) == evidence(free),
            "free-stage returned bytes have changed")
    verify_native_evidence(free, prior, {**common, "stage": "free", "parents": {}}, book)
    return {"free": a.free_sha256}


def options():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("register", *STAGE_COUNTS))
    for name in ("archive", "kit"):
        p.add_argument("--" + name, type=Path, required=True)
    for name in ("package", "issue", "book"):
        p.add_argument("--" + name + "-sha256", required=True)
    p.add_argument("--out", type=Path)
    p.add_argument("--job", type=Path)
    p.add_argument("--row-sha256")
    p.add_argument("--lease-sha256")
    p.add_argument("--expected-uuid")
    p.add_argument("--free-sha256")
    p.add_argument("--model", type=Path, default=Path("/models/gemma"))
    return p.parse_args()


def main():
    a = options()
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", VLLM_USE_V2_MODEL_RUNNER="0")
    book = verify_bundle(a)
    if a.stage == "register":
        require(a.out is not None, "choose a new CPU registration directory")
        a.out.mkdir(parents=True, exist_ok=False)
        save(a.out / "run-book.json", book)
        return
    require(a.out is None and a.job is not None and a.expected_uuid and digest(a.row_sha256) and digest(a.lease_sha256),
            "incomplete owner assignment")
    a.run, a.tag, a.device_class, a.reserve_mib = RUN, RUN, "gb10", FLOOR_MIB
    a.data, a.assets, a.source_kit = BASE / "data", BASE / "tokenizer", a.kit
    a.expert_cache_mib, a.cpu_fixture, a.panel = 512, False, "all"
    reservation = active(a)
    common = {"ticket": RUN, "reservation": reservation, "book_sha256": a.book_sha256,
              "package_sha256": a.package_sha256, "issue_sha256": a.issue_sha256}
    parents = parent_return(a, book, common) if a.stage == "choice" else {}
    envelope = {**common, "stage": a.stage, "parents": parents}
    a.out = a.job / a.stage
    a.out.mkdir(exist_ok=False)
    save(a.out / "started.json", {**envelope, "pid": os.getpid(), "utc": datetime.now(timezone.utc).isoformat()})
    try:
        memory_sha = admission(a, envelope)
        from content_native import run_stage
        measured = run_stage(a, book, a.stage)
        measured["admission_memory_sha256"] = memory_sha
        require(measured["stage_pid"] == os.getpid(), "producer reported a different stage process")
        verify_native_evidence(a.out, measured, envelope, book)
        require(active(a) == reservation, "reservation changed or expired during stage")
        artifacts = a.out / "artifacts.json"
        save(artifacts, evidence(a.out))
        save(a.out / "complete.json", {**measured, **envelope, "status": "COMPLETE", "updates": 0,
             "admission_memory_sha256": memory_sha, "artifacts_sha256": sha(artifacts)})
    except BaseException as error:
        save(a.out / "incomplete.json", {**envelope, "error": repr(error)})
        raise


if __name__ == "__main__":
    main()
