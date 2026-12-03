"""Verify each physical arm against its own first archive and subsequent release."""

from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import PurePosixPath
import re
from uuid import UUID

ASYNC_SOURCE = "3491dde64ef226b9f65e4341c944615cf6ebd23de3210293dc66767c4c18365c"
TAGS = {arm: f"native-kv-expert-{arm}-b-w01-r01" for arm in ("stock", "repair")}


def check(condition, message):
    if not condition:
        raise ValueError(message)


def digest(blob):
    return sha256(blob).hexdigest()


def members_of(tar, arm):
    paths = {}
    for member in tar:
        p = PurePosixPath(member.name)
        check(
            not p.is_absolute()
            and ".." not in p.parts
            and str(p) == member.name
            and member.isfile()
            and member.name not in paths,
            "ambiguous physical TAR member",
        )
        paths[member.name] = member
    manifest = json.loads(tar.extractfile(paths["raw-files.json"]).read())
    check(
        manifest["ticket"] == TAGS[arm]
        and set(manifest["files"]) == set(paths) - {"raw-files.json"},
        "wrong ticket or missing physical archive member",
    )
    for name, expected in manifest["files"].items():
        with tar.extractfile(paths[name]) as f:
            h = sha256()
            for chunk in iter(lambda: f.read(1024 * 1024), b""):
                h.update(chunk)
        check(
            expected == {"bytes": paths[name].size, "sha256": h.hexdigest()},
            "physical member bytes differ",
        )
    return paths


LEDGER_TIME = re.compile(
    r"([0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2})"
    r"(?:\.([0-9]{1,9}))?(Z|[+-](?:[01][0-9]|2[0-3]):[0-5][0-9])"
)


def utc_instant(value):
    """Compare signed ledger times exactly, including sub-microsecond Windows ticks."""
    match = LEDGER_TIME.fullmatch(value) if isinstance(value, str) else None
    check(match is not None, "invalid UTC timestamp")
    second, fraction, zone = match.groups()
    micros, nanos = divmod(int((fraction or "").ljust(9, "0")), 1000)
    timestamp = datetime.fromisoformat(second + zone).replace(microsecond=micros)
    return timestamp.astimezone(timezone.utc), nanos


def utc_time(value):
    return utc_instant(value)[0]


def check_writer_text(body, writer):
    check(writer in ("Claude", "Codex"), "unknown Windows ledger writer")
    if writer == "Claude":
        return
    check(re.search(r"(?<![A-Za-z0-9_])Codex(?![A-Za-z0-9_])", body), "missing exact Codex in Windows row body")
    # Some historical release bodies have no writer clause. Where a clause is present it must agree.
    declared = re.findall(r"\bledger\s+writer(?:\s*[:=：]\s*|\s+)([A-Za-z0-9_-]+)", body, flags=re.I)
    check(all(name == writer for name in declared), "conflicting ledger writer in Windows row body")


def verify_release(lease, lease_sha, container, evidence, archive_sha, *, release_writer="Claude"):
    if evidence is None:
        return None
    clearance, release, expected = evidence
    raw, clear_bytes = release.read_bytes(), clearance.read_bytes()
    check(digest(raw) == expected, "release receipt SHA differs")
    row, clear = json.loads(raw), json.loads(clear_bytes)
    check(
        row["clearance_sha256"] == digest(clear_bytes)
        and clear["physically_clear"] is True
        and clear["running_containers"] == []
        and clear["compute"] == []
        and clear["supervisor_alive_same_birth"] is False
        and clear["worker_alive_same_birth"] is False
        and clear["row_sha256"] == lease["row_sha256"]
        and clear["ticket"] == lease["ticket"]
        and clear["lease_sha256"] == lease_sha
        and clear["node"] == lease["node"],
        "release is detached from original physical clearance",
    )
    # The Windows receipt pins this exact Spark file. Each clock keeps its own reading.
    spark_time, spark_nanos = utc_instant(clear["utc"])
    for key in ("owner", "owner_thread", "gpu_uuid"):
        if key in lease:
            check(clear.get(key) == lease[key], "clearance identity differs from the lease")
    owned = clear.get("owned_stages")
    check(isinstance(owned, dict), "clearance missing its owned stage inventory")
    wave = owned.get("wave")
    check(wave is None or isinstance(wave, dict), "invalid cleared stage inventory")
    clear_cid = wave.get("cid") if wave is not None else None
    check(clear_cid == container, "clearance concerns a different container")
    check(wave is None or wave.get("running", False) is False, "cleared wave container still running")
    check(
        row["node"] == lease["node"]
        and row["reserved_number"] == lease["number"]
        and row["reserved_row_sha256"] == lease["row_sha256"]
        and row.get("previous_number", lease["number"]) == lease["number"]
        and row.get("previous_row_sha256", lease["row_sha256"]) == lease["row_sha256"]
        and row["raw_archive_sha256"] == archive_sha,
        "release does not name this reservation and first raw TAR",
    )
    parts = row["row"].split(" | ")
    check(
        len(parts) == 4
        and len(row["row"].splitlines()) == 1
        and parts[0] == row["utc"] + " RELEASED"
        and parts[2:] == ["Spark B", lease["ticket"]],
        "invalid independent Windows release: row text or wrong device",
    )
    check(row["ticket"] == lease["ticket"] and row["state"] == "RELEASED",
          "invalid independent Windows release: wrong ticket or state")
    check(row["ledger_writer"] == release_writer, "invalid independent Windows release: wrong ledger writer")
    check_writer_text(parts[1], release_writer)
    check(row["row_sha256"] == digest(row["row"].encode()), "invalid independent Windows release: row SHA")
    check(type(row["number"]) is int and type(row["reserved_number"]) is int
          and row["number"] > lease["number"], "invalid independent Windows release: physical line order")
    windows_time, windows_nanos = utc_instant(row["utc"])
    check((windows_time, windows_nanos) >= utc_instant(lease["utc"]),
          "invalid independent Windows release: Windows UTC order")
    return {**{k: row[k] for k in ("number", "row_sha256", "clearance_sha256", "utc")},
            "release_sha256": expected, "spark_clearance_utc": clear["utc"],
            "spark_minus_windows_seconds": ((spark_time - windows_time).total_seconds()
                                            + (spark_nanos - windows_nanos) / 1e9)}


def process_in_container(proc, inventory, boot):
    check(
        type(proc["pid"]) is int
        and proc["pid"] > 0
        and str(UUID(proc["boot_id"])) == proc["boot_id"]
        and re.fullmatch(r"[1-9][0-9]*", str(proc["birth_ticks"])),
        "invalid process birth",
    )
    hits = [
        p
        for p in inventory
        if p["namespace_pid"] == proc["pid"]
        and str(p["birth_ticks"]) == str(proc["birth_ticks"])
        and p["host_boot_id"] == boot
        and p.get("namespace_boot_id") in (None, proc["boot_id"])
    ]
    check(
        len(hits) == 1 and type(hits[0]["host_pid"]) is int and hits[0]["host_pid"] > 0,
        "worker or executor not in the actual CID process inventory",
    )
    return [boot, hits[0]["host_pid"], str(hits[0]["birth_ticks"])]


def physical(
    read, paths, arm, intents, returns, model, complete, evidence, observer_sha, archive_sha,
    *, reservation_writer="Claude", release_writer="Claude",
):
    def obj(name):
        return json.loads(read(name))

    def lines(name):
        if name not in paths:
            return []
        b = read(name)
        check(not b or b.endswith(b"\n"), "unsettled trailing bytes in physical evidence")
        return [json.loads(l) for l in b.splitlines()]

    lease = obj("lease-pinned.json")
    lease_sha = digest(read("lease-pinned.json"))
    tag = TAGS[arm]
    fields = lease["row"].split(" | ")
    check(
        lease["ticket"] == tag
        and lease["node"] == "compute-3188.example.invalid"
        and lease["ledger_writer"] == reservation_writer
        and lease["row_sha256"] == digest(lease["row"].encode())
        and len(fields) == 4
        and len(lease["row"].splitlines()) == 1
        and fields[0] == f"{lease['utc']} RESERVED until {lease['until']}"
        and fields[2:] == ["Spark B", tag]
        and type(lease["number"]) is int
        and lease["number"] > 0,
        "invalid original Spark B reservation",
    )
    check_writer_text(fields[1], reservation_writer)
    owner = obj("worker-once.json")
    terminal = obj("business-terminal.json")
    check(
        owner["ticket"] == terminal["ticket"] == tag
        and owner["lease_sha256"] == lease_sha
        and owner["row_sha256"] == lease["row_sha256"],
        "host lifecycle belongs to another lease",
    )
    process_path = "stages/wave/process.json"
    cid = obj("stages/wave/cid.json")["cid"] if "stages/wave/cid.json" in paths else None
    if "stages/wave/cid.json" in paths:
        check(isinstance(cid, str) and re.fullmatch("[0-9a-f]{64}", cid), "invalid physical CID")
    release = verify_release(lease, lease_sha, cid, evidence, archive_sha, release_writer=release_writer)
    proof = {
        "arm": arm,
        "ticket": tag,
        "reservation_number": lease["number"],
        "row_sha256": lease["row_sha256"],
        "lease_sha256": lease_sha,
        "reserved_utc": lease["utc"],
        "released": release,
        "cid": cid,
        "worker_birth": None,
        "executor_birth": None,
        "generate_calls_observed": None,
        "generate_total": None,
        "cold_row_witnessed": False,
        "prior_stock_release": lease.get("expert_stock_release"),
    }
    calls = lines("expert-generates.jsonl")
    if cid is None and (calls or intents or returns or model is not None or process_path in paths):
        # A missing CID cannot authenticate process births. Preserve measured denominators.
        other_cids = [obj(name)["cid"] for name in (process_path, "stages/wave/terminal.json") if name in paths]
        check(all(isinstance(value, str) and re.fullmatch("[0-9a-f]{64}", value) for value in other_cids)
              and len(set(other_cids)) <= 1, "contradictory process and terminal CID aliases")
        proof["container_status"] = "unknown_missing_original_cid"
        proof["unbound_science_intents"] = len(intents)
        proof["unbound_science_returns"] = len(returns)
        return proof
    if not calls:
        check(
            not intents
            and not returns
            and model is None
            and not complete
            and "engine-identity.json" not in paths
            and not lines("expert-witness.jsonl"),
            "missing original user generate witness",
        )
        return proof
    check(process_path in paths and cid is not None, "missing registered container birth")
    process = obj(process_path)
    boot = process["host_boot_id"]
    check(str(UUID(boot)) == boot and process["cid"] == cid, "invalid actual container birth")
    inventory = obj("stages/wave/pid-inventory.json")
    header, *entries = calls
    check(
        header["ticket"] == tag
        and header["event"] == "armed"
        and header["source_sha256"] == ASYNC_SOURCE
        and header["method"] == "vllm.v1.engine.async_llm.AsyncLLM.generate",
        "wrong public generate hook",
    )
    executor = process_in_container(header, inventory, boot)
    check(
        executor == [boot, process["pid"], str(process["proc_birth_ticks"])],
        "generate observer outside container entry",
    )
    stages = lines("wave-timing.jsonl")
    inits = [x for x in stages if x["event"] == "engine_init_enter"]
    check(
        len(inits) == 1
        and inits[0]["public_generate_calls"] == 0
        and header["monotonic_ns"] <= inits[0]["monotonic_ns"],
        "public calls were not observed from before engine construction",
    )
    closed = bool(entries and entries[-1]["event"] == "closed")
    seen = entries[:-1] if closed else entries
    stamps = [x["monotonic_ns"] for x in calls]
    check(
        stamps == sorted(stamps)
        and all(
            x["event"] == "call" and x["index"] == i and x["phase"] == "evaluation"
            for i, x in enumerate(seen)
        ),
        "earlier or unregistered public generate",
    )
    check(
        len(returns) <= len(seen) <= len(intents)
        and [x["uid"] for x in seen] == [i["uid"] for i in intents[: len(seen)]],
        "public generate UIDs differ from actual science intents",
    )
    if closed:
        check(entries[-1]["calls"] == len(seen), "different observed public generate total")
        stopped = obj("stages/wave/terminal.json")
        check(
            stopped["ticket"] == tag
            and stopped["cid"] == cid
            and stopped["host_boot_id"] == boot
            and stopped["pid"] == process["pid"]
            and str(stopped["proc_birth_ticks"]) == str(process["proc_birth_ticks"])
            and stopped["container_wait_completed"] is True
            and stopped["container_wait_exit"] == stopped["exit"],
            "closed observer not joined to actual container exit",
        )
    proof.update(
        executor_birth=executor,
        generate_calls_observed=len(seen),
        generate_total=len(seen) if closed else None,
    )
    check(
        not complete or (closed and len(seen) == len(intents) == len(returns) == 8),
        "incomplete first-through-shutdown generate evidence",
    )
    if model is None:
        check(
            not intents
            and not seen
            and "engine-identity.json" not in paths
            and not lines("expert-witness.jsonl"),
            "request or attachment outside the registered wave",
        )
        return proof
    identity = obj("engine-identity.json")
    worker = model["worker_process"]
    check(
        model == identity["worker"]
        and model["observer_sha256"] == observer_sha
        and identity["worker_extension_sha256"] == observer_sha
        and identity["ticket_submissions_before_attach"] == worker["requests_before_attach"] == 0,
        "attached worker or source differs from first receipt",
    )
    from expert_repair import PROFILES, QUANT_METHOD

    option, _, extension, *_ = PROFILES[arm]
    check(
        identity["effective"]["worker_extension_cls"] == "expert_repair." + extension
        and identity["effective"]["moe_backend"] == option
        and worker["quant_methods"] == [QUANT_METHOD] * 30,
        "wrong loaded backend, quantization or worker",
    )
    proof["worker_birth"] = process_in_container(worker, inventory, boot)
    init_returns = [x for x in stages if x["event"] == "engine_init_return"]
    check(
        len(init_returns) == 1
        and init_returns[0]["public_generate_calls"] == 0
        and inits[0]["monotonic_ns"] <= init_returns[0]["monotonic_ns"] <= identity["monotonic_ns"],
        "invalid engine initialization timeline",
    )
    first = [t for t in stages if t["event"] == "expert_first_generate"]
    check(len(first) <= 1, "duplicate first user request")
    if seen:
        check(
            len(first) == 1
            and first[0]["prior_ticket_submissions"] == 0
            and first[0]["uid"] == intents[0]["uid"] == seen[0]["uid"]
            and first[0]["nonce"] == intents[0]["nonce"]
            and identity["monotonic_ns"] <= first[0]["monotonic_ns"] <= seen[0]["monotonic_ns"],
            "wrong first real user generate",
        )
        proof["cold_row_witnessed"] = True
    witnesses = lines("expert-witness.jsonl")
    check(len(returns) <= len(witnesses) <= len(seen), "wrong observed worker row count")
    for row, w in zip(returns, witnesses):
        check(
            (w["index"], w["uid"], w["worker_uid"], w["nonce"], w["sha256"])
            == (row["index"], row["uid"], row["worker_uid"], row["nonce"], row["sha256"]),
            "host hot-return UID/bytes mismatch",
        )
    return proof
