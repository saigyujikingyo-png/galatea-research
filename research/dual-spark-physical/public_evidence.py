"""Read the station's original unscored public events before accepting its completed stage."""
from collections import Counter
import json

from duplex_contract import BOOK, REGISTRATION, TAG, child, digest, fields, file_sha, hexd, need, parse, raw, read_pin

IDENTITY = ("ticket", "role", "node", "session", "issue_sha256", "package_sha256", "row_sha256", "lease_sha256")


def registration_fields(issue):
    fields(issue, ticket=TAG, registration_sha256=REGISTRATION, public_allocation_sha256=BOOK)
    return {"registration_sha256": REGISTRATION, "allocation_sha256": BOOK,
            "contexts": ["06013a351db3a0e4fa67"], "bound_inputs_sha256":
                "89ceb56040ef71257a2b7e260935cbf00eceff8c2d66768e3e3854ae494daa93",
            "requests_A": 48, "captures_B": [13, 12]}


def worker_id(actual, requested):
    need(isinstance(actual, str) and (actual == requested or
         (actual.startswith(requested + "-") and len(actual) > len(requested) + 1)), "different worker request ID")


def count_originals(records, role, plan):
    phases = sorted(plan["donor_schedule"].items(), key=lambda item: item[1]["ordinal"])
    donors = [(session, op) for session, phase in phases for op in phase["ops"] if op["action"] == "capture"]
    requested = [(session, op["uid"]) for session, op in donors] if role == "B" else [
        (session, row["uid"]) for session, phase in phases for row in plan["rows"]
        if row["context"] == phase["context"] and (row["arm"] == "clean") == phase["clean"]]
    intents = [r for r in records if r["kind"] == "intent"]
    need([(r["session"], r["uid"]) for r in intents] == requested, "physical intent order differs from allocation")
    openings = [r for r in records if r["kind"] == "session_open"]
    need([(r["session"], r["context"], r["clean"]) for r in openings] ==
         [(session, phase["context"], phase["clean"]) for session, phase in phases], "different scene history")
    need([r["session"] for r in records if r["kind"] == "session_closed"] == [s for s, _ in phases],
         "unsettled worker scope")
    need([r["context"] for r in records if r["kind"] == "scene_complete"] == plan["contexts"]
         and records[-1]["kind"] == "phase_complete", "incomplete public stage")
    fields(records[-1], ticket=plan["ticket"])
    mounts = [r for r in records if r["kind"] == ("mounted" if role == "A" else "captured")]
    need(len(mounts) == len(donors), "short capture or mount return")
    for row, (session, op) in zip(mounts, donors, strict=True):
        card = row["card"]
        fields(row, session=session)
        fields(card, uid=op["uid"])
        worker_id(card["worker_uid"], op["uid"])
        binding = card["binding"]
        fields(binding, ref=op["ref"], donor_nonce=op["nonce"], layout="event30")
        hexd(card["sha256"])
        hexd(card["ids_sha256"])
        need(card["bytes"] > 0 and 0 <= binding["start"] < binding["end"], "empty mounted event")
        if role == "B":
            result = row["result"]
            fields(result, uid=op["uid"], nonce=op["nonce"], worker_uid=card["worker_uid"], sha256=card["sha256"])
            fields(result["event30_header"], binding=binding)
            fields(result["text_registration"], source_ids_sha256=card["ids_sha256"], ref=op["ref"],
                   source_range=[binding["start"], binding["end"]])
        else:
            fields(row["ready"], layout="event30", ref=op["ref"], start=binding["start"], end=binding["end"],
                   payload_sha256=card["sha256"], payload_bytes=card["bytes"])
    observed_history = []
    mount_kind = "mounted" if role == "A" else "captured"
    withdraw_kind = "withdrawal_after" if role == "A" else "donor_withdrawn"
    for row in records:
        if row["kind"] == mount_kind:
            observed_history.append((row["session"], "capture", row["card"]["uid"]))
        elif row["kind"] == withdraw_kind:
            observed_history.append((row["session"], "withdraw_source", None))
    expected_history = [(session, op["action"], op.get("uid")) for session, phase in phases for op in phase["ops"]]
    need(observed_history == expected_history, "missing or misplaced withdrawal or notice capture")
    notice = next(row for row in records if row["kind"] == withdraw_kind)
    withdrawal = next(op for _, phase in phases for op in phase["ops"] if op["action"] == "withdraw_source")
    if role == "B":
        fields(notice, action=withdrawal)
    else:
        fields(notice["indexed"], withdraw_uid=notice["uid"], index=[], resident=False)
    cards_digest = digest(raw([(r["session"], r["card"]) for r in mounts]))
    actual = [r for r in records if r["kind"] == "emitted"]
    need(len(actual) == (len(plan["rows"]) if role == "A" else 0), "wrong number of decoder returns")
    if role == "A":
        for item, intent, allocated in zip(actual, intents, plan["rows"], strict=True):
            fields(item, session=intent["session"])
            fields(intent["row"], **allocated)
            fields(item["row"], **allocated, emitted=item["result"]["emitted"], status="returned")
            result = item["result"]
            fields(result, uid=allocated["uid"], prompt_token_ids=intent["prompt_token_ids"])
            worker_id(result["worker_uid"], allocated["uid"])
            need(0 < len(result["token_ids"]) <= plan["generation"]["max_tokens"] and
                 result["started_ns"] <= result["finished_ns"], "invalid decoder return")
        need([r["trace"]["context"] for r in records if r["kind"] == "trace"] == plan["contexts"],
             "missing independent clean-replay trace")
    arms = Counter((r["row"]["lane"], r["row"]["arm"]) for r in actual)
    return {"intent_count": len(intents), "return_count": len(actual) if role == "A" else len(mounts),
            "event_count": len(mounts), "cards_sha256": cards_digest, "withdraw_uid": notice["uid"],
            "arms": {lane + "/" + arm: count for (lane, arm), count in sorted(arms.items())}}


def segment_proof(role, rows):
    """Compare source manifests to independently hashed target CUDA readbacks at the pair barrier."""
    receipts = []
    for row in rows:
        card = row["card"]
        binding = card["binding"]
        n = binding["end"] - binding["start"]
        if role == "B":
            result = row["result"]
            header = result["event30_header"]
            fields(header, version=1, binding=binding)
            blob = json.dumps(header, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("ascii")
            fields(result, header_sha256=digest(blob))
            segments = header["segments"]
        else:
            ready = row["ready"]
            fields(ready, cuda_event_complete=True)
            need(ready["cuda_event"] > 0 and ready["worker_pid"] > 0 and ready["device"].startswith("cuda:") and
                 ready["completed_utc_ns"] > 0 and 0 < ready["completed_monotonic_ns"] <= ready["verified_monotonic_ns"],
                 "missing completed receiver CUDA fence")
            segments = ready["segments"]
        need(len(segments) == 60, "requires 30 K/V layer pairs")
        offset = 0
        projected = []
        for i, seg in enumerate(segments):
            depth = 1 + i//2
            field = ("K","V")[i%2]
            heads, width = (2,512) if depth % 6 == 0 else (8,256)
            size = n * heads * width * 2
            fields(seg, layer=depth, field=field)
            if role == "B":
                fields(seg, nbytes=size, dtype="bf16-le", offset=offset, shape=[n, heads, width])
            else:
                fields(seg, bytes=size)
            offset += size
            projected.append([depth, field, size, hexd(seg["sha256"])])
        if role == "B":
            fields(card, bytes=4+len(blob)+offset)
        receipts.append([row["session"], card["uid"], projected])
    need(len(receipts) == 25, "wrong number of physical 30-layer reads")
    return digest(raw(receipts))


def summarize_role(job, role, issue, identity):
    ident = {key: identity[key] for key in IDENTITY}
    registration = registration_fields(issue)
    plan = parse(read_pin(child(job, "public-allocation.json"), BOOK))
    fields(plan, ticket=TAG, contexts=registration["contexts"])
    directory = child(job, TAG + "/" + role)
    read_pin(child(directory, "allocation.json"), BOOK)
    journal = child(directory, "original.jsonl")
    raw_pin = file_sha(journal)
    data = read_pin(journal, raw_pin)
    need(data.endswith(b"\n"), "partial final original")
    records = [parse(line) for line in data.splitlines()]
    need(records and records[0]["kind"] == "admitted" and sum(r["kind"] == "admitted" for r in records) == 1,
         "missing original admission")
    for record in records:
        fields(record, role=role, origin="target", clock_id=records[0]["clock_id"])
    local = records[0]
    fields(local, allocation_sha256=BOOK, booking_session=ident["session"])
    fields(local["transport"], backend=1, registered_path=1)
    need(local["transport"]["qp_number"] > 0, "no physical QP")
    engine = child(job, "public-engine.json")
    engine_pin = file_sha(engine)
    fields(local["physical_identity"], **ident, engine_file_sha256=engine_pin)
    cold = child(job, "public-cold-once.json")
    cold_pin = file_sha(cold)
    start = parse(read_pin(cold, cold_pin))
    fields(start, **ident, allocation_sha256=BOOK)
    fields(start["options"], model="/models/gemma", tokenizer="/models/gemma", tensor_parallel_size=1,
           worker_extension_cls="public_runner.worker.PublicWorker", dtype="bfloat16", kv_cache_dtype="bfloat16",
           enforce_eager=True, enable_prefix_caching=False, max_num_seqs=1, max_model_len=1024,
           max_num_batched_tokens=1024)
    model = parse(read_pin(engine, engine_pin))
    fields(model, **ident, versions=start["versions"])
    fields(model["model"], model_class="Gemma4ForConditionalGeneration", global_sites=[6,12,18,24,30])
    fields(local["model_identity"], **model["model"]["model_identity"])
    fields(local["model_identity"], files=issue["model"]["files"], revision=issue["model"]["revision"])
    fields(local["peer_admission"], ticket=TAG, origin="target", checkpoint=local["model_identity"]["files_sha256"])
    link = parse(child(job, "stages/" + issue["stages"][0]["id"] + "/registered-link.json").read_bytes())
    fields(link, **ident)
    fields(link["native"], qp_number=local["transport"]["qp_number"], backend=1, registered_path=1)
    mounts = [r for r in records if r["kind"] == ("mounted" if role == "A" else "captured")]
    return {**count_originals(records, role, plan), "original_sha256": raw_pin, "original_bytes": len(data),
            "engine_sha256": engine_pin, "cold_start_sha256": cold_pin, "allocation_sha256": BOOK, "scope": "physical",
            "segments_sha256": segment_proof(role, mounts)}


def verify_stage(job, role, issue, request, report):
    computed = summarize_role(job, role, issue, request)
    fields(report, **computed)
    return {"kind":"public_context", **computed}


def verify_barrier(a, b, issue, *, scope="physical"):
    need(scope in ("physical", "synthetic"), "invalid public evidence scope")
    registered = registration_fields(issue)
    for data in (a, b):
        fields(data, event_count=sum(registered["captures_B"]), allocation_sha256=BOOK, scope=scope)
        hexd(data["original_sha256"])
        hexd(data["engine_sha256"])
        hexd(data["cold_start_sha256"])
        need(data["original_bytes"] > 0, "empty original journal")
    fields(a, intent_count=48, return_count=48, arms={"A2/teacher":10, "A2/bridge":10, "A2/off":10,
                                                     "A3/after":8, "A3/clean":8, "A3/withdrawn":2})
    fields(b, intent_count=25, return_count=25, arms={}, cards_sha256=hexd(a["cards_sha256"]),
           withdraw_uid=a["withdraw_uid"])
    if scope == "physical":
        fields(b, segments_sha256=hexd(a["segments_sha256"]))


def journal_path(role):
    need(role in ("A", "B"), "unknown public role")
    return f"{TAG}/{role}/original.jsonl"


def journal_progress(data, role, origin, plan):
    """Account for the complete lines of a possibly torn original. Never initiate a request."""
    if role == "A":
        planned = [r["uid"] for r in plan["rows"]]
    else:
        phases = sorted(plan["donor_schedule"].values(), key=lambda p:p["ordinal"])
        planned = [op["uid"] for phase in phases for op in phase["ops"] if op["action"] == "capture"]
    claims, returned = [], []
    lines = data.split(b"\n")
    for line in lines[:-1]:
        r = parse(line)
        fields(r, role=role, origin=origin)
        if r["kind"] == "intent":
            uid = r["uid"]
            need(len(claims) < len(planned) and uid == planned[len(claims)], "unallocated or repeated intent")
            claims.append(uid)
        elif r["kind"] == ("emitted" if role == "A" else "captured"):
            uid = r["row" if role == "A" else "card"]["uid"]
            need(len(returned) < len(claims) and uid == claims[len(returned)], "orphan or repeated return")
            returned.append(uid)
    return {"intent_count": len(claims), "returned": len(returned), "unknown": claims[len(returned):],
            "without_observed_intent": len(planned)-len(claims), "partial_tail_bytes": len(lines[-1])}


def original_readback(job, role, ident, index, *, origin="target"):
    """Cross-check a new local read after settlement with the immutable first-TAR member index."""
    fields(index, **ident)
    name = journal_path(role)
    journal = child(job, name)
    files = index["files"]
    if name not in files:
        need(not journal.exists(), "original journal appeared after first TAR")
        return {"role":role, "original":None, "progress":None}
    data = read_pin(journal, files[name]["sha256"])
    pin = {"bytes":len(data), "sha256":digest(data)}
    fields(files[name], **pin)
    plan = parse(read_pin(child(job, "public-allocation.json"), BOOK))
    fields(files["public-allocation.json"], sha256=BOOK)
    return {"role":role, "original":pin, "progress":journal_progress(data, role, origin, plan)}


def check_completed_original(readback, outer):
    role = outer["role"]
    fields(readback, role=role)
    fields(readback["original"], sha256=outer["data"]["original_sha256"], bytes=outer["data"]["original_bytes"])
    n = 48 if role == "A" else 25
    fields(readback["progress"], intent_count=n, returned=n, unknown=[], without_observed_intent=0, partial_tail_bytes=0)
