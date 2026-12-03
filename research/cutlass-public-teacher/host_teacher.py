"""Teacher-specific parts of the assembled single-node host_common module."""


def issue_only():
    p = pins()
    issue, raw = verified(STAGED/"operator/ISSUE.json",p["ISSUE"])
    require(regular(STAGED/"ISSUE.json").read_bytes() == raw and
            (issue["ticket"],issue["node"],issue["image"],issue["gpu_uuid_sha256"]) == (TAG,NODE,IMAGE,GPU_SHA)
            and issue["launcher"] == issue["ledger_writer"] == OWNER and issue["launcher_thread"] == OWNER_THREAD
            and issue["reservation_text"] == BODY and issue["window_minutes"] == 30 and issue["max_requests"] == 10
            and issue["weight_updates"] == 0 and issue["reserve_mib"] == 12288 and issue["minimum_start_seconds"] == 360
            and issue["return_reserve_seconds"] == 90 and issue["model"]["path"] == str(MODEL)
            and issue["science_device_sha256"] == PAIR and issue["input_book_sha256"] == INPUT
            and issue["minimum_previous_release_number"] == PREVIOUS_RELEASE
            and issue["minimum_previous_release_sha256"] == PREVIOUS_ROW, "teacher issue binding")
    return issue,raw,p


def expert_receipts(lease, q, issue):
    raw = q["raw_preflight"]
    require(q["owner"] == OWNER and q["owner_thread"] == OWNER_THREAD and q["cpu_runtime"] == "runc"
            and q["cpu_network"] == "none" and q["cpu_device_requests"] == [] and q["cpu_oom"] is False
            and q["cpu_wait_completed"] is True and raw["cuda_initialized"] is False and raw["ticket"] == TAG
            and raw["panel"] == INPUT and raw["rows"] == 10 and raw["backend"] == "cutlass"
            and raw["extension"] == "teacher_worker.TeacherWorker", "wrong target CPU preflight")


def expert_boot_id(path=Path("/proc/sys/kernel/random/boot_id")):
    return str(ParseUUID(path.read_text().strip()))


def verify_journal(out,issue,plan):
    def rows(name):
        p = out/name
        return [json.loads(x) for x in regular(p).read_bytes().splitlines()] if p.exists() else []
    intents, calls, raw = (rows(n+".jsonl") for n in ("intents","calls","raw"))
    outputs = rows("outputs.jsonl")
    require(len(raw) <= len(outputs) <= len(calls) <= len(intents) <= 10 and
            len({i["uid"] for i in intents}) == len({i["nonce"] for i in intents}) == len(intents), "request count")
    pin = pins()
    model = doc(regular(out/"worker.json")) if raw else None
    for i,(r,intent) in enumerate(zip(plan,intents)):
        require(intent["index"] == i and (intent["id"],intent["display"]) == (r["id"],r["display"])
                and re.fullmatch("[a-f0-9]{32}",intent["nonce"]) and
                intent["uid"] == f"{TAG}-{pin['ROW']}-{i}-{intent['nonce']}", "request identity")
        if i < len(calls):
            require(all(calls[i][k] == v for k,v in intent.items()), "different generate call")
        if i < len(outputs):
            require(all(outputs[i][k] == v for k,v in intent.items()), "unmatched native terminal")
        if i < len(raw):
            x = raw[i]
            require((x["index"],x["id"],x["display"]) == (i,r["id"],r["display"]), "return order")
            require(all(x["result"][k] == outputs[i][k] for k in ("token_ids","text","finish_reason","stop_reason")),
                    "terminal output differs from native stream")
            check_result(r,intent,x["result"],model)
    events = rows("generate-events.jsonl")
    count = [e["uid"] for e in events if e["event"] == "call"]
    closed = bool(events) and events[-1]["event"] == "close"
    if events:
        expect = ["open", *(["call"]*len(count)), *(["close"] if closed else [])]
        require([e["event"] for e in events] == expect and count == [x["uid"] for x in intents[:len(count)]]
                and len(calls) <= len(count) <= len(intents) and (not closed or events[-1]["calls"] == len(count)),
                "actual AsyncLLM.generate journal")
    require(not calls or events, "missing generate observation")
    status = out/"wave-status.json"
    complete = closed and len(count) == len(raw) == 10 and status.exists() and doc(regular(status)) == dict(ticket=TAG,completed=10,updates=0,lease=pin["LEASE"])
    return dict(requests=len(intents), calls_observed=len(calls), returned=len(raw),
                unresolved=[r["uid"] for r in intents[len(raw):]], engineering_complete=complete,
                outcome="complete" if complete else "partial")


def expert_host_return(job,terminal,summary):
    worker_file = job/"wave/worker.json"
    if not worker_file.exists():
        require(not summary["returned"], "missing physical worker")
        return {"attached":False}
    worker = doc(regular(worker_file))
    proc = worker["process"]
    inventory = doc(regular(job/"stages/wave/pid-inventory.json"))
    matched = [p for p in inventory if p["namespace_pid"] == proc["pid"] and
               p["birth_ticks"] == proc["birth_ticks"] and p["namespace_boot_id"] == proc["boot_id"]]
    require(len(matched) == 1 and worker["source"] == SOURCE and worker["classes"] == [CLASS]*30 and
            worker["backends"] == [BACKEND]*30, "model worker not observed in owned container")
    return {"attached":True,"worker":matched[0],"verified_requests":summary["returned"]}
