"""Join container evidence to Cedar's actual Docker PID and birth inventory."""
import json


def expert_public_calls(job):
    path = job / "expert-generates.jsonl"
    if not path.exists():
        return {"armed":False, "closed":False, "observed":None, "total":None, "calls":[]}
    lines = regular(path).read_bytes().splitlines(keepends=True)
    records = [json.loads(line) for line in lines if line.endswith(b"\n")]
    if not records:
        return {"armed":False, "closed":False, "observed":None, "total":None, "calls":[]}
    header, *events = records
    expert_check(header["event"] == "armed" and header["ticket"] == TAG and
                 header["source_sha256"] == EXPERT["image_files"]["v1/engine/async_llm.py"] and
                 header["method"] == "vllm.v1.engine.async_llm.AsyncLLM.generate" and
                 str(ExpertUUID(header["boot_id"])) == header["boot_id"] and type(header["pid"]) is int and header["pid"] > 0,
                 "invalid public generate registration")
    previous = header["monotonic_ns"]
    closed, calls = False, []
    for item in events:
        expert_check(not closed and item["monotonic_ns"] >= previous, "out-of-order public generate evidence")
        previous = item["monotonic_ns"]
        if item["event"] == "call":
            expert_check(item["index"] == len(calls) and isinstance(item["uid"], str) and item["uid"] and
                         item["phase"] in ("engine_initialization","evaluation","shutdown"), "wrong public call identity")
            calls.append(item)
        else:
            expert_check(item["event"] == "closed" and item["calls"] == len(calls), "wrong public call total")
            closed = True
    expert_check(not closed or lines[-1].endswith(b"\n"), "data after public logger closed")
    return {"armed":True,"closed":closed,"observed":len(calls),"total":len(calls) if closed else None,
            "calls":calls,"executor":header}


def expert_initialization(log):
    # Keep line references into the original vLLM log. Missing observations carry no count.
    groups = {"weight_loading":r"loading (safetensors checkpoint shards|weights took)|model loading took",
              "cuda_graphs":r"cuda.?graphs?.*(disabl|captur)|(?:disabl|captur).*cuda.?graphs?",
              "internal_warmup":r"warm(?:ing[ -]up|[ -]?up)"}
    if not log.exists():
        return {"log_sha256":None,"matching_lines":dict.fromkeys(groups)}
    raw=regular(log).read_bytes()
    lines=raw.decode("utf-8","replace").splitlines()
    return {"log_sha256":hashlib.sha256(raw).hexdigest(),
            "matching_lines":{label:[i for i,line in enumerate(lines,1) if re.search(pattern,line,re.I)] or None
                              for label,pattern in groups.items()}}


def expert_host_return(job, terminal, summary):
    directory = job / "stages/wave"
    cid = terminal["cid"]
    process = doc(regular(directory/"process.json"))
    expert_check(re.fullmatch("[a-f0-9]{64}",cid) and terminal["ticket"] == TAG and terminal["stage"] == "wave" and
                 process["pid"] == terminal["pid"] and process["proc_birth_ticks"] == terminal["proc_birth_ticks"] and
                 process["cid"] == doc(regular(directory/"cid.json"))["cid"] == cid,
                 "container identity changed")
    boot = process["host_boot_id"]
    expert_check(terminal["host_boot_id"] == boot == str(ExpertUUID(boot)), "different physical host boot")
    supervisor = doc(regular(job/"supervisor-once.json"))
    worker = doc(regular(job/"worker-once.json"))
    child = doc(regular(job/"host-child.json"))
    expert_check(supervisor["ticket"] == worker["ticket"] == child["ticket"] == TAG and
                 supervisor["host_boot_id"] == worker["host_boot_id"] == child["host_boot_id"] == boot and
                 supervisor["pid"] == worker["supervisor_pid"] == child["supervisor_pid"] and
                 supervisor["birth_ticks"] == worker["supervisor_birth_ticks"] == child["supervisor_birth_ticks"] and
                 child["pid"] == worker["pid"] and child["birth_ticks"] == worker["birth_ticks"],
                 "different supervisor or host worker birth")
    public = expert_public_calls(job)
    base = {"cid":cid, "host_boot_id":boot, "container_init":process, "public_generate":public,
            "initialization":expert_initialization(directory/"container.log")}
    inventory = doc(regular(directory/"pid-inventory.json"))
    def match(pid, birth, ns_boot):
        matches = [proc for proc in inventory if proc["namespace_pid"] == pid and str(proc["birth_ticks"]) == str(birth)
                   and proc["host_boot_id"] == boot and proc.get("namespace_boot_id") in (ns_boot,None)]
        expert_check(len(matches) == 1 and type(matches[0]["host_pid"]) is int and matches[0]["host_pid"] > 0,
                     "process does not match CID process inventory")
        return matches[0]

    if public["armed"]:
        proc = public["executor"]
        found = match(proc["pid"], proc["birth_ticks"], proc["boot_id"])
        expert_check(found["host_pid"] == process["pid"] and str(found["birth_ticks"]) == str(process["proc_birth_ticks"]),
                     "public generate logger outside the registered container entry")
        base["container_executor"] = found
    witness = job/"expert-witness.jsonl"
    measured = [json.loads(line) for line in regular(witness).read_bytes().splitlines()] if witness.exists() else []
    identity_file = job/"engine-identity.json"
    if not identity_file.exists():
        expert_check(not summary["requests"] and not measured, "ticket request before observed attach")
        return {**base, "attached":None, "attach_witness":"absent", "expert_rows":0}
    identity = doc(regular(identity_file))
    model = identity["worker"]
    expert_attach(model)
    data = expert_process(model)
    base["model_process"] = match(data["pid"], data["birth_ticks"], data["boot_id"])
    base["model_worker_boot_id"] = data["boot_id"]
    expert_check(identity["ticket_submissions_before_attach"] == 0 and
                 identity["effective"]["worker_extension_cls"] == EXPERT["extension"] and
                 identity["effective"]["moe_backend"] == EXPERT["option"], "wrong cold engine or prior request")
    times = [json.loads(line) for line in regular(job/"wave-timing.jsonl").read_bytes().splitlines()]
    began = [t for t in times if t["event"] == "engine_init_enter"]
    ended = [t for t in times if t["event"] == "engine_init_return"]
    expert_check(public["armed"] and len(began) == len(ended) == 1 and began[0]["public_generate_calls"] == ended[0]["public_generate_calls"] == 0 and
                 public["executor"]["monotonic_ns"] <= began[0]["monotonic_ns"] <= ended[0]["monotonic_ns"] <= identity["monotonic_ns"],
                 "public generate registration does not cover engine construction")
    base["initialization"]["elapsed_ns"] = ended[0]["monotonic_ns"] - began[0]["monotonic_ns"]
    first = [t for t in times if t["event"] == "expert_first_generate"]
    expert_check(len(first) <= 1 and (not summary["returned"] or len(first) == 1), "missing unique first dispatch")
    if first:
        expert_check(first[0]["prior_ticket_submissions"] == 0 and first[0]["monotonic_ns"] > identity["monotonic_ns"],
                     "invalid first request timeline")
    journal = job/"wave/receipts.jsonl"
    rows = [json.loads(line) for line in regular(journal).read_bytes().splitlines(keepends=True) if line.endswith(b"\n")] if journal.exists() else []
    requests = [r for r in rows if "request" in r]
    returned = [r for r in rows if "returned" in r]
    calls = public["calls"]
    expert_check(public["armed"] and all(c["phase"] == "evaluation" for c in calls) and
                 len(returned) <= len(calls) <= len(requests) and
                 [c["uid"] for c in calls] == [q["uid"] for q in requests[:len(calls)]] and
                 (not summary["engineering_complete"] or public["closed"] and len(calls) == len(returned)),
                 "registered public calls differ from scientific requests")
    if calls:
        expert_check(first and first[0]["monotonic_ns"] <= calls[0]["monotonic_ns"], "public generate before first intent")
    observed_models = [r["model"] for r in rows if "model" in r]
    expert_check((observed_models == [model]) if requests or summary["engineering_complete"] else
                 observed_models in ([],[model]), "different or duplicate worker attach in frozen journal")
    if first:
        expert_check(requests and (requests[0]["uid"],requests[0]["nonce"]) == (first[0]["uid"],first[0]["nonce"]),
                     "wrong first registered intent")
    expert_check(len(returned) == summary["returned"] <= len(measured) <= len(requests) <= 8 and
                 (not summary["engineering_complete"] or len(measured) == len(returned)), "different expert row denominator")
    for index,(rec, item) in enumerate(zip(returned,measured)):
        expert_check((item["index"],item["uid"],item["worker_uid"],item["nonce"],item["sha256"]) ==
                     (index,rec["uid"],rec["worker_uid"],rec["nonce"],rec["sha256"]) and
                     item["worker_process"] == data and item["observer_sha256"] == EXPERT["module_sha256"] and
                     item["backend"] == EXPERT["backend"] and item["rows_per_layer"] == [443]*30 and
                     len(item["chunks_per_layer"]) == 30 and all(type(n) is int and n > 0 for n in item["chunks_per_layer"]),
                     "missing hot expert UID/nonce/layer coverage")
    return {**base, "attached":True, "expert_rows":len(returned),
            "measured_before_return":len(measured), "ticket_submissions_before_attach":identity["ticket_submissions_before_attach"]}
