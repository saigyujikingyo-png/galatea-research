"""Physical evidence shared by the container and host. Built into the signed entrypoints."""
import hashlib
import re
from pathlib import Path
from uuid import UUID as ExpertUUID


def expert_boot_id(path=Path("/proc/sys/kernel/random/boot_id")):
    value = path.read_text().strip()
    expert_check(str(ExpertUUID(value)) == value, "invalid Linux boot ID")
    return value


def expert_check(condition, message):
    if not condition:
        raise ValueError(message)


def expert_issue(issue):
    expert_check(issue.get("expert_profile") == EXPERT and
                 issue["files"]["science/expert_repair.py"]["sha256"] == EXPERT["module_sha256"],
                 "wrong expert scientific module or arm")


def expert_receipts(lease, qualified, issue):
    expert_check(qualified["cpu_runtime"] == "runc" and qualified["cpu_network"] == "none" and
                 qualified["cpu_device_requests"] == [] and qualified["cpu_oom"] is False and
                 qualified["cpu_wait_completed"] is True, "wrong original-image CPU qualification envelope")
    raw = qualified["raw_preflight"]
    spawn = raw["expert_spawn"]
    args = raw["expert_args"]
    expert_check(raw["ticket"] == spawn["ticket"] == issue["ticket"] and spawn["arm"] == EXPERT["arm"] and
                 type(spawn["pid"]) is int and spawn["pid"] > 0 and spawn["pid"] != raw["pid"] and
                 spawn["ppid"] == raw["pid"] and spawn["worker_extension_cls"] == EXPERT["extension"] and spawn["method"] == "spawn" and spawn["main"] == "__mp_main__" and
                 spawn["entry"] == "/operator/diagnostic_entry.py" and spawn["entry_sha256"] == issue["files"]["operator/diagnostic_entry.py"]["sha256"] and
                 spawn["isolated"] == 1 and spawn["no_bytecode"] is True and
                 spawn["cuda_initialized"] is False and raw["cuda_initialized"] is False and
                 raw["engine_created"] is False and raw["business_requests"] == 0, "invalid target CPU spawn")
    expert_check(spawn["args"] == args and args["class"] == "vllm.engine.arg_utils.AsyncEngineArgs" and
                 args["kernel_config_is_native"] is True and args["kernel_config_class"].endswith(".KernelConfig") and
                 re.fullmatch("[0-9a-f]{64}", args["kernel_config_source_sha256"]) and
                 args["worker_extension_cls"] == EXPERT["extension"] and args["moe_backend"] == EXPERT["option"] and
                 raw["engine_options"]["moe_backend"] == args["moe_backend"] and
                 raw["engine_options"]["worker_extension_cls"] == args["worker_extension_cls"] and
                 raw["expert_image_sources"] == EXPERT["image_files"], "wrong constructed expert engine or image sources")
    expert_check(raw["generate_source"] == spawn["generate_source"] == ["vllm.v1.engine.async_llm.AsyncLLM.generate",
                 EXPERT["image_files"]["v1/engine/async_llm.py"]], "wrong original public generate in CPU qualification")
    expected = {name: data["sha256"] for name, data in issue["files"].items()
                if name.endswith(".py") and name.startswith(("science/", "kit/"))}
    expert_check(spawn["origins"] == expected, "incomplete spawned expert import provenance")
    if EXPERT["arm"] != "repair":
        return
    prior = lease["expert_stock_release"]
    row = prior["row"]
    parts = row.split(" | ")
    expert_check(prior["ticket"] == EXPERT["stock_ticket"] and prior["state"] == "RELEASED" and
                 prior["ledger_writer"] == "Claude" and len(parts) == 4 and row.count("|") == 3 and
                 not any(c in row for c in "\r\n") and parts[0] == prior["utc"] + " RELEASED" and
                 bool(parts[1]) and parts[2:] == ["Spark B", EXPERT["stock_ticket"]] and
                 hashlib.sha256(row.encode("utf-8")).hexdigest() == prior["row_sha256"] and
                 re.fullmatch("[0-9a-f]{64}", prior["clearance_sha256"]), "missing actual stock release")
    from datetime import datetime
    stamp = r"[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}\.[0-9]{6}\+00:00"
    expert_check(re.fullmatch(stamp, prior["utc"]) and re.fullmatch(stamp, lease["utc"]) and
                 datetime.fromisoformat(prior["utc"]) <= datetime.fromisoformat(lease["utc"]) and
                 type(prior["number"]) is int and issue["minimum_previous_release_number"] < prior["number"] <= lease["previous_release_number"] and
                 (prior["number"] != lease["previous_release_number"] or prior["row_sha256"] == lease["previous_release_sha256"]),
                 "stock release does not precede this repair lease")


def expert_attach(model):
    expert_check(model["moe_backend"] == EXPERT["backend"] and model["actual_expert_class"] == EXPERT["expert_class"] and
                 model["actual_expert_layers"] == 30 and model["expert_source_sha256"] == EXPERT["source_sha256"],
                 "different loaded expert class, depth or implementation")


def expert_process(model):
    data = model["worker_process"]
    pid, birth, boot = data["pid"], data["birth_ticks"], data["boot_id"]
    expert_check(type(pid) is int and pid > 0 and isinstance(birth,str) and re.fullmatch(r"[1-9][0-9]*", birth)
                 and str(ExpertUUID(boot)) == boot and type(data["requests_before_attach"]) is int and
                 data["requests_before_attach"] == 0 and model["observer_sha256"] == EXPERT["module_sha256"],
                 "invalid scientific worker attachment")
    methods = model["packed_methods"]
    expert_check(data["quant_methods"] == [EXPERT["quant_method"]] * 30 and
                 all(methods.get(f"layers.{depth}.experts.routed_experts") == EXPERT["quant_method"].rsplit(".",1)[-1]
                     for depth in range(30)), "wrong actual quantization delegation at a Gemma block")
    return {"pid":pid, "birth_ticks":birth, "boot_id":boot}


def expert_row(result, row, uid, nonce, worker_process):
    ev = result["trace"]["moe_backend"]
    worker_uid = result["uid"]
    expert_check((result["nonce"], result["row_id"], result["index"], result["arm"]) ==
                 (nonce, row["row_id"], row["index"], row["arm"]) and
                 isinstance(worker_uid, str) and (worker_uid == uid or (worker_uid.startswith(uid + "-") and len(worker_uid) > len(uid)+1)) and
                 (ev["arm"], ev["name"], ev["implementation_sha256"], ev["client_uid"], ev["nonce"]) ==
                 (EXPERT["arm"], EXPERT["backend"], EXPERT["source_sha256"], uid, nonce), "different expert request or backend")
    expert_check(ev["ordinal"] == row["index"] and ev["observer_sha256"] == EXPERT["module_sha256"] and
                 ev["worker_process"] == worker_process, "expert ordinal, worker process or observer differs from attach")
    counts, widths = ev["token_rows_per_layer"], ev["hidden_width_dtype"]
    expert_check(len(counts) == len(widths) == 30 and result["last_position"] + 1 == len(row["ids"]) == 443,
                 "wrong expert depth or registered token rows")
    for chunks, shapes in zip(counts, widths, strict=True):
        expert_check(chunks and all(type(n) is int and n > 0 for n in chunks) and sum(chunks) == len(row["ids"]) and
                     len(shapes) == len(chunks) and all(list(shape) == EXPERT["operand"] for shape in shapes),
                     "incomplete native expert apply rows")
    return {"index": row["index"], "row_id": row["row_id"], "uid": uid, "worker_uid": worker_uid, "nonce": nonce,
            "backend": ev["name"], "worker_process":worker_process,"observer_sha256":ev["observer_sha256"],
            "rows_per_layer": [sum(c) for c in counts], "chunks_per_layer": [len(c) for c in counts]}
