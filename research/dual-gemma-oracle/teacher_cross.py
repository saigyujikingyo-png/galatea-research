"""Public fit-12 teacher/receiver order cross, on the one frozen B/O300 receiver."""
import argparse
from contextlib import ExitStack
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import socket
from uuid import UUID

from cross_panel import CHECKPOINT, COUNTS, MODES, PHYSICAL_ASSIGNMENT, TEACHERS, register, source_hashes
from fixed_o300_records import REGISTRATIONS, prepare, require, sha, source_kit, verified, write
from receiver_order import single_call, write_line
from receiver_order_data import CONDITIONS, ORDERS, presentations, utf8_sha


def make_wires(case, donors, enrollment):
    import torch
    from oracle_slots import oracle_slots
    from pilot_worker import tensor_sha

    wires, sources = {}, {}
    for mode in TEACHERS:
        donor = donors[mode]
        require(donor["pair"] == case["pair"] == enrollment["pair"]
                and list(donor["events"]) == list(case["events"]), "teacher read a different event pair")
        wires[mode], records = oracle_slots(case, donor, case["wires"].shape[-1], True)
        sources[mode] = []
        for m, (record, trace) in enumerate(zip(records, donor["donor_trace"], strict=True)):
            signed = enrollment["members"][m]
            require(all(trace[k] == digest for k, digest in enrollment["tokens"]["teachers"][m][mode].items()),
                    "native teacher consumed different registered tokens")
            require(signed["member"] == m and signed["event"] == record["teacher_event"] == case["events"][m]
                    and trace["png_sha256"] == signed["png_sha256"] and trace["rgb_sha256"] == signed["rgb_sha256"]
                    and trace["body_sha256"] == signed["teacher_body_sha256"][mode], "teacher context or image differs from book")
            sources[mode].append({"pair": case["pair"], "event": signed["event"], "member": m,
                                  "teacher_modes": [mode], "teacher_uids": [record["teacher_uid"]],
                                  "teacher_input_sha256": [trace["expanded_ids_sha256"]],
                                  "teacher_body_sha256": [trace["body_sha256"]],
                                  "layer_sha256": [record["layer_sha256"]],
                                  "parent_wire_sha256": [record["slots_sha256"]],
                                  "wire_sha256": record["slots_sha256"]})
    wires["mean"] = ((wires["original"].float() + wires["reversed"].float()) * 0.5).bfloat16()
    require(torch.isfinite(wires["mean"]).all().item(), "nonfinite averaged slots")
    sources["mean"] = []
    for m in (0, 1):
        past, rev = sources["original"][m], sources["reversed"][m]
        require(len({sources[t][m]["teacher_input_sha256"][0] for t in TEACHERS}) == 3,
                "three teacher conditions did not consume three distinct inputs")
        derived = {name: past[name] + rev[name] for name in ("teacher_modes", "teacher_uids", "teacher_input_sha256",
                   "teacher_body_sha256", "layer_sha256", "parent_wire_sha256")}
        sources["mean"].append({**past, **derived, "wire_sha256": tensor_sha(wires["mean"][m])})
    return wires, sources


def check_receiver_tokens(inp, signed):
    for mode in ORDERS:
        require(all(inp["orders"][mode][k] == digest for k, digest in signed["tokens"]["receiver"][mode].items()),
                "receiver tokens differ from prospective rendering")


def preflight_receiver(a, book, native, fit, tokenizer):
    from bridge_fit import sample
    from campaign_cache import render
    from campaign_model import current_boundary
    from campaign_plan import raw_index
    from cross_native import load_teacher_pair

    raw, anchors = raw_index(a.train, book["train_sha256"])
    keys = [row["pair"] for row in book["pairs"]]
    require(set(native["pairs"]) == set(keys) and native["native_teacher_calls"] == 72, "incomplete teacher return")
    panel, original_wires, seen = [], {}, set()
    for enrollment in book["pairs"]:
        key = enrollment["pair"]
        record = native["pairs"][key]
        require(record["run"] == a.run and record["device_uuid_sha256"] == native["actual_device"]["uuid_sha256"],
                "teacher file belongs to a different run or board")
        case = sample(fit, key, 2816)
        inp, ids = presentations(tokenizer, raw[key], case)
        check_receiver_tokens(inp, enrollment)
        donors = load_teacher_pair(a.job / "capture", key, record, case)
        wires, sources = make_wires(case, donors, enrollment)
        uids = {s["teacher_uids"][0] for t in TEACHERS for s in sources[t]}
        require(len(uids) == 6 and uids.isdisjoint(seen), "reused physical teacher request")
        seen.update(uids)
        inp["registered_sources"] = sources
        inp["original_sender"] = [{"event": src["event"], "uid": src["uid"], "wire_sha256": src["sender_wire_sha256"]}
                                  for src in case["source_trace"]]
        original_wires[key] = case["wires"].cpu()
        panel.append((inp, ids, wires))
    for anchor in book["anchors"]:
        key = anchor["anchor"]
        cached = fit.anchor(key)
        prompt = render(tokenizer, "anchor", anchors[key]["prompt"], key)
        require(cached["ids"].tolist() == [prompt.lexical] and
                cached["boundary"] == current_boundary(tokenizer, prompt.rendered, prompt.lexical),
                "ordinary anchor has different registered tokens or boundary")
    return panel, original_wires


def read_receiver(a, book, native):
    import torch
    from transformers import AutoProcessor
    from campaign_plan import canonical
    from cross_anchors import run_anchors
    from fixed_o300 import forward_backend, loaded_receiver
    from pilot_inputs import CHOICES
    from pilot_worker import tensor_sha

    plan, reg, roots, fit, cal, _, _ = prepare(a)
    checkpoint = roots["O"]["terminal"]["checkpoint_sha256"]
    require(checkpoint == CHECKPOINT, "wrong O300 checkpoint")
    cpu_processor = AutoProcessor.from_pretrained(str(a.model), local_files_only=True, trust_remote_code=False)
    panel, original_wires = preflight_receiver(a, book, native, fit, cpu_processor.tokenizer)
    evidence = {}
    keys = [inp["pair"] for inp, _, _ in panel]
    count = 0
    with ExitStack() as stack:
        net, proc, device, view, adapter, board, identity, same = stack.enter_context(
            loaded_receiver(a, plan, reg, roots, fit, cal, evidence))
        stack.enter_context(torch.no_grad())
        audit = stack.enter_context(forward_backend(net, False))
        def weight_hash():
            return canonical({n: tensor_sha(v.detach().reshape(-1)) for n, v in adapter.named_parameters()})
        before = weight_hash()
        inputs = stack.enter_context((a.out / "inputs.jsonl").open("x", encoding="utf-8", buffering=1))
        rows = stack.enter_context((a.out / "rows.jsonl").open("x", encoding="utf-8", buffering=1))
        for i, (inp, ids, wires) in enumerate(panel):
            key, sources = inp["pair"], inp["registered_sources"]
            write_line(inputs, inp)
            for mode in MODES:
                batch = wires[mode].to(device)
                for condition in CONDITIONS:
                    for m in (0, 1):
                        j = m if condition == "matched" else 1 - m
                        src = sources[mode][j]
                        for order in (ORDERS if i % 2 == 0 else ORDERS[::-1]):
                            prompt = inp["orders"][order]
                            row, observed, physical = single_call(net, adapter, view, device, ids[order], prompt,
                                                                 batch[j:j+1], condition, src)
                            write_line(rows, {"pair": key, "wire": mode, "condition": condition, "member": m, "order": order,
                               "call_id": "/".join((a.run, key, mode, condition, str(m), order)),
                               "input_ids_sha256": observed, "target_event": inp["events"][m],
                               "target_text_sha256": utf8_sha(inp["gold_text"][m]), "expected_letter": prompt["expected_letters"][m],
                               "candidate_ids": list(CHOICES), "candidate": row[list(CHOICES)].detach().float().cpu().tolist(),
                               "checkpoint_sha256": checkpoint, "source": src, "physical": physical, "logits_sha256": tensor_sha(row),
                               "logits_dtype": str(row.dtype), "vocab_size": row.numel()})
                            count += 1
        require(count == COUNTS["receiver_pair_reads"],
                "incomplete receiver matrix")
        with (a.out / "fit-wires.pt").open("xb") as storage:
            torch.save(original_wires, storage)
        anchors = run_anchors(a, plan, fit, keys, net, proc, device, view, adapter)
        after = weight_hash()
        require(after == before, "receiver weights changed")
    return {"receiver_pair_reads": count, "anchors": anchors, "actual_updates": 0, "adapter_before": before,
            "adapter_after": after, "checkpoint_sha256": checkpoint, "actual_device": board, "arithmetic": audit,
            "runtime_identity": identity, "same_original_runtime": same, "inputs_sha256": sha(a.out / "inputs.jsonl"),
            "rows_sha256": sha(a.out / "rows.jsonl"), "fit_wires_sha256": sha(a.out / "fit-wires.pt")}


def verified_book(a):
    book = verified(a.book, a.book_sha256)
    require(book == register(a), "signed book differs from actual program, inputs, anchors or ticket")
    return book


def capture(a, book):
    from bridge_campaign import indexed
    from campaign_plan import raw_index
    from cross_native import capture_teachers
    reg = REGISTRATIONS["physical"]
    plan = verified(a.plan, reg["plan"])
    fit = indexed(a.index, reg["index"], plan, reg["plan"], "fit")
    raw, _ = raw_index(a.train, book["train_sha256"])
    keys = [row["pair"] for row in book["pairs"]]
    native = capture_teachers(a, raw, keys, fit, book["pairs"])
    require(native["native_teacher_calls"] == COUNTS["native_teacher_calls"] and set(native["pairs"]) == set(keys),
            "teacher capture incomplete")
    return native


def lines(path, expected):
    require(sha(path) == expected, "changed returned " + path.name)
    return [json.loads(line) for line in path.read_bytes().splitlines()]


def read_score(a, book, result, native):
    import torch
    from cross_score import score_rows
    from cross_native import load_captured
    from pilot_worker import tensor_sha
    from cross_anchors import score_anchors
    keys = [p["pair"] for p in book["pairs"]]
    root = a.job / "receive"
    require(result["actual_updates"] == 0 and result["checkpoint_sha256"] == CHECKPOINT
            and result["adapter_before"] == result["adapter_after"] and result["receiver_pair_reads"] == 384,
            "different or incomplete receiver")
    inputs = lines(root / "inputs.jsonl", result["inputs_sha256"])
    rows = lines(root / "rows.jsonl", result["rows_sha256"])
    require(native["native_teacher_calls"] == 72 and set(native["pairs"]) == set(keys), "wrong native return denominator")
    require(sha(root / "fit-wires.pt") == result["fit_wires_sha256"], "changed real sender reference tensors")
    original = torch.load(root / "fit-wires.pt", map_location="cpu", weights_only=True)
    require(set(original) == set(keys), "missing real sender references")
    for inp, signed in zip(inputs, book["pairs"], strict=True):
        require(inp["pair"] == signed["pair"] and inp["kind"] == signed["kind"] and inp["family"] == signed["family"]
                and inp["events"] == [m["event"] for m in signed["members"]]
                and inp["original_truth"] == [m["original_target"] for m in signed["members"]]
                and inp["stem_sha256"] == signed["stem_sha256"]
                and [opt["text_sha256"] for opt in inp["orders"]["original"]["options"]] == signed["option_sha256"],
                "returned receiver inputs differ from registered public events")
        check_receiver_tokens(inp, signed)
        key = signed["pair"]
        case = {"pair": key, "events": inp["events"], "wires": original[key]}
        require(len(inp["original_sender"]) == 2 and all(src["uid"] and src["event"] == inp["events"][m]
                and tensor_sha(original[key][m]) == src["wire_sha256"] for m, src in enumerate(inp["original_sender"])),
                "wrong original sender reference")
        arch = native["pairs"][key]
        require(arch["run"] == a.run, "teacher pair belongs to a different job")
        donors = load_captured(a.job / "capture", key, arch)
        _, expected = make_wires(case, donors, signed)
        require(inp["registered_sources"] == expected, "returned slots differ from native teachers or the two-order mean")
    return {"by_question": score_rows(inputs, rows, keys, CHECKPOINT, run=a.run),
            "ordinary": score_anchors(root, result["anchors"], book["anchors"],
                                      source_references={inp["pair"]: inp["original_sender"] for inp in inputs}),
            "receiver_receipt_sha256": a.receiver_sha256, "teacher_receipt_sha256": a.native_sha256}


def physical_job(a, book):
    signed = book["physical_assignment"]
    require(a.job.is_absolute() and a.job == a.job.resolve() and utf8_sha(str(a.job)) == signed["job_path_sha256"],
            "physical job is outside the issued owner directory")
    host = socket.gethostname().split(".", 1)[0].lower()
    uuid = str(UUID(a.expected_uuid.lower().removeprefix("gpu-")))
    require(utf8_sha(host) == signed["host_sha256"] and utf8_sha(uuid) == signed["gpu_uuid_sha256"],
            "different assigned host or GPU")
    original = (a.job / "lease.json").read_bytes()
    lease = json.loads(original)
    row = lease["row"]
    start, until = (datetime.fromisoformat(lease[key]) for key in ("utc", "until"))
    require(start.utcoffset() is not None and until.utcoffset() is not None and start <= datetime.now(timezone.utc) < until,
            "owner reservation is outside its active time window")
    require(lease["ticket"] == a.run and lease["node"] == host and
            str(UUID(lease["gpu_uuid"].lower().removeprefix("gpu-"))) == uuid and
            type(lease["number"]) is int and lease["number"] > 2695 and
            "\n" not in row and "\r" not in row and "RESERVED" in row.upper() and
            utf8_sha(row) == lease["row_sha256"] == a.reservation_sha256, "different owner reservation or row digest")
    return {"number": lease["number"], "row_sha256": lease["row_sha256"], "until": lease["until"],
            "lease_sha256": hashlib.sha256(original).hexdigest(), **signed}


def returned(a, stage, digest):
    doc = verified(a.job / stage / "complete.json", digest)
    require(doc["status"] == "COMPLETE" and doc["stage"] == stage and doc["run"] == a.run
            and doc["book_sha256"] == a.book_sha256 and doc["program_sha256"] == source_hashes(),
            "return belongs to a different run, stage, program or input book")
    reservation = doc["reservation"]
    board = doc["actual_device"]
    identity = board["uuid_sha256"] if stage == "capture" else utf8_sha(str(UUID(board["uuid"].lower().removeprefix("gpu-"))))
    require(all(reservation[k] == v for k, v in PHYSICAL_ASSIGNMENT.items()) and board["device"] == "gb10"
            and board["sm"] == [12, 1] and identity == PHYSICAL_ASSIGNMENT["gpu_uuid_sha256"]
            and type(reservation["number"]) is int and reservation["number"] > 2695, "different owner admission or physical GB10")
    return doc


def options():
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="stage", required=True)
    for stage in ("register", "capture", "receive", "score"):
        p = subs.add_parser(stage)
        for name in ("registration", "prospective", "plan", "train", "lexical"):
            p.add_argument("--" + name, type=Path, required=True)
        p.add_argument("--run", required=True)
        if stage in ("register", "score"):
            p.add_argument("--out", type=Path, required=True)
        if stage != "register":
            p.add_argument("--book", type=Path, required=True)
            p.add_argument("--book-sha256", required=True)
            p.add_argument("--job", type=Path, required=True)
        if stage != "register":
            p.add_argument("--source-kit", type=Path, required=True)
        if stage in ("capture", "receive"):
            for name in ("index", "model"):
                p.add_argument("--" + name, type=Path, required=True)
            p.add_argument("--expected-uuid", required=True)
            p.add_argument("--reservation-sha256", required=True)
            p.add_argument("--reserve-mib", type=int, default=12288)
        if stage in ("receive", "score"):
            p.add_argument("--native-sha256", required=True)
        if stage == "receive":
            for name in ("o", "s", "pilot", "decoder", "transformers-wheel"):
                p.add_argument("--" + name, type=Path, required=True)
            p.add_argument("--expert-cache-mib", type=int, default=512)
        if stage == "score":
            p.add_argument("--receiver-sha256", required=True)
    return parser.parse_args()


def main():
    a = options()
    if a.stage == "register":
        book = register(a)
        a.out.mkdir(parents=True, exist_ok=False)
        write(a.out / "input-book.json", book)
        return
    book = verified_book(a)
    source_kit(a.source_kit)
    reservation = None
    if a.stage in ("capture", "receive"):
        a.cpu_fixture, a.device_class, a.panel = False, "gb10", "all"
        reservation = physical_job(a, book)
        a.out = a.job / a.stage
    native = returned(a, "capture", a.native_sha256) if a.stage in ("receive", "score") else None
    a.out.mkdir(parents=True, exist_ok=False)
    write(a.out / "started.json", {"stage": a.stage, "run": a.run, "book_sha256": a.book_sha256,
                                   "reservation": reservation})
    try:
        if a.stage == "capture":
            value = capture(a, book)
        elif a.stage == "receive":
            from campaign_overlay import training_transformers
            with training_transformers(a.transformers_wheel):
                value = read_receiver(a, book, native)
            value["teacher_receipt_sha256"] = a.native_sha256
        else:
            result = returned(a, "receive", a.receiver_sha256)
            require(result["teacher_receipt_sha256"] == a.native_sha256, "different teacher capture used by receiver")
            value = read_score(a, book, result, native)
        if reservation is not None:
            value["reservation"] = reservation
        write(a.out / "complete.json", {**value, "status": "COMPLETE", "stage": a.stage, "run": a.run,
              "book_sha256": a.book_sha256, "program_sha256": book["program_sha256"]})
    except BaseException as exc:
        write(a.out / "incomplete.json", {"stage": a.stage, "run": a.run, "error": repr(exc)})
        raise


if __name__ == "__main__":
    main()
