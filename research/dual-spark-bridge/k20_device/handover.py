"""Pack the two owners' first originals and a read-only A5 projection for independent readers."""
from dataclasses import asdict
import hashlib
import io
import json
import os
from pathlib import Path
import tarfile

from duplex_contract import fsdir
from model.payload import Binding, unpack
from ring_inputs import canonical, digest

from .inputs import ids_sha, require, uid
from .returns import file_sha, project, records
from .runner import verify
from .session import segment_list


def sources(panel, plan, root, logs):
    ticket = plan["ticket"]
    donors = {d.ref.source_id: d for d in panel.donors}
    captures, ready, acknowledgements, retracted, withdrawals = {}, {}, {}, {}, {}
    fingerprints = set()
    for item in logs["B"]:
        if item["kind"] == "captured":
            card = item["card"]
            donor = donors[card["source"]["source_id"]]
            identity = uid(ticket, "capture", donor.ref.event_id)
            path = root / "B" / (identity + "-event30.bin")
            require(identity == card["uid"] and donor.source() == card["source"] and identity not in captures
                    and item["worker_input_ids"] == list(donor.ids) and ids_sha(donor.ids) == card["ids_sha256"]
                    and item["original"]["file"] == path.name and not path.is_symlink(), "different B original")
            binding = Binding(donor.ref, card["binding"]["donor_nonce"], "event30", donor.start, donor.end)
            raw = path.read_bytes()
            parts = {}
            unpack(binding, raw, card["sha256"], parts)
            tensor_sha = digest(canonical(segment_list(parts["segments"])))
            reg = item["text_registration"]
            require(reg["original_utf8_sha256"] == donor.original["content_sha256"]
                    and reg["public_index_sha256"] == plan["donor_index_sha256"]
                    and reg["source_range"] == [donor.start, donor.end] and reg["source_ids_sha256"] == digest(canonical(donor.ids))
                    and reg["uid"] == identity and reg["nonce"] == binding.donor_nonce ==
                    digest(canonical([plan["worker_session"], identity]))[:32], "foreign B worker registration")
            require(card["binding"] == asdict(binding) and card["bytes"] == item["original"]["bytes"] == len(raw)
                    and card["sha256"] == item["original"]["sha256"] and tensor_sha == card["tensor_sha256"]
                    and tensor_sha not in fingerprints, "B tensor provenance changed or duplicated")
            fingerprints.add(tensor_sha)
            captures[identity] = card
        elif item["kind"] == "ready_ack":
            require(item["event"] not in acknowledgements, "duplicate ready acknowledgement")
            acknowledgements[item["event"]] = item["ack"]
        elif item["kind"] == "retraction_ack":
            require(item["notice"] not in withdrawals, "duplicate withdrawal acknowledgement")
            withdrawals[item["notice"]] = item["ack"]

    for item in logs["A"]:
        if item["kind"] == "A_readable":
            key = item["capture_uid"]
            card = captures[key]
            path = root / "A" / (key + "-ready.json")
            require(item["receipt"] == path.name and not path.is_symlink()
                    and file_sha(path) == item["receipt_sha256"], "different A readiness original")
            original = json.loads(path.read_bytes())
            require(key not in ready and item["source"] == card["source"] and original["ref"] == card["binding"]["ref"]
                    and card["sha256"] == item["payload_sha256"] == original["payload_sha256"]
                    and original["payload_bytes"] == card["bytes"] and original["worker_pid"] == item["worker_pid"]
                    and digest(canonical(original["segments"])) == card["tensor_sha256"] == item["tensor_sha256"],
                    "A readback differs from its B capture")
            if item["origin"] == "target":
                require(original["device"].startswith("cuda:") and original["cuda_event_complete"] is True
                        and original["cuda_event"] > 0 and original["worker_pid"] > 0, "missing A device readback")
            if item["message"] in acknowledgements:
                require(acknowledgements[item["message"]] == item["ready_ack"], "other ready ACK")
            ready[key] = item
        elif item["kind"] == "emitted":
            row = item["row"]
            count = int(row["arm"][5:]) if row["arm"].startswith("ring_") else 0
            bound = [ready[uid(ticket, "capture", d.ref.event_id)] for d in panel.donors[:count]]
            evidence = ("message", "ready_ack", "handle", "worker_pid", "receipt", "receipt_sha256",
                        "capture_uid", "payload_sha256", "tensor_sha256")
            require(row["bridge_enabled"] is row["arm"].startswith("ring_")
                    and row["mounted_sources"] == [r["source"] for r in bound]
                    and len(item["mounts"]) == count
                    and all(all(m[k] == r[k] for k in evidence) for m, r in zip(item["mounts"], bound, strict=True)),
                    "A emission uses another ordered ring")
        elif item["kind"] == "retracted":
            key = uid(ticket, "capture", item["ref"]["event_id"])
            proof = ready[key]
            require(key not in retracted and item["message"] == proof["message"]
                    and item["before"]["worker_pid"] == item["after"]["worker_pid"] == proof["worker_pid"]
                    and item["before"]["handles"] == {proof["handle"]: {"layout":"event30", "state":"active"}}
                    and item["after"]["withdrawn_all"] and not item["after"]["handles"] and not item["after"]["registered"],
                    "A withdrawal did not release the captured source")
            if item["notice"] in withdrawals:
                require(withdrawals[item["notice"]] == item["ack"], "other withdrawal ACK")
            retracted[key] = item
    ready_acks = {r["message"]:r["ready_ack"] for r in ready.values()}
    retract_acks = {r["notice"]:r["ack"] for r in retracted.values()}
    require(acknowledgements.items() <= ready_acks.items() and withdrawals.items() <= retract_acks.items(),
            "unmatched owner acknowledgement")
    return dict(B_captured=len(captures), A_readable=len(ready), B_ready_ack=len(acknowledgements),
                A_retracted=len(retracted), B_retraction_ack=len(withdrawals))


def freeze(panel, allocation_path, pin, raw_root, origin, pins, output):
    raw = Path(allocation_path).read_bytes()
    plan = verify(panel, raw, pin)
    root = Path(raw_root) / plan["ticket"]
    logs, members = {}, {}
    for role in ("A", "B"):
        path = root / role / "original.jsonl"
        require(not path.is_symlink() and file_sha(path) == pins[role]
                and (path.parent / "allocation.json").read_bytes() == raw, "other owner originals")
        logs[role] = list(records(path))
        require(all(r["origin"] == origin and r["role"] == role for r in logs[role]), "mixed owner/scope")
        if origin == "target":
            for entry in (r for r in logs[role] if r["kind"] == "admitted"):
                owner, transport = entry["owner_binding"], entry["transport"]
                require(owner["role"] == role and owner["ticket"] == plan["ticket"] and owner["session"] == entry["authority"]
                        and entry["session"] == plan["worker_session"] and entry["allocation_sha256"] == pin
                        and transport["registered_path"] == transport["backend"] == 1 and transport["qp_number"] > 0,
                        "owner, lease or registered transport differs")
        members[role + "/original.jsonl"] = path

    # A crash can leave a useful original on disk between byte persistence and the durable terminal line.
    for d in panel.donors:
        key = uid(plan["ticket"], "capture", d.ref.event_id)
        for name in ("B/" + key + "-event30.bin", "A/" + key + "-ready.json"):
            if (root / name).exists():
                members[name] = root / name
    for arm in panel.meta["arms"]:
        for question in panel.inputs:
            name = "A/" + uid(plan["ticket"], arm, question["qid"]) + "-native.bin"
            if (root / name).exists():
                members[name] = root / name

    packet = project(root / "A", panel, origin=origin)
    counts = sources(panel, plan, root, logs)
    complete = all(any(r["kind"] == "complete" for r in logs[role]) for role in logs)
    if complete:
        require(all(n == 16 for n in counts.values()) and len(packet["rows"]) == 100
                and all(r["status"] == "returned" for r in packet["rows"]), "incomplete originals for terminal claim")
    summary = dict(ticket=plan["ticket"], origin=origin, allocation_sha256=pin, owner_original_sha256=pins,
                   both_completed=complete, sources=counts, attempted=len(packet["rows"]), unstarted=packet["unstarted"])
    members.update({"A/return.json": canonical(packet), "allocation.json": raw, "handover.json": canonical(summary)})
    manifest = {}
    for name, item in members.items():
        if isinstance(item, bytes):
            manifest[name] = dict(bytes=len(item), sha256=digest(item))
        else:
            require(not item.is_symlink(), "symbolic owner member")
            manifest[name] = dict(bytes=item.stat().st_size, sha256=file_sha(item))
    require(all(manifest[role + "/original.jsonl"]["sha256"] == pins[role] for role in pins),
            "original changed during projection")
    members["members.json"] = canonical(manifest)
    output = Path(output)
    with output.open("xb") as stream, tarfile.open(fileobj=stream, mode="w") as archive:
        for name, item in sorted(members.items()):
            info = tarfile.TarInfo(name)
            info.size = len(item) if isinstance(item, bytes) else manifest[name]["bytes"]
            with (io.BytesIO(item) if isinstance(item, bytes) else item.open("rb")) as content:
                archive.addfile(info, content)
    with output.open("rb") as first:
        os.fsync(first.fileno())
    fsdir(output.parent)
    with tarfile.open(output, "r:") as archive:
        require(archive.getnames() == sorted(members) and archive.extractfile("members.json").read() == canonical(manifest),
                "first TAR member list differs")
        for name, descriptor in manifest.items():
            with archive.extractfile(name) as content:
                require(hashlib.file_digest(content, "sha256").hexdigest() == descriptor["sha256"], "member differs: " + name)
    return dict(**summary, members=len(members), bytes=output.stat().st_size, archive_sha256=file_sha(output))
