"""First-intent journal and the two read-only, unscored projections described by RETURN.md."""
import json
import os
from pathlib import Path
from time import monotonic_ns, time_ns

from duplex_contract import fsdir, put as put_once

from .book import REGISTRATION, canonical, digest, require, sha_file


def put(path, item):
    put_once(path, item)
    return digest(canonical(item))



class Journal:
    def __init__(self, owner_root, allocation, role, origin):
        self.root = Path(owner_root) / allocation["ticket"] / role
        self.root.mkdir(parents=True, exist_ok=False)
        fsdir(self.root.parent)
        fsdir(self.root.parent.parent)
        self.origin = origin
        self.ticket = allocation["ticket"]
        self.role = role
        self.log = (self.root / "original.jsonl").open("xb", buffering=0)
        self.boot = Path("/proc/sys/kernel/random/boot_id").read_text().strip()
        put(self.root / "allocation.json", allocation)
        self.claimed = set()

    def record(self, kind, **fields):
        row = dict(kind=kind, role=self.role, origin=self.origin, clock_id=self.boot,
                   utc_ns=time_ns(), monotonic_ns=monotonic_ns(), **fields)
        self.log.write(canonical(row))
        os.fsync(self.log.fileno())

    def intent(self, uid, **fields):
        require(uid not in self.claimed, "consumed physical UID")
        self.record("intent", uid=uid, **fields)
        self.claimed.add(uid)

    def close(self):
        self.log.close()


def project(owner_root, allocation, origin):
    """May also be run after hard exit. Never enters an engine or consumes an allocation."""
    root = Path(owner_root) / allocation["ticket"]
    attempts, returned, traces = {}, {}, {}
    originals = {}
    for role in ("A", "B"):
        directory = root / role
        require((directory / "allocation.json").read_bytes() == canonical(allocation), "other node's allocation")
        path = directory / "original.jsonl"
        originals[role] = sha_file(path)
        with path.open("rb") as stream:
            for line in stream:
                if not line.endswith(b"\n"):  # An incomplete final write cannot prove a return.
                    break
                item = json.loads(line)
                require(item["origin"] == origin and item["role"] == role, "wrong raw lane or origin")
                if role != "A":
                    continue
                if item["kind"] == "intent":
                    require(item["uid"] not in attempts, "duplicate raw UID")
                    attempts[item["uid"]] = item
                if item["kind"] == "emitted":
                    row = item["row"]
                    uid = row["uid"]
                    require(uid in attempts and uid not in returned, "orphan/repeated publication")
                    intent, result = attempts[uid], item["result"]
                    require(all(row[k] == v for k,v in intent["row"].items()) and item["session"] == intent["session"]
                            and row["source_sequence_sha256"] == intent["source_sequence_sha256"] ==
                                digest(canonical(intent["source_records"]))
                            and row["question_sha256"] == intent["question_sha256"] == digest(intent["question"].encode())
                            and row["receiver_input"] == intent["input_mode"] and result["uid"] == uid
                            and result["prompt_token_ids"] == intent["prompt_token_ids"]
                            and (result["worker_uid"] == uid or result["worker_uid"].startswith(uid+"-"))
                            and isinstance(result["emitted"],str) and result["emitted"] == row["emitted"]
                            and result["token_ids"] and result["started_ns"] <= result["finished_ns"],
                            "published projection differs from the actual request or decoder")
                    returned[row["uid"]] = row
                if item["kind"] == "trace":
                    trace = item["trace"]
                    require(trace["context"] not in traces, "duplicate context trace")
                    traces[trace["context"]] = trace
    plan_rows = {r["uid"]: r for r in allocation["rows"]}
    require(attempts.keys() <= plan_rows.keys(), "unallocated physical attempt")
    packets = {}
    for lane in ("A2", "A3"):
        rows = []
        for registered in allocation["rows"]:
            if registered["lane"] != lane:
                continue
            uid = registered["uid"]
            if uid in returned:
                actual = returned[uid]
                require(all(actual[k] == v for k, v in registered.items()), "published under another question")
                rows.append(actual)
            else:
                evidence = {}
                if uid in attempts:
                    intent = attempts[uid]
                    evidence = dict(question_sha256=intent["question_sha256"],
                                    source_sequence_sha256=intent["source_sequence_sha256"],
                                    receiver_input=intent["input_mode"])
                rows.append(dict(**registered, **evidence, status="lost" if uid in attempts else "incomplete",
                                 settlement="UNKNOWN" if uid in attempts else "not_started", emitted=None))
        packet = dict(ticket=allocation["ticket"], lane=lane, origin=origin, registration_sha256=REGISTRATION,
                      allocation_sha256=digest(canonical(allocation)), original_sha256=originals, rows=rows)
        if lane == "A3":
            packet["traces"] = [traces[c] for c in allocation["contexts"] if c in traces]
        packets[lane] = packet
    return packets
