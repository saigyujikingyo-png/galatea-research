"""An immutable device-only text capture schedule. No registration accepts payload bytes or creates a grant."""
from dataclasses import asdict
import json
import os
from pathlib import Path
import socket

from duplex_contract import CEDAR, GPUS, HOSTS, fields, gpuh, parse
from ring_inputs import PREFIX, ref_for
from .book import canonical, digest, identity, require

PUBLIC_INDEX = "e7a14c2b35ba8514f25e28509e48f6290d13708e417501208bfa14f8f346be49"


def capture_schedule(board, ticket, contexts):
    phases = {}
    for ctx in contexts:
        for clean in (False, True):
            session = identity(ticket, ctx, "clean" if clean else "dirty")
            ops = []
            for action, ref in board.actions(ctx, clean=clean):
                if action == "before_withdraw":
                    continue
                if action == "withdraw_source":
                    ops.append(dict(action=action, source=asdict(ref)))
                    continue
                require(action == "ingest", "unregistered donor action")
                uid = identity(session, "capture", ref.event_id)
                ops.append(dict(action="capture", ref=asdict(ref), uid=uid,
                                nonce=digest(canonical([session, uid]))[:32]))
            phases[session] = dict(context=ctx, clean=clean, ordinal=len(phases), ops=ops)
    return phases


def source_index():
    import ring_inputs
    source = Path(ring_inputs.__file__).resolve().parent.parent / "PUBLIC-INPUTS.json"
    raw = source.read_bytes()
    require(digest(raw) == PUBLIC_INDEX, "different signed donor index")
    return json.loads(raw)["contexts"]


class DonorCursor:
    def __init__(self, phase, sources):
        self.ops = phase["ops"]
        self.metadata = sources[phase["context"]]["donors"]
        self.offset = 0
        self.withdrawn = set()

    def capture(self, binding, ids, uid, nonce):
        require(self.offset < len(self.ops), "closed donor schedule")
        row = self.ops[self.offset]
        ref = binding.ref
        require(row == dict(action="capture", ref=asdict(ref), uid=uid, nonce=nonce)
                and ref == ref_for(ref.event_id) and ref.source_id not in self.withdrawn
                and nonce == binding.donor_nonce and binding.layout == "event30", "unbooked source, epoch, UID or order")
        meta = self.metadata[ref.event_id]
        require(type(ids) is list and all(type(i) is int and 0 <= i < 262144 for i in ids)
                and list(meta["source_range"]) == [binding.start, binding.end] == [3, len(ids)-2]
                and tuple(ids[:4]) == (*PREFIX, 107) and ids[-2:] == [106,107]
                and meta["source_ids_sha256"] == digest(canonical(ids)), "not the admitted standalone text donor")
        self.offset += 1
        return dict(**row, original_utf8_sha256=meta["original_utf8_sha256"], source_range=meta["source_range"],
                    source_ids_sha256=meta["source_ids_sha256"], public_index_sha256=PUBLIC_INDEX)

    def withdraw(self, source):
        expected = dict(action="withdraw_source", source=source)
        require(self.offset < len(self.ops) and self.ops[self.offset] == expected, "out-of-order donor withdrawal")
        self.withdrawn.add(source["source_id"])
        self.offset += 1
        return expected


def worker_allocation():
    """The worker opens the independent local ISSUE, lease and allocation before its first public scope."""
    job = Path(os.environ["DUPLEX_JOB"])
    issue_path = Path(os.environ["DUPLEX_ISSUE"])
    lease_path = job / "lease.json"
    allocation_path = job / "public-allocation.json"
    require(all(p.is_file() and not p.is_symlink() for p in (lease_path,issue_path,allocation_path)), "worker booking files")
    lease_bytes = lease_path.read_bytes()
    lease = parse(lease_bytes)
    role = os.environ["DUPLEX_ROLE"]
    fields(lease, ticket=os.environ["DUPLEX_TAG"], owner="Cedar", owner_thread=CEDAR, ledger_writer="Claude",
           node=socket.gethostname(), row_sha256=digest(lease["row"].encode()))
    require(HOSTS[role] == lease["node"], "worker on another station")
    require(gpuh(lease["gpu_uuid"]) == gpuh(GPUS[role]), "worker GPU grant")
    witness = parse((job / "supervisor-once.json").read_bytes())
    fields(witness, ticket=lease["ticket"], node=lease["node"], role=role, session=os.environ["DUPLEX_SESSION"],
           lease_sha256=digest(lease_bytes), row_sha256=lease["row_sha256"], issue_sha256=lease["issue_sha256"])
    issue_raw = issue_path.read_bytes()
    require(digest(issue_raw) == lease["issue_sha256"], "worker ISSUE/lease binding")
    issue = json.loads(issue_raw)
    fields(issue, ticket=lease["ticket"])
    allocation = allocation_path.read_bytes()
    require(digest(allocation) == issue["public_allocation_sha256"], "worker allocation differs from physical ISSUE")
    plan = json.loads(allocation)
    fields(plan, ticket=lease["ticket"], registration_sha256=issue["registration_sha256"],
           science_manifest_sha256=issue["public_science_sha256"], donor_index_sha256=PUBLIC_INDEX)
    return role, plan["donor_schedule"], source_index()
