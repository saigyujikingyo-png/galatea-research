"""Identity and once checks at the boundary between Cedar and the resident engine."""
import os
from pathlib import Path
import re
import socket
import threading
import time

from duplex_contract import (GPUS, HOSTS, TAG, Fence, certificate, digest,
                             fields, file_sha, gpuh, hexd, parse, raw, utc,
                             validate_physical_source)
from duplex_evidence import capture_authority

from station.materials import BOOK, MODEL, SLOTS, SOURCE, require


def valid_live_budgets(budgets, max_model_len):
    return (isinstance(budgets, (list, tuple)) and len(budgets) == 2
            and all(type(size) is int and size in (70, 140, 280, 560, 1120) for size in budgets)
            and sum(budgets) + 10 <= max_model_len)


def has_live_booking(ctx):
    """Authorize live startup against the same ISSUE and role as the booked resident."""
    issue = getattr(ctx, "issue", {})
    ticket = ctx.ident["ticket"]
    if not isinstance(ctx, Context) and "scope" not in issue:
        # In-process host adapters may inject a synthetic booking without a physical ISSUE.
        return ticket != TAG
    if (issue.get("scope") != "physical" or issue.get("ticket") != TAG or ticket != TAG
            or ctx.role not in HOSTS or ctx.ident.get("role") != ctx.role):
        return False
    task = issue.get("live_look")
    if not isinstance(task, dict) or not isinstance(task.get("profile"), dict):
        return False
    profile = task["profile"]
    pins = (issue.get("weight_digest"), issue.get("journal_root"), task.get("engine_options_sha256"),
            profile.get("weights_sha256"), profile.get("processor_sha256"), profile.get("projection_sha256"))
    return (all(isinstance(pin, str) and re.fullmatch("[0-9a-f]{64}", pin) for pin in pins)
            and valid_live_budgets(task.get("budgets"), 1024))


def nonce32(value):
    require(type(value) is str and re.fullmatch(r"[0-9a-f]{32}", value), "invalid nonce")
    return value


def request_identity(session, stage_nonce, layout, name):
    # Both nodes can independently reconstruct which one-shot generate was authorized.
    nonce = digest(raw([TAG, session, stage_nonce, "B", layout, name]))[:32]
    return nonce, f"duplex-B-{layout}-{name}-{nonce}"


def event_ref(materials, name):
    return dict(source_id=SOURCE, event_id=materials.rows[name]["event"], version=1, epoch=1)


def registered_capture(materials, layout, name):
    row = materials.rows[name]
    return dict(layout=layout, ref=event_ref(materials, name), start=row["start"], end=row["end"],
                sources=[dict(source_id=SOURCE, revision=1)])


def check_authority(authority, *, issue, pair, session, capture_id, capture_nonce, materials):
    require(isinstance(authority, dict) and len(raw(authority)) <= 65536, "missing bounded Cedar authority")
    acks = authority["acks"]
    certificate(acks, pair, session, pair["issue_sha256"], capture_id)
    for ack in acks.values():
        fields(ack, scope="physical", stage_nonce=capture_nonce)
        hexd(ack["data"]["evidence_sha256"])
        hexd(ack["data"]["result_sha256"])
    require(raw(capture_authority(acks, issue)) == raw(authority), "different Cedar capture envelope")
    cap = authority["catalogue"]
    fields(cap, input_book_sha256=BOOK, model_sha256=MODEL)
    for item, (layout, name) in zip(cap["captures"], SLOTS, strict=True):
        fields(item, **registered_capture(materials, layout, name))
        nonce, uid = request_identity(session, capture_nonce, layout, name)
        fields(item, nonce=nonce)
        observed = item["uid"]
        require(observed == uid or observed.startswith(uid + "-") and len(observed) > len(uid) + 1,
                "capture UID differs from the bound worker request")
    return cap


class Context:
    """Independent in-container checks. Cedar owns the two leases and the common live interval."""
    def __init__(self):
        env = os.environ
        self.role = env["DUPLEX_ROLE"]
        self.session = nonce32(env["DUPLEX_SESSION"])
        self.job = Path(env["DUPLEX_JOB"])
        self.stop = Path(env["DUPLEX_STOP"])
        require(env["DUPLEX_TAG"] == TAG and self.role in HOSTS, "wrong physical ticket or role")
        self.node = HOSTS[self.role]
        require(socket.gethostname() == self.node, "wrong physical hostname")
        self.other = "B" if self.role == "A" else "A"
        self.lease_path = self.job / "lease.json"
        self.lease_sha = file_sha(self.lease_path)
        lease = parse(self.lease_path.read_bytes())
        self.issue_path = Path(env["DUPLEX_ISSUE"])
        self.issue_sha = file_sha(self.issue_path)
        self.issue = parse(self.issue_path.read_bytes())
        validate_physical_source(self.issue)
        fields(self.issue, input_book_sha256=BOOK, model_sha256=MODEL, max_clock_error_ms=5000)
        row_sha = digest(lease["row"].encode("utf-8"))
        fields(lease, ticket=TAG, owner=self.issue["launcher"], owner_thread=self.issue["launcher_thread"],
               ledger_writer=self.issue["ledger_writer"],
               node=self.node, issue_sha256=self.issue_sha, row_sha256=row_sha)
        require(gpuh(lease["gpu_uuid"]) == gpuh(GPUS[self.role]), "wrong booked GPU")
        self.peer_row_sha = hexd(lease["peer_row_sha256"])
        self.ident = dict(ticket=TAG, role=self.role, node=self.node, session=self.session,
                          issue_sha256=self.issue_sha, package_sha256=hexd(lease["package_sha256"]),
                          row_sha256=row_sha, lease_sha256=self.lease_sha)
        self.until = utc(env["DUPLEX_UNTIL"])
        require(self.until <= utc(lease["until"]), "common fence exceeds the local booking")
        witness = parse((self.job / "supervisor-once.json").read_bytes())
        fields(witness, **self.ident)
        start = utc(witness["common_utc"])
        require(utc(witness["common_until"]) == self.until and start >= utc(lease["utc"]),
                "wrong dual-host intersection")
        self.fence = Fence(start, self.until, self.issue["return_reserve_seconds"])
        self.interrupted = threading.Event()
        self.deadline = None
        self.cuda = None
        self.pair = None
        self.order = ["register"] + [s["id"] for s in self.issue["stages"]]
        self.nonces = {}
        self.archive_pin = None
        self.guard()

    def guard(self):
        require(not self.interrupted.is_set() and not os.path.lexists(self.stop), "operator stop or interrupted stage")
        require(not self.lease_path.is_symlink() and file_sha(self.lease_path) == self.lease_sha, "live lease changed")
        remaining = self.fence.live() - self.fence.reserve
        if self.deadline is not None:
            remaining = min(remaining, self.deadline - time.monotonic())
        if remaining <= 0:
            raise TimeoutError("business deadline reached")
        if self.cuda is not None:
            free, total = self.cuda.mem_get_info(0)
            require(total >= free >= 12288 * 1024**2, "insufficient live CUDA memory")
        return remaining

    def claim(self, req, previous_result, *, preview=False):
        self.guard()
        stage = req["stage"]
        index = len(self.nonces)
        require(index < len(self.order) and stage == self.order[index], "duplicate or out-of-order stage")
        nonce = nonce32(req["stage_nonce"])
        require(nonce not in self.nonces.values(), "reused stage nonce")
        fields(req, **self.ident, scope="physical")
        require(utc(req["until"]) == self.until, "different intersection fence")
        budget = (dict(min_remaining_seconds=self.issue["minimum_start_seconds"],
                       timeout_seconds=self.issue["register_timeout_seconds"]) if not index
                  else self.issue["stages"][index-1])
        fields(req, budget=budget)
        require(self.fence.live() >= budget["min_remaining_seconds"], "insufficient stage window")
        prev = req["previous"]
        # First pair comes from the independently delivered Cedar register request on disk.
        if not index:
            nodes = {r: {k: hexd(prev[r][k]) for k in ("lease_sha256", "row_sha256")} for r in HOSTS}
            require(all(nodes["A"][k] != nodes["B"][k] for k in nodes["A"]), "shared lease or row")
            fields(nodes[self.other], row_sha256=self.peer_row_sha)
            pair = dict(nodes=nodes, issue_sha256=self.issue_sha, package_sha256=self.ident["package_sha256"])
            require(self.pair is None or self.pair == pair, "registration barrier changed after listener setup")
            self.pair = pair
        prev_id = self.order[index-1] if index else "ready"
        certificate(prev, self.pair, self.session, self.issue_sha, prev_id)
        fields(prev[self.role], **self.ident)
        for r, ack in prev.items():
            fields(ack, scope="physical")
            if index:
                fields(ack, stage_nonce=self.nonces[prev_id])
            else:
                fields(ack["data"], registered_host=r, source_verified=True)
        if index:
            fields(prev[self.role]["data"], result_sha256=previous_result)
        if preview:
            return
        self.nonces[stage] = nonce
        self.deadline = time.monotonic() + budget["timeout_seconds"]

    def catalogue(self, request, materials):
        cap_id = self.order[1]
        authority = request["capture"]
        cap = check_authority(authority, issue=self.issue, pair=self.pair, session=self.session,
                              capture_id=cap_id, capture_nonce=self.nonces[cap_id], materials=materials)
        # Re-open our own actual result as an independent anchor, including at a later barrier.
        local = self.job / "stages" / cap_id / "result.json"
        local_ack = parse((self.job / ("outer-" + cap_id + ".json")).read_bytes())
        require(raw(authority["acks"][self.role]) == raw(local_ack), "different local Cedar outer capture receipt")
        fields(local_ack["data"], result_sha256=file_sha(local))
        sealed = digest(raw(authority))
        require(self.archive_pin in (None, sealed), "capture authority changed between stages")
        self.archive_pin = sealed
        return cap
