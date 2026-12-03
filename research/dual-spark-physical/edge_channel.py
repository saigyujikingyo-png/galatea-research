"""Role-local public edge delivery and station-to-owner current-source calls."""
import asyncio
import base64
import os
from pathlib import Path
import re
import time
from uuid import uuid4

from duplex_contract import (MAX_LINE, certificate, child, digest, fields, file_sha, hexd,
                             member, need, parse, put, raw, stamp)

CHUNK = 256 * 1024
FILES = {"A": ("source.json", "edge-pin.json", "heard.json"),
         "B": ("source.json", "edge-receipt.json", "projections.safetensors")}
POINTER = "edge-input/complete.json"


def description(files):
    return {name: {"bytes": len(data), "sha256": digest(data)} for name, data in files.items()}


def validate_manifest(m, role, issue):
    fields(m, role=role, ticket=issue["ticket"], book_sha256=issue["public_live_book_sha256"],
           edge_source_sha256=issue["edge_source_sha256"], ref=issue["public_ref"])
    for key in ("observed_sha256", "original_source_sha256", "register_sha256", "edge_receipt_sha256"):
        hexd(m[key])
    need(re.fullmatch("[0-9a-f]{32}", m["delivery_nonce"]) is not None, "invalid delivery nonce")
    need(set(m["files"]) == set(FILES[role]), "different role's edge originals")
    for name, spec in m["files"].items():
        limit = 2 * 1024 * 1024 if name == "projections.safetensors" else 32768
        need(type(spec["bytes"]) is int and 0 < spec["bytes"] <= limit, "edge input size " + name)
        hexd(spec["sha256"])


def contents(root, m, issue):
    """Check actual role-local bytes at commit and again at each station entry."""
    role = m["role"]
    validate_manifest(m, role, issue)
    paths = {n: member(root, n, s) for n, s in m["files"].items()}
    src = parse(paths["source.json"].read_bytes())
    need(set(src) == {"scope", "expected_look", "committed", "ref"}, "unexpected public source payload")
    fields(src, ref=m["ref"])
    fields(src["expected_look"], ref=m["ref"])
    fields(src["committed"], ref=m["ref"], journal_root=issue["journal_root"],
           look_sha256=digest(raw(src["expected_look"])))
    if role == "A":
        pin = parse(paths["edge-pin.json"].read_bytes())
        fields(pin, ref=m["ref"], journal_root=issue["journal_root"], edge_receipt_sha256=m["edge_receipt_sha256"])
        heard = parse(paths["heard.json"].read_bytes())
        fields(heard["ingress"], outcome="ADMITTED", salient="heard")
        fields(heard["record"], session=src["scope"]["session"], body_id=src["scope"]["body_id"])
        fields(heard["record"]["addressed"], value="to_her")
    else:
        fields(m["files"]["edge-receipt.json"], sha256=m["edge_receipt_sha256"])
        pin = parse(paths["edge-receipt.json"].read_bytes())
        fields(pin, look=src["expected_look"], profile=issue["live_look"]["profile"], **m["files"]["projections.safetensors"])
        need([c["max_soft_tokens"] for c in pin["crops"]] == issue["live_look"]["budgets"], "different edge budgets")
        # Open the safetensors layout without importing a model or device runtime.
        blob = paths["projections.safetensors"].read_bytes()
        header_bytes = int.from_bytes(blob[:8], "little")
        need(0 < header_bytes <= 4096 and 8+header_bytes < len(blob), "projection tensor header")
        tensors = parse(blob[8:8+header_bytes])
        need(set(tensors) == {"0","1"}, "different public tensor pair")
        body = memoryview(blob)[8+header_bytes:]
        offset = 0
        for i,crop in enumerate(pin["crops"]):
            tensor = tensors[str(i)]
            rows,width = tensor["shape"]
            need(type(rows) is int and 0 < rows <= crop["max_soft_tokens"] and width == 2816, "public projection shape")
            end = offset + rows*width*2
            fields(tensor, dtype="BF16",data_offsets=[offset,end])
            need(end <= len(body) and digest(body[offset:end]) == crop["payload_sha256"], "wrong crop tensor bytes")
            offset = end
        need(offset == len(body), "unclaimed projection bytes")
    return src


async def deliver(client, ident, scope, manifest, files, register, current, audit):
    role = ident["role"]
    nonce = manifest["delivery_nonce"]
    seq = 0

    async def exchange(kind, **body):
        nonlocal seq
        frame = {**ident, "action":"edge_ingress", "scope":scope, "stage_nonce":nonce,
                 "seq":seq, "kind":kind, **body}
        token = digest(raw(frame))
        put(audit / f"{role}-{seq}-intent.json", {"kind":kind, "request_sha256":token, **stamp()})
        await client.send(frame)
        reply = await asyncio.wait_for(client.receive(),10)
        put(audit / f"{role}-{seq}-return.json", reply)
        fields(reply, **ident, scope=scope, action="edge_ingress", stage_nonce=nonce, seq=seq,
               kind=kind, ok=True, request_sha256=token)
        fields(reply, receipt_sha256=digest(raw({k:v for k,v in reply.items() if k != "receipt_sha256"})))
        seq += 1
        return reply

    await current()
    await exchange("begin", manifest=manifest, previous=register)
    for name in FILES[role]:
        data = files[name]
        for offset in range(0, len(data), CHUNK):
            await exchange("chunk", name=name, offset=offset,
                           data=base64.b64encode(data[offset:offset+CHUNK]).decode("ascii"))
    origin = await current()
    end = await exchange("commit", current_sha256=digest(raw(origin)))
    p = {"path":POINTER, "sha256":digest(raw(manifest)), "delivery_nonce":nonce}
    fields(end, pointer=p)
    return p


async def accept(first, get_next, emit, job, ident, scope, issue, binding, local_register, guard):
    role = ident["role"]
    m = first["manifest"]
    validate_manifest(m, role, issue)
    cert = first["previous"]
    pin = certificate(cert, binding, ident["session"], ident["issue_sha256"], "register")
    fields(cert[role], **local_register)
    fields(m, register_sha256=pin, session=ident["session"], issue_sha256=ident["issue_sha256"])
    root = job/"edge-input"
    root.mkdir(mode=0o700)
    put(root/"intent.json", m)
    seq = 0

    def check(frame, kind):
        guard()
        fields(frame, **ident, scope=scope, action="edge_ingress", seq=seq, kind=kind, stage_nonce=m["delivery_nonce"])

    def ack(frame, **extra):
        nonlocal seq
        base = {**ident, "scope":scope, "action":"edge_ingress", "ok":True, "seq":seq,
                "kind":frame["kind"], "stage_nonce":m["delivery_nonce"], "request_sha256":digest(raw(frame)), **extra}
        signed = {**base,"receipt_sha256":digest(raw(base))}
        put(root/f"ack-{seq}.json", signed)
        emit(signed)
        seq += 1

    check(first, "begin")
    ack(first)
    for name in FILES[role]:
        size = m["files"][name]["bytes"]
        with (root/name).open("xb") as stream:
            for offset in range(0, size, CHUNK):
                msg = await get_next()
                check(msg, "chunk")
                fields(msg, name=name, offset=offset)
                data = base64.b64decode(msg["data"], validate=True)
                need(len(data) == min(CHUNK, size-offset), "partial edge block")
                stream.write(data)
                stream.flush()
                ack(msg)
            os.fsync(stream.fileno())
    msg = await get_next()
    check(msg, "commit")
    src = contents(root, m, issue)
    fields(msg, current_sha256=digest(raw(src["committed"])))
    put(root/"complete.json", m)
    p = {"path":POINTER, "sha256":file_sha(root/"complete.json"), "delivery_nonce":m["delivery_nonce"]}
    ack(msg, pointer=p)
    return p


def station_call(job, request, op, ref, look, timeout=10):
    """Synchronous station callback on its local /job. Timeout consumes the caller's attempt."""
    need(op in ("lookup","withdraw"), "unregistered edge operation")
    token = uuid4().hex
    root = child(Path(job), "edge-input/authority/" + request["stage"])
    query = {"id":token,"op":op,"ref":ref,"look":look,"stage":request["stage"],"stage_nonce":request["stage_nonce"],
             "session":request["session"],"role":request["role"],"delivery_nonce":request["edge"]["delivery_nonce"]}
    put(root/(token+"-request.json"), query)
    deadline = time.monotonic() + timeout
    out = root/(token+"-reply.json")
    while not out.exists():
        need(not (Path(job)/"STOP").exists() and time.monotonic() < deadline, "source reply unknown or stopped")
        time.sleep(.01)
    answer = parse(out.read_bytes())
    fields(answer, id=token, request_sha256=digest(raw(query)), ok=True)
    return answer["value"]


def check_query(query, ident, step, stage_nonce, pointer):
    need(re.fullmatch("[0-9a-f]{32}", query["id"]) is not None, "bad source call id")
    fields(query, session=ident["session"], role=ident["role"], stage=step, stage_nonce=stage_nonce,
           delivery_nonce=pointer["delivery_nonce"])
    need(query["op"] == "lookup" or (query["op"] == "withdraw" and step == "live_turn" and ident["role"] == "B"),
         "invalid role or stage for source operation")


class StationAuthority:
    def __init__(self, job, request, emit, ident):
        self.request, self.emit, self.ident = request, emit, ident
        self.root = job/"edge-input"/"authority"/request["stage"]
        self.root.mkdir(parents=True, exist_ok=False)
        self.pending = {}
        self.sent = set()
        self.current_reads = 0

    def receive(self, msg):
        ident = msg["answer"]["id"]
        need(ident in self.pending, "unmatched current-source response")
        expected, response = self.pending.pop(ident)
        fields(msg, **self.ident, action="edge_rpc_reply", stage_nonce=self.request["stage_nonce"])
        fields(msg["answer"], id=ident, request_sha256=expected)
        response.set_result(msg["answer"])

    def settled(self, result):
        need(not self.pending and
             {p.name.removesuffix("-request.json") for p in self.root.glob("*-request.json")} ==
             {p.name.removesuffix("-reply.json") for p in self.root.glob("*-reply.json")},
             "station ended with an unsettled source request")
        counts = result["counts"]
        if counts.get("capture_intents",0) or counts.get("turn_intents",0):
            need(self.current_reads > 0, "model attempt without this station checking the live source")

    async def serve(self):
        while True:
            for path in sorted(self.root.glob("*-request.json")):
                if path.name in self.sent:
                    continue
                self.sent.add(path.name)
                need(not path.is_symlink() and path.stat().st_size < 32768, "unexpected current-source query")
                q = parse(path.read_bytes())
                check_query(q, self.ident, self.request["stage"], self.request["stage_nonce"], self.request["edge"])
                fields(q, id=path.name.removesuffix("-request.json"))
                wait = asyncio.get_running_loop().create_future()
                pin = digest(raw(q))
                self.pending[q["id"]] = (pin, wait)
                self.emit({**self.ident, "scope":self.request["scope"], "action":"edge_rpc", "query":q,
                           "stage_nonce":self.request["stage_nonce"], "request_sha256":pin})
                answer = await asyncio.wait_for(wait, 10)
                put(self.root/(q["id"]+"-reply.json"), answer)
                if q["op"] == "lookup" and answer["ok"] and answer["value"] is not None:
                    self.current_reads += 1
            await asyncio.sleep(.01)
