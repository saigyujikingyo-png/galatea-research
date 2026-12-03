"""A single local exchange. Only the Cedar request on disk can authorize execution."""
import os
from pathlib import Path
import select
import socket
import struct
import time

from duplex_contract import child, fields, file_sha, parse, proc_birth, put, raw
from station.context import nonce32
from station.materials import require


def receive(sock, limit=4096, *, guard=None):
    def exact(count):
        value = bytearray()
        while len(value) < count:
            if guard is not None and not select.select([sock], [], [], min(.25, guard()))[0]:
                continue
            part = sock.recv(count - len(value))
            if not part:
                raise EOFError("incomplete local exchange")
            value.extend(part)
        return bytes(value)
    size, = struct.unpack("!I", exact(4))
    require(0 < size <= limit, "control record size")
    return parse(exact(size))


def send(sock, obj):
    data = raw(obj)
    require(0 < len(data) <= 4096, "control record size")
    sock.sendall(struct.pack("!I", len(data)) + data)


def credentials(sock):
    return struct.unpack("3i", sock.getsockopt(socket.SOL_SOCKET, socket.SO_PEERCRED, struct.calcsize("3i")))


def socket_path(session):
    # Each container has its own /tmp. Keep the socket out of the evidence TAR.
    return Path(os.environ["TMPDIR"]) / ("s-" + nonce32(session)[:24])


def stage_files(job, stage):
    root = child(job, "stages/" + stage)
    return root, root / "request.json", root / "result.json"


def call(env, ctx):
    stage, session = env["DUPLEX_STAGE"], nonce32(env["DUPLEX_SESSION"])
    job = Path(env["DUPLEX_JOB"])
    out, request, output = stage_files(job, stage)
    require(Path(env["DUPLEX_INPUT"]) == request and Path(env["DUPLEX_OUTPUT"]) == output
            and not request.is_symlink() and not os.path.lexists(output), "invalid or completed stage")
    ctx.guard()
    req = parse(request.read_bytes())
    ctx.deadline = time.monotonic() + req["budget"]["timeout_seconds"]
    fields(req, **ctx.ident)
    fields(req, ticket=env["DUPLEX_TAG"], stage=stage, stage_nonce=nonce32(env["DUPLEX_STAGE_NONCE"]),
           role=env["DUPLEX_ROLE"], session=session, scope="physical")
    require(not os.path.lexists(env["DUPLEX_STOP"]), "stopped before stage dispatch")
    ready = parse((job / "header-ready.json").read_bytes())
    fields(ready, **ctx.ident, scope="physical", stage="endpoint",
           transport="verbs_rc")
    token = dict(session=session, stage=stage, stage_nonce=req["stage_nonce"], request_sha256=file_sha(request))
    # Lost connect/response is terminal too. A second CLI cannot re-open even a never-answered intent.
    put(out / "client-once.json", {**token, "pid":os.getpid(), "birth_ticks":proc_birth(os.getpid())})
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as sock:
        sock.settimeout(ctx.guard())
        sock.connect(str(socket_path(session)))
        pid, uid, _ = credentials(sock)
        require(uid == os.getuid() and pid == ready["pid"] and proc_birth(pid) == ready["birth_ticks"],
                "IPC peer differs from registered header")
        send(sock, token)
        receipt = receive(sock, guard=ctx.guard)
    ctx.guard()
    fields(receipt, **token, ok=True)
    require(not os.path.lexists(env["DUPLEX_STOP"]) and not os.path.lexists(output), "stopped after stage return")
    fields(receipt["evidence"], path="stages/" + stage + "/station-evidence.json")
    evidence = child(job, receipt["evidence"]["path"])
    fields(receipt["evidence"], bytes=evidence.stat().st_size, sha256=file_sha(evidence))
    ctx.guard()
    put(output, {**{k:req[k] for k in ("ticket","role","node","session","stage","stage_nonce","scope")},
                 "evidence":receipt["evidence"]})
