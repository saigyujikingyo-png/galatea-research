"""Cedar's resident container entry. One engine, one IPC server and one RC link per role."""
import asyncio
import contextlib
import os
from pathlib import Path
import select
import signal
import socket
import sys

BUNDLE = Path(__file__).resolve().parents[1]
IMPORTS = [str(BUNDLE / p) for p in ("", "physical", "science", "kit/channels", "index")]
sys.path[:0] = IMPORTS

from duplex_contract import child, digest, fields, file_sha, parse, proc_birth, put, raw, read_pin
from station.business import Business, job_file
from station.context import Context
from station.endpoint import Endpoint
from station.ipc import credentials, receive, send, socket_path, stage_files
from station.materials import require


def resident_business(ctx, bundle, loop):
    stages = tuple(stage["kind"] for stage in ctx.issue["stages"])
    if "live_look" in ctx.issue or any(kind.startswith("live_") for kind in stages):
        from station.context import has_live_booking

        require(stages == ("live_capture", "live_turn") and has_live_booking(ctx),
                "live stages or model profile differ from the resident ticket")
        if ctx.role == "A":
            from station.live_backend import _LiveBusiness
            return _LiveBusiness(ctx, bundle, loop)
    return Business(ctx, bundle, loop)


def check_register_input(c):
    env = os.environ
    _, src, _ = stage_files(c.job, "register")
    require(env["DUPLEX_STAGE"] == "endpoint" and Path(env["DUPLEX_INPUT"]) == src
            and Path(env["DUPLEX_OUTPUT"]) == c.job / "header-ready.json", "unexpected header entry paths")
    req = parse(read_pin(src, file_sha(c.job / "intent-register.json")))
    fields(req, **c.ident, stage="register", scope="physical", stage_nonce=env["DUPLEX_STAGE_NONCE"], capture=None)
    # Verify Cedar's registration barrier before binding a host socket. Actual claim is by the stage IPC.
    c.claim(req, None, preview=True)
    return req


class Resident:
    def __init__(self, ctx, business, endpoint, local):
        self.ctx, self.business, self.endpoint, self.local = ctx, business, endpoint, local
        self.client = None

    def dispatch(self, token):
        c = self.ctx
        stage = token["stage"]
        require(stage in c.order, "unknown stage")
        out, src, _ = stage_files(c.job, stage)
        payload = read_pin(src, file_sha(child(c.job, "intent-" + stage + ".json")))
        req = parse(payload)
        expected = dict(session=c.session, stage=stage, stage_nonce=req["stage_nonce"], request_sha256=digest(payload))
        require(raw(token) == raw(expected), "IPC differs from independently supplied Cedar request")
        before = len(c.nonces)
        previous_sha = file_sha(stage_files(c.job, c.order[before-1])[2]) if before else None
        c.claim(req, previous_sha)
        kind = req["budget"].get("kind", "register")
        put(out / "station-once.json", {**c.ident, **expected, "pid":os.getpid()})
        if kind in ("register", "capture", "live_capture"):
            fields(req, capture=None)
        if kind in ("capture", "live_capture"):
            # The register barrier proves both resident control listeners are now available.
            self.business.link = self.endpoint.open_link(req, out)
            if kind == "live_capture":
                self.business.control_socket = self.endpoint.control
        report = self.business.run(kind, req, out)
        c.guard()
        proof = {**report, **c.ident, "kind":kind, "stage":stage, "stage_nonce":req["stage_nonce"],
                 "common_until":req["until"], "registration_sha256":self.business.registration_sha}
        require(len(raw(proof)) <= 2**20, "unbounded evidence returned by stage")
        path = out / "station-evidence.json"
        put(path, proof)
        c.guard()
        return {**expected, "ok":True, "evidence":job_file(c.job, path)}

    def serve(self):
        c = self.ctx
        self.local.settimeout(.25)
        while not c.interrupted.is_set() and not os.path.lexists(c.stop):
            c.guard()
            try:
                conn, _ = self.local.accept()
            except TimeoutError:
                continue
            with conn:
                try:
                    conn.settimeout(min(5., c.guard()))
                    pid, uid, _ = credentials(conn)
                    require(uid == os.getuid(), "IPC caller uid")
                    token = receive(conn)
                    require(token["stage"] in c.order, "unbooked client stage")
                    client_file = stage_files(c.job, token["stage"])[0] / "client-once.json"
                    fields(parse(client_file.read_bytes()), **token, pid=pid, birth_ticks=proc_birth(pid))
                    self.client = conn
                    receipt = self.dispatch(token)
                    c.guard()
                    require(not self.lost_client(), "stage client lost before reply")
                    self.client = None
                    send(conn, receipt)
                    c.deadline = None
                except BaseException as exc:
                    with contextlib.suppress(OSError):
                        put(c.job / "station-interrupted.json", {**c.ident, "claimed":dict(c.nonces),
                                                               "outcome":"UNKNOWN", "error":repr(exc)[:1000]})
                        send(conn, {"ok":False, "reason":type(exc).__name__})
                    raise
                finally:
                    self.client = None

    def lost_client(self):
        conn = self.client
        if conn is None or conn.fileno() < 0:
            return False
        poller = select.poll()
        mask = select.POLLRDHUP | select.POLLHUP | select.POLLERR
        poller.register(conn, mask)
        return any(bits & mask for _, bits in poller.poll(0))


async def main():
    c = Context()
    check_register_input(c)
    os.environ.update(PYTHONPATH=os.pathsep.join(IMPORTS), HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
                      VLLM_USE_V2_MODEL_RUNNER="0", VLLM_USAGE_STATS_NO_USAGE_STATS="1",
                      VLLM_HOST_IP="127.0.0.1", MASTER_ADDR="127.0.0.1", GLOO_SOCKET_IFNAME="lo",
                      OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1",
                      XDG_CACHE_HOME="/tmp/.cache", CUDA_CACHE_PATH="/tmp/cuda", TRITON_CACHE_DIR="/tmp/triton",
                      VLLM_CACHE_ROOT="/tmp/vllm")
    loop = asyncio.get_running_loop()
    model = resident_business(c, BUNDLE, loop)
    endpoint = Endpoint(c, BUNDLE)
    local_path = socket_path(c.session)
    try:
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as local:
            local.bind(str(local_path))
            os.chmod(local_path, 0o600)
            local.listen(1)
            resident = Resident(c, model, endpoint, local)
            def interrupt():
                c.interrupted.set()
                try:
                    endpoint.interrupt()
                finally:
                    for operation in tuple(model.active):
                        operation.cancel()
            for sig in (signal.SIGTERM, signal.SIGINT):
                loop.add_signal_handler(sig, interrupt)
            c.guard()
            pid = os.getpid()
            put(Path(os.environ["DUPLEX_OUTPUT"]), {**c.ident, "stage":"endpoint", "scope":"physical",
                                                    "pid":pid, "birth_ticks":proc_birth(pid), "transport":"verbs_rc"})
            task = asyncio.create_task(asyncio.to_thread(resident.serve))
            try:
                while not (await asyncio.wait([task], timeout=.25))[0]:
                    try:
                        c.guard()
                        require(not resident.lost_client(), "stage client disconnected")
                    except Exception:
                        interrupt()
                        break
                await task
            finally:
                for sig in (signal.SIGTERM, signal.SIGINT):
                    loop.remove_signal_handler(sig)
    finally:
        # Do not put the UNIX socket in the first evidence archive (/job).
        try:
            await asyncio.to_thread(model.close_peers)
        finally:
            try:
                close_report = endpoint.close()
                if close_report is not None:
                    put(c.job / "station-link-close.json", {**c.ident, **close_report})
            finally:
                await model.shutdown()


if __name__ == "__main__":
    asyncio.run(main())
