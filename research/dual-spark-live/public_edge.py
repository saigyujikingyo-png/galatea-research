"""Edge owner for the booked public rehearsal. One original Core and a warmed resident tower."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
import json
from pathlib import Path
import subprocess
import sys
from threading import Event, Lock
from time import monotonic_ns

from core_link import heard_record
from edge_artifacts import binding, file_digest
from galatea_duplex.contracts import EventRef, SourceRevision
from model.live_look import canonical, digest, look_identity
from realtime_edge import Scope
from resident_vision import LiveEdgeVision, put_once


def put(path, data):
    put_once(path, data)
    return digest(data)


class CoreProcess:
    def __init__(self, node, book, pin, root):
        self.lock = Lock()
        with (root / "core.stderr").open("xb") as log:
            self.child = subprocess.Popen(
                [str(node), "--disable-warning=ExperimentalWarning", str(Path(__file__).with_name("public_core.mjs")),
                 str(book), pin, str(root / "journal")],
                stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log, text=True, bufsize=1)
        try:
            if self.read() != {"ready": True, "book_sha256": pin}:
                raise ValueError("different Core rehearsal")
        except BaseException:
            self.close()
            raise

    def read(self):
        line = self.child.stdout.readline(1 << 17)
        if not line.endswith("\n"):
            raise ValueError("incomplete Core reply")
        return json.loads(line)

    def call(self, op, **fields):
        with self.lock:
            self.child.stdin.write(json.dumps(dict(op=op, **fields), ensure_ascii=False) + "\n")
            self.child.stdin.flush()
            reply = self.read()
            if "error" in reply:
                raise ValueError(reply["error"])
            return reply["value"]

    def close(self):
        with self.lock:
            if self.child.poll() is None:
                try:
                    self.child.stdin.write('{"op":"close"}\n')
                    self.child.stdin.flush()
                except BrokenPipeError:
                    pass
                finally:
                    self.child.stdin.close()
                    try:
                        self.child.wait(timeout=8)
                    except subprocess.TimeoutExpired:
                        self.child.terminate()
                        self.child.wait()
            self.child.stdout.close()


class PublicEdge:
    def __init__(self, book_path, pin, out, weights, *, device, node, booking, guard):
        data = book_path.read_bytes()
        self.book = json.loads(data)
        if (digest(data) != pin or self.book["kind"] != "public-live-look/1"
                or self.book["ticket"] != "native-kv-live-ab-w01-r01"):
            raise ValueError("unregistered public edge input")
        selection = file_digest(weights / "weight-selection.json")
        if selection != "72dacbeea78b500999b567ba3c369408749003b1a2fd4968a95964eb9189622e":
            raise ValueError("different registered public edge weight selection")
        self.out = out
        self.out.mkdir(mode=0o700)
        self.book_sha = pin
        self.guard = guard
        if not guard():
            raise PermissionError("edge host cannot start outside its active booking")
        put(out / "edge-binding.json", canonical(booking))
        task = self.book["live_look"]
        self.core = CoreProcess(node, book_path, pin, out)
        try:
            self.before_warm = self.core.call("tail")
            put(out / "edge-link-ready.json", canonical(dict(book_sha256=pin, core_pid=self.core.child.pid,
                      ticket=self.book["ticket"], ready_ns=monotonic_ns(), clock="monotonic_ns",
                      journal_sequence=self.before_warm, weight_selection_sha256=selection)))
            # Core completed its link echo. No business operation is served before warmup returns.
            self.vision = LiveEdgeVision(weights, out / "vision", device=device, profile=task["profile"],
                                         budgets=task["budgets"], guard=guard)
            self.after_warm = self.core.call("tail")
            if self.after_warm != self.before_warm:
                raise ValueError("public warmup changed the committed journal")
            put(out / "edge-ready.json", canonical(self.ready()))
        except BaseException:
            if hasattr(self, "vision"):
                self.vision.close()
            self.core.close()
            raise
        self.lock = Lock()
        self.withdrawn = Event()
        self.origin = self.expected = None
        self.ref = EventRef(**self.book["ref"])
        self.scope = Scope(self.book["request_id"], self.book["body_id"], self.book["conversation_session"],
                           self.ref.source_id, self.ref.epoch, self.book["consent_revision"],
                           SourceRevision(**self.book["hearing_source"]))

    def ready(self):
        return dict(book_sha256=self.book_sha, kind="ready", ticket=self.book["ticket"],
                    warmup_sha256=digest((self.out / "vision/warmup.json").read_bytes()),
                    edge_link_sha256=digest((self.out / "edge-link-ready.json").read_bytes()),
                    journal_before_warmup=self.before_warm, journal_after_warmup=self.after_warm)

    def lookup(self, ref, expected):
        if (self.withdrawn.is_set() or not self.guard() or self.origin is None
                or ref != asdict(self.ref) or expected != self.expected):
            return None
        row = self.core.call("lookup", ref=ref, look=expected)
        return row if row == self.origin and not self.withdrawn.is_set() and self.guard() else None

    def current(self):
        return self.origin is not None and self.lookup(asdict(self.ref), self.expected) == self.origin

    def observe(self):
        with self.lock:
            if self.withdrawn.is_set() or not self.guard():
                raise PermissionError("public source withdrawn or booking expired")
            put(self.out / "observe-once.json", canonical(dict(request_id=self.scope.request_id, book=self.book_sha)))
            simulated = heard_record(dict(**self.book["hearing"], artifact={"ear": "public synthetic utterance"},
                t_start=99., t_end=100., seq=2, confidence=.95, addressed={"value": "to_her", "confidence": 1.}), True)
            hearing = self.core.call("hear", record=dict(**simulated, iface="edge-perception/0.3"))
            if self.withdrawn.is_set():
                raise PermissionError("public source withdrawn before LOOK")
            command = self.core.call("look")
            if self.withdrawn.is_set():
                raise PermissionError("public source withdrawn before seen")
            event = self.core.call("seen")
            approved = event["approved"]
            expected = look_identity(self.scope, self.ref, approved)
            if (command["nonce"] != expected["nonce"] or expected != event["expected"]
                    or event["origin"]["look_sha256"] != digest(canonical(expected))):
                raise ValueError("different committed public LOOK")
            self.expected, self.origin = expected, event["origin"]
        pin, blob = self.vision.project(self.scope, self.ref, event["wire"], self.current,
            admitted_record=lambda *_: approved, budgets=self.book["live_look"]["budgets"])
        with self.lock:
            if not self.current():
                raise PermissionError("committed public LOOK withdrawn during encoding")
            source = dict(scope=asdict(self.scope), expected_look=expected, committed=self.origin,
                          ref=asdict(self.ref), admitted=approved)
            saved = dict(source_sha256=put(self.out / "source.json", canonical(source)),
                         heard_sha256=put(self.out / "heard.json", canonical(hearing)),
                         edge_receipt_sha256=put(self.out / "edge-receipt.json", canonical(pin)),
                         projection_sha256=put(self.out / "projections.safetensors", blob))
            if saved["projection_sha256"] != pin["sha256"] or not self.current():
                raise PermissionError("public projection lost its source grant")
            artifact = dict(**saved, book_sha256=self.book_sha, ref=asdict(self.ref),
                            journal_sequence=self.core.call("tail"),
                            first_business_sha256=digest((self.vision.out / "first-business.json").read_bytes()))
            put(self.out / "observed.json", canonical(artifact))
            return artifact

    def withdraw(self):
        self.withdrawn.set()
        with self.lock:
            if self.origin is not None:
                row = self.core.call("lookup", ref=asdict(self.ref), look=self.expected)
                if row is not None:
                    self.core.call("withdraw")
                if self.core.call("lookup", ref=asdict(self.ref), look=self.expected) is not None:
                    raise RuntimeError("Core still returns the withdrawn LOOK")
            return {"committed": self.origin is not None, "available": False,
                    "journal_sequence": self.core.call("tail")}

    def close(self):
        self.withdrawn.set()
        try:
            self.core.close()
        finally:
            self.vision.close()


def serve(owner):
    write_lock = Lock()

    def emit(value):
        with write_lock:
            print(json.dumps(value, ensure_ascii=False, allow_nan=False), flush=True)

    def observed(ident, future):
        try:
            value = future.result()
        except Exception as error:
            emit(dict(id=ident, error=f"{type(error).__name__}: {error}"))
        else:
            emit(dict(id=ident, value=value))

    emit(owner.ready())
    started = False
    with ThreadPoolExecutor(max_workers=1, thread_name_prefix="public-look") as work:
        try:
            for line in sys.stdin:
                req = json.loads(line)
                ident, op = req["id"], req["op"]
                try:
                    if op == "observe" and not started:
                        started = True
                        work.submit(owner.observe).add_done_callback(lambda f, i=ident: observed(i, f))
                        continue
                    if op == "lookup":
                        value = owner.lookup(req["ref"], req["look"])
                    elif op == "withdraw":
                        value = owner.withdraw()
                    elif op == "close":
                        break
                    else:
                        raise ValueError("unregistered or repeated public operation")
                    emit(dict(id=ident, value=value))
                except Exception as error:
                    emit(dict(id=ident, error=f"{type(error).__name__}: {error}"))
        finally:
            owner.withdrawn.set()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("book", "weights", "out", "node"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--book-sha256", required=True)
    parser.add_argument("--device", choices=("cpu", "cuda", "cuda:0"), required=True)
    for name in ("issue", "bindings", "central"):
        parser.add_argument("--" + name, type=Path)
    for name in ("issue-sha256", "bindings-sha256"):
        parser.add_argument("--" + name)
    args = parser.parse_args()
    context, live = binding(args, json.loads(args.book.read_bytes()))
    host = PublicEdge(args.book, args.book_sha256, args.out, args.weights, device=args.device, node=args.node,
                      booking=context, guard=live)
    try:
        serve(host)
    finally:
        host.close()
