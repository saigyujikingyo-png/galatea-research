"""One booked pair of control sockets and one persistent registered RoCE connection."""
from concurrent.futures import ThreadPoolExecutor
import ipaddress
import os
from pathlib import Path
import socket
import struct
import time

from duplex_contract import fields, identity, member, put
from station.ipc import receive, send
from station.materials import require


def listener(ip, port):
    require(not ipaddress.IPv4Address(ip).is_unspecified and type(port) is int and 0 < port < 65536,
            "explicit local IPv4 address and port required")
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        s.bind((ip, port))
        s.listen(1)
        return s
    except BaseException:
        s.close()
        raise


def owned_listener(ip, port):
    """Observe the original C listener without consuming its one accept."""
    endpoint = socket.inet_aton(ip)[::-1].hex().upper() + f":{port:04X}"
    with open("/proc/net/tcp") as f:
        inodes = {row[9] for line in f if len(row := line.split()) > 9 and row[1] == endpoint and row[3] == "0A"}
    owners = {f"socket:[{i}]" for i in inodes}
    for fd in Path("/proc/self/fd").iterdir():
        try:
            if os.readlink(fd) in owners:
                return True
        except FileNotFoundError:
            continue
    return False


class Endpoint:
    def __init__(self, ctx, bundle):
        self.ctx, self.bundle = ctx, bundle
        self.site = ctx.issue["nodes"][ctx.role]
        self.peer_site = ctx.issue["nodes"][ctx.other]
        self.config = ctx.issue["station"]
        self.control = self.bridge = None
        self.listener = None
        if ctx.role == "B":
            self.listener = listener(self.site["control_ip"], self.config["header_port"])
        else:
            self.control = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            try:
                self.control.bind((self.site["control_ip"], 0))
            except BaseException:
                self.control.close()
                raise
        self.started = False

    def open_link(self, request, out):
        from galatea_duplex.link import RegisteredLink
        from native.roce_bridge import Bridge

        c = self.ctx
        require(not self.started, "link already claimed")
        self.started = True
        timeout = min(30., c.guard())
        if c.role == "A":
            self.control.settimeout(timeout)
            self.control.connect((self.peer_site["control_ip"], self.config["header_port"]))
        else:
            self.listener.settimeout(.25)
            until = time.monotonic() + timeout
            while self.control is None:
                c.guard()
                if time.monotonic() >= until:
                    raise TimeoutError("header peer did not connect")
                try:
                    self.control, addr = self.listener.accept()
                except TimeoutError:
                    continue
                require(addr[0] == self.peer_site["control_ip"], "unexpected header peer")
        self.control.settimeout(min(30., c.guard()))
        auth = dict(stage_nonce=request["stage_nonce"], until=request["until"], stage=request["stage"])
        sent_ns = time.time_ns()
        sent_mono = time.monotonic_ns()
        send(self.control, {**c.ident, **auth})
        other = receive(self.control)
        fields(other, **identity(c.other, c.pair, c.session, c.issue_sha), **auth)
        # Both headers now retain this connected host socket. No other host control peer can join.
        if self.listener is not None:
            self.listener.close()
        # A peer samples its clock only after receiving our identity. Bound that remote sample
        # between our original send and reply arrival. This is an admission check for TTL.
        sampled = time.time_ns()
        send(self.control, {**auth, "session":c.session, "role":c.role, "utc_ns":sampled})
        echo = receive(self.control)
        end_ns, end_mono = time.time_ns(), time.monotonic_ns()
        fields(echo, **auth, session=c.session, role=c.other)
        remote = echo["utc_ns"]
        require(type(remote) is int and sent_ns <= end_ns, "invalid clock observation")
        lower, upper = remote-end_ns, remote-sent_ns
        bound = c.issue["max_clock_error_ms"] * 1000000
        admitted = -bound <= lower <= upper <= bound and upper-lower <= bound and end_mono-sent_mono <= bound
        clock = dict(sent_utc_ns=sent_ns, peer_utc_ns=remote, received_utc_ns=end_ns,
                     sent_monotonic_ns=sent_mono, received_monotonic_ns=end_mono,
                     offset_interval_ns=[lower,upper], max_clock_error_ms=c.issue["max_clock_error_ms"])
        put(out / "clock-admission.json", {**c.ident, **auth, **clock, "admitted":admitted})
        require(admitted, "observed peer clock and measurement interval exceed the signed TTL allowance")
        path = self.config["library"]
        lib = member(self.bundle, path, c.issue["files"][path])
        with lib.open("rb") as elf:
            ident = elf.read(20)
        require(ident[:6] == b"\x7fELF\x02\x01" and struct.unpack_from("<HH", ident, 16) == (3, 183),
                "the signed verbs library must be an AArch64 ELF64 shared object")
        def open_verbs():
            return Bridge.open(lib, role="listen" if c.role == "A" else "connect", backend="verbs_rc",
                               local_ip=self.site["roce_ip"], peer_ip=self.peer_site["roce_ip"],
                               control_port=self.config["verbs_port"], device=self.site["ib_device"],
                               ib_port=self.site["ib_port"], gid_index=self.site["gid_index"],
                               max_frame=self.config["max_frame"], timeout_ms=min(30000, max(1, int(c.guard()*1000))))
        notice = {**auth, "session":c.session, "state":"verbs-listening"}
        if c.role == "B":
            fields(receive(self.control), **notice)
        c.guard()
        pool = ThreadPoolExecutor(max_workers=1)
        opening = pool.submit(open_verbs)
        try:
            if c.role == "A":
                while not owned_listener(self.site["roce_ip"], self.config["verbs_port"]):
                    if opening.done():
                        opening.result()
                        raise RuntimeError("listener completed before its registered peer")
                    c.guard()
                    time.sleep(.01)
                send(self.control, notice)
            while not opening.done():
                c.guard()
                time.sleep(.025)
            self.bridge = opening.result()
        except BaseException:
            # gb_open has its own finite deadline. Let the caller return UNKNOWN immediately;
            # if the original open races the stop, release exactly the handle it produced.
            def settle_original(future):
                if not future.cancelled() and future.exception() is None:
                    future.result().close(timeout_ms=3000)
            opening.add_done_callback(settle_original)
            raise
        finally:
            pool.shutdown(wait=False)
        info = self.bridge.info
        fields(info, backend=1, registered_path=1)
        require(info["capacity"] == self.config["max_frame"] and info["registered_bytes"] == 2*info["capacity"]+64
                and info["qp_number"] > 0, "expected two registered buffers on the booked RC QP")
        c.guard()
        put(out / "registered-link.json", {**c.ident, "peer":other, "native":info, "clock":clock,
                                           "local_control":self.control.getsockname(),
                                           "remote_control":self.control.getpeername()})
        return RegisteredLink(self.bridge, timeout_ms=30000)

    def interrupt(self):
        if self.control is not None:
            try:
                self.control.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
        if self.bridge is not None:
            self.bridge.shutdown()

    def close(self):
        if self.listener is not None:
            self.listener.close()
        if self.control is not None:
            self.control.close()
        if self.bridge is not None:
            return self.bridge.close(timeout_ms=3000)
