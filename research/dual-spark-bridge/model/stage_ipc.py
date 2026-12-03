"""Same-UID TP1 staging. Collective RPC authenticates the endpoint identities;
a persistent local channel carries one sealed descriptor per requested transfer.
"""

import array
from contextlib import contextmanager
import fcntl
import hashlib
import json
import mmap
import os
import select
import socket
import stat
import struct
import threading
import time
from uuid import uuid4

from galatea_duplex.wire import MAX_BODY

TIMEOUT = 5
SEALS = fcntl.F_SEAL_WRITE | fcntl.F_SEAL_GROW | fcntl.F_SEAL_SHRINK | fcntl.F_SEAL_SEAL
PREFIX = b"\x00galatea-stage-"
CRED = struct.Struct("=iII")
INT_BYTES = array.array("i").itemsize


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def verify_peer(sock, pid):
    observed_pid, uid, _ = CRED.unpack(
        sock.getsockopt(socket.SOL_SOCKET, socket.SO_PEERCRED, CRED.size)
    )
    check((observed_pid, uid) == (pid, os.geteuid()), "stage IPC peer PID/UID")


def token(meta):
    return hashlib.sha256(
        json.dumps(meta, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("ascii")
    ).digest()


def shutdown(sock):
    try:
        sock.shutdown(socket.SHUT_RDWR)
    except OSError:
        pass


@contextmanager
def sealed_copy(payload):
    """One fresh write from the borrowed frame. No pickle or Python bytes snapshot."""
    check(
        isinstance(payload, memoryview)
        and payload.ndim == payload.itemsize == 1
        and payload.c_contiguous
        and 4 < payload.nbytes <= MAX_BODY,
        "stage byte view",
    )
    fd = os.memfd_create("galatea-stage", os.MFD_CLOEXEC | os.MFD_ALLOW_SEALING)
    try:
        offset = 0
        while offset < payload.nbytes:
            count = os.write(fd, payload[offset:])
            check(count > 0, "short memfd write")
            offset += count
        fcntl.fcntl(fd, fcntl.F_ADD_SEALS, SEALS)
        yield fd
    finally:
        os.close(fd)


class Publisher:
    """Station-owned broker. Offers are scoped to one RPC, including failure."""

    def __init__(self, call):
        self.id = uuid4().hex
        self.lock = threading.Lock()
        self.offers = {}
        self.closed = False
        with socket.socket(socket.AF_UNIX, socket.SOCK_SEQPACKET) as listener:
            listener.settimeout(TIMEOUT)
            listener.bind(PREFIX + self.id.encode("ascii"))
            listener.listen(8)
            pin = call("stage_channel_open", {"channel": self.id, "station_pid": os.getpid()})
            check(pin["channel"] == self.id, "different worker channel")
            self.worker_pid = pin["worker_pid"]
            deadline = time.monotonic() + TIMEOUT
            while True:
                remaining = deadline - time.monotonic()
                check(remaining > 0, "stage worker rendezvous expired")
                listener.settimeout(remaining)
                candidate, _ = listener.accept()
                try:
                    verify_peer(candidate, self.worker_pid)
                except ValueError:
                    candidate.close()
                    continue
                self.sock = candidate
                break
        try:
            self.sock.setblocking(True)
            self.thread = threading.Thread(target=self._serve, name="stage-fd-supply", daemon=True)
            self.thread.start()
        except BaseException:
            self.sock.close()
            raise

    def _serve(self):
        try:
            while True:
                key = self.sock.recv(33)
                if not key:
                    break
                check(len(key) == 32, "stage pull record")
                with self.lock:
                    fd = self.offers.pop(key, None)
                    if fd is None:
                        self.sock.send(b"missing", socket.MSG_DONTWAIT)
                    else:
                        # The offer context cannot close fd during this single sendmsg.
                        count = self.sock.sendmsg(
                            [key],
                            [(socket.SOL_SOCKET, socket.SCM_RIGHTS, array.array("i", [fd]))],
                            socket.MSG_DONTWAIT,
                        )
                        check(count == len(key), "partial stage descriptor")
        except (OSError, ValueError):
            pass
        finally:
            with self.lock:
                self.closed = True
                shutdown(self.sock)
                self.sock.close()

    @contextmanager
    def offer(self, meta, fd):
        key = token(meta)
        with self.lock:
            check(not self.closed and key not in self.offers, "closed or duplicate stage offer")
            self.offers[key] = fd
        try:
            yield
        finally:
            with self.lock:
                self.offers.pop(key, None)

    def close(self):
        with self.lock:
            self.closed = True
            shutdown(self.sock)
        self.thread.join(TIMEOUT)
        check(not self.thread.is_alive(), "stage broker did not stop")


class SealedMapping:
    """A single immutable file, mapped privately for torch's writable-buffer ABI."""

    def __init__(self, fd, length):
        check(fcntl.fcntl(fd, fcntl.F_GET_SEALS) & SEALS == SEALS, "missing memfd seals")
        st = os.fstat(fd)
        check(
            stat.S_ISREG(st.st_mode)
            and type(length) is int
            and 4 < length == st.st_size <= MAX_BODY,
            "sealed file extent",
        )
        self.nbytes = st.st_size
        self.inode = st.st_ino
        self.buffer = mmap.mmap(fd, length, access=mmap.ACCESS_COPY)

    def close(self):
        self.buffer.close()


class WorkerChannel:
    """Only the request/reply on the socket is serialized. Placement is independent."""

    def __init__(self, ident, station_pid, on_disconnect):
        check(type(ident) is str and len(ident) == 32 and uuid_hex(ident), "invalid stage channel")
        self.id = ident
        self.lock = threading.Lock()
        self.dead = threading.Event()
        self.sock = socket.socket(socket.AF_UNIX, socket.SOCK_SEQPACKET)
        try:
            self.sock.settimeout(TIMEOUT)
            self.sock.connect(PREFIX + ident.encode("ascii"))
            verify_peer(self.sock, station_pid)
            self.thread = threading.Thread(
                target=self._watch, args=(on_disconnect,), name="stage-fd-peer", daemon=True
            )
            self.thread.start()
        except BaseException:
            self.sock.close()
            raise

    def _watch(self, on_disconnect):
        try:
            poller = select.poll()
            poller.register(self.sock, select.POLLRDHUP)
            poller.poll()
        finally:
            self.dead.set()
            with self.lock:
                shutdown(self.sock)
                self.sock.close()
            on_disconnect(self)

    @contextmanager
    def mapping(self, meta):
        key = token(meta)
        fds = []
        try:
            with self.lock:
                check(not self.dead.is_set(), "stage station exited")
                try:
                    check(self.sock.send(key) == len(key), "short stage pull")
                    message, controls, flags, _ = self.sock.recvmsg(
                        33, socket.CMSG_SPACE(4 * INT_BYTES), socket.MSG_CMSG_CLOEXEC
                    )
                except BaseException:
                    shutdown(self.sock)
                    raise
                for level, kind, data in controls:
                    if (level, kind) == (socket.SOL_SOCKET, socket.SCM_RIGHTS):
                        rights = array.array("i")
                        rights.frombytes(data[: len(data) - len(data) % INT_BYTES])
                        fds.extend(rights)
                check(
                    message == key
                    and not flags & (socket.MSG_TRUNC | socket.MSG_CTRUNC)
                    and len(controls) == len(fds) == 1,
                    "unmatched stage descriptor",
                )
            packet = SealedMapping(fds[0], meta["payload_bytes"])
        finally:
            for fd in fds:
                os.close(fd)
        try:
            yield packet
        finally:
            packet.close()

    def close(self):
        shutdown(self.sock)
        self.thread.join(TIMEOUT)
        check(not self.thread.is_alive(), "stage worker channel did not stop")


def uuid_hex(value):
    return all(c in "0123456789abcdef" for c in value)
