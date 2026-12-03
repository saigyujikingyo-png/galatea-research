"""ctypes binding for the explicit verbs_rc or tcp_cpu opaque-frame bridge.

CDLL releases the GIL in blocking calls. One sending thread and one receiving
thread may run concurrently. Borrowed views must never outlive their lease;
derived NumPy/torch/memoryview aliases obey the same ownership rule.
"""

import argparse
import contextlib
import ctypes as C
import hashlib
import json
import threading
import time
import weakref

ABI = 1
MAX_FRAME = 128 * 1024 * 1024
BACKENDS = {"verbs_rc": 1, "tcp_cpu": 2}


class BridgeError(RuntimeError):
    def __init__(self, code, message):
        self.code = code
        super().__init__(message)


class _Config(C.Structure):
    _fields_ = (
        [(k, C.c_uint32) for k in ("abi", "backend", "listen", "timeout_ms")]
        + [(k, C.c_char_p) for k in ("local_ip", "peer_ip", "device")]
        + [(k, C.c_uint32) for k in ("control_port", "ib_port", "gid_index")]
        + [("max_frame", C.c_uint64)]
    )


class _Stats(C.Structure):
    _fields_ = [
        (k, C.c_uint64) for k in ("sequence", "bytes", "transport_ns", "copy_bytes", "copy_ns")
    ] + [("registered_path", C.c_uint32), ("backend", C.c_uint32)]


class _Info(C.Structure):
    _fields_ = [("capacity", C.c_uint64), ("registered_bytes", C.c_uint64)] + [
        (k, C.c_uint32)
        for k in ("backend", "registered_path", "qp_number", "chunk_bytes", "batch_size")
    ]


class _Close(C.Structure):
    _fields_ = [
        (k, C.c_uint32)
        for k in ("qp_destroyed", "cqs_destroyed", "mrs_deregistered", "socket_closed")
    ]


def _dict(obj):
    return {key: getattr(obj, key) for key, _ in obj._fields_}


def _timeout(value):
    if type(value) is not int or not 0 < value <= 3600000:
        raise ValueError("timeout_ms must be 1..3600000")
    return value


def _library(path):
    lib = C.CDLL(str(path))
    ptr, u64, u32 = C.c_void_p, C.c_uint64, C.c_uint32
    signatures = {
        "gb_open": [C.POINTER(_Config), C.POINTER(ptr)],
        "gb_get_info": [ptr, C.POINTER(_Info)],
        "gb_send_acquire": [ptr, C.POINTER(ptr), C.POINTER(u64), C.POINTER(u64)],
        "gb_send_commit": [ptr, u64, u64, u32, C.POINTER(_Stats)],
        "gb_send_cancel": [ptr, u64],
        "gb_send": [ptr, ptr, u64, u32, C.POINTER(_Stats)],
        "gb_recv": [ptr, u32, C.POINTER(ptr), C.POINTER(u64), C.POINTER(u64), C.POINTER(_Stats)],
        "gb_recv_release": [ptr, u64],
        "gb_shutdown": [ptr],
        "gb_close": [ptr, C.POINTER(_Close)],
    }
    for name, args in signatures.items():
        getattr(lib, name).argtypes = args
        getattr(lib, name).restype = C.c_int
    lib.gb_last_error.argtypes = []
    lib.gb_last_error.restype = C.c_char_p
    return lib


def _check(lib, code):
    if code:
        raise BridgeError(code, lib.gb_last_error().decode("utf-8", "replace"))


class Bridge:
    @classmethod
    def open(
        cls,
        library,
        *,
        backend="verbs_rc",
        role,
        local_ip,
        peer_ip,
        control_port,
        device="",
        ib_port=1,
        gid_index=0,
        max_frame=96 * 1024 * 1024,
        timeout_ms=30000,
    ):
        if backend not in BACKENDS or role not in ("listen", "connect"):
            raise ValueError("explicit backend and listen/connect role required")
        if type(max_frame) is not int or not 0 < max_frame <= MAX_FRAME:
            raise ValueError("max_frame must be 1..128 MiB")
        if type(control_port) is not int or not 0 < control_port <= 65535:
            raise ValueError("invalid control port")
        for n in (ib_port, gid_index):
            if type(n) is not int or not 0 <= n <= 255:
                raise ValueError("invalid verbs port or GID index")
        lib = _library(library)
        config = _Config(
            ABI,
            BACKENDS[backend],
            role == "listen",
            _timeout(timeout_ms),
            local_ip.encode("ascii"),
            peer_ip.encode("ascii"),
            device.encode("ascii"),
            control_port,
            ib_port,
            gid_index,
            max_frame,
        )
        handle = C.c_void_p()
        obj = cls()
        obj._lib, obj._handle, obj.timeout_ms = lib, handle, timeout_ms
        obj._life = threading.Condition()
        obj._active, obj._closing, obj.close_report = 0, False, None
        info = _Info()
        try:
            _check(lib, lib.gb_open(C.byref(config), C.byref(handle)))
            _check(lib, lib.gb_get_info(handle, C.byref(info)))
            obj.info = _dict(info)
            return obj
        except BaseException:
            # This also covers a Python interrupt as CDLL returns a live handle.
            if handle.value:
                try:
                    obj.close()
                except BridgeError as cleanup_error:
                    cleanup_error.bridge = obj  # retain the handle for teardown retry
                    raise
            raise

    @contextlib.contextmanager
    def _call(self, *, cleanup=False):
        with self._life:
            if self._handle is None or (self._closing and not cleanup):
                raise BridgeError(3, "bridge is closed or shutting down")
            self._active += 1
            handle = self._handle
        try:
            yield handle
        finally:
            with self._life:
                self._active -= 1
                self._life.notify_all()

    def tx_buffer(self):
        data, capacity, token = C.c_void_p(), C.c_uint64(), C.c_uint64()
        with self._call() as h:
            _check(
                self._lib,
                self._lib.gb_send_acquire(h, C.byref(data), C.byref(capacity), C.byref(token)),
            )
            try:
                return TxBuffer(self, data.value, capacity.value, token.value)
            except BaseException:
                self._lib.gb_send_cancel(h, token)
                raise

    def send(self, data, *, timeout_ms=None):
        """Convenience copy into the persistent TX region; use tx_buffer() to avoid it."""
        timeout = _timeout(self.timeout_ms if timeout_ms is None else timeout_ms)
        view = memoryview(data)
        if not view.c_contiguous:
            raise ValueError("send requires a C-contiguous buffer")
        n = view.nbytes
        if not 0 < n <= self.info["capacity"]:
            raise ValueError("frame outside negotiated capacity")
        staging = 0
        if isinstance(data, bytes):
            owner = C.c_char_p(data)  # original immutable bytes are kept alive across CDLL call
        elif not view.readonly:
            owner = (C.c_ubyte * n).from_buffer(view)
        else:
            raw = view.tobytes()
            owner = C.c_char_p(raw)
            staging = n
        stats = _Stats()
        with self._call() as h:
            _check(
                self._lib,
                self._lib.gb_send(h, C.cast(owner, C.c_void_p), n, timeout, C.byref(stats)),
            )
        return {**_dict(stats), "python_staging_bytes": staging}

    def recv(self, *, timeout_ms=None):
        data, length, token, stats = C.c_void_p(), C.c_uint64(), C.c_uint64(), _Stats()
        with self._call() as h:
            _check(
                self._lib,
                self._lib.gb_recv(
                    h,
                    _timeout(self.timeout_ms if timeout_ms is None else timeout_ms),
                    C.byref(data),
                    C.byref(length),
                    C.byref(token),
                    C.byref(stats),
                ),
            )
            try:
                return ReceivedFrame(self, data.value, length.value, token.value, _dict(stats))
            except BaseException:
                self._lib.gb_recv_release(h, token)
                raise

    def shutdown(self):
        """Cancel local I/O and notify peer; preserves all buffers until close succeeds."""
        with self._life:
            if self._handle is not None:
                self._closing = True
                _check(self._lib, self._lib.gb_shutdown(self._handle))

    def close(self, *, timeout_ms=None):
        deadline = (
            time.monotonic()
            + _timeout(self.timeout_ms if timeout_ms is None else timeout_ms) / 1000
        )
        with self._life:
            if self._handle is None:
                return self.close_report
            self._closing = True
            _check(self._lib, self._lib.gb_shutdown(self._handle))
            while self._active:
                remain = deadline - time.monotonic()
                if remain <= 0:
                    raise BridgeError(
                        2, "close: active native call has not settled; handle retained"
                    )
                self._life.wait(remain)
            if self._handle is None:  # Another closer completed while this one waited.
                return self.close_report
            report = _Close()
            rc = self._lib.gb_close(self._handle, C.byref(report))
            self.close_report = _dict(report)
            _check(self._lib, rc)  # Partial counts are visible, and the handle is retained.
            self._handle = None
            return self.close_report

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()


class _Borrowed:
    def __init__(self, bridge, address, size, token, *, readonly=False):
        self.bridge, self._token = bridge, token
        self.size = size
        array = (C.c_ubyte * size).from_address(address)
        view = memoryview(array).cast("B")
        self.view = view.toreadonly() if readonly else view
        self._view_ref = weakref.ref(self.view)
        self._array_ref = weakref.ref(array)
        self._lock = threading.Lock()

    def _detach_view(self):
        # A tensor can retain the memoryview after releasing its Py_buffer.
        # Slices can retain the exporter without retaining the parent view.
        # Drop only our reference and test both lifetimes before DMA or reuse.
        self.view = None
        if self._view_ref() is not None or self._array_ref() is not None:
            raise BufferError("borrowed buffer aliases remain; drop them before send/release")

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()


class TxBuffer(_Borrowed):
    def send(self, length, *, timeout_ms=None):
        timeout = _timeout(self.bridge.timeout_ms if timeout_ms is None else timeout_ms)
        if type(length) is not int or not 0 < length <= self.size:
            raise ValueError("invalid borrowed frame length")
        with self._lock:
            if self._token is None:
                raise ValueError("TX lease already released")
            stats = _Stats()
            self._detach_view()  # BufferError retains the native lease, without starting DMA.
            with self.bridge._call(cleanup=True) as h:
                try:
                    _check(
                        self.bridge._lib,
                        self.bridge._lib.gb_send_commit(
                            h, self._token, length, timeout, C.byref(stats)
                        ),
                    )
                finally:
                    self.bridge._lib.gb_send_cancel(h, self._token)
                    self._token = None
            return _dict(stats)

    def close(self):
        with self._lock:
            if self._token is not None:
                self._detach_view()
                with self.bridge._call(cleanup=True) as h:
                    _check(self.bridge._lib, self.bridge._lib.gb_send_cancel(h, self._token))
                self._token = None


class ReceivedFrame(_Borrowed):
    def __init__(self, bridge, address, size, token, stats):
        super().__init__(bridge, address, size, token, readonly=True)
        self.stats = stats

    def close(self):
        with self._lock:
            if self._token is not None:
                self._detach_view()
                with self.bridge._call(cleanup=True) as h:
                    try:
                        _check(self.bridge._lib, self.bridge._lib.gb_recv_release(h, self._token))
                    finally:
                        self._token = None


def main():
    parser = argparse.ArgumentParser(
        description="Explicit peer smoke tool; no automatic device discovery/fallback"
    )
    parser.add_argument("--library", required=True)
    parser.add_argument("--backend", choices=BACKENDS, default="verbs_rc")
    parser.add_argument("--role", choices=("listen", "connect"), required=True)
    parser.add_argument("--local-ip", required=True)
    parser.add_argument("--peer-ip", required=True)
    parser.add_argument("--control-port", required=True, type=int)
    parser.add_argument("--device", default="")
    parser.add_argument("--ib-port", default=1, type=int)
    parser.add_argument("--gid-index", default=0, type=int)
    parser.add_argument("--sizes", default="4194304,92274688")
    parser.add_argument("--timeout-ms", default=30000, type=int)
    args = parser.parse_args()
    sizes = [int(x) for x in args.sizes.split(",")]
    if not sizes or any(not 0 < n <= MAX_FRAME for n in sizes):
        parser.error("sizes outside 1..128 MiB")
    bridge = Bridge.open(
        args.library,
        backend=args.backend,
        role=args.role,
        local_ip=args.local_ip,
        peer_ip=args.peer_ip,
        control_port=args.control_port,
        device=args.device,
        ib_port=args.ib_port,
        gid_index=args.gid_index,
        max_frame=max(sizes),
        timeout_ms=args.timeout_ms,
    )
    result = {
        "transport": "verbs_rc" if args.backend == "verbs_rc" else "tcp_cpu_NON_REGISTERED",
        "info": bridge.info,
        "send": [],
        "recv": [],
        "errors": [],
    }

    def sending():
        try:
            cycle = range(256) if args.role == "listen" else range(255, -1, -1)
            block = bytes(cycle) * 4096
            for n in sizes:
                with bridge.tx_buffer() as slot:
                    for start in range(0, n, len(block)):
                        slot.view[start : min(n, start + len(block))] = block[
                            : min(len(block), n - start)
                        ]
                    result["send"].append(slot.send(n))
        except Exception as exc:
            result["errors"].append(repr(exc))
            bridge.shutdown()

    worker = threading.Thread(target=sending)
    worker.start()
    try:
        for n in sizes:
            with bridge.recv() as frame:
                if len(frame.view) != n:
                    raise ValueError("unexpected frame size")
                result["recv"].append(
                    {**frame.stats, "sha256": hashlib.sha256(frame.view).hexdigest()}
                )
    except Exception as exc:
        result["errors"].append(repr(exc))
        bridge.shutdown()
    finally:
        worker.join(args.timeout_ms / 1000 + 1)
        if worker.is_alive():
            raise RuntimeError("sender did not settle; no clearance claimed")
        result["close"] = bridge.close()
    print(json.dumps(result, sort_keys=True))
    if result["errors"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
