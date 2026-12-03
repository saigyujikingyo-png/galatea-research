"""Explicit loopback-only regression. Never selects or opens a verbs device."""

import argparse
import concurrent.futures
import ctypes as C
import hashlib
import importlib.util
import io
import json
import os
from pathlib import Path
import socket
import struct
import subprocess
import sys
import threading
import time
import unittest
from unittest import mock
import warnings

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("roce_bridge", HERE / "roce_bridge.py")
b = importlib.util.module_from_spec(spec)
spec.loader.exec_module(b)
MAGIC = 0x4742524346523031
LIB = None
ARTIFACTS = None
OBSERVED = []


def port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def listening(p):
    until = time.monotonic() + 3
    while time.monotonic() < until:
        lines = Path("/proc/net/tcp").read_text().splitlines()[1:]
        if any(line.split()[1].endswith(f":{p:04X}") and line.split()[3] == "0A" for line in lines):
            return
        time.sleep(0.005)
    raise RuntimeError("local test listener did not start")


def open_one(role, p, cap=96 * 1024**2):
    return b.Bridge.open(
        LIB,
        backend="tcp_cpu",
        role=role,
        local_ip="127.0.0.1",
        peer_ip="127.0.0.1",
        control_port=p,
        max_frame=cap,
        timeout_ms=3000,
    )


def pair(a_cap=96 * 1024**2, b_cap=None):
    p = port()
    with concurrent.futures.ThreadPoolExecutor(1) as pool:
        future = pool.submit(open_one, "listen", p, a_cap)
        listening(p)
        client = open_one("connect", p, a_cap if b_cap is None else b_cap)
        return future.result(4), client


def close_pair(*conns):
    for conn in conns:
        conn.shutdown()
    for conn in conns:
        conn.close()


def exactly(s, n):
    raw = bytearray()
    while len(raw) < n:
        part = s.recv(n - len(raw))
        if not part:
            raise EOFError()
        raw.extend(part)
    return bytes(raw)


def raw_peer(p, *, bad_backend=False):
    s = socket.create_connection(("127.0.0.1", p), timeout=3)
    hello = exactly(s, 80)
    values = bytearray(80)
    struct.pack_into(
        "!QIIQII", values, 0, MAGIC, 1, 1 if bad_backend else 2, 96 * 1024**2, 1024**2, 0
    )
    s.sendall(values)
    if bad_backend:
        return s
    assert struct.unpack_from("!I", hello, 12)[0] == 2
    s.sendall(b"RDY1")
    assert exactly(s, 4) == b"RDY1"
    return s


class BridgeTests(unittest.TestCase):
    def test_duplex_persistent_4_and_88_MiB_copy_and_borrowed(self):
        a, z = pair()
        sizes = [4 * 1024**2, 88 * 1024**2, 33]
        errors = []
        results = []

        def send(conn, value):
            try:
                for n in sizes:
                    with conn.tx_buffer() as tx:
                        block = bytes([value]) * min(n, 1024**2)
                        for start in range(0, n, len(block)):
                            tx.view[start : min(n, start + len(block))] = block[
                                : min(n - start, len(block))
                            ]
                        stats = tx.send(n, timeout_ms=5000)
                        self.assertEqual(stats["copy_bytes"], 0)
                        results.append(stats)
            except BaseException as exc:
                errors.append(exc)
                conn.shutdown()

        def receive(conn, value):
            try:
                for i, n in enumerate(sizes):
                    with conn.recv(timeout_ms=5000) as frame:
                        self.assertEqual(len(frame.view), n)
                        expected = hashlib.sha256()
                        block = bytes([value]) * min(n, 1024**2)
                        for start in range(0, n, len(block)):
                            expected.update(block[: min(n - start, len(block))])
                        self.assertEqual(
                            hashlib.sha256(frame.view).hexdigest(), expected.hexdigest()
                        )
                        self.assertEqual(frame.stats["sequence"], i + 1)
                        self.assertEqual(frame.stats["registered_path"], 0)
                        results.append(frame.stats)
            except BaseException as exc:
                errors.append(exc)
                conn.shutdown()

        threads = [
            threading.Thread(target=f, args=args)
            for f, args in [
                (send, (a, 0xA7)),
                (send, (z, 0x3B)),
                (receive, (a, 0x3B)),
                (receive, (z, 0xA7)),
            ]
        ]
        try:
            for t in threads:
                t.start()
            for t in threads:
                t.join(8)
            self.assertFalse(any(t.is_alive() for t in threads))
            if errors:
                raise errors[0]
            self.assertEqual(len(results), 12)
            OBSERVED.append(
                {"case": "duplex_4_88_MiB", "mode": "tcp_cpu_NON_REGISTERED", "results": results}
            )
        finally:
            close_pair(a, z)

    def test_negotiated_bound_and_convenience_copy(self):
        a, z = pair(4096, 8192)
        try:
            self.assertEqual(a.info["capacity"], 4096)
            self.assertEqual(z.info["capacity"], 4096)
            with self.assertRaises(ValueError):
                a.send(bytes(4097))
            with concurrent.futures.ThreadPoolExecutor(1) as pool:
                future = pool.submit(a.send, b"opaque\0frame")
                with z.recv() as frame:
                    self.assertEqual(bytes(frame.view), b"opaque\0frame")
                stats = future.result(3)
                self.assertEqual(stats["copy_bytes"], 12)
                self.assertEqual(stats["registered_path"], 0)
                self.assertEqual(a.info["registered_bytes"], 0)
        finally:
            close_pair(a, z)

    def test_interrupt_at_open_return_closes_published_handle(self):
        p = port()
        lib = b._library(LIB)
        native_open = lib.gb_open

        def interrupt_on_return(config, handle):
            rc = native_open(config, handle)
            self.assertEqual(rc, 0)
            raise KeyboardInterrupt

        with concurrent.futures.ThreadPoolExecutor(1) as pool:
            server = pool.submit(open_one, "listen", p, 4096)
            listening(p)
            with mock.patch.object(b, "_library", return_value=lib):
                with mock.patch.object(lib, "gb_open", interrupt_on_return):
                    with self.assertRaises(KeyboardInterrupt):
                        open_one("connect", p, 4096)
            peer = server.result(3)
        try:
            with self.assertRaises(b.BridgeError) as error:
                peer.recv(timeout_ms=800)
            self.assertEqual(error.exception.code, 3)
        finally:
            peer.close()

    def test_borrowed_buffer_prevents_free_and_releases_after_shutdown(self):
        a, z = pair(4096)
        with a.tx_buffer() as tx:
            tx.view[:1] = b"q"
            with self.assertRaises(b.BridgeError) as err:
                a.tx_buffer()
            self.assertEqual(err.exception.code, 4)
        with concurrent.futures.ThreadPoolExecutor(1) as pool:
            future = pool.submit(a.send, b"registered ownership")
            frame = z.recv()
            future.result(3)
        with self.assertRaises(b.BridgeError) as err:
            z.recv(timeout_ms=10)
        self.assertEqual(err.exception.code, 4)
        with self.assertRaises(b.BridgeError) as err:
            z.close()
        self.assertEqual(err.exception.code, 4)
        self.assertEqual(bytes(frame.view), b"registered ownership")
        frame.close()
        report = z.close()
        self.assertEqual(report["socket_closed"], 1)
        self.assertEqual(report["mrs_deregistered"], 0)
        a.close()

    def test_derived_alias_blocks_dma_reuse_and_free(self):
        a, z = pair(4096)
        tx = a.tx_buffer()
        tx.view[:4] = b"safe"
        alias = tx.view[:4]
        with self.assertRaises(BufferError):
            tx.send(4)
        with self.assertRaises(b.BridgeError) as err:
            a.tx_buffer()
        self.assertEqual(err.exception.code, 4)
        self.assertEqual(bytes(alias), b"safe")
        alias.release()
        del alias
        with concurrent.futures.ThreadPoolExecutor(1) as pool:
            future = pool.submit(tx.send, 4)
            frame = z.recv()
            future.result(3)
        derived = frame.view[:]
        with self.assertRaises(BufferError):
            frame.close()
        with self.assertRaises(b.BridgeError) as err:
            z.close()
        self.assertEqual(err.exception.code, 4)
        self.assertEqual(bytes(derived), b"safe")
        derived.release()
        del derived
        frame.close()
        close_pair(a, z)

    @unittest.skipUnless(importlib.util.find_spec("torch"), "optional CPU PyTorch")
    def test_direct_torch_frombuffer_retains_tx_and_rx_storage(self):
        import torch

        a, z = pair(4096)
        try:
            tx = a.tx_buffer()
            tensor = torch.frombuffer(tx.view, dtype=torch.uint8)
            tensor[:4].fill_(19)
            with self.assertRaises(BufferError):
                tx.send(4)
            with self.assertRaises(b.BridgeError) as busy:
                a.tx_buffer()
            self.assertEqual(busy.exception.code, 4)
            del tensor
            with concurrent.futures.ThreadPoolExecutor(1) as pool:
                sent = pool.submit(tx.send, 4)
                frame = z.recv()
                sent.result(2)
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", message="The given buffer is not writable")
                tensor = torch.frombuffer(frame.view, dtype=torch.uint8)
            # Close the bridge before calling any alias guard on the frame.
            with self.assertRaises(b.BridgeError) as busy:
                z.close()
            self.assertEqual(busy.exception.code, 4)
            with self.assertRaises(BufferError):
                frame.close()
            self.assertEqual(tensor.tolist(), [19] * 4)
            del tensor
            frame.close()
            OBSERVED.append(
                {
                    "case": "torch_frombuffer_alias",
                    "torch": torch.__version__,
                    "tx_and_rx_retained": True,
                    "close_before_frame_release": busy.exception.code,
                    "device": "cpu",
                }
            )
        finally:
            close_pair(a, z)

    def test_two_process_cli_duplex(self):
        sizes = [4 * 1024**2, 88 * 1024**2]
        p = port()

        def command(role, local, peer):
            return [
                sys.executable,
                "-I",
                "-B",
                str(HERE / "roce_bridge.py"),
                "--library",
                LIB,
                "--backend",
                "tcp_cpu",
                "--role",
                role,
                "--local-ip",
                local,
                "--peer-ip",
                peer,
                "--control-port",
                str(p),
                "--sizes",
                ",".join(map(str, sizes)),
                "--timeout-ms",
                "5000",
            ]

        endpoints = {"listen": ("127.0.0.1", "127.0.0.2"), "connect": ("127.0.0.2", "127.0.0.1")}
        results = {}
        processes = {}
        try:
            for role, addresses in endpoints.items():
                if role == "connect":
                    listening(p)
                processes[role] = subprocess.Popen(
                    command(role, *addresses),
                    cwd=ARTIFACTS,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                )
            for role, process in processes.items():
                stdout, stderr = process.communicate(timeout=12)
                (ARTIFACTS / f"cli-{role}.json").write_bytes(stdout)
                (ARTIFACTS / f"cli-{role}.stderr").write_bytes(stderr)
                self.assertEqual(process.returncode, 0, stderr.decode() + stdout.decode())
                result = json.loads(stdout)
                self.assertEqual(result["transport"], "tcp_cpu_NON_REGISTERED")
                self.assertEqual(result["errors"], [])
                self.assertEqual(result["info"]["registered_bytes"], 0)
                self.assertEqual(result["close"]["socket_closed"], 1)
                for direction in ("send", "recv"):
                    rows = result[direction]
                    self.assertEqual([row["bytes"] for row in rows], sizes)
                    self.assertEqual([row["sequence"] for row in rows], [1, 2])
                    self.assertTrue(
                        all(row["registered_path"] == row["copy_bytes"] == 0 for row in rows)
                    )
                cycle = bytes(range(255, -1, -1) if role == "listen" else range(256))
                block = cycle * 4096
                digests = []
                for size in sizes:
                    expected = hashlib.sha256()
                    for _ in range(size // len(block)):
                        expected.update(block)
                    digests.append(expected.hexdigest())
                self.assertEqual([row["sha256"] for row in result["recv"]], digests)
                results[role] = {
                    "pid": process.pid,
                    "argv": process.args,
                    "exit": process.returncode,
                    "remote_payload_sha256": digests,
                }
        finally:
            for process in processes.values():
                if process.poll() is None:
                    process.kill()
                process.wait()
        self.assertNotEqual(results["listen"]["pid"], results["connect"]["pid"])
        OBSERVED.append({"case": "two_process_duplex", "physical_hosts": 1, "endpoints": results})

    def test_peer_process_exit_wakes_receiver(self):
        p = port()
        child = (
            "import os,sys; sys.path.insert(0,sys.argv[1]); import test_bridge as t; "
            "t.LIB=sys.argv[2]; p=int(sys.argv[3]); t.listening(p); "
            "ep=t.open_one('connect',p,4096); os._exit(19)"
        )
        with subprocess.Popen(
            [sys.executable, "-I", "-B", "-c", child, str(HERE), LIB, str(p)]
        ) as peer:
            listener = open_one("listen", p, 4096)
            try:
                start = time.monotonic()
                with self.assertRaises(b.BridgeError) as closed:
                    listener.recv(timeout_ms=5000)
                elapsed = time.monotonic() - start
                self.assertEqual(closed.exception.code, 3)
                self.assertLess(elapsed, 2)
                self.assertEqual(peer.wait(timeout=2), 19)
            finally:
                report = listener.close()
        OBSERVED.append(
            {
                "case": "abrupt_peer_process_exit",
                "peer_pid": peer.pid,
                "peer_exit": peer.returncode,
                "recv_error": closed.exception.code,
                "recv_wait_seconds": elapsed,
                "deadline_ms": 5000,
                "close": report,
            }
        )

    def test_timeout_poison_and_peer_exit_are_bounded(self):
        a, z = pair(4096)
        begin = time.monotonic()
        with self.assertRaises(b.BridgeError) as err:
            a.recv(timeout_ms=30)
        self.assertEqual(err.exception.code, 2)
        with self.assertRaises(b.BridgeError) as err:
            z.recv(timeout_ms=1000)
        self.assertEqual(err.exception.code, 3)
        self.assertLess(time.monotonic() - begin, 1)
        with self.assertRaises(b.BridgeError):
            a.send(b"no replay")
        close_pair(a, z)

    def test_shutdown_cancels_concurrent_recv_and_waits(self):
        a, z = pair(4096)
        with concurrent.futures.ThreadPoolExecutor(1) as pool:
            future = pool.submit(a.recv, timeout_ms=2000)
            time.sleep(0.02)
            report = a.close(timeout_ms=1000)
            with self.assertRaises(b.BridgeError):
                future.result(1)
        self.assertEqual(report["socket_closed"], 1)
        z.close()

    def test_malformed_delimiter_version_sequence_and_length(self):
        for magic, version, seq, n in [
            (0, 1, 1, 1),
            (MAGIC, 2, 1, 1),
            (MAGIC, 1, 2, 1),
            (MAGIC, 1, 1, 0),
            (MAGIC, 1, 1, 97 * 1024**2),
        ]:
            with self.subTest(magic=magic, version=version, seq=seq, n=n):
                p = port()
                with concurrent.futures.ThreadPoolExecutor(1) as pool:
                    future = pool.submit(open_one, "listen", p)
                    listening(p)
                    raw = raw_peer(p)
                    conn = future.result(3)
                    try:
                        raw.sendall(struct.pack("!QIIQQ", magic, version, 32, seq, n))
                        with self.assertRaises(b.BridgeError) as err:
                            conn.recv(timeout_ms=500)
                        self.assertEqual(err.exception.code, 5)
                    finally:
                        raw.close()
                        conn.close()

    def test_backend_mismatch_does_not_fall_back_or_open_devices(self):
        p = port()
        with concurrent.futures.ThreadPoolExecutor(1) as pool:
            future = pool.submit(open_one, "listen", p)
            listening(p)
            raw = raw_peer(p, bad_backend=True)
            try:
                with self.assertRaises(b.BridgeError) as err:
                    future.result(3)
                self.assertEqual(err.exception.code, 5)
            finally:
                raw.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--library", required=True)
    parser.add_argument("--artifacts", required=True, type=Path)
    args = parser.parse_args()
    LIB = args.library
    ARTIFACTS = args.artifacts
    ARTIFACTS.mkdir(exist_ok=False, parents=True)
    stream = io.StringIO()
    result = unittest.TextTestRunner(stream=stream, verbosity=2).run(
        unittest.defaultTestLoader.loadTestsFromTestCase(BridgeTests)
    )
    (ARTIFACTS / "tests.log").write_text(stream.getvalue())
    receipt = {
        "passed": result.wasSuccessful(),
        "tests": result.testsRun,
        "errors": len(result.errors),
        "failures": len(result.failures),
        "skipped": len(result.skipped),
        "mode": "tcp_cpu_NON_REGISTERED",
        "rdma_devices_opened": 0,
        "observations": OBSERVED,
        "source_sha256": {
            p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in HERE.iterdir()
            if p.is_file()
        },
        "library_sha256": hashlib.sha256(Path(LIB).read_bytes()).hexdigest(),
        "temp": {key: os.environ.get(key) for key in ("TEMP", "TMP", "TMPDIR")},
    }
    (ARTIFACTS / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(stream.getvalue(), end="")
    raise SystemExit(not result.wasSuccessful())
