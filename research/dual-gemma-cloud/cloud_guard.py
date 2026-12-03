"""Bound one operator-owned Linux job and its descendants, including detached workers."""
import argparse
import ctypes
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time


def children():
    found = set()
    for path in Path("/proc/self/task").glob("*/children"):
        found.update(int(pid) for pid in path.read_text().split())
    return found


def adopt():
    if not hasattr(os, "pidfd_open") or not hasattr(signal, "pidfd_send_signal"):
        raise RuntimeError("Linux pidfd support is required")
    if ctypes.CDLL(None, use_errno=True).prctl(36, 1, 0, 0, 0):
        raise OSError("cannot establish child subreaper")
    if children():
        raise RuntimeError("guard already owns children")


def settle(root):
    # The private guard owns its one job. Adopt orphaned descendants and address
    # signals to a checked pidfd even if a worker has left the original session.
    until = time.monotonic() + 10
    while children():
        if time.monotonic() >= until:
            raise RuntimeError("owned descendants have not settled")
        for pid in children():
            try:
                fd = os.pidfd_open(pid)
            except ProcessLookupError:
                continue
            try:
                if pid in children():
                    signal.pidfd_send_signal(fd, signal.SIGKILL)
            except ProcessLookupError:
                pass
            finally:
                os.close(fd)
        root.poll()
        while True:
            try:
                if os.waitpid(-1, os.WNOHANG)[0] == 0:
                    break
            except ChildProcessError:
                break
        time.sleep(.025)


def activity(paths):
    """Observe durable receiver writes and byte progress in the task's own log."""
    latest=0
    size=0
    for root in paths:
        candidates=[root] if root.is_file() else root.rglob("*") if root.is_dir() else []
        for path in candidates:
            try:
                if path.is_file():
                    st=path.stat()
                    latest=max(latest,st.st_mtime_ns)
                    size+=st.st_size
            except FileNotFoundError:
                continue
    return latest,size


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seconds", type=float, required=True)
    parser.add_argument("--receipt", type=Path, required=True)
    parser.add_argument("--fixture", action="store_true")
    parser.add_argument("--idle-seconds",type=float)
    parser.add_argument("--progress",action="append",type=Path,default=[])
    parser.add_argument("argv", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    if args.argv[:1] != ["--"] or not args.argv[1:] or args.seconds <= 0:
        raise ValueError("expected positive time limit and an executable after --")
    stopped = []
    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, lambda num, _frame: stopped.append(num))
    start = time.monotonic()
    result = {"status": "GUARD_FAILED", "settled": False, "pid": os.getpid()}
    child = None
    try:
        if sys.platform == "linux":
            adopt()
        elif not args.fixture:
            raise RuntimeError("paid work requires the Linux process guard")
        child = subprocess.Popen(args.argv[1:], stdin=subprocess.DEVNULL,
                                 start_new_session=(sys.platform == "linux"))
        result["child_pid"] = child.pid
        deadline = start + args.seconds
        idle = args.idle_seconds
        if idle is not None and (idle <= 0 or not args.progress):
            raise ValueError("idle deadline requires positive seconds and an owned progress source")
        previous=activity(args.progress) if idle else None
        last=start
        next_check=start
        expired=False
        while child.poll() is None and not stopped and time.monotonic() < deadline:
            now=time.monotonic()
            if idle and now>=next_check:
                actual=activity(args.progress)
                if actual!=previous:
                    last,previous=now,actual
                if now-last>=idle:
                    expired=True
                    break
                next_check=now+min(15.,idle/4)
            time.sleep(min(.1, max(.001, deadline-time.monotonic())))
        if stopped or child.returncode is None:
            result["status"] = "CANCELLED" if stopped else "NO_OBSERVED_PROGRESS" if expired else "TIMEOUT"
            if expired: result["idle_seconds"]=idle
        elif sys.platform == "linux" and children():
            result["status"] = "LEFT_DESCENDANTS"
        else:
            result["status"] = "EXIT"
    except Exception as exc:
        result["error"] = str(exc)
    finally:
        if child is not None:
            try:
                if sys.platform == "linux":
                    settle(child)
                elif child.poll() is None:
                    child.kill()
                result["exit_code"] = child.wait(timeout=3)
                result["settled"] = sys.platform != "linux" or not children()
            except Exception as exc:
                result["cleanup_error"] = str(exc)
        result["wall_seconds"] = time.monotonic()-start
        with args.receipt.open("x", encoding="utf-8") as stream:
            json.dump(result, stream, indent=2, allow_nan=False)
            stream.flush()
            os.fsync(stream.fileno())
    return 0 if result["status"] == "EXIT" and result["settled"] and result["exit_code"] == 0 else 3


if __name__ == "__main__":
    raise SystemExit(main())
