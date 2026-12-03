"""Faults for the CPU-only stage harness; no target sockets or real models."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import fcntl
import hashlib
import json
import multiprocessing as mp
import os
import socket
import struct
import sys
import threading
import time
from uuid import uuid4


def require(ok, text):
    if not ok:
        raise AssertionError(text)


def rejected(operation, text=""):
    try:
        operation()
    except (EOFError, OSError, KeyError, ValueError, RuntimeError) as exc:
        require(text in str(exc), f"unexpected rejection: {exc!r}, expected {text}")
        return type(exc).__name__ + ": " + str(exc)
    raise AssertionError("unexpected acceptance")


def station_exit(pipe, source):
    sys.path.insert(0, source)
    from model.stage_ipc import Publisher, sealed_copy

    def open_channel(action, data):
        pipe.send(data)
        return pipe.recv()

    publisher = Publisher(open_channel)
    meta = dict(channel=publisher.id, transfer_id=uuid4().hex, payload_bytes=8192)
    with sealed_copy(memoryview(b"r" * 8192)) as fd, publisher.offer(meta, fd):
        pipe.send(meta)
        require(pipe.recv() == "exit now", "wrong test command")
        os._exit(17)


def disconnect_station():
    from model.stage_ipc import WorkerChannel
    from stage_cpu import resources

    before = resources()
    ctx = mp.get_context("spawn")
    ctl, child = ctx.Pipe()
    proc = ctx.Process(target=station_exit, args=(child, sys.path[0]))
    proc.start()
    child.close()
    lost = threading.Event()
    try:
        require(ctl.poll(8), "station startup timeout")
        meta = ctl.recv()
        chan = WorkerChannel(meta["channel"], proc.pid, lambda _: lost.set())
        ctl.send(dict(channel=chan.id, worker_pid=os.getpid()))
        require(ctl.poll(4), "no offer")
        with chan.mapping(ctl.recv()) as packet:
            ctl.send("exit now")
            proc.join(4)
            require(proc.exitcode == 17 and lost.wait(2), "station loss unobserved")
            require(packet.buffer[0] == ord("r"), "mapped lifetime after station death")
        chan.close()
    finally:
        ctl.close()
        if proc.is_alive():
            proc.kill()
            proc.join(2)
    after = resources()
    require(after == before, "station-death FD/map/socket leak")
    return dict(station_exit=proc.exitcode, before=before, after=after)


def run_faults(b, rpc, packets, frame_for):
    from galatea_duplex.wire import Frame, Header
    from model.payload import encoded
    from model.stage_ipc import SEALS, SealedMapping, sealed_copy, verify_peer
    from stage_cpu import resources

    results = {}
    raw_peer, big_peer = b.peers["raw5"], b.peers["event30"]
    receiver = raw_peer.receiver
    binding, payload, digest = packets["raw5", "target"]
    sock, other = socket.socketpair()
    with sock, other:
        results["peer_pid"] = rejected(lambda: verify_peer(sock, os.getpid() + 1), "PID/UID")
    fd = os.memfd_create("galatea-stage-test", os.MFD_CLOEXEC | os.MFD_ALLOW_SEALING)
    try:
        os.write(fd, b"x" * 8192)
        results["unsealed"] = rejected(lambda: SealedMapping(fd, 8192), "seals")
    finally:
        os.close(fd)
    with sealed_copy(memoryview(b"a" * 8192)) as sealed:
        require(fcntl.fcntl(sealed, fcntl.F_GET_SEALS) & SEALS == SEALS, "seal mask")
        results["sealed_write"] = rejected(lambda: os.pwrite(sealed, b"b", 0))
        results["length"] = rejected(lambda: SealedMapping(sealed, 8191), "extent")
    from model.runtime import NativeReceiver

    results["production_rejects_cpu_placement"] = rejected(
        lambda: NativeReceiver("cpu", None), "explicit CUDA"
    )
    provenance = frame_for(b, packets, "raw5")
    false_source = replace(provenance.header.sources[0], revision=2)
    start = len(rpc.messages)
    results["wrong_source_revision"] = rejected(
        lambda: raw_peer.receive(
            Frame(replace(provenance.header, sources=(false_source,)), provenance.payload)
        )
    )
    require(len(rpc.messages) == start, "unauthorized ancestry reached worker")
    wrong = replace(binding.ref, version=2)
    results["wrong_version"] = rejected(lambda: receiver.stage(wrong, payload))
    results["wrong_source"] = rejected(
        lambda: receiver.stage(replace(binding.ref, source_id="other"), payload)
    )
    results["wrong_epoch"] = rejected(
        lambda: receiver.stage(replace(binding.ref, epoch=0), payload)
    )
    results["wrong_registered_digest"] = rejected(
        lambda: receiver.stage(binding.ref, payload, source_digest="0" * 64), "registration"
    )
    changed = bytearray(payload)
    changed[-1] ^= 1
    results["wrong_actual_bytes"] = rejected(
        lambda: receiver.stage(binding.ref, memoryview(changed), source_digest=digest),
        "payload SHA",
    )
    results["wrong_layout"] = rejected(
        lambda: big_peer.receiver.stage(binding.ref, payload), "registration"
    )

    # Even an independently registered SHA for a contradictory segment manifest must fail.
    bad_binding = replace(binding, ref=replace(binding.ref, event_id="segment-test"))
    (header_len,) = struct.unpack_from(">I", payload)
    manifest = json.loads(bytes(payload[4 : 4 + header_len]))
    manifest["binding"]["ref"]["event_id"] = bad_binding.ref.event_id
    manifest["segments"][0]["sha256"] = "5" * 64
    bad_header = encoded(manifest)
    bad = b"".join([struct.pack(">I", len(bad_header)), bad_header, payload[4 + header_len :]])
    bad_sha = hashlib.sha256(bad).hexdigest()
    receiver.register(bad_binding, bad_sha, time.monotonic_ns() + 10_000_000_000)
    results["wrong_segment_after_registered_whole_sha"] = rejected(
        lambda: receiver.stage(bad_binding.ref, memoryview(bad)), "segment manifest"
    )

    saved = receiver.call
    seen = {}

    def swap(action, data):
        if action == "stage_fd":
            seen.update(data)
            return saved(action, dict(data, request_id="wrong-transfer"))
        return saved(action, data)

    receiver.call = swap
    try:
        results["mismatched_control_record"] = rejected(
            lambda: receiver.stage(binding.ref, payload), "unmatched stage descriptor"
        )
    finally:
        receiver.call = saved
    results["late_pull"] = rejected(lambda: saved("stage_fd", seen), "unmatched stage descriptor")

    def corrupt_reply(action, data):
        result = saved(action, data)
        if action == "stage_fd":
            result["ready_receipt"]["stage_request"]["request_id"] = "incorrect-return"
        return result

    receiver.call = corrupt_reply
    try:
        results["wrong_return_identity"] = rejected(
            lambda: receiver.stage(binding.ref, payload), "different stage request"
        )
    finally:
        receiver.call = saved
    require(rpc.call("_resources")["mounts"] == 0, "failed receipt kept a mount")

    def lose_reply(action, data):
        result = saved(action, data)
        if action == "stage_fd":
            raise ConnectionError("CPU fixture dropped published reply")
        return result

    receiver.call = lose_reply
    try:
        results["lost_reply_after_publication"] = rejected(
            lambda: receiver.stage(binding.ref, payload), "dropped published reply"
        )
    finally:
        receiver.call = saved
    require(rpc.call("_resources")["mounts"] == 0, "unclaimed published handle")

    survivor = receiver.stage(binding.ref, payload)
    try:

        def crossed_handle(action, data):
            result = saved(action, data)
            if action == "stage_fd":
                result["handle"] = survivor.handle
            return result

        receiver.call = crossed_handle
        try:
            results["crossed_handle_leaves_other_transfer_live"] = rejected(
                lambda: receiver.stage(binding.ref, payload), "different stage request"
            )
        finally:
            receiver.call = saved
        require(
            set(rpc.call("_pointers")) == {survivor.handle},
            "crossed handle discarded another mount",
        )
    finally:
        survivor.discard()

    with ThreadPoolExecutor(1) as pool:
        delayed = []

        def lose_inflight_reply(action, data):
            if action == "stage_fd":
                delayed.append(pool.submit(saved, action, data))
                require(rpc.call("_paused"), "in-flight descriptor was not mapped")
                raise ConnectionError("CPU fixture interrupted in-flight RPC")
            return saved(action, data)

        rpc.call("_arm_pause")
        receiver.call = lose_inflight_reply
        try:
            results["lost_reply_during_stage"] = rejected(
                lambda: receiver.stage(binding.ref, payload), "interrupted in-flight RPC"
            )
        finally:
            receiver.call = saved
            rpc.call("_resume")
        results["cancelled_publication"] = rejected(
            lambda: delayed[0].result(6), "cancelled before publication"
        )
    resource = rpc.call("_resources")
    require(
        resource["inflight"]
        == resource["mounts"]
        == resource["stage_maps"]
        == resource["stage_fds"]
        == 0,
        "incomplete cleanup after a lost stage reply",
    )

    # Deliver both layouts and overlapping events on the same layout concurrently.
    cases = [
        (big_peer, frame_for(b, packets, "event30", name))
        for name in ("target", "withdraw", "target")
    ]
    gate = threading.Barrier(len(cases))

    def stage(item):
        peer, frame = item
        gate.wait(timeout=5)
        ack = peer.receive(frame)
        handle = peer.with_mount(frame.header.message_id, lambda h: h)
        ready = handle.ready_receipt
        require(
            ack.header.in_reply_to
            == ready["stage_request"]["request_id"]
            == frame.header.message_id
            and ready["payload_sha256"] == frame.header.sha256,
            "crossed identity",
        )
        return handle.handle, ready["stage_request"]["transfer_id"]

    with ThreadPoolExecutor(len(cases)) as pool:
        ids = list(pool.map(stage, cases))
    pointers = rpc.call("_pointers")
    require(
        len({pointers[h] for h, _ in ids}) == len(ids) and len({t for _, t in ids}) == len(ids),
        "shared target allocation or reused transfer",
    )
    for peer, frame in cases:
        peer.release_mount(frame.header.message_id)
    results["concurrent"] = dict(
        handles=[h for h, _ in ids],
        transfers=[t for _, t in ids],
        distinct_live_allocations=len(set(pointers.values())),
    )

    with ThreadPoolExecutor(1) as pool:
        frame = frame_for(b, packets, "event30", "withdraw")
        rpc.call("_arm_pause")
        flight = pool.submit(big_peer.receive, frame)
        require(rpc.call("_paused"), "did not reach mapped verification")
        live = rpc.call("_resources")
        require(
            live["stage_maps"] == 1 and resources()["stage_fds"] == 1,
            "missing real in-flight mapping",
        )
        h = frame.header
        revoke = Header(
            "retract",
            "R2L",
            h.session,
            uuid4().hex,
            None,
            h.source_id,
            h.epoch,
            h.event_id,
            h.version,
            h.expires_ms,
            None,
        )
        try:
            require(
                big_peer.receive(Frame(revoke)).header.kind == "retracted",
                "withdrawal did not commit",
            )
        finally:
            rpc.call("_resume")
        results["inflight_withdrawal"] = dict(error=rejected(lambda: flight.result(6)), live=live)
    empty = rpc.call("_resources")
    require(
        empty["mounts"] == empty["stage_fds"] == empty["stage_maps"] == 0,
        "withdrawal retained staged data",
    )

    # Loss of the local stage channel must not revoke an already activated mount.
    active = frame_for(b, packets, "raw5")
    raw_peer.receive(active)
    with ThreadPoolExecutor(1) as pool:
        rpc.call("_arm_pause")
        flight = pool.submit(raw_peer.receive, frame_for(b, packets, "raw5"))
        require(rpc.call("_paused"), "missing second stage gate")
        receiver._channel.close()
        rpc.call("_resume")
        results["channel_lost_during_stage"] = rejected(lambda: flight.result(6), "disconnected")
    require(
        raw_peer.with_mount(active.header.message_id, lambda h: h.handle) in rpc.call("_pointers"),
        "transport loss revoked an active mount",
    )
    raw_peer.release_mount(active.header.message_id)
    fresh = frame_for(b, packets, "raw5")
    raw_peer.receive(fresh)
    raw_peer.release_mount(fresh.header.message_id)
    results["fresh_request_after_channel_loss"] = True

    # An independent station process exits with a live mapping on the worker side.
    results["station_process_exit"] = disconnect_station()
    with ThreadPoolExecutor(1) as pool:
        rpc.call("_arm_pause")
        flight = pool.submit(raw_peer.receive, frame_for(b, packets, "raw5"))
        require(rpc.call("_paused"), "worker missing from in-flight request")
        begin = time.monotonic_ns()
        rejected(lambda: rpc.call("_exit"))
        results["worker_exit_inflight"] = dict(
            error=rejected(lambda: flight.result(3)), wait_ns=time.monotonic_ns() - begin
        )
    rpc.worker.join(3)
    require(
        rpc.worker.exitcode == 23 and resources()["stage_fds"] == resources()["stage_maps"] == 0,
        "worker exit or station descriptor leak",
    )
    return results
