"""CPU integration using the real B index, two bridge peers, their wire parser and capture authority."""
import hashlib
import json

from bridge_index import ArchiveIndex
from galatea_duplex.catalogue import Capture, CaptureAccess
from galatea_duplex.contracts import EventRef, Focus, SourceRevision
from galatea_duplex.peer import Peer
from galatea_duplex.wire import Frame


def transfer(frame):
    buf = bytearray(sum(map(len, frame.parts())))
    assert frame.write_into(buf) == len(buf)
    received = Frame.from_buffer(buf)
    received.verify()
    return received


class CpuMount:
    def __init__(self, ref, payload):
        self.ref = ref
        self.bytes = bytes(payload)
        self.active = False

    def activate(self):
        assert self.bytes and not self.active
        self.active = True

    def discard(self):
        self.active = False
        self.bytes = b""


class CpuReceiver:
    def stage(self, ref, payload):
        return CpuMount(ref, payload)


def reject(fn):
    try:
        fn()
    except ValueError:
        return
    raise AssertionError("a withdrawn or mismatched event was still consumable")


def run():
    x, z = SourceRevision("archive", 3), SourceRevision("warehouse", 8)
    a, b, child, newer = [EventRef(x.source_id, name, version, x.revision) for name,version
                           in (("alpha",1),("beta",1),("child",1),("alpha",2))]
    zref = EventRef(z.source_id, a.event_id, 1, z.revision)
    derived = EventRef(x.source_id, "two-source", 1, x.revision)
    expected = {ref: f"{ref.source_id}/{ref.event_id}/{ref.version}".encode()
                for ref in (a,b,child,newer,zref,derived)}
    captured = dict(expected)
    plans = [(a,(x,),()),(b,(x,),()),(child,(x,),(a,)),(zref,(z,),()),
             (derived,tuple(sorted((x,z))),(a,zref)),(newer,(x,),())]
    rows = [Capture(ref, hashlib.sha256(expected[ref]).hexdigest(), sources, parents)
            for ref,sources,parents in plans]
    clock = [20_000_000_000]
    allow = {x,z}
    def access():
        return CaptureAccess(rows, allows_source=lambda source,rev: SourceRevision(source,rev) in allow,
            allows_event=lambda ref: True, allows_push=lambda ref: False,
            allows_retraction=lambda ref,origin: origin=="B",
            allows_source_withdrawal=lambda source,origin: origin=="B")
    idx = ArchiveIndex("trusted-test", allow.__contains__, captured.get, now_ns=lambda:clock[0])
    expires = clock[0] + 3_000_000_000
    def admit(row):
        idx.register_capture(row.ref, sha256=row.sha256, cues=(row.ref.event_id,"shared-cue"),
                             sources=row.sources, expires_ns=expires, parents=row.parents)
    for entry in rows[:-1]:
        admit(entry)
    args = dict(max_clock_error_ms=0,wall_ms=lambda:clock[0]//1_000_000,monotonic=lambda:clock[0]/1e9)
    left = Peer("A","side-integration",access(),lambda:None,receiver=CpuReceiver(),**args)
    right = Peer("B","side-integration",access(),lambda:None,index=idx,**args)

    def select(ref, cue, extras=(), pinned=True):
        focus = Focus(cue, None, ref.event_id if pinned else None, ref.version if pinned else None,extras)
        req = transfer(left.focus(ref.source_id, ref.epoch, focus, ttl_ms=10_000))
        answer = transfer(right.receive(req))
        assert answer.header.in_reply_to == req.header.message_id
        reject(lambda: idx.select(ref.source_id,ref.epoch,focus,request_id=req.header.message_id,expires_ns=expires))
        return answer
    def attach(answer):
        assert answer.header.kind=="event"
        ready = transfer(left.receive(answer))
        assert ready.header.kind=="ready" and right.receive(ready) is None
        return answer.header.message_id
    def miss(answer):
        assert answer.header.kind=="miss" and left.receive(answer) is None

    ma = attach(select(a,"shared-cue"))
    mb = attach(select(b,"shared-cue"))
    mc = attach(select(child,"child"))
    mz = attach(select(zref,"alpha"))
    miss(select(derived,"two-source"))
    cross = select(derived,"two-source",(z,))
    assert cross.header.sources == tuple(sorted((x,z))) and cross.header.expires_ms==expires//1_000_000
    mdep = attach(cross)
    miss(select(b,"alpha"))
    miss(select(a,"shared-cue",pinned=False))
    late = select(child,"child")
    retired = transfer(right.retract(a,ttl_ms=900))
    assert right.receive(transfer(left.receive(retired))) is None
    for mid in (ma,mc,mdep):
        reject(lambda: left.with_mount(mid, lambda h:h.bytes))
    reject(lambda: left.receive(late))
    assert left.with_mount(mb, lambda h:h.bytes)==expected[b]
    assert left.with_mount(mz, lambda h:h.bytes)==expected[zref]
    admit(rows[-1])
    mnew = attach(select(newer,"alpha"))
    withdrawn = transfer(right.withdraw_source(x,ttl_ms=900))
    assert right.receive(transfer(left.receive(withdrawn))) is None
    for mid in (mnew,mb):
        reject(lambda: left.with_mount(mid, lambda h:h.bytes))
    assert left.with_mount(mz, lambda h:h.bytes)==expected[zref]
    captured[zref]=b"incorrect archive bytes"
    reject(lambda: select(zref,"alpha"))
    captured[zref]=expected[zref]
    clock[0]=expires
    left.expire()
    reject(lambda: left.with_mount(mz, lambda h:h.bytes))
    left.close()
    right.close()
    return {"fixture":"public synthetic bytes; CPU stage", "bound_physical_request_id":True,
            "two_serialized_directions":True, "clipped_archive_deadline":True, "exact_captured_digest":True,
            "pinned_among_equal_clues":True,"two_source_closure_required":True,
            "source_epoch_event_id_namespace":True, "direct_derived_and_late_retracted":True,
            "same_source_sibling_preserved":True,"newer_revision_staged":True,
            "source_withdraw_preserves_independent_source":True,"expired_consumer_rejected":True}


if __name__ == "__main__":
    print(json.dumps(run(), sort_keys=True))
