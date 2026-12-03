"""A's native registration for K/V captured from independently approved event windows."""
from dataclasses import asdict, dataclass
from time import monotonic_ns
import json

from galatea_duplex.catalogue import Capture, CaptureAccess
from galatea_duplex.wire import SHA, check_cache_key, source_set
from galatea_duplex.contracts import SourceRevision
from .payload import require, sha
from .live_look import canonical
from .registration import read_binding
from .worker import RPCReceiver


@dataclass(frozen=True)
class MemberPlan:
    """Computed on A from the current permitted B token window and its original journal rows."""
    window_sha256: str
    start: int
    end: int
    predecessors: tuple

    @classmethod
    def from_window(cls, window, ref, *, original_keys, journal_root, weight_digest):
        pin = window.binding(original_keys, journal_root=journal_root, weight_digest=weight_digest)
        member, = (m for m in window.members if m.ref == ref)
        return cls(pin, member.start, member.end, window.parents_for(ref))


@dataclass
class Qualified:
    binding: object
    digest: str
    plan: MemberPlan
    state: str

    def identity(self):
        return [self.binding.donor_nonce, self.digest]


class WindowReceiver(RPCReceiver):
    """Use on a window-only A Peer. The two authority inputs belong to the local host."""
    def __init__(self, call, *, originals, current_plan):
        super().__init__(call, layout="event30")
        require(isinstance(originals, CaptureAccess) and callable(current_plan), "missing local window authority")
        self.originals = originals
        self.current_plan = current_plan
        self.qualified = {}
        self.attempts = {}

    def _check_origins(self, ref, plan, *, peer=None):
        # The encoded rows can carry information from predecessors even before a
        # withdrawal frame reaches A. Reopen their local grants on every use.
        visible = (ref, *plan.predecessors)
        required = dict.fromkeys(visible)
        for member in visible:
            required.update(dict.fromkeys(self.originals.ancestors(member)))
        for member in required:
            require(self.originals.may_read_event(member), "original event or semantic ancestor withdrawn")
            if peer is not None:
                event = (member.source_id, member.epoch, member.event_id)
                require(member.version > peer._withdrawn.get(event, -1), "original event or semantic ancestor withdrawn")
            for grant in self.originals.records[member].sources:
                require(self.originals.may_read_source(grant.source_id, grant.revision), "original source withdrawn")
                if peer is not None:
                    peer._source(grant.source_id, grant.revision)

    def admits_generation(self, ref, digest):
        row = self.qualified.get(ref)
        if row is None:
            return True
        if row.state != "active" or row.digest != digest:
            return False
        try:
            if self.current_plan(ref) != row.plan:
                return False
            self._check_origins(ref, row.plan)
        except (KeyError, ValueError):
            return False
        return True

    def stage(self, ref, payload):
        row = self.qualified.get(ref)
        require(row is None or self.admits_generation(ref, row.digest), "capture registration unavailable on A")
        return super().stage(ref, payload)

    def invalidate_capture(self, ref, *, event, source):
        """Keep permanent authorization floors separate from a causal-window encoder's inputs."""
        row = self.qualified.get(ref)
        if row is None or ref not in self.originals.records:
            return self.retract(ref)
        intrinsic = (ref, *self.originals.ancestors(ref))
        if event is not None:
            permanent = any(r.source_id == event.source_id and r.epoch == event.epoch
                            and r.event_id == event.event_id and r.version <= event.version for r in intrinsic)
        else:
            require(source is not None, "absent withdrawal cause")
            permanent = any(g.source_id == source.source_id and g.revision <= source.revision
                            for r in intrinsic for g in self.originals.records[r].sources)
        if permanent or row.state == "withdrawn":
            row.state = "withdrawn"
            return self.retract(ref)
        if row.state == "retired":
            return True
        row.state = "unknown"
        require(self.call("retire_window", dict(ref=asdict(ref), donor_nonce=row.binding.donor_nonce,
                                                sha256=row.digest)) is True, "worker retirement unconfirmed")
        row.state = "retired"
        return True

    def _approved(self, peer, ref, key, plan):
        peer.assert_live()
        require(not peer._closed and peer.receiver is self and peer.role == "A"
                and peer._current_weight() == key.weight_digest, "wrong A resident or active weights")
        require(self.originals.records[ref].cache_key == key, "different committed event key")
        self._check_origins(ref, plan, peer=peer)

    def install(self, peer, control_bytes, *, control_sha256, until_ns):
        """Install one B control authenticated on the separate host channel.

        Canonical UTF-8 JSON with a final LF carries session, binding, cache_key, window_sha256,
        worker_uid, sha256 (the packet), parents and sources. A derives the coordinates, lineage,
        current weights and committed identity independently. until_ns uses A's monotonic clock.
        """
        from event_index import EventCacheKey

        require(type(control_bytes) is bytes and len(control_bytes) <= 32768 and sha(control_bytes) == control_sha256,
                "different B control bytes")
        data = json.loads(control_bytes)
        fields = {"session", "binding", "cache_key", "window_sha256", "worker_uid", "sha256", "parents", "sources"}
        require(set(data) == fields and canonical(data) == control_bytes and data["session"] == peer.session,
                "different B control schema or session")
        binding = read_binding(data["binding"])
        ref = binding.ref
        key = EventCacheKey(**data["cache_key"])
        check_cache_key(key, ref)
        uid, digest = data["worker_uid"], data["sha256"]
        require(binding.layout == "event30" and isinstance(digest, str) and SHA.fullmatch(digest)
                and isinstance(uid, str) and 0 < len(uid) <= 256 and uid.isascii() and uid.isprintable()
                and uid.strip() == uid, "invalid B window capture identity")
        with peer._lock:
            plan = self.current_plan(ref)
            require(isinstance(plan, MemberPlan) and SHA.fullmatch(plan.window_sha256)
                    and data["window_sha256"] == plan.window_sha256
                    and binding.start == plan.start and binding.end == plan.end, "different current window or coordinates")
            self._approved(peer, ref, key, plan)
            origin = self.originals.records[ref]
            old_access = peer.access
            require(isinstance(old_access, CaptureAccess), "missing qualified packet catalogue")
            parents = tuple(dict.fromkeys((*origin.parents, *plan.predecessors)))
            sources = set(origin.sources)
            for parent in parents:
                sources.update(old_access.records[parent].sources)
            sources = source_set(tuple(sorted(sources)), SourceRevision(ref.source_id, ref.epoch))
            require(data["parents"] == [asdict(r) for r in parents] and data["sources"] == [asdict(g) for g in sources],
                    "different capture parents or source closure")
            qualified = Capture(ref, data["sha256"], sources, parents, key)
            records = [r for r in old_access.records.values() if r.ref != ref]
            candidate = CaptureAccess([*records, qualified], allows_source=old_access.may_read_source,
                allows_event=old_access._allows_event, allows_push=old_access._allows_push,
                allows_retraction=old_access._allows_retraction,
                allows_source_withdrawal=old_access._allows_source_withdrawal)
            old = self.qualified.get(ref)
            require(old is None or old.state == "retired", "registration already consumed or not retired")
            require(type(until_ns) is int and monotonic_ns() < until_ns, "local registration expired")
            attempts = self.attempts.setdefault(ref, set())
            require(all(uid != u and binding.donor_nonce != n and digest != d for u, n, d in attempts),
                    "window capture was already attempted")
            row = Qualified(binding, digest, plan, "unknown")
            peer.access = candidate
            attempted = False
            acknowledged = False
            try:
                peer._event(ref)
                for grant in sources:
                    peer._source(grant.source_id, grant.revision)
                self.qualified[ref] = row
                attempts.add((uid, binding.donor_nonce, digest))
                attempted = True
                result = self.call("register_window", dict(binding=asdict(binding), cache_key=asdict(key),
                    sha256=row.digest, worker_uid=data["worker_uid"], until_ns=until_ns,
                    previous=None if old is None else old.identity()))
                require(result is True, "native window registration unconfirmed")
                acknowledged = True
                self._approved(peer, ref, key, plan)
                require(monotonic_ns() < until_ns and self.current_plan(ref) == plan, "window changed during registration")
                require(peer.access is candidate and self.qualified.get(ref) is row and row.state == "unknown",
                        "capture invalidated during registration")
                row.state = "active"
                peer._packet(ref, row.digest, sources, key)
                return True
            except BaseException:
                if peer.access is candidate:
                    peer.access = old_access
                if attempted and row.state not in ("withdrawn", "retired"):
                    # A lost RPC reply burns this attempt. A confirmed but no longer authorized
                    # registration can be retired by its exact identity without touching others.
                    row.state = "unknown"
                    require(self.call("retire_window", dict(ref=asdict(ref), donor_nonce=binding.donor_nonce,
                                                           sha256=digest, cancel_unconfirmed=not acknowledged)) is True,
                            "retirement unconfirmed")
                    if acknowledged:
                        row.state = "retired"
                raise
