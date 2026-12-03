"""Register a live LOOK on its B archive and admit its independently delivered control record on A."""

from dataclasses import asdict, replace
import json
from pathlib import Path
from time import monotonic_ns

from bridge_index import ArchiveIndex
from galatea_duplex.catalogue import Capture, CaptureAccess
from galatea_duplex.contracts import SourceRevision
from galatea_duplex.peer import Peer
from galatea_duplex.wire import SHA, source_set

from .live_look import canonical, capture_look, check_current, digest
from .payload import descriptor, encoded, header, require
from .registration import FILES_SHA256, read_binding, read_manifest


def _journal_origin(read_committed, root, ref, expected_look):
    row = read_committed(ref, expected_look)
    require(isinstance(row, dict) and row.get("ref") == asdict(ref)
            and row.get("look_sha256") == digest(canonical(expected_look))
            and row.get("journal_root") == root, "journal selection differs from this LOOK")
    occurred = row["occurred_at_ms"]
    terms = row["lexical_terms"]
    require((occurred is None or type(occurred) is int and 0 <= occurred < 2**53)
            and isinstance(terms, (list, tuple)) and all(isinstance(t, str) and t.strip() for t in terms),
            "invalid committed retrieval metadata")
    sequence = row["journal_seq"]
    require(type(sequence) is int and 0 < sequence < 2**53, "invalid committed journal sequence")
    return sequence, occurred, tuple(terms)


def committed_look(read_committed, issue, weights, ref, expected_look):
    """Use a trusted Core journal selection, independently available to the node owner."""
    from event_index import EventCacheKey
    seq, occurred, terms = _journal_origin(read_committed, issue["journal_root"], ref, expected_look)
    effective = weights.current()
    require(effective == issue["weight_digest"], "effective weights differ from the booking")
    return dict(key=EventCacheKey(issue["journal_root"], ref.event_id, ref.version, seq, effective),
                occurred_at_ms=occurred, lexical_terms=terms)


class CommittedLookReads:
    """Keep only local selectors and their admitted identity. Each use reopens the Core grant."""
    def __init__(self):
        self._entries = {}

    def bind(self, ref, selector, expected_look, journal, until_ns):
        require(ref not in self._entries and callable(selector), "duplicate or missing original LOOK selector")
        key = journal["key"]
        origin = (key.journal_seq, journal["occurred_at_ms"], journal["lexical_terms"])
        self._entries[ref] = (selector, canonical(expected_look), key.journal_root, origin, until_ns)

    def allows(self, ref):
        entry = self._entries.get(ref)
        if entry is None:
            return False
        selector, identity, root, origin, deadline = entry
        if monotonic_ns() >= deadline:
            return False
        try:
            observed = _journal_origin(selector, root, ref, json.loads(identity))
        except Exception:
            # The Core authority may be unavailable, or explicitly withhold this individual event.
            return False
        return observed == origin and self._entries.get(ref) is entry and monotonic_ns() < deadline

    def discard(self, ref):
        self._entries.pop(ref, None)

    def clear(self):
        self._entries.clear()


def same_event(left, right):
    return (left.source_id, left.epoch, left.event_id) == (right.source_id, right.epoch, right.event_id)


class LiveLookArchive(ArchiveIndex):
    """One B resident. LOOKs are encoded independently and retain their actual source grants."""

    def __init__(self, business, *, allows_source, allows_event, allows_push,
                 allows_retraction, allows_source_withdrawal, committed_event=None):
        ctx = business.ctx
        require(ctx.role == "B", "live LOOK archive requires B")
        from .look_resident import checked_profile
        checked_profile(business)
        self.business = business
        self._weights = getattr(business, "weights", None)
        require((self._weights is None) == (committed_event is None)
                and (self._weights is not None) == ("weight_digest" in ctx.issue),
                "bound LOOKs require the local worker and committed journal selector")
        self._committed = committed_event
        self._look_reads = CommittedLookReads() if self._weights is not None else None
        self._packets = {}
        self._allows_event = allows_event
        self._policy = dict(allows_source=allows_source, allows_event=self._available,
                            allows_push=allows_push, allows_retraction=allows_retraction,
                            allows_source_withdrawal=allows_source_withdrawal)
        index_options = {} if self._weights is None else dict(active_weights=self._weights.current,
                                                                journal_root=ctx.issue["journal_root"])
        super().__init__(ctx.session, lambda grant: allows_source(grant.source_id, grant.revision),
                         self._read_packet, **index_options)
        weight_checks = dict(active_weights=self._weights.current, retire_weights=self.retire) if self._weights else {}
        self.peer = Peer("B", ctx.session, CaptureAccess((), **self._policy), ctx.guard, index=self,
                         max_clock_error_ms=ctx.issue["max_clock_error_ms"], **weight_checks)

    def _available(self, ref):
        packet = self._packets.get(ref)
        return (packet is not None and monotonic_ns() < packet.expires_ns and self._allows_event(ref)
                and all(self.peer.access.may_read_source(s.source_id, s.revision) for s in packet.sources)
                and (self._look_reads is None or self._look_reads.allows(ref)))

    def _read_packet(self, ref, cache_key=None):
        with self.peer._lock:
            if not self._available(ref):
                return None
            packet = self._packets[ref]
            if self._weights:
                if cache_key is None or packet.cache_key != cache_key:
                    return None
                return packet if self.peer._current_weight() == cache_key.weight_digest else None
            return packet.payload

    def retire(self):
        super().retire()
        self._packets.clear()
        if self._look_reads is not None:
            self._look_reads.clear()

    def expire(self):
        """Release this archive's references even when nobody is asking for a withdrawn LOOK."""
        with self.peer._lock:
            for ref in tuple(self._packets):
                if not self._available(ref):
                    self.retract(ref)

    def select(self, *args, **kwargs):
        self.expire()
        return super().select(*args, **kwargs)

    def retract(self, ref):
        with self.peer._lock:
            super().retract(ref)
            for other in tuple(self._packets):
                if same_event(other, ref) and other.version <= ref.version:
                    self._packets.pop(other)
                    if self._look_reads is not None:
                        self._look_reads.discard(other)
                    if other != ref:
                        super().retract(other)

    def withdraw_source(self, grant):
        with self.peer._lock:
            super().withdraw_source(grant)
            for ref, packet in tuple(self._packets.items()):
                if any(s.source_id == grant.source_id and s.revision <= grant.revision for s in packet.sources):
                    self._packets.pop(ref)
                    if self._look_reads is not None:
                        self._look_reads.discard(ref)

    async def ingest(self, tokenizer, *, cues, until_ns, **capture_args):
        """Called by the booked B resident after Core and the separate edge control agree."""
        peer = self.peer
        ref, current = capture_args["ref"], capture_args["current"]
        require(type(until_ns) is int and until_ns > monotonic_ns(), "LOOK grant expired")
        self.expire()
        with peer._lock:
            require(not peer._closed and ref not in peer.access.records, "closed B or duplicated capture")
            # A version change goes through the same retract/ACK path as a withdrawal.
            require(not any(same_event(ref, live) for live in self._packets), "prior LOOK version still active")
        journal = None
        if self._weights:
            capture_args["expected_look"] = json.loads(canonical(capture_args["expected_look"]))
            journal = committed_look(self._committed, self.business.ctx.issue, self._weights, ref,
                                     capture_args["expected_look"])
        binding, packet, authority = await capture_look(self.business, tokenizer, journal=journal, **capture_args)
        with peer._lock:
            now = monotonic_ns()
            deadline = min(until_ns, now + int(self.business.ctx.guard() * 1e9))
            remaining_ms = (deadline - now) // 1_000_000
            check_current(current)
            old = peer.access
            require(not peer._closed and remaining_ms > peer.clock_error and ref not in old.records
                    and len(old.records) < peer.max_messages, "capture session expired, duplicate or full")
            require(not any(same_event(ref, live) for live in self._packets), "prior LOOK version still active")
            if journal is not None:
                observed = committed_look(self._committed, self.business.ctx.issue, self._weights, ref,
                                          capture_args["expected_look"])
                require(observed == journal, "source journal changed during capture")
            record = Capture(ref, packet.sha256, packet.sources, cache_key=journal["key"]) if journal else Capture(ref, packet.sha256, packet.sources)
            new = CaptureAccess((*old.records.values(), record), **self._policy)
            self._packets[ref] = replace(packet, expires_ns=deadline)
            peer.access = new
            try:
                if self._look_reads is not None:
                    self._look_reads.bind(ref, self._committed, capture_args["expected_look"], journal, deadline)
                peer._packet(ref, packet.sha256, packet.sources)
                metadata = {} if journal is None else dict(cache_key=journal["key"],
                                                           occurred_at_ms=journal["occurred_at_ms"],
                                                           lexical_terms=journal["lexical_terms"])
                self.register_capture(ref, sha256=packet.sha256, cues=cues, sources=packet.sources,
                                      expires_ns=deadline, **metadata)
                check_current(current)
                peer.assert_live()
                peer._packet(ref, packet.sha256, packet.sources)
                # A receives only a separately authenticated digest of this exact control record.
                expires_ms = peer.wall_ms() + (deadline - monotonic_ns()) // 1_000_000
                control = canonical(dict(capture=authority, expires_ms=expires_ms))
                event_dir = digest(canonical([self.business.ctx.ident["ticket"], peer.session, asdict(ref)]))
                output = Path(capture_args["out"]) / event_dir / "published-control.json"
                with output.open("xb") as stream:
                    stream.write(control)
                check_current(current)
                peer.assert_live()
                peer._packet(ref, packet.sha256, packet.sources)
            except BaseException:
                self.retract(ref)
                peer.access = old
                raise
            return control


def register_remote_look(backend, control, *, control_sha256, b_identity, expected_look,
                         edge_sha256, sources, until_ns, current, committed_event=None):
    """Only the owner of A's independent control channel may call this with its external digest."""
    peer = backend.peer
    ctx = backend.ctx
    ctx.guard()
    check_current(current)
    require(type(control) is bytes and 0 < len(control) <= 32768 and digest(control) == control_sha256,
            "B control bytes differ from independent delivery")
    expected_look = json.loads(canonical(expected_look))
    data = json.loads(control)
    require(canonical(data) == control and set(data) == {"capture", "expires_ms"}, "noncanonical B control")
    row = data["capture"]
    identity_keys = ("ticket", "node", "role", "session", "issue_sha256", "package_sha256", "row_sha256", "lease_sha256")
    require(b_identity["role"] == "B" and b_identity["session"] == ctx.session == peer.session
            and b_identity["ticket"] == ctx.ident["ticket"] and ctx.role == peer.role == "A"
            and all(row[k] == b_identity[k] for k in identity_keys)
            and all(SHA.fullmatch(row[k]) for k in identity_keys[4:])
            and row["issue_sha256"] == ctx.ident["issue_sha256"]
            and row["package_sha256"] == ctx.ident["package_sha256"]
            and row["model_sha256"] == ctx.issue["model_sha256"], "wrong B resident, lease or model")
    binding = read_binding(row["binding"])
    ref = binding.ref
    grants = source_set(sources, SourceRevision(ref.source_id, ref.epoch))
    require(binding.layout == "event30" and row["look"] == expected_look and expected_look["ref"] == asdict(ref)
            and row["edge_receipt_sha256"] == edge_sha256 and SHA.fullmatch(edge_sha256)
            and row["sources"] == [asdict(s) for s in grants], "unapproved LOOK or origins")
    uid, worker_uid = row["client_uid"], row["worker_uid"]
    require(isinstance(uid, str) and uid.startswith("live-look-") and isinstance(worker_uid, str)
            and (worker_uid == uid or worker_uid.startswith(uid + "-"))
            and type(row["prompt_tokens"]) is int and binding.start == 4 and binding.end + 2 == row["prompt_tokens"]
            and type(row["argmax"]) is int and 0 <= row["argmax"] < 262144
            and type(row["payload_bytes"]) is int and row["payload_bytes"] > 0
            and all(SHA.fullmatch(row[k]) for k in ("payload_sha256", "source_ids_sha256", "prompt_ids_sha256")),
            "invalid B native response")
    offset = 0
    entries = []
    for depth, field, shape in binding.segments():
        entry = descriptor(depth, field, shape, offset, "0" * 64)
        entries.append(entry)
        offset += entry["nbytes"]
    require(row["payload_bytes"] == 4 + len(header(binding, entries)) + offset, "capture size differs from binding")
    manifest = encoded(dict(version=1, model_files_sha256=FILES_SHA256,
                            captures=[dict(binding=asdict(binding), sha256=row["payload_sha256"])]))
    read_manifest(manifest, row["native_manifest_sha256"])
    require(type(data["expires_ms"]) is int and type(until_ns) is int, "invalid capture deadline")
    remaining_ms = data["expires_ms"] - peer.wall_ms() - peer.clock_error
    deadline = min(until_ns, monotonic_ns() + remaining_ms * 1_000_000)
    require(deadline > monotonic_ns(), "expired independent capture")
    witness = getattr(peer, "resident_weights", None)
    require((witness is None) == (committed_event is None)
            and (witness is not None) == ("weight_digest" in ctx.issue),
            "A needs its own generation and original journal locator")
    reads = getattr(peer, "committed_look_reads", None)
    require(witness is None or isinstance(reads, CommittedLookReads), "A resident lacks its live LOOK policy")
    if witness is None:
        require("cache_key" not in row, "a journal-bound event needs a bound A")
        record = Capture(ref, row["payload_sha256"], grants)
    else:
        require(peer._active_weights == witness.current, "A needs its own worker observer on this peer")
        local = committed_look(committed_event, ctx.issue, witness, ref, expected_look)
        require(row.get("cache_key") == asdict(local["key"])
                and row.get("occurred_at_ms") == local["occurred_at_ms"]
                and row.get("lexical_terms") == list(local["lexical_terms"])
                and row.get("worker_weights", {}).get("weight_digest") == local["key"].weight_digest,
                "B capture differs from A's independent source or active weights")
        require(row["worker_weights"]["checkpoint_sha256"] == witness.record["checkpoint_sha256"],
                "A and B base checkpoints differ")
        record = Capture(ref, row["payload_sha256"], grants, cache_key=local["key"])
    with peer._lock:
        require(ref not in backend.captures and not peer._closed, "already registered or closed")
        for prior, grant in backend.captures.items():
            if same_event(ref, prior):
                floor = peer._withdrawn.get((prior.source_id, prior.epoch, prior.event_id), -1)
                require(prior.version < ref.version and
                        (prior.version <= floor or grant["until_ns"] <= monotonic_ns()),
                        "prior A capture version is newer or outstanding")
        # The control owner claims once across concurrent RPC calls and resident restarts.
        # The first result can be unknown. A duplicate must not invalidate the first mount.
        claim = backend.out / ("look-registration-" + digest(canonical([peer.session, asdict(ref)])) + ".json")
        with claim.open("xb") as stream:
            stream.write(canonical(dict(ref=asdict(ref), control_sha256=control_sha256)))
        if reads is not None:
            reads.bind(ref, committed_event, expected_look, local, deadline)
        try:
            if ref not in peer.access.records:
                backend.extend_catalogue(record)
            else:
                require(peer.access.records[ref] == record, "conflicting existing capture")
        except BaseException:
            if reads is not None:
                reads.discard(ref)
            raise
    try:
        check_current(current)
        backend.register_capture(binding, record.sha256, worker_uid=worker_uid, sources=grants,
                                 authority_sha256=control_sha256, until_ns=deadline)
        ctx.guard()
        check_current(current)
        with peer._lock:
            if witness is not None:
                require(committed_look(committed_event, ctx.issue, witness, ref, expected_look) == local,
                        "origin journal changed during A registration")
            peer._packet(ref, record.sha256, grants)
    except BaseException:
        with peer._lock:
            if reads is not None:
                reads.discard(ref)
            peer._invalidate(ref)
        raise
    return ref
