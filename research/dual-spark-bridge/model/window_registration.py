"""Worker-local generation control for registered, re-encoded event30 window members."""
from dataclasses import dataclass, field
from time import monotonic_ns

from galatea_duplex.contracts import EventRef
from galatea_duplex.wire import SHA, check_cache_key
from .payload import require
from .registration import read_binding


@dataclass
class Registration:
    key: object
    nonce: str
    digest: str
    retired: bool = False
    identities: set = field(default_factory=set)


def register_window(session, data):
    from event_index import EventCacheKey

    binding = read_binding(data["binding"])
    ref, nonce = binding.ref, binding.donor_nonce
    digest, uid = data["sha256"], data["worker_uid"]
    until = data["until_ns"]
    key = EventCacheKey(**data["cache_key"])
    check_cache_key(key, ref)
    require(binding.layout == "event30" and isinstance(digest, str) and SHA.fullmatch(digest)
            and isinstance(uid, str) and 0 < len(uid) <= 256 and uid.isascii() and uid.isprintable()
            and uid.strip() == uid and type(until) is int and monotonic_ns() < until,
            "invalid native window registration")
    require(session.weights is not None and key.weight_digest == session.weights.current(),
            "window registration differs from active worker weights")
    require(not any(r == ref for _, r in session.withdrawn)
            and not any(r == ref for _, r in session.registrations), "withdrawn or occupied window member")
    require((ref, nonce, digest) not in session.cancelled_windows, "cancelled window capture")
    old = session.window_registrations.get(ref)
    if old is None:
        require(data["previous"] is None, "missing previous window capture")
        state = Registration(key, nonce, digest)
    else:
        require(old.retired and key == old.key and data["previous"] == [old.nonce, old.digest],
                "wrong retired capture or changed original journal key")
        require(all(uid != u and nonce != n and digest != d for u, n, d in old.identities),
                "reused window capture identity")
        state = old
    state.identities.add((uid, nonce, digest))
    state.nonce, state.digest, state.retired = nonce, digest, False
    session.window_registrations[ref] = state
    session.registrations["event30", ref] = (binding, digest, until)
    return True


def retire_window(session, data):
    """A late retirement of a known older capture cannot dispose of a newer one."""
    ref = EventRef(**data["ref"])
    state = session.window_registrations.get(ref)
    identity = (data["donor_nonce"], data["sha256"])
    known = state is not None and any((nonce, digest) == identity for _, nonce, digest in state.identities)
    if data.get("cancel_unconfirmed") is True:
        nonce, digest = identity
        require(isinstance(nonce, str) and 0 < len(nonce) <= 256 and nonce.isascii()
                and isinstance(digest, str) and SHA.fullmatch(digest), "invalid uncertain capture")
        # Registration may still be in transit. Fence its exact identity whichever RPC arrives first.
        session.cancelled_windows.add((ref, nonce, digest))
    else:
        require(known, "unknown window capture retirement")
    if known and (state.nonce, state.digest) == identity:
        state.retired = True
        session.drop_registration(ref, "event30")
    return True
