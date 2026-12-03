"""Run on both registered station threads, with a single precommitted physical directory on each."""
from pathlib import Path
import socket

from galatea_duplex.link import RegisteredLink
from ring_inputs import canonical, digest

from .book import identity, originals, require, sha_file, verify_plan
from .channel import Control
from .engine import ModelPort
from .receipts import Journal
from .scene import Scene


def execute(role, board, raw, expected_sha, model, link, sock, owner_root, guard, *, clock_error_ms, authority):
    allocation = verify_plan(board, raw, expected_sha)
    origin = model.origin
    require(origin in ("target", "synthetic") and role in ("A", "B") and isinstance(link, RegisteredLink),
            "unknown execution scope")
    require(isinstance(authority, str) and len(authority) == 32, "missing dual-host session")
    info = link.transport.info
    if origin == "target":
        require(type(model) is ModelPort and info["backend"] == info["registered_path"] == 1
                and info["qp_number"] > 0, "physical scope requires the target engine and registered verbs endpoint")
    else:
        require(info["backend"] == 2 and info["registered_path"] == 0, "synthetic scope requires explicit CPU transport")
    guard()
    control = Control(sock, guard, role, expected_sha)
    journal = Journal(owner_root, allocation, role, origin)
    try:
        hello = dict(checkpoint=model.identity["files_sha256"], origin=origin, ticket=allocation["ticket"])
        control.tell("admit", authority, **hello)
        require(control.take("admit", authority) == hello, "peer running another model, ticket or transport scope")
        journal.record("admitted", peer_admission=hello, allocation_sha256=expected_sha, booking_session=authority,
                       model_identity=model.identity, transport=info, physical_identity=getattr(model, "owner_binding", None))
        for context in allocation["contexts"]:
            phases = []
            for clean in (False, True):
                phase = Scene(role, context, clean, board, allocation, model, link, control, journal, guard, clock_error_ms)
                phase.run()
                phases.append((phase.session, phase.ingested, phase.surfaces))
                del phase
            dirty, fresh = phases
            if role == "A":
                require(dirty[0] != fresh[0] and board.runs[context]["revoke"] not in fresh[1]
                        and fresh[1] == list(board.history(context, "clean")), "independent clean replay failed")
                journal.record("trace", trace=dict(context=context, revoked_id=board.runs[context]["revoke"],
                               dirty_session=dirty[0], clean_session=fresh[0], dirty_input_sha256=
                               digest(canonical(originals(board, dirty[1]))), clean_replay_ids=fresh[1],
                               clean_replay_sha256=digest(canonical(originals(board, fresh[1]))), surfaces=dirty[2]))
            journal.record("scene_complete", context=context)
        control.tell("finished", authority, contexts=allocation["contexts"][-1], total=len(allocation["contexts"]))
        require(control.take("finished", authority) == {"contexts":allocation["contexts"][-1],
                "total":len(allocation["contexts"])}, "missing peer completion")
        journal.record("phase_complete", ticket=allocation["ticket"])
    except BaseException as e:
        journal.record("interrupted", reason=type(e).__name__, detail=str(e))
        # Wake the peer rather than waiting for a second attempt with the same physical UIDs.
        try:
            sock.shutdown(socket.SHUT_RDWR)
        except OSError:
            pass
        raise
    finally:
        journal.close()


def run_station(business, endpoint, board, allocation_raw):
    """Synchronous resident callback after Cedar's pair admission. Caller executes outside the engine loop."""
    ctx = business.ctx
    pin = ctx.issue["public_allocation_sha256"]
    plan = verify_plan(board, allocation_raw, pin)
    require(ctx.ident["scope"] == "physical" if "scope" in ctx.ident else ctx.pair is not None,
            "missing booked physical pair")
    require(ctx.ident["ticket"] == ctx.issue["ticket"] == plan["ticket"] and business.attached and ctx.pair
            and business.link.transport is endpoint.bridge and endpoint.control and ctx.cuda is not None,
            "station identity, engine or accepted endpoint missing")
    require(ctx.issue["registration_sha256"] == plan["registration_sha256"] and
            ctx.issue["public_science_sha256"] == plan["science_manifest_sha256"], "other board or science contract")
    model = ModelPort(business.port, ctx.guard, business.model_identity)
    require(ctx.ident["session"] == ctx.session and ctx.ident["role"] == ctx.role and ctx.pair,
            "public run differs from current admitted role and session")
    model.owner_binding = dict(ctx.ident, engine_file_sha256=sha_file(Path(ctx.job)/"public-engine.json"))
    return execute(ctx.role, board, allocation_raw, pin, model, business.link, endpoint.control,
                   Path(ctx.job), ctx.guard, clock_error_ms=ctx.issue["max_clock_error_ms"], authority=ctx.session)
