"""Execute one already signed K20 allocation inside the resident pair, without opening an engine."""
from dataclasses import asdict
import json
from pathlib import Path
import re
import socket

from galatea_duplex.link import RegisteredLink
from public_runner.channel import Control
from public_runner.engine import ModelPort
from public_runner.receipts import Journal, put
from ring_inputs import canonical, digest

from .inputs import ARMS, ATTENTION, BOOK, DEVICE, PREFILL, SAMPLE, SCIENCE, require, uid
from .returns import file_sha, project
from .session import Session


def allocation(panel, ticket):
    require(isinstance(ticket,str) and re.fullmatch(r"[a-z0-9][a-z0-9-]{0,95}",ticket), "ticket identity")
    name = panel.meta["panel"]
    session = uid(ticket, "session", name)
    ops, donors = [], {}
    for donor in panel.donors:
        key = uid(ticket, "capture", donor.ref.event_id)
        ops.append(dict(action="capture", ref=asdict(donor.ref), uid=key, nonce=digest(canonical([session, key]))[:32]))
        donors[donor.ref.event_id] = dict(original_utf8_sha256=donor.original["content_sha256"],
                                          source_range=[donor.start, donor.end], source_ids_sha256=digest(canonical(donor.ids)))
    return dict(schema="galatea.k20-device/1", ticket=ticket, panel=name, registration_sha256=BOOK,
                worker_session=session, donor_index_sha256=panel.meta["ring_sources_sha256"],
                donor_schedule={session:dict(context=name, clean=False, ordinal=0, ops=ops)}, donor_metadata={name:dict(donors=donors)},
                device_sha256=DEVICE,ordered_inputs_sha256=panel.meta["ordered_inputs_sha256"],
                science_manifest_sha256=SCIENCE,ring_attention_sha256=ATTENTION,ring_prefill_sha256=PREFILL,
                generation=SAMPLE,arms=list(ARMS),budget=panel.budget())


def verify(panel, raw, expected):
    require(digest(raw)==expected, "other signed allocation")
    plan=allocation(panel,json.loads(raw)["ticket"])
    require(canonical(plan)==raw, "allocation differs from the original fixed panel")
    return plan


def execute(role, panel, raw, pin, model, link, sock, owner_root, guard, *, clock_error_ms, authority):
    plan=verify(panel,raw,pin)
    origin=model.origin
    require(role in ("A","B") and isinstance(link,RegisteredLink) and re.fullmatch("[0-9a-f]{32}",authority),
            "unknown station session or role")
    info=link.transport.info
    if origin=="target":
        require(type(model) is ModelPort and info["backend"]==info["registered_path"]==1 and info["qp_number"]>0
                and model.owner_binding["role"]==role and model.owner_binding["session"]==authority
                and model.owner_binding["ticket"]==plan["ticket"], "unbound physical engine or transport")
    else:
        require(origin=="synthetic" and info["backend"]==2 and info["registered_path"]==0, "wrong execution scope")
    guard()
    log=Journal(owner_root,plan,role,origin)
    ctrl=Control(sock,guard,role,pin)
    session_id = plan["worker_session"]
    opened=False
    s=None
    try:
        hello=dict(ticket=plan["ticket"],checkpoint=model.identity["files_sha256"],origin=origin)
        log.record("admitted",session=session_id,authority=authority,model_identity=model.identity,transport=info,
                   allocation_sha256=pin,owner_binding=getattr(model,"owner_binding",None))
        ctrl.tell("k20_admit",authority,**hello)
        require(ctrl.take("k20_admit",authority)==hello, "different peer allocation or checkpoint")
        model.open(session_id)
        opened=True
        s=Session(panel,model,link,ctrl,log,guard,session_id,clock_error_ms)
        try:
            s.run()
            ctrl.tell("k20_done",session_id,sources=16)
            require(ctrl.take("k20_done",session_id)=={"sources":16}, "peer did not complete retraction")
        finally:
            s.peer.close()
        opened=False
        model.close(complete=True)
        log.record("complete",A_reads=100 if role=="A" else 0,B_captures=16 if role=="B" else 0,
                   returned_retractions=16)
    except BaseException as exc:
        log.record("interrupted",reason=type(exc).__name__,detail=str(exc))
        try:
            sock.shutdown(socket.SHUT_RDWR)
        except OSError:
            pass
        raise
    finally:
        try:
            if opened:
                model.close(complete=False)
        finally:
            log.close()
            if role=="A":
                # This projection also works after hard exit, directly from complete durable lines.
                packet=project(log.root, panel, origin=origin)
                put(log.root/"return.json",packet)
    return log.root


def run_station(business, endpoint, panel, raw):
    """Synchronous callback on Cedar's existing station thread, outside the AsyncLLM loop."""
    ctx=business.ctx
    pin=ctx.issue["k20_allocation_sha256"]
    plan=verify(panel,raw,pin)
    require(ctx.issue["ticket"]==ctx.ident["ticket"]==plan["ticket"] and ctx.ident["role"]==ctx.role
            and ctx.ident["session"]==ctx.session and ctx.pair and ctx.cuda is not None
            and business.attached and business.link.transport is endpoint.bridge and endpoint.control,
            "station, pair or endpoint is not bound")
    # The signed K20 allocation binds its own registration. This station can also carry an A2/A3 registration.
    require(ctx.issue["public_science_sha256"] == SCIENCE and ctx.issue["k20_registration_sha256"] == BOOK, "foreign K20 registration")
    cfg=business.port.engine.vllm_config
    require(cfg.parallel_config.worker_extension_cls=="k20_device.worker.K20Worker"
            and cfg.parallel_config.tensor_parallel_size==1 and cfg.model_config.enforce_eager
            and cfg.model_config.model==cfg.model_config.tokenizer=="/models/gemma"
            and not cfg.cache_config.enable_prefix_caching and cfg.speculative_config is None
            and getattr(cfg,"lora_config",None) is None, "different running engine profile")
    model=ModelPort(business.port,ctx.guard,business.model_identity)
    model.owner_binding=dict(ctx.ident,engine_file_sha256=file_sha(Path(ctx.job)/"public-engine.json"))
    return execute(ctx.role,panel,raw,pin,model,business.link,endpoint.control,Path(ctx.job),ctx.guard,
                   clock_error_ms=ctx.issue["max_clock_error_ms"],authority=ctx.session)
