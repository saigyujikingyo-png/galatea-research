"""Deliver an admitted CP1 LOOK to a booked B engine as a question-free event30 capture."""

from dataclasses import asdict, replace
from functools import partial
from hashlib import sha256
import json
from pathlib import Path
import re
from uuid import uuid4

from .payload import Binding, require
from galatea_duplex.wire import check_ref


def canonical(value):
    return (json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"),
                       allow_nan=False) + "\n").encode("utf-8")


def digest(raw):
    return sha256(raw).hexdigest()


def check_current(current):
    require(current() is True, "LOOK permission, source or lease expired")


def look_identity(scope, ref, record):
    check_ref(ref)
    require(ref.source_id == scope.source_id and ref.epoch == scope.epoch, "different visual source")
    require(record["kind"] == "look_result" and record["status"] == "seen"
            and record["body_id"] == scope.body_id and record["session"] == scope.session,
            "different CP1 LOOK or body")
    frame = record["frame"]
    identity = {"request_id": scope.request_id, "body_id": scope.body_id, "session": scope.session,
                "ref": asdict(ref), "consent_revision": scope.consent_revision, "seq": record["seq"],
                "action": record["action"], "nonce": record["nonce"], "source": frame["source"],
                "source_epoch": frame["sourceEpoch"], "sample_seq": frame["sampleSeq"]}
    require(all(isinstance(identity[k], str) and identity[k] for k in
                ("request_id", "body_id", "session", "action", "nonce", "source", "source_epoch")),
            "missing LOOK identity")
    require(all(type(identity[k]) is int and identity[k] >= 0 for k in
                ("consent_revision", "seq", "sample_seq")), "invalid LOOK sequence")
    return identity


def render_event(tokenizer, crops):
    """Derive the prefix and suffix on B from its own pinned tokenizer and the two admitted crops."""
    from projected_input import ImagePlacement

    content = [{"type":"image"} for _ in crops]
    rendered = tokenizer.apply_chat_template([{"role":"user","content":content}], tokenize=False,
                                             add_generation_prompt=False, enable_thinking=False)
    lex = tokenizer(rendered, add_special_tokens=False)["input_ids"]
    require(lex == [2, 105, 2364, 107, 258880, 258880, 106, 107] and len(crops) == 2,
            "different image-only LOOK in the qualified Gemma tokenizer")
    ids, placements = [], []
    start = end = None
    for token in lex:
        if token != 258880:
            ids.append(token)
            continue
        crop, tensor = crops[len(placements)]
        if start is None:
            start = len(ids)
        placements.append(ImagePlacement(len(ids), crop.source_sha256))
        ids.extend([255999, *([258880] * tensor.shape[0]), 258882])
        end = len(ids)
    return ids, placements, start, end


async def capture_look(business, tokenizer, *, ref, expected_look, edge_receipt, edge_sha256,
                       blob, sources, current, out, journal=None):
    """The owner supplies the independent control digest and B-local permission/lease check."""
    from projected_input import Crop, ProjectionProfile, rendered_image_request
    from safetensors.torch import load
    from galatea_duplex.contracts import SourceRevision
    from galatea_duplex.wire import source_set
    from .engine import capture_event
    from .projected_merge import control

    from .registration import capture_manifest

    ctx = business.ctx
    ctx.guard()
    check_current(current)
    require(ctx.role == "B" and business.attached and business.client is not None, "expected the attached B engine")
    weights = getattr(business, "weights", None)
    require((journal is None) == (weights is None) and (journal is not None) == ("weight_digest" in ctx.issue),
            "capture has no matching worker generation or committed journal entry")
    keyed = {}
    if journal is not None:
        key = journal["key"]
        require(key.weight_digest == weights.current() == ctx.issue["weight_digest"]
                and key.journal_root == ctx.issue["journal_root"] and (key.event_id, key.version) == (ref.event_id, ref.version),
                "wrong journal or B weight generation before capture")
        keyed = dict(cache_key=asdict(key), occurred_at_ms=journal["occurred_at_ms"],
                     lexical_terms=list(journal["lexical_terms"]), worker_weights=dict(weights.record))
    identity = dict(ctx.ident)
    identity.update(session=ctx.session, role=ctx.role)
    require(identity["ticket"] == ctx.issue["ticket"] and ctx.session, "different resident or ticket")
    for field in ("issue_sha256", "row_sha256", "package_sha256", "lease_sha256"):
        require(re.fullmatch(r"[0-9a-f]{64}", identity[field]) is not None, "unbound B control receipt")
    task = ctx.issue["live_look"]
    profile = ProjectionProfile(**task["profile"])
    model = business.model_identity
    model_sha256 = digest(canonical({"revision":model["revision"],"files":model["files"]}))
    require(model_sha256 == ctx.issue["model_sha256"] == business.materials.registration["model_sha256"],
            "executing B model differs from its signed registration")
    require(tuple(task["budgets"]) == tuple(c["max_soft_tokens"] for c in edge_receipt["crops"]),
            "crop budgets differ from the booked LOOK")
    ticket, session = identity["ticket"], identity["session"]
    check_ref(ref)
    primary = SourceRevision(ref.source_id, ref.epoch)
    closure = source_set(sources, primary)
    require(digest(canonical(edge_receipt)) == edge_sha256 and edge_receipt["look"] == expected_look
            and expected_look["ref"] == asdict(ref) and asdict(profile) == edge_receipt["profile"],
            "edge control receipt differs from the approved LOOK")
    require(type(blob) is bytes and 0 < len(blob) == edge_receipt["bytes"] <= 16 * 1024**2
            and digest(blob) == edge_receipt["sha256"], "edge projection bytes changed")
    tensors = load(blob)
    require(set(tensors) == {"0","1"} and len(edge_receipt["crops"]) == 2, "unexpected projection fields")
    crops = [(Crop(**c), tensors[str(i)]) for i,c in enumerate(edge_receipt["crops"])]
    ids, placements, start, end = render_event(tokenizer, crops)
    nonce, uid = uuid4().hex, "live-look-" + uuid4().hex
    binding = Binding(ref, nonce, "event30", start, end)
    prompt = rendered_image_request(prompt_token_ids=ids, placements=placements, expected=profile,
                                    received=ProjectionProfile(**edge_receipt["profile"]),
                                    scope=digest(canonical([ticket,session,expected_look])),
                                    event_version=digest(canonical(asdict(ref))), crops=crops)
    prompt["cache_salt"] = nonce
    check_current(current)
    # Claim the event version once across process restarts. Its first model outcome may be unknown.
    owner = Path(out) / digest(canonical([ticket, session, asdict(ref)]))
    owner.mkdir(exist_ok=False)
    intent = dict(**identity, **keyed, model_sha256=model_sha256, binding=asdict(binding),
                  client_uid=uid, look=expected_look, edge_receipt_sha256=edge_sha256, sources=[asdict(s) for s in closure],
                  prompt_ids_sha256=digest(canonical(ids)), prompt_tokens=len(ids),
                  source_ids_sha256=digest(canonical(ids[start:end])))
    with (owner/"intent.json").open("xb") as f:
        f.write(canonical(intent))
    check_current(current)
    returned = {}
    plan = control(uid,binding,edge_receipt,edge_sha256,crops)
    try:
        packet = await business.bounded(partial(capture_event, business.client, binding, ids, prompt, uid, returned,
                                               projected_look=plan))
    except BaseException as exc:
        with (owner/"interrupted.json").open("xb") as stream:
            stream.write(canonical({"client_uid":uid, "nonce":nonce, "error_type":type(exc).__name__,
                                    "settlement":"unknown", "published":False}))
        raise
    with (owner/"worker-return.json").open("xb") as stream:
        stream.write(canonical(returned))
    ctx.guard()
    check_current(current)
    require(packet.ref == ref and returned["client_uid"] == uid and returned["nonce"] == nonce
            and returned["payload_sha256"] == packet.sha256 and returned["payload_bytes"] == packet.payload.nbytes,
            "B capture returned a different event")
    if journal is not None:
        require(returned.get("worker_weights") == keyed["worker_weights"] and weights.current() == key.weight_digest,
                "origin worker generation differs from its capture intent")
    manifest = capture_manifest([(binding, packet)], model)
    authority = dict(**intent, worker_uid=returned["worker_uid"], argmax=returned["argmax"],
                     native_manifest_sha256=digest(manifest),
                     payload_sha256=packet.sha256, payload_bytes=packet.payload.nbytes)
    with (owner/"native-manifest.json").open("xb") as f:
        f.write(manifest)
    with (owner/"capture.json").open("xb") as f:
        f.write(canonical(authority))
    check_current(current)
    if journal is not None:
        require(weights.current() == key.weight_digest, "B weights retired before handoff")
        packet = replace(packet, cache_key=key)
    return binding, replace(packet, sources=closure), authority
