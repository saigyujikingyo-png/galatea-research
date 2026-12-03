"""Verify physical worker observations against the registered tokens, request intent and actual CUDA device."""
from pathlib import Path
import struct
import tarfile

from duplex_contract import GPUS, REGISTRATION, child, digest, fields, gpuh, hexd, need, parse, raw, read_pin

SLOTS = (("raw5","target"), ("event30","target"), ("event30","withdraw"))


def registered_rows():
    path = Path(__file__).resolve().parents[1] / "registration/registration-model-mount.json"
    return parse(read_pin(path, REGISTRATION))["rows"]


def nonnegative_int(value):
    return type(value) is int and value >= 0


def verify_worker(doc, role, intent, row, *, physical, ready=None):
    witness = doc["physical_prefill"]
    admit, first, use = witness["admission"], witness["first_qkv"], witness["consumer"]
    fields(witness, version=1)
    uid, client, nonce = doc["worker_uid"], intent["client_uid"], intent["nonce"]
    fields(doc, client_uid=client, nonce=nonce)
    need(isinstance(client,str) and client and isinstance(uid,str) and
         (uid == client or (uid.startswith(client+"-") and len(uid)>len(client)+1)), "wrong client/worker association")
    n = row["tokens"]
    positions_sha = digest(struct.pack(f"<{n}I", *range(n)))
    fields(admit, site="layer1.self_attn.pre", client_uid=client, worker_uid=uid, native_kv_nonce=nonce, gemma_pilot=nonce,
           n=1, max_tokens=1, scheduled_requests=1, tokens=n, ids_sha256=row["ids_sha256"], positions_sha256=positions_sha,
           bounds=[0,n], computed=0, clock="monotonic_ns")
    need(type(admit["worker_pid"]) is int and admit["worker_pid"]>0, "invalid worker PID")
    device = "cuda:0" if physical else "cpu"
    fields(admit, device=device)
    fields(first, site="layer1.qkv_proj.pre", device=device)
    if physical:
        need(gpuh(admit["device_uuid"])==gpuh(GPUS[role]) and nonnegative_int(first["stream"]), "wrong worker GPU or QKV stream")
    else:
        fields(admit, device_uuid=None); fields(first, stream=None)
    before, qkv = admit["checked_ns"], first["ns"]
    need(nonnegative_int(before) and nonnegative_int(qkv) and before <= qkv, "prefill/first-QKV timing")
    if role=="B":
        need(use is None, "capture contains a mounted consumer")
        return
    need(role=="A" and isinstance(ready,dict), "missing staged worker identity")
    fields(ready, worker_pid=admit["worker_pid"], device=device)
    prior, reads = use["before_qkv"], use["reads"]
    fields(prior, site="layer1.self_attn.pre", layout=ready["layout"], payload_sha256=hexd(ready["payload_sha256"]),
           device=device, stream=first["stream"])
    need(nonnegative_int(prior["ns"]) and before <= prior["ns"] <= qkv, "registration outside first-attention pre-hook")
    depths = list(range(1,31)) if ready["layout"]=="event30" else [6,12,18,24,30]
    names = ["K","V","positions"] if ready["layout"]=="event30" else ["raw","positions"]
    recorded = names if physical else []
    need(len(prior["layers"]) == len(reads) == len(depths), "incomplete worker field coverage")
    time = qkv
    for depth, initial, used in zip(depths, prior["layers"], reads, strict=True):
        fields(initial, layer=depth, fields=names, recorded=recorded)
        fields(used, layer=depth, fields=names, recorded=recorded, device=device)
        need((nonnegative_int(used["stream"]) if physical else used["stream"] is None)
             and nonnegative_int(used["ns"]) and time <= used["ns"], "missing or unordered actual use stream")
        time = used["ns"]


def capture_files(measure, get, *, session, stage_nonce, rows, physical):
    from duplex_contract import TAG
    entries = measure["catalogue"]["captures"]
    specs = measure["worker_originals"]
    need(len(entries)==len(SLOTS) and set(specs)=={layout+"-"+which for layout,which in SLOTS}, "capture worker inventory")
    workers = set()
    for (layout, which), entry in zip(SLOTS, entries, strict=True):
        stem=layout+"-"+which
        docs={}
        for label in ("intent","return"):
            rel="stages/capture/"+stem+"-"+label+".json"
            spec=specs[stem][label]
            data=get(rel)
            fields(spec, path=rel, bytes=len(data), sha256=digest(data))
            docs[label]=parse(data)
        intent, ret=docs["intent"],docs["return"]
        nonce=digest(raw([TAG,session,stage_nonce,"B",layout,which]))[:32]
        client=f"duplex-B-{layout}-{which}-{nonce}"
        fields(intent, ticket=TAG, role="B", session=session, client_uid=client, nonce=nonce, layout=layout,
               **{k:entry[k] for k in ("start","end","ref","sources")})
        fields(entry, uid=ret["worker_uid"], nonce=nonce)
        fields(ret, payload_sha256=entry["sha256"], payload_bytes=entry["bytes"])
        verify_worker(ret,"B",intent,rows[which],physical=physical)
        workers.add(ret["physical_prefill"]["admission"]["worker_pid"])
    need(len(workers)==1, "captures did not use one resident worker")


def stage_capture(job, measure, request):
    capture_files(measure, lambda name: child(job,name).read_bytes(), session=request["session"],
                  stage_nonce=request["stage_nonce"], rows=registered_rows(), physical=True)


def archive_capture(path, outer):
    """Read only small B originals after the complete first TAR was independently hashed."""
    data=outer["data"]
    fields(outer, role="B", action="capture", ok=True, receipt_sha256=digest(raw({k:v for k,v in outer.items() if k!="receipt_sha256"})))
    with tarfile.open(path,"r:") as tar:
        def get(name):
            info=tar.getmember(name)
            need(info.isfile() and 0 < info.size <= 1048576, "missing or oversized worker original")
            return tar.extractfile(info).read()
        proof=get("stages/capture/station-evidence.json")
        fields(data, capture_requests=3, evidence_sha256=digest(proof))
        measure=parse(proof)
        fields(measure,catalogue=data["catalogue"])
        need(get("outer-capture.json")==raw(outer),"different archived B capture receipt")
        capture_files(measure,get,session=outer["session"],stage_nonce=outer["stage_nonce"],rows=registered_rows(),physical=True)
    return measure["worker_originals"]
