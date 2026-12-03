"""Bind the stage to local original bytes; relay only the native LOOK control record."""
import base64
import fcntl
import os
from pathlib import Path
import re
import stat
import tarfile

from duplex_contract import (FIRST, ROLES, TAG, child, digest, fields, file_sha, hexd,
                             member, need, parse, put, raw)

IDENT = ("ticket","role","node","session","issue_sha256","package_sha256","row_sha256","lease_sha256")
CAP = ("capture_intents","worker_returns","published_controls")
LEFT = ("registrations","ready","turn_intents","model_returns","generated_tokens","published_turns","spoken_publications","withdrawals")
RIGHT = ("events_sent","ready_acks","withdrawals")
WORKER = {"checkpoint_sha256","weight_digest","worker_pid","worker_birth_ticks","weight_generation",
          "marker_device","marker_inode"}
LOOK = {"request_id","body_id","session","ref","consent_revision","seq","action","nonce","source",
        "source_epoch","sample_seq"}
CACHE = {"journal_root","event_id","version","journal_seq","weight_digest"}
CONTROL = set(IDENT) | {"cache_key","occurred_at_ms","lexical_terms","worker_weights","model_sha256","binding",
                        "client_uid","look","edge_receipt_sha256","sources","prompt_ids_sha256","prompt_tokens",
                        "source_ids_sha256","worker_uid","argmax","native_manifest_sha256","payload_sha256","payload_bytes"}


def counted(row, keys, issue):
    need(isinstance(row,dict) and set(row)==set(keys),"wrong observed denominators")
    for key in keys:
        limit = issue["requests"]["A"]["max_tokens"] if key=="generated_tokens" else 1
        need(type(row[key]) is int and 0<=row[key]<=limit,"out-of-budget observation "+key)
    return row


def control_body(data, ident, issue):
    need(0<len(data)<=32768,"unbounded B control")
    doc=parse(data)
    need(raw(doc)==data and set(doc)=={"capture","expires_ms"} and type(doc["expires_ms"]) is int,
         "noncanonical B publication")
    row=doc["capture"]
    need(set(row)==CONTROL and set(row["worker_weights"])==WORKER and set(row["look"])==LOOK
         and set(row["cache_key"])==CACHE,"different B control schema")
    fields(row,**{k:ident[k] for k in IDENT})
    fields(row,role="B",model_sha256=issue["model_sha256"])
    ref=issue["public_ref"]
    binding=row["binding"]
    need(set(binding)=={"layout","start","end","ref","donor_nonce"} and set(ref)=={"source_id","epoch","event_id","version"},
         "different event binding")
    fields(binding,layout="event30",ref=ref)
    fields(row["look"],ref=ref)
    fields(row["cache_key"],event_id=ref["event_id"],version=ref["version"],journal_root=issue["journal_root"],
           weight_digest=issue["weight_digest"])
    fields(row["worker_weights"],weight_digest=issue["weight_digest"],checkpoint_sha256="b2099a4ebc145ba508a125c9eea2b58cf71c358d27f49ffea4a2dab83a772be5")
    sources=row["sources"]
    need(isinstance(sources,list) and sources and all(set(s)=={"source_id","revision"} and
         isinstance(s["source_id"],str) and type(s["revision"]) is int for s in sources)
         and {"source_id":ref["source_id"],"revision":ref["epoch"]} in sources,"unbound public source")
    need(all(isinstance(t,str) for t in row["lexical_terms"]) and isinstance(row["lexical_terms"],list),
         "wrong lexical metadata")
    for k in ("payload_sha256","native_manifest_sha256","edge_receipt_sha256","source_ids_sha256","prompt_ids_sha256"):
        hexd(row[k])
    client=row["client_uid"]; worker=row["worker_uid"]
    need(isinstance(client,str) and client.startswith("live-look-") and isinstance(worker,str)
         and (worker==client or worker.startswith(client+"-") and len(worker)>len(client)+1)
         and re.fullmatch("[a-f0-9]{32}",binding["donor_nonce"]),"native B request identity")
    need(type(row["payload_bytes"]) is int and row["payload_bytes"]>0 and binding["start"]==4 and
         type(binding["end"]) is int and binding["end"]>4 and binding["end"]+2==row["prompt_tokens"],
         "invalid native capture extent")
    return row


def capture_authority(acks, issue):
    """Called after the two independent lease-bound ACKs have passed certificate()."""
    need(set(acks)==set(ROLES),"incomplete capture authority")
    for role in ROLES:
        ack=acks[role]
        fields(ack,action="live_capture",role=role,ticket=TAG,ok=True,session=acks["B"]["session"],
               stage_nonce=acks["B"]["stage_nonce"])
        fields(ack,receipt_sha256=digest(raw({k:v for k,v in ack.items() if k!="receipt_sha256"})))
        expected=set(IDENT)|{"scope","ok","action","stage_nonce","data","receipt_sha256"}
        need(set(ack)==expected,"unexpected control-channel field")
        brief=ack["data"]
        keys={"kind","counts","outcome","public_live_book_sha256","result_sha256","evidence_sha256","originals_sha256"}
        if role=="A": keys.add("edge_receipt_sha256")
        if role=="B" and brief["outcome"]=="captured": keys.update(("control_b64","control_sha256"))
        need(set(brief)==keys,"unexpected capture reply")
        fields(brief,kind="live_capture",public_live_book_sha256=issue["public_live_book_sha256"])
        for k in ("result_sha256","evidence_sha256","originals_sha256"): hexd(brief[k])
        count=counted(brief["counts"],CAP,issue)
        i,w,p=(count[k] for k in CAP)
        need(i>=w>=p,"capture provenance counts")
        if role=="A":
            need(i==0 and brief["outcome"]=="idle","unexpected A capture")
        else:
            need(brief["outcome"]==("captured" if p else "no_event"),"B capture outcome")
    b=acks["B"]["data"]
    checksum=b.get("control_sha256")
    if checksum is not None:
        need(isinstance(b["control_b64"],str) and len(b["control_b64"])<=43692,"oversized encoded B control")
        data=base64.b64decode(b["control_b64"],validate=True)
        need(digest(data)==hexd(checksum),"B control digest differs")
        row=control_body(data,acks["B"],issue)
        fields(acks["A"]["data"],edge_receipt_sha256=row["edge_receipt_sha256"])
    return {"acks":acks,"control_sha256":checksum}


def check_turn(acks, authority, issue):
    need(authority and authority["control_sha256"],"unpublished LOOK")
    for role,keys in (("A",LEFT),("B",RIGHT)):
        brief=acks[role]["data"]
        fields(brief,kind="live_turn",outcome="observed",control_sha256=authority["control_sha256"],
               public_live_book_sha256=issue["public_live_book_sha256"])
        counted(brief["counts"],keys,issue)
    for key in ("event","ready"):
        left,right=(acks[r]["data"]["link_ids"][key] for r in ROLES)
        if left is not None and right is not None: need(left==right,"different peer "+key+" message")
    # Both completed a whole observation. A sent READY or revoke ACK is distinct from B observing it.
    a,b=(acks[r]["data"]["counts"] for r in ROLES)
    need(a["ready"]<=b["events_sent"] and b["ready_acks"]<=a["ready"],"cross-node causal counts")


def original_files(job, specs):
    need(isinstance(specs,dict) and "observation" in specs,"missing local observations")
    paths={}
    for label,spec in specs.items():
        need(isinstance(label,str) and len(label)<=64 and set(spec)=={"path","bytes","sha256"}
             and type(spec["bytes"]) is int and spec["bytes"]>0,"invalid raw artifact pin")
        paths[label]=member(job,spec["path"],spec)
    return paths


def required(paths, keys):
    need(set(keys)<=paths.keys(),"missing local evidence: "+str(sorted(set(keys)-paths.keys())))


def capture_files(role, m, paths, issue, ident):
    count=counted(m["counts"],CAP,issue)
    intents,workers,published=(count[k] for k in CAP)
    need(intents>=workers>=published,"noncausal capture counts")
    if role=="A":
        need(intents==0 and m["outcome"]=="idle","wrong A capture denominator")
        local=m.get("edge_receipt_sha256")
        if local is not None:
            required(paths,("edge_pin",))
            pin=parse(paths["edge_pin"].read_bytes())
            fields(pin,ref=issue["public_ref"],edge_receipt_sha256=hexd(local),journal_root=issue["journal_root"])
        return {"edge_receipt_sha256":local}
    need(m["outcome"]==("captured" if published else "no_event"),"unsettled B observation")
    if not published:
        observation=parse(paths["observation"].read_bytes())
        fields(observation,settlement="known")
        need("control" not in paths and isinstance(observation.get("reason"),str) and bool(observation["reason"].strip()),
             "missing terminal observation or contradictory publication")
    if intents:
        required(paths,("intent","edge","source"))
        intent=parse(paths["intent"].read_bytes())
        fields(intent,**ident,model_sha256=issue["model_sha256"],edge_receipt_sha256=file_sha(paths["edge"]))
        fields(intent["binding"],ref=issue["public_ref"],layout="event30")
        source=parse(paths["source"].read_bytes())
        fields(source,ref=issue["public_ref"],journal_root=issue["journal_root"],look_sha256=digest(raw(intent["look"])),
               journal_seq=intent["cache_key"]["journal_seq"],occurred_at_ms=intent["occurred_at_ms"],
               lexical_terms=intent["lexical_terms"])
        edge=parse(paths["edge"].read_bytes())
        fields(edge,look=intent["look"],profile=issue["live_look"]["profile"])
    if workers:
        required(paths,("worker",))
        worker=parse(paths["worker"].read_bytes())
        fields(worker,nonce=intent["binding"]["donor_nonce"],client_uid=intent["client_uid"],worker_weights=intent["worker_weights"])
    if not published:
        return {}
    required(paths,("manifest","capture","control"))
    need(paths["control"].stat().st_size<=32768,"unbounded native control")
    data=paths["control"].read_bytes()
    row=control_body(data,ident,issue)
    need(raw(row)==paths["capture"].read_bytes(),"capture differs from publication")
    worker_fields=("worker_uid","payload_sha256","payload_bytes","argmax")
    fields(row,**intent,**{k:worker[k] for k in worker_fields},native_manifest_sha256=file_sha(paths["manifest"]))
    return {"control_sha256":digest(data),"control_b64":base64.b64encode(data).decode("ascii")}


def link_witness(path, role, nonce, session, ref, payload, payload_bytes):
    """Pair each local RegisteredLink submission/arrival with its matching completion on that host."""
    started={}
    complete={}
    with path.open("rb") as stream:
        for line in stream:
            need(len(line)<=2**20,"oversized link journal row")
            item=parse(line)
            if item.get("action") not in ("tx_intent","tx_complete","rx_arrived","rx_accepted"):
                continue
            fields(item,role=role,stage_nonce=nonce)
            action=item["action"]
            if action in ("tx_intent","rx_arrived"):
                h=item["header"]
                rid=h["message_id"]
                fields(h,session=session)
                need(isinstance(rid,str) and rid and rid not in started,"duplicate native link header")
                started[rid]=(action,h,item["body_bytes"])
                continue
            rid=item["message_id"]
            need(rid in started and rid not in complete,"unmatched native completion")
            begin,h,nbytes=started[rid]
            need((begin,action) in (("tx_intent","tx_complete"),("rx_arrived","rx_accepted")),"wrong local direction")
            if h["kind"] in ("event","ready"):
                fields(h,**ref,sha256=payload)
                need(nbytes==(payload_bytes if h["kind"]=="event" else 0),"wrong local payload bytes")
            if h["kind"] in ("retract","withdraw"):
                need(nbytes==0,"unexpected withdrawal payload")
                if h["kind"]=="retract": fields(h,**ref)
            complete[rid]=(begin,h)
    def observed(kind,direction):
        matches=[h for begin,h in complete.values() if h["kind"] in kind and begin==direction]
        need(len(matches)<=1,"duplicate kind in this single-event window")
        return matches[0] if matches else None
    sent,received="tx_intent","rx_arrived"
    event=observed({"event"},sent if role=="B" else received)
    ready=observed({"ready"},received if role=="B" else sent)
    if ready:
        need(event is not None,"READY without the local event")
        fields(ready,in_reply_to=event["message_id"])
    return {"event":event["message_id"] if event else None,"ready":ready["message_id"] if ready else None}


def register_engine(job,role,issue,ident):
    base="stages/register/"
    path=child(job,base+"engine.json")
    engine=parse(path.read_bytes())
    fields(engine,**ident)
    fields(engine["worker"]["model_identity"],**issue["model"])
    fields(engine["engine_options"],worker_extension_cls=("station.live_worker.LiveWorker" if role=="A"
           else "model.worker.DuplexWorker"),tensor_parallel_size=1,max_model_len=1024,
           enable_prefix_caching=False,enforce_eager=True)
    pins={base+"engine.json":file_sha(path)}
    if role=="B":
        path=child(job,base+"live-look-profile.json")
        profile=parse(path.read_bytes())
        fields(profile,**ident,images=2,processor="cpu",prompt_embeds=True,
               options_sha256=issue["live_look"]["engine_options_sha256"])
        fields(profile["active_weights"],weight_digest=issue["weight_digest"])
        pins[base+"live-look-profile.json"]=file_sha(path)
    return pins


def turn_files(role, m, paths, issue, req):
    auth=req["capture"]
    fields(m,outcome="observed",control_sha256=hexd(auth["control_sha256"]))
    b=auth["acks"]["B"]; data=base64.b64decode(b["data"]["control_b64"],validate=True)
    need(digest(data)==auth["control_sha256"],"different turn publication")
    row=control_body(data,b,issue)
    counts=counted(m["counts"],LEFT if role=="A" else RIGHT,issue)
    required(paths,("link",))
    messages=link_witness(paths["link"],role,req["stage_nonce"],req["session"],issue["public_ref"],
                          row["payload_sha256"],row["payload_bytes"])
    if role=="B":
        fields(counts,events_sent=int(messages["event"] is not None),ready_acks=int(messages["ready"] is not None))
    else:
        need(messages["ready"] is None or counts["ready"]==1,"READY sent without local worker READY")
    if counts["withdrawals"]:
        required(paths,("withdrawal",))
        receipt=parse(paths["withdrawal"].read_bytes())
        fields(receipt,role=role,stage_nonce=req["stage_nonce"],ref=issue["public_ref"],active_after=False)

    labels=dict(registrations="registration",ready="ready",turn_intents="intent",model_returns="model",
                published_turns="publication",spoken_publications="selection",withdrawals="withdrawal",
                events_sent="event",ready_acks="ready_ack")
    required(paths,[labels[k] for k,n in counts.items() if n and k in labels])
    if role=="A":
        need(counts["registrations"]>=counts["ready"]>=counts["turn_intents"]>=counts["model_returns"]>=counts["published_turns"],
             "noncausal A counts")
        if counts["registrations"]:
            reg=parse(paths["registration"].read_bytes())
            fields(reg,registered=True,binding=row["binding"],worker_uid=row["worker_uid"],
                   sha256=row["payload_sha256"],sources=row["sources"],authority_sha256=auth["control_sha256"])
        if counts["ready"]:
            ready=parse(paths["ready"].read_bytes())
            fields(ready,ref=row["binding"]["ref"],payload_sha256=row["payload_sha256"],cuda_event_complete=True,
                   layout="event30",start=row["binding"]["start"],end=row["binding"]["end"])
            need(len(ready["segments"])==60 and ready["cuda_event"]>0 and
                 0<ready["completed_monotonic_ns"]<=ready["verified_monotonic_ns"],"A local READY fence")
        if counts["turn_intents"]:
            intent=parse(paths["intent"].read_bytes())
            fields(intent,**{k:req[k] for k in IDENT},ready_sha256=file_sha(paths["ready"]))
            fields(intent["request"],ref=issue["public_ref"],payload_sha256=row["payload_sha256"],
                   max_tokens=issue["requests"]["A"]["max_tokens"])
        if counts["generated_tokens"] and not counts["model_returns"]:
            required(paths,("end",))
            end=parse(paths["end"].read_bytes())
            fields(end,output_count=counts["generated_tokens"],cleanup_confirmed=True)
            hexd(end["output_ids_sha256"])
            need(counts["turn_intents"]==1,"partial generation lacks an intent")
        if counts["model_returns"]:
            model=parse(paths["model"].read_bytes())
            utterance=intent["request"]; witness=model["worker"]
            fields(witness,**{k:utterance[k] for k in ("nonce","client_uid","ref","payload_sha256")})
            uid=witness["worker_uid"]
            need(uid==utterance["client_uid"] or uid.startswith(utterance["client_uid"]+"-"),"wrong A worker")
            tokens=model["output_ids"]
            need(isinstance(tokens,list) and len(tokens)==counts["generated_tokens"] and
                 all(type(t) is int and 0<=t<262144 for t in tokens),"wrong generated-token count")

        if counts["published_turns"]:
            required(paths,("selection",))
            choice=parse(paths["selection"].read_bytes())
            fields(choice,client_uid=utterance["client_uid"],nonce=utterance["nonce"],worker_uid=uid,
                   output_ids_sha256=digest(raw(tokens)))
            need(choice["choice"] in ("SAY","SILENT"),"wrong published model choice")
            fields(parse(paths["publication"].read_bytes()),accepted=True,selection_sha256=file_sha(paths["selection"]))
            fields(counts,spoken_publications=int(choice["choice"]=="SAY"))
        else: fields(counts,spoken_publications=0)
    return {"control_sha256":auth["control_sha256"],"link_ids":messages}


def stage_result(job, role, issue, req, scope):
    phase=req["stage"]
    base="stages/"+phase+"/"
    ident={k:req[k] for k in IDENT}
    path=child(job,base+"result.json")
    need(path.is_file() and path.stat().st_size<65536,"missing stage return")
    result=parse(path.read_bytes())
    fields(result,**{k:req[k] for k in ("ticket","role","node","session","stage","stage_nonce")},scope=scope)
    spec=result["evidence"]
    fields(spec,path=base+"station-evidence.json")
    need(0<spec["bytes"]<=2**20,"unbounded station summary")
    m=parse(member(job,spec["path"],spec).read_bytes())
    fields(m,**ident,stage=phase,stage_nonce=req["stage_nonce"],kind=phase,
           common_until=req["until"],registration_sha256=issue["registration_sha256"])
    common={"result_sha256":file_sha(path),"evidence_sha256":spec["sha256"]}
    if phase=="register":
        fields(m,peer_role="B" if role=="A" else "A")
        engines=register_engine(job,role,issue,ident) if scope=="physical" else {}
        return {**common,"registration_sha256":issue["registration_sha256"],"peer_role":m["peer_role"],
                "engine_originals":engines}
    need(phase in FIRST,"unbooked stage")
    fields(m,public_live_book_sha256=issue["public_live_book_sha256"])
    paths=original_files(job,m["originals"])
    if phase=="live_capture" and role=="B":
        native=child(job,base.rstrip("/"))
        pairs={"intent.json":"intent","worker-return.json":"worker","published-control.json":"control"}
        for name,key in pairs.items():
            observed=list(native.rglob(name))
            expected=[paths[key]] if key in paths else []
            need(observed==expected,"raw B capture denominator differs for "+name)
        need(not list(native.rglob("interrupted.json")),"unsettled B native request")
        fields(m["counts"],capture_intents=int("intent" in paths),worker_returns=int("worker" in paths),
               published_controls=int("control" in paths))

    obs=parse(paths["observation"].read_bytes())
    fields(obs,role=role,stage=phase,stage_nonce=req["stage_nonce"],counts=m["counts"])
    extra=(capture_files(role,m,paths,issue,ident) if phase=="live_capture" else turn_files(role,m,paths,issue,req))
    return {**common,"kind":phase,"outcome":m["outcome"],"counts":m["counts"],**extra,
            "public_live_book_sha256":m["public_live_book_sha256"],"originals_sha256":digest(raw(m["originals"]))}


def verify_returned_stage(inventory, ack, proof, ident):
    fields(ack,**ident,ok=True)
    fields(ack,receipt_sha256=digest(raw({k:v for k,v in ack.items() if k!="receipt_sha256"})))
    phase=ack["action"]; need(phase in FIRST,"unexpected evidence stage")
    fields(proof,**ident,stage=phase,stage_nonce=ack["stage_nonce"])
    spec=ack["data"]
    fields(inventory["outer-"+phase+".json"],bytes=len(raw(ack)),sha256=digest(raw(ack)))
    fields(inventory["stages/"+phase+"/station-evidence.json"],sha256=spec["evidence_sha256"])
    fields(inventory["stages/"+phase+"/result.json"],sha256=spec["result_sha256"])
    fields(spec,counts=proof["counts"],originals_sha256=digest(raw(proof["originals"])))
    for p in proof["originals"].values():
        fields(inventory[p["path"]],bytes=p["bytes"],sha256=p["sha256"])
    return {"outer_sha256":digest(raw(ack)),"originals_sha256":spec["originals_sha256"]}


def returned_stages(job, inventory, ident):
    records={}
    for phase in FIRST:
        name="outer-"+phase+".json"
        if name in inventory:
            ack=parse(member(job,name,inventory[name]).read_bytes())
            proof_name="stages/"+phase+"/station-evidence.json"
            proof=parse(member(job,proof_name,inventory[proof_name]).read_bytes())
            original_files(job,proof["originals"])
            records[phase]=verify_returned_stage(inventory,ack,proof,ident)
    return records


def partial_observations(job, inventory):
    # Absence in a partial TAR is not a settled zero. Report only the original bytes actually present.
    result={}
    for phase in FIRST:
        prefix="stages/"+phase+"/"
        originals={name:pin for name,pin in inventory.items() if name.startswith(prefix)
                   and Path(name).name in {"intent.json","worker-return.json","published-control.json",
                       "observation.json","model.json","publication.json","end.json","interrupted.json"}}
        counts={key:sum(Path(k).name==key for k in originals) for key in
                ("intent.json","worker-return.json","published-control.json","model.json","end.json")}
        result[phase]={"raw_file_counts":counts,"settled_counts_known":"outer-"+phase+".json" in inventory,
                       "host_intent_observed":"intent-"+phase+".json" in inventory,
                       "ack_observed":"outer-"+phase+".json" in inventory,"observed_files":originals}
    return result


def archive(job,ident):
    """First raw TAR. Hash while gathering, then independently stream each archived member."""
    with (job/".first-tar.lock").open("a+b") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        return _archive_locked(job,ident)


def _archive_locked(job,ident):
    from hashlib import file_digest
    path=job/"raw-return.tar"
    index=job/"raw-files.json"
    receipt=job/"raw-archive.json"
    if receipt.exists():
        report=parse(receipt.read_bytes())
        fields(report,**ident)
        need(file_sha(path)==report["sha256"],"changed first TAR")
        return report
    need(not path.exists() and not index.exists(),"incomplete first archive is UNKNOWN")
    picked={}
    for p in sorted(job.rglob("*")):
        name=p.relative_to(job).as_posix()
        if p.name.startswith(".pending-") or name==".first-tar.lock": continue
        mode=p.lstat().st_mode
        if stat.S_ISDIR(mode) or stat.S_ISSOCK(mode): continue
        need(stat.S_ISREG(mode),"non-regular evidence: "+name)
        picked[name]={"sha256":file_sha(p),"bytes":p.stat().st_size}
    put(index,{**ident,"files":picked})
    table={**picked,"raw-files.json":{"bytes":index.stat().st_size,"sha256":file_sha(index)}}
    with path.open("xb") as dst:
        with tarfile.open(fileobj=dst,mode="w",format=tarfile.GNU_FORMAT) as tar:
            for name,rec in sorted(table.items()):
                info=tarfile.TarInfo(name);info.size=rec["bytes"];info.mode=0o400
                with (job/name).open("rb") as stream: tar.addfile(info,stream)
        dst.flush();os.fsync(dst.fileno())
    with tarfile.open(path,"r:") as tar:
        actual={m.name:{"bytes":m.size,"sha256":file_digest(tar.extractfile(m),"sha256").hexdigest()}
                for m in tar if m.isfile()}
    need(actual==table,"first TAR verification failed")
    output={**ident,"file":path.name,"bytes":path.stat().st_size,"sha256":file_sha(path),
            "members":len(table),"verified_members":len(actual),"member_index_sha256":file_sha(index),"unscored":True}
    put(receipt,output)
    return output
