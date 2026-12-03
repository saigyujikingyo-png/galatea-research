"""Read station's original files. Only the small B catalogue crosses the control channel."""
from collections import Counter
import fcntl
import math
import os
import stat
from pathlib import Path
import tarfile
from duplex_contract import TAG, child, digest, fields, file_sha, fsdir, hexd, member, need, parse, put, raw


def text_id(v):
    return type(v) is str and 0<len(v)<=256 and v.isascii() and v.isprintable()


def catalogue(value,issue,session,nonce):
    keys={"ticket","role","session","stage_nonce","input_book_sha256","model_sha256","captures"}
    need(set(value)==keys and len(raw(value))<=16384,"catalogue size or unexpected contents")
    fields(value,ticket=TAG,role="B",session=session,stage_nonce=nonce,input_book_sha256=issue["input_book_sha256"],
           model_sha256=issue["model_sha256"])
    rows=value["captures"]
    need(len(rows)==3 and [r["layout"] for r in rows]==["raw5","event30","event30"],"three registered captures")
    for i,r in enumerate(rows):
        need(set(r)=={"uid","nonce","ref","sources","layout","start","end","sha256","bytes"},"unregistered capture keys")
        need(text_id(r["uid"]) and text_id(r["nonce"]),"capture identity")
        ref=r["ref"]
        need(set(ref)=={"source_id","event_id","version","epoch"} and all(text_id(ref[k]) for k in ("source_id","event_id"))
             and all(type(ref[k]) is int and ref[k]>=0 for k in ("version","epoch")),"capture reference")
        need(isinstance(r["sources"],list) and len(r["sources"])<=32 and all(set(e)=={"source_id","revision"} and
             text_id(e["source_id"]) and type(e["revision"]) is int and e["revision"]>=0 for e in r["sources"]),
             "capture source registration")
        need(type(r["start"]) is type(r["end"]) is int and 0<r["start"]<r["end"]<1024,"capture interval")
        body=(r["end"]-r["start"])*(5*1024*2 if i==0 else (5*1024+25*2048)*4)
        need(type(r["bytes"]) is int and body+4<r["bytes"]<=body+4+1048576,"physical KV size")
        hexd(r["sha256"])
        if "capture_plan" in issue:
            fields(r,**{k:issue["capture_plan"][i][k] for k in ("layout","ref","sources","start","end")})
    need(len({r["uid"] for r in rows})==len({r["nonce"] for r in rows})==3,"reused capture UID or nonce")
    need(rows[0]["ref"]==rows[1]["ref"]!=rows[2]["ref"] and rows[0]["sources"]==rows[1]["sources"],
         "main/alternative event binding")
    return digest(raw(value))


def capture_authority(replies,issue):
    a,b=replies["A"],replies["B"]
    fields(a["data"],kind="capture",capture_requests=0)
    fields(b["data"],kind="capture",capture_requests=3)
    base={"kind","capture_requests","evidence_sha256","result_sha256"}
    ack_keys={"ticket","role","node","session","issue_sha256","package_sha256","row_sha256","lease_sha256",
              "action","stage_nonce","ok","scope","data","receipt_sha256"}
    for role,ack in replies.items():
        need(set(ack)==ack_keys and set(ack["data"])==(base if role=="A" else base|{"catalogue","catalogue_sha256"}),
             "capture return contains an unregistered field")
        hexd(ack["data"]["evidence_sha256"])
        hexd(ack["data"]["result_sha256"])
    need(len(raw(replies))<32768, "oversized control-plane capture return")
    cap=b["data"]["catalogue"]
    checksum=catalogue(cap,issue,b["session"],b["stage_nonce"])
    fields(b["data"],catalogue_sha256=checksum)
    return {"catalogue":cap,"catalogue_sha256":checksum,"acks":replies}


def original(job,stage,spec):
    name=spec["path"]
    need(name.startswith("stages/"+stage+"/") and name not in
         ("stages/"+stage+"/request.json","stages/"+stage+"/result.json"),"wrong stage evidence path")
    return member(job,name,spec)


def journal_records(job,stage,spec,role,nonce):
    path=original(job,stage,spec)
    need(spec["path"]=="stages/"+stage+"/receipts.jsonl","unregistered journal")
    entries={}
    with path.open("rb") as stream:
        for line in stream:
            row=parse(line)
            fields(row,role=role,stage_nonce=nonce)
            which=row["action"]
            if which not in ("tx_intent","tx_complete","rx_arrived","rx_accepted","target_ready","kv_ready","generate_intent"):
                continue
            uid=row["header"]["message_id"] if "header" in row else row["message_id"]
            need((which,uid) not in entries,"duplicate original journal action")
            entries[which,uid]=row
    return entries


def witness(role,row,target,entries,physical):
    rid,aid=row["request_id"],row["ack_id"]
    size,sha=target["bytes"],target["sha256"]
    fields(row,actual_local_direction="tx" if role=="B" else "rx",actual_local_bytes=size,
           actual_local_sha256=sha,ack_for=rid,initiator="B",peer="A",gpu_ready_host="A",
           end_host=role,end_clock_id=row["clock_id"],evidence_mode="spark-roce-gpu" if physical else "cpu-synthetic")
    send,recv=("tx_intent","rx_arrived") if role=="B" else ("rx_arrived","tx_intent")
    event,ack=entries[send,rid],entries[recv,aid]
    fields(event["header"],kind="event",message_id=rid,sha256=sha)
    fields(event,body_bytes=size)
    fields(ack["header"],kind="ready",message_id=aid,in_reply_to=rid,sha256=sha)
    fields(ack,body_bytes=0)
    need(row["clock_id"] and type(row["start_ns"]) is type(row["end_ns"]) is int
         and 0<=row["start_ns"]<=row["end_ns"],"invalid local timing")
    if role=="B":
        fields(entries["kv_ready",rid],message_id=rid,uid=row["uid"],ready_ns=row["start_ns"],
               source_sha256=sha,bytes=size,clock_id=row["clock_id"])
        fields(entries["rx_accepted",aid],clock_id=row["clock_id"])
        fields(row,tx_bytes=size,tx_sha256=sha,rx_sha256=ack["header"]["sha256"],start_event="kv_ready",
               end_event="peer_gpu_ack",gpu_ready_fence="verified-ready:"+aid)
        completion=entries["tx_complete",rid]
        if physical: fields(completion["native"],registered_path=1,backend=1)
        fields(entries["rx_accepted",aid],accepted_ns=row["end_ns"])
    else:
        fields(row,rx_bytes=size,rx_sha256=sha,start_event="rx_arrived",end_event="local_ready")
        fields(event,arrived_ns=row["start_ns"],clock_id=row["clock_id"])
        confirmation=entries["target_ready",rid]
        fields(confirmation,ack_id=aid)
        ready=confirmation["receipt"]
        fields(ready,payload_sha256=sha,payload_bytes=size)
        fields(entries["rx_accepted",rid],reply_id=aid,device_readable=True,accepted_ns=row["end_ns"],clock_id=row["clock_id"])
        if physical:
            fields(ready,cuda_event_complete=True)
            need(ready["device"].startswith("cuda:") and ready["worker_pid"]>0 and ready["cuda_event"]>0 and
                 len(ready["segments"])==(5 if row["route"]=="kv5" else 60),"GPU fence lacks physical receipt")
            fence_id=":".join(str(v) for v in (row["clock_id"],ready["worker_pid"],ready["cuda_event"],ready["completed_monotonic_ns"]))
        else:
            fields(ready,evidence_mode="cpu-synthetic")
            fence_id="cpu-synthetic:"+sha
        fields(row,gpu_ready_fence=fence_id)
    return [row["uid"],rid,aid,row["measurement_stage_nonce"],row["thermal"],row["mode"],size,sha]


def consumer_originals(job,stage,summary,entries,target,*,require_producer=False):
    """Read the A station's generation and both whole vocabularies before attesting consumption."""
    fields(summary,consumed=True)
    prefix="stages/"+stage+"/"
    name=prefix+"generation.json"
    path=child(job,name)
    need(path.is_file() and 0<path.stat().st_size<=1048576,"missing or oversized generation original")
    data=path.read_bytes()
    gen_spec={"path":name,"bytes":len(data),"sha256":digest(data)}
    if require_producer or "downstream" in summary:
        need(isinstance(summary.get("downstream"),dict),"missing production generation file pin")
        fields(summary["downstream"],**gen_spec)
    gen=parse(data)
    rid=summary["transfer_id"]
    start=entries["generate_intent",rid]
    intent=parse(child(job,prefix+"generate-intent.json").read_bytes())
    fields(intent,role="A",event_message_id=rid,client_uid=start["client_uid"],nonce=start["nonce"])
    uid=start["client_uid"];worker=summary["worker_uid"]
    need(text_id(uid) and text_id(worker) and (worker==uid or
         (worker.startswith(uid+"-") and len(worker)>len(uid)+1)),"unbound A consumer worker UID")
    fields(gen,event_message_id=rid,client_uid=uid,nonce=start["nonce"],uid=worker,worker_uid=worker,argmax=summary["argmax"])
    if require_producer:
        from w02_worker_receipts import registered_rows, verify_worker
        verify_worker(gen, "A", intent, registered_rows()["question"], physical=True,
                      ready=entries["target_ready",rid]["receipt"])
    need(type(gen["argmax"]) is int and 0<=gen["argmax"]<262144,"invalid consumer token")
    need(set(gen["layers"])=={str(i) for i in range(1,31)},"generation lacks thirty actual layers")
    for k,layer in gen["layers"].items():
        fields(layer,layer=int(k),start=target["start"],end=target["end"],projection_input_sha256=hexd(layer["suffix_sha256"]))
        hexd(layer["post_attention_input_sha256"])
    names=("native_logits","sampler_logits")
    need(set(gen["logit_files"])==set(gen["vocabulary"])==set(summary["vocab_files"])==set(names),"wrong vocabulary pair")
    originals={"generation":gen_spec}
    for key in names:
        spec=summary["vocab_files"][key]
        fields(spec,path=prefix+key+".bin")
        original(job,stage,spec)
        fields(gen["logit_files"][key],**spec)
        desc=gen["vocabulary"][key];width={"torch.bfloat16":2,"torch.float16":2,"torch.float32":4}[desc["dtype"]]
        need(desc["shape"] and all(type(v) is int and v>0 for v in desc["shape"]) and
             math.prod(desc["shape"])==262144,"incomplete vocabulary shape")
        fields(desc,elements=262144,byteorder="little",sha256=spec["sha256"],nbytes=spec["bytes"])
        need(spec["bytes"]==262144*width,"wrong measured vocabulary bytes")
        originals[key]=spec
    return originals


def consumption_files(files,outer):
    """Reconcile independent A outer receipt against observed member sizes and digests."""
    fields(outer,role="A",ok=True,action="mount30")
    fields(outer,receipt_sha256=digest(raw({k:v for k,v in outer.items() if k!="receipt_sha256"})))
    fields(outer["data"],consumed=True)
    specs=outer["data"]["consumer_originals"]
    names={"generation":"generation.json","native_logits":"native_logits.bin","sampler_logits":"sampler_logits.bin"}
    need(set(specs)==names.keys(),"missing signed A consumer artifact")
    for key,name in names.items():
        rel="stages/mount30/"+name;spec=specs[key]
        fields(spec,path=rel)
        need(type(spec["bytes"]) is int and spec["bytes"]>0,"invalid original length")
        fields(files[rel],sha256=hexd(spec["sha256"]),bytes=spec["bytes"])
    return specs


def mount_observation(job,issue,req,role):
    stage=next(s["id"] for s in issue["stages"] if s["kind"]=="mount30")
    intent=parse(child(job,"intent-"+stage+".json").read_bytes())
    fields(intent,session=req["session"],role=role,scope=req["scope"])
    nonce=intent["stage_nonce"]
    signed=parse(child(job,"outer-"+stage+".json").read_bytes())
    fields(signed,receipt_sha256=digest(raw({k:v for k,v in signed.items() if k!="receipt_sha256"})),
           stage_nonce=nonce,session=req["session"],scope=req["scope"],role=role,action=stage,ok=True)
    output=child(job,"stages/"+stage+"/result.json")
    fields(signed["data"],result_sha256=file_sha(output))
    spec=parse(output.read_bytes())["evidence"]
    fields(spec,sha256=signed["data"]["evidence_sha256"])
    body=parse(original(job,stage,spec).read_bytes())
    records=journal_records(job,stage,body["journal"],role,nonce)
    first="stages/"+stage+"/first-kv30.json"
    path=child(job,first)
    original_row=parse(path.read_bytes())
    fields(original_row,pair_id=nonce,measurement_stage_nonce=nonce,request_id=body["transfer_id"],
           route="kv30",mode="solo",thermal="cold",status="ok")
    return original_row,{"path":first,"bytes":path.stat().st_size,"sha256":file_sha(path)},records


def attempt_identity(row,uids,wire):
    uid,rid=row["uid"],row["request_id"]
    need(text_id(uid) and uid not in uids,"duplicate logical attempt")
    if row["mode"]=="duplex":
        need(text_id(row["duplex_id"]) and text_id(row["peer_uid"]) and row["peer_uid"]!=uid,"unbound opposite attempt")
    if rid is None:
        fields(row,frame_bound=False,local_transport="before_frame",tx_bytes=0,rx_bytes=0,transferred_bytes_uncertain=False)
        need(row["status"] in ("rejected","error","timeout"),"missing wire ID on completed attempt")
        if row["error_type"]=="BridgeError": fields(row,status="rejected")
    else:
        need(text_id(rid) and rid not in wire,"duplicate or invalid wire message")
        wire.add(rid)
    uids.add(uid)


def raw_attempts(job,role):
    """Count only locally returned sample rows; missing peer observations stay missing."""
    result={}
    for stage in ("a4_small","a4_large"):
        streams={}
        for name in ("samples.jsonl","reverse-samples.jsonl"):
            path=child(job,"stages/"+stage+"/"+name)
            if not path.is_file(): continue
            uids=set();wire=set();counts=Counter();partial=[]
            try:
                with path.open("rb") as src:
                    for line in src:
                        r=parse(line);attempt_identity(r,uids,wire)
                        counts["/".join((r["mode"],r["thermal"],r["status"]))]+=1
                        if r["status"]!="ok":
                            partial.append({k:r[k] for k in ("uid","request_id","duplex_id","peer_uid","status","local_transport",
                                           "tx_bytes","rx_bytes","transferred_bytes_uncertain") if k in r})
                summary={"observed_rows":len(uids),"wire_ids":len(wire),"counts":dict(counts),"partial":partial}
            except (OSError,KeyError,ValueError,TypeError) as err:
                summary={"verified_prefix_rows":len(uids),"state":"incomplete","error":str(err)}
            streams[name]={**summary,"sha256":file_sha(path),"bytes":path.stat().st_size}
        if streams: result[stage]=streams
    return {"role":role,"stages":result}


def reverse_witness(job,role,stage,req,kind,records):
    """A measures the round trip. B contributes its independently received cue and posted response."""
    outcome="miss" if kind=="a4_small" else "event"
    route="cue" if outcome=="miss" else "recall"
    origin,answer=("tx_intent","rx_arrived") if role=="A" else ("rx_arrived","tx_intent")
    focus={uid:rec for (action,uid),rec in records.items() if action==origin and rec["header"]["kind"]=="focus"}
    joined={}
    for (action,aid),response in records.items():
        if action!=answer or response["header"]["kind"]!=outcome: continue
        h=response["header"];rid=h["in_reply_to"]
        if rid is None: continue
        need(rid in focus and rid not in joined,"reverse response lacks unique local focus")
        cue=focus[rid];fields(cue["header"],in_reply_to=None)
        if outcome=="event":
            cap=req["capture"]["catalogue"]["captures"][1]
            fields(h,sha256=cap["sha256"]);fields(response,body_bytes=cap["bytes"])
        else:
            fields(response,body_bytes=0)
            fields(h,sha256=None)
        joined[rid]=[rid,aid,cue["body_bytes"],hexd(cue["header"]["sha256"]),response["body_bytes"],h["sha256"]]
    need(joined.keys()==focus.keys(),"unsettled reverse focus")
    result={"reverse_pair_digest":digest(raw(sorted(joined.values()))),"reverse_returned":len(joined)}
    if role=="A":
        samples=child(job,"stages/"+stage+"/reverse-samples.jsonl")
        counted=set();uids=set();wire=set();warm=0;attempts=0
        with samples.open("rb") as f:
            for line in f:
                row=parse(line);attempts+=1
                fields(row,pair_id=req["stage_nonce"],route=route,initiator="A",peer="B")
                attempt_identity(row,uids,wire)
                if row["status"]!="ok": continue
                rid=row["request_id"]
                counted.add(rid)
                _,aid,cue_size,cue_sha,answer_size,answer_sha=joined[rid]
                fields(row,ack_id=aid,ack_for=rid,cue_tx_bytes=cue_size,start_event="cue_sent",end_host="A",
                       end_clock_id=row["clock_id"],end_event="peer_cue_ack" if outcome=="miss" else "local_old_kv_gpu_ready")
                size,sha=(cue_size,cue_sha) if outcome=="miss" else (answer_size,answer_sha)
                fields(row,tx_bytes=size,rx_bytes=size,tx_sha256=sha,rx_sha256=sha)
                if outcome=="event":
                    ready=records["target_ready",aid]["receipt"]
                    fields(ready,payload_sha256=answer_sha,payload_bytes=answer_size)
                    if req["scope"]=="physical": fields(ready,cuda_event_complete=True)
                warm+=int(row["mode"]=="solo" and row["thermal"]=="warm")
        need(counted==joined.keys(),"unmatched A local measurements")
        result.update(reverse_solo_warm=warm,reverse_attempts=attempts,reverse_samples_sha256=file_sha(samples))
    return result


def timings(job,role,stage,req,measure,kind,issue):
    p=original(job,stage,measure["samples"])
    k=0 if kind=="a4_small" else 1
    target=req["capture"]["catalogue"]["captures"][k]
    fields(measure["samples"],path="stages/"+stage+"/samples.jsonl")
    physical=req["scope"]=="physical"
    current=journal_records(job,stage,measure["journal"],role,req["stage_nonce"])
    first_large=mount_observation(job,issue,req,role) if k==1 else None
    seen=set();uids=set();acks=set(); completed=[]; tally=Counter()
    with p.open("rb") as f:
        for line in f:
            row=parse(line)
            fields(row,route="kv5" if k==0 else "kv30",pair_id=req["stage_nonce"])
            rid,uid=row["request_id"],row["uid"]
            if physical or "a4" in issue:
                attempt_identity(row,uids,seen)
            else:
                need(text_id(rid) and text_id(uid) and rid not in seen and uid not in uids,"duplicate transfer")
                seen.add(rid);uids.add(uid)
            thermal,mode,state=row["thermal"],row["mode"],row["status"]
            need(thermal in ("cold","warm","warmup") and mode in ("solo","duplex") and
                 state in ("ok","lost","timeout","error","rejected"),"unknown A4 observation")
            tally[(mode,thermal,state)]+=1
            if state!="ok": continue
            aid=row["ack_id"]
            need(text_id(aid) and aid not in acks,"reused ACK")
            acks.add(aid)
            entries=current
            if k==1 and thermal=="cold":
                orig,proof,entries=first_large
                need(raw(row)==raw(dict(orig,pair_id=req["stage_nonce"],first_observation=proof)),
                     "large cold observation differs from this node's original mount30 sample")
            else:
                fields(row,measurement_stage_nonce=req["stage_nonce"])
                need("first_observation" not in row,"invalid cold forwarding")
                if thermal=="cold":
                    first=parse(child(job,"stages/"+stage+"/first-kv5.json").read_bytes())
                    need(raw(row)==raw(first),"small cold differs from first original")
            completed.append(witness(role,row,target,entries,physical))
    need(tally["solo","cold","ok"]==1,"missing or duplicate original cold sample")
    reverse=reverse_witness(job,role,stage,req,kind,current) if physical or "a4" in issue else {}
    return {**reverse,"kind":kind,"completed_digest":digest(raw(sorted(completed))),"payload_bytes":target["bytes"],
            "warm_completed":tally["solo","warm","ok"],"cold_completed":tally["solo","cold","ok"],
            "attempts":len(uids),"completed":len(completed),
            "counts":{"/".join(key):v for key,v in sorted(tally.items())},"samples_sha256":file_sha(p)}


def stage_result(job,role,issue,req,scope):
    stage=req["stage"]
    path=child(job,"stages/"+stage+"/result.json")
    need(path.is_file() and path.stat().st_size<65536,"missing or oversized stage result")
    result=parse(path.read_bytes())
    fields(result,ticket=TAG,role=role,node=req["node"],session=req["session"],stage=stage,
           stage_nonce=req["stage_nonce"],scope=scope)
    spec=result["evidence"]; proof=original(job,stage,spec)
    need(proof.stat().st_size<=1048576,"business summary too large for header/control")
    m=parse(proof.read_bytes())
    kind="register" if stage=="register" else req["budget"]["kind"]
    if scope=="physical":
        keys=("ticket","role","node","session","issue_sha256","package_sha256","row_sha256","lease_sha256")
        fields(m,**{k:req[k] for k in keys},kind=kind,stage=stage,stage_nonce=req["stage_nonce"],
               common_until=req["until"],registration_sha256=issue["registration_sha256"])
        if kind not in ("register","capture"):
            fields(m,evidence_mode="spark-roce-gpu")
            with original(job,stage,m["journal"]).open("rb") as stream:
                start=parse(stream.readline())
            fields(start,action="stage_start",role=role,stage=kind,stage_nonce=req["stage_nonce"])
            fields(start["limits"],ttl_ms=60000,warm_samples=100,duplex_samples=2,payload_tokens=385,
                   evidence_mode="spark-roce-gpu")
            fields(start["transport"],backend=1,registered_path=1)
            need(start["transport"]["registered_bytes"]>0,"unregistered physical buffer")
    if kind=="register":
        brief={k:m[k] for k in ("registration_sha256","peer_role")}
    elif kind=="capture":
        fields(m,capture_requests=3 if role=="B" else 0)
        brief={"kind":kind,"capture_requests":m["capture_requests"]}
        if role=="B":
            if scope=="physical":
                from w02_worker_receipts import stage_capture
                stage_capture(job,m,req)
            cap=m["catalogue"]
            brief.update(catalogue=cap,catalogue_sha256=catalogue(cap,issue,req["session"],req["stage_nonce"]))
    elif kind=="mount30":
        keys=("transfer_id","payload_sha256","payload_bytes","layer_map_sha256","event_version","layers")
        extra=("consumed","gpu_fenced") if role=="A" else ("independently_encoded",)
        records=journal_records(job,stage,m["journal"],role,req["stage_nonce"])
        cold_path=child(job,"stages/"+stage+"/first-kv30.json")
        cold=parse(cold_path.read_bytes())
        fields(cold,request_id=m["transfer_id"],pair_id=req["stage_nonce"],measurement_stage_nonce=req["stage_nonce"],
               route="kv30",thermal="cold",mode="solo",status="ok")
        witness(role,cold,req["capture"]["catalogue"]["captures"][1],records,scope=="physical")
        brief={"kind":kind,**{k:m[k] for k in keys+extra},"cold_original_sha256":file_sha(cold_path)}
        if role=="A" and (scope=="physical" or "vocab_files" in m):
            brief["consumer_originals"]=consumer_originals(job,stage,m,records,req["capture"]["catalogue"]["captures"][1],
                                                          require_producer=scope=="physical")
    elif kind=="focus_retract":
        keys=("focus_id","event_transfer_id","retract_id","retract_ack")
        extra=("active_mount_revoked","late_return_rejected") if role=="A" else ("index_revoked","cue_registered_as_event")
        records=journal_records(job,stage,m["journal"],role,req["stage_nonce"])
        for key,msg_kind,origin,reply in (("focus_id","focus","A",None),("event_transfer_id","event","B","focus_id"),
                                          ("retract_id","retract","B",None),("retract_ack","retracted","A","retract_id")):
            action="tx_intent" if role==origin else "rx_arrived"
            h=records[action,m[key]]["header"]
            fields(h,kind=msg_kind,message_id=m[key],in_reply_to=m[reply] if reply else None)
        brief={"kind":kind,**{k:m[k] for k in keys+extra}}
    else:
        brief=timings(job,role,stage,req,m,kind,issue)
    if issue.get("stage_transport")=="sealed_memfd" and kind in ("mount30","focus_retract","a4_small","a4_large"):
        from w02_evidence import stage_witness
        brief.update(stage_witness(job,role,req,m))
    return {**brief,"evidence_sha256":spec["sha256"],"result_sha256":file_sha(path)}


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
