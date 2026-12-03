"""Independent, score-free K20 first-return reader. Both live stage and pulled TAR use this reader."""
from collections import Counter
import io
import math
from pathlib import Path
import struct
import zipfile

from duplex_contract import BOOK, MODEL, PUBLIC_DEVICE, PUBLIC_SCIENCE, REGISTRATION, TAG, child, digest, fields, hexd, need, parse, raw
from k20_recorder import DTYPES, IDENT

ARMS=("native_1","native_2","ring_0","ring_1","ring_16")


def registration_fields(issue):
    return dict(registration_sha256=REGISTRATION,device_sha256=PUBLIC_DEVICE,allocation_sha256=BOOK,
                science_manifest_sha256=PUBLIC_SCIENCE,A_requests=100,B_captures=16)


def journal_path(role):
    need(role in ("A","B"),"foreign journal role")
    return f"{TAG}/{role}/original.jsonl"


def spec(data):
    return dict(bytes=len(data),sha256=digest(data))


def disk(job):
    def read(name):
        p=child(job,name)
        need(p.is_file() and not p.is_symlink(),"missing original "+name)
        return p.read_bytes()
    return read


def device_book(read):
    data=read("k20-original-device.zip")
    need(digest(data)==PUBLIC_DEVICE and digest(read("k20-registration.json"))==REGISTRATION,"different filed prospective K20 panel")
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        return ([parse(x) for x in z.read("inputs.jsonl").splitlines()],
                [parse(x) for x in z.read("ring.jsonl").splitlines()])


def saved_tensor(read,prefix,v,name,shape=None):
    fields(v,file=name+".bin")
    body=read(prefix+v["file"])
    fields(v,**spec(body))
    if shape is not None: need(v["shape"] in shape,"different "+name+" shape")
    need(len(body)==math.prod(v["shape"])*DTYPES[v["dtype"]],"wrong actual tensor extent")
    return v["sha256"]


def uid(arm,name):
    return digest(raw([TAG,"A5",arm,name]))[:32]


def returned_tensors(read,root,row,intent,role,ident,origin,engine_sha,session):
    if role=="A":
        entry=row["row"]; key=entry["uid"];nonce=entry["nonce"];worker=entry["worker_uid"]
    else:
        card=row["card"];key=card["uid"];nonce=card["binding"]["donor_nonce"];worker=card["worker_uid"]
    need(worker==key or (worker.startswith(key+"-") and len(worker)>len(key)+1),"wrong backend UID")
    pre=root+"physical-"+key+"/"
    worker_bytes=read(pre+"worker.json"); obs=parse(worker_bytes)
    mirror_bytes=read(pre+"return.json"); mirror=parse(mirror_bytes)
    fields(obs,**ident,scope=origin,uid=key,nonce=nonce,worker_uid=worker,worker_session=session,engine_sha256=engine_sha)
    fields(mirror,**ident,uid=key,worker_sha256=digest(worker_bytes))
    client=read(pre+"client-return.json")
    fields(mirror,client_return_sha256=digest(client))
    body=parse(client);fields(body,**ident,uid=key)
    result=body["result"]
    need(nonce==digest(raw([session,key]))[:32],"request nonce differs from its booked worker session")
    fields(result,uid=key,nonce=nonce,worker_uid=worker,prompt_token_ids=row["worker_input_ids"],steps=row["steps"],
           started_ns=row["started_ns"],finished_ns=row["finished_ns"])
    steps=result["steps"]; ids=result["prompt_token_ids"]
    need(len(steps)==1,"expected one bounded decoder forward")
    fields(steps[0],start=0,end=len(ids),phase="prefill",first_decoder=1,last_decoder=30,
           physical_token_ids=ids,decoder_positions=list(range(len(ids))))
    need(isinstance(result["emitted"],str) and result["finish_reason"] in ("length","stop") and len(result["token_ids"])==1,"missing exact decoder body")
    fields(obs,prompt_token_ids=row["worker_input_ids"],depths=list(range(1,31)),
           native_point="language_model.logits_processor.forward output",sampler_point="Gemma4ForConditionalGeneration.compute_logits return",
           layer_point="actual self_attn.o_proj input after pre-hooks")
    need(type(obs["worker_pid"]) is int and obs["worker_pid"]>0,"missing worker PID")
    native=saved_tensor(read,pre,obs["native"],"native",([1,262144],))
    saved_tensor(read,pre,obs["sampler"],"sampler",([1,262144],))
    hidden=saved_tensor(read,pre,obs["final_hidden"],"final-hidden",([1,2816],))
    fields(obs["physical_layers"],file="layers.bin")
    buf=read(pre+"layers.bin")
    fields(obs["physical_layers"],**spec(buf))
    offset=0
    need(len(obs["layers"])==30,"missing physical O projection")
    for d,v in enumerate(obs["layers"],1):
        fields(v,layer=d,offset=offset)
        shape=v["shape"];size=v["bytes"]
        need(len(shape)==2 and shape[0]==len(result["prompt_token_ids"]) and shape[1]>0 and size==math.prod(shape)*DTYPES[v["dtype"]],"invalid layer extent")
        need(digest(memoryview(buf)[offset:offset+size])==v["sha256"],"different layer bytes")
        offset+=size
    need(offset==len(buf),"unattributed layer data")
    if role=="A":
        fields(result,token_ids=row["actual_token_ids"],emitted=row["actual_emitted_text"],finish_reason=row["finish_reason"],readout=row["readout"])
        fields(result["native_logits"],file="bohr-native.bin",sha256=native,bytes=obs["native"]["bytes"])
        need(digest(read(pre+"bohr-native.bin"))==native,"different persisted original RPC vocabulary")
        fields(row["readout"],final_hidden_sha256=hidden)
        fields(entry,first_token=result["token_ids"][0],vector_file=key+"-native.bin",vector_sha256=native,token_source="emitted")
        fields(row["vocabulary"],sha256=native,elements=262144)
        need(digest(read(root+entry["vector_file"]))==native,"Bohr native vector differs from observer")
    else:
        fields(result,token_ids=[row["actual_token"]])
        fields(result["payload"],file="event30.bin",**row_extent(row["original"]))
        need(digest(read(pre+"event30.bin"))==row["original"]["sha256"],"B returned body differs")
    return [key,digest(worker_bytes),digest(mirror_bytes)]


def row_extent(v):
    return {k:v[k] for k in ("bytes","sha256")}


def audit(read,role,ident,origin):
    root=f"{TAG}/{role}/"
    questions,donors=device_book(read)
    plan_data=read("k20-allocation.json");need(digest(plan_data)==BOOK and read(root+"allocation.json")==plan_data,"allocation differs")
    plan=parse(plan_data); fields(plan,ticket=TAG,registration_sha256=REGISTRATION,panel="ordinary-k20-prospective-01")
    engine_bytes=read("public-engine.json"); engine=parse(engine_bytes)
    fields(engine,**ident,allocation_sha256=BOOK,worker_extension="k20_device.worker.K20Worker",model_mount="/models/gemma",tokenizer_mount="/models/gemma")
    cold=read("public-cold-once.json");fields(parse(cold),**ident,allocation_sha256=BOOK)
    data=read(journal_path(role))
    chunks=data.splitlines(keepends=True); tail=0
    if chunks and not chunks[-1].endswith(b"\n"): tail=len(chunks.pop())
    records=[parse(x) for x in chunks]
    if records:
        first=records[0]
        fields(first,kind="admitted",role=role,origin=origin,session=plan["worker_session"],authority=ident["session"],allocation_sha256=BOOK)
        if origin=="target":
            fields(first["owner_binding"],**ident,engine_file_sha256=digest(engine_bytes))
            model=engine["model"]["model_identity"]; fields(first,model_identity=model)
            fields(model,revision="a19cfe00be84568a6867111c9a68c9c44fdcffe6",
                   files_sha256="b2099a4ebc145ba508a125c9eea2b58cf71c358d27f49ffea4a2dab83a772be5")
            need(len(model["files"])==10 and digest(raw(model["files"]).rstrip(b"\n"))==model["files_sha256"],"different ten executing model files")
            fields(engine["model"],model_class="Gemma4ForConditionalGeneration",global_sites=[6,12,18,24,30])
            need(any("expert" in key and "nvfp4" in method.lower() for key,method in engine["model"]["packed_methods"].items()),
                 "missing executing NVFP4 experts")
            fields(first["transport"],registered_path=1,backend=1)
            need(first["transport"]["qp_number"]>0,"missing physical RoCE queue")
    approved=[(uid(arm,q["qid"]),arm,q) for arm in ARMS for q in questions] if role=="A" else [
        (v["uid"],"capture",d) for v,d in zip(plan["donor_schedule"][plan["worker_session"]]["ops"],donors,strict=True)]
    began=[];end=[];arms=Counter();witness=[];cards={};acks={};retract=[];ready_ids=[];source={d["source_id"]:d for d in donors}
    intents={}
    for item in records:
        fields(item,role=role,origin=origin); kind=item["kind"]
        if kind=="intent":
            n=len(began);need(n<len(approved) and len(end)==n,"duplicate or out-of-order intent")
            key,arm,q=approved[n];fields(item,uid=key)
            if role=="A": fields(item,actual_inputs=q["input_ids"],rendered=q["rendered"],input_ids_sha256=q["input_ids_sha256"]);fields(item["cell"],arm=arm,qid=q["qid"],uid=key,index=q["index"])
            else: fields(item["source"],source_id=q["source_id"],version=q["version"],content_sha256=q["content_sha256"])
            began.append(key);intents[key]=item
        elif kind==("emitted" if role=="A" else "captured"):
            key=item["row"]["uid"] if role=="A" else item["card"]["uid"]
            need(len(began)==len(end)+1 and began[-1]==key,"foreign or duplicate terminal")
            witness.append(returned_tensors(read,root,item,intents[key],role,ident,origin,digest(engine_bytes),plan["worker_session"]))
            if role=="A":
                _,arm,q=approved[len(end)]
                fields(item["row"],arm=arm,qid=q["qid"],index=q["index"],input_ids_sha256=q["input_ids_sha256"],status="returned")
                fields(item,worker_input_ids=q["input_ids"])
                need(item["steps"][0]["depths"]==([] if arm.startswith("native") else list(range(1,31))),"wrong science layer visits")
                arms[arm]+=1
            else:
                card=item["card"]; src=card["source"];origin_row=source[src["source_id"]]
                fields(src,version=origin_row["version"],content_sha256=digest(origin_row["content"].encode()))
                pin=item["original"]; fields(pin,file=key+"-event30.bin")
                body=read(root+pin["file"]); fields(pin,**spec(body));fields(card,sha256=pin["sha256"],bytes=len(body))
                h,=struct.unpack(">I",body[:4]);header=parse(body[4:4+h]);fields(header,binding=card["binding"])
                seg=[];off=0
                for i,v in enumerate(header["segments"]):
                    fields(v,offset=off,layer=i//2+1,field="KV"[i%2]);size=v["nbytes"]
                    need(digest(memoryview(body)[4+h+off:4+h+off+size])==v["sha256"],"corrupt captured layer")
                    off+=size;seg.append(dict(bytes=size,field=v["field"],layer=v["layer"],sha256=v["sha256"]))
                need(len(seg)==60 and off+4+h==len(body) and digest(raw(seg))==card["tensor_sha256"],"capture geometry or tensor signature")
                cards[src["source_id"]]=[key,card["sha256"],card["tensor_sha256"]]
            end.append(key)
        elif kind=="A_readable":
            key=item["capture_uid"]; fields(item,receipt=key+"-ready.json")
            rb=read(root+item["receipt"]);need(digest(rb)==item["receipt_sha256"],"A ready changed")
            rec=parse(rb);fields(rec,layout="event30",payload_sha256=item["payload_sha256"],worker_pid=item["worker_pid"])
            if origin=="target":fields(rec,cuda_event_complete=True);need(rec["device"].startswith("cuda:") and rec["cuda_event"]>0,"A fence absent")
            need(len(rec["segments"])==60 and digest(raw(rec["segments"]))==item["tensor_sha256"],"A segment identity")
            sid=item["source"]["source_id"];need(sid not in cards,"duplicate A mount")
            cards[sid]=[key,rec["payload_sha256"],item["tensor_sha256"]];acks[sid]=[item["message"],item["ready_ack"]];ready_ids.append(sid)
        elif kind=="ready_ack":
            sid=item["source"]["source_id"];need(sid not in acks,"duplicate B ready")
            acks[sid]=[item["event"],item["ack"]];ready_ids.append(sid)
        elif kind in ("retracted","retraction_ack"):
            retract.append([item["ref"],item["notice"],item["ack"]])
    completed=bool(records and records[-1]["kind"]=="complete")
    if completed:
        need(not tail and len(end)==len(approved) and ready_ids==[d["source_id"] for d in donors]
             and len(retract)==16,"incomplete terminal workload")
    if completed and role=="A":
        projection=parse(read(root+"return.json"))
        fields(projection,origin=origin,ticket=TAG,lane="A5",registration_sha256=REGISTRATION,
               allocation_sha256=BOOK,unstarted=0,rows=[x["row"] for x in records if x["kind"]=="emitted"])
    return dict(role=role,original=spec(data),progress=dict(intent_count=len(began),returned=len(end),unknown=began[len(end):],
                without_observed_intent=len(approved)-len(began),partial_tail_bytes=tail,complete=completed,
                arms=dict(arms),fully_returned_arms=[a for a in ARMS if arms[a]==20],ready=len(acks),retracted=len(retract),
                cards_sha256=digest(raw(cards)),acks_sha256=digest(raw(acks)),retractions_sha256=digest(raw(retract)),
                physical_files_sha256=digest(raw(witness))),engine_sha256=digest(engine_bytes),cold_start_sha256=digest(cold))


def verify_stage(job,role,issue,req,report):
    ident={k:req[k] for k in IDENT}
    origin="target" if req["scope"]=="physical" else "synthetic"
    result=audit(disk(job),role,ident,origin);p=result["progress"]
    fields(report,role=role,scope=req["scope"],complete=True,allocation_sha256=BOOK,attempted=p["intent_count"],returned=p["returned"],
           unknown=0,unstarted=0,arms=p["arms"],ready=p["ready"],retracted=p["retracted"],
           original_bytes=result["original"]["bytes"],original_sha256=result["original"]["sha256"],
           engine_sha256=result["engine_sha256"],cold_start_sha256=result["cold_start_sha256"])
    need(p["complete"],"missing role complete")
    return dict(kind="k20_panel",scope=req["scope"],role=role,allocation_sha256=BOOK,**result["progress"],
                engine_sha256=result["engine_sha256"],cold_start_sha256=result["cold_start_sha256"],
                original_bytes=result["original"]["bytes"],original_sha256=result["original"]["sha256"])


def verify_barrier(a,b,issue,*,scope="physical"):
    for r,item,n in (("A",a,100),("B",b,16)):
        fields(item,scope=scope,role=r,kind="k20_panel",complete=True,allocation_sha256=BOOK,intent_count=n,returned=n,unknown=[],
               without_observed_intent=0,partial_tail_bytes=0,ready=16,retracted=16)
        hexd(item["physical_files_sha256"])
    fields(a,arms={arm:20 for arm in ARMS})
    fields(b,arms={},**{k:hexd(a[k]) for k in ("cards_sha256","acks_sha256","retractions_sha256")})


def original_readback(job,role,ident,index,*,origin="target"):
    name=journal_path(role)
    if name not in index["files"]:
        need(not child(job,name).exists(),"journal not in first TAR")
        return dict(role=role,original=None,progress=None)
    def checked(n):
        data=disk(job)(n);fields(index["files"][n],**spec(data));return data
    return audit(checked,role,ident,origin)


def check_completed_original(readback,outer):
    data=outer["data"];fields(readback,role=outer["role"],engine_sha256=data["engine_sha256"],cold_start_sha256=data["cold_start_sha256"])
    fields(readback["original"],sha256=data["original_sha256"],bytes=data["original_bytes"])
    fields(data,**readback["progress"])
