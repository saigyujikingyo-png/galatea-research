"""Offline join of the edge owner's timed encode originals and the two first Spark TARs."""
import argparse
from pathlib import Path
import sys
import tarfile

sys.path.insert(0,str(Path(__file__).resolve().parent))
from duplex_contract import (FIRST,LIVE_SHA,ROLES,TAG,certificate,digest,fields,file_sha,hexd,identity,
                             leases,live_book,member,need,parse,put,raw,read_pin,validate_physical_source)
from duplex_evidence import capture_authority,verify_returned_stage
from duplex_return import verify_archive


def edge_calls(path, edge, book):
    """Each returned row brackets EdgeTower.encode; retain a prefix on interruption."""
    calls=[]
    order=[(phase,view,size) for phase in ("warm","business") for view,size in (("coarse",70),("detail",140))]
    with path.open("rb") as f:
        for i,line in enumerate(f):
            need(i<len(order) and 0<len(line)<=32768,"extra or oversized edge encode record")
            row=parse(line)
            phase,view,budget=order[i]
            fields(row,index=i,phase=phase,view=view,budget=budget,profile=book["live_look"]["profile"],
                   process=edge["process"],tower_instance=edge["tower_instance"])
            tid = row.get("thread_id")
            need(type(tid) is int and tid > 0, "missing positive edge worker thread ID")
            if calls:
                fields(row, thread_id=calls[0]["thread_id"])
            previous_end = calls[-1]["end_ns"] if calls else 0
            if row.get("timing_basis") == "durable_intent_only":
                fields(row, outcome="unknown", start_ns=None, end_ns=None)
                intent_ns = row.get("intent_ns")
                need(type(intent_ns) is int and previous_end is not None and intent_ns > previous_end,
                     "durable intent must follow the previous encode on the same monotonic clock")
            else:
                start_ns = row["start_ns"]
                need(type(start_ns) is int and start_ns > 0 and previous_end is not None and start_ns >= previous_end,
                     "overlap, reorder or call after an unknown")
            hexd(row["source_sha256"])
            booked_source = book["scene"]["views"][i % 2]["source_sha256"]
            if phase == "warm":
                need(row["source_sha256"] != booked_source, view + " reused the booked business source during warmup")
            else:
                fields(row, source_sha256=booked_source)
                need(row["source_sha256"] != calls[i-2]["source_sha256"], view + " reused the warm source")
            if row["outcome"]=="returned":
                need(type(row["end_ns"]) is int and row["end_ns"]>=row["start_ns"],"invalid local encode duration")
                hexd(row["pixel_sha256"]);hexd(row["payload_sha256"])
                if phase == "business":
                    need(row["pixel_sha256"] != calls[i-2]["pixel_sha256"], view + " reused warm pixels")
            else:
                need(row["outcome"] in ("failed","unknown") and row.get("end_ns") is None,"ambiguous final edge call")
            calls.append(row)
    return calls


def check_producer(producer, edge, calls, book):
    """Relate sealed rows to the actual owner binding, startup, raw call files and phase summaries."""
    bound = parse((producer/"edge-binding.json").read_bytes())
    fields(edge, **bound)
    vision = producer/"vision"
    opened = vision/"startup-once.json"
    process = edge["process"]
    if process is None:
        need(not opened.exists() and not calls, "raw owner has a different startup")
        return
    identity = {**process, "resident":edge["tower_instance"], "profile":book["live_look"]["profile"],
                "budgets":book["live_look"]["budgets"]}
    fields(parse(opened.read_bytes()), **identity)
    for i, row in enumerate(calls):
        intent = parse((vision/f"call-{i}-intent.json").read_bytes())
        fields(row, **{k:v for k,v in intent.items() if k != "intent_ns"})
        result = vision/f"call-{i}-result.json"
        if row.get("timing_basis") == "durable_intent_only":
            need(not result.exists(), "unknown call has an actual returned record")
            fields(row, intent_ns=intent["intent_ns"])
        else:
            fields(parse(result.read_bytes()), **row)
    need(not (vision/f"call-{len(calls)}-intent.json").exists(), "sealed calls truncate an actual intent")
    for name,pin_file,pin_key in (("warmup.json","edge-ready.json","warmup_sha256"),
                                  ("first-business.json","observed.json","first_business_sha256")):
        path = vision/name
        external = producer/pin_file
        if external.is_file():
            read_pin(path,parse(external.read_bytes())[pin_key])
        if path.is_file() and calls:
            fields(parse(path.read_bytes()), thread_id=calls[0]["thread_id"], **identity)


def join(root,edge_pin,issue,iq,session,package,acks,book,*,producer=None):
    edge=parse(read_pin(root/"EDGE-RETURN.json",edge_pin))
    fields(edge,ticket=TAG,session=session,issue_sha256=iq,package_sha256=package,
           public_live_book_sha256=LIVE_SHA,edge_source_sha256=issue["edge_source_sha256"])
    process=edge["process"]
    if process is not None:
        need(type(process["pid"]) is int and process["pid"]>0 and str(process["birth_ticks"]).isdigit()
             and bool(process["boot_id"]) and bool(edge["tower_instance"]),"unbound edge process/tower")
    spec=edge["calls"];fields(spec,path="encode-calls.jsonl")
    calls=edge_calls(member(root,spec["path"],spec),edge,book)
    need(process is not None or not calls and edge["outcome"]=="partial","calls without an edge process")
    if producer is not None:
        check_producer(producer,edge,calls,book)
    projection=edge.get("projection")
    projected_sha=None
    if projection is not None:
        need(len(calls)==4 and all(r["outcome"]=="returned" for r in calls),"unfinished business pair")
        need(projection["bytes"]<=131072,"unbounded edge projection metadata")
        body=member(root,projection["path"],projection).read_bytes()
        receipt=parse(body);need(raw(receipt)==body,"noncanonical independent edge receipt")
        fields(receipt,profile=book["live_look"]["profile"])
        fields(receipt["look"],ref=book["ref"])
        need(len(receipt["crops"])==2,"different projected views")
        for crop,row in zip(receipt["crops"],calls[2:],strict=True):
            fields(crop,max_soft_tokens=row["budget"],source_sha256=row["source_sha256"],payload_sha256=row["payload_sha256"])
        projected_sha=digest(body)
    published=None
    if acks is not None:
        authority=capture_authority(acks,issue)
        if authority["control_sha256"] is not None:
            need(projected_sha and acks["A"]["data"]["edge_receipt_sha256"]==projected_sha,
                 "edge business projection differs from A/B")
            published=authority["control_sha256"]
    if edge["outcome"]=="complete":
        need(projected_sha is not None,"complete edge route lacks its business projection")
    else: fields(edge,outcome="partial")
    return {"edge_outcome":edge["outcome"],"edge_source_sha256":issue["edge_source_sha256"],"edge_return_sha256":edge_pin,
            "public_live_book_sha256":LIVE_SHA,"calls_sha256":spec["sha256"],"process":process,"tower_instance":edge["tower_instance"],
            "thread_id":calls[0]["thread_id"] if calls else None,
            "observed_encode_calls":[{"phase":r["phase"],"view":r["view"],"budget":r["budget"],"outcome":r["outcome"],
                "elapsed_ns":None if r["end_ns"] is None else r["end_ns"]-r["start_ns"]} for r in calls],
            "business_projection_sha256":projected_sha,"correlated_B_control_sha256":published}


def first_witness(d, central, role, ident, first, scope):
    fields(first, **ident, scope=scope, action="readback")
    report = verify_archive(d,ident,dict(archive_sha256=hexd(first["archive"]["sha256"]),
                            first_clearance_sha256=hexd(first["first_clearance_sha256"])))
    index = parse((d/"raw-files.json").read_bytes())["files"]
    confirmed = {}
    capture = None
    with tarfile.open(d/"raw-return.tar","r:") as tar:
        for phase in FIRST:
            ack = central/(phase+"-"+role+".json")
            if not ack.is_file() or not parse(ack.read_bytes()).get("ok"):
                continue
            value = parse(ack.read_bytes())
            fields(index["outer-"+phase+".json"],bytes=ack.stat().st_size,sha256=file_sha(ack))
            proof = parse(tar.extractfile("stages/"+phase+"/station-evidence.json").read())
            verify_returned_stage(index,value,proof,ident)
            if phase == "live_capture":
                capture = value
            confirmed[phase] = value["data"]["counts"]
        delivery = None
        if "edge-input/complete.json" in index:
            delivery = parse(tar.extractfile("edge-input/complete.json").read())
            fields(delivery, session=ident["session"], role=role, issue_sha256=ident["issue_sha256"])
            from edge_channel import FILES
            need(set(delivery["files"]) == set(FILES[role]), "unexpected archived ingress")
            for name, spec in delivery["files"].items():
                fields(index["edge-input/"+name], **spec)
            for phase in confirmed:
                req = parse(tar.extractfile("stages/"+phase+"/request.json").read())
                fields(req["edge"], path="edge-input/complete.json", sha256=index["edge-input/complete.json"]["sha256"],
                       delivery_nonce=delivery["delivery_nonce"])
    return ({"first_tar_sha256":report["archive_sha256"],"verified_members":report["verified_members"],
             "counts_from_local_acks":confirmed,"first_clearance_sha256":first["first_clearance_sha256"],
             "delivery":delivery},capture)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("issue","bindings","book","edge","job-root","a-return","b-return","out"):
        p.add_argument("--"+k,type=Path,required=True)
    for k in ("issue","bindings","edge"): p.add_argument("--"+k+"-sha256",required=True)
    p.add_argument("--producer",type=Path,help="Original edge owner run for cross-checking source and worker identity")
    args=p.parse_args()
    issue=parse(read_pin(args.issue,args.issue_sha256));validate_physical_source(issue)
    binding=parse(read_pin(args.bindings,args.bindings_sha256))
    book=live_book(read_pin(args.book,LIVE_SHA))
    central=args.job_root
    once=parse((central/"once.json").read_bytes())
    fields(once,ticket=TAG,scope="physical",binding=binding,issue_sha256=args.issue_sha256)
    session=once["session"]; roots={"A":args.a_return,"B":args.b_return}
    leases(issue,binding,{r:read_pin(d/"lease.json",binding["nodes"][r]["lease_sha256"]) for r,d in roots.items()},args.issue_sha256)
    results={}; pair={}
    for role,d in roots.items():
        ident=identity(role,binding,session,args.issue_sha256)
        first=parse((central/("readback-"+role+".json")).read_bytes())
        results[role], capture = first_witness(d,central,role,ident,first,"physical")
        if capture is not None: pair[role] = capture
    both=set(pair)==set(ROLES)
    if both: certificate(pair,binding,session,args.issue_sha256,"live_capture")
    producer = args.producer or central/"edge-control"/"producer"
    joined=join(args.edge,args.edge_sha256,issue,args.issue_sha256,session,binding["package_sha256"],pair if both else None,book,
                producer=producer if args.producer or producer.exists() else None)
    put(args.out,{"ticket":TAG,"session":session,"role_returns":results,"edge":joined})
    print(file_sha(args.out))


if __name__=="__main__": main()

