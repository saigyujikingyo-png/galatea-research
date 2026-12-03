"""Second-window evidence comes from each station's own wire journal, under the unchanged timing protocol."""
from collections import Counter
import re

from duplex_contract import child, digest, fields, file_sha, hexd, need, parse, raw
from duplex_evidence import journal_records, original

EXPECTED = {"mount30":1,"focus_retract":2,"a4_small":103,"a4_large":204}


def mapped(ready, frame, *, physical):
    h = frame["header"]
    size = frame["body_bytes"]
    ref = {k:h[k] for k in ("source_id","epoch","event_id","version")}
    fields(ready,stage_transport="sealed_memfd",stage_rpc_payload_bytes=0,stage_fd_payload_bytes=size,
           payload_bytes=size,payload_sha256=h["sha256"],ref=ref,station_snapshot_copy_bytes=size)
    meta = ready["stage_request"]
    fields(meta,request_id=h["message_id"],in_reply_to=h["in_reply_to"],session=h["session"],ref=ref,
           sources=h["sources"],payload_bytes=size,sha256=h["sha256"],layout=ready["layout"])
    for key in ("channel","transfer_id"):
        need(isinstance(meta[key],str) and re.fullmatch("[0-9a-f]{32}",meta[key]), "invalid stage "+key)
    cost = ready["costs"]
    fields(cost,mapped_bytes=size,worker_mapping_count=1,snapshot_copy_bytes=0,decoded_copy_bytes=0)
    need(type(cost["memfd_inode"]) is int and cost["memfd_inode"]>0 and ready["stage_handle"],"missing mapped file or handle")
    need(ready["layout"] in ("raw5","event30"),"unexpected layout")
    need(len(ready["segments"])==(5 if ready["layout"]=="raw5" else 60), "wrong segment count")
    if physical:
        need(ready["cuda_event_complete"] is True and ready["cuda_event"]>0 and ready["worker_pid"]>0
             and ready["device"].startswith("cuda:") and ready["device_name"]!="SYNTHETIC_CPU_ONLY"
             and ready["completed_utc_ns"]>0 and 0<ready["completed_monotonic_ns"]<=ready["verified_monotonic_ns"],
             "missing target CUDA fence")
    else:
        fields(ready,evidence_mode="cpu-synthetic",device_name="SYNTHETIC_CPU_ONLY")
    return meta["transfer_id"]


def overlap(job, stage, entries):
    root = child(job,"stages/"+stage)
    def duplex(name):
        rows=[parse(line) for line in (root/name).read_bytes().splitlines()]
        matched=[r for r in rows if r["mode"]=="duplex" and r["status"]=="ok"]
        need(len(matched)==2 and len({r["duplex_id"] for r in matched})==2,"incomplete simultaneous attempts")
        return {r["duplex_id"]:r for r in matched}
    push=duplex("samples.jsonl")
    reverse=duplex("reverse-samples.jsonl")
    need(push.keys()==reverse.keys(),"different duplex pairs")
    out={}
    for pair,kv in push.items():
        cue=reverse[pair]
        fields(cue,peer_uid=kv["uid"],uid=kv["peer_uid"],clock_id=kv["clock_id"],overlap=kv["overlap"])
        incoming=entries["rx_arrived",kv["request_id"]]
        local=entries["rx_accepted",kv["request_id"]]
        sent=entries["tx_complete",cue["request_id"]]
        response=entries["rx_arrived",cue["ack_id"]]
        for record in (incoming,local,sent,response): fields(record,clock_id=kv["clock_id"])
        end=response["arrived_ns"]
        if stage=="a4_large":
            accepted=entries["rx_accepted",cue["ack_id"]]
            fields(accepted,clock_id=kv["clock_id"],device_readable=True)
            end=accepted["accepted_ns"]
        kp=[incoming["arrived_ns"],local["accepted_ns"]]
        cp=[sent["posted_ns"],end]
        fields(kv,start_ns=kp[0],end_ns=kp[1])
        fields(cue,start_ns=cp[0],end_ns=cp[1])
        fields(kv["overlap"],host="A",clock_id=kv["clock_id"],spans={kv["uid"]:kp,cue["uid"]:cp})
        need(0<kp[0]<=kp[1] and 0<cp[0]<=cp[1],"inverted local intervals")
        out[pair]=max(0,min(kp[1],cp[1])-max(kp[0],cp[0]))
    return out


def source_proof(job, role, req, report):
    spec=report["source_journal"]
    fields(spec,path="stages/a4_large/source-withdrawal.jsonl")
    rows=[parse(line) for line in original(job,"a4_large",spec).read_bytes().splitlines()]
    ids={}
    sent,received=("tx_intent","rx_arrived") if role=="B" else ("rx_arrived","tx_intent")
    events={(r["action"],r["header"]["message_id"]):r for r in rows if "header" in r}
    closed=[r for r in rows if r["action"]=="source_closed"]
    need(len(events)==4 and [r["layout"] for r in closed]==["raw5","event30"],"incomplete source controls")
    for row in rows: fields(row,role=role,stage="a4_large",stage_nonce=req["stage_nonce"])
    for row in closed:
        layout=row["layout"]
        rid,aid=row["request_id"],row["ack_id"]
        fields(row,grant={"source_id":"public-native-kv","revision":1},denial="source grant or epoch changed")
        for action,mid,kind,parent in ((sent,rid,"withdraw",None),(received,aid,"withdrawn",rid)):
            event=events[action,mid]
            fields(event,body_bytes=0)
            fields(event["header"],kind=kind,message_id=mid,in_reply_to=parent,session=row["session"],
                   source_id="public-native-kv",epoch=1)
        ids[layout]=[row["session"],rid,aid]
    need(len({x for path in ids.values() for x in path})==6,"reused source withdrawal identity")
    caps=req["capture"]["catalogue"]["captures"]
    if role=="B":
        for action in ("index_before_close","index_after_close"):
            observed=[r for r in rows if r["action"]==action]
            need([r["layout"] for r in observed]==["raw5","event30"],"missing independent donor index observations")
            for row,cap in zip(observed,caps[:2],strict=True):
                fields(row,ref=cap["ref"])
                if action=="index_before_close":
                    fields(row,sha256=cap["sha256"],payload_bytes=cap["bytes"])
                else:
                    fields(row,selected=False)
    else:
        before,=[r for r in rows if r["action"]=="before_close"]
        fields(before,ref=caps[0]["ref"])
        fields(before["worker"],ref=before["ref"])
        pid=before["worker"]["worker_pid"]
        need(type(pid) is int and pid>0,"missing pre-withdrawal worker identity")
        need(set(before["worker"]["registered"])=={"raw5","event30"} and before["worker"]["withdrawn_all"] is False,
             "missing pre-withdrawal retained registration")
        observed=[r for r in rows if r["action"]=="worker_revoked"]
        need(Counter((r["layout"],r["ref"]["event_id"]) for r in observed)==
             Counter((c["layout"],c["ref"]["event_id"]) for c in caps),"missing revoked targets")
        for row in observed:
            fields(row["worker"],ref=row["ref"],worker_pid=pid,withdrawn_all=True,registered=[],handles={})
            need(row["worker"]["observed_monotonic_ns"] >= before["worker"]["observed_monotonic_ns"],
                 "worker withdrawal predates retained registration")
    fields(report,source_controls=ids)
    return {"source_controls":ids,"source_journal_sha256":spec["sha256"]}


def stage_witness(job, role, req, report):
    stage=req["stage"]
    entries=journal_records(job,stage,report["journal"],role,req["stage_nonce"])
    ack_action,event_action=("tx_intent","rx_arrived") if role=="A" else ("rx_arrived","tx_intent")
    paired=[]
    transfers=set()
    for (action,aid),row in entries.items():
        if action!=ack_action or row["header"]["kind"]!="ready": continue
        ack=row["header"]
        rid=ack["in_reply_to"]
        event=entries[event_action,rid]
        h=event["header"]
        fields(row,body_bytes=0)
        fields(h,kind="event",message_id=rid,sha256=hexd(ack["sha256"]),session=ack["session"])
        size=event["body_bytes"]
        if role=="A":
            ready=entries["target_ready",rid]
            fields(ready,ack_id=aid,clock_id=event["clock_id"])
            accepted=entries["rx_accepted",rid]
            fields(accepted,reply_id=aid,device_readable=True,clock_id=event["clock_id"])
            receipt=ready["receipt"]
            transfer=mapped(receipt,event,physical=req["scope"]=="physical")
            # The worker and station share the A kernel's CLOCK_MONOTONIC; never compare these times to B.
            posted=entries["tx_complete",aid]
            fields(posted,clock_id=event["clock_id"])
            order=(event["arrived_ns"],receipt["completed_monotonic_ns"],receipt["verified_monotonic_ns"],
                   accepted["accepted_ns"],ready["observed_ns"],row["monotonic_ns"],posted["posted_ns"])
            need(all(type(t) is int and t>0 for t in order) and list(order)==sorted(order),
                 "wire ACK precedes verified target readiness")
            need(transfer not in transfers,"reused descriptor transfer")
            transfers.add(transfer)
        paired.append([h["session"],rid,aid,h["in_reply_to"],size,h["sha256"]])
    need(len(paired)==EXPECTED[stage] and len({r[1] for r in paired})==len(paired),"incomplete independently witnessed event ACKs")
    result={"stage_events":len(paired),"wire_event_pairs_sha256":digest(raw(sorted(paired)))}
    if role=="A":
        need({rid for action,rid in entries if action=="target_ready"}=={r[1] for r in paired},"unacknowledged ready receipt")
        result["sealed_fd_transfers"]=len(transfers)
        if stage in ("a4_small","a4_large"):
            result["actual_overlap_ns"]=overlap(job,stage,entries)
    if stage=="a4_large": result.update(source_proof(job,role,req,report))
    return result
