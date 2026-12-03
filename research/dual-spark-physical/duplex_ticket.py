"""Read-only ledger witnesses and two independent complete leases. No ledger write operation."""
import argparse
import ipaddress
from datetime import timedelta
import os
from pathlib import Path
import re
import sys
from uuid import uuid4

sys.path.insert(0,str(Path(__file__).resolve().parent))
from duplex_contract import (OPERATOR_THREAD,GPUS,HOSTS,IMAGE,IP,JOB,MODEL_PATHS,ROLES,TAG,child,digest,fields,
                             file_sha,hexd,leases,need,parse,raw,read_pin,utc,validate_physical_source)
from pack_duplex import verify

WINDOW = re.compile(r"^(\S+) (RESERVED until (\S+)|RELEASED)$")


def save(path,value):
    """Keep every original. Works on the ledger reader's Windows NTFS and the Linux work roots."""
    tmp=path.parent/(".pending-"+uuid4().hex)
    with tmp.open("xb") as f:
        f.write(raw(value));f.flush();os.fsync(f.fileno())
    try:
        os.link(tmp,path)
    finally:
        tmp.unlink()


def pinned_doc(path,pin):
    return parse(read_pin(path,pin))


def ledger_lines(bytes_):
    # Windows originals mix CRLF and LF. Other Unicode separators are text inside a physical line.
    return [row.decode("utf-8") for row in bytes_.removeprefix(b"\xef\xbb\xbf").splitlines()]


def ledger_instant(value):
    """Preserve Windows' 100 ns digit when comparing original rows, and leave signed bytes intact."""
    fraction = re.fullmatch(r"(.*[.]\d{6})(\d)(Z|[+]00:00)", value)
    if fraction:
        return utc(fraction[1] + fraction[3]), int(fraction[2])
    return utc(value), 0


def entries(lines,role):
    result=[]
    for number,line in enumerate(lines,1):
        parts=line.split(" | ")
        if len(parts)!=4 or parts[2]!="Spark "+role:
            continue
        match=WINDOW.fullmatch(parts[0])
        if match:
            t,state,until=match.groups()
            row={"role":role,"number":number,"row":line,"row_sha256":digest(line.encode("utf-8")),
                 "body":parts[1],"ticket":parts[3],"utc":t,"state":"RESERVED" if until else "RELEASED"}
            ledger_instant(t)
            if until: row["until"]=until;ledger_instant(until)
            result.append(row)
    return result


def original_row(issue,role,before,after,current,row_sha,state,clearance=None):
    old,new,live=map(ledger_lines,(before,after,current))
    need(after.startswith(before) and current.startswith(after) and new[:len(old)]==old and live[:len(new)]==new,
         "changed bytes or unterminated line in ledger prefix")
    added=[(number,line) for number,line in enumerate(new[len(old):],len(old)+1) if line.strip(" \t")]
    need(len(added)==1,"expected exactly one nonblank appended ledger row")
    number,line=added[0]
    previous=entries(old,role); appended=entries(new,role); latest=entries(live,role)
    need(previous and appended and latest and appended[-1]["number"]==number and appended[-1]["row"]==line,
         "missing physical row or predecessor")
    observed,prev=appended[-1],previous[-1]
    fields(observed,role=role,state=state,ticket=TAG,row_sha256=hexd(row_sha))
    if state=="RESERVED":
        fields(prev,state="RELEASED")
        fields(observed,body=issue["nodes"][role]["reservation_text"])
        need(not any(x["ticket"]==TAG for x in previous),"same role/ticket already consumed")
        need(latest[-1]==observed,"reservation superseded or released")
        need(utc(observed["until"])-utc(observed["utc"])==timedelta(minutes=issue["window_minutes"]),
             "different reservation duration")
    else:
        fields(prev,ticket=TAG,state="RESERVED")
        need(ledger_instant(observed["utc"])>=ledger_instant(prev["utc"]),"release precedes its reservation")
        fields(clearance,ticket=TAG,role=role,node=HOSTS[role],row_sha256=prev["row_sha256"],
               clear=True,device_idle=True,registered_links_restored=True)
        if clearance.get("business_not_started") is True:
            fields(clearance,admission_settled=True,supervisor_absent=True)
            site=clearance["site"]
        else:
            fields(clearance,supervisor_alive=False,waiter_alive=False)
            fields(clearance["supervisor_wait"],waited=True)
            outcome=clearance["process_exit"]
            need(outcome.get("container_waited") is True or outcome.get("created_only") is True or
                 outcome.get("owned_start_intent") is False,"missing independent process terminal")
            site=clearance["occupancy"]
        fields(site,compute_pids=[],running_containers=[],listeners=[])
    return {**observed,"node":HOSTS[role],"ledger_writer":"Codex","previous_number":prev["number"],
            "previous_row_sha256":prev["row_sha256"],"previous_state":prev["state"],
            "book_before_sha256":digest(before),"book_after_sha256":digest(after),"current_book_sha256":digest(current)}


def pair_rows(issue,iq,rows):
    need(set(rows)==set(ROLES),"two distinct reservation witnesses required")
    for role,row in rows.items():
        fields(row,ticket=TAG,node=HOSTS[role],role=role,state="RESERVED",ledger_writer="Codex",
               issue_sha256=iq,body=issue["nodes"][role]["reservation_text"],previous_state="RELEASED")
        t,u=row["utc"],row["until"]
        need(row["row"]==f"{t} RESERVED until {u} | {row['body']} | Spark {role} | {TAG}" and
             digest(row["row"].encode())==hexd(row["row_sha256"]),"reservation bytes changed")
        need(type(row["number"]) is type(row["previous_number"]) is int and 0<row["previous_number"]<row["number"]
             and utc(u)-utc(t)==timedelta(minutes=issue["window_minutes"]),"ordinal or duration")
        for k in ("book_before_sha256","book_after_sha256","current_book_sha256","previous_row_sha256"): hexd(row[k])
    a,b=rows["A"],rows["B"]
    need(a["number"]!=b["number"] and a["row_sha256"]!=b["row_sha256"] and
         a["current_book_sha256"]==b["current_book_sha256"],"same row or different current ledger snapshot")
    start=max(utc(x["utc"]) for x in rows.values());end=min(utc(x["until"]) for x in rows.values())
    need((end-start).total_seconds()>=issue["minimum_start_seconds"],"insufficient common window")
    return {"ticket":TAG,"issue_sha256":iq,"common_utc":start.isoformat(),"common_until":end.isoformat(),"rows":rows}


def check_pair(pair,issue,iq):
    need(raw(pair_rows(issue,iq,pair["rows"]))==raw(pair),"changed booking intersection or extra fields")
    return pair


def checked_qualification(q,issue,rel,role):
    fields(q,ticket=TAG,role=role,node=HOSTS[role],gpu_uuid=GPUS[role],image=IMAGE,
           owner="Codex",owner_thread=OPERATOR_THREAD,issue_sha256=rel["issue_sha256"],package_sha256=rel["archive_sha256"],
           registration_sha256=issue["registration_sha256"],cpu_exit=0,cpu_gpu_requests=0,cpu_oom=False,cpu_runtime="runc")
    hexd(q["cpu_cid"])
    fields(q["container"],cid=q["cpu_cid"],exit=0,oom=False,wait_completed=True,runtime="runc",device_requests=[])
    fields(q["rail"],hca="rocep1s0f1",device_node="/dev/infiniband/uverbs1",rdev="231:193",pci="0000:01:00.1",
           netdev="enp1s0f1np1",type="RoCE v2")
    need(ipaddress.IPv6Address(q["rail"]["gid"]).ipv4_mapped==ipaddress.IPv4Address(IP[role]),"wrong qualified GID")
    fields(q["library_load"],path="native/libgalatea_roce.so",
           sha256=issue["files"]["native/libgalatea_roce.so"]["sha256"],machine="aarch64",loaded=True,ldd_r_exit=0)
    fields(q["parameters"],MODEL={**issue["model"],"path":str(MODEL_PATHS[role])})
    need(set(q["model_file_bytes"])==set(issue["model"]["files"]) and
         all(type(v) is int and v>0 for v in q["model_file_bytes"].values()),"ten measured model byte counts")
    return q


def checked_admission(adm,receipt,issue,rel,role,pair,qsha,adsha):
    row=pair["rows"][role]
    base=dict(ticket=TAG,role=role,node=HOSTS[role],gpu_uuid=GPUS[role],image=IMAGE,issue_sha256=rel["issue_sha256"],
              package_sha256=rel["archive_sha256"],row_sha256=row["row_sha256"],qualified_sha256=qsha,
              pair_sha256=digest(raw(pair)))
    fields(adm,**base);fields(receipt,**base,admission_sha256=adsha,exit=0,oom=False,passed=True,
                              owner="Codex",owner_thread=OPERATOR_THREAD)
    hexd(receipt["cid"])
    fields(receipt,wait_completed=True)
    devices=receipt["device_requests"]
    need(len(devices)==1 and devices[0]["DeviceIDs"]==[GPUS[role]],"different CUDA container request")
    fields(adm,sm=[12,1])
    need("gb10" in adm["device_name"].lower(),"different CUDA device name")
    t=utc(adm["utc"]);u=utc(receipt["utc"])
    need(utc(pair["common_utc"])<=t<=u<utc(pair["common_until"])-timedelta(seconds=issue["return_reserve_seconds"]),
         "admission outside the common business interval")
    f,total=adm["cuda_free_bytes"],adm["cuda_total_bytes"]
    need(type(f) is type(total) is int and total>=f>=issue["reserve_mib"]*2**20,"insufficient measured CUDA bytes")
    need(all(type(adm["host_kib"][k]) is int and adm["host_kib"][k]>=0 for k in ("MemFree","MemAvailable","Cached")),
         "missing actual host observations")
    return adm


def binding_inputs(issue,rel,pair,materials,iq,release_sha,client_sha):
    check_pair(pair,issue,iq)
    fields(rel,issue_sha256=iq);hexd(release_sha)
    fields(issue["files"]["physical/cedar_client.py"],sha256=client_sha)
    binding={"ticket":TAG,"issue_sha256":iq,"release_sha256":release_sha,"package_sha256":rel["archive_sha256"],
             "pair_sha256":digest(raw(pair)),"launcher":"Codex","launcher_thread":OPERATOR_THREAD,"cedar_client_sha256":client_sha,"nodes":{}}
    blobs={}
    for role,peer in (("A","B"),("B","A")):
        row=pair["rows"][role]
        qbytes,abytes,outerbytes=(materials[role][k] for k in ("qualified","admission","admission-receipt"))
        q=checked_qualification(parse(qbytes),issue,rel,role)
        checked_admission(parse(abytes),parse(outerbytes),issue,rel,role,pair,digest(qbytes),digest(abytes))
        pins=dict(row_sha256=row["row_sha256"],qualified_sha256=digest(qbytes),admission_sha256=digest(abytes),
                  admission_receipt_sha256=digest(outerbytes))
        lease={k:row[k] for k in ("number","utc","until","row","book_before_sha256","book_after_sha256")}
        lease.update(ticket=TAG,node=HOSTS[role],role=role,gpu_uuid=GPUS[role],owner="Codex",owner_thread=OPERATOR_THREAD,
                     ledger_writer="Codex",physical_directory=str(JOB),issue_sha256=iq,package_sha256=rel["archive_sha256"],
                     input_book_sha256=issue["input_book_sha256"],peer_row_sha256=pair["rows"][peer]["row_sha256"],
                     previous_release_number=row["previous_number"],previous_release_sha256=row["previous_row_sha256"],
                     validated_parameters=q["parameters"],**pins)
        blobs[role]=raw(lease)
        binding["nodes"][role]={**pins,"lease_sha256":digest(blobs[role]),"lease_file":role+"/lease.json"}
    leases(issue,binding,blobs,iq)
    return binding,blobs


def bind(args):
    issue,rel=verify(args.delivery,args.release_sha256)
    pair=pinned_doc(args.pair,args.pair_sha256)
    manifest=pinned_doc(args.evidence,args.evidence_sha256)
    need(set(manifest)==set(ROLES),"two independent returns required")
    materials={}
    for r,entries_ in manifest.items():
        expected={"qualified","admission","admission-receipt"}
        need(set(entries_)==expected,"missing signed node original")
        materials[r]={k:read_pin(child(args.evidence.parent,r+"/"+k+".json"),hexd(entries_[k])) for k in expected}
    binding,blobs=binding_inputs(issue,rel,pair,materials,rel["issue_sha256"],args.release_sha256,file_sha(args.client))
    args.out.mkdir(mode=0o700,exist_ok=False)
    for r,b in blobs.items():
        out=args.out/r;out.mkdir(mode=0o700)
        save(out/"lease.json",parse(b))
    save(args.out/"bindings.json",binding)
    return {"ticket":TAG,"bindings_sha256":file_sha(args.out/"bindings.json"),"nodes":binding["nodes"]}


def main():
    p=argparse.ArgumentParser(description=__doc__);s=p.add_subparsers(dest="cmd",required=True)
    for cmd in ("window","released","pair","bind"):
        a=s.add_parser(cmd);a.add_argument("--out",type=Path,required=True)
        if cmd!="bind":
            a.add_argument("--issue",type=Path,required=True);a.add_argument("--issue-sha256",required=True)
        if cmd in ("window","released"):
            a.add_argument("--role",choices=ROLES,required=True)
            for k in ("before","after","current"):
                a.add_argument("--"+k,type=Path,required=True);a.add_argument("--"+k+"-sha256",required=True)
            a.add_argument("--row-sha256",required=True)
            if cmd=="released":
                a.add_argument("--clearance",type=Path,required=True);a.add_argument("--clearance-sha256",required=True)
        if cmd=="pair":
            for r in ("a","b"):
                a.add_argument("--"+r,type=Path,required=True);a.add_argument("--"+r+"-sha256",required=True)
        if cmd=="bind":
            for k in ("delivery","pair","evidence","client"): a.add_argument("--"+k,type=Path,required=True)
            for k in ("release","pair","evidence"): a.add_argument("--"+k+"-sha256",required=True)
    args=p.parse_args()
    if args.cmd=="bind": print(raw(bind(args)).decode(),end="");return
    issue=pinned_doc(args.issue,args.issue_sha256);validate_physical_source(issue)
    if args.cmd=="pair":
        result=pair_rows(issue,args.issue_sha256,{r:pinned_doc(getattr(args,r.lower()),getattr(args,r.lower()+"_sha256")) for r in ROLES})
    else:
        clearance=pinned_doc(args.clearance,args.clearance_sha256) if args.cmd=="released" else None
        snapshots=[read_pin(getattr(args,k),getattr(args,k+"_sha256")) for k in ("before","after","current")]
        result=original_row(issue,args.role,*snapshots,args.row_sha256,"RELEASED" if clearance else "RESERVED",clearance)
        result["issue_sha256"]=args.issue_sha256
        if clearance: result["clearance_sha256"]=args.clearance_sha256
    save(args.out,result)
    print(raw({"ticket":TAG,"file_sha256":file_sha(args.out)}).decode(),end="")


if __name__=="__main__": main()
