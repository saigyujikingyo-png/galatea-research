"""Cedar's CPU qualification, booked CUDA admission, and one-time installation of the peer-bound lease."""
import argparse
import ipaddress
import math
import os
from pathlib import Path
import platform
import pwd
import socket
import stat
import subprocess
import sys
import time

sys.path.insert(0,str(Path(__file__).resolve().parent))
from duplex_contract import (CEDAR,Fence,GPUS,HOSTS,IMAGE,IP,JOB,MODEL_PATHS,PREP,REGISTRATION,ROLES,TAG,
                             child,digest,fields,file_sha,gpuh,hexd,leases,member,need,parse,put,raw,read_pin,
                             stamp,utc,validate_physical_source)
from duplex_runtime import link_resources,qualify_lib
from duplex_ticket import check_pair,checked_admission,checked_qualification,pinned_doc
from pack_duplex import verify


def host(role):
    need(platform.machine()=="aarch64" and socket.gethostname()==HOSTS[role] and pwd.getpwuid(os.geteuid()).pw_name=="site-operator",
         "dedicated physical host/account required")
    need(PREP.resolve(strict=True)==PREP,"unexpected installation path")


def meminfo():
    keys={"MemFree","MemAvailable","Cached"};observed={}
    for line in Path("/proc/meminfo").read_text().splitlines():
        k,v=line.split(":",1)
        if k in keys:
            n,unit=v.split();need(unit=="kB","invalid host memory unit");observed[k]=int(n)
    need(observed.keys()==keys,"missing host memory")
    return observed


def rail(role):
    hca="rocep1s0f1";v=Path("/sys/class/infiniband_verbs/uverbs1")
    h=Path("/sys/class/infiniband")/hca
    dev=Path("/dev/infiniband/uverbs1");st=dev.lstat()
    need(stat.S_ISCHR(st.st_mode) and (os.major(st.st_rdev),os.minor(st.st_rdev))==(231,193),"different verbs character device")
    port=h/"ports/1"
    attrs={"device_node":str(dev),"rdev":(v/"dev").read_text().strip(),"hca":(v/"ibdev").read_text().strip(),
           "pci":h.resolve(strict=True).parents[1].name,"netdev":(port/"gid_attrs/ndevs/3").read_text().strip(),
           "gid":(port/"gids/3").read_text().strip(),"type":(port/"gid_attrs/types/3").read_text().strip()}
    fields(attrs,rdev="231:193",hca=hca,pci="0000:01:00.1",netdev="enp1s0f1np1",type="RoCE v2")
    need(ipaddress.IPv6Address(attrs["gid"]).ipv4_mapped==ipaddress.IPv4Address(IP[role]),"wrong registered GID")
    return attrs


def kernel_uuid(role):
    values=[]
    for p in Path("/proc/driver/nvidia/gpus").glob("*/information"):
        values.extend(row.partition(":")[2].strip() for row in p.read_text().splitlines() if row.startswith("GPU UUID:"))
    need(values==[GPUS[role]],"kernel GPU inventory differs")
    return values[0]


def model_inventory(path,expected):
    measured={}
    for name,expected_hash in sorted(expected.items()):
        p=path/name
        need(Path(name).name==name and p.is_file() and file_sha(p)==hexd(expected_hash),"different model bytes: "+name)
        measured[name]=p.stat().st_size
    return measured


def role_binding(role,rel):
    return {"ticket":TAG,"role":role,"node":HOSTS[role],"gpu_uuid":GPUS[role],"image":IMAGE,
            "issue_sha256":rel["issue_sha256"],"package_sha256":rel["archive_sha256"]}


def image_cpu(bundle,issue):
    from station.materials import load
    need(platform.machine()=="aarch64" and os.environ.get("NVIDIA_VISIBLE_DEVICES")=="void","original ARM CPU container required")
    library=member(bundle,issue["station"]["library"],issue["files"][issue["station"]["library"]])
    linked=subprocess.run(["ldd","-r",str(library)],capture_output=True,timeout=40)
    text=(linked.stdout+linked.stderr).decode(errors="replace")
    need(not linked.returncode and "not found" not in text and "undefined symbol" not in text,"unresolved ARM shared-library dependency")
    loaded=qualify_lib(library)
    from w02_probe import probe
    stage_ipc=probe()
    reg=load(bundle,"/models/gemma").registration
    fields(issue,registration_sha256=digest(raw(reg)))
    need(digest(raw(reg))==REGISTRATION,"original-image registration differs")
    measured=model_inventory(Path("/models/gemma"),reg["model_files"])
    return {"stage_ipc":stage_ipc,"library_load":{**loaded,"ldd_r_exit":linked.returncode,"ldd_r":text},"model_file_bytes":measured,
            "registration_sha256":REGISTRATION,"revision":reg["model_revision"],"files":reg["model_files"]}


def image_admit(role,issue,rel,pair,qsha):
    import torch
    edge=Fence(utc(pair["common_utc"]),utc(pair["common_until"]),issue["return_reserve_seconds"])
    edge.live()
    need(torch.cuda.is_available() and torch.cuda.device_count()==1,"expected one CUDA device")
    dev=torch.cuda.get_device_properties(0)
    need(gpuh(str(dev.uuid))==gpuh(GPUS[role]) and (dev.major,dev.minor)==(12,1) and "gb10" in dev.name.lower(),
         "CUDA reports different GPU")
    edge.live()
    f,total=torch.cuda.mem_get_info(0)
    sample={**role_binding(role,rel),"pair_sha256":digest(raw(pair)),"qualified_sha256":qsha,
            "row_sha256":pair["rows"][role]["row_sha256"],"cuda_free_bytes":int(f),"cuda_total_bytes":int(total),
            "device_name":dev.name,"sm":[dev.major,dev.minor],"host_kib":meminfo(),**stamp()}
    edge.live()
    return sample


def call(argv,timeout=20):
    return subprocess.run(argv,stdin=subprocess.DEVNULL,stdout=subprocess.PIPE,stderr=subprocess.PIPE,
                          timeout=timeout,check=True).stdout


def empty_site(role):
    kernel_uuid(role)
    v=rail(role)
    gpus=call(["nvidia-smi","--query-compute-apps=pid","--format=csv,noheader"]).decode().split()
    running=call(["docker","ps","-q","--no-trunc"]).decode().split()
    net=link_resources(parse(call(["rdma","-j","resource","show"])),v["hca"],{29633},
                       (Path("/proc/net/tcp").read_text(),Path("/proc/net/tcp6").read_text()))
    disks={}
    for p in Path("/sys/block").glob("nvme*n*/stat"):
        disks[p.parent.name]=int(p.read_text().split()[8])
    need(disks and not any(disks.values()) and not gpus and not running and not net["listeners"],"node, NVMe or port occupied")
    return {"rail":v,"compute_pids":gpus,"running_containers":running,"nvme_inflight":disks,**net,"host_kib":meminfo(),**stamp()}


def site_guard(fence=None):
    need(not os.path.lexists(PREP/"STOP") and not os.path.lexists(JOB/"STOP"),"owner STOP")
    if fence: return fence.live()-fence.reserve
    return 1800


def container(role,phase,issue,rel,work,pair_path=None,pair_sha=None,qsha=None):
    cpu=phase=="cpu"
    fence=None
    if not cpu:
        pair=check_pair(pinned_doc(pair_path,pair_sha),issue,rel["issue_sha256"])
        fence=Fence(utc(pair["common_utc"]),utc(pair["common_until"]),issue["return_reserve_seconds"])
        need(fence.live()>=issue["minimum_start_seconds"],"insufficient admission window")
    need(call(["docker","image","inspect","--format","{{.Id}}",IMAGE]).decode().strip()==IMAGE,"original image unavailable")
    name=f"{TAG}-{role.lower()}-{phase}"
    label={"galatea.ticket":TAG,"galatea.role":role,"galatea.phase":phase,"galatea.issue":rel["issue_sha256"]}
    prefix=["docker","create","--name",name,"--network","none","--pull","never","--read-only","--cap-drop","ALL",
            "--security-opt","no-new-privileges","--tmpfs","/tmp:rw,size=256m","--pids-limit","128",
            "-e","HOME=/tmp","-e","TMPDIR=/tmp","-e","TMP=/tmp","-e","TEMP=/tmp","-e","PYTHONDONTWRITEBYTECODE=1",
            "-e","HF_HUB_OFFLINE=1","-e","TRANSFORMERS_OFFLINE=1","--entrypoint","/usr/bin/timeout"]
    for k,v in label.items(): prefix+=["--label",k+"="+v]
    for top in sorted({n.split("/")[0] for n in issue["files"]}|{"ISSUE.json","release.json"}):
        prefix+=["--mount",f"type=bind,source={PREP/top},target=/bundle/{top},readonly"]
    if cpu:
        prefix+=["--runtime","runc","-e","CUDA_VISIBLE_DEVICES=","-e","NVIDIA_VISIBLE_DEVICES=void",
                 "--mount",f"type=bind,source={MODEL_PATHS[role]},target=/models/gemma,readonly"]
    else:
        prefix+=["--user",f"{os.geteuid()}:{os.getegid()}"]
        prefix+=["--gpus","device="+GPUS[role],"--mount",f"type=bind,source={pair_path.resolve()},target=/pair.json,readonly",
                 "--mount",f"type=bind,source={PREP/'qualified.json'},target=/qualified.json,readonly"]
    duration=min(1800 if cpu else 75,math.floor(site_guard(fence))-2)
    need(duration>0,"expired before container creation")
    argv=prefix+[IMAGE,"--kill-after=2s",str(duration),"python3","-B","/bundle/physical/duplex_qualification.py",
                 "image-"+phase,"--role",role,"--release-sha256",file_sha(PREP/"release.json")]
    if not cpu: argv+=["--pair-sha256",pair_sha,"--qualified-sha256",qsha]
    put(work/"create-intent.json",{"argv":argv,**stamp()})
    cid=None
    def inspect(ident):
        meta=parse(call(["docker","inspect","--format","{{json .}}",ident]))
        fields(meta,Name="/"+name,Image=IMAGE)
        fields(meta["Config"]["Labels"],**label)
        return meta
    try:
        site_guard(fence)
        cid=hexd(call(argv,60).decode().strip());meta=inspect(cid)
        cfg=meta["HostConfig"];fields(cfg,NetworkMode="none")
        requests=cfg.get("DeviceRequests") or []
        if cpu:
            fields(cfg,Runtime="runc");need(not requests,"GPU requested by CPU probe")
        else:
            fields(meta["Config"],User=f"{os.geteuid()}:{os.getegid()}")
            need(len(requests)==1 and requests[0]["DeviceIDs"]==[GPUS[role]],"admission GPU binding")
        put(work/"start-once.json",{"cid":cid,**stamp()});site_guard(fence)
        call(["docker","start",cid],min(45,max(1,site_guard(fence))))
        deadline=time.monotonic()+duration+5
        while inspect(cid)["State"]["Running"]:
            site_guard(fence);need(time.monotonic()<deadline,"probe exceeded time limit");time.sleep(.25)
        exit_code=int(call(["docker","wait",cid]).decode())
        # Separate stdout (machine JSON) from stderr without allocating a pseudo-terminal.
        logs=subprocess.run(["docker","logs",cid],capture_output=True,timeout=20,check=True)
        for n,b in (("stdout.log",logs.stdout),("stderr.log",logs.stderr)):
            with (work/n).open("xb") as f: f.write(b)
        state=inspect(cid)["State"]
        fields(state,Running=False,ExitCode=exit_code)
        terminal={"cid":cid,"exit":exit_code,"oom":state["OOMKilled"],"wait_completed":True,
                  "runtime":cfg["Runtime"],"device_requests":requests,"started_at":state["StartedAt"],
                  "finished_at":state["FinishedAt"],"stdout_sha256":digest(logs.stdout),"stderr_sha256":digest(logs.stderr)}
        put(work/"container-exit.json",terminal)
        need(exit_code==0 and not state["OOMKilled"],"qualification/admission process failed")
        site_guard(fence)
        return parse(logs.stdout),terminal
    finally:
        # A missing create ACK is never retried. Only inspect and remove our exact labelled container.
        try:
            mine=inspect(cid or name); hexd(mine["Id"])
        except (subprocess.SubprocessError,ValueError):
            mine=None
        if mine:
            if mine["State"]["Running"]:
                call(["docker","stop","--time","2",mine["Id"]],10)
                call(["docker","wait",mine["Id"]],10)
            call(["docker","rm",mine["Id"]],15)


def host_check(args):
    role=args.role;host(role)
    issue,rel=verify(PREP,args.release_sha256)
    for name,spec in issue["files"].items(): member(PREP,name,spec)
    need(not os.path.lexists(JOB),"previously installed or consumed physical root")
    phase="cpu" if args.cmd=="host-cpu" else "admit"
    work=PREP/(phase+"-01");work.mkdir(mode=0o700,exist_ok=False)
    if phase=="cpu":
        observed_gpu=kernel_uuid(role)
        observation,terminal=container(role,phase,issue,rel,work)
        fields(observation,revision=issue["model"]["revision"],files=issue["model"]["files"],registration_sha256=REGISTRATION)
        q={**role_binding(role,rel),"owner":"Cedar","owner_thread":CEDAR,"gpu_uuid":observed_gpu,
           "parameters":{"MODEL":{"path":str(MODEL_PATHS[role]),**issue["model"]}},
           "model_file_bytes":observation["model_file_bytes"],"library_load":observation["library_load"],"stage_ipc":observation["stage_ipc"],
           "registration_sha256":REGISTRATION,"cpu_exit":terminal["exit"],"cpu_cid":terminal["cid"],"cpu_gpu_requests":0,
           "cpu_oom":terminal["oom"],"cpu_runtime":terminal["runtime"],"container":terminal,"rail":rail(role),**stamp()}
        checked_qualification(q,issue,rel,role);put(PREP/"qualified.json",q)
        return {"qualified_sha256":file_sha(PREP/"qualified.json")}
    pair=check_pair(pinned_doc(args.pair,args.pair_sha256),issue,rel["issue_sha256"])
    checked_qualification(pinned_doc(PREP/"qualified.json",args.qualified_sha256),issue,rel,role)
    fence=Fence(utc(pair["common_utc"]),utc(pair["common_until"]),issue["return_reserve_seconds"])
    need(fence.live()>=issue["minimum_start_seconds"],"insufficient common admission time")
    put(work/"site-before.json",empty_site(role))
    observed,terminal=container(role,phase,issue,rel,work,args.pair,args.pair_sha256,args.qualified_sha256)
    put(PREP/"admission.json",observed)
    outer={**role_binding(role,rel),"row_sha256":pair["rows"][role]["row_sha256"],"pair_sha256":args.pair_sha256,
           "qualified_sha256":args.qualified_sha256,"admission_sha256":file_sha(PREP/"admission.json"),
           "owner":"Cedar","owner_thread":CEDAR,**terminal,"passed":observed["cuda_free_bytes"]>=issue["reserve_mib"]*2**20,**stamp()}
    put(PREP/"admission-receipt.json",outer)
    checked_admission(observed,outer,issue,rel,role,pair,args.qualified_sha256,outer["admission_sha256"])
    return {"admission_sha256":outer["admission_sha256"],"admission_receipt_sha256":file_sha(PREP/"admission-receipt.json")}


def install(args):
    role=args.role;host(role);site_guard()
    issue,rel=verify(PREP,args.release_sha256)
    b=pinned_doc(args.control/"bindings.json",args.bindings_sha256)
    fields(b,release_sha256=args.release_sha256,launcher="Cedar",launcher_thread=CEDAR)
    blobs={r:read_pin(child(args.control,b["nodes"][r]["lease_file"]),b["nodes"][r]["lease_sha256"]) for r in ROLES}
    docs,start,end=leases(issue,b,blobs,rel["issue_sha256"])
    need(Fence(start,end,issue["return_reserve_seconds"]).live()>=issue["minimum_start_seconds"],"insufficient installation time")
    own=docs[role]
    for n,k in (("qualified","qualified_sha256"),("admission","admission_sha256"),("admission-receipt","admission_receipt_sha256")):
        read_pin(PREP/(n+".json"),own[k])
    need(not os.path.lexists(JOB) and not os.path.lexists(PREP/"bindings.json"),"installation already consumed")
    JOB.parent.mkdir(mode=0o700,exist_ok=True);JOB.mkdir(mode=0o700,exist_ok=False)
    put(JOB/"lease.json",own);put(PREP/"bindings.json",b)
    fields(b["nodes"][role],lease_sha256=file_sha(JOB/"lease.json"))
    need(file_sha(PREP/"bindings.json")==args.bindings_sha256,"binding installation changed bytes")
    witness={"ticket":TAG,"role":role,"lease_sha256":file_sha(JOB/"lease.json"),"row_sha256":own["row_sha256"],
             "bindings_sha256":args.bindings_sha256}
    put(JOB/"lease-witness.json",witness)
    return witness


def main():
    p=argparse.ArgumentParser(description=__doc__);s=p.add_subparsers(dest="cmd",required=True)
    for cmd in ("host-cpu","image-cpu","host-admit","image-admit","install","unused"):
        a=s.add_parser(cmd);a.add_argument("--role",choices=ROLES,required=True);a.add_argument("--release-sha256",required=True)
        if cmd=="host-admit": a.add_argument("--pair",type=Path,required=True)
        if cmd in ("host-admit","image-admit"): a.add_argument("--pair-sha256",required=True)
        if cmd in ("host-admit","image-admit"): a.add_argument("--qualified-sha256",required=True)
        if cmd=="install":
            a.add_argument("--control",type=Path,required=True);a.add_argument("--bindings-sha256",required=True)
        if cmd=="unused":
            a.add_argument("--window",type=Path,required=True);a.add_argument("--window-sha256",required=True)
            a.add_argument("--out",type=Path,required=True)
    args=p.parse_args()
    if args.cmd in ("image-cpu","image-admit"):
        root=Path("/bundle");sys.path.insert(0,str(root))
        rel=pinned_doc(root/"release.json",args.release_sha256);issue=pinned_doc(root/"ISSUE.json",rel["issue_sha256"])
        validate_physical_source(issue)
        if args.cmd=="image-cpu": result=image_cpu(root,issue)
        else:
            pair=check_pair(pinned_doc(Path("/pair.json"),args.pair_sha256),issue,rel["issue_sha256"])
            checked_qualification(pinned_doc(Path("/qualified.json"),args.qualified_sha256),issue,rel,args.role)
            result=image_admit(args.role,issue,rel,pair,args.qualified_sha256)
    elif args.cmd=="install": result=install(args)
    elif args.cmd=="unused":
        host(args.role);issue,rel=verify(PREP,args.release_sha256)
        window=pinned_doc(args.window,args.window_sha256)
        role=args.role
        fields(window,ticket=TAG,node=HOSTS[role],role=role,issue_sha256=rel["issue_sha256"],state="RESERVED",
               previous_state="RELEASED",ledger_writer="Claude",body=issue["nodes"][role]["reservation_text"])
        line=f"{window['utc']} RESERVED until {window['until']} | {window['body']} | Spark {role} | {TAG}"
        fields(window,row=line,row_sha256=digest(line.encode()))
        need(os.path.lexists(PREP/"STOP") or utc(stamp()["utc"])>=utc(window["until"]),"open reservation needs owner STOP")
        allowed={"lease.json","lease-witness.json","lease-pinned.json","STOP"}
        def no_business():
            need(not JOB.exists() or (JOB.is_dir() and JOB.resolve()==JOB and
                 {p.name for p in JOB.iterdir()}<=allowed),"claimed business requires its own waited process and first TAR")
        no_business()
        phase=PREP/"admit-01"
        # A create/start intent without a waited terminal is UNKNOWN, even on an idle node.
        probe=None
        if (phase/"create-intent.json").exists():
            probe=parse((phase/"container-exit.json").read_bytes());fields(probe,wait_completed=True)
            hexd(probe["cid"])
        site=empty_site(role)
        if (phase/"site-before.json").is_file():
            from duplex_runtime import cleared_links
            need(cleared_links(parse((phase/"site-before.json").read_bytes()),site),"registered HCA resources remain")
        no_business()
        result={**role_binding(role,rel),"unused_reservation":not phase.exists(),"business_not_started":True,
                "supervisor_absent":True,"admission_settled":True,"admission_exit":probe,"clear":True,"device_idle":True,
                "registered_links_restored":True,"row_sha256":window["row_sha256"],"site":site,**stamp()}
        put(args.out,result)
    else: result=host_check(args)
    print(raw(result).decode(),end="")


if __name__=="__main__": main()
