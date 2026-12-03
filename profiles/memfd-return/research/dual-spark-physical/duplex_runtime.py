"""Spark-only operations. Fixture transports are in the external CPU test root."""
import asyncio
import contextlib
import ctypes
import hashlib
import json
import os
from pathlib import Path
import platform
import pwd
import re
import signal
import socket
import sys
import time
if __name__ == "__main__":
    sys.path.insert(0,str(Path(__file__).resolve().parent))
from duplex_contract import (TAG,ROLES,HOSTS,GPUS,IMAGE,CEDAR,PREP,JOB,identity,leases,member,child,
                             digest,file_sha,fields,fsdir,hexd,need,parse,proc_birth,put,raw,read_pin,
                             stamp,unpack,utc,validate_physical_source)
from duplex_evidence import archive,stage_result


async def command(argv,*,timeout=15,outputs=None,exit_record=None):
    options=dict(start_new_session=True,stdin=asyncio.subprocess.DEVNULL)
    if outputs:
        options.update(stdout=outputs[0],stderr=outputs[1])
    else:
        options.update(stdout=asyncio.subprocess.PIPE,stderr=asyncio.subprocess.PIPE)
    proc=await asyncio.create_subprocess_exec(*argv,**options)
    born=proc_birth(proc.pid)
    cancelled=False
    try:
        out,err=await asyncio.wait_for(proc.communicate(),timeout)
        need(proc.returncode==0, f"{argv[0]} {argv[1]} exit {proc.returncode}: "+(err or b"")[-512:].decode(errors="replace"))
        return (out or b"").decode().strip()
    finally:
        if proc.returncode is None:
            cancelled=True
            with contextlib.suppress(ProcessLookupError): os.killpg(proc.pid,signal.SIGKILL)
        await proc.wait()
        if exit_record is not None:
            put(exit_record,{"pid":proc.pid,"birth_ticks":born,"wait_completed":True,"exit":proc.returncode,
                             "bounded_termination":cancelled,**stamp()})


def process_matches(pid,birth):
    return type(pid) is int and pid>0 and type(birth) is str and proc_birth(pid)==birth


VERBS_EXPORTS=("gb_open","gb_get_info","gb_send","gb_send_acquire","gb_send_cancel","gb_send_commit",
               "gb_recv","gb_recv_release","gb_shutdown","gb_close","gb_last_error")


def verify_elf(p):
    with p.open("rb") as f: h=f.read(64)
    need(len(h)==64 and h[:6]==b"\x7fELF\x02\x01" and int.from_bytes(h[16:18],"little")==3
         and int.from_bytes(h[18:20],"little")==183,"expected little-endian ELF64 AArch64 shared object")


def qualify_lib(p):
    verify_elf(p)
    need(platform.machine()=="aarch64","native ARM CPU loader required")
    library=ctypes.CDLL(str(p.resolve()),mode=os.RTLD_NOW|os.RTLD_LOCAL)
    for symbol in VERBS_EXPORTS: getattr(library,symbol)
    return {"path":"native/libgalatea_roce.so","sha256":file_sha(p),"machine":"aarch64","loaded":True,
            "exports":list(VERBS_EXPORTS)}


def link_resources(rdma, hca, ports, tcp_tables):
    need(ports and all(type(p) is int and 0<p<65536 for p in ports), "unregistered control port")
    rows=[r for r in rdma if r["ifname"]==hca]
    need(len(rows)==1, "registered HCA absent or ambiguous")
    counts={key:rows[0][key] for key in ("qp","cq","mr","pd","ctx")}
    need(all(type(n) is int and n>=0 for n in counts.values()),"invalid HCA resource counts")
    listeners=[]
    for table in tcp_tables:
        for line in table.splitlines()[1:]:
            cols=line.split()
            if len(cols)>9 and cols[3]=="0A" and int(cols[1].split(":")[-1],16) in ports:
                listeners.append({"address_hex":cols[1],"inode":cols[9]})
    return {"hca":hca,"rdma_counts":counts,"control_ports":sorted(ports),"listeners":listeners}


def cleared_links(before, after):
    return all(before[k]==after[k] for k in ("hca","rdma_counts","control_ports","listeners"))


class Physical:
    scope="physical"

    def __init__(self,role,issue,binding,iq,binding_sha):
        self.job,self.role,self.issue,self.binding,self.iq=JOB,role,issue,binding,iq
        self.bindings_sha=hexd(binding_sha)
        self.name=TAG+"-"+role.lower()
        self.ident=None;self.cid=None;self.init_pid=None;self.init_birth=None;self.guardian=None
        validate_physical_source(issue)
        fields(issue,header_entry="station/header_entry.py",stage_entry="station/stage_entry.py")
        need(socket.gethostname()==HOSTS[role] and platform.machine()=="aarch64" and
             pwd.getpwuid(os.getuid()).pw_name=="site-operator","not designated Spark host/account")
        need(Path(__file__).resolve()==PREP/"physical/duplex_runtime.py","unexpected installed source location")
        for name in ("physical/duplex_runtime.py","physical/duplex_node.py","physical/duplex_contract.py",
                     "physical/duplex_evidence.py"):
            member(PREP,name,issue["files"][name])

    def claim(self,ident,docs,blobs,fence):
        self.ident,self.fence=ident,fence
        self.node=self.issue["nodes"][self.role]
        need(JOB.is_dir() and JOB.resolve()==JOB and PREP.resolve()==PREP,"unexpected physical root")
        need(read_pin(JOB/"lease.json",ident["lease_sha256"])==blobs[self.role],"actual local lease differs")
        need(not os.path.lexists(PREP/"STOP") and not os.path.lexists(JOB/"STOP"),"owner STOP")
        # The reservation already owns this directory; it must be a fresh operational surface.
        allowed={"lease.json","lease-witness.json","lease-pinned.json"}
        need(not {p.name for p in JOB.iterdir()}-allowed,"existing consumed/UNKNOWN physical surface")
        put(JOB/"supervisor-once.json",{**ident,"pid":os.getpid(),"birth_ticks":proc_birth(os.getpid()),
                                      "parent_pid":os.getppid(),"parent_birth_ticks":proc_birth(os.getppid()),
                                      "common_utc":fence.start.isoformat(),"common_until":fence.end.isoformat(),**stamp()})
        (JOB/"stages").mkdir()
        self.guard()

    def guard(self):
        need(not os.path.lexists(PREP/"STOP") and not os.path.lexists(JOB/"STOP"),"local STOP")
        read_pin(JOB/"lease.json",self.ident["lease_sha256"])
        read_pin(PREP/"bindings.json",self.bindings_sha)
        self.fence.live()
        if self.init_pid is not None:
            need(process_matches(self.init_pid,self.init_birth),"header container exited")

    def local_sources(self):
        release=parse(read_pin(PREP/"release.json",self.binding["release_sha256"]))
        pkg=self.binding["package_sha256"]
        fields(release,ticket=TAG,issue_sha256=self.iq,archive_sha256=pkg)
        need(file_sha(PREP/(TAG+".zip"))==pkg,"different materialized dual package")
        pins=self.binding["nodes"][self.role]
        q=parse(read_pin(PREP/"qualified.json",pins["qualified_sha256"]))
        adm=parse(read_pin(PREP/"admission.json",pins["admission_sha256"]))
        outer=parse(read_pin(PREP/"admission-receipt.json",pins["admission_receipt_sha256"]))
        from duplex_ticket import checked_qualification
        checked_qualification(q,self.issue,release,self.role)
        lib=self.issue["station"]["library"]
        verify_elf(member(PREP,lib,self.issue["files"][lib]))
        fields(q["library_load"],path=lib,sha256=self.issue["files"][lib]["sha256"],machine="aarch64",
               loaded=True,exports=list(VERBS_EXPORTS))
        shared=dict(ticket=TAG,role=self.role,node=HOSTS[self.role],gpu_uuid=GPUS[self.role],image=IMAGE,
                    issue_sha256=self.iq,package_sha256=pkg,qualified_sha256=pins["qualified_sha256"],
                    row_sha256=pins["row_sha256"],pair_sha256=self.binding["pair_sha256"])
        fields(adm,**shared,sm=[12,1])
        fields(outer,**shared,admission_sha256=pins["admission_sha256"],exit=0,oom=False,passed=True,wait_completed=True)
        need(type(adm["cuda_free_bytes"]) is type(adm["cuda_total_bytes"]) is int
             and adm["cuda_total_bytes"]>=adm["cuda_free_bytes"]>=12288*2**20,"signed admission below reserve")
        own=parse((JOB/"lease.json").read_bytes())
        need(utc(own["utc"])<=utc(adm["utc"])<utc(own["until"]),"admission outside local lease")
        model=own["validated_parameters"]["MODEL"]
        fields(q["parameters"],MODEL=model)
        fields(model,path=self.node["model_path"])
        need(digest(raw({"revision":model["revision"],"files":model["files"]}))==self.issue["model_sha256"],
             "qualified model identity")
        for k,r in self.issue["files"].items(): member(PREP,k,r)
        entries=self.issue["files"]
        self.mount_roots=sorted({k.split("/")[0] for k in entries})
        for name in self.mount_roots:
            p=child(PREP,name)
            if p.is_dir():
                members=set()
                for f in p.rglob("*"):
                    need(not f.is_symlink(),"indirect staged source")
                    if f.is_file(): members.add(f.relative_to(PREP).as_posix())
                need(members=={k for k in entries if k.startswith(name+"/")},"unexpected staged source "+name)

    async def prepare(self):
        # No container, CUDA, RDMA or GPU interface before the dual-ready authorization.
        await asyncio.to_thread(self.local_sources)
        self.guard()
        return {"registered_host":self.role,"source_verified":True,"local_pid":os.getpid(),
                "birth_ticks":proc_birth(os.getpid()),"mode":"cpu-material-only"}

    async def occupancy(self):
        uuid=await command(["nvidia-smi","--query-gpu=uuid","--format=csv,noheader"])
        need(uuid==GPUS[self.role],"different installed GPU")
        compute=(await command(["nvidia-smi","--query-compute-apps=pid","--format=csv,noheader"])).splitlines()
        running=(await command(["docker","ps","--no-trunc","-q"])).splitlines()
        mem={k:int(line.split()[1]) for line in Path("/proc/meminfo").read_text().splitlines()
             if (k:=line.partition(":")[0]) in ("MemFree","MemAvailable","Cached")}
        registered=self.issue["station"]
        ports={registered["verbs_port"],registered["header_port"]}
        hca=self.issue["nodes"][self.role]["ib_device"]
        rdma=parse(await command(["rdma","-j","resource","show"]))
        net=link_resources(rdma,hca,ports,(Path("/proc/net/tcp").read_text(),Path("/proc/net/tcp6").read_text()))
        return {"gpu_uuid":uuid,"compute_pids":compute,"running_containers":running,"host_kib":mem,**net,**stamp()}

    def env(self,phase,request):
        work="/job/stages/"+request["stage"]
        return {"DUPLEX_TAG":TAG,"DUPLEX_ROLE":self.role,"DUPLEX_SESSION":self.ident["session"],
                "DUPLEX_STAGE":phase,"DUPLEX_STAGE_NONCE":request["stage_nonce"],"DUPLEX_JOB":"/job",
                "DUPLEX_STOP":"/job/STOP","DUPLEX_ISSUE":"/bundle/ISSUE.json","DUPLEX_UNTIL":request["until"],
                "DUPLEX_INPUT":work+"/request.json","DUPLEX_OUTPUT":"/job/header-ready.json" if phase=="endpoint"
                else work+"/result.json"}

    async def inspect(self):
        info=parse(await command(["docker","inspect","--format","{{json .}}",self.cid or self.name]))
        fields(info["Config"]["Labels"],**{"galatea.ticket":TAG,"galatea.role":self.role,
               "galatea.session":self.ident["session"],"galatea.issue":self.iq})
        fields(info,Image=IMAGE,Name="/"+self.name)
        hexd(info["Id"])
        need(not self.cid or info["Id"]==self.cid,"owned container identity changed")
        return info

    async def launch_header(self,req):
        self.guard()
        occ=await self.occupancy()
        put(JOB/"before-start.json",occ)
        need(not occ["listeners"] and not occ["compute_pids"] and not occ["running_containers"] and occ["host_kib"]["MemAvailable"]>=12288*1024,
             "occupied host or insufficient host RAM")
        need((await command(["docker","image","inspect","--format","{{.Id}}",IMAGE]))==IMAGE,"original image unavailable")
        prefix=["docker","create","--name",self.name,"--pull","never","--network","host","--ipc","host",
                "--read-only","--tmpfs","/tmp:rw,exec,size=8g","--cap-drop","ALL","--security-opt","no-new-privileges",
                "--user",f"{os.getuid()}:{os.getgid()}","--ulimit","memlock=-1:-1","--pids-limit","2048",
                "--gpus","device="+GPUS[self.role],"--hostname",HOSTS[self.role],"--entrypoint","python3","-w","/bundle"]
        for k,v in {"ticket":TAG,"role":self.role,"session":req["session"],"issue":self.iq}.items():
            prefix+=["--label","galatea."+k+"="+v]
        for dev in self.node["rdma_devices"]: prefix+=["--device",dev+":"+dev]
        for name in self.mount_roots+["ISSUE.json"]:
            prefix+=["--mount",f"type=bind,source={PREP/name},target=/bundle/{name},readonly"]
        prefix+=["--mount",f"type=bind,source={self.node['model_path']},target=/models/gemma,readonly",
                 "--mount",f"type=bind,source={JOB},target=/job",
                 "--mount",f"type=bind,source={JOB}/lease.json,target=/job/lease.json,readonly",
                 "--mount",f"type=bind,source={JOB}/supervisor-once.json,target=/job/supervisor-once.json,readonly"]
        env={**self.env("endpoint",req),"PYTHONDONTWRITEBYTECODE":"1","PYTHONUNBUFFERED":"1",
             "HF_HUB_OFFLINE":"1","TRANSFORMERS_OFFLINE":"1","VLLM_USE_V2_MODEL_RUNNER":"0",
             "TMPDIR":"/tmp","TEMP":"/tmp","TMP":"/tmp","HF_HOME":"/tmp/hf","HOME":"/tmp",
             "PYTHONPATH":"/bundle:/bundle/physical:/bundle/index:/bundle/kit/channels:/bundle/science","VLLM_USAGE_STATS_NO_USAGE_STATS":"1"}
        for k,v in env.items(): prefix+=["-e",k+"="+v]
        argv=prefix+[IMAGE,"-B","/bundle/"+self.issue["header_entry"]]
        put(JOB/"container-intent.json",{**self.ident,"argv":argv,**stamp()})
        self.guard()
        self.cid=hexd(await command(argv,timeout=55))
        put(JOB/"cid.json",{"cid":self.cid,**stamp()})
        await self.inspect();self.guard()
        put(JOB/"start-once.json",{"cid":self.cid,**stamp()})
        await command(["docker","start",self.cid],timeout=45)
        meta=await self.inspect()
        need(meta["State"]["Running"],"header failed to start")
        self.init_pid=meta["State"]["Pid"];self.init_birth=proc_birth(self.init_pid)
        need(self.init_birth,"no live init PID")
        put(JOB/"container-process.json",{"cid":self.cid,"pid":self.init_pid,"birth_ticks":self.init_birth,**stamp()})
        ready=JOB/"header-ready.json"
        while not ready.exists():
            self.guard();await asyncio.sleep(.1)
        need(not ready.is_symlink(),"indirect header registration")
        value=parse(ready.read_bytes())
        ns_pid=int(next(line for line in Path(f"/proc/{self.init_pid}/status").read_text().splitlines()
                        if line.startswith("NSpid:")).split()[-1])
        fields(value,**self.ident,
               stage="endpoint",scope="physical",transport="verbs_rc",pid=ns_pid,birth_ticks=self.init_birth)

    async def operation(self,step,request):
        out=JOB/"stages"/step
        out.mkdir()
        put(out/"request.json",request)
        if step=="register":
            # Separate process remains able to settle the container if this agent/SSH is killed.
            self.guardian=await asyncio.create_subprocess_exec(sys.executable,"-I","-B",str(PREP/"physical/duplex_node.py"),
                self.role,"watchdog",self.iq,self.bindings_sha,stdin=asyncio.subprocess.DEVNULL,
                stdout=asyncio.subprocess.DEVNULL,stderr=asyncio.subprocess.DEVNULL,start_new_session=True)
            while not (JOB/"watchdog-ready.json").exists():
                need(self.guardian.returncode is None,"detached watchdog failed")
                self.guard()
                await asyncio.sleep(.05)
            await self.launch_header(request)
        self.guard()
        need(self.cid and (await self.inspect())["State"]["Running"],"live owned endpoint required")
        args=["docker","exec"]
        for k,v in self.env(step,request).items(): args+=["-e",k+"="+v]
        args += [self.cid,"python3","-B","/bundle/"+self.issue["stage_entry"]]
        put(out/"exec-once.json",{"argv":args,"cid":self.cid,**stamp()})
        with (out/"stdout.log").open("xb") as o,(out/"stderr.log").open("xb") as e:
            await command(args,timeout=request["budget"]["timeout_seconds"],outputs=(o,e),exit_record=out/"exec-exit.json")
        self.guard()
        return await asyncio.to_thread(stage_result,JOB,self.role,self.issue,request,self.scope)

    async def stop_owned(self):
        if not (JOB/"container-intent.json").exists(): return {"owned_start_intent":False,"container_waited":False}
        if (JOB/"cid.json").exists(): self.cid=hexd(parse((JOB/"cid.json").read_bytes())["cid"])
        info=await self.inspect()
        cid=info["Id"]
        state=info["State"]
        if state["Status"]=="created":
            await command(["docker","rm",cid])
            return {"cid":cid,"created_only":True,"container_waited":False,"exit":None}
        if state["Running"]:
            await command(["docker","stop","--time","8",cid],timeout=18)
        info=await self.inspect();state=info["State"]
        need(not state["Running"] and state["Status"] in ("exited","dead"),"container exit UNKNOWN")
        code=int(await command(["docker","wait",cid],timeout=12))
        need(code==state["ExitCode"],"inconsistent exit/readback")
        return {"cid":cid,"container_waited":True,"exit":code,"oom":state["OOMKilled"],
                "started":state["StartedAt"],"finished":state["FinishedAt"]}

    async def settle(self,terminal):
        with contextlib.suppress(FileExistsError): put(JOB/"STOP",{"reason":terminal["outcome"],**stamp()})
        observed=None
        try:
            observed=await self.stop_owned()
            put(JOB/"process-exit.json",{**self.ident,**observed,**stamp()})
            if terminal["outcome"]!="interrupted" and observed.get("container_waited"):
                need(not observed["oom"] and observed["exit"] in (0,143),"unexpected header exit or OOM")
            return {"settled":True,"process_exit":observed}
        finally:
            if self.guardian is not None and observed is not None:
                with contextlib.suppress(FileExistsError): put(JOB/"watchdog-finish.json",self.ident)
                with contextlib.suppress(TimeoutError): await asyncio.wait_for(self.guardian.wait(),8)

    async def archive(self):
        return await asyncio.to_thread(archive,JOB,self.ident)

    async def watchdog(self):
        once=parse((JOB/"supervisor-once.json").read_bytes())
        self.ident=identity(self.role,self.binding,once["session"],self.iq)
        fields(once,**self.ident)
        end=utc(once["common_until"])
        margin=self.issue["return_reserve_seconds"]
        mono=time.monotonic()+(end-utc(stamp()["utc"])).total_seconds()-margin
        put(JOB/"watchdog-ready.json",{**self.ident,"pid":os.getpid(),"birth_ticks":proc_birth(os.getpid()),**stamp()})
        while not (JOB/"watchdog-finish.json").is_file():
            alive=process_matches(once["pid"],once["birth_ticks"])
            if not alive or time.monotonic()>=mono or (end-utc(stamp()["utc"])).total_seconds()<=margin:
                with contextlib.suppress(FileExistsError): put(JOB/"STOP",{"reason":"independent expiry/parent death",**stamp()})
                if not alive or not (JOB/"process-exit.json").exists():
                    try:
                        report=await self.stop_owned()
                    except Exception as e:
                        report={"state":"UNKNOWN","error":repr(e)}
                    put(JOB/"watchdog-stop.json",{**self.ident,**report,**stamp()})
                if not alive:
                    with contextlib.suppress(Exception): await self.archive()
                return 0
            await asyncio.sleep(.25)
        return 0

    async def readback(self,reader,output):
        message=parse(await asyncio.wait_for(reader.readline(),15))
        fields(message,action="readback",role=self.role)
        env=message["envelope"];fields(env,binding=self.binding,session=message["session"])
        leases(self.issue,self.binding,unpack(env),self.iq)
        self.ident=identity(self.role,self.binding,message["session"],self.iq)
        owner=parse((JOB/"supervisor-once.json").read_bytes())
        fields(owner,**self.ident)
        # Observe supervisor identity after the prior client wait. No registration or business is replayed.
        waiter_path=JOB/"supervisor-wait.json"
        remote_wait=parse(waiter_path.read_bytes()) if waiter_path.is_file() else None
        if remote_wait:
            fields(remote_wait,**self.ident,child_pid=owner["pid"],child_birth_ticks=owner["birth_ticks"],
                   parent_pid=owner["parent_pid"],parent_birth_ticks=owner["parent_birth_ticks"],waited=True)
        alive=process_matches(owner["pid"],owner["birth_ticks"])
        parent_alive=process_matches(owner["parent_pid"],owner["parent_birth_ticks"])
        need(not alive and not parent_alive,"original supervisor or its parent still running")
        guardian_path=JOB/"watchdog-ready.json"
        if guardian_path.exists():
            g=parse(guardian_path.read_bytes())
            deadline=time.monotonic()+25
            while process_matches(g["pid"],g["birth_ticks"]) and time.monotonic()<deadline:
                await asyncio.sleep(.2)
            need(not process_matches(g["pid"],g["birth_ticks"]),"independent watchdog still running")
        occ=await self.occupancy()
        prior=next((p for p in (JOB/"process-exit.json",JOB/"watchdog-stop.json") if p.is_file()),None)
        evidence=parse(prior.read_bytes()) if prior else {"state":"UNKNOWN"}
        settled=(evidence.get("container_waited") is True or evidence.get("created_only") is True or
                 evidence.get("owned_start_intent") is False)
        idle=not occ["compute_pids"] and not occ["running_containers"]
        baseline=JOB/"before-start.json"
        links=cleared_links(parse(baseline.read_bytes()),occ) if baseline.is_file() else not (JOB/"container-intent.json").exists()
        clearance={"clear":bool(settled and idle and links and remote_wait),"supervisor_alive":alive,
                   "supervisor_wait":remote_wait,"waiter_alive":parent_alive,"device_idle":idle,
                   "registered_links_restored":links,"process_exit":evidence,"occupancy":occ,**stamp()}
        close_path=JOB/"station-link-close.json"
        if close_path.is_file():
            app_close=parse(close_path.read_bytes())
            fields(app_close,**self.ident)
            clearance["station_link_close"]={key:app_close[key] for key in
                    ("qp_destroyed","cqs_destroyed","mrs_deregistered","socket_closed")}
            clearance["station_link_close_sha256"]=file_sha(close_path)
        clearance_path=JOB/"clearance.json"
        if not clearance_path.exists():
            put(clearance_path,{**self.ident,**clearance})
        first=parse(clearance_path.read_bytes())
        fields(first,**self.ident)
        arc=await self.archive()
        from duplex_evidence import raw_attempts
        attempts=raw_attempts(JOB,self.role)
        consumption=None
        outer_path=JOB/"outer-mount30.json"
        if self.role=="A" and outer_path.is_file():
            from duplex_evidence import consumption_files
            try:
                outer=parse(outer_path.read_bytes());fields(outer,**self.ident,scope=self.scope)
                signed={k:v for k,v in outer["data"]["consumer_originals"].items()}
                live={}
                for spec in signed.values():
                    actual=member(JOB,spec["path"],spec)
                    live[spec["path"]]={"bytes":actual.stat().st_size,"sha256":file_sha(actual)}
                consumption_files(live,outer)
                index=parse(read_pin(JOB/"raw-files.json",arc["member_index_sha256"]))
                fields(index,**self.ident)
                originals=consumption_files(index["files"],outer)
                fields(index["files"]["outer-mount30.json"],sha256=file_sha(outer_path))
                consumption={"verified":True,"outer_sha256":file_sha(outer_path),"files":originals}
            except (KeyError,TypeError,ValueError,OSError) as err:
                consumption={"verified":False,"error":str(err)}
        output({**self.ident,"scope":self.scope,"action":"readback","clearance":clearance,
                "first_clearance_sha256":file_sha(clearance_path),"archive":arc,"consumer_readback":consumption,"returned_attempts":attempts})
        return 0


if __name__=="__main__":
    import argparse
    parser=argparse.ArgumentParser(description="Read-only original ARM image CPU library qualification")
    parser.add_argument("mode",choices=("qualify-lib",))
    parser.add_argument("library",type=Path)
    args=parser.parse_args()
    sys.stdout.buffer.write(raw(qualify_lib(args.library)))

