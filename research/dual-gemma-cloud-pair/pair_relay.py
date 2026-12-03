"""Relay two immutable handoffs via an owner-controlled host and two independent SSH aliases or mounts."""
import argparse
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
import time
from uuid import uuid4

import pair
from cloud_common import check, positive, publish, read, safe_id, sync_dir
from cloud_stage import sha
from pair_transfer import ROLES


REMOTE = """
import hashlib,os,sys
from pathlib import Path
op,arg,h=sys.argv[1:4]
p=Path(arg)
if op=='probe': sys.exit(0 if p.is_file() else 3)
if op=='mkdir': p.mkdir(parents=True,exist_ok=True);sys.exit(0)
if op=='verify':
    if not p.is_file():sys.exit(3)
    with p.open('rb') as f: value=hashlib.file_digest(f,'sha256').hexdigest()
    sys.exit(0 if value==h else 7)
tmp=Path(sys.argv[4])
with tmp.open('r+b') as f:
    if hashlib.file_digest(f,'sha256').hexdigest()!=h:sys.exit(7)
    f.flush();os.fsync(f.fileno())
try:os.link(tmp,p)
except FileExistsError:
    with p.open('rb') as f:
        if hashlib.file_digest(f,'sha256').hexdigest()!=h:sys.exit(7)
tmp.unlink()
fd=os.open(p.parent,os.O_RDONLY);os.fsync(fd);os.close(fd)
"""


@dataclass
class Endpoint:
    address:str
    path:Path
    deadline:float

    def left(self):
        left=self.deadline-time.monotonic()
        check(left>0,"closed transfer window")
        return left

    @property
    def local(self):
        return self.address=="local"

    def shell(self,op,name,digest="",tmp=None,absent=False):
        dest=self.path/name
        cmd=["python3","-c",REMOTE,op,str(dest),digest]
        if tmp: cmd.append(str(tmp))
        rc=subprocess.run(["ssh",*ssh_opts(),self.address,shlex.join(cmd)],stdin=subprocess.DEVNULL,
                          timeout=self.left(),check=False).returncode
        check(rc==0 or (absent and rc==3),"remote "+op+" failed or original bytes disagree")
        return rc==0

    def exists(self,name):
        return (self.path/name).is_file() if self.local else self.shell("probe",name,absent=True)

    def get(self,name,stage,expected=None):
        check(self.exists(name),"source member is missing")
        local=stage/name
        if local.exists():
            check(expected is not None and sha(local)==expected,"unverified prior relay staging file")
            return local,0
        with tempfile.NamedTemporaryFile(dir=stage,delete=False,prefix=".relay-download-") as tmp:
            tmpname=Path(tmp.name)
        try:
            if self.local:
                shutil.copyfile(self.path/name,tmpname)
            else:
                subprocess.run(["scp","-B",*ssh_opts(),self.address+":"+str(self.path/name),str(tmpname)],
                               stdin=subprocess.DEVNULL,timeout=self.left(),check=True)
            value=sha(tmpname)
            check(expected is None or value==expected,"different source transfer bytes")
            with tmpname.open("r+b") as f:os.fsync(f.fileno())
            os.link(tmpname,local);sync_dir(stage)
        finally:
            tmpname.unlink(missing_ok=True)
        return local,local.stat().st_size

    def put(self,src):
        name=src.name; value=sha(src); dest=self.path/name
        self.left()
        if self.local:
            self.path.mkdir(parents=True,exist_ok=True)
            if dest.exists():
                check(sha(dest)==value,"conflicting destination receipt")
                return 0
            with tempfile.NamedTemporaryFile(dir=self.path,delete=False,prefix=".relay-upload-") as fd:
                tmp=Path(fd.name)
            try:
                shutil.copyfile(src,tmp)
                check(sha(tmp)==value,"destination hash differs")
                with tmp.open("r+b") as f:os.fsync(f.fileno())
                os.link(tmp,dest);sync_dir(self.path)
            finally:tmp.unlink(missing_ok=True)
        else:
            self.shell("mkdir","")
            if self.shell("verify",name,value,absent=True):return 0
            tmp=self.path/(".relay-"+uuid4().hex+".partial")
            subprocess.run(["scp","-B",*ssh_opts(),str(src),self.address+":"+str(tmp)],stdin=subprocess.DEVNULL,
                           timeout=self.left(),check=True)
            self.shell("publish",name,value,tmp)
        return src.stat().st_size


def ssh_opts():
    return ["-o","BatchMode=yes","-o","StrictHostKeyChecking=yes","-o","ConnectTimeout=8",
            "-o","ServerAliveInterval=8","-o","ServerAliveCountMax=2"]


def relay(a,p):
    check(positive(a.seconds),"register a finite relay window")
    deadline=time.monotonic()+a.seconds
    stage=a.stage.resolve()/p["run"];stage.mkdir(parents=True,exist_ok=True)
    nodes={}
    for role in ROLES:
        host=getattr(a,role); base=getattr(a,role+"_mail")
        check(host=="local" or re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9@._-]*",host),"use a registered OpenSSH alias")
        if host!="local":
            check(os.name=="posix" and re.fullmatch(r"/[A-Za-z0-9_./-]+",str(base)) and ".." not in base.parts,
                  "SSH relay requires a POSIX controller and plain absolute remote mailbox paths")
        nodes[role]=Endpoint(host,base/p["run"],deadline)
    check((nodes["source"].address,nodes["source"].path)!=(nodes["receiver"].address,nodes["receiver"].path),
          "one shared mailbox already delivers both roles; this relay joins separate mailboxes")
    tag={"run":p["run"],"pair_sha256":p["_sha"],"topology":"two independent relay legs"}
    prior=stage/"intent.json"
    if not prior.exists():publish(prior,tag)
    else:check(read(prior)==tag,"wrong prior relay run or pair")
    def forward(role,kind):
        src=nodes[role];dst=nodes[next(r for r in ROLES if r!=role)]
        base=role+"-"+kind; raw=base+".json"
        if not src.exists(raw):return False
        start=time.monotonic()
        # Read the current producer notice on each invocation, including recovery.
        with tempfile.TemporaryDirectory(dir=stage) as td:
            notice,signal_in=src.get(raw,Path(td))
            n=read(notice)
            check((n["role"],n["kind"],n["run"],n["plan_sha256"])==(role,kind,p["run"],p["_sha"]),"different producer notice")
            old=stage/(base+"-delivered.json")
            if old.exists():
                check(read(old)["notice_sha256"]==sha(notice),"producer replaced an earlier immutable notice")
                return True
            payload=n["payload"]; inbytes=outbytes=0
            if kind!="failure":
                filename=role+("-cache.tar" if kind=="cache" else "-ready-proof.json")
                expected=payload["archive_sha256" if kind=="cache" else "sha256"]
                check(re.fullmatch(r"[0-9a-f]{64}",expected),"invalid source member digest")
                data,inbytes=src.get(filename,stage,expected)
                if kind=="cache":
                    check(data.stat().st_size==payload["archive_bytes"],"wrong cache archive size")
                outbytes=dst.put(data)
            # Publish the actual producer's signal only after the destination acknowledged its preceding file.
            signal_out=dst.put(notice)
            publish(old,{"producer":role,"kind":kind,"notice_sha256":sha(notice),"payload_read_bytes":inbytes,
                    "payload_forwarded_bytes":outbytes,"notice_read_bytes":signal_in,"notice_forwarded_bytes":signal_out,
                    "relay_elapsed_seconds":time.monotonic()-start})
            return True
    pending={(r,k) for r in ROLES for k in ("cache","ready")}
    while pending:
        check(time.monotonic()<deadline,"relay deadline; preserve existing packets")
        for r in ROLES:
            if forward(r,"failure"):
                raise ValueError("forwarded owner failure")
            for k in ("cache","ready"):
                if (r,k) in pending and (k=="cache" or (r,"cache") not in pending) and forward(r,k):
                    pending.remove((r,k))
        if pending:time.sleep(min(1,a.seconds,max(0,deadline-time.monotonic())))
    records=[read(stage/(r+"-"+k+"-delivered.json")) for r in ROLES for k in ("cache","ready")]
    report={**tag,"delivered":records,"reader_to_relay_bytes":sum(x["payload_read_bytes"]+x["notice_read_bytes"] for x in records),
            "relay_to_peer_bytes":sum(x["payload_forwarded_bytes"]+x["notice_forwarded_bytes"] for x in records),
            "network_latency_seconds":None,"public_egress_charge":None,"persistent_storage_charge":None}
    final=stage/"relay.json"
    if final.exists():check(read(final)==report,"relay record conflict")
    else:publish(final,report)
    return {"file":str(final),"sha256":sha(final),"delivered":len(records)}


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--plan",required=True,type=Path);ap.add_argument("--plan-sha",required=True)
    for r in ROLES:
        ap.add_argument("--"+r,required=True);ap.add_argument("--"+r+"-mail",required=True,type=Path)
    ap.add_argument("--stage",required=True,type=Path);ap.add_argument("--seconds",required=True,type=float)
    a=ap.parse_args()
    print(json.dumps(relay(a,pair.read_plan(a.plan,a.plan_sha)),ensure_ascii=False))


if __name__=="__main__":main()
