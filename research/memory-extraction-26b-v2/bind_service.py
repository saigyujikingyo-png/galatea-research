"""Read back a Gemma service already assigned to this experiment. Does not start a service."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import socket
import subprocess
import sys
from urllib.request import urlopen

sys.path.insert(0,str(Path(__file__).resolve().parent))
from reference import digest, pinned, read, sha, write

CONFIG = "4e379cc809c617a49179a49140f553a2d6a5ec538ed480832b0c54f6ace43d98"
INDEX = "ac5e677ed9f8d9b689170bbae0c88ce163e284d02b09100e14afddaa9ec4a15c"
TEMPLATE = "94899c0f917d93f6fe81c95744d1e8ddab2d21d39228d2e4aec1fb2a25bff413"
FLAGS = {"--served-model-name":"gemma", "--tensor-parallel-size":"1", "--dtype":"bfloat16",
         "--kv-cache-dtype":"bfloat16","--max-model-len":"12288","--host":"127.0.0.1"}


def command(*argv):
    return subprocess.run(argv,check=True,stdout=subprocess.PIPE,text=True,timeout=15).stdout.strip()


def flag(args, name):
    values = [str(args[i+1]) for i,v in enumerate(args[:-1]) if v==name]
    values += [v.split("=",1)[1] for v in args if v.startswith(name+"=")]
    if len(values)!=1:
        raise ValueError("missing or duplicate service argument "+name)
    return values[0]


def verify_settings(args):
    if any(flag(args,k)!=v for k,v in FLAGS.items()):
        raise ValueError("actual serving arguments differ from Gemma recipe")
    if "--enforce-eager" not in args or "--no-enable-prefix-caching" not in args:
        raise ValueError("expected registered eager, no-APC recipe")
    if "--enable-prefix-caching" in args:
        raise ValueError("contradictory prefix caching setting")
    port=int(flag(args,"--port"))
    if not 1<=port<=65535:
        raise ValueError("invalid serving port")
    return port


def bound_service(service, reg, reg_sha, url_port, start, end):
    if (service.get("ticket") != reg["runId"] or service.get("registration")!=reg_sha
        or service.get("revision")!=reg["gemma"]["revision"] or service.get("manifest")!=reg["gemma"]["manifest"]
        or service.get("max_model_len")!=12288 or service.get("weight_readonly") is not True
        or re.fullmatch(r"[0-9a-f]{64}",str(service.get("cid"))) is None
        or re.fullmatch(r"sha256:[0-9a-f]{64}",str(service.get("image_id"))) is None
        or type(service.get("port")) is not int or service["port"]!=url_port
        or not service.get("node") or not service.get("gpu_uuid")
        or re.fullmatch(r"[0-9a-f]{64}",str(service.get("leaseSha256"))) is None
        or re.fullmatch(r"[0-9a-f]{64}",str(service.get("lease_row_sha256"))) is None):
        raise ValueError("returned endpoint, registration, device, lease or Gemma recipe mismatch")
    actual_end=datetime.fromisoformat(service["until"].replace("Z","+00:00"))
    if actual_end.tzinfo is None or start.tzinfo is None or end.tzinfo is None or end>actual_end or end<=start:
        raise ValueError("requested interval exceeds the returned lease")
    if service.get("notBefore"):
        actual_start=datetime.fromisoformat(service["notBefore"].replace("Z","+00:00"))
        if actual_start.tzinfo is None or start<actual_start:
            raise ValueError("requested interval precedes the returned lease")


def witnessed_markers(lines, expected):
    if len(expected)!=2 or any(re.fullmatch(phase+r"-[a-f0-9]{32}",s) is None
                               for phase,s in zip(("open","close"),expected)):
        return False
    pattern=re.compile(r"GET /v1/models\?g26_probe=((?:open|close)-[a-f0-9]{32}) HTTP/[0-9.]+. 200\b")
    returned=[m[1] for line in lines if (m:=pattern.search(line)) and m[1] in expected]
    return returned==expected


def confirm_route(a, reg, lease, inspect):
    service=read(pinned(a.service,a.service_sha256))
    route=read(pinned(a.route,a.route_sha256))
    if (service["leaseSha256"]!=a.lease_sha256 or service["registration"]!=a.registration_sha256
        or route["runId"]!=reg["runId"] or route["service"]!=a.service_sha256
        or route["cid"]!=a.cid or service["cid"]!=a.cid or inspect("{{.Id}}")!=a.cid):
        raise ValueError("route evidence belongs to another service or run")
    same_start=inspect("{{.State.StartedAt}}")==service["serviceStartedAt"]
    # Read the two synthetic URL markers. Do not copy application log text.
    confirmed,exit_code=False,None
    marks=route["markers"]
    if len(marks)==2 and all(re.fullmatch(phase+r"-[a-f0-9]{32}",s)
                             for phase,s in zip(("open","close"),marks)):
        with subprocess.Popen(["docker","logs","--since",service["readAt"],a.cid],
                              stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,errors="replace") as proc:
            confirmed=witnessed_markers(proc.stdout,marks)
            exit_code=proc.wait()
    verified=same_start and confirmed and exit_code==0
    write(a.out,{"ticket":reg["runId"],"registration":a.registration_sha256,"lease":a.lease_sha256,
          "cid":a.cid,"service":a.service_sha256,"routeSha256":a.route_sha256,
          "sameStart":same_start,"bothMarkersOrdered":confirmed,"dockerExit":exit_code,"verified":verified})
    print(sha(a.out))
    return 0 if verified else 2


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("registration","lease","out"):
        p.add_argument("--"+name,required=True,type=Path)
    for name in ("registration-sha256","lease-sha256","cid"):
        p.add_argument("--"+name,required=True)
    p.add_argument("--route",type=Path,help="close a completed run using the original container access log")
    p.add_argument("--route-sha256")
    p.add_argument("--service",type=Path)
    p.add_argument("--service-sha256")
    a=p.parse_args()
    reg=read(pinned(a.registration,a.registration_sha256))
    lease=read(pinned(a.lease,a.lease_sha256))
    cid=a.cid
    if not re.fullmatch("[0-9a-f]{64}",cid) or lease["ticket"]!=reg["runId"] or lease["node"]!=socket.gethostname():
        raise ValueError("wrong CID, node or registered lease")
    def inspect(fmt):
        return command("docker","inspect","--format",fmt,cid)
    if a.route:
        return confirm_route(a,reg,lease,inspect)
    until=datetime.fromisoformat(lease["until"].replace("Z","+00:00"))
    now=datetime.now(timezone.utc)
    if until.tzinfo is None or now>=until:
        raise ValueError("lease is no longer active")
    if inspect("{{.State.Running}}")!="true" or inspect("{{.Id}}")!=cid:
        raise ValueError("owner CID is not running")
    label=inspect('{{index .Config.Labels "galatea.ticket"}}')
    if label!=lease["ticket"] and lease.get("service_cid")!=cid:
        raise ValueError("shared service needs exact CID in the issued lease")
    # Only the non-secret command-line options for this specific assigned CID
    # are recorded. Never inspect its environment.
    args=json.loads(inspect("{{json .Args}}"))
    port=verify_settings(args)
    mounts=json.loads(inspect("{{json .Mounts}}"))
    roots=set()
    for arg in args:
        if not arg.startswith("/"):
            continue
        for m in mounts:
            destination=Path(m["Destination"])
            if m["RW"] is False and Path(arg).is_relative_to(destination):
                model=Path(m["Source"])/Path(arg).relative_to(destination)
                if (model/"model.safetensors.index.json").is_file():
                    roots.add(model)
    if len(roots)!=1:
        raise ValueError("read-only weight source is ambiguous")
    root=roots.pop()
    manifest=pinned(root/"galatea-full-manifest-verified.json",reg["gemma"]["manifest"])
    for name,h in (("config.json",CONFIG),("model.safetensors.index.json",INDEX),("chat_template.jinja",TEMPLATE)):
        pinned(root/name,h)
    shards=sorted(root.glob("model-*-of-00002.safetensors"))
    if ([s.stat().st_size for s in shards]!=[10001865236,8786620352]
        or any(s.stat().st_mtime_ns>manifest.stat().st_mtime_ns for s in shards)):
        raise ValueError("weight payload differs from verified manifest")
    devices=command("nvidia-smi","--query-gpu=uuid","--format=csv,noheader").splitlines()
    if devices!=[lease["gpu_uuid"]]:
        raise ValueError("physical single GPU differs from lease")
    # An unrelated process listening at the same address must not be accepted.
    # The active listener PID has to be a task in this exact container.
    try:
        status=command("ss","-H","-lntp","sport","=",":"+str(port))
    except (FileNotFoundError,subprocess.CalledProcessError):
        status=""
    listeners={int(x) for x in re.findall(r"pid=(\d+)",status)}
    members={int(x.strip()) for x in command("docker","top",cid,"-eo","pid").splitlines() if x.strip().isdigit()}
    # Non-root ss can omit root-owned PID metadata. The endpoint is also
    # associated with this exact CID by the two driver-side return markers.
    if listeners and not listeners.issubset(members):
        raise ValueError("listening PID belongs to another process")
    with urlopen("http://127.0.0.1:"+str(port)+"/v1/models",timeout=8) as f:
        models=json.load(f)["data"]
    if len(models)!=1 or models[0].get("id")!="gemma" or models[0].get("max_model_len")!=12288:
        raise ValueError("actual model listing differs")
    value={"ticket":reg["runId"],"registration":a.registration_sha256,"leaseSha256":a.lease_sha256,
           "lease_row_sha256":lease["lease_row_sha256"],"node":lease["node"],"gpu_uuid":devices[0],
           "cid":cid,"image_id":inspect("{{.Image}}"),"port":port,"revision":reg["gemma"]["revision"],
           "manifest":sha(manifest),"weight_readonly":True,"max_model_len":12288,"until":lease["until"],
           "notBefore":lease.get("start"),"readAt":now.isoformat(),"listenerPids":sorted(listeners),
           "serviceStartedAt":inspect("{{.State.StartedAt}}"),"actual_model":models[0],"argvSha256":digest(args)}
    bound_service(value,reg,a.registration_sha256,port,now,until)
    write(a.out,value)
    print(sha(a.out))


if __name__=="__main__":
    raise SystemExit(main())
