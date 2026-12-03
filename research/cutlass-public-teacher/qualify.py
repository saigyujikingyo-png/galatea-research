"""Codex target CPU preparation after Root provides the external release, ISSUE and package pins."""
import argparse
import json
import os
from pathlib import Path
import socket
import subprocess
from zipfile import ZipFile
from teacher_contract import TAG, INPUT, NODE, GPU, IMAGE, PAIR, panel_digest as digest, need


def put(path,raw):
    with path.open("xb") as f:
        f.write(raw)
        f.flush()
        os.fsync(f.fileno())


def checked(path,pin):
    raw = path.read_bytes()
    need(digest(raw) == pin, path.name+" external pin")
    return raw


def stage(src, dst, release_pin, issue_pin, package_pin):
    release = checked(src/"release.json",release_pin)
    issue = checked(src/"ISSUE.json",issue_pin)
    package = src/(TAG+".zip")
    blob = checked(package,package_pin)
    r = json.loads(release)
    i = json.loads(issue)
    need(r["archive_sha256"] == package_pin and r["issue_sha256"] == issue_pin and r["bytes"] == len(blob)
         and i["ticket"] == TAG and i["node"] == NODE and i["image"] == IMAGE and i["input_book_sha256"] == INPUT
         and i["science_device_sha256"] == PAIR, "release bindings")
    dst.mkdir(parents=True,exist_ok=False)
    names = {f"host/{n}.py" for n in ("host_common","supervisor","worker")} | {
        f"operator/{n}.py" for n in ("teacher_contract","teacher_entry","teacher_worker","frozen_recipe")} | {
        "science/teacher-inputs.jsonl","science/REQUESTS.jsonl"}
    import io
    with ZipFile(io.BytesIO(blob)) as z:
        need(set(i["files"]) == names and sorted(z.namelist()) == sorted(names|{"operator/ISSUE.json"})
             and z.read("operator/ISSUE.json") == issue, "exact answer-free inventory")
        for name,meta in i["files"].items():
            raw = z.read(name)
            need(len(raw) == meta["bytes"] and digest(raw) == meta["sha256"],name)
            (dst/name).parent.mkdir(exist_ok=True)
            put(dst/name,raw)
    put(dst/"operator/ISSUE.json",issue)
    for name,raw in ((package.name,blob),("ISSUE.json",issue),("release.json",release)):
        put(dst/name,raw)
    return i


def command(dst,issue,issue_pin):
    model = issue["model"]["path"]
    return ["docker","create","--pull","never","--name",TAG+"-codex-cpu","--hostname",NODE,
            "--runtime","runc","--network","none","--read-only","--tmpfs","/tmp:rw,exec,size=2g",
            "--cap-drop","ALL","--security-opt","no-new-privileges","--user",f"{os.getuid()}:{os.getgid()}",
            "-e","HOME=/tmp","-e","CUDA_VISIBLE_DEVICES=","-e","NVIDIA_VISIBLE_DEVICES=void",
            "-e","HF_HUB_OFFLINE=1","-e","TRANSFORMERS_OFFLINE=1","-e","VLLM_USE_V2_MODEL_RUNNER=0",
            "-e","TMP=/tmp","-e","TEMP=/tmp","-e","TMPDIR=/tmp","-e","LADDER_ISSUE_SHA256="+issue_pin,
            "-v",str(dst/"operator")+":/operator:ro","-v",str(dst/"science")+":/science:ro",
            "-v",model+":/models/gemma:ro","--entrypoint","python3",IMAGE,"-I","-B","/operator/teacher_entry.py","preflight"]


def main():
    import re
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("src",type=Path)
    for k in ("release","issue","package"):
        p.add_argument("--"+k,required=True)
    a = p.parse_args()
    dst = Path("site-data/project")/(TAG+"-inputs")/"prepare-codex-operator-01"
    need(socket.gethostname() == NODE and os.getuid() == 1000 and os.environ.get("CEDAR_OPERATOR") == "Codex",
         "actual A Codex operator")
    expected = json.loads(checked(a.src/"ISSUE.json",a.issue))
    need(expected["launcher_thread"] == os.environ["CEDAR_OWNER_THREAD"],"named operator")
    issue = stage(a.src,dst,a.release,a.issue,a.package)
    cmd = command(dst,issue,a.issue)
    put(dst/"cpu-once.json",json.dumps(cmd).encode())
    def docker(*args):
        return subprocess.check_output(args,text=True).strip()
    cid = docker(*cmd)
    need(re.fullmatch("[a-f0-9]{64}",cid), "owned CPU CID")
    put(dst/"cpu.cid",cid.encode())
    docker("docker","start",cid)
    waited = int(docker("docker","wait",cid))
    inspected = subprocess.check_output(["docker","inspect",cid])
    put(dst/"cpu-inspect.json",inspected)
    info = json.loads(inspected)[0]
    logs = subprocess.check_output(["docker","logs",cid],stderr=subprocess.STDOUT)
    put(dst/"cpu.log",logs)
    host,state = info["HostConfig"],info["State"]
    need(info["Id"] == cid and info["Image"] == IMAGE and host["Runtime"] == "runc"
         and host["NetworkMode"] == "none" and not host["DeviceRequests"] and not state["Running"]
         and not state["OOMKilled"] and state["ExitCode"] == waited == 0, "CPU qualification terminal")
    reports = [json.loads(l) for l in logs.splitlines() if l.startswith(b'{"ticket":')]
    need(len(reports) == 1 and reports[0]["ticket"] == TAG and reports[0]["cuda_initialized"] is False,
         "CPU preflight raw")
    q = dict(ticket=TAG,node=NODE,image=IMAGE,gpu_uuid=GPU,owner="Codex",owner_thread=issue["launcher_thread"],
             directory=str(dst),issue_sha256=a.issue,package_sha256=a.package,science_device_sha256=PAIR,
             input_book_sha256=INPUT,parameters={"MODEL":issue["model"]},cpu_exit=waited,cpu_oom=state["OOMKilled"],
             cpu_gpu_requests=0,cpu_device_requests=[],cpu_runtime=host["Runtime"],cpu_network=host["NetworkMode"],
             cpu_cid=cid,cpu_wait_completed=True,raw_preflight=reports[0])
    raw = (json.dumps(q,sort_keys=True)+"\n").encode()
    need(docker("docker","rm",cid) == cid and not docker("docker","ps","-aq","--no-trunc","--filter","id="+cid),
         "CPU container reclamation")
    put(dst/"qualified.json",raw)
    print(digest(raw))


if __name__ == "__main__":
    main()
