"""Hash custody and preregistration for a portable, single-arm shadow process."""
import hashlib
import json
import os
import platform
import subprocess
import sys
from pathlib import Path

BASE = "cfcc6fb0c6416efef5b132d88745eb41e28f92e0"
SCHEMA = "galatea.dual-gemma.shadow-step.v1"
LIBRARY = "research/dual-gemma-channels"
HARNESS = ("shadow_step.py", "shadow_contract.py", "shadow_measure.py", "shadow_compare.py", "receiver_proofs.py", "shadow_reuse.py")
ASSETS = ("plan", "index", "train", "pilot", "sender", "decoder")


def check(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    return json.loads(Path(path).read_bytes())


def canonical(value):
    raw = json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode("utf8")
    return hashlib.sha256(raw).hexdigest()


def sha(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def put(path, data):
    with Path(path).open("x", encoding="utf8", newline="\n") as handle:
        json.dump(data, handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.write("\n")


def now_process():
    import socket
    import time
    return {"host":socket.gethostname(), "pid":os.getpid(), "start_unix_ns":time.time_ns(),
            "python":platform.python_version(), "executable":sys.executable}


def sources(root):
    return {name:sha(root/name) for name in HARNESS}


def git(root, *args):
    return subprocess.check_output(["git", "-c", "safe.directory="+root.as_posix(), "-C", str(root), *args],
                                   creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))


def enroll_checkout(channels, commit):
    root = channels.parent.parent
    check((root/LIBRARY).resolve()==channels.resolve(), "source must name the checkout channels directory")
    full = git(root, "rev-parse", "--verify", commit+"^{commit}").decode().strip()
    tree = git(root, "rev-parse", full+":"+LIBRARY).decode().strip()
    entries = git(root, "ls-tree", full+":"+LIBRARY).decode().splitlines()
    blobs = {r.split("\t")[1]:r.split()[2] for r in entries if r.endswith(".py")}
    files = {p.name:p for p in channels.glob("*.py")}
    check(set(files)==set(blobs), "Python source membership differs from checkout")
    hashes = {}
    for name, path in sorted(files.items()):
        raw = path.read_bytes()
        normalized = raw.replace(b"\r\n",b"\n")
        blob = hashlib.sha1(b"blob "+str(len(normalized)).encode()+b"\0"+normalized).hexdigest()
        check(blob==blobs[name], "source differs from enrolled Git object: "+name)
        hashes[name] = hashlib.sha256(raw).hexdigest()
    return {"commit":full, "tree":tree, "files":hashes}


def paths(path):
    base = Path(path).resolve().parent
    return {k:(base/Path(v)).resolve() for k,v in read(path).items()}


def material(p, inputs):
    for key, expected in inputs.items():
        check(key in p and p[key].is_file() and sha(p[key])==expected, "wrong input: "+key)


def load_contract(path, expected):
    check(sha(path)==expected, "shadow contract SHA differs")
    c = read(path)
    check(c["schema"]==SCHEMA and c["harness"]==sources(Path(__file__).parent), "shadow executable differs from issue")
    return c


def policy(v):
    check(set(v)=={"id","route","qdq"} and isinstance(v["id"],str) and v["id"].isascii()
          and v["id"].replace("-","").isalnum(), "invalid variant ID or fields")
    check(v["route"] in ("stock","stable-route","stable-reload","batched-exact") and type(v["qdq"]) is bool, "unregistered math candidate")


def issue(args, enrolled_sources=None):
    cfg = read(args.config)
    p = paths(args.paths)
    check(cfg["reference_commit"]==BASE, "reference must be cfcc6fb0")
    if enrolled_sources is None:
        ref = enroll_checkout(p["reference"], BASE)
        cand = enroll_checkout(p.get("candidate",p["reference"]), cfg["candidate_commit"])
    else:
        # The cloud recipe verifies the externally signed envelope before supplying these manifests.
        ref,cand=enrolled_sources
        check(ref["commit"]==BASE and cand["commit"]==cfg["candidate_commit"],"wrong pre-enrolled release")
        verify_sources(p["reference"],ref)
        verify_sources(p.get("candidate",p["reference"]),cand)
    variants = cfg["variants"]
    for v in variants:
        policy(v)
    check(len(variants)>1 and len({v["id"] for v in variants})==len(variants) and
          variants[0]=={"id":"original","route":"stock","qdq":False}, "missing or ambiguous original")
    cpu = cfg["cpu_fixture"]
    check(type(cpu) is bool and (cpu or all((v["route"]!="stock" or v["qdq"] or cand!=ref)
                                            for v in variants[1:])), "a hardware candidate needs a distinct implementation")
    check(cfg["arms"]==["A","B"], "both A and B are required")
    keys = set(ASSETS)
    if "wheel" in p or "wheel" in cfg.get("retained_inputs",{}):
        keys.add("wheel")
    for arm, start in cfg["initial"].items():
        check(arm in cfg["arms"] and set(start) in ({"mode"},{"mode","sha256","step"}), "invalid initial state")
        if start["mode"]=="checkpoint":
            check(type(start["step"]) is int and 0<start["step"]<cfg["stop_after"], "invalid resume step")
            keys.add("checkpoint_"+arm)
        else:
            check(start=={"mode":"cold"}, "unknown start")
    check(set(cfg["initial"])==set(cfg["arms"]), "missing arm start")
    # Issuers can bind a receipt SHA from an already returned private cache index.
    # The physical worker still reads and verifies that exact input before model construction.
    attest=cfg.get("retained_inputs",{})
    check(set(attest)<=keys and "plan" not in attest, "only already returned non-plan inputs may be given by digest")
    assets={}
    for k in sorted(keys):
        if k in p:
            assets[k]=sha(p[k])
            check(k not in attest or assets[k]==attest[k],"returned source differs: "+k)
        else:
            check(k in attest and isinstance(attest[k],str) and len(attest[k])==64
                  and all(ch in "0123456789abcdef" for ch in attest[k]), "missing material or returned identity: "+k)
            assets[k]=attest[k]
    for k in ("plan","index"):
        check(assets[k]==cfg[k+"_sha256"], "wrong issued "+k)
    for arm,start in cfg["initial"].items():
        if start["mode"]=="checkpoint":
            check(assets["checkpoint_"+arm]==start["sha256"], "registered checkpoint changed")
    plan = read(p["plan"])
    check(type(cfg["stop_after"]) is int and 1<=cfg["stop_after"]<=len(plan["batches"]), "wrong step window")
    check(plan["scope"]=="tiny_cpu_fixture" if cpu else plan.get("receiver_math",{}).get("expert")=="w4a4-ste",
          "scope or corrected production math differs")
    overlay = {}
    for key, active, filename in (("route",any(v["route"]!="stock" for v in variants),"packed_expert_speed.py"),
                                  ("batched",any(v["route"]=="batched-exact" for v in variants),"packed_experts_batched.py"),
                                  ("qdq",any(v["qdq"] for v in variants),"activation_qdq_fast.py")):
        if active:
            check(p[key].name==filename and not cpu, "wrong overlay name or CUDA scope")
            expected=cfg["overlays"][key]
            check(sha(p[key])==expected and len(expected)==64, "unregistered overlay "+key)
            overlay[key]=expected
            if key=="qdq":
                cu=cfg["overlays"]["qdq_cuda"]
                check(sha(p["qdq"].with_name("activation_qdq.cu"))==cu,"unregistered CUDA kernel source")
                overlay["qdq_cuda"]=cu
    check(set(cfg.get("overlays",{}))==set(overlay),"unused overlay identity")
    check((cfg["threads"]=="inherit" or (type(cfg["threads"]) is int and cfg["threads"]>0))
          and bool(cfg["run"].strip()), "threads/run required")
    if "expected_boards" in cfg:
        from uuid import UUID
        check(set(cfg["expected_boards"])==set(cfg["arms"]) and not cpu,"two physical arm identities required")
        for value in cfg["expected_boards"].values():
            UUID(value.removeprefix("GPU-"))
    for key in ("reserve_mib","expert_cache_mib"):
        check(type(cfg[key]) is int and cfg[key]>=0,"invalid capacity "+key)
    c = {k:cfg[k] for k in ("run","arms","variants","initial","stop_after","cpu_fixture","threads","reserve_mib","expert_cache_mib")}
    if "expected_boards" in cfg:
        c["expected_boards"]=cfg["expected_boards"]
    c.update(schema=SCHEMA,inputs=assets,reference=ref,candidate=cand,overlays=overlay,harness=sources(Path(__file__).parent),
             plan_scope=plan["scope"],plan_content_sha256=canonical(plan),config_sha256=sha(args.config),
             schedule=plan["batches"][:cfg["stop_after"]],local_steps=plan["local_steps"],seed=plan.get("seed",20261129),
             matrix=[{"arm":a,"variant":v["id"],"mode":m,"trial":i}
                     for a in c["arms"] for v in variants for m in ("numeric","timing")
                     for i in (range(1,3) if v["id"]=="original" else (1,))])
    if "reference_reuse" in cfg:
        from shadow_reuse import validate_policy
        validate_policy(cfg["reference_reuse"])
        c["reference_reuse"]=cfg["reference_reuse"]
    put(args.out,c)
    print(sha(args.out), flush=True)


def verify_sources(root, expected):
    actual={p.name:sha(p) for p in root.glob("*.py")}
    check(actual==expected["files"], "executing Python files differ from issued checkout")
