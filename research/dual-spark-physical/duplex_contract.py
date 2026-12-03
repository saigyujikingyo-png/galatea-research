"""Shared physical contract. Only the Codex host agent opens a GPU/container interface."""
import base64
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import time
from uuid import UUID, uuid4


TAG = "native-kv-live-ab-w01-r01"
ROLES = ("A", "B")
HOSTS = {"A": "compute-f2a5.example.invalid", "B": "compute-3188.example.invalid"}
GPUS = {"A": "GPU-REPLACE-8AA1E9",
        "B": "GPU-REPLACE-2515FB"}
# The frozen edge vision module imports the original station module for valid_live_budgets.
CEDAR = "deployment-ebc25987700d"
OPERATOR_THREAD = "deployment-a8c25f6859b8"
IMAGE = "sha256:4ceb6c60eed291c1d179c35674bd8ece7acfd4f9abe8b9be83a6a4dcc3c70ea2"
REGISTRATION = "286b90d7393003bde0d2efe4be7cfedeb7beb4b1bfe5c50f96c3e73d3e5aa49e"
BOOK = "d8fd3ce7002381de496333ddb8f39bf78258f52aa7e009ca54a227836278a995"
MODEL = "36009be8e6c9ed318fafa4e304cc9388bda3cef40ede058e901df8c693ef67b1"
IP = {role: os.environ.get("GALATEA_IP_" + role, "unconfigured.invalid") for role in ("A", "B")}
HOME_AI = Path("site-data/project")
MODEL_PATHS = {"A": Path("site-data/models/Gemma-4-26B-A4B-NVFP4-a19cfe00"),
               "B": HOME_AI / "dual-gemma-native-pair-decomp-r02/model-view"}
PREP = HOME_AI / (TAG + "-inputs") / "prepare-codex-operator-01"
JOB = HOME_AI / TAG / "physical-01"
FIRST = ("live_capture", "live_turn")
EDGE_SOURCE = "f9f3959f842d5a18d8e0cda106673a4d6636e8e646de1f6efe5e23cdcc572cc1"
STATION_COMMIT = "114f8c358dcb9d31aba6cf5093eb9ca36ac27830"
STATION_TREE = "d17cd56d75ee311f37a8a3e3534a1dde41e24eac"
STATION_CPU = "ed451a9c8603ef88d86c2c39b053932dfc8a8eaea7d8a093a22c778d9b87786d"
# Pin the staged service, its worker readout and the in-container lease check.
OPERATOR_AUTHORITY = "137566c7fbe79b3c2672af1610f87f9ebb5d5dbb6048274fbfc2c6e44bfe7f96"
LEDGER_AUTHORITY = "64e40360f3b905aa0591068efb36da0de551daed43525bedad12147b67606a7d"
RESERVE_MIB = 12288
STATION_FILES = {
    "station/context.py": (10209, "fb8b63648b05432257db7c3f04592a41463551f85b126e95e0b58719d16aacc6"),
    "model/engine.py": (4009, "196e1fccdc4b9bd165188bb717ea08a208978345bf9f38d2a6fa7faaf4272f77"),
    "model/runtime.py": (15974, "6bce9a6f8fc8038d0aaf20bf2b4017c64643a90d908e851deec485bdf7053469"),
    "model/worker.py": (22147, "4d08e198702cc5f85a9018cc0fafd4e730168f35c44e846a33925a76388b2e72"),
    "station/business.py": (16092, "462a3403be51f6aeab55bc993edfdbeb6f40dc610cb179f06be4f4cfb9268cea"),
    "station/header_entry.py": (8551, "e4813c8920773865d2f7ec8b0be6854e65504e21303c79530e2d7c9ed54db85d"),
    "station/public_look.py": (11474, "077cd3c71967f0030e91ddb7405e22604230be1ea8c472c2664d65db6baef51d"),
    "station/public_turn.py": (7443, "dd1ba26797c248fd4b87d5d875741de9bdfc17258b2a3cdc1cb11089e36f57eb"),
}
LIVE_PATH = "live/public-live-book.json"
LIVE_SHA = "f4be340765c69812995b108478764c4f123527b1f38089182ff406c13ff2388c"


def live_book(data):
    need(digest(data)==LIVE_SHA,"different public live book")
    book=parse(data)
    fields(book,ticket=TAG,kind="public-live-look/1")
    fields(book["register"],input_book_sha256=BOOK,model_sha256=MODEL,registration_sha256=REGISTRATION)
    fields(book["requests"],A={"turn":1,"max_tokens":96},B={"capture":1})
    return book


def live_fields(book):
    return {**book["register"], "public_live_book_sha256":LIVE_SHA, "live_look":book["live_look"],
            "weight_digest":book["weight_digest"], "journal_root":book["journal_root"],
            "requests":book["requests"],"public_ref":book["ref"]}


PINS = ("lease_sha256", "row_sha256", "qualified_sha256", "admission_sha256", "admission_receipt_sha256")
SOFTWARE = ("physical/duplex_contract.py", "physical/duplex_node.py", "physical/duplex_ctl.py",
            "physical/duplex_runtime.py","physical/duplex_evidence.py","physical/edge_channel.py",
            "physical/edge_owner.py","physical/edge_return.py","physical/duplex_return.py")
MAX_LINE = 2**20


class ContractError(ValueError):
    pass


def need(ok, why):
    if not ok:
        raise ContractError(why)


def now():
    return datetime.now(timezone.utc)


def stamp():
    return {"utc": now().isoformat(), "monotonic_ns": time.monotonic_ns()}


def utc(s):
    need(isinstance(s,str) and re.fullmatch(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d(?:\.\d{1,7})?(?:Z|\+00:00)",s),
         "expected UTC ISO instant")
    return datetime.fromisoformat(s)


def raw(obj):
    return (json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False)+"\n").encode()


def parse(data):
    def unique(pairs):
        result=dict(pairs)
        need(len(result)==len(pairs),"duplicate JSON key")
        return result
    return json.loads(data,object_pairs_hook=unique,parse_constant=lambda k: (_ for _ in ()).throw(ContractError(k)))


def hexd(s):
    need(isinstance(s,str) and re.fullmatch("[0-9a-f]{64}",s),"invalid SHA-256")
    return s


def digest(data):
    return hashlib.sha256(data).hexdigest()


def file_sha(p):
    with Path(p).open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def read_pin(path, pin):
    path=Path(path)
    need(not path.is_symlink() and path.is_file(),"missing regular file "+str(path))
    data=path.read_bytes()
    need(digest(data)==hexd(pin),"external digest mismatch "+path.name)
    return data


def fields(record, **expected):
    for k,v in expected.items():
        need(k in record and raw(record[k])==raw(v),"different field "+k)


def child(root, name):
    p=PurePosixPath(name)
    need(p.parts and not p.is_absolute() and p.as_posix()==name and ".." not in p.parts and "\\" not in name,
         "invalid relative artifact path")
    result=Path(root)
    for part in p.parts:
        result=result/part
        need(not result.is_symlink(),"indirect artifact "+name)
    return result


def member(root,name,rec):
    p=child(root,name)
    need(p.is_file() and p.stat().st_size==rec["bytes"] and file_sha(p)==hexd(rec["sha256"]),
         "file identity differs "+name)
    return p


def fsdir(path):
    fd=os.open(path,os.O_RDONLY|os.O_DIRECTORY)
    try: os.fsync(fd)
    finally: os.close(fd)


def put(path,obj):
    """Unreplaceable, crash-safe receipt. A pre-existing decision always wins."""
    path=Path(path)
    tmp=path.parent/(".pending-"+uuid4().hex)
    with tmp.open("xb") as f:
        f.write(raw(obj)); f.flush(); os.fsync(f.fileno())
    try:
        os.link(tmp,path)
        fsdir(path.parent)
    finally:
        tmp.unlink(missing_ok=True)


def gpuh(s):
    return digest(str(UUID(s.lower().removeprefix("gpu-"))).encode("ascii"))


def proc_birth(pid):
    try:
        return (Path("/proc")/str(pid)/"stat").read_text().rsplit(")",1)[1].split()[19]
    except FileNotFoundError:
        return None


def issue_check(issue):
    fields(issue,ticket=TAG,launcher="Codex",launcher_thread=OPERATOR_THREAD,ledger_writer="Codex",image=IMAGE,weight_updates=0)
    fields(issue, operator_authority_sha256=OPERATOR_AUTHORITY, ledger_authority_sha256=LEDGER_AUTHORITY)
    need(type(issue.get("reserve_mib")) is int and issue["reserve_mib"] == RESERVE_MIB, "different CUDA memory reserve")
    need(type(issue["window_minutes"]) is int and 0<issue["window_minutes"]<=45,"window must fit 45 minutes")
    for k in ("return_reserve_seconds","minimum_start_seconds","register_timeout_seconds"):
        need(type(issue[k]) is int and 0<issue[k]<issue["window_minutes"]*60,"invalid "+k)
    need(issue["minimum_start_seconds"]>issue["return_reserve_seconds"],"business-start allowance")
    need(set(issue["nodes"])==set(ROLES),"both distinct roles required")
    for role in ROLES:
        n=issue["nodes"][role]
        fields(n,node=HOSTS[role],gpu_uuid_sha256=gpuh(GPUS[role]))
        text=n["reservation_text"]
        need(text.endswith("Sole launcher Codex. Ledger writer Codex.") and text==text.strip() and not any(c in text for c in "|\r\n"),"invalid row prose")
    stages=issue["stages"]
    need(tuple(s["kind"] for s in stages)==FIRST,"registered first-window order")
    names=[s["id"] for s in stages]
    need(tuple(names)==FIRST and len(set(names))==len(names) and all(re.fullmatch("[a-zA-Z0-9_-]{1,60}",x) for x in names)
         and not (set(names)&{"register","ready","start","finish","stop","pulse"}),"stage identity")
    for stage in stages:
        for k in ("min_remaining_seconds","timeout_seconds"):
            need(type(stage[k]) is int and 0<stage[k]<=issue["window_minutes"]*60,"invalid stage time")
        need(stage["min_remaining_seconds"]>issue["return_reserve_seconds"],"stage reserve")
    return stages


def validate_physical_source(issue, *, candidate=False):
    issue_check(issue)
    if candidate:
        fields(issue, review_state="pending", issuer=None, review_sha256=None)
    else:
        need(issue.get("review_state", "accepted") == "accepted", "physical run requires a reviewed issue")
        fields(issue, issuer="Galatea Ubuntu Root")
        hexd(issue["review_sha256"])
    fields(issue, station_commit=STATION_COMMIT, station_tree=STATION_TREE, station_cpu_receipt_sha256=STATION_CPU)
    for name, (size, sha) in STATION_FILES.items():
        need(name in issue["files"], "missing frozen station file " + name)
        fields(issue["files"][name], bytes=size, sha256=sha)
    fields(issue,scope="physical",registration_sha256=REGISTRATION,edge_source_sha256=EDGE_SOURCE,
           input_book_sha256=BOOK,model_sha256=MODEL,max_clock_error_ms=5000,
           header_entry="station/header_entry.py",stage_entry="station/stage_entry.py")
    fields(issue["station"],header_port=29633,verbs_port=29633,max_frame=100663296,library="native/libgalatea_roce.so")
    for name in ("registration_sha256","input_book_sha256","model_sha256"): hexd(issue[name])
    for key in ("public_live_book_sha256","weight_digest","journal_root","edge_source_sha256"):
        hexd(issue[key])
    task = issue["live_look"]
    fields(task,budgets=[70,140])
    hexd(task["engine_options_sha256"])
    for key in ("weights_sha256","processor_sha256","projection_sha256"):
        hexd(task["profile"][key])
    fields(issue,public_live_book_sha256=LIVE_SHA,requests={"A":{"turn":1,"max_tokens":96},"B":{"capture":1}})
    files=issue["files"]
    fields(files["live/public-live-book.json"],sha256=issue["public_live_book_sha256"])
    fields(files["registration/registration-model-mount.json"],sha256=REGISTRATION)
    fields(files["native/libgalatea_roce.so"],sha256="67f3923219f84cf0ed01c0ff993374f004967b0d5ebeac9f2420891424c87631")
    need(digest(raw(issue["model"]))==MODEL,"ten-file original TP1 model identity")
    for k in (*SOFTWARE,issue["header_entry"],issue["stage_entry"],issue["station"]["library"],
              "index/bridge_index.py","index/event_index.py","station/context.py","station/business.py",
              "station/live_backend.py","station/live_worker.py","station/live_stream.py","station/materials.py",
              "station/public_look.py","station/public_turn.py",
              "model/look_resident.py","model/look_exchange.py","model/live_look.py","model/worker.py",
              "live/public-live-book.json",
              "kit/channels/pilot_worker.py","kit/channels/pilot_inputs.py","reference/diagnostic_entry.py",
              "science/wave-inputs.json","science/event.png","science/diag_plan.py","science/native_attention.py"):
        need(k in files and type(files[k]["bytes"]) is int and files[k]["bytes"]>0,"missing signed program "+k)
        hexd(files[k]["sha256"])
    for k in ("header_entry","stage_entry"):
        child(Path("/"),issue[k])
        need(issue[k].endswith(".py") and issue[k].split("/")[0] not in ("physical","tests","fixture"),
             "requires Root business source")
    # Actual physical sources and the acceptor are registered independently of the test harness.
    for role in ROLES:
        n=issue["nodes"][role]
        fields(n,control_ip=IP[role],roce_ip=IP[role],ib_device="rocep1s0f1",ib_port=1,gid_index=3)
        p=Path(n["model_path"])
        need(p == MODEL_PATHS[role], "model mount differs from Codex inventory for "+role)
        fields(n,rdma_devices=["/dev/infiniband/uverbs1"])


def leases(issue,binding,leases_raw,issue_sha):
    issue_check(issue)
    fields(binding,ticket=TAG,issue_sha256=hexd(issue_sha))
    pkg=hexd(binding["package_sha256"])
    need(set(binding["nodes"])==set(leases_raw)==set(ROLES),"both independent leases required")
    docs={}
    for role in ROLES:
        b=binding["nodes"][role]
        for name in PINS: hexd(b[name])
        need(digest(leases_raw[role])==b["lease_sha256"],"different entire lease "+role)
        lease=parse(leases_raw[role])
        fields(lease,ticket=TAG,node=HOSTS[role],owner="Codex",owner_thread=OPERATOR_THREAD,ledger_writer="Codex",
               physical_directory=str(JOB),issue_sha256=issue_sha,package_sha256=pkg,
               **{k:b[k] for k in PINS if k!="lease_sha256"})
        need(gpuh(lease["gpu_uuid"])==gpuh(GPUS[role]),"wrong reserved GPU "+role)
        start,end=utc(lease["utc"]),utc(lease["until"])
        need(0<(end-start).total_seconds()<=issue["window_minutes"]*60,"wrong booked interval")
        text=issue["nodes"][role]["reservation_text"]
        row=f"{lease['utc']} RESERVED until {lease['until']} | {text} | Spark {role} | {TAG}"
        need(lease["row"]==row and digest(row.encode())==b["row_sha256"],"different exact row "+role)
        need(type(lease["number"]) is int and type(lease["previous_release_number"]) is int
             and 0<lease["previous_release_number"]<lease["number"],"reservation predecessor")
        for k in ("previous_release_sha256","book_before_sha256","book_after_sha256"): hexd(lease[k])
        docs[role]=lease
    for role, other in (("A", "B"), ("B", "A")):
        if "peer_row_sha256" in docs[role] or issue.get("scope") == "physical":
            fields(docs[role], peer_row_sha256=docs[other]["row_sha256"])
    a,b=docs["A"],docs["B"]
    need(a["number"]!=b["number"] and a["row_sha256"]!=b["row_sha256"]
         and binding["nodes"]["A"]["lease_sha256"]!=binding["nodes"]["B"]["lease_sha256"],"shared reservation")
    start=max(utc(x["utc"]) for x in docs.values())
    end=min(utc(x["until"]) for x in docs.values())
    need((end-start).total_seconds()>=issue["minimum_start_seconds"],"insufficient common booking interval")
    return docs,start,end


@dataclass
class Fence:
    start: datetime
    end: datetime
    reserve: int

    def __post_init__(self):
        self.monotonic_end=time.monotonic()+(self.end-now()).total_seconds()

    def remaining(self):
        t=now()
        need(t>=self.start,"intersection not yet open")
        return min((self.end-t).total_seconds(),self.monotonic_end-time.monotonic())

    def live(self):
        s=self.remaining()
        if s<=self.reserve: raise TimeoutError("intersection return reserve")
        return s


def clock_interval(before, observation, after):
    """Conservative remote-minus-controller UTC interval in ns, including a local wall-clock step."""
    def ns(s):
        t=utc(s)-datetime(1970,1,1,tzinfo=timezone.utc)
        return (t.days*86400*1000000+t.seconds*1000000+t.microseconds)*1000
    elapsed=after["monotonic_ns"]-before["monotonic_ns"]
    need(elapsed>=0,"nonmonotonic control measurement")
    start,end,node=ns(before["utc"]),ns(after["utc"]),ns(observation["utc"])
    lo=min(start,end-elapsed)
    hi=max(end,start+elapsed)
    return {"low_ns":node-hi-1000,"high_ns":node-lo+1000,"rtt_ns":elapsed}


def clock_bound(observations,limit_ms):
    a,b=(observations[role] for role in ROLES)
    bound=max(abs(a["low_ns"]-b["high_ns"]),abs(a["high_ns"]-b["low_ns"]))
    limit=limit_ms*1000000
    passed=bound<=limit and all(x["high_ns"]-x["low_ns"]<=limit and
                                max(abs(x["low_ns"]),abs(x["high_ns"]))<=limit for x in (a,b))
    return {"intervals":observations,"worst_pair_skew_ns":bound,"limit_ms":limit_ms,"pass":passed}


def envelope(binding, blobs, session):
    return {"binding":binding,"leases":{r:base64.b64encode(blobs[r]).decode() for r in ROLES},
            "session":session,"ticket":TAG}


def unpack(envelope):
    need(re.fullmatch("[0-9a-f]{32}",envelope["session"]) and envelope["ticket"]==TAG,"unknown session")
    return {r:base64.b64decode(envelope["leases"][r],validate=True) for r in ROLES}


def identity(role,pair,session,issue_sha):
    node=pair["nodes"][role]
    return {"ticket":TAG,"role":role,"node":HOSTS[role],"session":session,
            "issue_sha256":issue_sha,"package_sha256":pair["package_sha256"],
            "row_sha256":node["row_sha256"],"lease_sha256":node["lease_sha256"]}


def certificate(replies,pair,session,issue_sha,action):
    need(set(replies)==set(ROLES),"incomplete dual barrier")
    for role in ROLES:
        fields(replies[role],**identity(role,pair,session,issue_sha),action=action,ok=True)
        bare={k:v for k,v in replies[role].items() if k!="receipt_sha256"}
        fields(replies[role],receipt_sha256=digest(raw(bare)))
    nonce = replies["A"]["stage_nonce"]
    need(isinstance(nonce,str) and re.fullmatch("[0-9a-f]{32}",nonce) and
         nonce == replies["B"]["stage_nonce"], "invalid or different shared stage nonce")
    return digest(raw(replies))

