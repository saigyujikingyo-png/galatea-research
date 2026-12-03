"""Prepare the live source closure and verify or build five offline files from an exact Root handoff."""
import argparse
import io
import re
import subprocess
from pathlib import Path, PurePosixPath
import sys
import zipfile

sys.path.insert(0,str(Path(__file__).resolve().parent))
from duplex_contract import (BOOK,OPERATOR_THREAD,OPERATOR_AUTHORITY,LEDGER_AUTHORITY,RESERVE_MIB,FIRST,HOSTS,GPUS,IMAGE,IP,LIVE_PATH,LIVE_SHA,MODEL_PATHS,
                             REGISTRATION,ROLES,STATION_COMMIT,STATION_CPU,STATION_TREE,TAG,child,digest,fields,file_sha,gpuh,hexd,live_book,
                             live_fields,member,need,parse,raw,read_pin,validate_physical_source)

HERE=Path(__file__).resolve().parent
REGISTER="be5f30635070f3ec58e3f718dab01a72098e5c74"
BASE="71b3c7532035ee8ebc3a85e928b12678d96a60fa19201139695c5acaab2810a9"
BASE_FILES=("kit/channels/pilot_worker.py","kit/channels/pilot_inputs.py","reference/diagnostic_entry.py",
            "science/wave-inputs.json","science/event.png","science/diag_plan.py","science/native_attention.py",
            "registration/registration-model-mount.json","native/libgalatea_roce.so","native/roce_bridge.py")
PHYSICAL=("cedar_client.py","duplex_contract.py","duplex_ctl.py","duplex_evidence.py","duplex_node.py",
          "duplex_runtime.py","duplex_ticket.py","duplex_qualification.py","duplex_return.py","edge_return.py","edge_owner.py","edge_channel.py","pack_duplex.py",
          "RUN.md","INTERFACE.md")
BRIDGE="research/dual-spark-bridge/"
LIVE="research/dual-spark-live/"
SUPPORT={
    "index/event_index.py":("index","event_index.py","7f7cfbddc2a15981b0dc03f3e3d6b195e1d29b8dd8575e41fa95a80f2f5558a1"),
    "index/bridge_index.py":("index","bridge_index.py","c3ebba04c9f7afbf5370dd1b62effe755e1b7595f54495f82d5cf2fa598fb77d"),
    "science/ring_attention.py":("ring","ring_attention.py","637ff4bb556b117d794f9bd24691d63c7479e90633167828e3314c34cb9ec89e"),
    "science/relocate.py":("ring","relocate.py","814346237186815ecdbd648158ad9ac9fb697ac042eb9e42f78eaad043372704"),
    "science/choice.py":("field","choice.py","e0b9e84a59351ed452f53715ae6f5d234d822121dae8ac6b2966a9f96222f854"),
    "science/textproc.py":("field","textproc.py","47be440942284d2db5e5b7cc9fe5f44f88343a082cfc80278319093cf5eae3d4"),
    "science/projected_input.py":("projection","projected_input.py","69531a3dc9a75ba9a543c0de4b70c0ef3a1d65504b05ad1f6f060e6c810e846b")}


def record(data):
    return {"bytes":len(data),"sha256":digest(data)}


def fresh(path,data):
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open("xb") as f: f.write(data)


def git(repo,*args):
    return subprocess.check_output(["git","-C",str(repo),*args])


def board(directory):
    path=child(directory,"public-live-book.json")
    data=read_pin(path,LIVE_SHA); spec=live_book(data)
    scene=spec["scene"]
    for pic in (scene,*scene["views"]):
        pin=pic.get("source_sha256",pic.get("sha256"))
        member(directory,pic["file"],{"bytes":pic["bytes"],"sha256":pin})
    return data


def prepare(args):
    revision=args.commit
    need(re.fullmatch("[a-f0-9]{40}",revision),"use a full station commit")
    git(args.repo,"merge-base","--is-ancestor",REGISTER,revision)
    flat={}
    origins={}
    def add(name,data,origin):
        need(name not in flat,"duplicate source "+name)
        child(args.out,name)
        flat[name]=data;origins[name]=origin
    base=read_pin(args.base_archive,BASE)
    with zipfile.ZipFile(io.BytesIO(base)) as z:
        older=parse(z.read("ISSUE.json"))
        for name in BASE_FILES:
            data=z.read(name)
            fields(older["files"][name],**record(data))
            add(name,data,"W01:"+name)
    for dest,(group,name,sha) in SUPPORT.items():
        add(dest,read_pin(child(getattr(args,group),name),sha),"support:"+group+"/"+name)
    sources=git(args.repo,"ls-tree","-r","--name-only",revision,"--",BRIDGE+"station",BRIDGE+"model",BRIDGE+"galatea_duplex").decode().splitlines()
    mapping={p.removeprefix(BRIDGE):p for p in sources if p.endswith(".py")}
    for name in ("realtime_edge.py","cp1_host.py","host_ports.py","look_handover.py"):
        mapping["science/"+name]=LIVE+name
    if args.extra:
        doc=parse(read_pin(args.extra,args.extra_sha256))
        fields(doc,ticket=TAG,commit=revision)
        for dest,ref in doc["files"].items():
            child(Path("/"),dest);child(Path("/"),ref["git_path"])
            need(dest.startswith(("station/","science/","live/","model/","galatea_duplex/"))
                 and dest.endswith((".py",".js",".mjs",".cjs")) and ref["git_path"].startswith("research/"),
                 "extra must be registered public program source")
            need(dest not in mapping,"overlapping program path")
            data=git(args.repo,"show",revision+":"+ref["git_path"])
            fields(ref,**record(data))
            mapping[dest]=ref["git_path"]
    for dest,ref in mapping.items():
        add(dest,git(args.repo,"show",revision+":"+ref),"git:"+ref)
    for name in PHYSICAL: add("physical/"+name,(HERE/name).read_bytes(),"physical:"+name)
    add(LIVE_PATH,board(args.board),"public-live-book")
    args.out.mkdir(mode=0o700,exist_ok=False)
    for name,data in flat.items(): fresh(child(args.out/"members",name),data)
    lock={"ticket":TAG,"kind":"offline-live-source-lock/1","commit":revision,
          "tree":git(args.repo,"rev-parse",revision+"^{tree}").decode().strip(),"register_commit":REGISTER,
          "archive_parent_sha256":BASE,"files":{n:record(v) for n,v in flat.items()},"origins":origins}
    fresh(args.out/"source-lock.json",raw(lock))
    return {"source_lock_sha256":digest(raw(lock)),"files":len(flat),"commit":revision,"public_live_book_sha256":LIVE_SHA}


def build(args, *, candidate=False):
    lock=parse(read_pin(args.sources/"source-lock.json",args.sources_sha256))
    fields(lock,ticket=TAG,kind="offline-live-source-lock/1",register_commit=REGISTER,archive_parent_sha256=BASE,
           commit=STATION_COMMIT,tree=STATION_TREE)
    root=args.sources/"members"
    flat={n:member(root,n,rec).read_bytes() for n,rec in lock["files"].items()}
    need({p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file()}==set(flat),"unexpected closure member")
    book=live_book(flat[LIVE_PATH])
    review_sha = None if candidate else hexd(args.review_sha256)
    instruction=parse(read_pin(args.contract,args.contract_sha256))
    fields(instruction,ticket=TAG,source_lock_sha256=args.sources_sha256,station_commit=lock["commit"],
           review_sha256=review_sha,edge_source_sha256=hexd(args.edge_source_sha256))
    if not candidate:
        read_pin(args.review,review_sha)
    read_pin(args.edge_source,args.edge_source_sha256)
    reg=parse(flat["registration/registration-model-mount.json"])
    nodes={r:dict(node=HOSTS[r],gpu_uuid_sha256=gpuh(GPUS[r]),model_path=str(MODEL_PATHS[r]),control_ip=IP[r],
                  roce_ip=IP[r],ib_device="rocep1s0f1",ib_port=1,gid_index=3,rdma_devices=["/dev/infiniband/uverbs1"],
                  reservation_text=instruction["reservation_text"][r]) for r in ROLES}
    issue=dict(ticket=TAG,scope="physical",issuer=None if candidate else "Galatea Ubuntu Root",image=IMAGE,launcher="Codex",launcher_thread=OPERATOR_THREAD,
        ledger_writer="Codex",reserve_mib=RESERVE_MIB,operator_authority_sha256=OPERATOR_AUTHORITY,
        ledger_authority_sha256=LEDGER_AUTHORITY,weight_updates=0,**live_fields(book),header_entry="station/header_entry.py",
        stage_entry="station/stage_entry.py",max_clock_error_ms=5000,review_sha256=review_sha,nodes=nodes,
        model=dict(revision=reg["model_revision"],files=reg["model_files"]),
        station=dict(header_port=29633,verbs_port=29633,max_frame=100663296,library="native/libgalatea_roce.so"),
        source_lock_sha256=args.sources_sha256,station_commit=lock["commit"],station_tree=lock["tree"],
        station_cpu_receipt_sha256=STATION_CPU,edge_source_sha256=args.edge_source_sha256,files=lock["files"],
        **{k:instruction[k] for k in ("window_minutes","return_reserve_seconds","minimum_start_seconds","register_timeout_seconds","stages")})
    if candidate:
        issue["review_state"] = "pending"
    validate_physical_source(issue,candidate=candidate)
    name=TAG+".zip";iraw=raw(issue);run=flat["physical/RUN.md"]
    archive=zip_bytes({**flat,"ISSUE.json":iraw})
    release=dict(ticket=TAG,archive=name,archive_sha256=digest(archive),bytes=len(archive),members=len(flat)+1,
                 issue_sha256=digest(iraw),registration_sha256=REGISTRATION,input_book_sha256=BOOK,
                 public_live_book_sha256=LIVE_SHA,run_sha256=digest(run))
    if candidate:
        release["review_state"] = "pending"
    args.out.mkdir(mode=0o700,exist_ok=False)
    for n,v in ((name,archive),("ISSUE.json",iraw),("RUN.md",run),("public-live-book.json",flat[LIVE_PATH]),("release.json",raw(release))):
        fresh(args.out/n,v)
    pin=digest(raw(release));verify(args.out,pin,candidate=candidate)
    return {**release,"release_sha256":pin}

def zip_bytes(files):
    result=io.BytesIO()
    with zipfile.ZipFile(result,"w",compression=zipfile.ZIP_STORED) as z:
        for name,b in sorted(files.items()):
            info=zipfile.ZipInfo(name,(1980,1,1,0,0,0));info.create_system=3
            info.external_attr=(0o100755 if name=="physical/cedar_client.py" else 0o100644)<<16
            z.writestr(info,b)
    return result.getvalue()


def verify(directory,release_pin,*,candidate=False):
    release=parse(read_pin(directory/"release.json",release_pin))
    fields(release,ticket=TAG,archive=TAG+".zip",input_book_sha256=BOOK,registration_sha256=REGISTRATION,public_live_book_sha256=LIVE_SHA)
    archive=read_pin(directory/(TAG+".zip"),release["archive_sha256"])
    iraw=read_pin(directory/"ISSUE.json",release["issue_sha256"])
    issue=parse(iraw)
    validate_physical_source(issue,candidate=candidate)
    need(release.get("review_state")==issue.get("review_state"),"release and issue disagree on review")
    fields(release,bytes=len(archive),members=len(issue["files"])+1)
    run=read_pin(directory/"RUN.md",release["run_sha256"])
    book=read_pin(directory/"public-live-book.json",LIVE_SHA)
    fields(issue,**live_fields(live_book(book)))
    with zipfile.ZipFile(io.BytesIO(archive)) as z:
        expected=set(issue["files"])|{"ISSUE.json"}
        need(len(z.infolist())==len(expected) and set(z.namelist())==expected,"device archive membership")
        need(z.read("ISSUE.json")==iraw and z.read("physical/RUN.md")==run and z.read(LIVE_PATH)==book,
             "outer and inner copies differ")
        for n,s in issue["files"].items():
            child(directory,n)
            need(not z.getinfo(n).is_dir() and z.getinfo(n).file_size==s["bytes"],"invalid device member")
            fields(s,**record(z.read(n)))
    return issue,release


def unpack(args):
    issue,release=verify(args.delivery,args.release_sha256,candidate=args.candidate)
    args.out.mkdir(mode=0o700,exist_ok=False)
    with zipfile.ZipFile(args.delivery/release["archive"]) as z:
        for name in z.namelist(): fresh(child(args.out,name),z.read(name))
    for n in (release["archive"],"release.json","RUN.md","public-live-book.json"):
        fresh(args.out/n,(args.delivery/n).read_bytes())
    (args.out/"physical/cedar_client.py").chmod(0o700)
    verify(args.out,args.release_sha256,candidate=args.candidate)
    return {"ticket":TAG,"members":release["members"],"issue_sha256":release["issue_sha256"]}


def main():
    p=argparse.ArgumentParser(description=__doc__); actions=p.add_subparsers(dest="mode",required=True)
    prep=actions.add_parser("prepare")
    for key in ("repo","base-archive","board","index","ring","field","projection","out"):
        prep.add_argument("--"+key,type=Path,required=True)
    prep.add_argument("--commit",default=STATION_COMMIT)
    prep.add_argument("--extra",type=Path);prep.add_argument("--extra-sha256")
    for name in ("candidate","build"):
        make=actions.add_parser(name)
        pins=["sources","contract","edge-source"]
        if name=="build":
            pins.append("review")
        for key in pins:
            make.add_argument("--"+key,type=Path,required=True)
            make.add_argument("--"+key+"-sha256",required=True)
        make.add_argument("--out",type=Path,required=True)
    for name in ("unpack","verify"):
        q=actions.add_parser(name);q.add_argument("--delivery",type=Path,required=True);q.add_argument("--release-sha256",required=True)
        q.add_argument("--candidate",action="store_true",help="inspect a pending, unissued review candidate")
        if name=="unpack": q.add_argument("--out",type=Path,required=True)
    args=p.parse_args()
    if args.mode=="verify":
        _,result=verify(args.delivery,args.release_sha256,candidate=args.candidate)
    elif args.mode=="candidate":
        result=build(args,candidate=True)
    else:
        result={"prepare":prepare,"build":build,"unpack":unpack}[args.mode](args)
    print(raw(result).decode(),end="")


if __name__=="__main__": main()
