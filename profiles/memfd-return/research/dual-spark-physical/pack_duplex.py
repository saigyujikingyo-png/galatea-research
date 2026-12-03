"""Rebuild the r02 engineering candidate from the signed r01 ZIP and original CPU measurement."""
import argparse
import io
from pathlib import Path
import subprocess
import sys
import zipfile

sys.path.insert(0,str(Path(__file__).resolve().parent))
from duplex_contract import BOOK, REGISTRATION, TAG, child, digest, fields, hexd, need, parse, raw, read_pin, validate_physical_source

HERE=Path(__file__).resolve().parent
BASE="9c32377a075a675d312bc2abcdb68deef381f27e"
BASE_TREE="b44bdda6526fb2a8d35b6408a9c8b87ea9e90466"
FAST="4814c89fc4e062c7f00262baefb33dccddf8b429"
FAST_TREE="2378a0e86821937f62ed03b91f96fe6ea9910afe"
LIVE="e575706916d547b3a8f36d7bc963efdbead1c3e5"
LOOKUP="e6edba73976abf23bdc66e85986936dc22037e1b"
LOOKUP_PINS={"runtime.py":"dd7c198649c2b8e5e663da7253323f134fede921b66095dbb71c7dc8b3064e69",
             "worker.py":"38c056215ff8b575cf4720c921b3984e70bf223c843a59b83e262252bd60c068"}
PROOF="ba6100e77b8e7bdc458ae25775a5a8918b4568133c0074a70127f77313207d7b"
OLD_ZIP="a1b9324dc7cc5d1e8f1aa047cbb9431af4bfacad5d6a920dbb2ec6b8903aeffb"
OLD_ISSUE="af7414692f4e56054ea757534b161773d75da9b59e3596ddffab47f7eaf288a0"
ENGINE=("model/engine.py","model/prefill.py","model/runtime.py","model/worker.py")


def git(*args):
    return subprocess.check_output(["git","-C",str(HERE),*args])


def record(data):
    return {"bytes":len(data),"sha256":digest(data)}


def fresh(p,data):
    p.parent.mkdir(parents=True,exist_ok=True)
    with p.open("xb") as stream: stream.write(data)


def build(args):
    revision=git("rev-parse","--verify",args.revision+"^{commit}").decode().strip()
    git("merge-base","--is-ancestor",BASE,revision)
    need(git("rev-parse",BASE+"^{tree}").decode().strip()==BASE_TREE,"different r01 physical tree")
    need(git("rev-parse",FAST+"^{tree}").decode().strip()==FAST_TREE,"different measured tree")
    need(git("rev-parse",LOOKUP+"^").decode().strip()==LIVE,"different live compatibility parent")
    for name,pin in LOOKUP_PINS.items():
        need(digest(git("show",LOOKUP+":research/dual-spark-bridge/model/"+name))==pin,"different lookup source")
    proof=parse(read_pin(args.stage_proof,PROOF))
    fields(proof,status="PASS_LOCAL_CPU")
    fields(proof["source"],commit=FAST,tree=FAST_TREE)
    with zipfile.ZipFile(io.BytesIO(read_pin(args.parent_archive,OLD_ZIP))) as parent:
        iq=parent.read("ISSUE.json")
        need(digest(iq)==OLD_ISSUE,"different r01 formal ISSUE")
        first=parse(iq)
        fields(first,ticket="native-kv-duplex-ab-w02-r01",review_state="review_bound",stage_transport="sealed_memfd")
        need(len(parent.namelist())==54 and set(parent.namelist())==set(first["files"])|{"ISSUE.json"},"different r01 inventory")
        files={name:parent.read(name) for name in first["files"]}
    for name,data in files.items(): fields(first["files"][name],**record(data))
    original=first["files"]
    for name,pin in proof["source"]["files_sha256"].items():
        original_data = git("show",FAST+":research/dual-spark-bridge/"+name) if name.startswith("tests/") else files[name]
        need(digest(original_data)==pin,"changed measured member: "+name)
    need(digest(files["science/wave-inputs.json"])==BOOK and digest(files["registration/registration-model-mount.json"])==REGISTRATION,
         "different workload")
    for name in [k for k in files if k.startswith("physical/")]+["physical/w02_worker_receipts.py"]:
        files[name]=git("show",revision+":research/dual-spark-physical/"+name.split("/")[1])
    for name in ENGINE:
        files[name]=git("show",revision+":research/dual-spark-bridge/"+name)
    for name in ("candidate_issue_sha256","candidate_archive_sha256"):
        first.pop(name,None)
    first.update(ticket=TAG, issuer=None, review_state="pending", review_sha256=None,
                 worker_prefill=dict(first_site="layer1.self_attn.pre",qkv_site="layer1.qkv_proj.pre",
                                     consumer="guarded_per_layer",receipt_version=1))
    parent_sources=first["sources"]
    first["sources"]=dict(parent_ticket="native-kv-duplex-ab-w02-r01",parent_archive_sha256=OLD_ZIP,
        parent_issue_sha256=OLD_ISSUE,physical_base=BASE,physical_base_tree=BASE_TREE,
        first_window_archive_sha256=parent_sources["parent_archive_sha256"],original_arm=parent_sources["original_arm"],
        measured_commit=FAST,measured_tree=FAST_TREE,stage_cpu_sha256=PROOF,measured_originals=proof["source"]["files_sha256"],
        first_attention_reference=LIVE,per_lookup_reference=LOOKUP,per_lookup_originals=LOOKUP_PINS,physical_revision=revision,physical_tree=git("rev-parse",revision+"^{tree}").decode().strip(),
        changed={n:{"before":original.get(n),"after":record(v)} for n,v in files.items() if record(v)!=original.get(n)},
        inherited_members={n:r for n,r in original.items() if r==record(files[n])})
    first["files"]={k:record(v) for k,v in sorted(files.items())}
    return five(args.out,first,files)


def five(out,issue,files):
    validate_physical_source(issue,candidate=True)
    iraw=raw(issue)
    buf=io.BytesIO()
    with zipfile.ZipFile(buf,"w",compression=zipfile.ZIP_STORED) as z:
        for name,data in sorted({**files,"ISSUE.json":iraw}.items()):
            info=zipfile.ZipInfo(name,(1980,1,1,0,0,0))
            info.create_system=3
            info.external_attr=(0o100755 if name=="physical/cedar_client.py" else 0o100644)<<16
            z.writestr(info,data)
    archive=buf.getvalue()
    run=files["physical/RUN.md"]
    rel=dict(ticket=TAG,archive=TAG+".zip",archive_sha256=digest(archive),bytes=len(archive),members=len(files)+1,
             issue_sha256=digest(iraw),input_book_sha256=BOOK,registration_sha256=REGISTRATION,
             review_state=issue["review_state"],run_sha256=digest(run))
    out.mkdir(mode=0o700,exist_ok=False)
    for n,data in ((TAG+".zip",archive),("ISSUE.json",iraw),("RUN.md",run),
                   ("wave-inputs.json",files["science/wave-inputs.json"]),("release.json",raw(rel))):
        fresh(out/n,data)
    pin=digest(raw(rel))
    verify(out,pin,candidate=True)
    return {**rel,"release_sha256":pin}


def verify(directory,release_pin,*,candidate=False):
    rel=parse(read_pin(directory/"release.json",release_pin))
    fields(rel,ticket=TAG,archive=TAG+".zip",input_book_sha256=BOOK,registration_sha256=REGISTRATION)
    iraw=read_pin(directory/"ISSUE.json",rel["issue_sha256"])
    issue=parse(iraw)
    validate_physical_source(issue,candidate=candidate)
    data=read_pin(directory/rel["archive"],rel["archive_sha256"])
    fields(rel,bytes=len(data),members=len(issue["files"])+1,review_state=issue["review_state"])
    run=read_pin(directory/"RUN.md",rel["run_sha256"])
    book=read_pin(directory/"wave-inputs.json",BOOK)
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        need(len(z.infolist())==rel["members"] and set(z.namelist())==set(issue["files"])|{"ISSUE.json"},"different inventory")
        for name,spec in issue["files"].items():
            child(directory,name)
            fields(spec,**record(z.read(name)))
        need(z.read("ISSUE.json")==iraw and z.read("physical/RUN.md")==run and z.read("science/wave-inputs.json")==book,
             "outer and inner files differ")
    return issue,rel


def unpack(args):
    _,rel=verify(args.delivery,args.release_sha256,candidate=args.candidate)
    args.out.mkdir(mode=0o700,exist_ok=False)
    with zipfile.ZipFile(args.delivery/rel["archive"]) as z:
        for name in z.namelist(): fresh(child(args.out,name),z.read(name))
    for name in (rel["archive"],"release.json","RUN.md","wave-inputs.json"):
        fresh(args.out/name,(args.delivery/name).read_bytes())
    (args.out/"physical/cedar_client.py").chmod(0o700)
    return rel


def bind_review(args):
    issue,rel=verify(args.delivery,args.release_sha256,candidate=True)
    fields(issue,review_state="pending",issuer=None,review_sha256=None)
    review=parse(read_pin(args.review,args.review_sha256))
    fields(review,ticket=TAG,status="PASS",candidate_issue_sha256=rel["issue_sha256"],candidate_archive_sha256=rel["archive_sha256"])
    need(isinstance(review.get("reviewer"),str) and review["reviewer"].strip() and review["reviewer"].strip().lower()!="gauss",
         "named nonauthor review required")
    with zipfile.ZipFile(args.delivery/rel["archive"]) as z:
        files={name:z.read(name) for name in issue["files"]}
    issue.update(review_state="review_bound",issuer="Galatea Ubuntu Root",review_sha256=args.review_sha256,
                 candidate_issue_sha256=rel["issue_sha256"],candidate_archive_sha256=rel["archive_sha256"])
    return five(args.out,issue,files)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest="cmd",required=True)
    make=sub.add_parser("build")
    for name in ("parent-archive","stage-proof","out"): make.add_argument("--"+name,type=Path,required=True)
    make.add_argument("--revision",required=True)
    for verb in ("verify","unpack","bind-review"):
        p=sub.add_parser(verb)
        p.add_argument("--delivery",type=Path,required=True)
        p.add_argument("--release-sha256",required=True)
        if verb!="verify": p.add_argument("--out",type=Path,required=True)
        if verb!="bind-review": p.add_argument("--candidate",action="store_true")
        else:
            p.add_argument("--review",type=Path,required=True)
            p.add_argument("--review-sha256",required=True)
    args=parser.parse_args()
    if args.cmd=="verify": _,result=verify(args.delivery,args.release_sha256,candidate=args.candidate)
    else: result={"build":build,"unpack":unpack,"bind-review":bind_review}[args.cmd](args)
    print(raw(result).decode(),end="")


if __name__=="__main__": main()
