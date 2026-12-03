"""Drive both expert scorers with the original O4/O5/X5 artifacts and the custodian's two exact tools."""
import argparse
from hashlib import sha256
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tarfile
from unittest.mock import patch


def sha(data):
    return sha256(data).hexdigest()


def save(path, value):
    with path.open("x", encoding="utf-8", newline="\n") as target:
        json.dump(value, target, sort_keys=True, indent=2)
        target.write("\n")
    return path


def load_tool(path, pin):
    assert sha(path.read_bytes()) == pin
    spec = importlib.util.spec_from_file_location(path.stem, path)
    tool = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tool)
    return tool


def run_tool(tool, book, args):
    # Only the handle is simulated. Pairing, physical lines, prefixes, and output are original code.
    with patch.object(tool, "read_locked", lambda _: (book, "2026-12-02T13:00:00Z")), patch.object(sys,"argv",[tool.__file__,*map(str,args)]):
        try:
            tool.main()
        except SystemExit as exc:
            assert exc.code in (0,2), exc.code
            return exc.code
    raise AssertionError("Windows tool did not report its exit")


def archive_files(bench, x5, arm, case):
    if case=="X5":
        return x5/(arm+".tar"), x5/(arm+".clearance.json"), x5/(arm+".release.json")
    record = json.loads((bench/"cases/A-C-0/case.json").read_bytes())["arms"][arm]
    paths = [bench/record[k] for k in ("tar_blob","clearance","release")]
    assert [sha(f.read_bytes()) for f in paths]==[record[k] for k in ("tar_sha256","clearance_sha256","release_sha256")]
    return paths


def gather(ctx, name, case, data, *, archives=None):
    original = data.splitlines(keepends=True)
    book = case/"synthetic.book"
    book.write_bytes(data)
    common, owner, witness = [], [], []
    prior = None
    seen = {}
    for arm in ("stock","repair"):
        tar, clear, rel_input = archives[arm] if archives is not None else archive_files(ctx.bench,ctx.x5,arm,name)
        if name=="X5":
            booked = ctx.x5/("BOOKED-"+arm+".json")
            release = rel_input
            audit = ctx.x5/("owner-"+arm+".json")
        else:
            with tarfile.open(tar,"r:") as opened:
                reserve = json.load(opened.extractfile("lease-pinned.json"))
            released = json.loads(rel_input.read_bytes())
            n=reserve["number"]
            ix,line=next((i,b.decode().rstrip("\r\n")) for i,b in reversed(list(enumerate(original[:n-1],1))) if b" | Spark B | " in b)
            reserve.update(state="RESERVED",previous_number=ix,previous_row_sha256=sha(line.encode()))
            for d in (reserve,released):
                n=d["number"]
                assert original[n-1].decode().rstrip("\r\n")==d["row"]
                d.update(book_before_sha256=sha(b"".join(original[:n-1])),book_after_sha256=sha(b"".join(original[:n])))
            booked=save(case/(arm+"-BOOKED.json"),reserve)
            release=save(case/(arm+"-RELEASED.json"),released)
            audit=case/(arm+"-audit.json")
            tag=reserve["ticket"]
            opts=["--book",book,"--role","B","--ticket",tag,"--booked",booked,"--released",release,"--out",audit,
                  "--first-tar-sha",sha(tar.read_bytes()),"--clearance-sha",sha(clear.read_bytes())]
            if prior: opts.extend(["--prior-audit",prior])
            run_tool(ctx.audit_tool,b"".join(original[:released["number"]]),opts)
        prior=audit
        audit_doc=json.loads(audit.read_bytes())
        res=audit_doc["reservation"]
        target=res["number"]
        declared = {"O4":("witness-O4-target100.json","witness-O4-target104.json"),
                    "O5":("witness-O5-target100.json","witness-O5-target104-empty-control.json")}
        if name in declared:
            wit=ctx.custody/"out"/declared[name][arm=="repair"]
        else:
            witness_book = (ctx.x5/("book-"+arm+".md")).read_bytes() if name=="X5" else data
            after, before = res["book_after_bytes"], res["book_before_bytes"]
            wr=save(case/(arm+"-write.json"),dict(line_number=target,line_sha256=res["row_sha256"],
                    file_sha256_before=res["book_before_sha256"],file_sha256_after=res["book_after_sha256"],bytes_added=after-before))
            snap=case/(arm+"-before.synthetic")
            snap.write_bytes(witness_book[:before])
            wit=case/(arm+"-witness.json")
            run_tool(ctx.witness_tool,witness_book,["--book",book,"--target-line",target,"--label",name+"-"+arm,"--out",wit,
                                                    "--receipt",wr,"--before-snapshot",snap])
        def flags(suffix, value):
            return ["--"+arm+suffix,str(value)]
        common += flags("",tar)+flags("-sha256",sha(tar.read_bytes()))+flags("-clearance",clear)+flags("-release",release)+flags("-release-sha256",sha(release.read_bytes()))
        owner += flags("-booked",booked)+flags("-ledger-audit",audit)+flags("-ledger-audit-sha256",sha(audit.read_bytes()))
        witness += flags("-open-before",wit)+flags("-open-before-sha256",sha(wit.read_bytes()))
        seen[arm]=dict(witness_sha256=sha(wit.read_bytes()),audit_sha256=sha(audit.read_bytes()),tar_sha256=sha(tar.read_bytes()))
    return book,common,owner,witness,seen


def without(argv, switch):
    i=argv.index(switch)
    return argv[:i]+argv[i+2:]


def score(ctx, case, label, args):
    out=case/(label+".json")
    command=[sys.executable,"-B",str(ctx.layout/"reader/score_expert_pair.py"),"--reader",str(ctx.layout/"reader/read_trace_02.py"),"--device",str(ctx.device),*args,"--out",str(out)]
    call=subprocess.run(command, capture_output=True,text=True)
    if not out.exists():
        raise AssertionError((label,call.returncode,call.stderr[-1500:]))
    obj=json.loads(out.read_bytes())
    return {"exit":call.returncode,"disposition":obj["window_disposition"],
            "observed_rows":{arm:len(obj[arm]["rows"]) for arm in ("stock","repair")},
            "rejected":obj["windows_evidence_rejected"],"pending":obj["pending_evidence"],
            "prefix":{k:{x:v for x,v in val.items() if x in ("open_at_target","related_open_at_target","unclear_counts","verified")} for k,val in obj["windows_open_before"].items()}}


def inputs(args):
    o4=(args.custody/"inputs/O4.book.md").read_bytes()
    o5=(args.custody/"inputs/O5.book.md").read_bytes()
    x5=(args.x5/"book-repair.md").read_bytes()
    assert tuple(map(sha,(o4,o5,x5)))==("d8f386ba16fbccd70ad17797d3c9abdc85b756f8d7cc984f007e817f1c3718d7",
        "1ff224971926cd57df432955f9a3d496e1cd7dbe57789437ab6fd9a3955c0b5c","af71ef1915403419cdf9958d0a65a1a01cf27dd5cdebbfed448bb5a1049dd971")
    cases={"O4":o4,"O5":o5,"X5":x5}
    # An unrelated A opening before the stock reservation; the expert intervals contain no foreign business.
    clean=o4.splitlines(keepends=True)
    clean[96]=clean[96].replace(b"Spark B",b"Spark A")
    clean[100]=clean[104]=b"\r\n"
    cases["A_only"]=b"".join(clean)
    for label,role in (("joint_B",b"Spark A + Spark B"),("other_A_does_not_close_B",b"Spark B")):
        lines=clean.copy()
        lines[96]=lines[96].replace(b"Spark A",role)
        if label=="other_A_does_not_close_B":
            lines[97]=b"2026-12-01T23:52:00Z RELEASED | other device | Spark A | other-x\r\n"
        cases[label]=b"".join(lines)
    return cases


def run(ctx):
    ctx.out.mkdir(mode=0o700)
    ctx.audit_tool=load_tool(ctx.custody.parent/"ledger_audit.py","4f3ee43c387820abdcd1d122108505c111c52f753993a9db3ebb5eaa2bddcab5")
    ctx.witness_tool=load_tool(ctx.custody/"tool/ledger_prefix_witness.py","fdb0da48dc4627ae2ef0486814928e4b8cdd370f885d5982c594f80691a0b1e0")
    result={}
    for name,data in inputs(ctx).items():
        case=ctx.out/name
        case.mkdir()
        book,common,owner,witness,seen=gather(ctx,name,case,data)
        proof=case/"projection.json"
        subprocess.run([sys.executable,"-B",str(ctx.layout/"reader/expert_booking.py"),"--bookings",str(book),"--book-sha256",sha(data),"--out",str(proof)],check=True)
        routes={"book":["--bookings",str(book),"--book-sha256",sha(data)],
                "projection":["--booking-proof",str(proof),"--booking-proof-sha256",sha(proof.read_bytes()),"--book-sha256",sha(data)],"windows":owner}
        record={"inputs":seen}
        for key,route in routes.items():
            readings={"both":common+route+witness}
            if name in ("O4","A_only"):
                readings["missing_repair_pin"]=common+route+without(witness,"--repair-open-before-sha256")
            if name=="A_only":
                reads=common+route+witness
                readings["repair_absent"]=[v for i,v in enumerate(reads) if (not i%2 and not v.startswith("--repair")) or (i%2 and not reads[i-1].startswith("--repair"))]
                reads=reads.copy()
                reads[reads.index("--repair-open-before-sha256")+1]="0"*64
                readings["wrong_repair_pin"]=reads
            for variant,cmd in readings.items():
                label=key+"-"+variant
                x=score(ctx,case,label,cmd)
                assert x["observed_rows"]=={"stock":8,"repair":0 if variant=="repair_absent" else 8}
                if name in ("O4","X5"):
                    line=97 if name=="O4" else 96
                    assert x["exit"]==2 and x["prefix"]["stock"]["open_at_target"]==[line],(label,x)
                elif name=="O5":
                    assert x["exit"]==2 and x["prefix"]["stock"]["open_at_target"]==[97] and x["prefix"]["repair"]["open_at_target"]==[],(label,x)
                elif name in ("joint_B","other_A_does_not_close_B"):
                    assert x["exit"]==2 and x["disposition"]=="windows_evidence_rejected",(label,x)
                    assert x["prefix"]["stock"]["related_open_at_target" if name=="joint_B" else "open_at_target"]==[97]
                elif variant=="both":
                    assert x["disposition"]=="synthetic_paired_support_on_registered_question_in_separate_windows",(label,x)
                elif variant=="repair_absent":
                    assert x["disposition"]=="incomplete_paired_comparison",(label,x)
                elif variant=="missing_repair_pin":
                    assert x["disposition"]=="pending_windows_book_prefix",(label,x)
                else:
                    assert x["exit"]==2 and "SHA" in x["rejected"]["repair_open_before"],(label,x)
                record[label]=x
        result[name]=record
    save(ctx.out/"SUMMARY.json",result)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    for key in ("custody","bench","x5","layout","device","out"):
        parser.add_argument("--"+key,type=Path,required=True)
    run(parser.parse_args())
