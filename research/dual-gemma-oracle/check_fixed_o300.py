"""Run the fixed-weight CPU fixture via its normal CLI and check selected custody failures."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import patch

from fixed_o300_records import prepare, require, sha, source_kit, wire_data, write


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--fixture-root",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    args=p.parse_args()
    out=args.out.resolve()
    out.mkdir(parents=True,exist_ok=False)
    old=args.fixture_root.resolve()
    o=old/"cpu-o-packed-01"
    s=old/"cpu-s-packed-01"
    kit=old/"release-01/unpacked"
    flags=json.loads((o/"started.json").read_bytes())["requested_args"]
    get=lambda key:flags[flags.index("--"+key)+1]
    auditor=Path(__file__).with_name("fixed_o300.py")
    common=["--source-kit",str(kit),"--cpu-fixture","--plan",get("plan"),"--index",get("index"),
            "--train",get("train"),"--s",str(s)]
    def run(action, tag, tail, o_root=o, rejected=None):
        dest=out/tag
        cmd=[sys.executable,"-B",str(auditor),action,*common,"--o",str(o_root),"--out",str(dest),*tail]
        with (out/(tag+".log")).open("xb") as stream:
            ret=subprocess.run(cmd,stdout=stream,stderr=subprocess.STDOUT,
                               creationflags=getattr(subprocess,"CREATE_NO_WINDOW",0))
        if rejected:
            require(ret.returncode!=0 and not (dest/"complete.json").exists() and
                    rejected in json.loads((dest/"failed.json").read_bytes())["error"],tag)
            return True
        require(ret.returncode==0,tag+": "+(out/(tag+".log")).read_text(encoding="utf8",errors="replace")[-1300:])
        return json.loads((dest/"complete.json").read_bytes())

    audit=run("verify","verified",["--panel","all"])
    base=["--model",get("model"),"--pilot",get("pilot")]
    narrow=run("run","observed",[*base,"--run","fixed-o-fixture-observed","--panel","first-per-kind"])
    full=run("run","unobserved",[*base,"--run","fixed-o-fixture-unobserved","--panel","all","--probe-heads","off"])
    tail=run("verify","remainder",["--panel","remaining"])
    require(set(narrow["selected"]).isdisjoint(tail["selected"]) and
            set(narrow["selected"]+tail["selected"])==set(full["selected"]), "panel overlap")
    require((audit["archived_O_member_condition_rows_verified"],audit["actual_forwards"])==(48,0) and
            narrow["site_rows"]==60 and full["site_rows"]==0 and narrow["original_O_candidate_matches"]==24 and
            full["original_O_candidate_matches"]==48 and full["original_O_candidate_maxabs"]==0 and
            full["actual_updates"]==narrow["actual_updates"]==0 and
            full["adapter_sha256"]==narrow["adapter_sha256"], "ordinary CPU replay failed")
    def lines(path):
        return [json.loads(x) for x in path.read_bytes().splitlines()]
    by=lambda r:(r["pair"],r["wire"],r["condition"],r["member"])
    stored={by(r):r for r in lines(out/"unobserved/rows.jsonl")}
    seen=lines(out/"observed/rows.jsonl")
    require(len(stored)==144 and len({by(r) for r in seen})==len(seen)==72
            and all(stored[by(r)]==r for r in seen), "observation changed a full vocabulary or physical source")
    for r in seen:
        m=r["member"]
        require(r["source_member"]==(m if r["condition"]=="matched" else 1-m) and
                r["receiver_checkpoint_sha256"]==full["originals"]["O"]["checkpoint_sha256"] and
                (r["source_pair"]!=r["pair"])==(r["wire"]=="S"),"wrong member, weight or donor")
    controls={"swapped_terminal_rejected":run("verify","wrong-terminal",[],s,"incorrect file SHA")}
    borrowed=out/"wrong-checkpoint-source"
    wrong_file=Path("training/checkpoints/step-000002.pt")
    names=["complete.json","training/complete.json","training/calibration-000002.json","mapping.json",
           "calibration-reads.jsonl","slot-sources.jsonl",wrong_file]
    for name in map(Path,names):
        dst=borrowed/name
        dst.parent.mkdir(parents=True,exist_ok=True)
        src=(s if name==wrong_file else o)/name
        try:
            os.link(src,dst)
        except OSError:
            shutil.copyfile(src,dst)
    controls["s_weights_under_authentic_o_receipt_rejected"]=run("verify","wrong-weight",[],borrowed,"checkpoint SHA differs")
    source_kit(kit)
    ns=SimpleNamespace(train=Path(get("train")),plan=Path(get("plan")),index=Path(get("index")),
                       o=o,s=s,cpu_fixture=True,panel="first-per-kind")
    _,_,roots,_,cache,_,ids=prepare(ns)
    pid=ids[0]
    def bad(func,expected):
        try:
            func()
        except (ValueError,RuntimeError) as error:
            require(expected in str(error),repr(error))
            return True
        raise AssertionError("mislabelled item was accepted")
    with patch.dict(roots["S"]["map"],{pid:pid}):
        controls["same_pair_substituted_for_shuffle"]=bad(lambda:wire_data(cache,roots,pid,16,False),"different question")
    with patch.dict(roots["O"]["reads"][pid,"swapped",0],{"source_member":0}):
        controls["wrong_physical_member_rejected"]=bad(lambda:wire_data(cache,roots,pid,16,False),"archived read differs")
    with patch.dict(roots["O"]["slots"][(pid,)],{"blind_ids_sha256":"0"*64}):
        controls["wrong_blind_tokens_rejected"]=bad(lambda:wire_data(cache,roots,pid,16,False),"different question")
    write(out/"verified.json",{"scope":"two-update fixed seeded 30-block width-16 CPU receiver",
          "actual_device":"cpu","forwards":{"observed":72,"unobserved":144,"audit":0},"updates":0,
          "all_72_overlapping_full_vocabularies_and_rows_equal":True, "actual_site_records":60,
          "historical_O_member_condition_candidates_equal":[48,48],"maximum_candidate_error":0,
          "source_files":{f.name:sha(f) for f in (Path(__file__),auditor,auditor.with_name("fixed_o300_records.py"))},
          "originals":full["originals"],"new_receipts":{n:sha(out/n/"complete.json") for n in
          ("verified","observed","unobserved","remainder")},"controls":controls})


if __name__=="__main__":
    main()
