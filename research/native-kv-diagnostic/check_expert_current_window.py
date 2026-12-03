"""Regression for the current-window authorization, using only the previously sealed post-2771 CPU fixture."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

from expert_current_window import sha, write_json
from expert_current_issue import ADMISSION, BOOK, DEVICE, SIGNED, TAGS, reservation_text, verify_issued_lease
from score_expert_current import score, scientific_disposition


def pin(path):
    return sha(path.read_bytes())


def options(case):
    p=fixture/case
    opts=dict(device=device,reader=reader,synthetic=True,bookings=p/'synthetic.book',
              book_sha256=pin(p/'synthetic.book'),current_proof=None,current_proof_sha256=None)
    for arm in ("stock","repair"):
        tar=fixture/(arm+'.tar')
        release=p/(arm+'-RELEASED.json')
        for suffix,value in {"":tar,"_sha256":pin(tar),"_booked":p/(arm+'-BOOKED.json'),
                             "_release":release,"_release_sha256":pin(release),
                             "_clearance":fixture/(arm+'.clearance.json'),"_wave":"wave"}.items():
            opts[arm+suffix]=value
    return opts


def observe(case, opts, expected, *, bad_keys=(), observation=(8,8)):
    result=score(SimpleNamespace(**opts))
    rows=tuple(len(result[arm]["rows"]) for arm in ("stock","repair"))
    assert rows==observation and result["window_disposition"]==expected,(case,rows,result["window_disposition"],result["windows_evidence_rejected"])
    assert all(key in result["windows_evidence_rejected"] for key in bad_keys)
    assert result["authorization"]["historical_open_set"]=="UNPROVEN" and result["windows_owner_prefix_verified"] is None
    checks[case]=dict(rows=rows,disposition=expected,full_current_arms=list(result["current_windows"]),
                      rejected=result["windows_evidence_rejected"],pending=result["pending_evidence"])
    return result


def hard_reject(case,opts,expected):
    try:
        score(SimpleNamespace(**opts))
    except ValueError as exc:
        assert expected in str(exc),(expected,str(exc))
        checks[case]={"rejected":str(exc)}
    else:
        raise AssertionError(case+" incorrectly accepted")


def altered(label, path, fn):
    value=json.loads(path.read_bytes())
    fn(value)
    change=out/(label+".json")
    write_json(change,value)
    return change


def args_for(opts):
    argv=[]
    for key,val in opts.items():
        if val is True:
            argv.append("--"+key.replace("_","-"))
        elif val is not None and val is not False:
            argv.extend(("--"+key.replace("_","-"),str(val)))
    return argv


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ("fixture","reader","device","issued","out"):parser.add_argument("--"+key,type=Path,required=True)
    params=parser.parse_args()
    fixture,reader,device,out=params.fixture,params.reader,params.device,params.out
    out.mkdir(mode=0o700)
    here=Path(__file__).resolve().parent
    checks={}
    positive="synthetic_paired_support_on_registered_question_in_separate_windows"
    rejected="windows_evidence_rejected"
    full=options("empty")
    original=json.loads((fixture/"empty/book-both.json").read_bytes())
    assert original["window_disposition"]=="pending_windows_book_prefix"
    base=observe("full-original-book",full,positive)
    assert base["original_disposition_without_historical_witness"]=="pending_windows_book_prefix"
    for key in ("stock","repair","same_registered_row_across_backends"):
        assert base[key]==original[key],key
    for arm in ("stock","repair"):
        assert base[arm]["host"]["generate_total"]==8 and base[arm]["host"]["cold_row_witnessed"]
        assert [g["pairs_observed"] for g in base[arm]["ordinary"].values()]==[5,10]
        assert base[arm]["consumer_witnesses"]==8
    checks["inherited_science"]={"retained_sha256":pin(fixture/"empty/book-both.json"),"arm_and_cross_rows_equal":True,
                                 "within_each_arm":[5,10],"across_arms":len(base["same_registered_row_across_backends"])}

    for name in ("unrelated_A","carried","returned_before_stock","returned_after_stock"):
        observe(name,options(name),positive)
    for name,keys in (("new_B",("stock_book","repair_book")),("new_joint",("stock_book","repair_book")),
                      ("new_before_repair",("repair_book",))):
        observe(name,options(name),rejected,bad_keys=keys)
    proof_path=out/"scoped-proof.json"
    subprocess.run([sys.executable,"-B",str(here/"expert_current_window.py"),"--bookings",str(full["bookings"]),
                    "--book-sha256",full["book_sha256"],"--out",str(proof_path)],check=True)
    projected=dict(full,bookings=None,current_proof=proof_path,current_proof_sha256=pin(proof_path))
    projected_score=out/"complete-archived-cli.json"
    subprocess.run([sys.executable,"-B",str(here/"score_expert_current.py"),*args_for(projected),"--out",str(projected_score)],check=True)
    obj=json.loads(projected_score.read_bytes())
    assert obj["window_disposition"]==positive and obj["current_windows"]==base["current_windows"]
    assert obj["same_registered_row_across_backends"]==base["same_registered_row_across_backends"]
    checks["two_public_cli"]={"score_sha256":pin(projected_score),"projection_sha256":pin(proof_path),"same_both_routes":True}
    observe("wrong-proof-pin",dict(projected,current_proof_sha256="0"*64),rejected,bad_keys=("current_book",))
    observe("wrong-book-pin",dict(full,book_sha256="0"*64),rejected,bad_keys=("current_book",))
    observe("missing-current-book",dict(full,bookings=None),"pending_windows_book_coverage")
    observe("missing-stock-receipt",dict(full,stock_booked=None),"pending_current_window_evidence")
    observe("missing-clearance",dict(full,stock_clearance=None),"pending_physical_release_chain")
    stock_only=observe("absent-repair",dict(full,repair=None),"incomplete_paired_comparison",observation=(8,0))
    assert stock_only["repair"]["actual_generates"] is None and "stock" in stock_only["current_windows"]
    observe("other-arm-BOOKED",dict(full,repair_booked=full["stock_booked"]),rejected,bad_keys=("repair_book",))
    bad=altered("wrong-current-append",full["stock_booked"],lambda v:v.update(book_after_sha256="0"*64))
    observe("wrong-current-append",dict(full,stock_booked=bad),rejected,bad_keys=("stock_book",))
    dup=out/"duplicate-current-release.book"
    doc=json.loads(full["stock_release"].read_bytes())
    dup.write_bytes(full["bookings"].read_bytes()+doc["row"].encode()+b"\r\n")
    observe("duplicate-release",dict(full,bookings=dup,book_sha256=pin(dup)),rejected,bad_keys=("stock_book",))
    hard_reject("different-first-TAR-pin",dict(full,stock_sha256="0"*64),"archive hash differs")
    hard_reject("other-arm-first-TAR",dict(full,stock=full["repair"],stock_sha256=full["repair_sha256"]),"wrong ticket")
    hard_reject("other-arm-clearance",dict(full,stock_clearance=full["repair_clearance"]),"detached from original physical clearance")
    hard_reject("incorrect-release-hash",dict(full,stock_release_sha256="0"*64),"release receipt SHA differs")
    hard_reject("synthetic-first-TAR-on-real-entry",dict(full,synthetic=False),"lease differs from the signed stock job")
    assert pin(params.issued/"local-spark-codex-20261202/CODEX-ADMISSION-r01.md")==ADMISSION
    identity={}
    for arm,pins in SIGNED.items():
        tag=TAGS[arm]
        root=params.issued/tag
        signed=root/"ROOT-ISSUE.json"
        binding=json.loads(signed.read_bytes())
        assert pin(signed)==pins["root_issue"] and binding["admission_sha256"]==ADMISSION and binding["ticket"]==tag
        five=root/"physical-five"
        for path,h in binding["files"].items():
            assert pin(five/path)==h
        release=json.loads((five/"release.json").read_bytes())
        issue=json.loads((five/"ISSUE.json").read_bytes())
        assert binding["reservation_text"]==reservation_text(arm)==issue["reservation_text"]
        assert release["issue_sha256"]==pins["issue"] and release["archive_sha256"]==pins["package"]
        assert release["input_book_sha256"]==BOOK and release["science_device_sha256"]==DEVICE
        # CPU examples are made from the frozen fields only; no claim of a real lease or GPU.
        utc,until="2026-12-02T21:00:00.123456Z","2026-12-02T21:30:00.123456Z"
        lease=dict(ticket=tag,node=issue["node"],owner="Cedar",owner_thread="site-operator-thread",
                   ledger_writer=issue["ledger_writer"],issue_sha256=pins["issue"],package_sha256=pins["package"],
                   input_book_sha256=BOOK,science_device_sha256=DEVICE,utc=utc,until=until,
                   row=f"{utc} RESERVED until {until} | {binding['reservation_text']} | Spark B | {tag}")
        assert verify_issued_lease(arm,lease)["root_issue_sha256"]==pin(signed)
        negatives={}
        for key in lease:
            wrong="2026-12-02T21:29:59Z" if key in ("utc","until") else "wrong"
            try:
                verify_issued_lease(arm,{**lease,key:wrong})
            except ValueError as exc:
                negatives[key]=str(exc)
        assert set(negatives)==set(lease)
        identity[arm]=dict(root_issue_sha256=pin(signed),actual_five_files_verified=5,rejected_fields=negatives)
    checks["two_actual_issued_packages_and_cpu_lease_bindings"]=identity
    # New entry can only change when the unchanged four scientific branches become admissible.
    stock,repair=base["stock"],base["repair"]
    scenarios=[(stock,dict(repair,reproducible_in_this_window=False),"candidate_did_not_reach_repeatability"),
               (dict(stock,reproducible_in_this_window=True),repair,"both_arms_stable"),
               (stock,repair,"paired_support_on_registered_question_in_separate_windows"),
               (dict(stock,ordinary={k:dict(g,stock_signature=0) for k,g in stock["ordinary"].items()}),repair,
                "candidate_stable_stock_target_instability_not_reproduced")]
    for a,b,want in scenarios:
        assert scientific_disposition(a,b)==want
    checks["science_branches"]=[s[2] for s in scenarios]
    write_json(out/"CPU-RECEIPT.json",{"scope":"synthetic only","cases":checks})
    print(len(checks),pin(out/"CPU-RECEIPT.json"))
