"""Score only the two approved stock/repair windows against the current original Windows book."""
import argparse
import json
from pathlib import Path

from expert_booking import require_sha
from expert_current_issue import (
    ADMISSION, HANDOFF, OPERATOR, OPERATOR_AUTHORITY, OPERATOR_THREAD, WRITER,
    bind_first_tar, check_operator_aliases,
)
from expert_current_window import CUT, current_arm, project, sha, validate_projection, write_json
from expert_evidence import TAGS, check
from expert_prefix import MissingPrefix
from score_expert_pair import compare_arms, missing_arm, read_arm, verified_reader


def scientific_disposition(stock, repair):
    if not repair["reproducible_in_this_window"]:
        return "candidate_did_not_reach_repeatability"
    if stock["reproducible_in_this_window"]:
        return "both_arms_stable"
    if any(group["stock_signature"] for group in stock["ordinary"].values()):
        return "paired_support_on_registered_question_in_separate_windows"
    return "candidate_stable_stock_target_instability_not_reproduced"


def get_current(args):
    if args.bookings is None and args.current_proof is None:
        return None
    if not args.book_sha256:
        raise MissingPrefix("current original book SHA missing")
    if args.bookings is not None:
        return validate_projection(project(args.bookings.read_bytes(),args.book_sha256),args.book_sha256)
    if not args.current_proof_sha256:
        raise MissingPrefix("current original-book projection SHA missing")
    data=args.current_proof.read_bytes()
    check(sha(data)==args.current_proof_sha256, "different current original-book projection")
    return validate_projection(json.loads(data),args.book_sha256)


def score(args):
    reader=verified_reader(args.reader,args.device)
    pending,rejected,checked,issued={}, {}, {}, {}
    proof=None
    try:
        proof=get_current(args)
        if proof is None:
            pending["current_book"]="current original book or its scoped projection missing"
    except (FileNotFoundError,MissingPrefix) as exc:
        pending["current_book"]=str(exc)
    except (TypeError,KeyError,ValueError) as exc:
        rejected["current_book"]=str(exc)
    values=[]
    for arm,tag in TAGS.items():
        tar=getattr(args,arm)
        tar_pin=getattr(args,arm+"_sha256")
        clear=getattr(args,arm+"_clearance")
        release=getattr(args,arm+"_release")
        rel_pin=getattr(args,arm+"_release_sha256")
        booked=getattr(args,arm+"_booked")
        if not tar or not tar.is_file() or not tar_pin:
            pending[arm+"_tar"]="original first TAR or SHA missing"
            values.append(missing_arm(arm))
            continue
        evidence=None
        if clear and release and rel_pin and clear.is_file() and release.is_file():
            require_sha(rel_pin)
            evidence=(clear,release,rel_pin)
        else:
            pending[arm+"_release"]="current release, its SHA or physical clearance missing"
        require_sha(tar_pin)
        # All eight original rows, the causal clearance, the two distributions and the physical identity use the frozen reader.
        value=read_arm(tar,tar_pin,getattr(args,arm+"_wave"),arm,reader,args.device,evidence=evidence,
                       reservation_writer=WRITER,release_writer=WRITER)
        values.append(value)
        host=value[0]["host"]
        check(host is not None and host["ticket"]==tag,"archive is for another physical arm")
        signature=bind_first_tar(arm,tar,host,allow_unsigned_fixture=args.synthetic)
        if signature is not None:
            issued[arm]=signature
            if host["released"] is not None:
                clear_data=clear.read_bytes()
                check(sha(clear_data)==host["released"]["clearance_sha256"], "clearance bytes changed after verification")
                check_operator_aliases(json.loads(clear_data))
        if booked is None or not booked.is_file():
            pending[arm+"_booked"]="original BOOKED receipt missing"
        elif proof is not None and host["released"]:
            try:
                booked_data=booked.read_bytes()
                receipt=json.loads(booked_data)
                release_data=release.read_bytes()
                check(sha(release_data)==rel_pin,"release bytes changed since physical verification")
                released=json.loads(release_data)
                check_operator_aliases(receipt)
                check_operator_aliases(released)
                checked[arm]=current_arm(proof,host,receipt,released,
                                         reservation_writer=WRITER,release_writer=WRITER)
                checked[arm].update(reservation_writer=receipt["ledger_writer"],release_writer=released["ledger_writer"])
                checked[arm]["booking_sha256"]=sha(booked_data)
                checked[arm]["release_sha256"]=rel_pin
                checked[arm]["clearance_sha256"]=host["released"]["clearance_sha256"]
                checked[arm]["first_tar_sha256"]=tar_pin
            except MissingPrefix as exc:
                pending[arm+"_book"]=str(exc)
            except (KeyError,TypeError,ValueError) as exc:
                rejected[arm+"_book"]=str(exc)
    # Preserve the stock-to-repair release order, worker births, and all original row-by-row cross-arm checks.
    result=compare_arms(*values,reader,bookings=proof["book"] if proof else None,
                        pending=pending,rejected=rejected)
    inherited=result["window_disposition"]
    result["original_disposition_without_historical_witness"]=inherited
    if (inherited=="pending_windows_book_prefix" and not rejected and not pending and set(checked)==set(TAGS)):
        result["window_disposition"]=scientific_disposition(result["stock"],result["repair"])
        if args.synthetic:
            result["window_disposition"]="synthetic_"+result["window_disposition"]
    elif rejected:
        result["window_disposition"]="windows_evidence_rejected"
    elif inherited=="pending_windows_book_prefix":
        result["window_disposition"]="pending_current_window_evidence"
    result.update(
        signed_lease_inputs=issued,
        authorization={"operator":OPERATOR,"operator_thread":OPERATOR_THREAD,"operator_authority_sha256":OPERATOR_AUTHORITY,
                       "admission_sha256":ADMISSION,"writer_handoff_sha256":HANDOFF,"tickets":TAGS,"current_ledger_writer":WRITER,"device":"Spark B","historical_line":CUT,"historical_open_set":"UNPROVEN",
                       "historical_prefix_used_for_science":False},
        input_scope="synthetic CPU" if args.synthetic else "operator-supplied current original receipts",
        current_windows=checked,current_original_book_sha256=proof["book"]["book_sha256"] if proof else None,
        current_projection_sha256=args.current_proof_sha256 if args.current_proof else None,
        pending_evidence=pending,windows_evidence_rejected=rejected)
    return result


def cli():
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ("reader","device","out"):
        parser.add_argument("--"+key,type=Path,required=True)
    for arm in TAGS:
        for suffix in ("","-clearance","-release","-booked"):
            parser.add_argument("--"+arm+suffix,type=Path)
        for suffix in ("-sha256","-release-sha256"):
            parser.add_argument("--"+arm+suffix)
        parser.add_argument("--"+arm+"-wave",default="wave")
    options=parser.add_mutually_exclusive_group()
    options.add_argument("--bookings",type=Path)
    options.add_argument("--current-proof",type=Path)
    parser.add_argument("--book-sha256")
    parser.add_argument("--current-proof-sha256")
    parser.add_argument("--synthetic",action="store_true",help="label all fixture results as synthetic")
    args=parser.parse_args()
    if not (args.stock or args.repair):
        parser.error("supply at least one original archive")
    result=score(args)
    write_json(args.out,result)
    return 2 if result["windows_evidence_rejected"] else 0


if __name__=="__main__":
    raise SystemExit(cli())
