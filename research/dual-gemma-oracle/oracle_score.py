"""Read the prespecified last 150 updates and matched/swapped calibration for the B oracle."""
from math import comb, fsum, isfinite
from pathlib import Path
from statistics import median
import struct
import json
# The portable archive stores the ordinary campaign beside its oracle entry.
import sys
_local=Path(__file__).resolve().parent.parent
sys.path.insert(0,str(_local/("channels" if (_local/"channels").is_dir() else "dual-gemma-channels")))
from pilot_inputs import file_sha, require


def double_sided(right,wrong):
    n=right+wrong
    if n==0:
        return None
    return min(1.0,(2*sum(comb(n,k) for k in range(min(right,wrong)+1)))/(1<<n))


def summarize(classes,ces,*,expected_pairs=900):
    require(len(classes)==len(ces) and all(c in ("R","W","split","tie") for c in classes)
            and all(isfinite(x) and x>=0 for x in ces), "invalid paired outcomes or cross entropy")
    counts={key:classes.count(key) for key in ("R","W","split","tie")}
    r,w=counts["R"],counts["W"]
    p=double_sided(r,w)
    fraction=r/(r+w) if r+w else None
    mean=fsum(ces)/len(ces) if ces else None
    if len(ces)!=expected_pairs:
        verdict="INCOMPLETE"
    elif mean<.55 and fraction is not None and fraction>=.70 and p<1e-6:
        verdict="POSITIVE"
    elif mean>=.66 and p is not None and p>.05:
        verdict="NEGATIVE"
    else:
        verdict="PARTIAL"
    return {"pairs":len(ces),"members":2*len(ces),"expected_pairs":expected_pairs,"counts":counts,
            "decisive_pairs":r+w,"right_fraction_decisive":fraction,"two_sided_exact_p":p,
            "p_convention_no_decisive_pairs":"undefined","mean_two_member_full_vocabulary_ce":mean,"verdict":verdict}


def margins_of(logits, targets):
    # The training receiver subtracts candidate logits in FP32, including widely separated exponents.
    require(all(type(value) in (int,float) and isfinite(value) and abs(value)<=3.4028234663852886e38 and
                struct.unpack("=f",struct.pack("=f",value))[0]==value for row in logits for value in row),
            "candidate logit is not a finite representable original FP32 value")
    return [struct.unpack("=f",struct.pack("=f",z[0]-z[1]))[0]*(1-2*t)
            for z,t in zip(logits,targets,strict=True)]


def class_of(row):
    logits=row["candidate_logits"]
    require(len(logits)==2 and all(len(z)==2 and all(isfinite(v) for v in z) for z in logits)
            and sorted(row["targets"])==[0,1],"nonfinite or incomplete physical candidates")
    m=margins_of(logits,row["targets"])
    require(m==row["target_margins"], "physical candidate logits disagree with oriented margins")
    if 0 in m:
        return "tie"
    if min(m)>0: return "R"
    if max(m)<0: return "W"
    return "split"


def read_window(root,plan,*,start=151,end=300):
    root=Path(root)
    scores,ces,ids,digests,missing,widths=[],[],set(),{},[],set()
    for step in range(start,end+1):
        path=root/"steps"/f"{step:06d}.json"
        if not path.exists():
            missing.append(step)
            continue
        d=json.loads(path.read_bytes())
        planned=plan["batches"][step-1]
        require(d["step"]==step and d["stage"]=="behavior" and
                [r["pair"] for r in d["pairs"]]==planned["pairs"] and
                [r["anchor"] for r in d["anchors"]]==planned["anchors"]
                and len(d["pairs"])==6 and len(d["anchors"])==4, "wrong original six-pair/four-anchor update")
        current=[]
        for row in d["pairs"]:
            require(row["pair"] not in ids,"repeated scored pair")
            ids.add(row["pair"])
            scores.append(class_of(row))
            width=row["full_vocabulary_width"]
            require(type(width) is int and width>236799,"missing full vocabulary")
            widths.add(width)
            ce=row["full_vocabulary_answer_ce"]
            current.append(ce)
            ces.append(ce)
        require(abs(fsum(current)/6-d["terms"]["answer_ce"])<1e-10*max(1,abs(d["terms"]["answer_ce"])),
                "per-pair full-vocabulary CE does not reproduce the recorded unaltered loss term")
        digests[str(step)]=file_sha(path)
    require(len(widths)<=1,"inconsistent vocabulary width")
    return summarize(scores,ces,expected_pairs=(end-start+1)*6) | {"steps":[start,end],"missing_steps":missing,
                "vocabulary_width":next(iter(widths),None),"source_step_sha256":digests,"measure":"pre-optimizer forward on the six signed fit pairs"}


def read_calibration(root,plan,step):
    path=Path(root)/f"calibration-{step:06d}.json"
    result=json.loads(path.read_bytes())
    source=result["rows"]
    require([r["pair"] for r in source]==plan["calibration_pairs"] and len(source)==result["pairs"]
            and len({r["pair"] for r in source})==len(source),"invalid original held-out calibration membership")
    n,ties=0,0
    by_kind={}
    advantages=[]
    for r in source:
        require(set(r["logits"])=={"matched","swapped"} and sorted(r["targets"])==[0,1],
                "missing one of the coupled physical conditions")
        margins={}
        for cond,z in r["logits"].items():
            require(len(z)==2 and all(len(v)==2 and all(isfinite(x) for x in v) for v in z),
                    "incomplete calibration candidate rows")
            margins[cond]=margins_of(z,r["targets"])
        passed=min(margins["matched"])>0 and max(margins["swapped"])<0
        require(margins==r["target_margins"] and passed==r["strict_flip"],"changed calibration sign or binding")
        advantage=(sum(margins["matched"])-sum(margins["swapped"]))/4
        row_ties=sum(x==0 for pair in margins.values() for x in pair)
        require(advantage==r["matched_minus_swapped_half_margin"] and row_ties==r["tied_member_cases"],
                "wrong raw directional advantage or ties")
        group=by_kind.setdefault(r["kind"],{"pairs":0,"coupled_strict_flips":0})
        group["pairs"]+=1
        group["coupled_strict_flips"]+=int(passed)
        advantages.append(advantage)
        n+=int(passed)
        ties+=row_ties
    require(n==result["strict_flips"] and median(advantages)==result["median_advantage"], "wrong calibration aggregation")
    return {"step":step,"held_out_pairs":len(source),"coupled_strict_flips":n,"member_condition_rows":4*len(source),
            "by_kind":by_kind,"tied_member_conditions":ties,"median_advantage":result["median_advantage"],"sha256":file_sha(path)}

def main():
    import argparse
    parser=argparse.ArgumentParser(description="Read the signed 151-300 window from a completed or interrupted physical job")
    parser.add_argument("--plan",type=Path,required=True)
    parser.add_argument("--plan-sha256",required=True)
    parser.add_argument("--training",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    from oracle_train import FORMAL_PLAN
    require(args.plan_sha256==FORMAL_PLAN==file_sha(args.plan), "wrong physical training plan")
    plan=json.loads(args.plan.read_bytes())
    raw_started=json.loads((args.training.parent/"started.json").read_bytes())
    require(raw_started["condition"] in ("O","S") and FORMAL_PLAN in raw_started["requested_args"], "wrong parent")
    answer={"condition":raw_started["condition"],"source_started_sha256":file_sha(args.training.parent/"started.json"),
            "plan_sha256":FORMAL_PLAN,"window":read_window(args.training,plan),
            "calibrations":{str(n):read_calibration(args.training,plan,n) for n in plan["check_at"]
                            if (args.training/f"calibration-{n:06d}.json").is_file()}}
    outer=args.training.parent/"complete.json"
    parent_complete=False
    if outer.is_file():
        terminal=json.loads(outer.read_bytes())
        parent_complete=(terminal["condition"]==answer["condition"] and terminal["status"]=="COMPLETE" and
                         terminal["actual_updates"]==300 and terminal["window"]==answer["window"] and
                         terminal["calibration"]==answer["calibrations"] and
                         terminal["training_sha256"]==file_sha(args.training/"complete.json"))
        require(parent_complete,"inconsistent physical terminal")
    answer["settled_diagnostic"]=parent_complete
    with args.out.open("x",encoding="utf8") as f:
        json.dump(answer,f,sort_keys=True,allow_nan=False)
    print(answer["window"]["verdict"],"settled",parent_complete,file_sha(args.out))


if __name__=="__main__":
    main()
