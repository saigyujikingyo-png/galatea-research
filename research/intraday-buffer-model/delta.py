"""Forward only the changed buffer prompts of a version-matched holdout."""
import argparse
import json
import os
from pathlib import Path
from types import SimpleNamespace

from panel import ARMS, case_row
from run import file_sha, run, write_json


IDENTITY = ("case_id", "split", "family", "day_id", "scenario", "query", "options",
            "gold_index", "answerable", "world_answer", "perceived_answer")


def load_export(path, expected):
    if file_sha(path) != expected:
        raise ValueError(f"export identity differs: {path.name}")
    rows = [json.loads(s) for s in path.read_text(encoding="utf8").splitlines()]
    keyed = {r["case_id"]:r for r in rows}
    if len(keyed) != len(rows):
        raise ValueError("duplicate case ID")
    return keyed


def member(case, arm):
    p = case["arms"][arm]
    r = case_row(case["case_id"], arm, case["query"], case["options"], p["context"],
                 case["gold_index"], case["family"], case["answerable"])
    if r["prompt"] != p["prompt"]:
        raise ValueError("prompt differs from source context, question or options")
    return r


def compare(base, target):
    if set(base) != set(target):
        raise ValueError("different case populations")
    new = []
    same = {arm:0 for arm in ARMS}
    for key in sorted(base):
        a, b = base[key], target[key]
        if any(a[k] != b[k] for k in IDENTITY):
            raise ValueError("question, labels or case identity differ")
        if a["split"] != "holdout":
            continue
        if set(a["arms"]) != set(ARMS) or set(b["arms"]) != set(ARMS):
            raise ValueError("unexpected arm set")
        for arm in ARMS:
            old_row, new_row = member(a, arm), member(b, arm)
            if old_row["prompt"].encode("utf8") == new_row["prompt"].encode("utf8"):
                same[arm] += 1
            elif arm == "buffer":
                new.append(new_row)
            else:
                raise ValueError(f"out-of-scope change in {arm}")
    return new,same


def registration(args):
    old = load_export(args.base,args.base_sha256)
    target = load_export(args.input,args.input_sha256)
    changed, same = compare(old,target)
    count = sum(r["split"] == "holdout" for r in target.values())
    if count != 228 or len(changed) != args.expected_changed or same["buffer"]+len(changed) != count:
        raise ValueError("holdout or changed count differs from prior registration")
    return changed, {"base_sha256":args.base_sha256, "current_sha256":args.input_sha256, "holdout":count,
                     "unchanged_by_arm":same, "changed_buffer":len(changed)}


def capture(args):
    model_args=SimpleNamespace(mode="changed-buffer",input_sha256=args.input_sha256,out=args.out,
                               threads=8, model=args.model, reuse=None)
    return run(model_args, build_panel=lambda _:registration(args), additional_sources=("delta.py",))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model",type=Path,required=True)
    p.add_argument("--base",type=Path,required=True)
    p.add_argument("--base-sha256",required=True)
    p.add_argument("--input",type=Path,required=True)
    p.add_argument("--input-sha256",required=True)
    p.add_argument("--expected-changed",type=int,required=True)
    p.add_argument("--out",type=Path,required=True)
    args=p.parse_args()
    for name in ("HF_HUB_OFFLINE","TRANSFORMERS_OFFLINE"):
        os.environ[name]="1"
    raise SystemExit(capture(args))
