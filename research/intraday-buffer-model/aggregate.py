"""Combine the original case-level results and their non-overlapping supplemental census."""
import argparse
from collections import Counter
import json
from pathlib import Path

from grade import counts, paired, summarize
from panel import ARMS, LETTERS
from run import file_sha, write_json


def case_summary(rows, cases):
    by_arm = {}
    by_case = {(r["case_id"], r["arm"]): r for r in rows}
    if len(by_case) != len(rows):
        raise ValueError("duplicate independent case/arm result")
    for arm in ARMS:
        group = [r for r in rows if r["arm"] == arm]
        by_arm[arm] = {
            "registered": len(cases), "observed": len(group),
            "missing_cases": sorted(cases - {r["case_id"] for r in group}),
            "all": counts(group), "answerable": counts([r for r in group if r["answerable"]]),
            "unknown": counts([r for r in group if not r["answerable"]]),
            "emitted": dict(Counter(r["global_text"] for r in group)),
            "gold_positions":dict(Counter(LETTERS[r["gold_index"]] for r in group)),
            "families": {family:counts([r for r in group if r["family"] == family]) for family in sorted({r["family"] for r in group})}}
    comparisons = {}
    for arm in ("recent", "lexical", "full"):
        pairs = [(r,by_case[r["case_id"],arm]) for r in rows if r["arm"] == "buffer" and (r["case_id"],arm) in by_case]
        comparisons[arm] = {"emitted":paired(rows, arm, "global_index"), "candidate":paired(rows, arm, "strict_index"),
                            "changed_emitted":sum(r["global_text"] != a["global_text"] for r,a in pairs),
                            "identical_whole_vocab":sum(r["raw_sha256"] == a["raw_sha256"] for r,a in pairs)}
    return {"arms":by_arm, "buffer_comparisons":comparisons}


def combine(args):
    dirs = [("controls", args.controls), ("study", args.primary), ("census",args.additional)]
    groups = {mode:summarize(path,mode,args.model,args.input if mode != "controls" else None,
                             args.input_sha256 if mode != "controls" else None) for mode,path in dirs}
    source = [json.loads(s) for s in args.input.read_text(encoding="utf8").splitlines()]
    universe = {r["case_id"] for r in source if r["split"] == "holdout"}
    primary_cases = set(groups["census"]["selection"]["primary_cases"])
    extra_cases = set(groups["census"]["selection"]["additional_cases"])
    if primary_cases & extra_cases or primary_cases | extra_cases != universe:
        raise ValueError("held-out cases do not partition correctly")
    primary = groups["study"]["outcomes"]
    extra = groups["census"]["outcomes"]
    if {r["case_id"] for r in primary} - primary_cases or {r["case_id"] for r in extra} - extra_cases:
        raise ValueError("cross-panel results")
    result = {"input_sha256":args.input_sha256, "controls":groups["controls"],
              "registered_primary":case_summary(primary, primary_cases),
              "whole_holdout":case_summary(primary+extra, universe),
              "raw_trace_sha256":{mode:file_sha(path/"rows.jsonl") for mode,path in dirs},
              "elapsed": {mode:{"terminal":groups[mode]["terminal"], "load_seconds":groups[mode]["model_load_seconds"],
                                "raw_words":groups[mode]["raw_words"],"new_generations":groups[mode]["physical_generations"],
                                "original_rows_reused":groups[mode]["original_rows_reused"]} for mode,path in dirs},
              "primary_repeat":groups["study"]["repeat"], "registered_cases":len(universe)}
    if groups["study"]["original_rows_reused"]:
        if args.previous is None:
            raise ValueError("the source directory is required to verify reused physical rows")
        result["previous_rows"] = read_prior(args.primary, args.previous)
    else:
        if args.previous is not None:
            raise ValueError("a previous run was supplied for a fresh complete primary")
        result["previous_rows"] = {"count":0}
    control_by_key = {(r["case_id"],r["arm"]):r for r in groups["controls"]["outcomes"]}
    movements = []
    for case in sorted({key[0] for key in control_by_key}):
        red, blue = (control_by_key[case, colour] for colour in ("red", "blue"))
        red_idx, blue_idx = red["gold_index"], blue["gold_index"]
        before, after = (r["candidate_logits"][blue_idx]-r["candidate_logits"][red_idx] for r in (red,blue))
        movements.append({"case_id":case,"blue_minus_red_before":before,"blue_minus_red_after":after,"change":after-before})
    result["control_colour_margins_descriptive"] = movements
    held = {r["case_id"]:r for r in source if r["split"] == "holdout"}
    if any(r["options"][r["gold_index"]] != r["perceived_answer"] for r in held.values()):
        raise ValueError("held-out gold differs from the perceived answer")
    conflict = {k:r for k,r in held.items() if r["world_answer"] != r["perceived_answer"]}
    result["perception_descriptive"] = {"registered":len(conflict), "world_answer_offered":sum(r["world_answer"] in r["options"] for r in conflict.values()), "arms":{}}
    for arm in ARMS:
        observed = [r for r in primary+extra if r["arm"] == arm and r["case_id"] in conflict]
        offered = [(r,conflict[r["case_id"]]["options"].index(conflict[r["case_id"]]["world_answer"]))
                   for r in observed if conflict[r["case_id"]]["world_answer"] in conflict[r["case_id"]]["options"]]
        result["perception_descriptive"]["arms"][arm] = {"observed_conflicts":len(observed),
            "observed_world_offered":len(offered),
            "perceived_emitted":sum(r["global_index"] == r["gold_index"] for r in observed),
            "world_emitted_when_offered":sum(r["global_index"] == w for r,w in offered),
            "perceived_strict":sum(r["strict_index"] == r["gold_index"] for r in observed),
            "world_strict_when_offered":sum(r["strict_index"] == w for r,w in offered)}
    return result


def read_prior(current, prior):
    recorded = json.loads((current/"plan.json").read_text(encoding="utf8"))["reused"]
    files = {"rows_sha256":"rows.jsonl", "plan_sha256":"plan.json", "loaded_sha256":"loaded.json", "failure_sha256":"failure.json"}
    if any(recorded[k] != file_sha(prior/v) for k,v in files.items()):
        raise ValueError("source of recovered rows differs")
    old = [json.loads(s) for s in (prior/"rows.jsonl").read_text(encoding="utf8").splitlines()]
    new = [json.loads(s) for s in (current/"rows.jsonl").read_text(encoding="utf8").splitlines()][:len(old)]
    for i, (a,b) in enumerate(zip(old,new,strict=True)):
        if a != {k:v for k,v in b.items() if k not in ("index","reuse_trace_sha256")}:
            raise ValueError("recovery changed an observation")
        if not (prior/a["row_path"]).read_bytes() == (current/b["row_path"]).read_bytes() or b["index"] != i:
            raise ValueError("recovery changed physical file bytes")
    return {"count":len(old),"raw_trace_sha256":recorded["rows_sha256"]}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for option in ("model","input","controls","primary","additional","out"):
        p.add_argument("--"+option,required=True,type=Path)
    p.add_argument("--previous",type=Path)
    p.add_argument("--input-sha256",required=True)
    args=p.parse_args()
    write_json(args.out,combine(args))
