"""Verify the physical rows and reconcile every held-out arm across two exports."""
import argparse
import hashlib
import json
from pathlib import Path
import zlib

import numpy as np
from transformers import AutoTokenizer

from aggregate import case_summary
from delta import load_export, member, registration
from grade import counts, read_json, verified_rows
from panel import ARMS, census_panel, study_panel
from run import CONFIGS, WEIGHTS, file_sha, write_json


MODE_FIELDS = ("revision", "model_class", "parameters", "identity", "torch", "transformers", "tokenizers",
               "cuda_build", "torch_capability", "threads", "interop_threads", "generation",
               "generation_mode", "use_model_defaults")


def load_group(folder, rows, source_sha, mode, selection, tokenizer, reference):
    plan = read_json(folder/"plan.json")
    loaded = read_json(folder/"loaded.json")
    if (plan["mode"], plan["input_sha256"], plan["panel"], plan["selection"]) != (
        mode, source_sha, rows, json.loads(json.dumps(selection))
    ):
        raise ValueError("signed input or registered panel differs")
    if any(loaded[k] != reference[k] for k in MODE_FIELDS):
        raise ValueError("model, environment or generation configuration differs")
    actual, terminal = verified_rows(folder, rows, loaded, tokenizer)
    if terminal["status"] != "COMPLETE":
        raise ValueError("incomplete physical group")
    return {(r["case_id"],r["arm"]):(r,folder) for r in actual if "repeat_of" not in r}, terminal


def raw_metrics(old, new):
    left, src = old
    right, dst = new
    def array(record, directory):
        data = zlib.decompress((directory/record["row_path"]).read_bytes())
        if hashlib.sha256(data).hexdigest() != record["raw_sha256"]:
            raise ValueError("raw word digest mismatch")
        return np.frombuffer(data,dtype="<f4")
    a,b = array(left,src),array(right,dst)
    if a.size != 151936 or b.size != a.size:
        raise ValueError("raw dimension mismatch")
    different = int(np.count_nonzero(a.view("<u4") != b.view("<u4")))
    return different,float(np.abs(a-b).max())


def row_ref(pair, origin):
    row, _ = pair
    return {"origin":origin,"file":row["row_path"],"sha256":row["raw_sha256"],
            "compressed_sha256":row["compressed_sha256"],"prompt_utf8_sha256":hashlib.sha256(row["prompt"].encode("utf8")).hexdigest(),
            "emitted_token":row["global_id"],"emitted_text":row["global_text"],"strict_index":row["strict_index"],
            "global_index":row["global_index"],"candidate_logits":row["candidate_logits"],"active_tokens":row["active_tokens"],
            "physical_width":row["physical_width"]}


def gain_loss(old, new, key):
    pairs=[(a[key] == a["gold_index"], b[key] == b["gold_index"]) for a,b in zip(old,new,strict=True)]
    return {"both_correct":pairs.count((True,True)), "new_only":pairs.count((False,True)),
            "old_only":pairs.count((True,False)), "both_wrong":pairs.count((False,False))}


def grade(args):
    old_src = load_export(args.base,args.base_sha256)
    new_src = load_export(args.input,args.input_sha256)
    changed, selection = registration(args)
    token = AutoTokenizer.from_pretrained(args.model,local_files_only=True,trust_remote_code=False)
    ref = read_json(args.primary/"loaded.json")
    if ref["identity"] != CONFIGS | WEIGHTS or ref["generation_mode"] != "greedy_search" or ref["cuda_build"] is not None:
        raise ValueError("unexpected original model")
    for name in ("tokenizer.json","tokenizer_config.json","config.json","merges.txt","vocab.json"):
        if file_sha(args.model/name) != CONFIGS[name]:
            raise ValueError("tokenizer file differs")
    original = {}
    provenance = {}
    for label, folder, builder in (("study",args.primary,study_panel), ("census",args.additional,census_panel)):
        expected, sample = builder(list(old_src.values()))
        group, _ = load_group(folder,expected,args.base_sha256,label,sample,token,ref)
        if original.keys() & group.keys():
            raise ValueError("duplicate original case/arm")
        original.update(group)
        provenance.update(dict.fromkeys(group,label))
    measured, terminal = load_group(args.delta,changed,args.input_sha256,"changed-buffer",selection,token,ref)
    held = {k for k,r in new_src.items() if r["split"] == "holdout"}
    keys = {(k,arm) for k in held for arm in ARMS}
    if set(original) != keys or set(measured) != {(r["case_id"],r["arm"]) for r in changed}:
        raise ValueError("incomplete held-out coverage")
    ledger, after, buffer_before, buffer_after = [], [], [], []
    for key in sorted(keys):
        case,arm = key
        previous = original[key]
        current = measured.get(key,previous)
        old, new = previous[0],current[0]
        wanted = member(new_src[case],arm)
        if any(new[k] != v for k,v in wanted.items()):
            raise ValueError("candidate prompt or gold differs from physical observation")
        is_new = key in measured
        if (old["prompt"].encode("utf8") != new["prompt"].encode("utf8")) != is_new:
            raise ValueError("unnecessary or missing forward")
        changes, maximum = raw_metrics(previous,current) if is_new else (0,0.0)
        if is_new and (old["labels"] != new["labels"] or old["physical_width"] != 336 or new["physical_width"] != 336):
            raise ValueError("changed arm budget or candidate-token identity differs")
        after.append(new)
        if arm == "buffer":
            buffer_before.append(old); buffer_after.append(new)
        ledger.append({"case_id":case,"arm":arm,"answerable":new["answerable"],"gold_index":new["gold_index"],
                       "family":new["family"],"source":"new" if is_new else "reused",
                       "before":row_ref(previous,provenance[key]),"after":row_ref(current,"delta" if is_new else provenance[key]),
                       "changed_f32_words":changes,"max_abs_logit_difference":maximum})
    selected = [r for r in ledger if r["source"] == "new"]
    primary_cases = {k for k,arm in provenance if provenance[k,arm] == "study"}
    delta_pairs = {key:gain_loss(buffer_before,buffer_after,key) for key in ("global_index","strict_index")}
    result={"source_sha256":args.input_sha256,"base_source_sha256":args.base_sha256,"selection":selection,
            "delta_terminal":terminal,"original_row_trace_sha256":{"study":file_sha(args.primary/"rows.jsonl"),"census":file_sha(args.additional/"rows.jsonl")},
            "delta_row_trace_sha256":file_sha(args.delta/"rows.jsonl"),"case_arm_n":len(ledger),"new_native_rows":len(selected),
            "reused_rows":len(ledger)-len(selected),"new_raw_f32_words":len(selected)*151936,
            "changed_rows_with_identical_logits":sum(r["changed_f32_words"]==0 for r in selected),
            "changed_raw_f32_words":sum(r["changed_f32_words"] for r in selected),
            "emitted_tokens_changed":sum(r["before"]["emitted_token"] != r["after"]["emitted_token"] for r in selected),
            "candidate_outcomes_changed":sum(r["before"]["strict_index"] != r["after"]["strict_index"] for r in selected),
            "old_buffer_before":counts(buffer_before),"new_buffer_after":counts(buffer_after),"buffer_transition":delta_pairs,
            "whole_holdout":case_summary(after,held),"primary":case_summary([r for r in after if r["case_id"] in primary_cases],primary_cases)}
    args.out.mkdir(exist_ok=False)
    with (args.out/"row-comparisons.jsonl").open("x",encoding="utf8",newline="\n") as stream:
        for entry in ledger:
            stream.write(json.dumps(entry,ensure_ascii=False,allow_nan=False)+"\n")
    result["ledger_sha256"]=file_sha(args.out/"row-comparisons.jsonl")
    write_json(args.out/"summary.json",result)
    return result


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("base","input","model","primary","additional","delta","out"):
        p.add_argument("--"+name,required=True,type=Path)
    for name in ("base-sha256","input-sha256"):
        p.add_argument("--"+name,required=True)
    p.add_argument("--expected-changed",required=True,type=int)
    grade(p.parse_args())
