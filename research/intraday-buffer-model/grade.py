"""Reconstruct the panel, tokenized inputs and scores from complete native vocabulary rows."""
import argparse
import hashlib
import json
from pathlib import Path
from statistics import median
import zlib

import numpy as np

from panel import ARMS, PHYSICAL_WIDTH, PLAIN_LIMIT, census_panel, controls, study_panel
from run import CONFIGS, REVISION, WEIGHTS, file_sha, prepare, write_json


def read_json(path):
    return json.loads(path.read_text(encoding="utf8"))


def verified_rows(folder, panel, loaded, tokenizer):
    rows = [json.loads(line) for line in (folder / "rows.jsonl").read_text(encoding="utf8").splitlines()]
    terminal = read_json(folder / "terminal.json")
    if terminal["completed"] != len(rows) or terminal["expected"] != len(panel) or len(rows) > len(panel):
        raise ValueError("terminal and physical row counts differ")
    indices = [row.get("index", i) for i, row in enumerate(rows)]
    if indices != sorted(set(indices)) or any(i < 0 or i >= len(panel) for i in indices):
        raise ValueError("invalid physical row indices")
    failures = terminal.get("failures", [])
    failed_ids = [f["index"] for f in failures]
    if len(failed_ids) != len(set(failed_ids)) or set(indices) & set(failed_ids):
        raise ValueError("duplicate or overlapping failure")
    for f in failures:
        i = f["index"]
        if f != read_json(folder / f"failure-{i:03d}.json") or f["case_id"] != panel[i]["case_id"] or f["arm"] != panel[i]["arm"]:
            raise ValueError("failure identity mismatch")
    attempted = sorted(indices + failed_ids)
    if attempted != list(range(len(attempted))) or terminal.get("time_limit_unstarted",0) != len(panel)-len(attempted):
        raise ValueError("unaccounted panel position")
    if (len(rows) == len(panel) and terminal["status"] != "COMPLETE") or (len(rows) < len(panel) and terminal["status"] != "PARTIAL"):
        raise ValueError("terminal status inconsistent with panel")
    for i, row in zip(indices, rows):
        wanted = panel[i]
        if any(row[k] != v for k, v in wanted.items()) or row.get("repeat_of") != wanted.get("repeat_of"):
            raise ValueError(f"row {i} is not the selected prompt")
        plain, rendered, ids, labels = prepare(tokenizer, wanted["prompt"], wanted["arm"] == "full")
        expanded = wanted["arm"] == "full" and (len(plain) > PLAIN_LIMIT or len(ids) > PHYSICAL_WIDTH)
        width = len(ids) if expanded else PHYSICAL_WIDTH
        padded = [loaded["generation"]["pad_token_id"]] * (width - len(ids)) + ids
        if (row["input_ids"], row["attention_start"], row["rendered"], row["plain_tokens"], row["active_tokens"],
            row["labels"], row["physical_width"]) != (padded, width-len(ids), rendered, len(plain), len(ids), labels, width):
            raise ValueError(f"tokenized input or option identity mismatch at {i}")
        if row["row_path"] != f"row-{i:03d}.f32.zlib":
            raise ValueError("unbound row location")
        blob = (folder / row["row_path"]).read_bytes()
        raw = zlib.decompress(blob)
        if (hashlib.sha256(blob).hexdigest(), hashlib.sha256(raw).hexdigest()) != (row["compressed_sha256"], row["raw_sha256"]):
            raise ValueError("vocabulary file digest mismatch")
        arr = np.frombuffer(raw, dtype="<f4")
        if len(arr) != 151936 or len(arr) != row["vocab_size"] or not np.isfinite(arr).all():
            raise ValueError("unexpected vocabulary row")
        first = int(arr.argmax())
        matches = np.flatnonzero(arr[labels] == arr[labels].max())
        strict = int(matches[0]) if len(matches) == 1 else None
        global_index = labels.index(first) if first in labels else None
        if (row["global_id"], row["global_index"], row["global_top_count"], row["strict_index"], row["candidate_logits"], row["global_text"]) != (
            first, global_index, int((arr == arr[first]).sum()), strict, arr[labels].tolist(), tokenizer.decode([first], skip_special_tokens=False)
        ):
            raise ValueError("returned token or candidate scores differ from verified row")
    return rows, terminal


def counts(rows):
    def lengths(key):
        values = [r[key] for r in rows]
        return [min(values), median(values), max(values)] if values else []

    return {"n": len(rows), "emitted_correct": sum(r["global_index"] == r["gold_index"] for r in rows),
            "strict_correct": sum(r["strict_index"] == r["gold_index"] for r in rows),
            "emitted_outside_options": sum(r["global_index"] is None for r in rows),
            "candidate_top_ties": sum(r["strict_index"] is None for r in rows),
            "plain_tokens_min_median_max": lengths("plain_tokens"), "real_tokens_min_median_max": lengths("active_tokens"),
            "physical_tokens_min_median_max": lengths("physical_width"), "total_active_tokens":sum(r["active_tokens"] for r in rows),
            "total_physical_tokens":sum(r["physical_width"] for r in rows), "total_forward_seconds":sum(r["forward_seconds"] for r in rows)}


def paired(rows, competitor, score):
    by_arm = {(row["case_id"], row["arm"]): row for row in rows}
    both = []
    for r in rows:
        if r["arm"] == "buffer" and (r["case_id"], competitor) in by_arm:
            other = by_arm[r["case_id"], competitor]
            both.append((r[score] == r["gold_index"], other[score] == other["gold_index"]))
    return {"pairs": len(both), "both_correct": both.count((True, True)), "buffer_only": both.count((True, False)),
            "competitor_only": both.count((False, True)), "both_wrong": both.count((False, False))}


def summarize(folder, mode, model, input_path=None, expected_sha=None):
    from transformers import AutoTokenizer
    saved = read_json(folder / "plan.json")
    loaded = read_json(folder / "loaded.json")
    if loaded["revision"] != REVISION or loaded["identity"] != CONFIGS | WEIGHTS or loaded["cuda_build"] is not None:
        raise ValueError("wrong model identity")
    if loaded["generation_mode"] != "greedy_search" or loaded["use_model_defaults"] is not False or loaded["generation"]["use_cache"] is not False:
        raise ValueError("declared native greedy protocol was not used")
    for name in ("tokenizer.json", "tokenizer_config.json", "merges.txt", "vocab.json", "config.json"):
        if file_sha(model / name) != CONFIGS[name]:
            raise ValueError("tokenizer source mismatch")
    if saved["mode"] != mode or saved["input_sha256"] != expected_sha:
        raise ValueError("input identity mismatch")
    if mode in ("study", "census"):
        if not expected_sha or file_sha(input_path) != expected_sha:
            raise ValueError("expected signed study export")
        source = [json.loads(line) for line in input_path.read_text(encoding="utf8").splitlines()]
        panel, selection = (census_panel if mode == "census" else study_panel)(source)
    else:
        panel, selection = controls()
    if saved["panel"] != panel or saved["selection"] != json.loads(json.dumps(selection)):
        raise ValueError("selected cases or arm order differ from source")
    tokenizer = AutoTokenizer.from_pretrained(model, local_files_only=True, trust_remote_code=False)
    all_rows, terminal = verified_rows(folder, panel, loaded, tokenizer)
    reuse_rows = [r for r in all_rows if "reuse_trace_sha256" in r]
    if len(reuse_rows) != terminal.get("reused",0) or any(r["reuse_trace_sha256"] != saved.get("reused",{}).get("rows_sha256") for r in reuse_rows):
        raise ValueError("row reuse differs from source declaration")
    rows = [r for r in all_rows if "repeat_of" not in r]
    repeats = []
    for r in all_rows:
        if "repeat_of" in r:
            original, = [v for v in rows if [v["case_id"], v["arm"]] == r["repeat_of"]]
            repeats.append({"case_arm": r["repeat_of"], "input_equal": r["input_ids"] == original["input_ids"],
                            "entire_row_equal": r["raw_sha256"] == original["raw_sha256"],
                            "emitted_equal": r["global_id"] == original["global_id"]})
    summary = {"mode": mode, "source_sha256": expected_sha, "selection": selection, "terminal": terminal,
               "model_parameters": loaded["parameters"], "model_load_seconds": loaded["model_load_seconds"],
               "physical_generations": len(all_rows)-len(reuse_rows), "original_rows_reused":len(reuse_rows), "vocabulary_size": 151936,
               "raw_words": sum(r["vocab_size"] for r in all_rows), "repeat": repeats,
               "all": counts(rows), "strata": {}, "comparisons": {},
               "physical_trace_sha256": file_sha(folder / "rows.jsonl"), "outcomes": [
                   {k:r[k] for k in ("family", "case_id", "arm", "answerable", "gold_index", "global_index", "strict_index",
                                      "global_text", "candidate_logits", "plain_tokens", "active_tokens", "physical_width", "raw_sha256", "forward_seconds")}
                   for r in rows]}
    arms = ARMS if mode in ("study", "census") else ("red", "blue", "unobserved")
    for a in arms:
        group = [r for r in rows if r["arm"] == a]
        summary["strata"][a] = {"all": counts(group), "answerable": counts([r for r in group if r["answerable"]]),
                                "unknown": counts([r for r in group if not r["answerable"]])}
    if mode in ("study", "census"):
        for base in ("recent", "lexical", "full"):
            summary["comparisons"][base] = {key:paired(rows, base, key) for key in ("global_index", "strict_index")}
    else:
        for key in ("global_index", "strict_index"):
            matched = []
            for rotation in range(4):
                pair = [r for r in rows if r["case_id"] == f"tray-{rotation}" and r["arm"] in ("red", "blue")]
                if len(pair) == 2:
                    matched.append(all(r[key] == r["gold_index"] for r in pair))
            summary["comparisons"][key] = {"red_blue_pairs": len(matched), "both_correct": sum(matched)}
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("controls", "study", "census"))
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--input", type=Path)
    parser.add_argument("--input-sha256")
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    write_json(args.out, summarize(args.run, args.mode, args.model, args.input, args.input_sha256))
