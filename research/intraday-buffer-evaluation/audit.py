"""Independently read back the frozen ledger, original bytes, budgets and scoring."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import re
import sys

cli = argparse.ArgumentParser()
for field in ("freeze", "run", "out", "tokenizer"):
    cli.add_argument("--" + field, required=True, type=Path)
cli.add_argument("--python-path")
args = cli.parse_args()
if args.python_path:
    sys.path.insert(0, args.python_path)
from tokenizers import Tokenizer

def hashed(data):
    return sha256(data).hexdigest()

def read(path):
    return json.loads(path.read_text(encoding="utf8"))

def lines(path):
    return [json.loads(line) for line in path.read_text(encoding="utf8").splitlines()]

freeze, receipt = read(args.freeze / "freeze.json"), read(args.run / "complete.json")
for folder, bindings in [(args.freeze, freeze["files"]), (args.run, receipt["files"])]:
    for name, expected in bindings.items():
        assert hashed((folder / name).read_bytes()) == expected, name
assert hashed(args.tokenizer.read_bytes()) == freeze["tokenizer_sha256"]
assert hashed((args.freeze / "freeze.json").read_bytes()) == receipt["freeze_sha256"]
tok = Tokenizer.from_file(str(args.tokenizer))
worlds = {w["day_id"]: w for w in lines(args.freeze / "worlds.jsonl")}
questions = {q["id"]: q for q in lines(args.freeze / "questions.jsonl")}
rows = lines(args.run / "model-inputs.jsonl")
assert set(questions) == {row["case_id"] for row in rows} and len(questions) == len(rows)
totals, costs, exposed, group_scores = Counter(), Counter(), Counter(), {}
for row in rows:
    q, world = questions[row["case_id"]], worlds[row["day_id"]]
    assert [row[k] for k in ("split","family","scenario","query","options","perceived_answer","world_answer")] == [
        q[k] for k in ("split","family","scenario","query","options","gold","world")]
    records = dict(world["records"])
    sources = {event["source"]["ref"]["id"]: event for event in world["sources"]}
    for policy, arm in row["arms"].items():
        for stage, prompt, limit, declared in [
            ("first", arm["first_prompt"], 240, arm["select_tokens"]),
            ("final", arm["prompt"], 300, arm["answer_tokens"]),
        ]:
            n = len(tok.encode(prompt, add_special_tokens=False).ids)
            assert n == declared and (policy == "full" or n <= limit)
            costs[stage] += 1
        for line in arm["context"].splitlines():
            match = re.fullmatch(r"\[(ORIGINAL|NOTE) (e\d+)@(\d+) reports (p\d+(?:,p\d+)*)\] (.+)", line)
            kind, ref, revision, locators, text = match.groups()
            event = sources[ref]
            assert event["source"]["ref"]["revision"] == int(revision)
            assert event["withdrawnAt"] is None or q["asOfMs"] < event["withdrawnAt"]
            assert event["source"]["publishedAtMs"] <= q["asOfMs"]
            assert not(q["fault"] == "withdraw" and ref in q["targetRefs"])
            for loc in locators.split(","):
                number = int(loc[1:])
                physical = next(r for r in event["physical"] if r["historyIndex"] == number)
                actual = records[number]
                assert physical["contentSha256"] == hashed(actual["text"].encode())
                for field in ("bodyId","journalId","session","sequence","receivedAtMs","observedAtMs"):
                    assert physical[field] == actual["locator"][field]
                if kind == "ORIGINAL":
                    assert actual["text"] == text
                    assert not(q["fault"] == "digest" and ref in q["targetRefs"])
            exposed[kind] += 1
        if row["split"] == "holdout":
            answer = arm["decision"]["answer"]
            abstained = answer == "Insufficient evidence"
            c = group_scores.setdefault(policy, Counter())
            c["n"] += 1
            c["issued"] += not abstained
            c["wrong"] += (not abstained and answer != q["gold"])
            c["excess_abstentions"] += (abstained and row["answerable"])
        totals[policy] += 1
score = read(args.run / "scores.json")["split"]["holdout"]
for name, counts in group_scores.items():
    assert counts["n"] == score[name]["n"] and counts["issued"] == score[name]["covered"]
    assert counts["wrong"] == score[name]["wrong_assertions"] and counts["excess_abstentions"] == score[name]["excess_abstentions"]
evidence = dict(question_count=len(rows), arm_counts=totals, verified_plain_prompt_tokens=costs,
                verified_final_blocks=exposed, independently_counted_holdout=group_scores,
                run_complete_sha256=hashed((args.run / "complete.json").read_bytes()))
with args.out.open("x", encoding="utf8", newline="\n") as stream:
    json.dump(evidence,stream,indent=2)
    stream.write("\n")
print(json.dumps(evidence))
