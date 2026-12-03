"""Independent, CPU-only tally from the original externally signed paired rows."""
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import struct

from fixed_o300_records import REGISTRATIONS, require, sha, verified
from receiver_order_data import CONDITIONS, ORDERS, WIRES, stem_order, utf8_sha

LETTERS = [236776, 236799]


def sign(vals):
    require(len(vals) == 2 and all(math.isfinite(v) and struct.unpack("<f",struct.pack("<f",v))[0] == v
            and struct.unpack("<I",struct.pack("<f",v))[0] & 65535 == 0 for v in vals), "invalid BF16 choices")
    return 0 if vals[0] > vals[1] else 1 if vals[1] > vals[0] else None


def pair_state(predictions, truth):
    parts = [predictions[c, m] for c in CONDITIONS for m in (0, 1)]
    if None in parts:
        return "tie"
    good = [predictions[c,m] == truth[m] for c in CONDITIONS for m in (0, 1)]
    if good == [True,True,False,False]:
        return "strict"
    if good == [False,False,True,True]:
        return "reverse"
    return "mixed"


def tally(cases):
    cond = {c: Counter() for c in CONDITIONS}
    group = Counter(dict.fromkeys(("original_strict","follows_content","keeps_old_letters","mixed","any_tie",
                                   "original_nonstrict","nonstrict_to_strict"), 0))
    for inp, facts in cases:
        baseline = inp["orders"]["original"]["expected_letters"]
        reversed_truth = inp["orders"]["reversed"]["expected_letters"]
        old = {(c,m):sign(facts["original",c,m]["candidate"]) for c in CONDITIONS for m in (0,1)}
        new = {(c,m):sign(facts["reversed",c,m]["candidate"]) for c in CONDITIONS for m in (0,1)}
        before, after = pair_state(old,baseline), pair_state(new,reversed_truth)
        if before == "strict":
            group["original_strict"] += 1
            group[{"strict":"follows_content","reverse":"keeps_old_letters","mixed":"mixed","tie":"any_tie"}[after]] += 1
        else:
            group["original_nonstrict"] += 1
            group["nonstrict_to_strict"] += int(after == "strict")
        for c in CONDITIONS:
            for m in (0,1):
                x,y = old[c,m],new[c,m]
                cond[c]["members"] += 1
                cond[c]["any_tie" if x is None or y is None else
                        "keeps_old_letter" if x == y else "follows_same_chosen_content"] += 1
                if x == baseline[m]:
                    cond[c]["original_correct"] += 1
                    cond[c]["original_correct_and_reversed_correct"] += int(y == reversed_truth[m])
    require(sum(group[k] for k in ("follows_content","keeps_old_letters","mixed","any_tie")) == group["original_strict"],
            "incomplete original strict partition")
    return {"pairs":len(cases), "paired":dict(group), "members":{c:dict(v) for c,v in cond.items()}}


def read_lines(root, name, expected):
    path = root / name
    require(sha(path) == expected, "changed returned " + name)
    return [json.loads(line) for line in path.read_bytes().splitlines()]


def validated_input(inp):
    o, r = (inp["orders"][k] for k in ORDERS)
    targets = inp["original_truth"]
    require(len(inp["events"]) == len(set(inp["events"])) == 2 and sorted(targets) == [0,1],
            "invalid enrolled members")
    for name, v, ix in (("original",o,[0,1]),("reversed",r,[1,0])):
        options = v["options"]
        require([x["letter"] for x in options] == ["A","B"] and [x["token"] for x in options] == LETTERS
                and [x["original_content_index"] for x in options] == ix
                and all(utf8_sha(x["text"]) == x["text_sha256"] for x in options)
                and v["expected_letters"] == [ix.index(t) for t in targets], "wrong letter/content correspondence")
        ids = v["ids"]
        digest = hashlib.sha256(struct.pack(f"<{len(ids)}q",*ids)).hexdigest()
        require(digest == v["input_ids_sha256"] and len(ids)-1 == v["last_position"] and ids[-1] == v["last_token"]
                and hashlib.sha256(struct.pack(f"<{len(ids)}I",*ids)).hexdigest() == v["lexical_sha256"],
                "incorrect physical question identity")
    original = [a["text"] for a in o["options"]]
    require(utf8_sha(inp["stem"]) == inp["stem_sha256"] and stem_order(inp["stem"],original) == inp["stem_option_order"],
            "wrong stem order group")
    require(original[0] != original[1] and [a["text"] for a in r["options"]] == original[::-1]
            and inp["gold_text"] == [original[t] for t in targets] and o["ids"] != r["ids"]
            and o["boundary"] == r["boundary"], "inconsistent paired content or unchanged model input")


def score(receipt, digest):
    doc = verified(Path(receipt), digest)
    require(doc["format"] == "galatea.fixed-o300.receiver-order.v1" and doc["status"] == "COMPLETE"
            and doc["actual_updates"] == doc["native_teacher_calls"] == 0
            and doc["actual_forwards"] == 24 * len(doc["selected"])
            and doc["adapter_before"] == doc["adapter_after"], "unsettled or wrong action")
    reg = REGISTRATIONS["fixture" if doc["cpu_fixture"] else "physical"]
    require(doc["plan_sha256"] == reg["plan"] and doc["index_sha256"] == reg["index"]
            and doc["original_o_sha256"] == reg["O"][0] and doc["original_s_sha256"] == reg["S"][0]
            and (doc["cpu_fixture"] or doc["checkpoint_sha256"] == "7c62284724362a2482f07f81ce903d0cd6cfc52939035c0249ffbc3b414e04b3"),
            "weight, plan, or source mismatch")
    board = doc["actual_device"]
    require((doc["cpu_fixture"] and board == {"device":"cpu"}) or (not doc["cpu_fixture"] and board["device"] == "gb10"
            and board["sm"] == [12,1] and board["uuid"]), "wrong physical device scope")
    root = Path(receipt).parent
    prompts = read_lines(root,"inputs.jsonl",doc["inputs_sha256"])
    rows = read_lines(root,"rows.jsonl",doc["rows_sha256"])
    require([q["pair"] for q in prompts] == doc["selected"] and len(set(doc["selected"])) == len(prompts)
            and len(rows) == doc["actual_forwards"] and len(prompts) == reg["count"], "wrong source denominator")
    comparison_ids = hashlib.sha256(json.dumps(doc["selected"],separators=(",",":")).encode("utf-8")).hexdigest()
    expected_ids = ("a947cb21b361ff9794c140f0a5d9387700a81bef3bc446ac1e4c1e883b7d48d0" if doc["cpu_fixture"]
                    else "3b17e27640ec221e2bae19e88959e3d695f074290431447af43b4624b788f0c9")
    require(comparison_ids == expected_ids, "different registered calibration IDs or order")
    inputs = {q["pair"]:q for q in prompts}
    for inp in prompts:
        validated_input(inp)
    groups = {wire:{p:{} for p in inputs} for wire in WIRES}
    for row in rows:
        key,w,c,m,order = (row[k] for k in ("pair","wire","condition","member","order"))
        require(key in inputs and w in WIRES and c in CONDITIONS and type(m) is int and m in (0,1)
                and order in ORDERS, "unknown row")
        inp = inputs[key]
        v = inp["orders"][order]
        j = m if c == "matched" else 1-m
        src, physical = row["source"], row["physical"]
        require(row["call_id"] == "/".join((doc["run"],key,w,c,str(m),order)) and row["target_event"] == inp["events"][m]
                and row["expected_letter"] == v["expected_letters"][m] and row["target_text_sha256"] == utf8_sha(inp["gold_text"][m])
                and row["input_ids_sha256"] == v["input_ids_sha256"] and LETTERS == row["candidate_ids"]
                and row["checkpoint_sha256"] == doc["checkpoint_sha256"] and row["historical_question_uid"] == inp["historical_question_uid"]
                and src == inp["registered_sources"][w][j] and src["member"] == j and src["wire_sha256"] == physical["wire_sha256"]
                and physical["condition"] == c and physical["stock"] is False
                and physical["sites"] == [6,12,18,24,30] and physical["observed_maps"] == [[i,src["wire_sha256"]] for i in physical["sites"]]
                and physical["read_position"] == v["last_position"] and physical["first_affected"] == v["boundary"]
                and row["logits_dtype"] == "torch.bfloat16" and row["vocab_size"] == 262144 and len(row["logits_sha256"]) == 64,
                "different actual use, source member, target, or word position")
        require(src["uid"] and (src["pair"] != key) == (w == "S")
                and (w == "S" or src["event"] == inp["events"][j]), "wrong event source")
        ident = (order,c,m)
        require(ident not in groups[w][key], "duplicate member call")
        groups[w][key][ident] = row
    output = {}
    for w in WIRES:
        cases = []
        for key,inp in inputs.items():
            facts = groups[w][key]
            require(len(facts)==8, "missing receiver call")
            for c in CONDITIONS:
                for m in (0,1):
                    require(facts["original",c,m]["source"] == facts["reversed",c,m]["source"]
                            and facts["original",c,m]["source"] == facts["original",
                                    "swapped" if c=="matched" else "matched",1-m]["source"],
                            "slot, teacher or source content changed")
            cases.append((inp,facts))
        no_text = [v for v in cases if v[0]["stem_option_order"] == "none"]
        spatial = [v for v in cases if v[0]["kind"] == "spatial"]
        if not doc["cpu_fixture"]:
            require(len(no_text)==60 and len(spatial)==12 and {v[0]["pair"] for v in no_text}.isdisjoint(
                    v[0]["pair"] for v in spatial), "registered reporting groups changed")
        output[w] = {"all":tally(cases),"stem_no_options":tally(no_text),"spatial":tally(spatial)}
    return {"format":"galatea.fixed-o300.receiver-order-score.v1","receipt_sha256":digest,
            "run":doc["run"],"actual_forwards":len(rows),"by_wire":output}
