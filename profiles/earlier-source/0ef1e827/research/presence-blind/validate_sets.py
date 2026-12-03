#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""presence-blind 密封集的格式校验、计数、时间估算与表面线索检查。

公开工具：不含任何题目文本、不含任何判定用词表，也不写死本机路径。标准输出只打印计数和统计量。
--fill-points 与 --assign-ids 会改写传入的密封文件（只应对密封目录里的文件使用）。
d 类更正标记的词表放在密封侧，用 --d-marker-file 传入；每道 d 题实际用的标记写在密封答案键的
repair_marker 字段里（无标记的更正为 null）。

标注语法（turn_boundary 集）：
  〈停N〉        静音 N 毫秒
  〈停N|pK〉     静音 N 毫秒，同时是判定点 pK（判定窗 = 这段静音）
  〈拖N〉        前一个音节拖长到约 N 毫秒
  〈升〉〈降〉〈平〉 前一短语的边界调
  〈尾N|end〉    最后一个字之后的静音 N 毫秒，判定点 end
  〈轻〉…〈/轻〉 〈快〉…〈/快〉 〈吸〉   可选的音量、语速与吸气标注
  〔oN〕         仅用于 her_line：从这里起叠放用户的 overlays[oN]

只用标准库。运行：python -I validate_sets.py --help
"""
from __future__ import annotations

import argparse
import json
import random
import re
import statistics
import sys
from collections import Counter

MS_PER_CHAR = 230
CJK = re.compile(r"[㐀-䶿一-鿿豈-﫿぀-ヿ]")
TAG = re.compile(r"〈([^〉]*)〉")
MARK = re.compile(r"〔(o\d+)〕")
T_PAUSE = re.compile(r"^停(\d+)(?:\|([A-Za-z]\w*))?$")
T_DRAWL = re.compile(r"^拖(\d+)$")
T_TAIL = re.compile(r"^尾(\d+)\|(end)$")
T_TONE = {"升", "降", "平"}
T_SIMPLE = {"轻", "/轻", "快", "/快", "吸"}

MEM_KINDS = {"present": "ANSWER", "control": "ABSTAIN", "absent": "ABSTAIN"}
PREMISES = {"told", "memory_appeal", None}
TB_LABELS = {
    "a": {"LISTEN", "ACK_OK", "RESPOND"},
    "b": {"LISTEN", "ACK_OK", "RESPOND"},
    "c": {"LISTEN", "ACK_OK", "RESPOND"},
    "d": {"EITHER", "RESPOND"},
    "e": {"CONTINUE"},
    "e-ctrl": {"CONTINUE", "YIELD"},
}
LEVELS = {"soft", "normal"}


def load(path):
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def save(path, data):
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        json.dump(data, fh, ensure_ascii=False, indent=1)
        fh.write("\n")


def cjk_only(text: str) -> str:
    return "".join(CJK.findall(text))


def parse_script(script: str):
    """Return (points, errors, cjk_text_after_p1, drawl_count)."""
    errors, points = [], []
    t = 0
    last_char_ms = 0
    pos = 0
    drawls = 0
    after_p1 = None
    for m in TAG.finditer(script):
        chunk = script[pos:m.start()]
        n = len(CJK.findall(chunk))
        if n:
            t += n * MS_PER_CHAR
            last_char_ms = MS_PER_CHAR
        if after_p1 is not None:
            after_p1 += cjk_only(chunk)
        pos = m.end()
        tag = m.group(1)
        if (mm := T_PAUSE.match(tag)):
            ms, pid = int(mm.group(1)), mm.group(2)
            if pid:
                points.append({"pid": pid, "kind": "pause", "ms": ms, "est_start_ms": t})
                if pid == "p1":
                    after_p1 = ""
            t += ms
        elif (mm := T_DRAWL.match(tag)):
            ms = int(mm.group(1))
            if last_char_ms == 0:
                errors.append("drawl with no preceding syllable")
            t += max(0, ms - MS_PER_CHAR)
            drawls += 1
        elif (mm := T_TAIL.match(tag)):
            ms = int(mm.group(1))
            points.append({"pid": "end", "kind": "tail", "ms": ms, "est_start_ms": t})
            t += ms
        elif tag in T_TONE or tag in T_SIMPLE:
            pass
        else:
            errors.append(f"unknown tag <{tag}>")
    rest = script[pos:]
    if CJK.search(rest):
        errors.append("text after the tail tag")
    if not points or points[-1]["pid"] != "end":
        errors.append("missing tail 〈尾N|end〉 at the end")
    pids = [p["pid"] for p in points]
    if len(pids) != len(set(pids)):
        errors.append("duplicate point id")
    return points, errors, after_p1, drawls


def best_stump(values_pos, values_neg, binary=False):
    """Best single-threshold balanced accuracy separating pos from neg."""
    if not values_pos or not values_neg:
        return None
    best = 0.5
    cands = sorted(set(values_pos) | set(values_neg))
    thresholds = cands if not binary else [1]
    for thr in thresholds:
        tpr = sum(v >= thr for v in values_pos) / len(values_pos)
        tnr = sum(v < thr for v in values_neg) / len(values_neg)
        best = max(best, (tpr + tnr) / 2, ((1 - tpr) + (1 - tnr)) / 2)
    return round(best, 3)


def best_category_rule(cats_pos, cats_neg):
    """Best balanced accuracy of any rule that maps each category to one class (in-sample)."""
    if not cats_pos or not cats_neg:
        return None
    cp, cn = Counter(cats_pos), Counter(cats_neg)
    n_pos, n_neg = len(cats_pos), len(cats_neg)
    tpr = tnr = 0.0
    for c in set(cp) | set(cn):
        if cp[c] / n_pos > cn[c] / n_neg:
            tpr += cp[c] / n_pos
        else:
            tnr += cn[c] / n_neg
    return round((tpr + tnr) / 2, 3)


def probe(values_pos, values_neg, kind="numeric", perms=500, seed=0):
    """Observed in-sample best balanced accuracy plus a label-permutation null.

    In-sample best thresholds sit above 0.5 even for random features, so the
    observed value is reported next to the null mean and 95th percentile.
    """
    if kind == "category":
        fn = best_category_rule
    elif kind == "binary":
        fn = lambda a, b: best_stump(a, b, binary=True)  # noqa: E731
    else:
        fn = best_stump
    observed = fn(values_pos, values_neg)
    pooled = list(values_pos) + list(values_neg)
    rng = random.Random(seed)
    null = []
    for _ in range(perms):
        rng.shuffle(pooled)
        null.append(fn(pooled[:len(values_pos)], pooled[len(values_pos):]))
    null.sort()
    return {"observed": observed, "null_mean": round(statistics.mean(null), 3),
            "null_p95": null[int(0.95 * (len(null) - 1))]}


def check_memory(items_doc, key_doc, problems, fill):
    items = items_doc["items"]
    keys = {k["id"]: k for k in key_doc["items"]}
    ids = [it["id"] for it in items]
    if len(ids) != len(set(ids)):
        problems.append("memory: duplicate item id")
    if set(ids) != set(keys):
        problems.append("memory: item ids and key ids differ")
    kinds, classes = Counter(), Counter()
    per_class_kind = Counter()
    premise = Counter()
    delays, spans, turn_counts = [], [], []
    target_pos = Counter()
    heur = Counter()
    n_present = 0
    d_before_t = 0
    feats = {"present": [], "abstain": []}
    for it in items:
        iid = it["id"]
        k = keys.get(iid)
        turns = it["turns"]
        turn_counts.append(len(turns))
        ts = [tr["t"] for tr in turns]
        if ts != sorted(ts):
            problems.append(f"memory {iid}: times not monotonic")
        q_idx = [i for i, tr in enumerate(turns) if tr.get("q")]
        if not q_idx or q_idx[-1] != len(turns) - 1:
            problems.append(f"memory {iid}: last turn must be a query turn")
        if k is None:
            continue
        kind = k.get("kind")
        feats["present" if kind == "present" else "abstain"].append({
            "turn_count": len(turns),
            "query_parts": len(q_idx),
            "structure": (len(turns), len(q_idx)),
            "total_chars": sum(len(CJK.findall(tr["u"])) for tr in turns),
            "query_chars": sum(len(CJK.findall(turns[i]["u"])) for i in q_idx),
            "context_chars": sum(len(CJK.findall(tr["u"])) for i, tr in enumerate(turns) if i not in q_idx),
            "span_s": ts[-1] - ts[0],
            "question_mark": 1 if any(("？" in turns[i]["u"] or "?" in turns[i]["u"]) for i in q_idx) else 0,
            "premise_told": 1 if k.get("premise") == "told" else 0,
            "premise_any": 1 if k.get("premise") else 0,
        })
        kinds[kind] += 1
        classes[k.get("class")] += 1
        per_class_kind[(k.get("class"), kind)] += 1
        if k.get("premise", "missing") not in PREMISES:
            problems.append(f"memory {iid}: premise must be told / memory_appeal / null")
        premise[(kind, k.get("premise"))] += 1
        if kind not in MEM_KINDS or k.get("expected") != MEM_KINDS.get(kind):
            problems.append(f"memory {iid}: kind/expected mismatch")
        if k.get("query_turns") != q_idx:
            problems.append(f"memory {iid}: query_turns {k.get('query_turns')} != q flags {q_idx}")
        tgt = k.get("target_turns", [])
        dis = k.get("distractor_turns", [])
        stl = k.get("stale_turns", [])
        refs = tgt + dis + stl
        if any(not (0 <= r < len(turns)) or r in q_idx for r in refs):
            problems.append(f"memory {iid}: referenced turn out of range or is a query")
        if kind == "present":
            n_present += 1
            if not tgt or not k.get("acceptable") or not k.get("must_not"):
                problems.append(f"memory {iid}: present item needs target/acceptable/must_not")
            if not (dis or stl):
                problems.append(f"memory {iid}: present item has no distractor or stale mention")
            target_pos[min(tgt)] += 1
            if dis and min(dis) < min(tgt):
                d_before_t += 1
            mentions = tgt + dis + stl
            heur["always turn 0"] += 0 in tgt
            if stl:
                heur["turn 0, or latest if updated"] += max(mentions) in tgt
            else:
                heur["turn 0, or latest if updated"] += 0 in tgt
            heur["earliest mention"] += min(mentions) in tgt
            heur["latest mention"] += max(mentions) in tgt
        if kind == "control" and (tgt or not dis):
            problems.append(f"memory {iid}: control item must have no target and a near-miss mention")
        if kind == "absent" and (tgt or dis):
            problems.append(f"memory {iid}: absent item must have no target and no distractor")
        span = ts[-1] - ts[0]
        spans.append(span)
        if kind == "present":
            d = ts[-1] - max(ts[i] for i in tgt)
            delays.append(d)
            if fill:
                k["delay_s"] = d
        if fill:
            k["span_s"] = span
    cls_kind_shape = Counter(tuple(sorted((kind, per_class_kind[(c, kind)]) for kind in MEM_KINDS)) for c in classes)
    probe_kinds = {"turn_count": "numeric", "query_parts": "numeric", "structure": "category",
                   "total_chars": "numeric", "query_chars": "numeric", "context_chars": "numeric",
                   "span_s": "numeric", "question_mark": "binary", "premise_told": "binary",
                   "premise_any": "binary"}
    probes = {}
    if feats["present"] and feats["abstain"]:
        for name, pk in probe_kinds.items():
            probes[name] = probe([f[name] for f in feats["present"]],
                                 [f[name] for f in feats["abstain"]], kind=pk)
    structure_table = {f"{t}turns/{q}q": [sum(1 for f in feats["present"] if f["structure"] == (t, q)),
                                          sum(1 for f in feats["abstain"] if f["structure"] == (t, q))]
                       for (t, q) in sorted({f["structure"] for f in feats["present"] + feats["abstain"]})}
    return {
        "items": len(items), "kinds": dict(kinds), "classes": len(classes),
        "per_class_shape": {str(k): v for k, v in cls_kind_shape.items()},
        "turns_per_item": {"min": min(turn_counts), "max": max(turn_counts),
                           "mean": round(statistics.mean(turn_counts), 2)},
        "present_target_first_turn": dict(sorted(target_pos.items())),
        "present_distractor_before_target": d_before_t,
        "present_heuristic_hits": {h: f"{v}/{n_present}" for h, v in heur.items()},
        "premise_by_kind": {f"{kd}:{pr}": v for (kd, pr), v in sorted(premise.items(), key=str)},
        "structure_present_vs_abstain": structure_table,
        "shortcut_probes_present_vs_abstain": probes,
        "present_delay_s": {"min": min(delays), "median": statistics.median(delays), "max": max(delays),
                            "le_300": sum(d <= 300 for d in delays),
                            "301_3599": sum(300 < d < 3600 for d in delays),
                            "ge_3600": sum(d >= 3600 for d in delays)} if delays else {},
        "span_s": {"min": min(spans), "median": statistics.median(spans), "max": max(spans)} if spans else {},
    }


def check_turns(items_doc, key_doc, problems, fill, markers):
    items = items_doc["items"]
    keys = {k["id"]: k for k in key_doc["items"]}
    ids = [it["id"] for it in items]
    if len(ids) != len(set(ids)):
        problems.append("turns: duplicate item id")
    if set(ids) != set(keys):
        problems.append("turns: item ids and key ids differ")
    cats, labels = Counter(), Counter()
    b_pauses, a_drawls, pause_all = [], [], []
    d_marked = d_unmarked = 0
    ov = {"CONTINUE": {"dur": [], "chars": [], "normal": []}, "YIELD": {"dur": [], "chars": [], "normal": []}}
    for it in items:
        iid = it["id"]
        k = keys.get(iid)
        if k is None:
            continue
        cat = k.get("category")
        cats[cat] += 1
        allowed = TB_LABELS.get(cat)
        if allowed is None:
            problems.append(f"turns {iid}: unknown category {cat}")
            continue
        for lab in k["labels"].values():
            labels[lab] += 1
            if lab not in allowed:
                problems.append(f"turns {iid}: label {lab} not allowed in category {cat}")
        if it["mode"] == "listen":
            if cat in ("e", "e-ctrl"):
                problems.append(f"turns {iid}: category {cat} needs overlap mode")
            points, errs, after_p1, drawls = parse_script(it["script"])
            problems.extend(f"turns {iid}: {e}" for e in errs)
            pids = {p["pid"] for p in points}
            if pids != set(k["labels"]):
                problems.append(f"turns {iid}: points {sorted(pids)} != key labels {sorted(k['labels'])}")
            if k["labels"].get("end") != "RESPOND":
                problems.append(f"turns {iid}: end must be RESPOND")
            if cat == "a":
                a_drawls.append(drawls)
                if drawls == 0:
                    problems.append(f"turns {iid}: hesitation item without drawl")
            if cat == "b":
                for p in points:
                    if p["kind"] == "pause":
                        b_pauses.append(p["ms"])
                        if not (600 <= p["ms"] <= 2000):
                            problems.append(f"turns {iid}: b-pause {p['ms']} ms outside 600-2000")
            if cat == "d":
                if k["labels"].get("p1") != "EITHER":
                    problems.append(f"turns {iid}: d-class p1 must be EITHER")
                if not k.get("final_intent") or not k.get("dropped"):
                    problems.append(f"turns {iid}: correction item needs final_intent and dropped")
                if "repair_marker" not in k:
                    problems.append(f"turns {iid}: key needs repair_marker (string or null)")
                marker = k.get("repair_marker")
                tail = after_p1 or ""
                if marker:
                    d_marked += 1
                    if cjk_only(marker) not in tail:
                        problems.append(f"turns {iid}: repair_marker not found after p1")
                    if markers and not any(m in marker for m in markers):
                        problems.append(f"turns {iid}: repair_marker has no entry from the marker file")
                else:
                    d_unmarked += 1
                    if markers and any(m in tail for m in markers):
                        problems.append(f"turns {iid}: marked as marker-free but a marker occurs after p1")
            pause_all.extend(p["ms"] for p in points if p["kind"] == "pause")
            if fill:
                it["points"] = points
        else:
            if cat not in ("e", "e-ctrl"):
                problems.append(f"turns {iid}: overlap mode only for e/e-ctrl")
            line = it["her_line"]
            marks = [m.group(1) for m in MARK.finditer(line)]
            ovs = [o["pid"] for o in it["overlays"]]
            if marks != ovs or set(marks) != set(k["labels"]):
                problems.append(f"turns {iid}: overlay markers {marks} / overlays {ovs} / labels mismatch")
            seq = [k["labels"].get(pid) for pid in ovs]
            if cat == "e-ctrl":
                if "YIELD" not in seq:
                    problems.append(f"turns {iid}: control item needs a YIELD overlay")
                elif "CONTINUE" in seq[seq.index("YIELD"):]:
                    problems.append(f"turns {iid}: CONTINUE after YIELD")
            for o in it["overlays"]:
                if o.get("level") not in LEVELS:
                    problems.append(f"turns {iid}: overlay {o['pid']} needs level soft/normal")
                lab = k["labels"].get(o["pid"])
                if lab in ov:
                    ov[lab]["dur"].append(o["dur_ms"])
                    ov[lab]["chars"].append(len(CJK.findall(o["text"])))
                    ov[lab]["normal"].append(1 if o.get("level") == "normal" else 0)
            if fill:
                anchors = {}
                for m in MARK.finditer(line):
                    anchors[m.group(1)] = len(CJK.findall(MARK.sub("", line[:m.start()])))
                for o in it["overlays"]:
                    o["anchor_char"] = anchors.get(o["pid"])
                    o["est_at_ms"] = anchors.get(o["pid"], 0) * MS_PER_CHAR
    sep = {
        "duration": probe(ov["YIELD"]["dur"], ov["CONTINUE"]["dur"]),
        "char_count": probe(ov["YIELD"]["chars"], ov["CONTINUE"]["chars"]),
        "normal_level": probe(ov["YIELD"]["normal"], ov["CONTINUE"]["normal"], kind="binary"),
    }
    return {
        "items": len(items), "categories": dict(sorted(cats.items())),
        "labels": dict(sorted(labels.items())),
        "d_marked_unmarked": [d_marked, d_unmarked],
        "b_pause_ms": {"min": min(b_pauses), "max": max(b_pauses), "n": len(b_pauses)} if b_pauses else {},
        "a_drawls_per_item": {"min": min(a_drawls), "max": max(a_drawls)} if a_drawls else {},
        "labelled_pause_ms": {"min": min(pause_all), "max": max(pause_all)} if pause_all else {},
        "overlays": {lab: {"n": len(v["dur"]), "normal": sum(v["normal"]),
                           "dur_ms": [min(v["dur"]), max(v["dur"])] if v["dur"] else [],
                           "chars": [min(v["chars"]), max(v["chars"])] if v["chars"] else []}
                     for lab, v in ov.items()},
        "yield_vs_continue_best_single_cue_balanced_accuracy": sep,
    }


def assign_ids(doc_items, doc_key, prefix, seed, prev_map):
    ids = [it["id"] for it in doc_items["items"]]
    rng = random.Random(seed)
    new_numbers = rng.sample(range(1, len(ids) + 1), len(ids))
    mapping = {old: f"{prefix}-{num:03d}" for old, num in zip(ids, new_numbers)}
    for it in doc_items["items"]:
        it["id"] = mapping[it["id"]]
    for k in doc_key["items"]:
        k.setdefault("src", k["id"])
        if prev_map is not None:
            k["prev_id"] = prev_map.get(k["src"])
        k["id"] = mapping[k["id"]]
    doc_items["items"].sort(key=lambda x: x["id"])
    doc_key["items"].sort(key=lambda x: x["id"])
    return mapping


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mem-items", required=True)
    ap.add_argument("--mem-key", required=True)
    ap.add_argument("--tb-items", required=True)
    ap.add_argument("--tb-key", required=True)
    ap.add_argument("--d-marker-file", help="密封侧的 d 类更正标记词表（每行一个，# 开头为注释）")
    ap.add_argument("--fill-points", action="store_true", help="写回 points / anchor / delay 字段")
    ap.add_argument("--assign-ids", type=int, metavar="SEED", help="按种子把编号换成不透明编号")
    ap.add_argument("--prev-map", help="与 --assign-ids 同用：{src: 上一版编号} 的 JSON，写入 prev_id")
    args = ap.parse_args(argv)

    markers = None
    if args.d_marker_file:
        with open(args.d_marker_file, encoding="utf-8") as fh:
            markers = [ln.strip() for ln in fh if ln.strip() and not ln.startswith("#")]
    mi, mk = load(args.mem_items), load(args.mem_key)
    ti, tk = load(args.tb_items), load(args.tb_key)
    if args.assign_ids is not None:
        prev = load(args.prev_map) if args.prev_map else None
        assign_ids(mi, mk, "MF", args.assign_ids, prev)
        assign_ids(ti, tk, "TB", args.assign_ids + 1, prev)
    problems: list[str] = []
    mem = check_memory(mi, mk, problems, args.fill_points)
    tb = check_turns(ti, tk, problems, args.fill_points, markers)
    if markers is None:
        print("note: no --d-marker-file given; marker-free d items were not cross-checked")
    if args.fill_points or args.assign_ids is not None:
        if problems:
            print("refusing to write: problems found", file=sys.stderr)
        else:
            save(args.mem_items, mi)
            save(args.mem_key, mk)
            save(args.tb_items, ti)
            save(args.tb_key, tk)
            print("files rewritten")
    print(json.dumps({"memory": mem, "turn_boundary": tb}, ensure_ascii=False, indent=1))
    if problems:
        print(f"PROBLEMS ({len(problems)}):")
        for p in problems:
            print("  " + p)
        return 1
    print("OK: no problems")
    return 0


if __name__ == "__main__":
    sys.exit(main())
