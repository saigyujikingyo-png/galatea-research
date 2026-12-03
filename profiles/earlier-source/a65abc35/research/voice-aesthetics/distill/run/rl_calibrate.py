"""Calibration of the reading RL rewards (../RL-READING.zh-CN.md section 4).

  ja         (needs fugashi) the Japanese content error (rl_reward.content_errors, kana readings of Whisper's transcript)
             against the labelled listening: the Japanese pilot's 80 tracks (one reviewer, Gemini; labels JSON and the
             pack's track map, as ja_judge_calibrate.py) and the reading judge's calls on the five teacher arms' 160 takes;
             recall and false calls per error-rate threshold, recall per error kind
  poly-jobs  (stdlib) lines for student_render.py: per polyphone prompt the first right text (R0), the first wrong one
             (W0) and the prompt text itself (O); ids <prompt id>~R0 | ~W0 | ~O
  poly-score (student env: Whisper) the forced-choice margin of every rendered variant, plus --extra clips (the E1
             ladder's 论文中了 takes) with their own right and wrong texts
  poly-fit   (stdlib) per prompt a threshold from one seed's R0 and W0 margins (their midpoint; none when R0 does not
             score above W0), accuracy on the other seed's renders against threshold 0 and the fitted one, and what the
             renders of the prompt text itself (O) decide; writes {"thresholds", "reliable", "report"}

usage:
  python rl_calibrate.py ja --pack DIR --labels JSON --set NAME=ITEMS.jsonl,ASR.jsonl [...] --judge JSONL [...]
                            --terms ja_terms.json --out REPORT.json
  python rl_calibrate.py poly-jobs --prompts rl-prompts.jsonl --out poly-lines.jsonl
  python rl_calibrate.py poly-score --prompts rl-prompts.jsonl --audio SEED=DIR [...] --whisper DIR
                                    [--extra EXTRA.jsonl] --out SCORES.jsonl
  python rl_calibrate.py poly-fit --scores SCORES.jsonl --fit-seed 17 --test-seed 29 --out CALIB.json
"""
import argparse
import collections
import json
import statistics
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
VA = HERE.parents[1]
for _p in (VA / "tools", VA, HERE):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
import rl_reward  # noqa: E402

THRESHOLDS = (0.0, 0.05, 0.10, 0.15, 0.25)


def read_jsonl(p):
    return [json.loads(x) for x in Path(p).read_text(encoding="utf-8").splitlines() if x.strip()]


# ---------------------------------------------------------------- Japanese
def ja_errors(sets, terms, pron):
    """{job_id: ter} over the given (items, asr) sets; the reference text is what was rendered."""
    out = {}
    for name, (items_p, asr_p) in sets.items():
        asr = {r["job_id"]: r.get("transcript", "") for r in read_jsonl(asr_p)}
        for it in read_jsonl(items_p):
            if it.get("lang", "ja") != "ja" or it["job_id"] not in asr:
                continue
            ce = rl_reward.content_errors("ja", it["text"], {"whisper": asr[it["job_id"]]}, terms, pron)
            out[it["job_id"]] = (ce["ter"], ce["edits"])
    return out


def cmd_ja(a):
    import ja_judge_calibrate as jc
    import ja_reading
    import qc_ja
    if not ja_reading.analyzer_info():
        raise SystemExit("fugashi + unidic-lite are needed")
    terms, terms_sha = qc_ja.load_terms(a.terms)
    sets = {}
    for s in a.set:
        name, rest = s.split("=", 1)
        items_p, asr_p = rest.split(",", 1)
        sets[name] = (items_p, asr_p)
    both_measures = ja_errors(sets, terms, ja_reading.pron)
    ter = {j: v[0] for j, v in both_measures.items()}
    edits = {j: v[1] for j, v in both_measures.items()}
    labels = json.loads(Path(a.labels).read_text(encoding="utf-8"))
    tracks = jc.track_map(a.pack)
    report = {"terms_sha256": terms_sha, "takes_scored": len(ter), "listening": {}, "judge": {}}
    rules = [("ter>%.2f" % th, (lambda th: lambda j: ter[j] > th + 1e-12)(th)) for th in THRESHOLDS]
    rules += [("edits>=%d" % k, (lambda k: lambda j: edits[j] >= k)(k)) for k in (1, 2, 3)]
    judge = {}
    for p in a.judge:
        judge.update(jc.calls_from_judge(p))
    both = [j for j in judge if j in ter]
    for name, call in rules:
        report["listening"][name] = jc.agreement({j: call(j) for j in ter}, labels, tracks)
        # the reading judge (Qwen-Omni) on the pilot and the teacher arms: judge "problem" as the reference
        tp = sum(1 for j in both if judge[j] and call(j))
        fn = sum(1 for j in both if judge[j] and not call(j))
        fp = sum(1 for j in both if not judge[j] and call(j))
        tn = sum(1 for j in both if not judge[j] and not call(j))
        report["judge"][name] = {"n": len(both), "judge_problem": tp + fn, "recall": round(tp / (tp + fn), 3) if tp + fn else None,
                                 "false_call_rate": round(fp / (fp + tn), 3) if fp + tn else None,
                                 "tp": tp, "fn": fn, "fp": fp, "tn": tn}
    xt = collections.Counter()
    for p in a.judge:
        for r in read_jsonl(p):
            ans = r.get("answer") if r.get("status") in ("OK", "CACHED") else None
            if isinstance(ans, dict) and r["job_id"] in ter:
                for kind, field in (("xtalk", "chinese_reading"), ("omit", "omitted"), ("misread", "misread")):
                    if ans.get(field):
                        xt[kind] += 1
                        xt[kind + "_ter>0"] += ter[r["job_id"]] > 0
                        xt[kind + "_ter>0.10"] += ter[r["job_id"]] > 0.10
    report["judge_kinds"] = dict(xt)
    report["by_job"] = {j: {"ter": round(ter[j], 4), "edits": edits[j]} for j in sorted(ter)}
    Path(a.out).write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    for name, _ in rules:
        s = report["listening"][name]["strict"]
        j = report["judge"][name]
        print("%-9s listening recall %s false %s kinds %s | judge recall %s false %s" % (
            name, s["recall"], s["false_call_rate"], s["recall_by_kind"], j["recall"], j["false_call_rate"]))
    print("judge kinds", dict(xt))
    return 0


# ---------------------------------------------------------------- polyphones
def poly_prompts(path):
    return [r for r in read_jsonl(path) if r.get("poly")]


def cmd_poly_jobs(a):
    rows = []
    for p in poly_prompts(a.prompts):
        t = p["poly"][0]
        for tag, text in (("R0", t["right"][0]), ("W0", t["wrong"][0]), ("O", p["text"])):
            rows.append({"id": "%s~%s" % (p["id"], tag), "lang": "zh", "text": text, "set": "test"})
    Path(a.out).write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    print("%d lines -> %s" % (len(rows), a.out))
    return 0


def cmd_poly_score(a):
    import librosa
    import soundfile as sf
    prompts = {p["id"]: p for p in poly_prompts(a.prompts)}
    w = rl_reward.WhisperScorer(a.whisper, device=a.device)
    out = []
    jobs = []
    for spec in a.audio:
        seed, d = spec.split("=", 1)
        for pid, p in prompts.items():
            t = p["poly"][0]
            for tag in ("R0", "W0", "O"):
                f = Path(d) / ("%s~%s.wav" % (pid, tag))
                if f.is_file():
                    jobs.append({"prompt": pid, "variant": tag, "seed": int(seed), "path": str(f),
                                 "right": t["right"], "wrong": t["wrong"]})
    for e in (read_jsonl(a.extra) if a.extra else []):
        jobs.append(dict(e, seed=e.get("seed", 0)))
    for j in jobs:
        y, sr = sf.read(j["path"], dtype="float32", always_2d=True)
        y = y.mean(axis=1)
        y16 = librosa.resample(y, orig_sr=sr, target_sr=16000) if sr != 16000 else y
        lps = w.text_logprobs(y16, "zh", list(j["right"]) + list(j["wrong"]))
        n = len(j["right"])
        m, _ = rl_reward.poly_decision(lps[:n], lps[n:])
        out.append({"prompt": j["prompt"], "variant": j["variant"], "seed": j["seed"], "margin": round(m, 4),
                    "right_lp": [round(x, 4) for x in lps[:n]], "wrong_lp": [round(x, 4) for x in lps[n:]],
                    "label": j.get("label")})
    Path(a.out).write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in out), encoding="utf-8")
    print("%d scored -> %s" % (len(out), a.out))
    return 0


def acc(rows, thr_of):
    """Share of R0 renders called right and W0 renders called wrong."""
    ok = n = 0
    for r in rows:
        if r["variant"] not in ("R0", "W0"):
            continue
        thr = thr_of(r["prompt"])
        if thr is None:
            continue
        n += 1
        ok += (r["margin"] - thr > 0) == (r["variant"] == "R0")
    return {"n": n, "correct": ok, "accuracy": round(ok / n, 4) if n else None}


def cmd_poly_fit(a):
    rows = read_jsonl(a.scores)
    by = collections.defaultdict(dict)
    for r in rows:
        if r["variant"] in ("R0", "W0", "O"):
            by[(r["prompt"], r["seed"])][r["variant"]] = r["margin"]
    prompts = sorted({r["prompt"] for r in rows if r["variant"] in ("R0", "W0")})
    thresholds, reliable = {}, {}
    for p in prompts:
        f = by.get((p, a.fit_seed), {})
        if "R0" in f and "W0" in f and f["R0"] > f["W0"]:
            thresholds[p] = round((f["R0"] + f["W0"]) / 2, 4)
            reliable[p] = True
        else:
            thresholds[p] = None
            reliable[p] = False
    test = [r for r in rows if r["seed"] == a.test_seed]
    fit = [r for r in rows if r["seed"] == a.fit_seed]
    report = {
        "prompts": len(prompts), "separable_on_fit_seed": sum(reliable.values()),
        "test_seed": {"threshold_0": acc(test, lambda p: 0.0),
                      "fitted": acc(test, lambda p: thresholds.get(p)),
                      "fitted_all_prompts": acc(test, lambda p: thresholds.get(p) if thresholds.get(p) is not None else 0.0)},
        "fit_seed": {"threshold_0": acc(fit, lambda p: 0.0)},
    }
    # what the student does on the prompt text itself (O): the decision with the fitted threshold, both seeds
    o = [r for r in rows if r["variant"] == "O" and thresholds.get(r["prompt"]) is not None]
    report["student_on_prompt_text"] = {
        "takes": len(o), "called_right": sum(1 for r in o if r["margin"] - thresholds[r["prompt"]] > 0),
        "called_wrong_prompts": sorted({r["prompt"] for r in o if r["margin"] - thresholds[r["prompt"]] <= 0})}
    ext = [r for r in rows if r["variant"] not in ("R0", "W0", "O")]
    if ext:
        report["extra"] = [{"prompt": r["prompt"], "variant": r["variant"], "margin": r["margin"], "label": r.get("label"),
                            "call_threshold_0": "right" if r["margin"] > 0 else "wrong"} for r in ext]
    gaps = [by[(p, a.fit_seed)]["R0"] - by[(p, a.fit_seed)]["W0"] for p in prompts
            if "R0" in by[(p, a.fit_seed)] and "W0" in by[(p, a.fit_seed)]]
    report["fit_seed_gap"] = {"median": round(statistics.median(gaps), 3) if gaps else None,
                              "below_0": sum(1 for g in gaps if g <= 0)}
    Path(a.out).write_text(json.dumps({"thresholds": thresholds, "reliable": reliable, "report": report},
                                      ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False)[:1500])
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description="calibration of the RL rewards (see the module docstring)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("ja")
    s.add_argument("--pack", required=True)
    s.add_argument("--labels", required=True)
    s.add_argument("--set", action="append", required=True)
    s.add_argument("--judge", action="append", default=[])
    s.add_argument("--terms", required=True)
    s.add_argument("--out", required=True)
    s = sub.add_parser("poly-jobs")
    s.add_argument("--prompts", required=True)
    s.add_argument("--out", required=True)
    s = sub.add_parser("poly-score")
    s.add_argument("--prompts", required=True)
    s.add_argument("--audio", action="append", required=True)
    s.add_argument("--whisper", required=True)
    s.add_argument("--device", default="cuda")
    s.add_argument("--extra")
    s.add_argument("--out", required=True)
    s = sub.add_parser("poly-fit")
    s.add_argument("--scores", required=True)
    s.add_argument("--fit-seed", type=int, default=17)
    s.add_argument("--test-seed", type=int, default=29)
    s.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    return {"ja": cmd_ja, "poly-jobs": cmd_poly_jobs, "poly-score": cmd_poly_score, "poly-fit": cmd_poly_fit}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
