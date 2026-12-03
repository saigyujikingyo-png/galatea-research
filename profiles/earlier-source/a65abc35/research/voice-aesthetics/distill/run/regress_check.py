"""SFT-2 QC regression set: the first student's known faults, each with a text, an expectation and an automatic check
(sft2_regress.json; the user forwarded the listening notes of 2026-11-27 and asked for them as SFT-2's regression set).

  measure  (edge or a GPU machine: torch, transformers, librosa, soundfile): one arm's renders of the items, files
           <item id>.wav or .flac in --audio, rendered from the item text through the deployment entry (so textnorm
           applies). Per item: the Whisper-large-v3 transcript (language from the item), the teacher-forced choice
           scores, the speech span, the voiced duration and the final pitch lift. Every row carries the arm name, the
           set's sha256 and the TTS text's sha256. Run it on the candidate, on the teacher's renders of the same items
           (control: a check the teacher fails cannot judge) and on the first student's (known-bad control: a check the
           first student passes cannot see its fault).
  check    (stdlib): applies each item's check to the candidate and the controls.

Check methods (thresholds are design values, waiting for Root and the user)
  frontend       tools/textnorm.normalize(text, lang) equals the item's "frontend" text. An audio item that also has
                 "frontend" needs both.
  terms_heard    every term heard in the transcript (qc_v1.heard: its letters, or adjacent letter runs joined)
  asr_words      the transcript (NFKC, spaces out) holds every "must" entry and no "must_not" entry; an entry that is a
                 list is any-of (simplified and traditional spellings: 勉强/勉強)
  asr_complete   lang_gate.line_errors(lang, TTS text, transcript) <= max_edits: nothing dropped, nothing added
  forced_choice  Whisper teacher-forced log-probability (the whole text, end of text included) of the best "right" text
                 minus that of the best "wrong" one >= margin (default 0); scores the sound where the spelling hides it
  speech_seconds voiced duration (pyin voiced frames) >= min; with "transcript_only", the transcript may hold nothing
                 but those tokens (a held 嗯, not extra words)
  final_lift     median pitch (semitones) of the last voiced stretch of at least 80 ms minus that of the voiced second
                 before it; with "versus" the same measure on a control item (the same words with a full stop) is
                 subtracted, so the word tones cancel and the question intonation remains; >= min_semitones
  lang_gate      the lang_gate.py report's verdict for --gate-candidate, with ja served
  reference      measured for another item's comparison; no verdict
Verdicts: PASS; FAIL (the candidate fails and the teacher passes); INVALID (the teacher fails too); INSENSITIVE (the
first student passes, so the check cannot see the fault); UNCALIBRATED (no teacher measurement, unless
--allow-uncalibrated); MISSING. --listen overrides INVALID, INSENSITIVE and UNCALIBRATED items with the listener's
verdict. The set passes only when every judged item is PASS.
Exit 0 when the set passes, 1 when it does not, 2 on refused input (nothing written; an existing --out is refused),
3 on an unexpected error.

usage:
  python regress_check.py measure --set sft2_regress.json --arm NAME --audio DIR --asr-model DIR --out MEASURE.jsonl
                                  [--device cuda]
  python regress_check.py check   --set sft2_regress.json --measure CAND.jsonl [--teacher TEACHER.jsonl]
                                  [--known-bad FIRST.jsonl] [--listen LISTEN.jsonl] [--allow-uncalibrated]
                                  [--gate GATE.json --gate-candidate NAME] --out REPORT.json
"""
import argparse
import hashlib
import json
import math
import re
import statistics
import sys
import unicodedata
from pathlib import Path

HERE = Path(__file__).resolve().parent
VA = HERE.parents[1]                                  # research/voice-aesthetics
for _p in (VA / "tools", VA, HERE):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
import lang_gate  # noqa: E402
import qc_v1  # noqa: E402
import textnorm  # noqa: E402

SCHEMA = "galatea.voice-distill.regress/1"
REPORT_SCHEMA = "galatea.voice-distill.regress-report/2"
REQUIRED = {"terms_heard": ("terms",), "asr_words": ("must",), "asr_complete": ("max_edits",),
            "forced_choice": ("right", "wrong"), "speech_seconds": ("min",), "final_lift": ("min_semitones",),
            "frontend": (), "lang_gate": (), "reference": ()}
AUDIO_METHODS = frozenset(m for m in REQUIRED if m not in ("frontend", "lang_gate"))
JUDGED_AUDIO = AUDIO_METHODS - {"reference"}
SPAN_DB = 35.0
SPAN_FLOOR_DBFS = -50.0
FRAME_S = 0.010
LIFT_BEFORE_S = 1.0
VOICED_GAP_S = 0.05
MIN_STRETCH_S = 0.08
WHISPER_LANG = {"zh": "zh", "zh-en": "zh", "en": "en", "ja": "ja"}
OVERRIDABLE = ("INVALID", "INSENSITIVE", "UNCALIBRATED")


# ---------------------------------------------------------------- the set
def as_list(v):
    return list(v) if isinstance(v, (list, tuple)) else [v]


def load_set(path):
    raw = Path(path).read_bytes()
    data = json.loads(raw.decode("utf-8"))
    if data.get("schema") != SCHEMA or not isinstance(data.get("items"), list):
        raise ValueError(f"{path}: not a {SCHEMA} file")
    seen = set()
    for it in data["items"]:
        iid = it.get("id") if isinstance(it, dict) else None
        if not isinstance(iid, str) or not iid or iid in seen:
            raise ValueError(f"{path}: an item id is missing or occurs twice ({iid!r})")
        seen.add(iid)
        check = it.get("check")
        method = check.get("method") if isinstance(check, dict) else None
        if method not in REQUIRED:
            raise ValueError(f"{iid}: unknown check method {method!r}")
        if method != "lang_gate" and (it.get("lang") not in textnorm.LANGS or not isinstance(it.get("text"), str)):
            raise ValueError(f"{iid}: needs a lang from {textnorm.LANGS} and a text")
        if (method == "frontend" or "frontend" in it) and not isinstance(it.get("frontend"), str):
            raise ValueError(f"{iid}: the frontend expectation must be a string")
        for key in REQUIRED[method]:
            if key not in check:
                raise ValueError(f"{iid}: {method} needs {key}")
        if method == "forced_choice" and (not as_list(check["right"]) or not isinstance(check["wrong"], list) or not check["wrong"]):
            raise ValueError(f"{iid}: forced_choice needs right texts and a non-empty list of wrong texts")
    by_id = {it["id"]: it for it in data["items"]}
    for it in data["items"]:
        versus = it["check"].get("versus")
        if versus is not None and (versus not in by_id or by_id[versus]["check"]["method"] != "reference"):
            raise ValueError(f"{it['id']}: versus must name a reference item of the set")
    data["_sha256"] = hashlib.sha256(raw).hexdigest()
    return data


def tts_text(item):
    return textnorm.normalize(item["text"], item["lang"])


def text_sha(item):
    return hashlib.sha256(tts_text(item).encode("utf-8")).hexdigest()


def squash(s):
    return re.sub(r"\s+", "", unicodedata.normalize("NFKC", s or "")).lower()


# ---------------------------------------------------------------- check
def audio_verdict(item, meas, rows):
    """(passed, detail) of an audio check on one arm's measurement row (rows: that arm's rows, for a versus item);
    passed is None when a needed value is missing."""
    c, method = item["check"], item["check"]["method"]
    tr = meas.get("transcript")
    if method in ("terms_heard", "asr_words", "asr_complete") or "transcript_only" in c:
        if not isinstance(tr, str):
            return None, {"missing": "transcript"}
    if method == "terms_heard":
        missing = [t for t in c["terms"] if not qc_v1.heard(t.lower(), tr, tts_text(item))]
        return not missing, {"transcript": tr, "not_heard": missing}
    if method == "asr_words":
        t = squash(tr)
        absent = [w for w in c["must"] if not any(squash(x) in t for x in as_list(w))]
        present = [w for w in c.get("must_not", []) if any(squash(x) in t for x in as_list(w))]
        return not absent and not present, {"transcript": tr, "absent": absent, "present": present}
    if method == "asr_complete":
        edits, n = lang_gate.line_errors(item["lang"], tts_text(item), tr)
        return edits <= c["max_edits"], {"transcript": tr, "edits": edits, "length": n}
    if method == "forced_choice":
        lp = meas.get("choice_logprob") or {}
        right, wrong = [x for x in as_list(lp.get("right")) if isinstance(x, (int, float))], \
            [x for x in as_list(lp.get("wrong")) if isinstance(x, (int, float))]
        if not right or len(wrong) != len(c["wrong"]) or len(right) != len(as_list(c["right"])):
            return None, {"missing": "choice_logprob"}
        margin = max(right) - max(wrong)
        return margin >= c.get("margin", 0.0), {"logprob_margin": round(margin, 4)}
    if method == "speech_seconds":
        v = meas.get("voiced_seconds")
        if not isinstance(v, (int, float)) or isinstance(v, bool) or not math.isfinite(v):
            return None, {"missing": "voiced_seconds"}
        detail, ok = {"voiced_seconds": round(float(v), 3), "min": c["min"]}, v >= c["min"]
        if "transcript_only" in c:
            only = "|".join(map(re.escape, sorted(map(squash, c["transcript_only"]), key=len, reverse=True)))
            plain = re.sub(r"[^\w]", "", squash(tr))
            extra = plain and re.fullmatch(f"(?:{only})+", plain) is None
            detail.update(transcript=tr, extra_words=bool(extra))
            ok = ok and not extra
        return ok, detail
    v = meas.get("final_lift_st")
    if not isinstance(v, (int, float)) or isinstance(v, bool) or not math.isfinite(v):
        return None, {"missing": "final_lift_st"}
    detail = {"final_lift_st": round(float(v), 3)}
    if c.get("versus"):
        ref = (rows.get(c["versus"]) or {}).get("final_lift_st")
        if not isinstance(ref, (int, float)) or isinstance(ref, bool) or not math.isfinite(ref):
            return None, {"missing": f"final_lift_st of {c['versus']}"}
        v = v - ref
        detail.update(versus=c["versus"], versus_lift_st=round(float(ref), 3), difference_st=round(float(v), 3))
    detail["min"] = c["min_semitones"]
    return v >= c["min_semitones"], detail


def check_item(item, cand, teacher=None, known_bad=None, gate=None, gate_candidate=None, allow_uncalibrated=False):
    """cand, teacher, known_bad: {item id: row} of each arm, or None when that arm was not given."""
    method = item["check"]["method"]
    out = {"id": item["id"], "method": method}
    if method == "reference":
        return {**out, "verdict": "REFERENCE"}
    if method == "lang_gate":
        res = (gate or {}).get("candidates", {}).get(gate_candidate) if gate else None
        if res is None:
            return {**out, "verdict": "MISSING", "why": "no lang_gate report for the candidate"}
        if "ja" not in gate.get("langs", []):
            return {**out, "verdict": "FAIL", "why": "the lang_gate report does not serve ja"}
        return {**out, "verdict": "PASS" if res.get("verdict") == "PASS" else "FAIL", "gate_verdict": res.get("verdict")}
    if "frontend" in item:
        got = tts_text(item)
        out["tts_text"] = got
        if got != item["frontend"]:
            return {**out, "verdict": "FAIL", "why": "the front end does not give the expected TTS text"}
        if method == "frontend":
            return {**out, "verdict": "PASS"}
    row = (cand or {}).get(item["id"])
    if row is None:
        return {**out, "verdict": "MISSING", "why": "no measurement of the candidate"}
    ok, detail = audio_verdict(item, row, cand)
    out["candidate"] = detail
    if ok is None:
        return {**out, "verdict": "MISSING", "why": f"the candidate's measurement lacks {detail['missing']}"}
    t_ok = None
    if teacher is not None and item["id"] in teacher:
        t_ok, out["teacher"] = audio_verdict(item, teacher[item["id"]], teacher)
    if known_bad is not None and item["id"] in known_bad:
        kb_ok, out["known_bad"] = audio_verdict(item, known_bad[item["id"]], known_bad)
    else:
        kb_ok = None
        out["known_bad_control"] = "none"
    if t_ok is False:
        return {**out, "verdict": "INVALID", "why": "the teacher fails this check too: listen"}
    if not ok:
        return {**out, "verdict": "FAIL"}
    if t_ok is None and not allow_uncalibrated:
        return {**out, "verdict": "UNCALIBRATED", "why": "no complete teacher measurement"}
    if kb_ok:
        return {**out, "verdict": "INSENSITIVE", "why": "the first student passes it too: listen"}
    out["verdict"] = "PASS"
    if t_ok is None:
        out["control"] = "uncalibrated (allowed)"
    return out


def index_rows(rows, name, data):
    """{item id: row} of one arm; the rows must be measured on this set and the current TTS texts by one arm."""
    out, arms = {}, set()
    items = {it["id"]: it for it in data["items"]}
    for r in rows or []:
        if not isinstance(r, dict) or not isinstance(r.get("item"), str):
            raise ValueError(f"{name}: every row needs an item id")
        iid = r["item"]
        if iid in out:
            raise ValueError(f"{name}: {iid} occurs twice")
        if iid not in items:
            raise ValueError(f"{name}: {iid} is not in the set")
        if r.get("set_sha256") != data["_sha256"]:
            raise ValueError(f"{name}: {iid} was measured on another version of the set")
        if r.get("tts_text_sha256") != text_sha(items[iid]):
            raise ValueError(f"{name}: {iid} was rendered from another TTS text (front end or item changed)")
        arms.add(r.get("arm"))
        out[iid] = r
    if len(arms) > 1 or None in arms:
        raise ValueError(f"{name}: rows of more than one arm, or without an arm name: {sorted(map(str, arms))}")
    return out, (next(iter(arms)) if arms else None)


def read_listen(rows):
    out = {}
    for r in rows or []:
        if not isinstance(r, dict) or r.get("verdict") not in ("PASS", "FAIL") or not isinstance(r.get("item"), str) \
                or not r.get("by"):
            raise ValueError("listen rows need item, verdict PASS or FAIL, and by (who listened)")
        out[r["item"]] = r
    return out


def run_check(data, cand_rows, teacher_rows=None, known_bad_rows=None, gate=None, gate_candidate=None,
              listen_rows=None, allow_uncalibrated=False):
    cand, cand_arm = index_rows(cand_rows, "candidate", data)
    teacher, t_arm = index_rows(teacher_rows, "teacher", data) if teacher_rows is not None else (None, None)
    known_bad, kb_arm = index_rows(known_bad_rows, "known-bad", data) if known_bad_rows is not None else (None, None)
    named = [a for a in (cand_arm, t_arm, kb_arm) if a is not None]
    if len(named) != len(set(named)):
        raise ValueError(f"the candidate and its controls must be different arms: {named}")
    listen = read_listen(listen_rows)
    items = []
    for it in data["items"]:
        res = check_item(it, cand, teacher, known_bad, gate, gate_candidate, allow_uncalibrated)
        heard = listen.get(it["id"])
        if heard is not None and res["verdict"] in OVERRIDABLE:
            res.update(automatic=res["verdict"], verdict=heard["verdict"], verdict_by="listening", listened_by=heard["by"],
                       listen_note=heard.get("note"))
        items.append(res)
    judged = [x for x in items if x["verdict"] != "REFERENCE"]
    kinds = ("PASS", "FAIL", "INVALID", "INSENSITIVE", "UNCALIBRATED", "MISSING")
    counts = {v: sum(1 for x in judged if x["verdict"] == v) for v in kinds}
    return {"schema": REPORT_SCHEMA, "set_version": data.get("version"), "set_sha256": data["_sha256"],
            "arms": {"candidate": cand_arm, "teacher": t_arm, "known_bad": kb_arm}, "items": items, "counts": counts,
            "verdict": "PASS" if counts["PASS"] == len(judged) else "FAIL",
            "listen": [x["id"] for x in judged if x["verdict"] in OVERRIDABLE]}


# ---------------------------------------------------------------- measure (pure parts first)
def speech_seconds(y, sr):
    """Span from the first to the last FRAME_S frame within SPAN_DB of the loudest frame and above SPAN_FLOOR_DBFS
    (numpy); 0 for silence."""
    import numpy as np
    n = max(1, int(round(FRAME_S * sr)))
    frames = len(y) // n
    if frames == 0:
        return 0.0
    x = np.asarray(y[: frames * n], dtype=np.float64).reshape(frames, n)
    db = 10 * np.log10(np.mean(x * x, axis=1) + 1e-12)
    on = np.flatnonzero(db >= max(db.max() - SPAN_DB, SPAN_FLOOR_DBFS))
    return float((on[-1] - on[0] + 1) * n / sr) if on.size else 0.0


def voiced_seconds(f0, voiced, hop_s):
    return sum(1 for f, v in zip(f0, voiced) if v and f and f > 0) * hop_s


def final_lift_st(f0, voiced, hop_s):
    """Median pitch of the last voiced stretch of at least MIN_STRETCH_S (gaps up to VOICED_GAP_S joined; shorter
    trailing stretches are taken as breath or noise) minus that of the voiced frames in the LIFT_BEFORE_S before it,
    in semitones; None when either part has no voiced frame."""
    idx = [i for i, (f, v) in enumerate(zip(f0, voiced)) if v and f and f > 0]
    if not idx:
        return None
    gap = max(1, int(round(VOICED_GAP_S / hop_s)))
    stretches = [[idx[0], idx[0]]]
    for i in idx[1:]:
        if i - stretches[-1][1] <= gap:
            stretches[-1][1] = i
        else:
            stretches.append([i, i])
    min_len = max(1, int(round(MIN_STRETCH_S / hop_s)))
    while stretches and stretches[-1][1] - stretches[-1][0] + 1 < min_len:
        stretches.pop()
    if not stretches:
        return None
    start, end = stretches[-1]
    reach = int(round(LIFT_BEFORE_S / hop_s))
    last = [i for i in idx if start <= i <= end]
    before = [i for i in idx if start - reach <= i < start]
    if not before:
        return None

    def st(i):
        return 12 * math.log2(f0[i] / 100.0)
    return statistics.median(st(i) for i in last) - statistics.median(st(i) for i in before)


def sequence_logprob(proc, model, feats, text, lang):
    """Whisper teacher-forced log-probability of the whole text, end of text included."""
    import torch
    tok = proc.tokenizer
    prefix = tok.convert_tokens_to_ids(["<|startoftranscript|>", f"<|{lang}|>", "<|transcribe|>", "<|notimestamps|>"])
    seq = list(prefix) + list(tok(text, add_special_tokens=False).input_ids) + [tok.convert_tokens_to_ids("<|endoftext|>")]
    with torch.no_grad():
        logits = model(input_features=feats, decoder_input_ids=torch.tensor([seq[:-1]], device=feats.device)).logits[0]
    logp = torch.log_softmax(logits.float(), dim=-1)
    return float(sum(logp[k - 1, seq[k]] for k in range(len(prefix), len(seq))))


def whisper_text(text):
    """Whisper writes a leading space before a text that starts with a Latin letter (as qc_v1.term_scores does)."""
    return " " + text if re.match(r"[A-Za-z]", text) else text


def asr_model_id(path):
    cfg = Path(path) / "config.json"
    return {"name": Path(path).name, "config_sha256": hashlib.sha256(cfg.read_bytes()).hexdigest() if cfg.is_file() else None}


def cmd_measure(a):
    import librosa
    import soundfile as sf
    import torch
    from transformers import WhisperForConditionalGeneration, WhisperProcessor
    data = load_set(a.set)
    out = Path(a.out)
    if out.exists():
        raise ValueError(f"{out} exists; give a new --out")
    dev = "cuda" if (a.device == "cuda" and torch.cuda.is_available()) else "cpu"
    proc = WhisperProcessor.from_pretrained(a.asr_model, local_files_only=True)
    model = WhisperForConditionalGeneration.from_pretrained(
        a.asr_model, local_files_only=True, torch_dtype=torch.float16 if dev == "cuda" else torch.float32).to(dev).eval()
    model_id = asr_model_id(a.asr_model)
    rows = []
    for it in data["items"]:
        if it["check"]["method"] not in AUDIO_METHODS:
            continue
        path = next((p for p in (Path(a.audio) / f"{it['id']}{ext}" for ext in (".wav", ".flac")) if p.is_file()), None)
        if path is None:
            print(f"{it['id']}: no audio, left out", file=sys.stderr)
            continue
        y, sr = sf.read(str(path), dtype="float32", always_2d=True)
        y = y.mean(axis=1)
        lang = WHISPER_LANG[it["lang"]]
        y16 = librosa.resample(y, orig_sr=sr, target_sr=16000) if sr != 16000 else y
        feats = proc(y16, sampling_rate=16000, return_tensors="pt").input_features.to(dev, model.dtype)
        with torch.no_grad():
            ids = model.generate(feats, language=lang, task="transcribe")
        hop = int(round(FRAME_S * sr))
        f0, voiced, _ = librosa.pyin(y, fmin=70, fmax=600, sr=sr, hop_length=hop)
        f0 = [float(v) if v == v else 0.0 for v in f0]
        voiced = [bool(v) for v in voiced]
        lift = final_lift_st(f0, voiced, hop / sr)
        row = {"item": it["id"], "arm": a.arm, "set_sha256": data["_sha256"], "tts_text_sha256": text_sha(it),
               "engine": "whisper", "asr_model": model_id, "language": lang,
               "audio_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
               "transcript": proc.batch_decode(ids, skip_special_tokens=True)[0].strip(),
               "speech_seconds": speech_seconds(y, sr), "voiced_seconds": round(voiced_seconds(f0, voiced, hop / sr), 3),
               "final_lift_st": None if lift is None else round(lift, 3)}
        c = it["check"]
        if c["method"] == "forced_choice":
            row["choice_logprob"] = {
                "right": [sequence_logprob(proc, model, feats, whisper_text(t), lang) for t in as_list(c["right"])],
                "wrong": [sequence_logprob(proc, model, feats, whisper_text(t), lang) for t in c["wrong"]]}
        rows.append(row)
    out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    print(f"measured {len(rows)} items -> {out}")
    return 0


def read_jsonl(p):
    return [json.loads(x) for x in Path(p).read_text(encoding="utf-8").splitlines() if x.strip()]


def cmd_check(a):
    out = Path(a.out)
    if out.exists():
        raise ValueError(f"{out} exists; give a new --out")
    if bool(a.gate) != bool(a.gate_candidate):
        raise ValueError("--gate and --gate-candidate go together")
    data = load_set(a.set)
    gate = json.loads(Path(a.gate).read_text(encoding="utf-8")) if a.gate else None
    report = run_check(data, read_jsonl(a.measure), read_jsonl(a.teacher) if a.teacher else None,
                       read_jsonl(a.known_bad) if a.known_bad else None, gate, a.gate_candidate,
                       read_jsonl(a.listen) if a.listen else None, a.allow_uncalibrated)

    def sha(p):
        return hashlib.sha256(Path(p).read_bytes()).hexdigest() if p else None
    report["inputs"] = {"measure_sha256": sha(a.measure), "teacher_sha256": sha(a.teacher), "known_bad_sha256": sha(a.known_bad),
                        "listen_sha256": sha(a.listen), "gate_sha256": sha(a.gate), "allow_uncalibrated": a.allow_uncalibrated,
                        "textnorm_sha256_lf": textnorm.module_sha256()}
    out.write_text(json.dumps(report, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    for x in report["items"]:
        print(f"{x['id']}: {x['verdict']}" + (f" ({x['why']})" if x.get("why") else ""))
    print(f"verdict: {report['verdict']} {report['counts']}")
    return 0 if report["verdict"] == "PASS" else 1


def main(argv=None):
    ap = argparse.ArgumentParser(description="SFT-2 QC regression set (see the module docstring).")
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("measure")
    for k in ("--set", "--arm", "--audio", "--asr-model", "--out"):
        s.add_argument(k, required=True)
    s.add_argument("--device", default="cpu", choices=("cpu", "cuda"))
    s = sub.add_parser("check")
    for k in ("--set", "--measure", "--out"):
        s.add_argument(k, required=True)
    for k in ("--teacher", "--known-bad", "--listen", "--gate", "--gate-candidate"):
        s.add_argument(k)
    s.add_argument("--allow-uncalibrated", action="store_true")
    a = ap.parse_args(argv)
    try:
        return {"measure": cmd_measure, "check": cmd_check}[a.cmd](a)
    except (ValueError, OSError) as e:
        print(f"regress_check: refused: {type(e).__name__}: {e}", file=sys.stderr)
        return 2


def run_main(argv=None):
    """main() with exit code 3 and a traceback for an unexpected error, so it never looks like a FAIL (1)."""
    try:
        return main(argv)
    except Exception:                                 # noqa: BLE001
        import traceback
        traceback.print_exc()
        return 3


if __name__ == "__main__":
    sys.exit(run_main())
