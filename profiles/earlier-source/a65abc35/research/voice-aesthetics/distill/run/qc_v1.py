"""QC v1 for teacher audio (shadow-capable). Subcommands run in the environment that has their dependencies.

  asr    (env with funasr_detach + torch, or transformers for Whisper): transcripts, one file at a time, resumable;
         whisper --force-scores also scores every English word of the source under teacher forcing
  feats  (env with librosa): acoustic proxies from tools/tier_measure.feats plus the syllable estimate
  judge  (stdlib only): combine receipts, jobs, transcripts, SPK-01 cosines, features and (pass 2) the style meter

Rules in judge (v1.2, 2026-11-26: calibrated by the user's listening of edge pilot p1, CLOUD-RUN-PLAN 8.6 and G7):
  Q1       status GENERATED, no cap hit, no clipped samples, articulation rate 2.5-8 syllables/s       -> REJECT
  EDGE-01  silence before the first speech frame > 0.4 s or after the last > 0.6 s, before any trim
           (METRICS EDGE-01, gating in phase B: generation hesitation; proxy detector, P99 - 35 dB)       -> REJECT
  Q2       token error rate (CJK characters and English words, numbers spoken) > 0.15                     -> REJECT
         (1.2.1: on a line with a textnorm readings-table word, English words compare after fold_readings)
  Q-NUM    numeral spans of source and transcript differ after zh_numnorm, for every engine               -> REJECT
  Q8       SPK-01 cosine to the master < 0.70 on clips >= 1.2 s (lock R3.S1 / METRICS 2.3), or no SPK-01  -> REJECT
  Q-TERM   code-mix lines: an English word of the source (letter run of 2+ letters, number words excluded)
           heard by no engine (user 2026-11-22 and 2026-11-26: research words such as epoch drift; filter
           automatically), and with a Whisper teacher-forced score at or below TERM_MISSED_SOFT, or no score.
           An ear-confirmed recogniser alias of TERM_ASR_ALIASES counts as heard only when it occurs more
           often in the transcript than in the source line itself (so 折扣 in the source cannot stand in for
           call)                                                                                          -> FLAG Q-TERM-ALIAS
           Pure English lines are left to Q2's word error rate                                            -> REJECT
           missed, but scored above TERM_MISSED_SOFT: the recogniser, not the teacher, is the likely miss -> FLAG Q-TERM-SOFT
           only words on TERM_ASR_ALLOWLIST (whole words confirmed by ear as recogniser limits; none yet) -> FLAG Q-TERM-ASR
           the summary lists asr_limit_candidates (>= 3 texts, missed in >= half of the Q1-clean clips)
           with their forced scores, for the listener to decide; nothing is downgraded automatically.
           Pilot p1 listening (user 2026-11-26): suggested -4.5 as the soft line, but judged pull (-3.66) a true
           misreading and ablation (-1.74), branch (-4.49), bass (-6.38) and call (-3.54) clear; -3.5 plus the
           aliases bass, branch and call reproduces every judgement the user made.
  Q-TERM-LOW  code-mix lines: lowest Whisper teacher-forced word log-probability below TERM_LOGPROB_FLAG;
           a heard word is never rejected on its score alone (TERM_LOGPROB_REJECT stays None)            -> FLAG
  STYLE    pass 2 only, from style_meter.py apply, on reliable measures: hard limits against the same-text
           baseline (dF0 +-3 st, RR 0.55-1.6, dHFR <= +4 dB, dH12 <= +6 dB, dCPPS >= -3 dB, dHNR >= -6 dB,
           articulation-rate ratio 1/1.3-1.2), or no measurable features                                  -> REJECT
           a reliable style coordinate outside [-1, 1]: the label is clamped (user 2026-11-26: the extremes
           sounded natural; reject only together with a HARD limit or a text or speaker failure)          -> FLAG STYLE:range
           absolute articulation rate outside 3.2-6.2 syllables/s (uncalibrated proxy)                    -> FLAG LIMIT:AR_abs
Every verdict lists its reasons; nothing is silently dropped.

usage:
  python qc_v1.py asr   --items JSONL --out JSONL --engine paraformer --step-source DIR --asr-model DIR
  python qc_v1.py asr   --items JSONL --out JSONL --engine whisper --asr-model DIR [--device cuda] [--force-scores]
  python qc_v1.py feats --items JSONL --out JSONL
  python qc_v1.py judge --jobs JSONL --receipts DIR --asr JSONL [JSONL] --spk JSON --feats JSONL --out DIR [--meter JSONL]
items JSONL lines: {"job_id": ..., "path": ..., "text": ..., "lang": "zh"|"en"}
"""
import argparse
import collections
import json
import re
import sys
import unicodedata
from pathlib import Path

VA = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(VA / "tools"))
sys.path.insert(0, str(VA))
from zh_numnorm import normalize, numeral_spans  # noqa: E402
import textnorm  # noqa: E402

TER_MAX = 0.15
TRANSLIT_EDITS = 3
SPK_MIN, SPK_MIN_SECONDS = 0.70, 1.2
AR_RANGE = (2.5, 8.0)
EDGE_MAX_S = {"head": 0.4, "tail": 0.6}   # METRICS EDGE-01
# 1.2.1 (lock 1.5.0 draft, 2026-11-27): on a line holding a word of the textnorm readings table, Q2's English words are
# compared after textnorm.fold_readings on both sides (the teacher now reads "Read me" for README); every other line is
# judged exactly as under 1.2
QC_VERSION = "1.2.1"


def english_words_of(text, fold):
    return english_terms(textnorm.fold_readings(text) if fold else text)
TERM_ASR_ALLOWLIST = frozenset()   # whole words, only through the lock's change control; the pilot listening added none
TERM_ASR_ALIASES = {"bass": ("base", "贝斯"), "branch": ("brunch",), "call": ("扣",)}   # user's ear, pilot p1 2026-11-26
TERM_ASR_CANDIDATE = {"min_texts": 3, "miss_rate": 0.5}
TERM_MISSED_SOFT = -3.5           # a missed word scored above this is flagged, not rejected (pilot p1 listening)
TERM_LOGPROB_FLAG = -2.0
TERM_LOGPROB_REJECT = None        # heard words are not rejected on their score (pilot p1 listening)
NUMBER_WORDS = frozenset("zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen "
                         "sixteen seventeen eighteen nineteen twenty thirty forty fifty sixty seventy eighty ninety "
                         "hundred thousand million billion first second third half".split())
VARIANTS = {"ok": ("okay",), "okay": ("ok",), "alright": ("allright",), "email": ("mail",)}
VARIANT_CANON = {"okay": "ok", "allright": "alright", "e-mail": "email"}
TAG_RE = re.compile(r"\[[^\[\]]*\]")
TOKEN_RE = re.compile(r"[一-鿿]|[A-Za-z][A-Za-z'\-]*")
WORD_RE = re.compile(r"[A-Za-z][A-Za-z'\-]*")
RUN_RE = re.compile(r"[A-Za-z]+|[0-9]+")


def tokens(text):
    t = unicodedata.normalize("NFKC", normalize(TAG_RE.sub("", text)))
    return [m.group(0).lower() for m in TOKEN_RE.finditer(t)]


def edit_distance(a, b):
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i]
        for j, y in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y)))
        prev = cur
    return prev[-1]


def english_terms(text):
    return [w.lower() for w in WORD_RE.findall(TAG_RE.sub("", text))]


def norm_word(w):
    return re.sub(r"[^a-z0-9]", "", w.lower())


def term_words(text):
    """English words of a source line for Q-TERM: letter runs of 2+ letters ('UTF-8' -> utf, 'GPT-4o' -> gpt),
    number words excluded (numbers are Q-NUM's and Q2's), lower case, first occurrence order."""
    out = []
    for w in RUN_RE.findall(TAG_RE.sub("", text)):
        w = w.lower()
        if w.isalpha() and len(w) >= 2 and w not in NUMBER_WORDS and w not in out:
            out.append(w)
    return out


def hear(word, transcript, source=""):
    """How one transcript heard a source word: "direct" if a transcript letter run equals it (or a listed variant),
    or 2-6 adjacent runs joined do (spelled letters 'P N G', split compounds 'check point'; digits are separate runs,
    so 'UTF-8' and 'mp3' leave utf and mp intact); "alias" if an ear-confirmed recogniser spelling from
    TERM_ASR_ALIASES occurs more often in the transcript than in the source line; otherwise None."""
    transcript = unicodedata.normalize("NFKC", transcript)
    w = word.lower()
    toks = [t.lower() for t in RUN_RE.findall(transcript)]
    targets = {w, *VARIANTS.get(w, ())}
    if any("".join(toks[i:i + n]) in targets for n in range(1, 7) for i in range(len(toks) - n + 1)):
        return "direct"
    src = unicodedata.normalize("NFKC", source)
    src_toks = [t.lower() for t in RUN_RE.findall(src)]
    for a in TERM_ASR_ALIASES.get(w, ()):
        if (toks.count(a.lower()) > src_toks.count(a.lower())) if a.isascii() else (transcript.count(a) > src.count(a)):
            return "alias"
    return None


def heard(word, transcript, source=""):
    return hear(word, transcript, source) is not None


def read_jsonl(p):
    return [json.loads(l) for l in Path(p).read_text(encoding="utf-8").splitlines() if l.strip()]


def term_scores(proc, model, feats, text, lang):
    """Teacher-forced Whisper log-probabilities of the source text; per English word the mean over its tokens.
    Returns {word: logprob}; the lowest score per word when it occurs twice."""
    import torch
    tok = proc.tokenizer
    prefix = tok.convert_tokens_to_ids(["<|startoftranscript|>", f"<|{lang}|>", "<|transcribe|>", "<|notimestamps|>"])
    if text[:1].isascii() and text[:1].isalpha():
        text = " " + text              # Whisper writes " Word" at the start of a line; not before Chinese
    enc = tok(text, add_special_tokens=False, return_offsets_mapping=True)
    ids, offs = enc["input_ids"], enc["offset_mapping"]
    dec = torch.tensor([prefix + ids], device=feats.device)
    with torch.no_grad():
        logits = model(input_features=feats, decoder_input_ids=dec).logits[0].float()
    lp = torch.log_softmax(logits, -1)
    tok_lp = [float(lp[len(prefix) + k - 1, ids[k]]) for k in range(len(ids))]
    out = {}
    for m in re.finditer(r"[A-Za-z]+", text):             # the same word units as term_words
        w = m.group(0).lower()
        if len(w) < 2 or w in NUMBER_WORDS:
            continue
        ks = [k for k, (s, e) in enumerate(offs) if s < m.end() and e > m.start()]
        if ks:
            out[w] = min(out.get(w, 0.0), sum(tok_lp[k] for k in ks) / len(ks))
    return {w: round(v, 4) for w, v in out.items()}


def cmd_asr(a):
    """engine paraformer: offline Paraformer-large (funasr/paraformer-zh) through the vendored funasr_detach, CPU;
    engine whisper: Whisper-large-v3 through transformers, language from the item's lang (zh unless pure English)."""
    import torch
    out = Path(a.out)
    done = {r["job_id"] for r in read_jsonl(out)} if out.exists() else set()
    if a.engine == "paraformer":
        sys.path.insert(0, a.step_source)
        from funasr_detach import AutoModel
        asr = AutoModel(model=a.asr_model, device="cpu", disable_update=True)
        asr.model.to("cpu").eval()

        def run(it):
            with torch.no_grad():
                pred, _ = asr.model.inference(data_in=[str(it["path"])], key=[it["job_id"]], **dict(asr.kwargs, device="cpu"))
            return {"transcript": "".join(p.get("text", "") for p in pred)}
    else:
        import librosa
        from transformers import WhisperForConditionalGeneration, WhisperProcessor
        dev = "cuda" if (a.device == "cuda" and torch.cuda.is_available()) else "cpu"
        proc = WhisperProcessor.from_pretrained(a.asr_model, local_files_only=True)
        if a.force_scores and not getattr(proc.tokenizer, "is_fast", False):
            raise SystemExit("--force-scores needs the fast Whisper tokenizer (tokenizer.json) for word offsets")
        model = WhisperForConditionalGeneration.from_pretrained(a.asr_model, local_files_only=True,
                                                                torch_dtype=torch.float16 if dev == "cuda" else torch.float32).to(dev).eval()

        def run(it):
            y, _ = librosa.load(str(it["path"]), sr=16000, mono=True)
            feats = proc(y, sampling_rate=16000, return_tensors="pt").input_features.to(dev, model.dtype)
            lang = "en" if it.get("lang") == "en" else "zh"
            with torch.no_grad():
                ids = model.generate(feats, language=lang, task="transcribe")
            r = {"transcript": proc.batch_decode(ids, skip_special_tokens=True)[0].strip()}
            src = normalize(TAG_RE.sub("", it["text"]))
            if a.force_scores and term_words(src) and re.search(r"[一-鿿]", src):   # code-mix lines only
                try:
                    r["term_scores"] = term_scores(proc, model, feats, src, lang)
                except Exception as e:  # recorded; the judge then has no score for this clip
                    r["term_scores_error"] = f"{type(e).__name__}: {e}"[:200]
            return r
    with open(out, "a", encoding="utf-8") as f:
        for it in read_jsonl(a.items):
            if it["job_id"] in done:
                continue
            f.write(json.dumps({"job_id": it["job_id"], "engine": a.engine, **run(it)}, ensure_ascii=False) + "\n")
            f.flush()


def cmd_feats(a):
    from render_candidates import text_units
    from tier_measure import feats
    out = Path(a.out)
    done = {r["job_id"] for r in read_jsonl(out)} if out.exists() else set()
    with open(out, "a", encoding="utf-8") as f:
        for it in read_jsonl(a.items):
            if it["job_id"] in done:
                continue
            syl = text_units(normalize(TAG_RE.sub("", it["text"])))["syllables_est"]
            try:
                fe = {k: (float(v) if v is not None else None) for k, v in feats(it["path"], syl).items()}
            except Exception as e:  # recorded; Q1:rate cannot be judged and the meter reports NO_FEATURES
                fe = {"error": f"{type(e).__name__}: {e}"[:200]}
            f.write(json.dumps({"job_id": it["job_id"], "syllables_est": syl, **fe}) + "\n")


def is_code_mix(content):
    return bool(re.search(r"[一-鿿]", TAG_RE.sub("", content)))


def judge(jobs, receipts, asr, spk, feats, meter=None, scores=None, score_errors=0):
    """Pure function so it can be unit-tested; returns (rows, summary, terms).
    asr: {engine: {job_id: transcript}}; scores: {job_id: {word: logprob}}; meter: {job_id: style_meter row}."""
    scores = scores or {}
    rows, reasons = [], collections.Counter()
    stats = collections.defaultdict(lambda: {"texts": set(), "clips": 0, "missed": 0, "alias": 0, "lp_missed": [], "lp_heard": []})
    missed_by_job, alias_by_job = {}, {}
    for jid, j in jobs.items():          # pass over the run first: which English words no engine heard
        trs = {e: m[jid] for e, m in asr.items() if jid in m}
        rec = receipts.get(jid)
        if not trs or rec is None or rec.get("status") != "GENERATED" or not is_code_mix(j["content"]):
            continue
        q1_clean = not rec.get("cap_hit") and not rec.get("clipped_samples")
        missed, via_alias = [], []
        source = TAG_RE.sub("", j["content"])
        for w in term_words(j["content"]):
            modes = [hear(w, tr, source) for tr in trs.values()]
            hit = any(modes)
            if not hit:
                missed.append(w)
            elif "direct" not in modes:
                via_alias.append(w)
            if q1_clean:
                st = stats[w]
                st["texts"].add(j["content"])
                st["clips"] += 1
                st["missed"] += 0 if hit else 1
                st["alias"] += 1 if (hit and "direct" not in modes) else 0
                if w in scores.get(jid, {}):
                    st["lp_heard" if hit else "lp_missed"].append(scores[jid][w])
        missed_by_job[jid] = missed
        alias_by_job[jid] = via_alias
    candidates = sorted(w for w, st in stats.items()
                        if len(st["texts"]) >= TERM_ASR_CANDIDATE["min_texts"]
                        and st["missed"] / st["clips"] >= TERM_ASR_CANDIDATE["miss_rate"])
    for jid, j in jobs.items():
        rec, r = receipts.get(jid), {"job_id": jid, "reject": [], "flag": []}
        f = feats.get(jid)
        if rec is None:
            r["reject"].append("Q1:no_receipt")
        elif rec.get("status") != "GENERATED":
            r["reject"].append("Q1:" + str(rec.get("status")))
        else:
            if rec.get("cap_hit"):
                r["reject"].append("Q1:cap_hit")
            if rec.get("clipped_samples", 0) > 0:
                r["reject"].append("Q1:clipped")
            if f and f.get("ar_syl_s") is not None and not (AR_RANGE[0] <= f["ar_syl_s"] <= AR_RANGE[1]):
                r["reject"].append("Q1:rate")
            for edge, lim in EDGE_MAX_S.items():
                v = (f or {}).get(f"{edge}_silence_s")
                if v is not None and v > lim:
                    r["reject"].append(f"EDGE-01:{edge}")
            trs = {e: m[jid] for e, m in asr.items() if jid in m}
            if not trs:
                r["reject"].append("Q2:no_transcript")
            else:
                # Chinese component: best engine on CJK tokens (numbers spoken); English: best engine on word recall
                src = tokens(j["content"])
                # English words of the normalised source: 1e-4 is read in Chinese, so its "e" is not an English word
                fold = textnorm.has_reading_word(j["content"])          # 1.2.1: README read as "Read me"
                src_zh, src_en = [t for t in src if "一" <= t[0] <= "鿿"], english_words_of(normalize(j["content"]), fold)
                recall = {e: sum(w in set(english_words_of(tr, fold)) for w in src_en) / max(1, len(src_en))
                          for e, tr in trs.items()}
                # an English word the engine missed is usually transliterated into a few CJK characters ("config" -> 康菲格);
                # allow up to TRANSLIT_EDITS edits per missed English word before counting Chinese errors
                ter_zh = {e: max(0, edit_distance(src_zh, [t for t in tokens(tr) if "一" <= t[0] <= "鿿"])
                                 - TRANSLIT_EDITS * round((1 - recall[e]) * len(src_en))) / max(1, len(src_zh))
                          for e, tr in trs.items()}
                best_zh = min(ter_zh, key=lambda e: (ter_zh[e], e))
                best_en = max(recall, key=lambda e: (recall[e], e))
                if src_zh:
                    r["ter"] = round(ter_zh[best_zh], 3)
                    r["ter_engine"] = best_zh
                    if ter_zh[best_zh] > TER_MAX:
                        r["reject"].append("Q2:ter")
                elif src_en:                       # pure English line: word error rate of the best engine
                    def canon(ws):                 # spelling variants and number words do not count (Q-NUM has numbers)
                        return [VARIANT_CANON.get(w, w) for w in ws if w not in NUMBER_WORDS]
                    wer = {e: edit_distance(canon(src_en), canon(english_words_of(tr, fold))) / max(1, len(canon(src_en)))
                           for e, tr in trs.items()}
                    r["ter"] = round(min(wer.values()), 3)
                    if min(wer.values()) > TER_MAX:
                        r["reject"].append("Q2:ter")
                if src_zh and src_en and len(trs) > 1 and best_zh != best_en and recall[best_zh] < recall[best_en]:
                    r["flag"].append("SPLIT_ASR")
                src_num = numeral_spans(TAG_RE.sub("", j["content"]))
                if all(numeral_spans(tr) != src_num for tr in trs.values()):
                    r["reject"].append("Q-NUM")
                missed = missed_by_job.get(jid, [])
                if missed:
                    r["terms_missed"] = missed
                    sc_job = scores.get(jid, {})
                    rest = [w for w in missed if w not in TERM_ASR_ALLOWLIST]
                    soft = [w for w in rest if sc_job.get(w) is not None and sc_job[w] > TERM_MISSED_SOFT]
                    if len(soft) < len(rest):
                        r["reject"].append("Q-TERM")
                    if soft:
                        r["flag"].append("Q-TERM-SOFT")
                        r["terms_soft"] = soft
                    if len(rest) < len(missed):
                        r["flag"].append("Q-TERM-ASR")
                via = alias_by_job.get(jid, [])
                if via:                            # audit trail: heard only through an ear-confirmed alias
                    r["terms_alias"] = via
                    r["flag"].append("Q-TERM-ALIAS")
                sc = scores.get(jid) if src_zh else None
                if sc:
                    w_min = min(sc, key=sc.get)
                    r["term_min_logprob"] = {"word": w_min, "logprob": sc[w_min]}
                    if TERM_LOGPROB_REJECT is not None and sc[w_min] < TERM_LOGPROB_REJECT:
                        r["reject"].append("Q-TERM-LOW")
                    elif sc[w_min] < TERM_LOGPROB_FLAG:
                        r["flag"].append("Q-TERM-LOW")
            s = spk.get(jid)
            if s is None:                      # a red-line check never passes by absence (lock R3.S1)
                r["reject"].append("Q8:no_spk")
            elif s["seconds"] >= SPK_MIN_SECONDS and s["cos"] < SPK_MIN:
                r["reject"].append("Q8:spk")
            if meter is not None:
                m = meter.get(jid)
                if m is None or m.get("status") != "OK":
                    r["reject"].append("STYLE:no_features")
                else:
                    r["reject"].extend(m.get("hard", []))
                    r["flag"].extend(f"STYLE:range:{ax}" for ax in m.get("out_of_range", []))   # label clamped (v1.2)
                    r["flag"].extend(m.get("flags", []))
                    r["coords"] = m["coords"]
        r["accept"] = not r["reject"]
        for x in r["reject"] + r["flag"]:
            reasons[x] += 1
        rows.append(r)
    def med(xs):
        xs = sorted(xs)
        return round((xs[(len(xs) - 1) // 2] + xs[len(xs) // 2]) / 2, 3) if xs else None
    terms = {w: {"texts": len(st["texts"]), "clips": st["clips"], "missed": st["missed"], "alias_hits": st["alias"],
                 "miss_rate": round(st["missed"] / st["clips"], 3), "allowlisted": w in TERM_ASR_ALLOWLIST,
                 "forced_logprob_median_missed": med(st["lp_missed"]), "forced_logprob_median_heard": med(st["lp_heard"])}
             for w, st in sorted(stats.items())}
    summary = {"qc_version": QC_VERSION, "items": len(rows), "accepted": sum(r["accept"] for r in rows), "reasons": dict(reasons),
               "pass": "2 (with style meter)" if meter is not None else "1 (no acoustic limits)",
               "asr_limit_candidates": {w: terms[w] for w in candidates},
               "term_score_errors": score_errors, "clips_with_term_scores": len(scores)}
    return rows, summary, terms


def cmd_judge(a):
    jobs = {j["job_id"]: j for j in read_jsonl(a.jobs)}
    receipts = {}
    for p in Path(a.receipts).glob("worker-*.jsonl"):
        for r in read_jsonl(p):
            receipts[r["job_id"]] = r
    asr, scores, score_errors = collections.defaultdict(dict), {}, 0
    for path in a.asr:
        for r in read_jsonl(path):
            asr[r.get("engine", Path(path).stem)][r["job_id"]] = r["transcript"]
            if r.get("term_scores"):
                scores[r["job_id"]] = r["term_scores"]
            score_errors += 1 if r.get("term_scores_error") else 0
    spk_items = json.loads(Path(a.spk).read_text(encoding="utf-8"))["items"]
    spk = {Path(k).stem: v for k, v in spk_items.items()}
    feats = {r["job_id"]: r for r in read_jsonl(a.feats)}
    meter = {r["job_id"]: r for r in read_jsonl(a.meter)} if a.meter else None
    rows, summary, terms = judge(jobs, receipts, asr, spk, feats, meter, scores, score_errors)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "qc.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    (out / "qc-summary.json").write_text(json.dumps({"summary": summary, "terms": terms}, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=1))


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("asr")
    for k in ("--items", "--out", "--asr-model"):
        s.add_argument(k, required=True)
    s.add_argument("--engine", choices=("paraformer", "whisper"), required=True)
    s.add_argument("--step-source", help="directory holding funasr_detach (paraformer only)")
    s.add_argument("--device", default="cpu", choices=("cpu", "cuda"))
    s.add_argument("--force-scores", action="store_true", help="whisper: teacher-forced word scores for English words")
    s = sub.add_parser("feats")
    for k in ("--items", "--out"):
        s.add_argument(k, required=True)
    s = sub.add_parser("judge")
    for k in ("--jobs", "--receipts", "--spk", "--feats", "--out"):
        s.add_argument(k, required=True)
    s.add_argument("--asr", nargs="+", required=True, help="one transcript file per engine")
    s.add_argument("--meter", help="style_meter.py apply output (pass 2)")
    a = ap.parse_args(argv)
    {"asr": cmd_asr, "feats": cmd_feats, "judge": cmd_judge}[a.cmd](a)


if __name__ == "__main__":
    main()
