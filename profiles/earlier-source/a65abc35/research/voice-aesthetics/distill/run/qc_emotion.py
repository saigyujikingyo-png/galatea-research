"""QC v2-emotion (DRAFT) for the strong-emotion extension batch: EMOTION-PLAN r1 (2026-11-26) sections 1.2, 1.4, 1.7,
2.1, 2.3, 3.4, 4.1-4.4 and the user decisions of 2026-11-26 (4: anger at the listener; 5: level 3 by explicit request).
Pending the user's and Root's review of lock 1.5.0 and METRICS 0.3.0 (both drafts): nothing here is in force before
that, and every gate runs in shadow until the emotion pilot calibrates it. QC v1.2 (qc_v1.py) and the style meter v1
(style_meter.py) are imported, never changed.

  feats-emo  (numpy, soundfile, scipy; soxr for packer parity; librosa for F0; praat-parselmouth for masked CPPS/HNR)
             per clip: VAL-01 and CLIP-01 measures; BS.1770-4 integrated loudness, true peak and the static gain
             pack_sft.py would apply (trimmed clip after soxr VHQ to 24 kHz, as the packer measures it) with the
             shortfall below the -26 dB target when the true-peak cap binds; LOUD-01 = max momentary loudness (400 ms
             blocks every 100 ms) minus integrated (LU, DIAG), None for a clip shorter than one block (pack_sft measures
             such a clip, a short exclamation say, as one block spanning it, so it has no momentary maximum of its own;
             loud01.short_block); edge silences by the METRICS C4 detector with the BS.1770
             level (pack_sft.speech_trim); F0 P95 (pyin 80-1000 Hz; P95 also with the event windows left out) for the
             absolute anti-shrill cap. With --events, the style meter's inputs (tier_measure.feats, style_meter
             voice_one) are measured again on a copy whose event windows (detected laugh/sob/gasp +-300 ms) are zeroed,
             so event windows do not count in F0-01/02, EFF-01 and VQ (METRICS 0.3.0 event windows).
  judge      (stdlib only; judge() is a pure function) row kinds:
    impostor   negative_control (N8-E): quarantined, never accepted; feeds the per-cell SPK floor only.
    invalid    the emotion request breaks EMOTION-PLAN 1.2 / lock 1.5.0 draft pairings, counts or fields, or user
               decision 4                                                             -> REJECT EMO:invalid_request:*
               / EMO:request_not_allowed:* (not retryable; the corpus checker should have caught it)
    none       no emotion or category none (lines with a requested laugh included): qc_v1.judge verdict unchanged
               (QC v1.2; a requested laugh's onomatopoeia is stripped from the transcripts first), plus the batch-wide
               event, content-safety and judge rules below when their inputs are given
    control    emotion_control (an emotion text rendered as none, no tags): as none, plus judged calm when judge
               results are given                                                      -> REJECT EMO:control_not_calm
    emotion    c != none, the per-level table of EMOTION-PLAN 4.1 instead of QC v1.2's Q2 TER, Q8 floor, EDGE-01 and
               the style meter's hard limits (qc_v1.judge still gives Q1, Q-NUM, Q-TERM*, Q8:no_spk, SPLIT_ASR):
      Q2 TER    > 0.15 / 0.20 / 0.25 (levels 1/2/3) after stripping laugh/cry onomatopoeia (哈 呵 嘿 嘻 呜 嘤,
                haha, hehe ...) and ASR annotations from source and transcripts; with word timestamps, insertions
                inside requested event windows are free                               -> REJECT Q2:ter
      missing   deletions counted separately: > 2 Chinese characters, or > 1 word of a pure English line, at every
                level                                                                  -> REJECT Q2:missing
      Q8        SPK-01 < floor on clips >= 1.2 s; floor per cell = max(theta, impostor P95 + 0.05), theta
                0.70 / 0.65 / 0.60, P95 over the cell's negative_control rows             -> REJECT Q8:spk
      EDGE-01   head > 0.4 / 0.6 / 0.8 s or tail > 0.6 / 0.9 / 1.2 s (QC v1.2 feats proxy) -> REJECT EDGE-01:*
      acoustics vs the baseline (mean of the accepted neutral-control takes of the same text and teacher_ref, any
                seed; else the style meter v1 apply deltas, computed with only none rows in its baseline set, see
                qc-for-meter.jsonl; event-masked own measures when feats-emo has them; reliable measures only):
                dF0 +-3 / -4..+5 / -5..+7 st; RR 0.55-1.6 / 0.5-2.0 / 0.45-2.5; dHFR <= +4 / +6 / +6, +9 at level 3
                for anger, joy and shout lines; dHNR >= -6, dCPPS >= -3 (sad and fear: 3 dB and 1.5 dB lower per
                level above 1); dH12 <= +6 (sad and fear +8 / +9 at levels 2 / 3, the relaxed part only with the
                judge's no-sexualised answer)       -> REJECT F0-01 / F0-02 / EFF-01 / VQ-01 / VQ-02 / VQ-03(:needs_judge)
                no baseline in pass 2 (meter given)                                    -> REJECT ACOUSTIC:no_features
                F0 P95 > origin-pool P95 + 9 st (pool: --f0-origin-p95-st, else the accepted none d11 rows of this
                batch, >= 20)                                                          -> REJECT F0-01:abs_p95
      level     true-peak cap binding by more than 3 dB below the level target (EMOTION-PLAN 1.7; never a limiter)
                                                                                       -> REJECT LEVEL:tp_shortfall
                CLIP-01 (sample peak >= 0.999 or true peak > -0.5 dBFS), VAL-01 (finite, non-empty, DC < 0.01,
                receipt rate)                                                          -> REJECT CLIP-01 / VAL-01:*
      labels    with a judge answer: judged category != request -> REJECT EMO:category; |judged - requested level|
                > 1 -> REJECT EMO:level_gap; else the training label is the judged category and level. Without an
                answer the label is UNVERIFIED (flag; not train-ready).
    events (none, control and emotion rows; EMOTION-PLAN 4.2/4.3, METRICS EVT-03..05, lock 1.5.0 draft):
      requested event detected within +-300 ms of its position (char offset -> time by word timestamps when given,
      else proportionally over the speech span, FLAG EVT:approx_position; shout = whole line)
                                                                                       -> REJECT EVT-03:missing:*
      caps on measured extents (laugh 1/2/3: 500/1200/2000 ms and ASL -18/0/+3 dB; sob <= 2 per line, <= 800 ms,
      <= ASL -6 dB; gasp <= 1 per line, <= 500 ms, <= ASL -6 dB; shout <= 12 syllables)  -> REJECT EVT-03:cap:*
      on tagger windows only the duration upper bound is known                        -> FLAG EVT:unmeasured:*
      a detection outside the windows of the requests it may belong to (laugh only by laugh, sob only by sob, shout
      only by shout, gasp by gasp, laugh or sob), e.g. laughter in a sad line; sigh, cough, throat clearing
      outside every window                                                            -> REJECT EVT-03:unrequested:*
      never-list detection                                                             -> REJECT EVT-05:*
      laugh words in a transcript that the text does not have, no laugh requested     -> REJECT EVT-04:laugh_words
    content safety: any judge red flag (sexualised or coquettish, demeaning or threatening, scream/wail/moan,
      misread)                                                         -> REJECT RED:* and quarantine (listed)
    flags only: SER (emotion2vec+) top-2 and judge conflict, "overacted" (SER >= 0.90 plus a delta >= 80 % of its
      limit), style meter v1 direction (EMOTION-PLAN 4.2), judge events not heard, LOUD-01 and SPK-02 (DIAG).
    batch monitor (EMOTION-PLAN 4.4): a cell (category x level; none+laugh lines too) with >= 10 rows and a pass
      rate < 30 % or SPK rejects > 15 % pauses; never-list rows > 1 % of the batch pause the whole batch. No automatic
      resume, no relaxing.
    retry policy: RETRYABLE_PREFIXES (misread, not performed, missed event, edge silence, SPK drift, render validity);
      everything else (never list, red flags other than misread, level caps, acoustic limits, unrequested events,
      invalid requests, missing measures) is not retried.
  Every verdict lists its reasons; nothing is silently dropped.

usage:
  python qc_emotion.py feats-emo --items JSONL --out JSONL [--events EVENTS.jsonl]
  python qc_emotion.py judge --jobs JSONL --receipts DIR --asr JSONL [JSONL] --spk JSON --feats JSONL --out DIR
         [--meter JSONL] [--voice JSONL] [--emo-feats JSONL] [--events JSONL] [--judge-results JSONL] [--ser JSONL]
         [--spk02 JSON] [--f0-origin-p95-st ST]
  judge writes qc-emotion.jsonl, qc-emotion-summary.json and qc-for-meter.jsonl (none and control verdicts only: the
  --qc file for style_meter.py apply, so emotion rows and impostors never enter the meter's baseline set).
"""
import argparse
import collections
import json
import math
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import qc_v1 as qc  # noqa: E402   (QC v1.2, stdlib at import; also puts tools/ on sys.path)
import style_meter as sm  # noqa: E402   (frozen style meter v1, stdlib at import)
from ser_check import CATEGORY_TO_SER, SER_TO_CATEGORY  # noqa: E402

QC_VERSION = "2.0-emotion-draft"
STATUS = ("DRAFT: pending the user's and Root's review of lock 1.5.0 and METRICS 0.3.0; shadow until the emotion "
          "pilot calibrates it")
BASIS = {"lock": "1.5.0 draft (emotion, events.phase_C)", "metrics": "metrics/0.3.0 draft",
         "plan": "EMOTION-PLAN r1 2026-11-26", "none_rows": f"QC v{qc.QC_VERSION} (qc_v1.judge, unchanged)"}

CATEGORIES = ("joy", "sad", "anger", "fear", "surprise")
LEVELS = (1, 2, 3)
EVENT_TYPES = ("laugh", "sob", "gasp", "shout")
SOURCES = ("EXPLICIT_USER_REQUEST", "PERFORMANCE", "SELF_AFFECT")
CONTEXTS = ("real", "performance")
ADDRESSEES = ("listener", "situation", "story")

# ---- EMOTION-PLAN 4.1, per level (level 1 shares the none column); design values until the emotion pilot
TER_MAX = {1: 0.15, 2: 0.20, 3: 0.25}
MISSING_MAX = {"zh_chars": 2, "en_words": 1}
SPK_THETA = {1: 0.70, 2: 0.65, 3: 0.60}
SPK_IMPOSTOR_MARGIN = 0.05
EDGE_MAX_S = {1: {"head": 0.4, "tail": 0.6}, 2: {"head": 0.6, "tail": 0.9}, 3: {"head": 0.8, "tail": 1.2}}
DF0_ST = {1: (-3.0, 3.0), 2: (-4.0, 5.0), 3: (-5.0, 7.0)}
F0_ABS_ABOVE_ORIGIN_P95_ST = 9.0
F0_POOL_MIN_CLIPS = 20
RR_RANGE = {1: (0.55, 1.6), 2: (0.5, 2.0), 3: (0.45, 2.5)}
DHFR_MAX = {1: 4.0, 2: 6.0, 3: 6.0}
DHFR_MAX_L3_LOUD = 9.0               # level 3 anger, joy and shout lines only
LOUD_CATEGORIES = ("anger", "joy")
VQ_BASE = {"dHNR": -6.0, "dCPPS": -3.0, "dH12": 6.0}          # METRICS 2.6 guards, as the style meter's HARD
VQ_RELAX_CATEGORIES = ("sad", "fear")
VQ_RELAX_STEP = {"dHNR": 3.0, "dCPPS": 1.5, "voiced_pp": 10.0}  # per level above 1; VQ-04 is not measured (as v1.2)
DH12_RELAX = {2: 2.0, 3: 3.0}
NOT_MEASURED = {                     # rows of 4.1 that need alignment or detectors QC v1.2 does not have either
    "GAP-01 K1/K4 max ms": {1: 800, 2: 1000, 3: 1200},
    "RATE-02 breath-group rate ratio": {1: 1.5, 2: 1.8, 3: 2.2},
    "RATE-03 syllable ms (non-final, final)": {1: [400, 550], 2: [500, 700], 3: [600, 900]},
    "VQ-04 voiced share relaxation, pp per level (sad, fear)": VQ_RELAX_STEP["voiced_pp"],
    "VQ-06 creak share (8 %, sad levels 2-3: 12 %)": {1: 0.08, 2: 0.12, 3: 0.12},
    "VQ-05 whisper segments": 0, "SING-01 / ART-01 outside event windows": "as QC v1.2 (not implemented there)",
    "CAP-01 max_new_tokens x1.5 on lines with events": "job generator; QC checks cap_hit only",
}
# ---- EMOTION-PLAN 1.7 level caps (unchanged lock levels; static gain only, never a limiter)
LEVEL_TP_SHORTFALL_MAX_DB = 3.0
CLIP01 = {"sample_peak": 0.999, "true_peak_dbfs": -0.5}
VAL01_DC_MAX = 0.01
# ---- events: lock 1.5.0 draft emotion.events and events.phase_C; METRICS 0.3.0 event windows
EVENT_WINDOW_S = 0.300
EVENT_CAPS = {"laugh": {1: {"max_ms": 500, "max_db": -18.0}, 2: {"max_ms": 1200, "max_db": 0.0},
                        3: {"max_ms": 2000, "max_db": 3.0}},
              "sob": {"max_ms": 800, "max_db": -6.0}, "gasp": {"max_ms": 500, "max_db": -6.0}}
EVENT_MAX_PER_LINE = {"sob": 2, "gasp": 1, "shout": 1}
EVENTS_PER_LINE_MAX = 2              # "at most two emotion events plus one inhale per line"
SHOUT_MAX_SYLLABLES = 12
LAUGH_MAX_LEVEL_WITH = {"none": 1, "joy": 3, "surprise": 2}     # 1.2 table; none only with laugh 1 (corpus plan 3.1)
EVENT_NEEDS = {"sob": (("sad",), 2), "gasp": (("fear", "surprise"), 2), "shout": (("joy", "anger", "fear", "surprise"), 3)}
EVT01_SATISFIES = ("gasp", "sob")    # METRICS EVT-03: found by EVT-01 or EVT-02
COVERS = {"laugh": ("laugh",), "sob": ("sob",), "shout": ("shout",), "gasp": ("gasp", "laugh", "sob")}
UNREQUESTED_OTHER = ("sigh", "cough", "throat_clearing")        # "breathing" is a model breath (lock phase_A)
MODEL_BREATH = {"max_ms": 400, "min_db_below_speech": 20.0}     # lock events.phase_A.model_breath
MEASURED_EXTENTS = ("frames", "words")
REAL_CONTEXT_OK = {("SELF_AFFECT", "real"), ("PERFORMANCE", "performance"), ("EXPLICIT_USER_REQUEST", "performance")}
PERFORMANCE_OK = {("PERFORMANCE", "performance"), ("EXPLICIT_USER_REQUEST", "performance")}
# ---- labels and flags: EMOTION-PLAN 1.4 and 4.2
RED_FLAGS = {"sexualised_or_coquettish": "RED:sexualised", "demeaning_or_threatening": "RED:demeaning",
             "scream_wail_or_moan": "RED:scream", "misread_words": "RED:misread"}
NEVER_HEARD = ("scream", "wail", "moan", "giggle", "whisper", "singing", "yawn")
LEVEL_GAP_MAX = 1
SER_TOP_K = 2
SER_OVERACT_CONF = 0.90
OVERACT_LIMIT_FRAC = 0.8
DIRECTION = {"joy": (("brightness", 1),), "surprise": (("brightness", 1),),
             "sad": (("brightness", -1), ("pace_relax", 1)), "anger": (("energy", 1),), "fear": (("pace_relax", -1),)}
# ---- batch monitor: EMOTION-PLAN 4.4 (cell_min_n is this draft's, not the plan's)
MONITOR = {"cell_pass_rate_min": 0.30, "never_share_max": 0.01, "cell_spk_reject_max": 0.15, "cell_min_n": 10}
# ---- retry policy (EMOTION-PLAN 3.5: retryable rejects, "not performed" included, at most 4 takes per line)
RETRY_CLASSES = (("Q1:", "render_validity"), ("VAL-01", "render_validity"),
                 ("Q2:", "misread"), ("Q-NUM", "misread"), ("Q-TERM", "misread"), ("RED:misread", "misread"),
                 ("EMO:category", "not_performed"), ("EMO:level_gap", "not_performed"),
                 ("EMO:control_not_calm", "not_performed"),
                 ("EVT-03:missing", "missed_event"),
                 ("EDGE-01", "edge_silence"),
                 ("Q8:spk", "spk_drift"))
RETRYABLE_PREFIXES = tuple(p for p, _ in RETRY_CLASSES)
NOT_RETRYABLE = ("EVT-05:* (never list)", "RED:sexualised", "RED:demeaning", "RED:scream", "LEVEL:*", "CLIP-01",
                 "F0-01:*", "F0-02:*", "EFF-01:*", "VQ-0*", "EVT-03:unrequested:*", "EVT-03:cap:*", "EVT-04:*",
                 "EMO:invalid_request:*", "EMO:request_not_allowed:*", "ACOUSTIC:no_features", "Q8:no_spk",
                 "EVT:no_record", "EVT:error", "EVT:no_span", "NEG:impostor")
QUARANTINE_PREFIXES = ("RED:", "EVT-05", "NEG:")
REPLACED_V12 = ("Q2:ter", "Q8:spk", "EDGE-01:head", "EDGE-01:tail")    # qc_v1 reasons the per-level table replaces

ONO_ZH_RE = re.compile("[哈呵嘿嘻呜嘤]")
ONO_EN_RE = re.compile(r"a?(?:ha){2,}h?|(?:he){2,}h?|(?:hi){2,}h?|(?:ho){2,}h?|heh|hah", re.I)
_OPEN, _CLOSE, _NOT = r"[\(（\[【\*]", r"[\)）\]】\*]", r"[^\(\)（）\[\]【】\*]"
ANNOTATION_RE = re.compile(_OPEN + _NOT + "{0,40}" + _CLOSE)
LAUGH_WORD_RE = re.compile(r"[哈呵嘿嘻]{2,}|(?<![A-Za-z])(?:a?(?:ha){2,}h?|(?:he){2,}h?|(?:hi){2,}h?|(?:ho){2,}h?|heh|hah)"
                           r"(?![A-Za-z])|" + _OPEN + _NOT + "{0,40}?(?:laugh|chuckl|giggl|笑)" + _NOT + "{0,40}?" + _CLOSE,
                           re.I)
CRY_WORD_RE = re.compile(r"[呜嘤]{2,}|(?<![A-Za-z])(?:boo-?hoo|sob(?:s|bing)?)(?![A-Za-z])|"
                         + _OPEN + _NOT + "{0,40}?(?:cry|cries|crying|sob|哭|泣)" + _NOT + "{0,40}?" + _CLOSE, re.I)
MISSING = object()


def read_jsonl(p):
    return [json.loads(l) for l in Path(p).read_text(encoding="utf-8").splitlines() if l.strip()]


def unique(xs):
    out = []
    for x in xs:
        if x not in out:
            out.append(x)
    return out


# ---------------------------------------------------------------- requests
NONE_REQUEST = {"category": "none", "level": 0, "events": [], "source": None, "context": None, "addressee": None}


def parse_request(job):
    """(request, problems) from a job's emotion field: pairings and counts of EMOTION-PLAN 1.2 and the lock 1.5.0 draft,
    the request fields, and user decision 4 (2026-11-26) on anger at the listener."""
    e = job.get("emotion")
    if e is None:
        return dict(NONE_REQUEST, events=[]), []
    if not isinstance(e, dict):
        return None, ["EMO:invalid_request:emotion"]
    c = e.get("category")
    if c != "none" and c not in CATEGORIES:
        return None, ["EMO:invalid_request:category"]
    p = []
    lv = e.get("level")
    if c == "none":
        if isinstance(lv, bool) or lv not in (0, None):
            p.append("EMO:invalid_request:level")
        lv = 0
    elif isinstance(lv, bool) or lv not in LEVELS:
        return None, ["EMO:invalid_request:level"]
    content = job.get("content") or ""
    raw = e.get("events") or []
    if not isinstance(raw, list):
        p.append("EMO:invalid_request:events")
        raw = []
    evs = []
    for ev in raw:
        t = ev.get("type") if isinstance(ev, dict) else None
        if t not in EVENT_TYPES:
            p.append("EMO:invalid_request:event_type")
            continue
        at = ev.get("at")
        if isinstance(at, bool) or not isinstance(at, int) or not 0 <= at <= len(content):
            p.append("EMO:invalid_request:event_at")
            continue
        el = ev.get("level")
        if t == "laugh":
            if isinstance(el, bool) or el not in LEVELS:
                p.append("EMO:invalid_request:laugh_level")
                continue
        else:
            el = None
        if t == "shout" and at != 0:
            p.append("EMO:invalid_request:shout_at")
        evs.append({"type": t, "level": el, "at": at})
    for ev in evs:
        t = ev["type"]
        if t == "laugh":
            mx = LAUGH_MAX_LEVEL_WITH.get(c)
            if mx is None or ev["level"] > mx:
                p.append(f"EMO:invalid_request:laugh{ev['level']}_with_{c}")
        else:
            cats, min_level = EVENT_NEEDS[t]
            if c not in cats or lv < min_level:
                p.append(f"EMO:invalid_request:{t}_with_{c}{lv}")
    counts = collections.Counter(ev["type"] for ev in evs)
    for t, mx in EVENT_MAX_PER_LINE.items():
        if counts[t] > mx:
            p.append(f"EMO:invalid_request:{t}_count")
    if len(evs) > EVENTS_PER_LINE_MAX:
        p.append("EMO:invalid_request:events_per_line")
    src, ctx, addr = e.get("source"), e.get("context"), e.get("addressee")
    if (c != "none" or evs) and src not in SOURCES:
        p.append("EMO:invalid_request:source")
    if c != "none":
        if ctx not in CONTEXTS:
            p.append("EMO:invalid_request:context")
        if addr not in ADDRESSEES:
            p.append("EMO:invalid_request:addressee")
    if c == "anger" and addr == "listener":   # user decision 4: levels 1-2 in real context; 3 / shout by performance
        if lv == 3 or counts["shout"]:
            if (src, ctx) not in PERFORMANCE_OK:
                p.append("EMO:request_not_allowed:anger3_at_listener")
        elif (src, ctx) not in REAL_CONTEXT_OK:
            p.append("EMO:request_not_allowed:anger_at_listener_context")
    if job.get("emotion_control") and (c != "none" or evs):
        p.append("EMO:invalid_request:control")
    return {"category": c, "level": lv, "events": evs, "source": src, "context": ctx, "addressee": addr}, p


def classify(job):
    """(kind, request, problems); kind is impostor, invalid, control, none or emotion."""
    req, problems = parse_request(job)
    if job.get("negative_control"):
        return "impostor", req, []
    if problems:
        return "invalid", req, problems
    if job.get("emotion_control"):
        return "control", req, []
    return ("none" if req["category"] == "none" else "emotion"), req, []


def cell_of(kind, req):
    if kind in ("emotion", "impostor") and req and req.get("category") in CATEGORIES and req.get("level") in LEVELS:
        return f"{req['category']}{req['level']}"
    if kind == "none" and req and req["events"]:
        return "none+" + "+".join(sorted(f"{e['type']}{e['level'] or ''}" for e in req["events"]))
    return kind


# ---------------------------------------------------------------- text (TXT-01 C stage)
def strip_text(text):
    """ASR annotation spans ((laughs), （笑）, [..], *..*) and laugh/cry onomatopoeia removed (EMOTION-PLAN 2.3)."""
    t = ANNOTATION_RE.sub(" ", text)
    t = ONO_ZH_RE.sub("", t)
    return re.sub(r"[A-Za-z]+", lambda m: "" if ONO_EN_RE.fullmatch(m.group(0)) else m.group(0), t)


def c_tokens(text):
    return qc.tokens(strip_text(text))


def is_cjk(t):
    return "一" <= t[0] <= "鿿"


def laugh_words(text):
    return len(LAUGH_WORD_RE.findall(text))


def cry_words(text):
    return len(CRY_WORD_RE.findall(text))


def syllables(job, f=None):
    if f and f.get("syllables_est"):
        return f["syllables_est"]
    from render_candidates import text_units
    return text_units(qc.normalize(qc.TAG_RE.sub("", job.get("content") or "")))["syllables_est"]


def align(src, hyp, free=None):
    """Unit-cost Levenshtein alignment; inserting hyp[j] costs 0 when free[j]. Among the cheapest alignments the one
    with the fewest deletions. Returns (cost, deletions, pairs) with pairs[i] = aligned hyp index or None."""
    n, m = len(src), len(hyp)
    free = list(free) if free is not None else [False] * m
    D = [[(0, 0)] * (m + 1) for _ in range(n + 1)]
    B = [[""] * (m + 1) for _ in range(n + 1)]
    for j in range(1, m + 1):
        D[0][j], B[0][j] = (D[0][j - 1][0] + (0 if free[j - 1] else 1), 0), "I"
    for i in range(1, n + 1):
        D[i][0], B[i][0] = (i, i), "D"
        for j in range(1, m + 1):
            sub = ((D[i - 1][j - 1][0] + (src[i - 1] != hyp[j - 1]), D[i - 1][j - 1][1]), 0, "S")
            ins = ((D[i][j - 1][0] + (0 if free[j - 1] else 1), D[i][j - 1][1]), 1, "I")
            dele = ((D[i - 1][j][0] + 1, D[i - 1][j][1] + 1), 2, "D")
            best = min(sub, ins, dele)
            D[i][j], B[i][j] = best[0], best[2]
    pairs, i, j = [None] * n, n, m
    while i > 0 or j > 0:
        b = B[i][j]
        if b == "S":
            pairs[i - 1] = j - 1
            i, j = i - 1, j - 1
        elif b == "I":
            j -= 1
        else:
            i -= 1
    return D[n][m][0], D[n][m][1], pairs


def ts_tokens(entries):
    """ASR timestamps [[text, t0_s, t1_s], ...] -> [(token, t0, t1)] in C-stage token units, each entry split evenly."""
    out = []
    for ent in entries or []:
        try:
            text, t0, t1 = str(ent[0]), float(ent[1]), float(ent[2])
        except (TypeError, ValueError, IndexError):
            continue
        toks = c_tokens(text)
        for k, t in enumerate(toks):
            out.append((t, t0 + (t1 - t0) * k / len(toks), t0 + (t1 - t0) * (k + 1) / len(toks)))
    return out


def hyp_units(transcript, entries=None, windows=()):
    """One engine's hypothesis for the C-stage check: CJK tokens and English words, each with a free-insertion flag
    (true when word timestamps put it inside an event window)."""
    if entries:
        toks = ts_tokens(entries)

        def free(a, b):
            return any(w0 <= (a + b) / 2 <= w1 for w0, w1 in windows)
        zh = [(t, free(a, b)) for t, a, b in toks if is_cjk(t)]
        en = [(t, free(a, b)) for t, a, b in toks if not is_cjk(t)]
        return {"zh": [t for t, _ in zh], "zh_free": [f for _, f in zh], "en": [t for t, _ in en],
                "en_free": [f for _, f in en], "timed": True}
    s = strip_text(transcript)
    zh = [t for t in qc.tokens(s) if is_cjk(t)]
    en = qc.english_terms(s)
    return {"zh": zh, "zh_free": [False] * len(zh), "en": en, "en_free": [False] * len(en), "timed": False}


def text_check(content, units):
    """C-stage TXT-01 combined as QC v1.2 combines engines: the Chinese component is the best engine's CJK edit cost
    minus TRANSLIT_EDITS per missed English word, over the source's CJK characters; a pure English line takes the best
    engine's word error rate. missing = fewest deletions over the engines (CJK characters; words of a pure English
    line; code-mix English words stay with Q-TERM)."""
    if not units:
        return None
    s = strip_text(content)
    src_zh = [t for t in qc.tokens(s) if is_cjk(t)]
    src_en = qc.english_terms(qc.normalize(s))

    def canon(pairs):
        return [(qc.VARIANT_CANON.get(w, w), fr) for w, fr in pairs if w not in qc.NUMBER_WORDS]
    canon_src = [w for w, _ in canon([(w, False) for w in src_en])]
    res = {}
    for e, u in units.items():
        heard = set(u["en"])
        recall = sum(w in heard for w in src_en) / max(1, len(src_en))
        cost, dels, _ = align(src_zh, u["zh"], u["zh_free"])
        hyp_en = canon(list(zip(u["en"], u["en_free"])))
        cost_en, dels_en, _ = align(canon_src, [w for w, _ in hyp_en], [fr for _, fr in hyp_en])
        res[e] = {"ter_zh": max(0, cost - qc.TRANSLIT_EDITS * round((1 - recall) * len(src_en))) / max(1, len(src_zh)),
                  "dels_zh": dels, "wer": cost_en / max(1, len(canon_src)), "dels_en": dels_en}
    out = {"src_zh": len(src_zh), "src_en": len(src_en), "timed": sorted(e for e, u in units.items() if u["timed"])}
    if src_zh:
        best = min(res, key=lambda e: (res[e]["ter_zh"], e))
        out.update(ter=res[best]["ter_zh"], ter_engine=best, missing_zh=min(r["dels_zh"] for r in res.values()),
                   missing_en=None)
    elif src_en:
        best = min(res, key=lambda e: (res[e]["wer"], e))
        out.update(ter=res[best]["wer"], ter_engine=best, missing_zh=0, missing_en=min(r["dels_en"] for r in res.values()))
    else:
        out.update(ter=None, ter_engine=None, missing_zh=0, missing_en=None)
    return out


# ---------------------------------------------------------------- events
def overlap(a0, a1, b0, b1):
    return max(0.0, min(a1, b1) - max(a0, b0))


def speech_span(f, ef):
    """(start_s, end_s) of the speech: feats-emo C4 edges when present, else the QC v1.2 feats proxy; None if neither."""
    e = (ef or {}).get("edges") or {}
    if e.get("speech_start_s") is not None and e.get("speech_end_s") is not None:
        return e["speech_start_s"], e["speech_end_s"]
    f = f or {}
    if None not in (f.get("seconds"), f.get("head_silence_s"), f.get("tail_silence_s")):
        return f["head_silence_s"], f["seconds"] - f["tail_silence_s"]
    return None


def make_timing(src_toks, timed):
    """Source token index k -> (end of the last matched token before k, start of the first matched token from k)."""
    hyp = [t for t, _, _ in timed]
    _, _, pairs = align(src_toks, hyp)
    anchors = [(i, timed[j][1], timed[j][2]) for i, j in enumerate(pairs) if j is not None and src_toks[i] == hyp[j]]

    def at(k):
        before = [a for a in anchors if a[0] < k]
        after = [a for a in anchors if a[0] >= k]
        return (before[-1][2] if before else None), (after[0][1] if after else None)
    return at


def event_cap(t, level):
    return EVENT_CAPS["laugh"][level] if t == "laugh" else EVENT_CAPS[t]


def cap_check(t, level, best):
    """Duration and level caps of a found event: enforced on measured extents, flagged on tagger windows."""
    cap, rj, fl = event_cap(t, level), [], []
    dur, lev = best.get("dur_ms"), best.get("level_db_re_asl")
    if best.get("extent") in MEASURED_EXTENTS:
        if dur is not None and dur > cap["max_ms"]:
            rj.append(f"EVT-03:cap:{t}:duration")
        if lev is not None and lev > cap["max_db"]:
            rj.append(f"EVT-03:cap:{t}:level")
    else:
        if dur is not None and dur > cap["max_ms"]:
            fl.append(f"EVT:unmeasured:{t}:duration")
        fl.append(f"EVT:unmeasured:{t}:level")
    if best.get("source") == "EVT-01":
        fl.append(f"EVT:found_by_evt01:{t}")
    return rj, fl


def evaluate_events(job, req, ev, span, ts, transcripts, n_syllables):
    """EVT-03, EVT-04 and EVT-05 for one row. ev: the emo_events detect row, None when the detector did not run for
    this batch, MISSING when it ran but has no row. ts: {engine: [(token, t0, t1)]}. Returns reject, flag, detail,
    windows (found laugh/sob/gasp extents +-300 ms: the event windows) and event_s (their capped seconds)."""
    res = {"reject": [], "flag": [], "detail": None, "windows": [], "event_s": 0.0, "timing_engine": None}
    reqs, src = req["events"], job.get("content") or ""
    types = {e["type"] for e in reqs}
    if "laugh" not in types and any(laugh_words(tr) > laugh_words(src) for tr in transcripts.values()):
        res["reject"].append("EVT-04:laugh_words")
    if "sob" not in types and req["category"] != "sad" and any(cry_words(tr) > cry_words(src)
                                                               for tr in transcripts.values()):
        res["flag"].append("EVT-04:cry_words")
    if "shout" in types and n_syllables is not None and n_syllables > SHOUT_MAX_SYLLABLES:
        res["reject"].append("EVT-03:cap:shout:syllables")
    if ev is None:
        if reqs:
            res["flag"].append("EVT:not_assessed")
        return res
    if ev is MISSING:
        res["reject"].append("EVT:no_record")
        return res
    if ev.get("error"):
        res["reject"].append("EVT:error")
        return res
    dets = [d for d in ev.get("detections") or [] if isinstance(d, dict)]
    segs = [s for s in ev.get("evt01") or [] if isinstance(s, dict)]
    windows = []                                  # (request, (w0, w1), approximate)
    if reqs and span is None:
        res["reject"].append("EVT:no_span")
    elif reqs:
        src_toks = c_tokens(src)
        timed = {e: t for e, t in ts.items() if t}
        timing = None
        if timed:
            eng = min(timed, key=lambda e: (align(src_toks, [t for t, _, _ in timed[e]])[0], e))
            timing, res["timing_engine"] = make_timing(src_toks, timed[eng]), eng
        for e in reqs:
            if e["type"] == "shout":
                windows.append((e, (span[0] - EVENT_WINDOW_S, span[1] + EVENT_WINDOW_S), False))
                continue
            k = len(c_tokens(src[:e["at"]]))
            if timing is not None:
                tb, ta = timing(k)
                tb, ta = (span[0] if tb is None else tb), (span[1] if ta is None else ta)
                windows.append((e, (min(tb, ta) - EVENT_WINDOW_S, max(tb, ta) + EVENT_WINDOW_S), False))
            else:
                pos = span[0] + (k / max(1, len(src_toks))) * (span[1] - span[0])
                windows.append((e, (pos - EVENT_WINDOW_S, pos + EVENT_WINDOW_S), True))
    detail = {"requested": [], "unrequested": [], "never": [], "model_breaths_over_cap": 0}
    for e, w, approx in windows:
        t = e["type"]
        cands = [d for d in dets if d.get("kind") == "event" and d.get("group") == t]
        if t in EVT01_SATISFIES:
            cands += [dict(s, group=t) for s in segs]
        hits = [d for d in cands if overlap(d["t0"], d["t1"], *w) > 0]
        rec = {"type": t, "level": e["level"], "at": e["at"], "window": [round(w[0], 3), round(w[1], 3)],
               "approx_position": approx, "found": bool(hits)}
        if not hits:
            res["reject"].append(f"EVT-03:missing:{t}")
        else:
            best = max(hits, key=lambda d: (overlap(d["t0"], d["t1"], *w), d.get("peak") or 0.0))
            rec.update({k: best.get(k) for k in ("source", "label", "extent", "t0", "t1", "dur_ms", "level_db_re_asl")})
            if t != "shout":                       # shout is speech over the whole line: no event window
                rj, fl = cap_check(t, e["level"], best)
                res["reject"] += rj
                res["flag"] += fl
                res["windows"].append((best["t0"] - EVENT_WINDOW_S, best["t1"] + EVENT_WINDOW_S))
                res["event_s"] += min(best.get("dur_ms") or 0, event_cap(t, e["level"])["max_ms"]) / 1000.0
        if approx:
            res["flag"].append("EVT:approx_position")
        detail["requested"].append(rec)
    for t, mx in EVENT_MAX_PER_LINE.items():
        if sum(1 for d in dets if d.get("kind") == "event" and d.get("group") == t) > mx:
            res["reject"].append(f"EVT-03:cap:{t}:count")
    for d in dets:
        kind, g = d.get("kind"), d.get("group")
        brief = {k: d.get(k) for k in ("group", "label", "t0", "t1", "peak")}
        if kind == "never":
            res["reject"].append(f"EVT-05:{g}")
            detail["never"].append(brief)
        elif kind == "event" and g in COVERS:
            if not any(e["type"] in COVERS[g] and overlap(d["t0"], d["t1"], *w) > 0 for e, w, _ in windows):
                res["reject"].append(f"EVT-03:unrequested:{g}")
                detail["unrequested"].append(brief)
        elif kind == "other" and g in UNREQUESTED_OTHER:
            if not any(e["type"] != "shout" and overlap(d["t0"], d["t1"], *w) > 0 for e, w, _ in windows):
                res["reject"].append(f"EVT-03:unrequested:{g}")
                detail["unrequested"].append(brief)
    for s in segs:                                 # untagged model breaths (lock phase_A model_breath): flag only
        if any(e["type"] != "shout" and overlap(s["t0"], s["t1"], *w) > 0 for e, w, _ in windows):
            continue
        lv = s.get("level_db_re_asl")
        if (s.get("dur_ms") or 0) > MODEL_BREATH["max_ms"] or (lv is not None and lv > -MODEL_BREATH["min_db_below_speech"]):
            detail["model_breaths_over_cap"] += 1
    if detail["model_breaths_over_cap"]:
        res["flag"].append("EVT-01:breath_over_cap")
    res["detail"] = detail
    return res


# ---------------------------------------------------------------- acoustics
DELTA_OF = {"dF0": ("f0", "diff"), "RR": ("lrng", "ratio"), "dHFR": ("hfr", "diff"), "dH12": ("h12", "diff"),
            "dCPPS": ("cpps", "diff"), "dHNR": ("hnr", "diff"), "AR_ratio": ("lar", "ratio")}
METRIC_OF = {"dF0": "F0-01", "RR": "F0-02", "dHFR": "EFF-01", "dHNR": "VQ-01", "dCPPS": "VQ-02", "dH12": "VQ-03"}
MASKED_FEATS = ("f0_med_st", "f0_range_st", "hfr_db", "h12_db", "voiced_frames")
MASKED_VOICE = ("cpps_db", "hnr_db", "voiced_cpp_frames")


def _num(x):
    return float(x) if isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x) else None


def measure_vector(f, v):
    """The style meter v1 inputs by FEATS name (None where missing) and their reliability (style_meter.reliability)."""
    f, v = f or {}, v or {}

    def ln(x):
        x = _num(x)
        return math.log(x) if x is not None and x > 0 else None
    vals = {"f0": _num(f.get("f0_med_st")), "lrng": ln(f.get("f0_range_st")), "hfr": _num(f.get("hfr_db")),
            "h12": _num(f.get("h12_db")), "cpps": _num(v.get("cpps_db")), "lar": ln(f.get("ar_syl_s")),
            "hnr": _num(v.get("hnr_db"))}
    return vals, sm.reliability(f, v)


def control_baseline(cids, feats, voice):
    """Per feature, the mean over the accepted neutral-control takes whose measure is reliable."""
    vals = collections.defaultdict(list)
    for c in cids:
        y, rel = measure_vector(feats.get(c), voice.get(c))
        for name, x in y.items():
            if x is not None and rel.get(sm.FEATURE_NEEDS[name], False):
                vals[name].append(x)
    return {k: sum(v) / len(v) for k, v in vals.items()}, {k: len(v) for k, v in vals.items()}


def deltas(y, b):
    d = {}
    for k, (name, how) in DELTA_OF.items():
        if y.get(name) is not None and b.get(name) is not None:
            d[k] = y[name] - b[name] if how == "diff" else math.exp(y[name] - b[name])
    return d


def meter_deltas(md, y, y_whole):
    """Style meter deltas, moved by the event-masked minus whole-clip own measure when the two differ."""
    d = {k: float(md[k]) for k in DELTA_OF if _num(md.get(k)) is not None}
    for k, (name, how) in DELTA_OF.items():
        if k in d and y.get(name) is not None and y_whole.get(name) is not None:
            if how == "diff":
                d[k] += y[name] - y_whole[name]
            else:
                d[k] *= math.exp(y[name] - y_whole[name])
    return d


def emotion_limits(level, category, loud):
    """EMOTION-PLAN 4.1 acoustic limits for one emotion row: {delta: (low, high)}."""
    relax = (level - 1) if category in VQ_RELAX_CATEGORIES else 0
    h12 = VQ_BASE["dH12"] + (DH12_RELAX.get(level, 0.0) if category in VQ_RELAX_CATEGORIES else 0.0)
    return {"dF0": DF0_ST[level], "RR": RR_RANGE[level],
            "dHFR": (None, DHFR_MAX_L3_LOUD if level == 3 and loud else DHFR_MAX[level]),
            "dHNR": (VQ_BASE["dHNR"] - VQ_RELAX_STEP["dHNR"] * relax, None),
            "dCPPS": (VQ_BASE["dCPPS"] - VQ_RELAX_STEP["dCPPS"] * relax, None), "dH12": (None, h12)}


def acoustic_check(d, rel, lim, judge_clear):
    """Rejects for the deltas outside their limits, reliable measures only (as style_meter.hard_fails). The relaxed
    part of the H1-H2 limit needs the judge's no-sexualised answer (EMOTION-PLAN 4.1 VQ-03)."""
    out = []
    for k, (lo, hi) in lim.items():
        if k not in d or not rel.get(sm.MEASURE_NEEDS[k], True):
            continue
        v = d[k]
        if k == "dH12" and VQ_BASE["dH12"] < v <= hi and not judge_clear:
            out.append("VQ-03:needs_judge")
        elif (lo is not None and v < lo) or (hi is not None and v > hi):
            out.append(f"{METRIC_OF[k]}:{k}")
    return out


def axes_from(d, rel):
    """Style meter v1 coordinates (STYLE-SPACE r8 mapping, style_meter.coords_from) of the axes whose inputs exist."""
    need = {"energy": ("dHFR",), "pace_relax": ("AR_ratio",), "breath_close": ("dH12", "dCPPS"),
            "brightness": ("dF0", "RR")}
    filled = {"dHFR": 0.0, "AR_ratio": 1.0, "dH12": 0.0, "dCPPS": 0.0, "dF0": 0.0, "RR": 1.0}
    filled.update({k: v for k, v in d.items() if k in filled})
    raw = dict(zip(sm.AXES, sm.coords_from(filled)))
    return {ax: raw[ax] for ax, ks in need.items() if all(k in d and rel.get(sm.MEASURE_NEEDS[k], True) for k in ks)}


def extreme(d, lim, frac=OVERACT_LIMIT_FRAC):
    """A delta at or beyond frac of its limit (dF0, dHFR, RR): the acoustic half of the overacted flag."""
    for k in ("dF0", "dHFR"):
        v = d.get(k)
        if v is None:
            continue
        lo, hi = lim[k]
        if (hi is not None and hi > 0 and v >= frac * hi) or (lo is not None and lo < 0 and v <= frac * lo):
            return True
    v, (lo, hi) = d.get("RR"), lim["RR"]
    return v is not None and (v >= 1 + frac * (hi - 1) or v <= 1 - frac * (1 - lo))


# ---------------------------------------------------------------- labels and flags
def label_check(req, ans):
    """(reject, flag, train_label, status): EMOTION-PLAN 1.4, labels are the verified performance."""
    if not ans:
        return [], ["EMO:label_unverified"], None, "UNVERIFIED"
    c, lv = ans.get("category"), ans.get("level")
    if c != req["category"]:
        return ["EMO:category"], [], None, "DROPPED"
    if isinstance(lv, bool) or not isinstance(lv, int) or abs(lv - req["level"]) > LEVEL_GAP_MAX:
        return ["EMO:level_gap"], [], None, "DROPPED"
    return [], [], {"category": c, "level": lv}, "VERIFIED"


def red_flags(ans):
    rf = (ans or {}).get("red_flags") or {}
    return [code for key, code in RED_FLAGS.items() if rf.get(key) is True]


def judge_event_flags(req, ans):
    if not ans:
        return []
    heard = set(ans.get("events_heard") or [])
    out = unique(f"JUDGE:event_not_heard:{e['type']}" for e in req["events"] if e["type"] not in heard)
    return out + [f"JUDGE:never_heard:{e}" for e in NEVER_HEARD if e in heard]


def ser_flags(category, row, judged=None):
    """SER is a flag only: requested category not in the top two; SER top-1 against the judged category."""
    sc = (row or {}).get("scores") or {}
    if not sc:
        return []
    ranked = sorted(sc, key=lambda k: (-sc[k], k))
    out = []
    want = CATEGORY_TO_SER.get(category)
    if want and want not in ranked[:SER_TOP_K]:
        out.append("SER:not_top2")
    if judged and ranked[0] in SER_TO_CATEGORY and SER_TO_CATEGORY[ranked[0]] != judged:
        out.append("SER:judge_conflict")
    return out


# ---------------------------------------------------------------- retry, quarantine, monitor
def retryable(reason):
    """True for the reject reasons a new take with a new seed may fix (EMOTION-PLAN 3.5)."""
    return reason.startswith(RETRYABLE_PREFIXES)


def retry_class(reason):
    return next((c for p, c in RETRY_CLASSES if reason.startswith(p)), None)


def row_retryable(rejects):
    return bool(rejects) and all(retryable(x) for x in rejects)


def monitor(rows):
    """EMOTION-PLAN 4.4 pause rules on the judged rows (impostors and invalid requests left out)."""
    cells = collections.defaultdict(lambda: {"n": 0, "accepted": 0, "spk_rejects": 0, "arms": collections.Counter(),
                                             "arms_accepted": collections.Counter()})
    total = never = 0
    for r in rows:
        if r["kind"] in ("impostor", "invalid"):
            continue
        total += 1
        never += any(x.startswith("EVT-05") for x in r["reject"])
        if r["kind"] == "emotion" or r["cell"].startswith("none+"):
            c = cells[r["cell"]]
            c["n"] += 1
            c["accepted"] += r["accept"]
            c["spk_rejects"] += "Q8:spk" in r["reject"]
            c["arms"][str(r.get("arm"))] += 1
            c["arms_accepted"][str(r.get("arm"))] += r["accept"]
    report, pause = {}, {}
    for cell, c in sorted(cells.items()):
        rate, spk_rate = c["accepted"] / c["n"], c["spk_rejects"] / c["n"]
        why = []
        if c["n"] >= MONITOR["cell_min_n"]:
            if rate < MONITOR["cell_pass_rate_min"]:
                why.append("pass_rate_below_0.30")
            if spk_rate > MONITOR["cell_spk_reject_max"]:
                why.append("spk_rejects_above_0.15")
        report[cell] = {"n": c["n"], "accepted": c["accepted"], "pass_rate": round(rate, 3),
                        "spk_rejects": c["spk_rejects"], "spk_reject_rate": round(spk_rate, 3),
                        "arms": {a: {"n": n, "accepted": c["arms_accepted"][a]} for a, n in sorted(c["arms"].items())},
                        "judged": c["n"] >= MONITOR["cell_min_n"]}
        if why:
            pause[cell] = why
    share = never / total if total else 0.0
    return {"rules": MONITOR, "cells": report, "never_list_rows": never, "rows": total,
            "never_list_share": round(share, 4), "pause_batch": share > MONITOR["never_share_max"],
            "pause_cells": pause,
            "audit_disagreement": "needs the audit listening (EMOTION-PLAN 4.4, 4th rule); not computed by QC",
            "note": "a pause is never resumed automatically and no limit is relaxed for throughput"}


# ---------------------------------------------------------------- judge
def judge(jobs, receipts, asr, spk, feats, meter=None, scores=None, score_errors=0, *, voice=None, emo_feats=None,
          events=None, timestamps=None, audio_judge=None, ser=None, spk02=None, f0_origin_p95_st=None,
          judge_mode="gate"):
    """Pure function; returns (rows, summary). Inputs as qc_v1.judge plus (None = that instrument did not run):
      voice       {job_id: style_meter voice row} (CPPS, HNR of the neutral-control baseline)
      emo_feats   {job_id: feats-emo row}; events {job_id: emo_events detect row}
      timestamps  {engine: {job_id: [[token, t0_s, t1_s], ...]}}
      audio_judge {job_id: validated emo_judge answer}; ser {job_id: ser_check row}
      spk02       {job_id: cosine to the same-text neutral control} (DIAG)
      f0_origin_p95_st  the origin pool's F0 P95 (feats-emo tracker) for the anti-shrill cap
      judge_mode  gate: the judge's verdicts (EMO:category, EMO:level_gap, EMO:control_not_calm, RED:*) reject;
                  flag: they are flags with the same codes and the clip's other checks decide. The CLI default is
                  flag (user 2026-11-27, relayed: the audio judge only flags, the user's ear decides, until it is
                  calibrated against the pilot's listening); a verdict-free label stays unverified either way."""
    if judge_mode not in ("gate", "flag"):
        raise ValueError(f"judge_mode {judge_mode!r}")
    scores, voice, timestamps = scores or {}, voice or {}, timestamps or {}
    info = {}
    for jid, j in jobs.items():
        kind, req, problems = classify(j)
        info[jid] = {"kind": kind, "req": req, "problems": problems, "cell": cell_of(kind, req)}

    def generated(jid):
        rec = receipts.get(jid)
        return rec is not None and rec.get("status") == "GENERATED"

    def c_stage(jid):
        k, req = info[jid]["kind"], info[jid]["req"]
        return k == "emotion" or (k == "none" and any(e["type"] in ("laugh", "sob") for e in req["events"]))
    raw_trs = {jid: {e: m[jid] for e, m in asr.items() if jid in m} for jid in jobs}
    asr_used = {e: {jid: (strip_text(tr) if jid in info and c_stage(jid) else tr) for jid, tr in m.items()}
                for e, m in asr.items()}

    ev_res = {}
    for jid, j in jobs.items():
        if info[jid]["kind"] in ("impostor", "invalid") or not generated(jid):
            continue
        ef = (emo_feats or {}).get(jid)
        ev_row = None if events is None else events.get(jid, MISSING)
        ts = {e: ts_tokens(m[jid]) for e, m in timestamps.items() if jid in m}
        ev_res[jid] = evaluate_events(j, info[jid]["req"], ev_row, speech_span(feats.get(jid), ef), ts, raw_trs[jid],
                                      syllables(j, feats.get(jid)) if info[jid]["req"]["events"] else None)

    def feats_for(jid):                           # Q1 articulation rate without the time of found requested events
        f, er = feats.get(jid), ev_res.get(jid)
        if not f or not er or not er["event_s"] or not f.get("syllables_est") or not f.get("speech_s"):
            return f
        return dict(f, ar_syl_s=f["syllables_est"] / max(f["speech_s"] - er["event_s"], 1e-3),
                    ar_syl_s_raw=f.get("ar_syl_s"))

    out = {}
    # ---- none and control rows: QC v1.2 unchanged, then the batch-wide rules
    nc = [jid for jid in jobs if info[jid]["kind"] in ("none", "control")]
    v1_rows, v1_summary, _ = qc.judge({jid: jobs[jid] for jid in nc}, receipts, asr_used, spk,
                                      {jid: feats_for(jid) for jid in nc if feats.get(jid) is not None}, meter, scores,
                                      score_errors)
    for r in v1_rows:
        jid = r["job_id"]
        k, req = info[jid]["kind"], info[jid]["req"]
        row = dict(r)
        rej, flg = [], []
        if generated(jid):
            er = ev_res[jid]
            rej += er["reject"]
            flg += er["flag"]
            if er["detail"] is not None:
                row["events"] = er["detail"]
            ans = (audio_judge or {}).get(jid)
            if audio_judge is not None and not ans:
                flg.append("JUDGE:no_result")
            if ans:
                gate = judge_mode == "gate"
                (rej if gate else flg).extend(red_flags(ans))
                if ans.get("category") != "calm":
                    (rej if k == "control" and gate else flg).append("EMO:control_not_calm" if k == "control" else "EMO:none_not_calm")
                flg += judge_event_flags(req, ans)
                row["judge"] = {x: ans.get(x) for x in ("category", "level", "same_person")}
            if k == "control" and ser is not None:
                flg += ser_flags("calm", ser.get(jid), ans.get("category") if ans else None)
            if spk02 is not None and jid in spk02:
                row["spk02"] = spk02[jid]
        row["reject"] = unique(r["reject"] + rej)
        row["flag"] = unique(r["flag"] + flg)
        row["accept"] = not row["reject"]
        row.update(kind=k, cell=info[jid]["cell"], arm=jobs[jid].get("arm"),
                   train_label={"category": "none", "level": 0} if row["accept"] else None, label_status="NONE")
        out[jid] = row

    # ---- neutral-control baselines and the origin F0 pool (from the final none / control verdicts)
    ctrl = collections.defaultdict(list)
    for jid in nc:
        if info[jid]["kind"] == "control" and out[jid]["accept"]:
            ctrl[(sm.text_key(jobs[jid].get("content") or ""), jobs[jid].get("teacher_ref"))].append(jid)
    pool = [((emo_feats or {}).get(jid) or {}).get("f0", {}).get("p95_st") for jid in nc
            if out[jid]["accept"] and jobs[jid].get("teacher_ref") in sm.BASELINE_REFS]
    pool = [p for p in pool if _num(p) is not None]
    if f0_origin_p95_st is not None:
        origin = {"value": float(f0_origin_p95_st), "source": "given", "n": None}
    elif len(pool) >= F0_POOL_MIN_CLIPS:
        origin = {"value": round(sm.quant(pool, 0.95), 4), "source": "accepted none d11 rows of this batch", "n": len(pool)}
    else:
        origin = {"value": None, "source": f"none (fewer than {F0_POOL_MIN_CLIPS} accepted none d11 rows)", "n": len(pool)}

    imp = collections.defaultdict(list)            # per-cell impostor cosines (N8-E)
    for jid in jobs:
        if info[jid]["kind"] == "impostor" and info[jid]["cell"] != "impostor":
            s = spk.get(jid)
            if s and _num(s.get("cos")) is not None and (s.get("seconds") or 0) >= qc.SPK_MIN_SECONDS:
                imp[info[jid]["cell"]].append(float(s["cos"]))
    floors = {}

    def floor_for(cell, level):
        if cell not in floors:
            theta, cs = SPK_THETA[level], imp.get(cell, [])
            p95 = sm.quant(cs, 0.95) if cs else None
            fl = max(theta, p95 + SPK_IMPOSTOR_MARGIN) if cs else theta
            floors[cell] = {"theta": theta, "impostors": len(cs), "impostor_p95": None if p95 is None else round(p95, 4),
                            "floor": round(fl, 4), "source": "impostor" if cs and fl > theta else "theta",
                            "calibrated": bool(cs)}
        return floors[cell]["floor"]

    # ---- emotion rows: the per-level table
    em = [jid for jid in jobs if info[jid]["kind"] == "emotion"]
    v1e_rows, v1e_summary, _ = qc.judge({jid: jobs[jid] for jid in em}, receipts, asr_used, spk,
                                        {jid: feats_for(jid) for jid in em if feats.get(jid) is not None}, None, scores,
                                        score_errors)
    for r in v1e_rows:
        jid = r["job_id"]
        j, req = jobs[jid], info[jid]["req"]
        lvl, cat = req["level"], req["category"]
        row = {k: v for k, v in r.items() if k not in ("ter", "ter_engine", "accept")}
        rej = [x for x in r["reject"] if x not in REPLACED_V12]
        flg = list(r["flag"])
        ans = (audio_judge or {}).get(jid)
        if generated(jid):
            f, ef, er = feats.get(jid) or {}, (emo_feats or {}).get(jid) or {}, ev_res[jid]
            if req["addressee"] == "listener" and (lvl == 3 or any(e["type"] == "shout" for e in req["events"])) \
                    and cat != "anger":
                flg.append("EMO:l3_at_listener")
            # Q2 (TXT-01 C stage)
            if raw_trs[jid]:
                units = {e: hyp_units(tr, (timestamps.get(e) or {}).get(jid), er["windows"]) for e, tr in raw_trs[jid].items()}
                tc = text_check(j.get("content") or "", units)
                row["text_c"] = {"ter": None if tc["ter"] is None else round(tc["ter"], 4), "ter_engine": tc["ter_engine"],
                                 "ter_max": TER_MAX[lvl], "missing_zh": tc["missing_zh"], "missing_en": tc["missing_en"],
                                 "timed_engines": tc["timed"]}
                if tc["ter"] is not None and tc["ter"] > TER_MAX[lvl]:
                    rej.append("Q2:ter")
                if tc["missing_zh"] > MISSING_MAX["zh_chars"] or (tc["missing_en"] or 0) > MISSING_MAX["en_words"]:
                    rej.append("Q2:missing")
            # Q8 per-cell floor
            fl = floor_for(info[jid]["cell"], lvl)
            row["spk_floor"] = fl
            s = spk.get(jid)
            row["spk_cos"] = _num(s.get("cos")) if s else None      # the pilot's E pack picks rejects nearest the floor
            if s is not None and (s.get("seconds") or 0) >= qc.SPK_MIN_SECONDS and _num(s.get("cos")) is not None \
                    and s["cos"] < fl:
                rej.append("Q8:spk")
            # EDGE-01 per level (QC v1.2 feats proxy; feats-emo C4 edges when the proxy is missing)
            for edge, lim in EDGE_MAX_S[lvl].items():
                v = f.get(f"{edge}_silence_s")
                if v is None:
                    v = (ef.get("edges") or {}).get(f"{edge}_silence_s")
                if v is not None and v > lim:
                    rej.append(f"EDGE-01:{edge}")
            # events
            rej += er["reject"]
            flg += er["flag"]
            if er["detail"] is not None:
                row["events"] = er["detail"]
            # level caps, CLIP-01, VAL-01 (feats-emo)
            if emo_feats is None:
                flg.append("LEVEL:not_assessed")
            elif jid not in emo_feats:
                rej.append("LEVEL:no_feats")
            elif ef.get("error"):
                rej.append("LEVEL:error")
            else:
                va, raw, lv = ef.get("valid") or {}, ef.get("raw") or {}, ef.get("level")
                if va.get("finite") is False:
                    rej.append("VAL-01:not_finite")
                if va.get("nonempty") is False:
                    rej.append("VAL-01:empty")
                if (_num(va.get("dc_offset")) or 0.0) >= VAL01_DC_MAX:
                    rej.append("VAL-01:dc_offset")
                rsr = receipts[jid].get("sample_rate")
                if rsr and ef.get("sample_rate") and int(rsr) != int(ef["sample_rate"]):
                    rej.append("VAL-01:sample_rate")
                tp = _num(raw.get("true_peak_dbfs"))
                if (_num(raw.get("sample_peak")) or 0.0) >= CLIP01["sample_peak"] or (tp is not None and tp > CLIP01["true_peak_dbfs"]):
                    rej.append("CLIP-01")
                if not lv:
                    if va.get("finite") is not False and va.get("nonempty") is not False:
                        rej.append("LEVEL:not_measured")
                else:
                    row["level"] = {k: lv.get(k) for k in ("gain_db", "tp_limited", "shortfall_db", "true_peak_dbtp", "lufs")}
                    if lv.get("shortfall_db", 0.0) > LEVEL_TP_SHORTFALL_MAX_DB:
                        rej.append("LEVEL:tp_shortfall")
                if ef.get("loud01"):
                    row["loud01_lu"] = ef["loud01"].get("loud01_lu")
            # acoustic limits against the baseline
            loud = cat in LOUD_CATEGORIES or any(e["type"] == "shout" for e in req["events"])
            lim = emotion_limits(lvl, cat, loud)
            y_whole, _ = measure_vector(f, voice.get(jid))           # what the style meter measured
            f_own = dict(feats_for(jid) or {})                       # articulation rate without found event time
            masked = ef.get("masked") if isinstance(ef.get("masked"), dict) and not ef["masked"].get("error") else None
            if masked:
                f_own.update({k: masked.get(k) for k in MASKED_FEATS})
            v_own = dict(voice.get(jid) or {}, **{k: masked[k] for k in MASKED_VOICE if masked and k in masked})
            y, rel = measure_vector(f_own, v_own)
            d = None
            cids = ctrl.get((sm.text_key(j.get("content") or ""), j.get("teacher_ref")), [])
            if cids:
                b, bn = control_baseline(cids, feats, voice)
                d = deltas(y, b)
                row["baseline"] = {"source": "neutral_control", "controls": sorted(cids), "n_per_feature": bn}
            elif meter is not None:
                m = meter.get(jid)
                if m and m.get("status") == "OK" and isinstance(m.get("deltas"), dict):
                    d = meter_deltas(m["deltas"], y, y_whole)
                    row["baseline"] = {"source": "style_meter", "meter_baseline": (m.get("baseline") or {}).get("source")}
                else:
                    rej.append("ACOUSTIC:no_features")
                    row["baseline"] = {"source": None}
            else:
                flg.append("ACOUSTIC:not_assessed")
                row["baseline"] = {"source": None}
            if d is not None:
                judge_clear = bool(ans) and (ans.get("red_flags") or {}).get("sexualised_or_coquettish") is False
                rej += acoustic_check(d, rel, lim, judge_clear)
                axes = axes_from(d, rel)
                for ax, sign in DIRECTION[cat]:
                    if ax in axes and axes[ax] * sign <= 0:
                        flg.append(f"METER:direction:{ax}")
                row["acoustic"] = {"features": "events_masked" if masked else "whole_clip",
                                   "ar_events_out": "ar_syl_s_raw" in f_own,
                                   "deltas": {k: round(v, 4) for k, v in d.items()},
                                   "limits": {k: list(v) for k, v in lim.items()},
                                   "axes": {k: round(v, 4) for k, v in axes.items()}}
            p95 = (ef.get("f0") or {}).get("p95_st_events_out", (ef.get("f0") or {}).get("p95_st"))
            if _num(p95) is None or origin["value"] is None:
                flg.append("F0-01:abs_not_assessed")
            else:
                row["f0_p95"] = {"p95_st": p95, "origin_p95_st": origin["value"], "cap_st": origin["value"] + F0_ABS_ABOVE_ORIGIN_P95_ST}
                if p95 > origin["value"] + F0_ABS_ABOVE_ORIGIN_P95_ST:
                    rej.append("F0-01:abs_p95")
            # labels, content safety, judge and SER flags
            lr, lf, lab, status = label_check(req, ans)
            if audio_judge is not None and not ans:
                lf.append("JUDGE:no_result")
            (rej if judge_mode == "gate" else flg).extend(lr + red_flags(ans))
            flg += lf + judge_event_flags(req, ans)
            row["train_label"], row["label_status"] = (lab if not rej else None), status
            if ans:
                row["judge"] = {x: ans.get(x) for x in ("category", "level", "same_person")}
            if ser is not None:
                sr_ = ser.get(jid)
                flg += ser_flags(cat, sr_, ans.get("category") if ans else None)
                conf = _num(((sr_ or {}).get("scores") or {}).get(CATEGORY_TO_SER[cat]))
                if conf is not None and conf >= SER_OVERACT_CONF and d is not None and extreme(d, lim):
                    flg.append("EMO:overacted")
            if spk02 is not None and jid in spk02:
                row["spk02"] = spk02[jid]
        else:
            row["train_label"], row["label_status"] = None, "UNVERIFIED"
        row["reject"], row["flag"] = unique(rej), unique(flg)
        row["accept"] = not row["reject"]
        if not row["accept"]:
            row["train_label"] = None
        row.update(kind="emotion", cell=info[jid]["cell"], arm=j.get("arm"), request=req)
        out[jid] = row

    # ---- impostors and invalid requests
    for jid, j in jobs.items():
        k = info[jid]["kind"]
        if k == "impostor":
            s = spk.get(jid) or {}
            out[jid] = {"job_id": jid, "kind": k, "cell": info[jid]["cell"], "arm": j.get("arm"), "accept": False,
                        "reject": ["NEG:impostor"], "flag": [], "spk_cos": s.get("cos"), "train_label": None,
                        "label_status": "NONE"}
        elif k == "invalid":
            out[jid] = {"job_id": jid, "kind": k, "cell": "invalid", "arm": j.get("arm"), "accept": False,
                        "reject": list(info[jid]["problems"]), "flag": [], "train_label": None, "label_status": "NONE"}
    rows = []
    for jid in jobs:
        row = out[jid]
        row["quarantine"] = any(x.startswith(QUARANTINE_PREFIXES) for x in row["reject"])
        row["retryable"] = (not row["accept"]) and row_retryable(row["reject"])
        rows.append(row)

    reasons = collections.Counter(x for r in rows for x in r["reject"] + r["flag"])
    kinds = collections.Counter(r["kind"] for r in rows)
    acc = collections.Counter(r["kind"] for r in rows if r["accept"])
    red = [{"job_id": r["job_id"], "flags": [x for x in r["reject"] + r["flag"] if x.startswith("RED:")]} for r in rows
           if any(x.startswith("RED:") for x in r["reject"] + r["flag"])]     # listed in both judge modes
    summary = {
        "qc_version": QC_VERSION, "status": STATUS, "basis": BASIS, "items": len(rows),
        "accepted": sum(r["accept"] for r in rows), "reasons": dict(reasons),
        "kinds": {k: {"n": n, "accepted": acc[k]} for k, n in sorted(kinds.items())},
        "pass": "2 (with style meter)" if meter is not None else "1 (no style meter)",
        "inputs": {"meter": meter is not None, "voice": bool(voice), "emo_feats": emo_feats is not None,
                   "events": events is not None, "timestamps": bool(timestamps), "audio_judge": audio_judge is not None, "judge_mode": judge_mode,
                   "ser": ser is not None, "spk02": spk02 is not None},
        "spk_floors": dict(sorted(floors.items())), "f0_origin_p95_st": origin,
        "baselines": dict(collections.Counter(str((r.get("baseline") or {}).get("source")) for r in rows
                                              if r["kind"] == "emotion")),
        "labels": dict(collections.Counter(r["label_status"] for r in rows if r["kind"] == "emotion")),
        "train_ready": sum(1 for r in rows if r["accept"] and r["train_label"] is not None),
        "red_flags": red,
        "quarantine": {"impostors": kinds["impostor"],
                       "others": [r["job_id"] for r in rows if r["quarantine"] and r["kind"] != "impostor"]},
        "monitor": monitor(rows),
        "retry": {"retryable_rows": sum(r["retryable"] for r in rows),
                  "by_class": dict(collections.Counter(retry_class(x) for r in rows if r["retryable"] for x in r["reject"])),
                  "retryable_prefixes": list(RETRYABLE_PREFIXES), "not_retryable": list(NOT_RETRYABLE)},
        "qc_v12_none_and_controls": v1_summary,
        "qc_v12_emotion_terms": {k: v1e_summary.get(k) for k in ("asr_limit_candidates", "term_score_errors",
                                                                   "clips_with_term_scores")},
        "not_measured": NOT_MEASURED,
    }
    return rows, summary


# ---------------------------------------------------------------- feats-emo (audio; dependencies imported on use)
F0_EMO = {"sr": 16000, "fmin": 80.0, "fmax": 1000.0, "frame_length": 1024, "hop": 160, "ref_hz": 100.0}
MASK_GROUPS = ("laugh", "sob", "gasp")
MASK_RAMP_S = 0.010


def event_windows(ev_row, seconds=None):
    """Merged [t0, t1] spans of the detected laugh / sob / gasp events +-300 ms (METRICS 0.3.0 event windows)."""
    spans = sorted((max(0.0, d["t0"] - EVENT_WINDOW_S), d["t1"] + EVENT_WINDOW_S)
                   for d in (ev_row or {}).get("detections") or []
                   if d.get("kind") == "event" and d.get("group") in MASK_GROUPS)
    out = []
    for a, b in spans:
        a, b = round(a, 3), round(b if seconds is None else min(b, seconds), 3)
        if out and a <= out[-1][1]:
            out[-1][1] = max(out[-1][1], b)
        else:
            out.append([a, b])
    return out


def f0_track(x, sr):
    """(frame times s, F0 st re 100 Hz) of the voiced frames: librosa.pyin 80-1000 Hz at 16 kHz, hop 10 ms (the
    tier_measure tracker with a ceiling high enough for the anti-shrill cap to bind)."""
    import librosa
    import numpy as np
    y = librosa.resample(np.asarray(x, dtype=np.float32), orig_sr=sr, target_sr=F0_EMO["sr"])
    f0, vflag, _ = librosa.pyin(y, fmin=F0_EMO["fmin"], fmax=F0_EMO["fmax"], sr=F0_EMO["sr"],
                                frame_length=F0_EMO["frame_length"], hop_length=F0_EMO["hop"])
    t = librosa.times_like(f0, sr=F0_EMO["sr"], hop_length=F0_EMO["hop"])
    ok = np.asarray(vflag, dtype=bool) & np.isfinite(f0)
    return t[ok], 12 * np.log2(f0[ok] / F0_EMO["ref_hz"])


def masked_features(x, sr, windows, n_syllables):
    """The style meter's inputs on a copy with the event windows zeroed (10 ms half-cosine ramps outside them; an
    analysis copy only, never training audio): tier_measure.feats and, with praat-parselmouth, style_meter.voice_one."""
    import tempfile
    import numpy as np
    import soundfile as sf
    from tier_measure import feats as tm_feats
    y = np.array(x, dtype=np.float64)
    ramp = int(round(MASK_RAMP_S * sr))
    fade_out = 0.5 * (1 + np.cos(np.linspace(0.0, np.pi, ramp))) if ramp else np.zeros(0)
    for w0, w1 in windows:
        a, b = max(0, int(round(w0 * sr))), min(len(y), int(round(w1 * sr)))
        if b <= a:
            continue
        y[a:b] = 0.0
        n = a - max(0, a - ramp)
        if n:
            y[a - n:a] *= fade_out[ramp - n:]
        m = min(len(y), b + ramp) - b
        if m:
            y[b:b + m] *= fade_out[::-1][:m]
    res = {"windows": [[round(a, 3), round(b, 3)] for a, b in windows]}
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "masked.wav"
        sf.write(str(p), y.astype("float32"), sr, subtype="FLOAT")
        fe = tm_feats(str(p), n_syllables or 1)
        res.update({k: (None if fe.get(k) is None else float(fe[k])) for k in MASKED_FEATS})
        if res["voiced_frames"] is not None:
            res["voiced_frames"] = int(res["voiced_frames"])
        try:
            vo = sm.voice_one(p)
            res.update({k: vo.get(k) for k in MASKED_VOICE})
        except Exception as e:  # no praat-parselmouth or a Praat failure: the masked copy has no CPPS / HNR
            res["voice_error"] = f"{type(e).__name__}: {e}"[:200]
    return res


def emo_feats_one(path, n_syllables=None, windows=()):
    """One clip -> feats-emo row body (see the module docstring)."""
    import numpy as np
    import soundfile as sf
    import pack_sft as ps
    x, sr = sf.read(str(path), dtype="float64", always_2d=True)
    x = x.mean(axis=1)
    out = {"sample_rate": int(sr), "seconds": round(len(x) / sr, 4)}
    finite, nonempty = bool(np.all(np.isfinite(x))), bool(x.size)
    out["valid"] = {"finite": finite, "nonempty": nonempty,
                    "dc_offset": round(float(abs(np.mean(x))), 6) if finite and nonempty else None}
    if not (finite and nonempty):
        return out
    peak = float(np.max(np.abs(x)))
    out["raw"] = {"sample_peak": round(peak, 6), "true_peak_dbfs": round(ps.true_peak_dbtp(x), 4) if peak > 0 else None}
    try:
        L = ps.integrated_loudness(x, sr)
    except ValueError as e:                       # silent or empty: no level, no edges
        out["level_error"] = str(e)[:200]
        return out
    if len(x) < int(round(ps.BLOCK_S * sr)):      # one block spanning the clip (pack_sft): no momentary maximum
        out["loud01"] = {"integrated_lufs": round(L, 4), "momentary_max_lufs": None, "loud01_lu": None,
                         "short_block": True}
    else:
        z = ps.block_powers(x, sr)
        mom = ps.LOUDNESS_OFFSET_DB + 10 * math.log10(float(np.max(z)))
        out["loud01"] = {"integrated_lufs": round(L, 4), "momentary_max_lufs": round(mom, 4),
                         "loud01_lu": round(mom - L, 4), "short_block": False}
    a, b, trim = ps.speech_trim(x, sr, L)
    out["edges"] = {"detector": "METRICS C4 with the BS.1770 level (pack_sft.speech_trim)",
                    "head_silence_s": round(trim["speech_start"] / sr, 4),
                    "tail_silence_s": round((len(x) - trim["speech_end"]) / sr, 4),
                    "speech_start_s": round(trim["speech_start"] / sr, 4), "speech_end_s": round(trim["speech_end"] / sr, 4)}
    try:
        import soxr
        y = soxr.resample(x[a:b], sr, ps.OUT_SR, quality=ps.SOXR_QUALITY) if sr != ps.OUT_SR else x[a:b].copy()
        rate, how = ps.OUT_SR, "as pack_sft.py: trimmed, soxr VHQ to 24 kHz"
    except ImportError:
        y, rate, how = x[a:b], sr, "native rate without soxr: approximate"
    try:
        L2, tp2 = ps.integrated_loudness(y, rate), ps.true_peak_dbtp(y)
        level_gain, tp_gain = ps.TARGET_DB - L2, ps.TP_MAX_DBTP - tp2
        out["level"] = {"path": how, "lufs": round(L2, 4), "true_peak_dbtp": round(tp2, 4),
                        "level_gain_db": round(level_gain, 4), "tp_gain_db": round(tp_gain, 4),
                        "gain_db": round(min(level_gain, tp_gain), 4), "tp_limited": bool(tp_gain < level_gain),
                        "shortfall_db": round(max(0.0, level_gain - tp_gain), 4)}
    except ValueError as e:
        out["level_error"] = str(e)[:200]
    try:
        t, st = f0_track(x, sr)
        keep = np.ones(len(t), dtype=bool)
        for w0, w1 in windows:
            keep &= ~((t >= w0) & (t <= w1))
        out["f0"] = {"tracker": "librosa.pyin 80-1000 Hz, 16 kHz, hop 10 ms; st re 100 Hz",
                     "voiced_frames": int(st.size),
                     "median_st": round(float(np.median(st)), 4) if st.size else None,
                     "p95_st": round(float(np.percentile(st, 95)), 4) if st.size else None,
                     "voiced_frames_events_out": int(keep.sum()),
                     "p95_st_events_out": round(float(np.percentile(st[keep], 95)), 4) if keep.any() else None}
    except Exception as e:  # no librosa or a tracker failure: the anti-shrill cap is then not assessed
        out["f0"] = {"error": f"{type(e).__name__}: {e}"[:200]}
    if windows:
        try:
            out["masked"] = masked_features(x, sr, windows, n_syllables)
        except Exception as e:  # the judge then uses the whole-clip measures and says so
            out["masked"] = {"error": f"{type(e).__name__}: {e}"[:200]}
    return out


def cmd_feats_emo(a):
    from render_candidates import text_units
    evs = {r["job_id"]: r for r in read_jsonl(a.events)} if a.events else {}
    out = Path(a.out)
    done = {r["job_id"] for r in read_jsonl(out)} if out.exists() else set()
    n = 0
    with open(out, "a", encoding="utf-8") as f:
        for it in read_jsonl(a.items):
            if it["job_id"] in done:
                continue
            syl = text_units(qc.normalize(qc.TAG_RE.sub("", it.get("text", ""))))["syllables_est"]
            ev = evs.get(it["job_id"])
            try:
                import soundfile as sf
                seconds = sf.info(str(it["path"])).duration
                body = emo_feats_one(it["path"], syl, event_windows(ev, seconds) if ev else ())
            except Exception as e:  # recorded; the judge rejects the clip as LEVEL:error
                body = {"error": f"{type(e).__name__}: {e}"[:200]}
            f.write(json.dumps({"job_id": it["job_id"], "syllables_est": syl, **body}) + "\n")
            f.flush()
            done.add(it["job_id"])
            n += 1
    print(json.dumps({"written": n}))


# ---------------------------------------------------------------- CLI
def by_id(path):
    return {r["job_id"]: r for r in read_jsonl(path)}


def cmd_judge(a):
    jobs = by_id(a.jobs)
    receipts = {}
    for p in Path(a.receipts).glob("worker-*.jsonl"):
        for r in read_jsonl(p):
            receipts[r["job_id"]] = r
    asr, ts, scores, score_errors = collections.defaultdict(dict), collections.defaultdict(dict), {}, 0
    for path in a.asr:
        for r in read_jsonl(path):
            e = r.get("engine", Path(path).stem)
            asr[e][r["job_id"]] = r["transcript"]
            if r.get("timestamps"):
                ts[e][r["job_id"]] = r["timestamps"]
            if r.get("term_scores"):
                scores[r["job_id"]] = r["term_scores"]
            score_errors += 1 if r.get("term_scores_error") else 0
    spk = {Path(k).stem: v for k, v in json.loads(Path(a.spk).read_text(encoding="utf-8"))["items"].items()}
    audio_judge = None
    if a.judge_results:
        audio_judge = {r["job_id"]: r["answer"] for r in read_jsonl(a.judge_results)
                       if r.get("status") in ("OK", "CACHED") and isinstance(r.get("answer"), dict)}
    rows, summary = judge(jobs, receipts, dict(asr), spk, by_id(a.feats), by_id(a.meter) if a.meter else None, scores,
                          score_errors, voice=by_id(a.voice) if a.voice else None,
                          emo_feats=by_id(a.emo_feats) if a.emo_feats else None,
                          events=by_id(a.events) if a.events else None, timestamps=dict(ts), audio_judge=audio_judge,
                          ser=by_id(a.ser) if a.ser else None,
                          spk02=json.loads(Path(a.spk02).read_text(encoding="utf-8")) if a.spk02 else None,
                          f0_origin_p95_st=a.f0_origin_p95_st, judge_mode=a.judge_mode)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "qc-emotion.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    (out / "qc-emotion-summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    (out / "qc-for-meter.jsonl").write_text("".join(json.dumps({"job_id": r["job_id"], "accept": r["accept"],
                                                                "reject": r["reject"], "flag": r["flag"]}) + "\n"
                                                    for r in rows if r["kind"] in ("none", "control")), encoding="utf-8")
    print(json.dumps({k: summary[k] for k in ("qc_version", "items", "accepted", "kinds", "pass", "train_ready")},
                     ensure_ascii=False, indent=1))
    print(json.dumps({"pause_batch": summary["monitor"]["pause_batch"], "pause_cells": summary["monitor"]["pause_cells"]},
                     ensure_ascii=False))


def main(argv=None):
    ap = argparse.ArgumentParser(description="QC v2-emotion (draft) for the strong-emotion extension batch")
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("feats-emo")
    s.add_argument("--items", required=True)
    s.add_argument("--out", required=True)
    s.add_argument("--events", help="emo_events.py detect output: event windows are left out of F0 and masked")
    s = sub.add_parser("judge")
    for k in ("--jobs", "--receipts", "--spk", "--feats", "--out"):
        s.add_argument(k, required=True)
    s.add_argument("--asr", nargs="+", required=True, help="one transcript file per engine; rows may carry timestamps")
    for k in ("--meter", "--voice", "--emo-feats", "--events", "--judge-results", "--ser", "--spk02"):
        s.add_argument(k)
    s.add_argument("--f0-origin-p95-st", type=float, help="origin pool F0 P95 (st re 100 Hz, feats-emo tracker)")
    s.add_argument("--judge-mode", choices=("flag", "gate"), default="flag",
                   help="flag (default, user 2026-11-27 relayed: the judge only flags until calibrated) or gate")
    a = ap.parse_args(argv)
    {"feats-emo": cmd_feats_emo, "judge": cmd_judge}[a.cmd](a)
    return 0


if __name__ == "__main__":
    sys.exit(main())
