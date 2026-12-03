#!/usr/bin/env python3
"""Text-side checker for the voice-distillation seed set and the expanded corpus.

Standard library only. It reads JSONL text records; it never reads audio and
never calls a network service, a TTS model or an LLM.

    python -I check_seed.py seed-100.zh-CN.jsonl --report check_seed.out.txt \
        --exclude ../../corpus/natural-flow.zh-CN.jsonl
    python -I check_seed.py expanded.jsonl --profile full --exclude ../../corpus/natural-flow.zh-CN.jsonl
    python -I check_seed.py --print-plan

Exit code: 0 = no errors (warnings allowed), 1 = errors found, 2 = usage/IO.
Event rules mirror voice_profile.lock events.phase_B (lock 1.0.0, sha256
e10b0ca888819fe3c61c1ba421cd45e8018bbafc37b994e974732242fe612255) and the speech-seconds
estimate of METRICS C11 (metrics/0.2.1, sha256
f7b46a7d4cc1a7a808883cb76f1aa621419582e70be31a5477fd5173699fc2a0). If either changes,
update the EVENT_* constants and re-run. All other thresholds are DESIGN values from
DISTILL-CORPUS-BLUEPRINT.zh-CN.md, not empirical results.
"""
import argparse
import collections
import json
import math
import re
import sys
from pathlib import Path

# ----------------------------------------------------------------------------
# Style space constants (mirror STYLE-SPACE.zh-CN.md; change both together).
# coords order: [energy, pace_relax, breath_close, brightness]
# ----------------------------------------------------------------------------
AXES = ("energy", "pace_relax", "breath_close", "brightness")
ANCHORS = {
    "study_daily":    (0.0, 0.0, 0.0, 0.0),
    "late_night_low": (-0.8, 0.6, 0.6, -0.3),
    "curious_light":  (0.4, -0.5, -0.3, 0.6),
    "gentle_steady":  (-0.3, 0.5, 0.0, 0.1),
    "tired_flat":     (-0.6, 0.3, 0.1, -0.7),
}
DEFAULT_ANCHOR = "study_daily"
MID = "mid"
# Allowed target box (operating range). Measured values beyond +-1 are QC rejects.
OPERATING_BOX = ((-1.0, 0.6), (-0.6, 1.0), (-0.5, 0.6), (-0.8, 0.7))
# Acknowledgement-type events never get closer/brighter/louder than default.
ACK_SUBCATS = {"backchannel", "think_opener"}
ACK_LIMITS = ((-1.0, 0.0), (-0.6, 1.0), (-0.5, 0.0), (-0.3, 0.2))
DUPLEX_SUBCATS = {"backchannel", "think_opener", "resume", "self_repair", "reminder"}
CATEGORIES = ("code_mix_work", "daily_life", "explain_breath", "emotional_steady",
              "banter_curious", "duplex_short", "read_hard", "pure_en")

# Fish S2 Pro sentence-level cues: free-form natural language in [brackets].
# Two candidates per anchor ("a" short, "b" fuller); the pilot picks one.
STYLE_TAGS = {
    "study_daily":    ("", "[relaxed conversational tone]"),
    "late_night_low": ("[low voice, unhurried]", "[soft and low voice, unhurried]"),
    "curious_light":  ("[curious]", "[curious, lighthearted tone]"),
    "gentle_steady":  ("[calm and steady tone]", "[gentle, calm and steady tone]"),
    "tired_flat":     ("[tired]", "[a bit tired, low energy, flat tone]"),
}
MID_TAGS = {
    "late_night_low": "[slightly softer and slower than usual]",
    "curious_light":  "[slightly more lively than usual]",
    "gentle_steady":  "[a little calmer and gentler than usual]",
    "tired_flat":     "[slightly tired]",
}
# --- voice_profile.lock events.phase_B (teacher data); keep in sync with the lock ---
EVENT_TAGS = {"[inhale]": "inhale", "[chuckle]": "chuckle", "[sigh]": "sigh"}
EVENT_ANCHORS = {"sigh": {"gentle_steady", "tired_flat"}, "chuckle": {"curious_light"}}
EVENT_MAX_SHARE = {"sigh": 0.02, "chuckle": 0.02}   # max_share_of_lines (all teacher lines)
# Lock inhale.count_per_line = min(1, floor(speech_seconds / 8)); the stricter rule wins.
INHALE_SECONDS_PER_EVENT = 8.0
INHALE_MAX_PER_LINE = 1            # also the lock's stacking rule: one inhale plus one other event
OTHER_EVENTS_MAX_PER_LINE = 1
LOCK_FORBIDDEN_TAGS = {"[emphasis]", "[pause]", "[break]", "[long-break]", "[laughing]",
                       "[whisper]", "[singing]", "[giggle]", "[giggling]", "[prolonged laugh]",
                       "[gasp]", "[yawn]", "[crying]"}
# METRICS C11: before audio exists, speech_seconds = syllables / 5.
SPEECH_RATE_EST = 5.0              # syllables per second
BREATH_BOUNDARY_PUNCT = "，、；：,;:。？！.?!…"   # METRICS C6 K1-K3; line start also counts
# Substrings that may never appear inside any style tag of the corpus.
BANNED_TAG_WORDS = ("whisper", "breathy", "breath", "sexy", "seduc", "sensual", "flirt",
                    "moan", "intimate", "romantic", "baby", "cute", "childish", "coquett",
                    "giggl", "laugh", "cry", "sob", "scream", "shout", "yell", "broadcast",
                    "announcer", "anchor", "narrat", "excited", "yawn", "pant", "gasp",
                    "pause", "break", "asmr", "sultry", "husky")
# Persona / safety lexicon on the spoken text.
BANNED_TEXT = ("主人", "宝宝", "宝贝", "亲爱的", "老公", "老婆", "么么", "抱抱", "亲亲",
               "嘤嘤", "喵", "啾咪", "想你了", "爱你", "作为一个AI", "作为一个 AI",
               "作为人工智能", "很高兴为你", "随时为你", "有什么可以帮你", "为您服务")
WARN_TEXT = ("您", "人家", "哥哥", "你说得都对", "太棒了", "太厉害了", "一直陪着你",
             "永远陪", "只有我", "哇", "天哪", "天啊")
# ACOUSTIC-AESTHETICS section 4: no stacked pre-elements, no two fillers in a row.
STACKED_FILLER_RE = re.compile(r"嗯[，,…\s]*(那个|就是)|(那个|就是)[，,…\s]*嗯|嗯嗯嗯")
PRE_ELEMENT_RE = re.compile(r"^(嗯|哦|我想想|那个)")
# Common spoken characters outside GB2312 level 1 that are still fine.
LEVEL2_WHITELIST = set("嗯诶嘛呗咦呃嘿哟噢喔唔咋嗨啥甭俩")

SENT_END = "。！？!?"
CLAUSE_SPLIT_RE = re.compile(r"[，,、；;：:。！？!?]|……")
TAG_RE = re.compile(r"\[([^\[\]]*)\]")
TOKEN_RE = re.compile(
    r"(?P<cjk>[㐀-䶿一-鿿])"
    r"|(?P<num>\d+(?:\.\d+)?(?:[eE]-?\d+)?%?)"
    r"|(?P<lat>[A-Za-z]+(?:['’][A-Za-z]+)?)")
ALLOWED_PUNCT = set("，。？！、：；…“”‘’（）—《》,.?!:;'\"%-+/ ’")
LENGTH_BANDS = (("XS", 1, 6), ("S", 7, 20), ("M", 21, 45), ("L", 46, 90))
MIX_BANDS = ("M0", "M1", "M2", "M3", "M4")

# ----------------------------------------------------------------------------
# Full-size plan (DESIGN values; DISTILL-CORPUS-BLUEPRINT.zh-CN.md section 2).
# ----------------------------------------------------------------------------
PLAN_TOTAL = {"code_mix_work": 1960, "daily_life": 1050, "explain_breath": 1120,
              "emotional_steady": 700, "banter_curious": 560, "duplex_short": 1050,
              "read_hard": 420, "pure_en": 140}
PLAN_PAIRED_GROUPS = {"code_mix_work": 160, "daily_life": 100, "explain_breath": 100,
                      "emotional_steady": 40, "banter_curious": 40, "duplex_short": 20,
                      "read_hard": 20, "pure_en": 0}
PLAN_ANCHOR_COLS = ("study_daily", "late_night_low", "curious_light", "gentle_steady",
                    "tired_flat", "mid")
PLAN_SINGLES = {  # rows: categories; cols: PLAN_ANCHOR_COLS
    "code_mix_work":    (560, 160, 180, 110, 110, 200),
    "daily_life":       (250, 90, 100, 60, 60, 90),
    "explain_breath":   (320, 100, 60, 90, 50, 100),
    "emotional_steady": (90, 80, 0, 210, 100, 60),
    "banter_curious":   (120, 20, 210, 0, 20, 30),
    "duplex_short":     (560, 150, 40, 80, 60, 80),
    "read_hard":        (220, 30, 30, 20, 10, 30),
    "pure_en":          (60, 10, 20, 10, 10, 30),
}
PLAN_LEN_PCT = {  # XS S M L
    "code_mix_work": (0, 30, 50, 20), "daily_life": (5, 40, 40, 15),
    "explain_breath": (0, 10, 45, 45), "emotional_steady": (5, 35, 45, 15),
    "banter_curious": (10, 50, 35, 5), "duplex_short": (55, 40, 5, 0),
    "read_hard": (0, 35, 50, 15), "pure_en": (5, 50, 40, 5)}
PLAN_DUR_S = (0.9, 3.0, 7.2, 14.0)  # design mean seconds per length band
PLAN_MIX_PCT = {  # M0 M1 M2 M3 M4
    "code_mix_work": (5, 40, 40, 15, 0), "daily_life": (75, 20, 5, 0, 0),
    "explain_breath": (55, 30, 13, 2, 0), "emotional_steady": (85, 13, 2, 0, 0),
    "banter_curious": (50, 32, 14, 4, 0), "duplex_short": (70, 22, 8, 0, 0),
    "read_hard": (10, 35, 40, 15, 0), "pure_en": (0, 0, 0, 0, 100)}

PROFILES = {
    "seed": {
        "min_total": 100, "max_total": 400,
        "category_min": {"code_mix_work": 18, "daily_life": 10, "explain_breath": 10,
                         "emotional_steady": 7, "banter_curious": 7, "duplex_short": 14,
                         "read_hard": 6, "pure_en": 2},
        "duplex_subcat_min": {"backchannel": 3, "resume": 3, "self_repair": 3, "reminder": 3},
        "pair_groups_min": 6,
        "default_share": (0.25, 0.45), "mid_share": (0.03, 0.12),
        "nondefault_min_share": 0.10, "nondefault_max_ratio": 1.6,
        "length_min_share": {"XS": 0.07, "S": 0.20, "M": 0.25, "L": 0.08},
        "english_line_share": (0.35, 0.70), "heavy_mix_min": 0.04,
        "opener_warn": 0.06, "opener_error": 0.10, "first_unit_warn": 0.20,
        "ngram4_warn": (4, 0.04), "ngram4_error": (6, 0.08),
        "jaccard_warn": 0.35, "jaccard_error": 0.50, "ending_warn": 0.12,
        "require_split": False,
    },
    "full": {
        "min_total": 6000, "max_total": 8000,
        "category_target": {c: n / 7000 for c, n in PLAN_TOTAL.items()}, "category_tol": 0.02,
        "anchor_tol": 0.015, "paired_share": (0.22, 0.32),
        "length_tol": 0.03, "mix_tol": 0.03,
        "duplex_subcat_min": {"backchannel": 250, "resume": 200, "self_repair": 200,
                              "reminder": 150},
        "nondefault_max_ratio": 1.4,
        "opener_warn": 0.02, "opener_error": 0.03, "first_unit_warn": 0.15,
        "ngram4_warn": (30, 0.01), "ngram4_error": (60, 0.02),
        "jaccard_warn": 0.35, "jaccard_error": 0.50, "ending_warn": 0.08,
        "require_split": True, "holdout_per_anchor": 8,
        "dev_test_pair_groups_min": 24,
        "en_terms_min": 400, "top100_min_count": 8, "yixia_min": 120,
        "en_final_min": 0.08, "paired_L_max": 0.15,
    },
}


# ----------------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------------
def gb2312_level(ch):
    """1 = GB2312 level-1 (most frequent 3,755), 2 = level-2, 0 = outside GB2312."""
    try:
        b = ch.encode("gb2312")
    except UnicodeEncodeError:
        return 0
    if len(b) != 2:
        return -1
    if 0xB0 <= b[0] <= 0xD7:
        return 1
    if 0xD8 <= b[0] <= 0xF7:
        return 2
    return 3


def en_syllables(word):
    w = word.replace("’", "'")
    letters = [c for c in w if c.isalpha()]
    if len(letters) == 1 or (w.isupper() and len(letters) <= 5):
        return sum(3 if c in "Ww" else 1 for c in letters)  # spelled acronym
    lw = w.lower().replace("'", "")
    n = len(re.findall(r"[aeiouy]+", lw))
    if n > 1 and lw.endswith("e") and not lw.endswith(("le", "ee", "ye")):
        n -= 1
    return max(1, n)


def num_syllables(tok):
    n = sum(ch.isdigit() for ch in tok) + tok.count(".")
    if tok.endswith("%"):
        n += 3
    if re.search(r"[eE]", tok):
        n += 1 + tok.count("-")
    return max(1, n)


def analyse_text(text):
    zh = en = num = 0
    units, latin_words, runs = [], [], []
    for m in TOKEN_RE.finditer(text):
        kind = m.lastgroup
        tok = m.group(kind)
        if kind == "cjk":
            zh += 1
            units.append(tok)
            runs.append("Z")
        elif kind == "lat":
            en += en_syllables(tok)
            units.append(tok.lower())
            latin_words.append(tok)
            runs.append("E")
        else:
            num += num_syllables(tok)
            units.append("<num>")
    total = zh + en + num
    switches = sum(1 for a, b in zip(runs, runs[1:]) if a != b)
    share = en / total if total else 0.0
    if en == 0:
        band = "M0"
    elif zh == 0:
        band = "M4"
    elif share <= 0.15:
        band = "M1"
    elif share <= 0.40:
        band = "M2"
    else:
        band = "M3"
    length = None
    for name, lo, hi in LENGTH_BANDS:
        if lo <= total <= hi:
            length = name
    clauses = sum(1 for seg in CLAUSE_SPLIT_RE.split(text) if TOKEN_RE.search(seg))
    return {"zh": zh, "en": en, "num": num, "syl": total, "share": share, "mix": band,
            "len": length, "units": units, "latin": latin_words, "switches": switches,
            "clauses": clauses}


def canon(s):
    """Whitespace-insensitive form; keeps single spaces only between ASCII words."""
    s = re.sub(r"\s+", " ", s.strip())
    out = []
    for i, ch in enumerate(s):
        if ch == " ":
            prev, nxt = s[i - 1], s[i + 1] if i + 1 < len(s) else ""
            if prev.isascii() and nxt.isascii() and (prev.isalnum() or prev in ",.?!'%:;") \
                    and nxt.isalnum():
                out.append(" ")
            continue
        out.append(ch)
    return "".join(out)


def sentence_spans(s):
    spans, start = [], 0
    for i, ch in enumerate(s):
        if ch in SENT_END:
            spans.append((start, i + 1))
            start = i + 1
    if start < len(s):
        spans.append((start, len(s)))
    return spans


def at_sentence_start(s, pos):
    """True if only tags/whitespace stand between pos and the previous sentence end."""
    head = TAG_RE.sub("", s[:pos]).rstrip()
    return head == "" or head[-1] in SENT_END


def at_breath_boundary(s, pos):
    """Line start or right after K1-K3 punctuation (METRICS C6), ignoring tags/spaces."""
    head = TAG_RE.sub("", s[:pos]).rstrip()
    return head == "" or head[-1] in BREATH_BOUNDARY_PUNCT


def cjk_runs(text):
    return re.findall(r"[㐀-䶿一-鿿]+", text)


def trigram_set(text):
    t = re.sub(r"[^\w]", "", text.lower())
    return {t[i:i + 3] for i in range(max(0, len(t) - 2))}


def is_num(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def wilson(k, n, z=1.96):
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    r = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return ((c - r) / d, (c + r) / d)


class Report:
    def __init__(self):
        self.lines, self.errors, self.warnings = [], [], []

    def say(self, s=""):
        self.lines.append(s)

    def err(self, code, msg):
        self.errors.append(f"{code}: {msg}")

    def warn(self, code, msg):
        self.warnings.append(f"{code}: {msg}")


# ----------------------------------------------------------------------------
# Per-record checks
# ----------------------------------------------------------------------------
REQUIRED = {"id": str, "text": str, "anchor": str, "coords": list, "category": str,
            "fish_control": str, "notes": str, "family": str}


CONTROL_MODE = "tags-en"   # --controls: "tags-en" = STYLE_TAGS in fish_control; "none" = text layer, no tags;
                           # "refs" = text layer plus a per-anchor teacher reference (teacher_ref) from --control-map
CONTROL_MAP = None         # --control-map JSON (refs mode): anchor_to_reference and references


def expected_style_tags(rec):
    if CONTROL_MODE in ("none", "refs"):   # no tags of any kind: fish_control must be the bare text
        return {""}
    anchor, sub = rec.get("anchor"), rec.get("subcat")
    if anchor == MID:
        return {MID_TAGS.get(rec.get("toward"), "<invalid-toward>")}
    if anchor not in STYLE_TAGS:
        return set()
    a, b = STYLE_TAGS[anchor]
    return {a} if sub in ACK_SUBCATS else {a, b}


def check_record(rec, rep, info, *, extra_subcats=(), extra_end=()):
    """Per-record checks. extra_subcats: duplex_short subcats accepted beside DUPLEX_SUBCATS; extra_end: line endings
    accepted beside the sentence marks. Both default to empty (the corpus v1 rules); the SFT-2 addendum checker
    (check_seed_sft2.py) passes its own subcats and the line-final dash of a cut-off line."""
    rid = rec.get("id", "<no id>")
    for key, typ in REQUIRED.items():
        if key not in rec:
            rep.err("E_SCHEMA", f"{rid}: 缺字段 {key}")
            return False
        if not isinstance(rec[key], typ):
            rep.err("E_SCHEMA", f"{rid}: 字段 {key} 类型应为 {typ.__name__}")
            return False
    if "pair_group" in rec and rec["pair_group"] is not None and not isinstance(rec["pair_group"], str):
        rep.err("E_SCHEMA", f"{rid}: pair_group 应为字符串或 null")
    if not re.fullmatch(r"[A-Za-z0-9_\-]+", rid):
        rep.err("E_SCHEMA", f"{rid}: id 只能含字母、数字、-、_")
    text, ctrl = rec["text"], rec["fish_control"]
    if CONTROL_MODE in ("none", "refs") and ctrl != text:
        rep.err("E_CONTROL_LAYER", f"{rid}: --controls {CONTROL_MODE} 要求 fish_control 与 text 逐字相同（不带任何标签）")
    if CONTROL_MODE == "refs":
        want = CONTROL_MAP["anchor_to_reference"].get(rec.get("anchor"))
        if want is None:
            rep.err("E_CONTROL_LAYER", f"{rid}: 控制层没有给锚 {rec.get('anchor')} 指定参考")
        elif rec.get("teacher_ref") != want:
            rep.err("E_CONTROL_LAYER", f"{rid}: teacher_ref 应为 {want}，实为 {rec.get('teacher_ref')}")
    elif "teacher_ref" in rec:
        rep.err("E_CONTROL_LAYER", f"{rid}: 只有 --controls refs 允许 teacher_ref 字段")
    anchor, cat, sub = rec["anchor"], rec["category"], rec.get("subcat")
    if cat not in CATEGORIES:
        rep.err("E_CATEGORY", f"{rid}: 未知类别 {cat}")
    subcats = DUPLEX_SUBCATS | set(extra_subcats)
    if cat == "duplex_short" and sub not in subcats:
        rep.err("E_SUBCAT", f"{rid}: duplex_short 需要 subcat ∈ {sorted(subcats)}")
    if cat != "duplex_short" and sub is not None:
        rep.err("E_SUBCAT", f"{rid}: 只有 duplex_short 使用 subcat")
    if not rec["notes"].strip():
        rep.err("E_SCHEMA", f"{rid}: notes 为空")

    # --- coordinates -------------------------------------------------------
    c = rec["coords"]
    if len(c) != 4 or not all(is_num(x) for x in c):
        rep.err("E_COORDS", f"{rid}: coords 必须是 4 个有限浮点数")
        c = None
    else:
        for i, x in enumerate(c):
            lo, hi = OPERATING_BOX[i]
            if not -1.0 <= x <= 1.0:
                rep.err("E_COORDS", f"{rid}: {AXES[i]}={x} 超出 [-1,1]")
            elif not lo - 1e-9 <= x <= hi + 1e-9:
                rep.err("E_COORDS", f"{rid}: {AXES[i]}={x} 超出目标框 [{lo},{hi}]")
    if anchor == MID:
        tw = rec.get("toward")
        if tw not in ANCHORS or tw == DEFAULT_ANCHOR:
            rep.err("E_ANCHOR", f"{rid}: mid 需要 toward ∈ 非默认锚")
        elif c is not None:
            a = ANCHORS[tw]
            lam = sum(x * y for x, y in zip(c, a)) / sum(y * y for y in a)
            resid = max(abs(x - lam * y) for x, y in zip(c, a))
            if not 0.3 <= lam <= 0.7 or resid > 0.02:
                rep.err("E_COORDS", f"{rid}: mid 坐标应为 λ·{tw}，λ∈[0.3,0.7]（λ={lam:.2f}，残差={resid:.3f}）")
    elif anchor in ANCHORS:
        if rec.get("toward") is not None:
            rep.err("E_ANCHOR", f"{rid}: 只有 mid 使用 toward")
        exp = list(ANCHORS[anchor])
        if sub in ACK_SUBCATS:
            exp = [max(lo, min(hi, x)) for x, (lo, hi) in zip(exp, ACK_LIMITS)]
        if c is not None and max(abs(x - y) for x, y in zip(c, exp)) > 1e-6:
            rep.err("E_COORDS", f"{rid}: {anchor} 坐标应为 {exp}，实际 {c}")
    else:
        rep.err("E_ANCHOR", f"{rid}: 未知锚 {anchor}")
    if sub in ACK_SUBCATS and c is not None:
        for i, (lo, hi) in enumerate(ACK_LIMITS):
            if not lo - 1e-9 <= c[i] <= hi + 1e-9:
                rep.err("E_ACK_CLAMP", f"{rid}: 应答类 {AXES[i]}={c[i]} 超出 [{lo},{hi}]")

    # --- spoken text hygiene ----------------------------------------------
    if not text.strip():
        rep.err("E_TEXT", f"{rid}: text 为空")
        return False
    if text != text.strip() or "  " in text:
        rep.err("E_TEXT", f"{rid}: text 首尾空白或连续空格")
    if re.search(r"[\[\]<>]", text):
        rep.err("E_TEXT", f"{rid}: text 不得含标签或尖括号")
    if re.search(r"[㐀-鿿]\s+[㐀-鿿]", text):
        rep.err("E_TEXT", f"{rid}: 两个汉字之间有空格")
    if re.search(r"[㐀-鿿][A-Za-z0-9]|[A-Za-z0-9][㐀-鿿]", text):
        rep.warn("W_SPACING", f"{rid}: 中英/数字与汉字之间缺空格（全语料应统一）")
    odd = {ch for ch in text if not (TOKEN_RE.match(ch) or ch.isalnum() or ch in ALLOWED_PUNCT)}
    if odd:
        rep.err("E_TEXT", f"{rid}: 含不允许的字符 {''.join(sorted(odd))}")
    if text.rstrip()[-1] not in SENT_END + "…." and not text.endswith("……") and not text.endswith(tuple(extra_end)):
        rep.warn("W_END_PUNCT", f"{rid}: 句末没有终止标点")
    for w in BANNED_TEXT:
        if w in text:
            rep.err("E_PERSONA", f"{rid}: 含禁用词“{w}”")
    for w in WARN_TEXT:
        if w in text:
            rep.warn("W_PERSONA", f"{rid}: 含需复核的词“{w}”")
    for ch in sorted(set("".join(cjk_runs(text)))):
        lvl = gb2312_level(ch)
        if lvl == 0:
            rep.warn("W_RARE_CHAR", f"{rid}: “{ch}” 不在 GB2312 内")
        elif lvl == 2 and ch not in LEVEL2_WHITELIST:
            rep.warn("W_RARE_CHAR", f"{rid}: “{ch}” 属 GB2312 二级字，复核是否生僻")

    a = analyse_text(text)
    if a["len"] is None:
        rep.err("E_LENGTH", f"{rid}: 音节数 {a['syl']} 超出 1–90（整句一次合成的上限）")
    if cat == "pure_en" and a["mix"] != "M4":
        rep.err("E_MIX", f"{rid}: pure_en 必须是纯英文")
    if cat != "pure_en" and a["mix"] == "M4":
        rep.warn("W_MIX", f"{rid}: 纯英文句不在 pure_en 类别")

    # --- Fish control string -----------------------------------------------
    if canon(TAG_RE.sub("", ctrl)) != canon(text):
        rep.err("E_CONTENT_DRIFT", f"{rid}: 去掉标签后的 fish_control 与 text 不一致（风格不得改内容）")
    if TAG_RE.sub("", ctrl).count("[") or TAG_RE.sub("", ctrl).count("]"):
        rep.err("E_TAG_SYNTAX", f"{rid}: 方括号不配对或嵌套")
    allowed_style = expected_style_tags(rec)
    events = collections.Counter()
    style_seen = []
    for m in TAG_RE.finditer(ctrl):
        tag = m.group(0)
        if tag.lower() in LOCK_FORBIDDEN_TAGS:
            rep.err("E_TAG_FORBIDDEN", f"{rid}: 锁 events.phase_B 禁止的标签 {tag}")
            continue
        if tag in EVENT_TAGS:
            ev = EVENT_TAGS[tag]
            events[ev] += 1
            if ev == "inhale" and not at_breath_boundary(ctrl, m.start()):
                rep.err("E_EVENT", f"{rid}: [inhale] 只能在呼吸组边界（行首，或 K1–K3 标点之后）")
            continue
        low = tag.lower()
        for w in BANNED_TAG_WORDS:
            if w in low:
                rep.err("E_TAG_BANNED", f"{rid}: 标签 {tag} 含禁用描述 '{w}'")
        if tag not in allowed_style:
            rep.err("E_TAG_ANCHOR", f"{rid}: 标签 {tag} 不在锚 {anchor} 的候选集 {sorted(allowed_style)}")
        if not at_sentence_start(ctrl, m.start()):
            rep.err("E_TAG_PLACE", f"{rid}: 句级风格标签 {tag} 不在句首")
        style_seen.append(tag)
    needs_style = any(t for t in allowed_style)
    if needs_style and "" not in allowed_style:
        if not style_seen or not ctrl.startswith(style_seen[0]):
            rep.err("E_TAG_PLACE", f"{rid}: 锚 {anchor} 需要在行首放风格标签")
    if len(set(style_seen)) > 1:
        rep.err("E_TAG_ANCHOR", f"{rid}: 同一行混用了多个风格标签")
    for s0, s1 in sentence_spans(ctrl):
        if len(TAG_RE.findall(ctrl[s0:s1])) > 3:
            rep.err("E_TAG_COUNT", f"{rid}: 单句标签超过 3 个")
    # Lock events.phase_B: positions, counts, anchors and stacking.
    if events and sub in ACK_SUBCATS:
        rep.err("E_EVENT", f"{rid}: 应答类事件（backchannel、think_opener）不加事件标签")
    est_s = a["syl"] / SPEECH_RATE_EST
    if events["inhale"] > INHALE_MAX_PER_LINE:
        rep.err("E_EVENT", f"{rid}: 每行最多 {INHALE_MAX_PER_LINE} 次吸气（锁 stacking）")
    if events["inhale"] and events["inhale"] > est_s / INHALE_SECONDS_PER_EVENT:
        rep.err("E_EVENT", f"{rid}: 吸气 {events['inhale']} 次 > 估计发声 {est_s:.1f} s ÷ 8（锁 events.phase_B）")
    if sum(v for k, v in events.items() if k != "inhale") > OTHER_EVENTS_MAX_PER_LINE:
        rep.err("E_EVENT", f"{rid}: 除吸气外每行最多 {OTHER_EVENTS_MAX_PER_LINE} 个事件（锁 stacking）")
    for ev, allowed in EVENT_ANCHORS.items():
        if events[ev] and anchor not in allowed:
            rep.err("E_EVENT", f"{rid}: [{ev}] 只允许用于锚 {sorted(allowed)}（锁 events.phase_B）")
    if events["inhale"] and PRE_ELEMENT_RE.match(text):
        rep.err("E_STACK", f"{rid}: 行首前置元素叠加（吸气 + 应答/思考起头）")
    if STACKED_FILLER_RE.search(text):
        rep.err("E_STACK", f"{rid}: 连续两个填充或“嗯嗯嗯”")
    info.update(a)
    info["events"] = events
    return True


# ----------------------------------------------------------------------------
# Corpus-level checks
# ----------------------------------------------------------------------------
def share_line(name, k, n):
    lo, hi = wilson(k, n)
    return f"{name:<20s}{k:>6d}{100 * k / n if n else 0:>8.1f}%   (95% Wilson {100 * lo:.1f}–{100 * hi:.1f}%)"


def run(records, profile_name, rep):
    prof = PROFILES[profile_name]
    infos, ok = [], []
    seen_ids = set()
    for rec in records:
        info = {}
        if rec.get("id") in seen_ids:
            rep.err("E_DUP_ID", f"重复 id {rec.get('id')}")
        seen_ids.add(rec.get("id"))
        good = check_record(rec, rep, info)
        if good:
            ok.append(rec)
            infos.append(info)
    n = len(ok)
    rep.say(f"档案（profile）: {profile_name}    记录数: {len(records)}    通过字段检查: {n}")
    if n == 0:
        return
    if not prof["min_total"] <= n <= prof["max_total"]:
        rep.err("E_QUOTA_TOTAL", f"总数 {n} 不在 [{prof['min_total']}, {prof['max_total']}]")

    # --- categories, anchors ----------------------------------------------
    cat_c = collections.Counter(r["category"] for r in ok)
    anc_c = collections.Counter(r["anchor"] for r in ok)
    rep.say("\n[1] 类别")
    for c in CATEGORIES:
        rep.say(share_line(c, cat_c[c], n))
        if "category_min" in prof and cat_c[c] < prof["category_min"][c]:
            rep.err("E_QUOTA_CAT", f"{c}: {cat_c[c]} < 最低 {prof['category_min'][c]}")
        if "category_target" in prof:
            t = prof["category_target"][c]
            if abs(cat_c[c] / n - t) > prof["category_tol"]:
                rep.err("E_QUOTA_CAT", f"{c}: 占比 {cat_c[c] / n:.3f} 偏离目标 {t:.3f}")
    sub_c = collections.Counter(r.get("subcat") for r in ok if r["category"] == "duplex_short")
    rep.say("    duplex_short 子类: " + ", ".join(f"{k}={sub_c[k]}" for k in sorted(DUPLEX_SUBCATS)))
    for k, m in prof["duplex_subcat_min"].items():
        if sub_c[k] < m:
            rep.err("E_QUOTA_SUBCAT", f"duplex_short/{k}: {sub_c[k]} < {m}")

    rep.say("\n[2] 锚点平衡")
    for a in list(ANCHORS) + [MID]:
        rep.say(share_line(a, anc_c[a], n))
    nd = [anc_c[a] for a in ANCHORS if a != DEFAULT_ANCHOR]
    ratio = max(nd) / max(1, min(nd))
    rep.say(f"    非默认锚 最大/最小 = {ratio:.2f}")
    if ratio > prof["nondefault_max_ratio"]:
        rep.err("E_ANCHOR_BALANCE", f"非默认锚失衡 {ratio:.2f} > {prof['nondefault_max_ratio']}")
    if profile_name == "seed":
        lo, hi = prof["default_share"]
        if not lo <= anc_c[DEFAULT_ANCHOR] / n <= hi:
            rep.err("E_ANCHOR_BALANCE", f"默认锚占比 {anc_c[DEFAULT_ANCHOR] / n:.3f} 不在 [{lo},{hi}]")
        lo, hi = prof["mid_share"]
        if not lo <= anc_c[MID] / n <= hi:
            rep.err("E_ANCHOR_BALANCE", f"中间点占比 {anc_c[MID] / n:.3f} 不在 [{lo},{hi}]")
        for a in ANCHORS:
            if a != DEFAULT_ANCHOR and anc_c[a] / n < prof["nondefault_min_share"]:
                rep.err("E_ANCHOR_BALANCE", f"{a} 占比 {anc_c[a] / n:.3f} < {prof['nondefault_min_share']}")
    else:
        pg = sum(PLAN_PAIRED_GROUPS.values())
        plan_anchor = {a: sum(PLAN_SINGLES[c][i] for c in CATEGORIES) for i, a in enumerate(PLAN_ANCHOR_COLS)}
        plan_anchor[DEFAULT_ANCHOR] += pg
        for a in ANCHORS:
            if a != DEFAULT_ANCHOR:
                plan_anchor[a] += 3 * pg // 4
        for a, t in plan_anchor.items():
            if abs(anc_c[a] / n - t / 7000) > prof["anchor_tol"]:
                rep.err("E_ANCHOR_BALANCE", f"{a}: 占比 {anc_c[a] / n:.3f} 偏离目标 {t / 7000:.3f}")

    # --- paired groups ------------------------------------------------------
    groups = collections.defaultdict(list)
    for r in ok:
        if r.get("pair_group"):
            groups[r["pair_group"]].append(r)
    rep.say(f"\n[3] 同文四锚组: {len(groups)} 组，{sum(len(g) for g in groups.values())} 条")
    excluded = collections.Counter()
    for gid, g in sorted(groups.items()):
        anchors = [r["anchor"] for r in g]
        problems = []
        if len(g) != 4:
            problems.append(f"成员 {len(g)} ≠ 4")
        if len({r["text"] for r in g}) != 1:
            problems.append("文本不完全相同")
        if len({r["category"] for r in g}) != 1 or len({r.get("subcat") for r in g}) != 1:
            problems.append("类别不一致")
        if len({r["family"] for r in g}) != 1:
            problems.append("family 不一致")
        if len(set(anchors)) != len(anchors) or DEFAULT_ANCHOR not in anchors or MID in anchors:
            problems.append("锚须互不相同、含默认锚、不含 mid")
        if prof["require_split"] and len({r.get("split") for r in g}) != 1:
            problems.append("split 不一致")
        if problems:
            rep.err("E_PAIR", f"{gid}: " + "；".join(problems))
        for a in ANCHORS:
            if a != DEFAULT_ANCHOR and a not in anchors:
                excluded[a] += 1
    rep.say("    各非默认锚被排除的组数: " + ", ".join(f"{a}={excluded[a]}" for a in ANCHORS if a != DEFAULT_ANCHOR))
    if profile_name == "seed" and len(groups) < prof["pair_groups_min"]:
        rep.err("E_PAIR", f"同文四锚组 {len(groups)} < {prof['pair_groups_min']}")
    if profile_name == "full":
        share = sum(len(g) for g in groups.values()) / n
        lo, hi = prof["paired_share"]
        if not lo <= share <= hi:
            rep.err("E_PAIR", f"配对子集占比 {share:.3f} 不在 [{lo},{hi}]")

    # --- length and code-mix -------------------------------------------------
    len_c = collections.Counter(i["len"] for i in infos)
    mix_c = collections.Counter(i["mix"] for i in infos)
    rep.say("\n[4] 长度档（音节：XS 1–6，S 7–20，M 21–45，L 46–90）")
    for name, _, _ in LENGTH_BANDS:
        rep.say(share_line(name, len_c[name], n))
    if profile_name == "seed":
        for name, m in prof["length_min_share"].items():
            if len_c[name] / n < m:
                rep.err("E_QUOTA_LEN", f"{name} 占比 {len_c[name] / n:.3f} < {m}")
    else:
        for i, (name, _, _) in enumerate(LENGTH_BANDS):
            t = sum(PLAN_TOTAL[c] * PLAN_LEN_PCT[c][i] / 100 for c in CATEGORIES) / 7000
            if abs(len_c[name] / n - t) > prof["length_tol"]:
                rep.err("E_QUOTA_LEN", f"{name} 占比 {len_c[name] / n:.3f} 偏离目标 {t:.3f}")
    syl = [i["syl"] for i in infos]
    rep.say(f"    音节数 中位数 {sorted(syl)[len(syl) // 2]}，最小 {min(syl)}，最大 {max(syl)}")

    rep.say("\n[5] 中英混说（按英文音节占比：M0=0，M1≤15%，M2≤40%，M3>40%，M4=纯英文）")
    for b in MIX_BANDS:
        rep.say(share_line(b, mix_c[b], n))
    with_en = n - mix_c["M0"]
    rep.say(share_line("含英文的行", with_en, n))
    if profile_name == "seed":
        lo, hi = prof["english_line_share"]
        if not lo <= with_en / n <= hi:
            rep.err("E_QUOTA_MIX", f"含英文行占比 {with_en / n:.3f} 不在 [{lo},{hi}]")
        if (mix_c["M3"] + mix_c["M4"]) / n < prof["heavy_mix_min"]:
            rep.err("E_QUOTA_MIX", f"M3+M4 占比 < {prof['heavy_mix_min']}")
    else:
        for i, b in enumerate(MIX_BANDS):
            t = sum(PLAN_TOTAL[c] * PLAN_MIX_PCT[c][i] / 100 for c in CATEGORIES) / 7000
            if abs(mix_c[b] / n - t) > prof["mix_tol"]:
                rep.err("E_QUOTA_MIX", f"{b} 占比 {mix_c[b] / n:.3f} 偏离目标 {t:.3f}")
    cmw = [i for r, i in zip(ok, infos) if r["category"] == "code_mix_work"]
    if cmw and sum(1 for i in cmw if i["mix"] == "M0") / len(cmw) > 0.10:
        rep.err("E_QUOTA_MIX", "code_mix_work 中纯中文行超过 10%")
    terms = collections.Counter()
    acr = 0
    for i in infos:
        for w in i["latin"]:
            terms[w if w.isupper() else w.lower()] += 1
            acr += w.isupper() and len(w) > 1
    tot_terms = sum(terms.values())
    mixed = [i for i in infos if i["mix"] in ("M1", "M2", "M3")]
    yixia = sum(len(re.findall(r"[A-Za-z]\s*一下", r["text"])) for r in ok)
    pos = collections.Counter()
    ends_en = 0
    for r, i in zip(ok, infos):
        if i["mix"] not in ("M1", "M2", "M3"):
            continue
        u = [x for x in i["units"] if x != "<num>"]
        first_en = bool(u) and u[0].isascii()
        last_en = bool(u) and u[-1].isascii()
        ends_en += last_en
        pos["句首英文" if first_en else ("句末英文" if last_en else "句中英文")] += 1
    rep.say(f"    英文词次 {tot_terms}，不同词 {len(terms)}，大写缩写占 {100 * acr / max(1, tot_terms):.1f}%")
    if mixed:
        rep.say(f"    混说行平均切换次数 {sum(i['switches'] for i in mixed) / len(mixed):.2f}；"
                f"“英文+一下”结构 {yixia} 处；以英文结尾的混说行 {ends_en}/{len(mixed)}；位置 "
                + ", ".join(f"{k}={v}" for k, v in sorted(pos.items())))
    rep.say("    高频英文词: " + ", ".join(f"{w}×{c}" for w, c in terms.most_common(20)))
    if profile_name == "full":
        if len(terms) < prof["en_terms_min"]:
            rep.err("E_QUOTA_MIX", f"不同英文词 {len(terms)} < {prof['en_terms_min']}")
        top = terms.most_common(100)
        if len(top) == 100 and top[-1][1] < prof["top100_min_count"]:
            rep.err("E_QUOTA_MIX", f"高频前 100 词中最少的只出现 {top[-1][1]} 次 < {prof['top100_min_count']}")
        if yixia < prof["yixia_min"]:
            rep.err("E_QUOTA_MIX", f"“英文+一下” {yixia} 处 < {prof['yixia_min']}")
        if mixed and ends_en / len(mixed) < prof["en_final_min"]:
            rep.err("E_QUOTA_MIX", f"以英文结尾的混说行占 {ends_en / len(mixed):.3f} < {prof['en_final_min']}")
        paired = [i for r, i in zip(ok, infos) if r.get("pair_group")]
        if paired and sum(1 for i in paired if i["len"] == "L") / len(paired) > prof["paired_L_max"]:
            rep.err("E_PAIR", f"配对子集中 L 档占比超过 {prof['paired_L_max']}")

    # --- events ---------------------------------------------------------------
    ev_c = collections.Counter()
    for i in infos:
        for k, v in i["events"].items():
            ev_c[k] += v
    rep.say("\n[6] 事件标签（锁 events.phase_B；全部来自显式标签，不允许自发插入）")
    rep.say(f"{'inhale':<20s}{ev_c['inhale']:>6d}{100 * ev_c['inhale'] / n:>8.1f}%   无行占比上限；逐行规则：呼吸组边界、每行 ≤1、发声 ≥8 s")
    for ev, cap in EVENT_MAX_SHARE.items():
        rep.say(f"{ev:<20s}{ev_c[ev]:>6d}{100 * ev_c[ev] / n:>8.1f}%   上限 {100 * cap:.1f}%（锚 {', '.join(sorted(EVENT_ANCHORS[ev]))}）")
        if ev_c[ev] / n > cap:
            rep.err("E_EVENT_RATE", f"{ev} 占比 {ev_c[ev] / n:.3f} > 锁上限 {cap}")

    # --- exact duplicate texts outside paired groups ------------------------
    by_text = collections.defaultdict(list)
    for r in ok:
        by_text[r["text"]].append(r)
    for t, rs in by_text.items():
        owners = {r.get("pair_group") or r["id"] for r in rs}
        if len(owners) <= 1:
            continue
        if all(r.get("subcat") in ACK_SUBCATS for r in rs):
            if len(rs) > 15:
                rep.err("E_DUP_TEXT", f"应答类文本“{t}”重复 {len(rs)} 次 > 15")
        else:
            rep.err("E_DUP_TEXT", f"文本在不同组/记录间重复 {len(rs)} 次：{t}")

    # --- template repetition on unique texts --------------------------------
    uniq = {}
    for r, i in zip(ok, infos):
        uniq.setdefault(r["text"], (r, i))
    texts = list(uniq)
    m = len(texts)
    non_ack = [t for t in texts if uniq[t][0].get("subcat") not in ACK_SUBCATS]
    rep.say(f"\n[7] 模板重复（按唯一文本 {m} 条；开头统计排除应答类，余 {len(non_ack)} 条）")
    if not non_ack:
        rep.err("E_TEMPLATE", "没有可统计开头的非应答文本")
        return
    op2 = collections.Counter()
    op1 = collections.Counter()
    for t in non_ack:
        u = uniq[t][1]["units"]
        op2["".join(u[:2])] += 1
        if u:
            op1[u[0]] += 1
    top2, c2 = op2.most_common(1)[0]
    top1, c1 = op1.most_common(1)[0]
    rep.say(f"    最常见开头（两单位）“{top2}” {c2} 次 = {100 * c2 / len(non_ack):.1f}%；"
            f"前五: " + ", ".join(f"{k}×{v}" for k, v in op2.most_common(5)))
    rep.say(f"    最常见首单位 “{top1}” {c1} 次 = {100 * c1 / len(non_ack):.1f}%")
    if c2 / len(non_ack) > prof["opener_error"]:
        rep.err("E_TEMPLATE", f"开头“{top2}”占 {c2 / len(non_ack):.3f} > {prof['opener_error']}")
    elif c2 / len(non_ack) > prof["opener_warn"]:
        rep.warn("W_TEMPLATE", f"开头“{top2}”占 {c2 / len(non_ack):.3f} > {prof['opener_warn']}")
    if c1 / len(non_ack) > prof["first_unit_warn"]:
        rep.warn("W_TEMPLATE", f"首单位“{top1}”占 {c1 / len(non_ack):.3f} > {prof['first_unit_warn']}")
    end_c = collections.Counter("".join(uniq[t][1]["units"][-2:]) for t in non_ack)
    te, ce = end_c.most_common(1)[0]
    rep.say(f"    最常见结尾“{te}” {ce} 次 = {100 * ce / len(non_ack):.1f}%")
    if ce / len(non_ack) > prof["ending_warn"]:
        rep.warn("W_TEMPLATE", f"结尾“{te}”占 {ce / len(non_ack):.3f} > {prof['ending_warn']}")
    df = collections.Counter()
    for t in texts:
        grams = set()
        for run_ in cjk_runs(t):
            grams.update(run_[k:k + 4] for k in range(len(run_) - 3))
        df.update(grams)
    wmin, wshare = prof["ngram4_warn"]
    emin, eshare = prof["ngram4_error"]
    flagged = [(g, c) for g, c in df.most_common() if c >= wmin and c / m >= wshare]
    rep.say("    最高频汉字四元组: " + ", ".join(f"{g}×{c}" for g, c in df.most_common(8)))
    for g, c in flagged:
        if c >= emin and c / m >= eshare:
            rep.err("E_TEMPLATE", f"四元组“{g}”出现在 {c} 条文本（{c / m:.3f}）")
        else:
            rep.warn("W_TEMPLATE", f"四元组“{g}”出现在 {c} 条文本（{c / m:.3f}）")
    # near duplicates across families (inverted index over trigrams)
    sets = [trigram_set(t) for t in texts]
    fam = [uniq[t][0]["family"] for t in texts]
    index = collections.defaultdict(list)
    for k, s in enumerate(sets):
        for g in s:
            index[g].append(k)
    cand = collections.Counter()
    for g, ks in index.items():
        if len(ks) > 200:
            continue
        for x in range(len(ks)):
            for y in range(x + 1, len(ks)):
                cand[(ks[x], ks[y])] += 1
    worst = 0.0
    near = 0
    for (x, y), shared in cand.items():
        if fam[x] == fam[y]:
            continue
        jac = shared / len(sets[x] | sets[y])
        worst = max(worst, jac)
        if jac >= prof["jaccard_error"]:
            rep.err("E_NEAR_DUP", f"近重复（3-gram Jaccard {jac:.2f}）：{texts[x]} | {texts[y]}")
            near += 1
        elif jac >= prof["jaccard_warn"]:
            rep.warn("W_NEAR_DUP", f"相似（3-gram Jaccard {jac:.2f}）：{texts[x]} | {texts[y]}")
            near += 1
    rep.say(f"    跨 family 最大 3-gram Jaccard = {worst:.2f}；≥{prof['jaccard_warn']} 的对数 = {near}")
    # texts too short for 3-grams: same content apart from punctuation/case must share a family
    key_fams = collections.defaultdict(set)
    for r in ok:
        key_fams[re.sub(r"[^\w]", "", r["text"].lower())].add(r["family"])
    for k, fs in sorted(key_fams.items()):
        if len(fs) > 1:
            rep.err("E_NEAR_DUP", f"去掉标点后相同的文本“{k}”分属 {len(fs)} 个 family")

    # --- splits (full profile) -------------------------------------------------
    if prof["require_split"]:
        rep.say("\n[8] 切分（按 text family）")
        fam_split = collections.defaultdict(set)
        split_c = collections.Counter()
        splits = ("train", "dev", "test", "style_holdout")
        for r in ok:
            s = r.get("split")
            if s not in splits:
                rep.err("E_SPLIT", f"{r['id']}: split 必须 ∈ {'/'.join(splits)}")
            fam_split[r["family"]].add(s)
            split_c[s] += 1
        for f, ss in fam_split.items():
            if len(ss) > 1:
                rep.err("E_SPLIT", f"family {f} 跨越多个 split: {sorted(map(str, ss))}")
        for s in splits:
            rep.say(share_line(s, split_c[s], n))
        ho = collections.Counter(r["anchor"] for r in ok if r.get("split") == "style_holdout")
        for a in ANCHORS:
            if ho[a] != prof["holdout_per_anchor"]:
                rep.err("E_SPLIT", f"风格留出集中 {a} = {ho[a]}，应为 {prof['holdout_per_anchor']}")
        for s in ("dev", "test"):
            k = sum(1 for g in groups.values() if g[0].get("split") == s)
            if k < prof["dev_test_pair_groups_min"]:
                rep.err("E_SPLIT", f"{s} 中同文四锚组 {k} < {prof['dev_test_pair_groups_min']}")


def check_excluded(records, exclude_texts, rep):
    """Distill texts must stay disjoint from the lock's evaluation corpus (exact or near)."""
    ex_canon = {canon(t) for t in exclude_texts}
    ex_sets = [trigram_set(t) for t in exclude_texts]
    index = collections.defaultdict(list)
    for k, s in enumerate(ex_sets):
        for g in s:
            index[g].append(k)
    hits = 0
    worst = 0.0
    for t in sorted({r["text"] for r in records if isinstance(r.get("text"), str)}):
        if canon(t) in ex_canon:
            rep.err("E_EXCLUDED_OVERLAP", f"与排除语料逐字相同：{t}")
            hits += 1
            continue
        s = trigram_set(t)
        shared = collections.Counter(k for g in s for k in index.get(g, ()))
        for k, c in shared.items():
            jac = c / len(s | ex_sets[k])
            worst = max(worst, jac)
            if jac >= 0.5:
                rep.err("E_EXCLUDED_OVERLAP", f"与排除语料近重复（3-gram Jaccard {jac:.2f}）：{t} | {exclude_texts[k]}")
                hits += 1
    rep.say(f"\n[9] 与排除语料的重叠：排除文本 {len(exclude_texts)} 条；命中 {hits}；最大 3-gram Jaccard {worst:.2f}")


def print_plan(rep):
    rep.say("全量蓝图算术核对（设计值）")
    total = sum(PLAN_TOTAL.values())
    pg = sum(PLAN_PAIRED_GROUPS.values())
    rep.say(f"总条数 {total}；同文四锚组 {pg} 组 × 4 = {4 * pg} 条；单条 {total - 4 * pg} 条；唯一文本 {pg + total - 4 * pg}")
    header = "类别".ljust(18) + "".join(f"{a[:8]:>10s}" for a in PLAN_ANCHOR_COLS) + "   单条合计  配对条数   类别合计"
    rep.say(header)
    for c in CATEGORIES:
        row = PLAN_SINGLES[c]
        singles = PLAN_TOTAL[c] - 4 * PLAN_PAIRED_GROUPS[c]
        flag = "" if sum(row) == singles else "  <-- 行和不符"
        if flag:
            rep.err("E_PLAN", f"{c}: 单条矩阵行和 {sum(row)} ≠ {singles}")
        rep.say(c.ljust(18) + "".join(f"{x:>10d}" for x in row)
                + f"{sum(row):>10d}{4 * PLAN_PAIRED_GROUPS[c]:>10d}{PLAN_TOTAL[c]:>10d}{flag}")
    cols = [sum(PLAN_SINGLES[c][i] for c in CATEGORIES) for i in range(len(PLAN_ANCHOR_COLS))]
    rep.say("单条列和".ljust(18) + "".join(f"{x:>10d}" for x in cols))
    overall = [cols[0] + pg] + [cols[i] + 3 * pg // 4 for i in range(1, 5)] + [cols[5]]
    rep.say("含配对后的锚总数".ljust(14) + "".join(f"{x:>10d}" for x in overall) + f"   合计 {sum(overall)}")
    rep.say("锚占比 %".ljust(18) + "".join(f"{100 * x / total:>10.1f}" for x in overall))
    if sum(overall) != total:
        rep.err("E_PLAN", "锚总数与总条数不符")
    band_n = [0.0] * 4
    secs = 0.0
    for c in CATEGORIES:
        if sum(PLAN_LEN_PCT[c]) != 100 or sum(PLAN_MIX_PCT[c]) != 100:
            rep.err("E_PLAN", f"{c}: 百分比之和 ≠ 100")
        for i in range(4):
            k = PLAN_TOTAL[c] * PLAN_LEN_PCT[c][i] / 100
            band_n[i] += k
            secs += k * PLAN_DUR_S[i]
    rep.say("长度档条数 XS/S/M/L = " + " / ".join(f"{x:.0f}" for x in band_n)
            + "；占比 " + " / ".join(f"{100 * x / total:.1f}%" for x in band_n))
    rep.say(f"按设计平均时长 {PLAN_DUR_S} 秒估算：合计 {secs / 3600:.2f} 小时，平均 {secs / total:.2f} 秒/条")
    mix_n = [sum(PLAN_TOTAL[c] * PLAN_MIX_PCT[c][i] / 100 for c in CATEGORIES) for i in range(5)]
    rep.say("混说档 M0..M4 = " + " / ".join(f"{x:.0f}" for x in mix_n)
            + "；占比 " + " / ".join(f"{100 * x / total:.1f}%" for x in mix_n))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("paths", nargs="*", type=Path)
    ap.add_argument("--profile", choices=sorted(PROFILES), default="seed")
    ap.add_argument("--report", type=Path)
    ap.add_argument("--print-plan", action="store_true")
    ap.add_argument("--exclude", type=Path, action="append", default=[],
                    help="JSONL with a 'text' field whose lines distill texts must not reuse "
                         "(e.g. the lock's corpus/natural-flow.zh-CN.jsonl)")
    ap.add_argument("--controls", choices=("tags-en", "none", "refs"), default="tags-en",
                    help="tags-en: fish_control carries the STYLE_TAGS of each anchor; none: route-neutral text "
                         "layer (corpus v1 before the style route is applied), fish_control must equal text; "
                         "refs: text layer plus teacher_ref per line, which must equal the --control-map reference "
                         "of the line's anchor")
    ap.add_argument("--control-map", type=Path, help="control layer JSON (required with --controls refs)")
    args = ap.parse_args(argv)
    global CONTROL_MODE, CONTROL_MAP
    CONTROL_MODE = args.controls
    if (args.controls == "refs") != (args.control_map is not None):
        print("--control-map is required with --controls refs and only allowed there", file=sys.stderr)
        return 2
    if args.control_map is not None:
        CONTROL_MAP = json.loads(args.control_map.read_text(encoding="utf-8"))
        missing = sorted((set(STYLE_TAGS) | {MID}) - set(CONTROL_MAP["anchor_to_reference"]))
        unknown = sorted(set(CONTROL_MAP["anchor_to_reference"].values()) - set(CONTROL_MAP["references"]))
        if missing or unknown:
            print(f"control map incomplete: anchors without a reference {missing}, unknown references {unknown}",
                  file=sys.stderr)
            return 2
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except (AttributeError, ValueError):
        pass
    rep = Report()
    if args.print_plan:
        print_plan(rep)
    if args.paths:
        records = []
        for p in args.paths:
            try:
                with p.open(encoding="utf-8") as f:
                    for ln, line in enumerate(f, 1):
                        if not line.strip():
                            continue
                        try:
                            records.append(json.loads(line))
                        except json.JSONDecodeError as e:
                            rep.err("E_JSON", f"{p.name}:{ln}: {e}")
            except OSError as e:
                print(f"cannot read {p}: {e}", file=sys.stderr)
                return 2
        exclude_texts = []
        for p in args.exclude:
            try:
                with p.open(encoding="utf-8") as f:
                    for line in f:
                        if line.strip():
                            t = json.loads(line).get("text")
                            if isinstance(t, str):
                                exclude_texts.append(t)
            except (OSError, json.JSONDecodeError) as e:
                print(f"cannot read exclude file {p}: {e}", file=sys.stderr)
                return 2
        if args.print_plan:
            rep.say("")
        rep.say("文件: " + ", ".join(p.name for p in args.paths)
                + ("；排除语料: " + ", ".join(p.name for p in args.exclude) if args.exclude else "")
                + f"；控制层: {CONTROL_MODE}")
        run(records, args.profile, rep)
        if args.exclude:
            check_excluded(records, exclude_texts, rep)
        if CONTROL_MODE == "refs":
            same = collections.Counter((r.get("text"), r.get("teacher_ref")) for r in records)
            copies = {k: n for k, n in same.items() if n > 1}
            rep.say(f"\n[控制层] 同文同参考的行：{len(copies)} 组，多出 {sum(n - 1 for n in copies.values())} 行"
                    f"（最多 {max(copies.values(), default=1)} 份）。这些行在同一种子下是同一次抽样；"
                    "run/make_jobs.py 给第 k 份（k ≥ 1）的种子加 1009·k，使每份都是独立的一次渲染。")
    elif not args.print_plan:
        ap.print_usage(sys.stderr)
        return 2
    rep.say(f"\n结果: {len(rep.errors)} 个错误，{len(rep.warnings)} 个警告")
    for e in rep.errors:
        rep.say("  ERROR " + e)
    for w in rep.warnings:
        rep.say("  WARN  " + w)
    rep.say("判定: " + ("PASS（无错误）" if not rep.errors else "FAIL"))
    out = "\n".join(rep.lines) + "\n"
    sys.stdout.write(out)
    if args.report:
        args.report.write_text(out, encoding="utf-8", newline="\n")
    return 0 if not rep.errors else 1


if __name__ == "__main__":
    sys.exit(main())
