#!/usr/bin/env python3
"""Text-side checker for the Japanese extension batch: the Japanese seed set and the expanded corpus (JA-PLAN r1 2.3).

Standard library only; never reads audio, never calls a network service or a model.

    python -I check_seed_ja.py seed-ja.jsonl --profile seed-ja --report check_seed_ja.out.txt \
        --exclude ../../corpus/natural-flow.zh-CN.jsonl --exclude-candidates ../../candidates.json
    python -I check_seed_ja.py corpus-ja-v1.jsonl --profile full-ja --exclude ... --exclude-candidates ...
    python -I check_seed_ja.py --print-plan

Exit code 0 = no errors (warnings allowed), 1 = errors, 2 = usage/IO.

The plan constants are the design values of JA-PLAN r1 sections 1.2-1.5 plus the user's decision of 2026-11-26
(decision 1: plain register normally, polite register for strangers, about 70/30). Register is measured from the text
(です/ます forms outside 「」, and はい/ええ opening an acknowledgement), never taken on trust from the request. Lengths
are in morae (kana one each, small ゃゅょ etc. none, っ ん ー one each; the reading written at expansion time, `morae`,
when present, else tools/ja_reading.heuristic_morae). The Chinese checker check_seed.py is reused for the style-space
constants and the report helpers and is not changed.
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
sys.path.insert(0, str(HERE.parents[1] / "tools"))
import check_seed as cs  # noqa: E402
import ja_numnorm as jn  # noqa: E402
import ja_reading as jr  # noqa: E402

AMBIGUOUS_NUM = re.compile(r"(?<![\dA-Za-z.\-])\d{1,4}[:\-]\d{1,4}(?![\dA-Za-z.\-])")   # not Qwen2-7B, 03-1234-5678

# ---------------------------------------------------------------------------- plan (design values)
CATEGORIES = ("code_mix_work", "daily_life", "explain_breath", "emotional_steady", "banter_curious", "duplex_short",
              "read_hard")
PLAN_TOTAL = {"code_mix_work": 490, "daily_life": 263, "explain_breath": 280, "emotional_steady": 175,
              "banter_curious": 140, "duplex_short": 262, "read_hard": 140}
PLAN_PAIRED_GROUPS = {"code_mix_work": 20, "daily_life": 14, "explain_breath": 14, "emotional_steady": 6,
                      "banter_curious": 6, "duplex_short": 2, "read_hard": 2}
ANCHOR_COLS = cs.PLAN_ANCHOR_COLS                       # study_daily, late_night_low, curious_light, gentle_steady, tired_flat, mid
PLAN_SINGLES = {
    "code_mix_work":    (174, 50, 56, 34, 34, 62),
    "daily_life":       (79, 29, 32, 19, 19, 29),
    "explain_breath":   (100, 31, 19, 28, 15, 31),
    "emotional_steady": (25, 22, 0, 59, 28, 17),
    "banter_curious":   (35, 6, 61, 0, 6, 8),
    "duplex_short":     (147, 39, 10, 21, 16, 21),
    "read_hard":        (85, 12, 12, 8, 4, 11),
}
LENGTH_BANDS = (("XS", 1, 8), ("S", 9, 28), ("M", 29, 63), ("L", 64, 126))
PLAN_LEN_PCT = {c: cs.PLAN_LEN_PCT[c] for c in CATEGORIES}
PLAN_DUR_S = cs.PLAN_DUR_S
LATIN_BANDS = ("J0", "J1", "J2", "J3")
PLAN_LATIN_PCT = {"code_mix_work": (30, 40, 25, 5), "daily_life": (90, 10, 0, 0), "explain_breath": (75, 20, 5, 0),
                  "emotional_steady": (95, 5, 0, 0), "banter_curious": (80, 15, 5, 0), "duplex_short": (90, 10, 0, 0),
                  "read_hard": (40, 35, 20, 5)}
REGISTERS = ("plain", "polite")
PLAN_POLITE_SHARE = {"code_mix_work": 0.30, "daily_life": 0.35, "explain_breath": 0.35, "emotional_steady": 0.15,
                     "banter_curious": 0.15, "duplex_short": 0.35, "read_hard": 0.35}
DUPLEX_SUBCAT_TOTAL = {"backchannel": 82, "resume": 65, "self_repair": 62, "reminder": 40, "think_opener": 13}
DUPLEX_PAIR_SUBCATS = {"resume": 1, "reminder": 1}
# Pair exclusions per category (late_night_low, curious_light, gentle_steady, tired_flat): every non-default anchor is
# left out of 16 of the 64 groups; emotional_steady always drops curious_light, banter_curious always gentle_steady.
PAIR_EXCLUDE = {"code_mix_work": (6, 4, 4, 6), "daily_life": (4, 3, 3, 4), "explain_breath": (4, 3, 3, 4),
                "emotional_steady": (0, 6, 0, 0), "banter_curious": (0, 0, 6, 0), "duplex_short": (1, 0, 0, 1),
                "read_hard": (1, 0, 0, 1)}
ACK_REPEAT_MAX = 8                 # identical acknowledgement texts (blueprint 15, scaled to the batch)
HOLDOUT_PER_ANCHOR = 4

# ---------------------------------------------------------------------------- text rules
HIRA, KATA = "ぁ-ゖ", "ァ-ヺ"
KANA_CH = re.compile(f"[{HIRA}{KATA}ーゝゞヽヾ]")
KANJI_CH = re.compile(r"[㐀-䶿一-鿿々]")
JA_PUNCT = set("。、？！…「」『』（）〜・")
LATIN_SEGMENT_PUNCT = set(".-/%+:_',#")
JA_CHAR = f"[{HIRA}{KATA}ー々一-鿿。、？！…「」『』（）〜・]"
SPACE_RULE = re.compile(f"{JA_CHAR}\\s|\\s{JA_CHAR}")
LATIN_TOKEN = re.compile(r"[A-Za-z][A-Za-z0-9'’_\-.]*[A-Za-z0-9]|[A-Za-z]")
NUMLAT_TOKEN = re.compile(r"(?<![A-Za-z0-9_.\-])\d+(?:\.\d+)?[A-Za-z]+")
NUMBER_TOKEN = re.compile(r"(?<![A-Za-z0-9_.\-])\d+(?:[.,:/]\d+)*(?![A-Za-z0-9]|[.,:/]\d)")   # no partial 44 of 44.1kHz
KATAKANA_WORD = re.compile(f"[{KATA}][{KATA}ー]+")
SURU_RE = re.compile(f"(?:[{KATA}][{KATA}ー]+|[A-Za-z]+)(?:する|した|して|しな|しよう|しとい|しとく|しちゃ|される|させ|しま|すれ|しろ|せず|しっ)")
# JIS X 0208 level-2 kanji that are everyday words (淹れる, 曖昧, 餃子 ...); the rest of level 2 is W_JA_RARE
LEVEL2_WHITELIST = set("曖淹餃丼茹炒苺揉眩痒滲躓罠嗅頷呟鬱")
# Review 2026-11-27: ます/ました count only after a 連用形 (kana or kanji), never after the plain -masu verb stems
# (覚ます 冷ます 醒ます 済ます 澄ます 励ます 騙す 晦ます 悩ます 凹ます; in kana さます すます だます らます やます こます);
# ますます is an adverb; ですます調 and くださいって言えば are talk about politeness, not polite speech.
PLAIN_MASU_STEM = "さすだらやこ覚冷醒済澄励騙晦悩凹"
POLITE_RE = re.compile(r"です(?!ます)|でした|でしょう|(?<=[ぁ-ゖ一-鿿々])(?<![" + PLAIN_MASU_STEM + r"])ま(?:す|した)|"
                       r"ません|ましょう|ませ(?=ん|んか)|ください(?!って(?:言|い[うえ]|書)|と言|とか)")   # 待ってくださいってば is polite
QUOTE_RE = re.compile(r"「[^」]*」|『[^』]*』")
ACK_POLITE_START = re.compile(r"^(はい|ええ)")
E_PERSONA = ("ご主人様", "お兄ちゃん", "ダーリン", "ハニー", "愛してる", "ですぅ", "ますぅ", "ぷんぷん", "かしこまりました",
             "承知いたしました", "お手伝いできること", "AIとして", "人工知能として", "いらっしゃいませ")
E_PERSONA_FINAL = ("にゃ", "にゃん")
W_PERSONA = ("あなた", "君", "お前", "あたし", "僕", "俺", "マジ", "やばい", "すごーい", "わー", "きゃー", "えーっ", "大好き",
             "ずっと一緒", "寂しい", "会いたい", "キス", "ぎゅっ", "ちゅー", "させていただ", "申し訳ございません")
W_PERSONA_FINAL = ("かしら", "わよ", "のよ", "っす", "なのだ")
LAUGH_WORDS = ("えへへ", "うふふ", "あはは", "ふふっ", "ははは", "へへっ", "（笑）", "(笑)")
FILLERS = ("えっと", "あの", "えー", "うーん", "まあ")
STACK_RE = re.compile("(" + "|".join(FILLERS) + r")[、,…\s]*(" + "|".join(FILLERS) + r")(?=[、。…？！]|$)|うんうんうん")
# Shape of the acknowledgement subcats (spot check 2026-11-27: a think opener with content passed as think_opener)
THINK_START = re.compile(r"^(えっと|ええと|えーと|ええっと|うーん|うーむ|んー|ちょっと待って|待って|そうだな|そうだね|そうですね|なんだろう|"
                         r"どうかな|どうだろう|考えさせて|少し待って|ちょっと考え)")
BACKCHANNEL_START = re.compile(r"^(うん|ううん|へえ|へー|ふーん|そっか|そうか|そうなんだ|そうなの|なるほど|たしかに|確かに|わかった|分かった|"
                               r"了解|そうそう|ほんと|本当|あ、|ああ|はい|ええ|そうですね|そうなんですね|そうでしたか|おお)")
SENT_END = "。？！"
CLAUSE_SPLIT = re.compile(r"[、。？！…「」『』（）]")
MAX_MORAE = 126
DROP_WARNINGS = ("W_JA_RARE", "W_JA_KANA", "W_PERSONA_JA")   # assemble_ja drops lines with these
# Built-in readings for common Latin terms (English reading, written in katakana for QC matching; user 2026-11-26:
# proper nouns and code terms keep their English reading). A line may also give its own readings.
TERMS = {"GPU": "ジーピーユー", "CPU": "シーピーユー", "PR": "ピーアール", "CI": "シーアイ", "SSH": "エスエスエイチ",
         "OOM": "オーオーエム", "API": "エーピーアイ", "JSON": "ジェイソン", "YAML": "ヤムル", "PDF": "ピーディーエフ",
         "URL": "ユーアールエル", "README": "リードミー", "Docker": "ドッカー", "GitHub": "ギットハブ", "PyTorch": "パイトーチ",
         "Overleaf": "オーバーリーフ", "Slack": "スラック", "main": "メイン", "config": "コンフィグ", "loss": "ロス",
         "epoch": "エポック", "seed": "シード", "baseline": "ベースライン", "eval": "イーバル", "dev": "デブ", "OK": "オーケー",
         "Python": "パイソン", "Git": "ギット", "VS Code": "ブイエスコード", "Linux": "リナックス", "Wi-Fi": "ワイファイ",
         "USB": "ユーエスビー", "CUDA": "クーダ", "LaTeX": "ラテック", "Zoom": "ズーム", "AI": "エーアイ", "LLM": "エルエルエム",
         # unit symbols left in Latin when a number carries them (ja_numnorm reads the common ones aloud)
         "GB": "ギガバイト", "MB": "メガバイト", "TB": "テラバイト", "GHz": "ギガヘルツ", "kHz": "キロヘルツ", "bit": "ビット",
         "dpi": "ディーピーアイ", "ppm": "ピーピーエム"}

# ---------------------------------------------------------------------------- profiles
PROFILES = {
    "seed-ja": {"min_total": 60, "max_total": 200, "category_min": {c: 6 for c in CATEGORIES},
                "duplex_subcat_min": {"backchannel": 2, "resume": 2, "self_repair": 2, "reminder": 2, "think_opener": 1},
                "polite_share": (0.18, 0.42), "latin_line_share": (0.2, 0.55), "pair_groups_min": 2,
                "opener_warn": 0.08, "opener_error": 0.12, "first_unit_warn": 0.25, "ending_warn": 0.15,
                "ngram4_warn": (4, 0.04), "ngram4_error": (6, 0.08), "jaccard_warn": 0.35, "jaccard_error": 0.5,
                "require_split": False},
    "full-ja": {"min_total": 1700, "max_total": 1800, "category_tol": 0.02, "anchor_tol": 0.02, "length_tol": 0.04,
                "latin_tol": 0.04, "polite_tol": 0.03, "paired_share": (0.12, 0.18), "paired_L_max": 0.15,
                "duplex_subcat_min": {"backchannel": 70, "resume": 55, "self_repair": 55, "reminder": 34,
                                      "think_opener": 10},
                "latin_terms_min": 120, "top40_min_count": 4, "katakana_words_min": 150, "cmw_no_foreign_max": 0.10,
                "suru_min": 60, "opener_warn": 0.02, "opener_error": 0.03, "first_unit_warn": 0.15, "ending_warn": 0.10,
                "ngram4_warn": (16, 0.01), "ngram4_error": (32, 0.02), "jaccard_warn": 0.35, "jaccard_error": 0.5,
                "require_split": True, "holdout_per_anchor": HOLDOUT_PER_ANCHOR, "dev_test_pair_groups_min": 8,
                "family_max_share": 0.01},
}

REQUIRED = {"id": str, "text": str, "anchor": str, "coords": list, "category": str, "fish_control": str, "notes": str,
            "family": str, "lang": str, "register": str, "readings": dict}


# ---------------------------------------------------------------------------- analysis
def jis_level(ch):
    """1 or 2 for JIS X 0208 kanji levels, 0 when Shift_JIS cannot encode it (simplified forms such as 们 这 说)."""
    try:
        b = ch.encode("shift_jis")
    except UnicodeEncodeError:
        return 0
    if len(b) != 2:
        return 0
    return 2 if int.from_bytes(b, "big") >= 0x989F else 1


def latin_tokens(text):
    return LATIN_TOKEN.findall(text) + NUMLAT_TOKEN.findall(text)


def measured_register(text, subcat=None):
    bare = QUOTE_RE.sub("", text).replace("ますます", "")
    if POLITE_RE.search(bare):
        return "polite"
    if subcat in cs.ACK_SUBCATS and ACK_POLITE_START.match(bare):
        return "polite"
    return "plain"


def latin_band(words, latin_morae, total_morae):
    n = len(words)
    if n == 0:
        return "J0"
    if n >= 4 or (total_morae and latin_morae / total_morae > 0.40):
        return "J3"
    return "J1" if n == 1 else "J2"


def length_band(m):
    for name, lo, hi in LENGTH_BANDS:
        if lo <= m <= hi:
            return name
    return None


def units(text):
    """Opener/ending units: each kana or kanji character, each Latin word, each number."""
    return re.findall(f"[{HIRA}{KATA}ー々一-鿿]|[A-Za-z][A-Za-z0-9'’_\\-.]*|\\d+(?:\\.\\d+)?", text)


def analyse(text, rec=None):
    rec = rec or {}
    words = jr.latin_words(text)
    lat_m = sum(jr.latin_word_morae(w) for w in words)
    h = jr.heuristic_morae(text)
    m = rec.get("morae") if isinstance(rec.get("morae"), int) and not isinstance(rec.get("morae"), bool) else None
    total = m if m is not None else h
    kana = len(KANA_CH.findall(text))
    kanji = len(KANJI_CH.findall(text))
    return {"morae": total, "heuristic": h, "len": length_band(total), "latin": latin_tokens(text), "latin_words": words,
            "latin_band": latin_band(words, lat_m, total), "kana": kana, "kanji": kanji,
            "kana_ratio": kana / (kana + kanji) if kana + kanji else 1.0,
            "register": measured_register(text, rec.get("subcat")), "units": units(text),
            "katakana": KATAKANA_WORD.findall(text), "suru": len(SURU_RE.findall(text))}


def final_part(text):
    return re.sub(r"[。？！…、\s」』）]+$", "", text)


def has_word(text, w):
    """Katakana words match whole words only (テキスト is not キス, マジック is not マジ)."""
    if re.fullmatch(f"[{KATA}ー]+", w):
        return re.search(f"(?<![{KATA}ー]){re.escape(w)}(?![{KATA}ー])", text) is not None
    return w in text


def covered(token, readings):
    """A built-in term, or a readings key holding the token as a whole token (review 2026-11-27: 3 is not covered by
    a key 30分 or GPU3, log not by login); a number may carry its counter in the key (3本 covers 3), and a Latin
    token glued to a number (the e-4 of 1e-4, the B of 1.7B) is covered by a key holding the whole glued token."""
    if token in TERMS:
        return True
    if token[0].isdigit():
        pat = rf"(?<![A-Za-z0-9_.\-]){re.escape(token)}(?![0-9A-Za-z]|[.,:/]\d)"
    else:
        pat = rf"(?<![A-Za-z_]){re.escape(token)}(?![A-Za-z0-9_])"
    return any(re.search(pat, k) for k in readings if isinstance(k, str))


# ---------------------------------------------------------------------------- per-record
def check_coords(rec, rep, rid):
    anchor, sub, c = rec["anchor"], rec.get("subcat"), rec["coords"]
    if len(c) != 4 or not all(cs.is_num(x) for x in c):
        rep.err("E_COORDS", f"{rid}: coords 必须是 4 个有限浮点数")
        return
    for i, x in enumerate(c):
        lo, hi = cs.OPERATING_BOX[i]
        if not lo - 1e-9 <= x <= hi + 1e-9:
            rep.err("E_COORDS", f"{rid}: {cs.AXES[i]}={x} 超出目标框 [{lo},{hi}]")
    if anchor == cs.MID:
        tw = rec.get("toward")
        if tw not in cs.ANCHORS or tw == cs.DEFAULT_ANCHOR:
            rep.err("E_ANCHOR", f"{rid}: mid 需要 toward ∈ 非默认锚")
            return
        a = cs.ANCHORS[tw]
        lam = sum(x * y for x, y in zip(c, a)) / sum(y * y for y in a)
        if not 0.3 <= lam <= 0.7 or max(abs(x - lam * y) for x, y in zip(c, a)) > 0.02:
            rep.err("E_COORDS", f"{rid}: mid 坐标应为 λ·{tw}，λ∈[0.3,0.7]")
    elif anchor in cs.ANCHORS:
        exp = list(cs.ANCHORS[anchor])
        if sub in cs.ACK_SUBCATS:
            exp = [max(lo, min(hi, x)) for x, (lo, hi) in zip(exp, cs.ACK_LIMITS)]
        if max(abs(x - y) for x, y in zip(c, exp)) > 1e-6:
            rep.err("E_COORDS", f"{rid}: {anchor} 坐标应为 {exp}，实际 {c}")
    else:
        rep.err("E_ANCHOR", f"{rid}: 未知锚 {anchor}")


def check_text(text, rep, rid, readings=None, subcat=None, register=None, rec=None):
    """Text rules of JA-PLAN 2.3 for one line; returns the analysis. readings=None skips E_JA_READING."""
    a = analyse(text, rec)
    odd, hanzi, rare = set(), set(), set()
    for ch in text:
        if KANA_CH.match(ch) or ch in JA_PUNCT or ch == "々":
            continue
        if KANJI_CH.match(ch):
            lvl = jis_level(ch)
            if lvl == 0:
                hanzi.add(ch)
            elif lvl == 2 and ch not in LEVEL2_WHITELIST:
                rare.add(ch)
            continue
        if ch.isascii() and (ch.isalnum() or ch in LATIN_SEGMENT_PUNCT or ch == " "):
            continue
        odd.add(ch)
    if odd:
        rep.err("E_JA_SCRIPT", f"{rid}: 不允许的字符 {''.join(sorted(odd))}")
    if hanzi:
        rep.err("E_JA_HANZI", f"{rid}: Shift_JIS 编码不出的汉字（多为简体字）{''.join(sorted(hanzi))}")
    if rare:
        rep.warn("W_JA_RARE", f"{rid}: JIS 第二水准汉字 {''.join(sorted(rare))}")
    if not a["kana"]:
        rep.err("E_JA_NOKANA", f"{rid}: 一个假名都没有")
    elif a["kana_ratio"] < 0.20:
        rep.err("E_JA_KANA", f"{rid}: 假名比例 {a['kana_ratio']:.2f} < 0.20")
    elif a["kana_ratio"] < 0.35:
        rep.warn("W_JA_KANA", f"{rid}: 假名比例 {a['kana_ratio']:.2f} < 0.35")
    if text != text.strip() or "  " in text or SPACE_RULE.search(text):
        rep.err("E_JA_SPACE", f"{rid}: 日文字符旁有空格，或首尾/连续空格")
    if not (text and (text[-1] in SENT_END or text.endswith("……"))):
        rep.err("E_JA_END", f"{rid}: 句末不是「。？！」或「……」")
    if re.search(r"[\[\]<>]", text):
        rep.err("E_JA_SCRIPT", f"{rid}: 不得含方括号或尖括号")
    for w in E_PERSONA:
        if has_word(text, w):
            rep.err("E_PERSONA_JA", f"{rid}: 含禁用语「{w}」")
    fp = final_part(text)
    for w in E_PERSONA_FINAL:
        if fp.endswith(w):
            rep.err("E_PERSONA_JA", f"{rid}: 句尾「{w}」")
    for w in W_PERSONA:
        if has_word(text, w):
            rep.warn("W_PERSONA_JA", f"{rid}: 含需复核的词「{w}」")
    for s in re.split(r"[。？！]", text):
        s = re.sub(r"[…、\s」』）]+$", "", s)
        for w in W_PERSONA_FINAL:
            if s.endswith(w):
                rep.warn("W_PERSONA_JA", f"{rid}: 句尾「{w}」")
    for w in LAUGH_WORDS:
        if w in text:
            rep.err("E_EVENT_WORD", f"{rid}: 笑声词「{w}」（METRICS EVT-04）")
    if re.search(r"笑[。！？…]*$", text) or re.search(f"[{HIRA}{KATA}一-鿿][wｗ]+[。！？…]*$", text):
        rep.err("E_EVENT_WORD", f"{rid}: 句尾的「笑」「w」")
    if STACK_RE.search(text):
        rep.err("E_STACK_JA", f"{rid}: 两个填充词相接，或「うんうんうん」")
    if not 1 <= a["morae"] <= MAX_MORAE:
        rep.err("E_LENGTH", f"{rid}: {a['morae']} 拍，超出 1–{MAX_MORAE}")
    for seg in CLAUSE_SPLIT.split(text):
        if jr.heuristic_morae(seg) > 40:
            rep.warn("W_JA_CLAUSE", f"{rid}: 没有「、」的片段超过 40 拍")
            break
    if a["morae"] != a["heuristic"] and a["heuristic"] and abs(a["morae"] - a["heuristic"]) / a["heuristic"] > 0.25:
        rep.warn("W_MORAE", f"{rid}: 读法拍数 {a['morae']} 与启发式 {a['heuristic']} 相差超过 25%")
    if re.search(r"\d+/\d+", text):
        rep.warn("W_JA_SLASH", f"{rid}: 斜线写法（日期请写「11月26日」，分数请写「3分の1」）")
    left = AMBIGUOUS_NUM.findall(jn.normalize(text))
    if left:                               # ja_numnorm leaves a colon or hyphen pair without time or counter context
        rep.warn("W_JA_NUM_AMBIG", f"{rid}: 「{'、'.join(left)}」没有时刻或助数词语境，规范化保持原样（时刻写「10時半」，"
                                   "范围写「3〜5本」，比分、比例照写即可）")
    clocks = [(m.group(0), jn._clock(m)) for m in jn.CLOCK.finditer(jn.fold_width(text))]
    clocks = [f"{a}→{b}" for a, b in clocks if a != b]
    if clocks:                             # read as a clock time: worth a look (a ratio or timestamp the rules missed)
        rep.warn("W_JA_CLOCK", f"{rid}: 按时刻读：{'、'.join(clocks)}；若是比例、比分或时间码请改写")
    if readings is not None:
        missing = [t for t in latin_tokens(text) if not covered(t, readings)]
        missing += [t for t in NUMBER_TOKEN.findall(text) if not covered(t, readings)]
        if missing:
            rep.err("E_JA_READING", f"{rid}: 没有读法：{'、'.join(dict.fromkeys(missing))}")
    if subcat == "think_opener" and (not THINK_START.match(text) or "？" in text or a["morae"] > 16):
        rep.err("E_JA_SUBCAT", f"{rid}: 思考起头只写「えっと……」「うーん……」一类，不带内容或问句")
    if subcat == "backchannel" and (not BACKCHANNEL_START.match(text) or a["morae"] > 12):
        rep.err("E_JA_SUBCAT", f"{rid}: 相槌须以相槌词开头，且不超过 12 拍")
    if register is not None:
        if register not in REGISTERS:
            rep.err("E_REGISTER", f"{rid}: register 应为 plain 或 polite")
        elif a["register"] != register:
            rep.err("E_REGISTER", f"{rid}: 标为 {register}，文字实为 {a['register']}")
    return a


def check_record(rec, rep, info):
    rid = rec.get("id", "<no id>")
    for key, typ in REQUIRED.items():
        if key not in rec:
            rep.err("E_SCHEMA", f"{rid}: 缺字段 {key}")
            return False
        if not isinstance(rec[key], typ):
            rep.err("E_SCHEMA", f"{rid}: 字段 {key} 类型应为 {typ.__name__}")
            return False
    if not re.fullmatch(r"[A-Za-z0-9_\-]+", rid):
        rep.err("E_SCHEMA", f"{rid}: id 只能含字母、数字、-、_")
    if rec["lang"] != "ja":
        rep.err("E_SCHEMA", f"{rid}: lang 必须是 ja")
    if rec["fish_control"] != rec["text"]:
        rep.err("E_CONTROL_LAYER", f"{rid}: 日语行不带任何标签，fish_control 须与 text 逐字相同")
    if not all(isinstance(v, str) for v in rec["readings"].values()):
        rep.err("E_SCHEMA", f"{rid}: readings 的值须为字符串")
    cat, sub = rec["category"], rec.get("subcat")
    if cat not in CATEGORIES:
        rep.err("E_CATEGORY", f"{rid}: 未知类别 {cat}（日语批不含 pure_en）")
    if cat == "duplex_short" and sub not in cs.DUPLEX_SUBCATS:
        rep.err("E_SUBCAT", f"{rid}: duplex_short 需要 subcat")
    if cat != "duplex_short" and sub is not None:
        rep.err("E_SUBCAT", f"{rid}: 只有 duplex_short 使用 subcat")
    if not rec["notes"].strip():
        rep.err("E_SCHEMA", f"{rid}: notes 为空")
    check_coords(rec, rep, rid)
    a = check_text(rec["text"], rep, rid, rec["readings"], sub, rec["register"], rec)
    if "latin_band" in rec and rec["latin_band"] != a["latin_band"]:
        rep.err("E_SCHEMA", f"{rid}: latin_band 标为 {rec['latin_band']}，实测 {a['latin_band']}")
    info.update(a)
    return True


# ---------------------------------------------------------------------------- corpus level
def plan_anchor_lines():
    pg = sum(PLAN_PAIRED_GROUPS.values())
    out = {a: sum(PLAN_SINGLES[c][i] for c in CATEGORIES) for i, a in enumerate(ANCHOR_COLS)}
    out[cs.DEFAULT_ANCHOR] += pg
    excl = [sum(PAIR_EXCLUDE[c][i] for c in CATEGORIES) for i in range(4)]
    for i, a in enumerate(("late_night_low", "curious_light", "gentle_steady", "tired_flat")):
        out[a] += pg - excl[i]
    return out


def run(records, profile_name, rep):
    prof = PROFILES[profile_name]
    ok, infos, seen = [], [], set()
    for rec in records:
        info = {}
        if rec.get("id") in seen:
            rep.err("E_DUP_ID", f"重复 id {rec.get('id')}")
        seen.add(rec.get("id"))
        if check_record(rec, rep, info):
            ok.append(rec)
            infos.append(info)
    n = len(ok)
    rep.say(f"档案（profile）: {profile_name}    记录数: {len(records)}    通过字段检查: {n}")
    if not n:
        return
    if not prof["min_total"] <= n <= prof["max_total"]:
        rep.err("E_QUOTA_TOTAL", f"总数 {n} 不在 [{prof['min_total']}, {prof['max_total']}]")
    total_plan = sum(PLAN_TOTAL.values())
    cat_c = collections.Counter(r["category"] for r in ok)
    rep.say("\n[1] 类别")
    for c in CATEGORIES:
        rep.say(cs.share_line(c, cat_c[c], n))
        if "category_min" in prof and cat_c[c] < prof["category_min"][c]:
            rep.err("E_QUOTA_CAT", f"{c}: {cat_c[c]} < {prof['category_min'][c]}")
        if "category_tol" in prof and abs(cat_c[c] / n - PLAN_TOTAL[c] / total_plan) > prof["category_tol"]:
            rep.err("E_QUOTA_CAT", f"{c}: 占比 {cat_c[c] / n:.3f} 偏离目标 {PLAN_TOTAL[c] / total_plan:.3f}")
    sub_c = collections.Counter(r.get("subcat") for r in ok if r["category"] == "duplex_short")
    rep.say("    duplex_short 子类: " + ", ".join(f"{k}={sub_c[k]}" for k in sorted(cs.DUPLEX_SUBCATS)))
    for k, m in prof["duplex_subcat_min"].items():
        if sub_c[k] < m:
            rep.err("E_QUOTA_SUBCAT", f"duplex_short/{k}: {sub_c[k]} < {m}")
    rep.say("\n[2] 锚")
    anc_c = collections.Counter(r["anchor"] for r in ok)
    plan_a = plan_anchor_lines()
    for a in ANCHOR_COLS:
        rep.say(cs.share_line(a, anc_c[a], n))
        if "anchor_tol" in prof and abs(anc_c[a] / n - plan_a[a] / total_plan) > prof["anchor_tol"]:
            rep.err("E_ANCHOR_BALANCE", f"{a}: 占比 {anc_c[a] / n:.3f} 偏离目标 {plan_a[a] / total_plan:.3f}")
    rep.say("\n[3] 语体（实测）")
    pol = sum(1 for i in infos if i["register"] == "polite")
    rep.say(cs.share_line("polite 敬体", pol, n))
    if "polite_share" in prof:
        lo, hi = prof["polite_share"]
        if not lo <= pol / n <= hi:
            rep.err("E_QUOTA_REGISTER", f"敬体占比 {pol / n:.3f} 不在 [{lo},{hi}]")
    if "polite_tol" in prof:
        want = sum(PLAN_TOTAL[c] * PLAN_POLITE_SHARE[c] for c in CATEGORIES) / total_plan
        if abs(pol / n - want) > prof["polite_tol"]:
            rep.err("E_QUOTA_REGISTER", f"敬体占比 {pol / n:.3f} 偏离目标 {want:.3f}（用户 2026-11-26：约七三开）")
    rep.say("\n[4] 长度档（拍：XS 1–8，S 9–28，M 29–63，L 64–126）")
    len_c = collections.Counter(i["len"] for i in infos)
    for i_b, (name, _, _) in enumerate(LENGTH_BANDS):
        rep.say(cs.share_line(name, len_c[name], n))
        if "length_tol" in prof:
            t = sum(PLAN_TOTAL[c] * PLAN_LEN_PCT[c][i_b] / 100 for c in CATEGORIES) / total_plan
            if abs(len_c[name] / n - t) > prof["length_tol"]:
                rep.err("E_QUOTA_LEN", f"{name} 占比 {len_c[name] / n:.3f} 偏离目标 {t:.3f}")
    mor = sorted(i["morae"] for i in infos)
    rep.say(f"    拍数 中位数 {mor[len(mor) // 2]}，最小 {mor[0]}，最大 {mor[-1]}；拍数来源 "
            + ", ".join(f"{k}={v}" for k, v in collections.Counter(r.get("morae_source", "heuristic") for r in ok).items()))
    rep.say("\n[5] 拉丁档（J0 无，J1 一词，J2 2–3 词，J3 4 词以上或拉丁拍数 > 40%）")
    lat_c = collections.Counter(i["latin_band"] for i in infos)
    for i_b, b in enumerate(LATIN_BANDS):
        rep.say(cs.share_line(b, lat_c[b], n))
        if "latin_tol" in prof:
            t = sum(PLAN_TOTAL[c] * PLAN_LATIN_PCT[c][i_b] / 100 for c in CATEGORIES) / total_plan
            if abs(lat_c[b] / n - t) > prof["latin_tol"]:
                rep.err("E_QUOTA_LATIN", f"{b} 占比 {lat_c[b] / n:.3f} 偏离目标 {t:.3f}")
    if "latin_line_share" in prof:
        lo, hi = prof["latin_line_share"]
        share = (n - lat_c["J0"]) / n
        if not lo <= share <= hi:
            rep.err("E_QUOTA_LATIN", f"含拉丁字母的行占 {share:.3f} 不在 [{lo},{hi}]")
    terms = collections.Counter(w for i in infos for w in i["latin_words"])
    kata = collections.Counter(w for i in infos for w in i["katakana"])
    suru = sum(i["suru"] for i in infos)
    cmw = [i for r, i in zip(ok, infos) if r["category"] == "code_mix_work"]
    no_foreign = sum(1 for i in cmw if not i["latin_words"] and not i["katakana"])
    rep.say(f"    不同拉丁词 {len(terms)}，不同片假名词 {len(kata)}，外来语动词＋する {suru} 处；"
            f"代码混说里既无拉丁词也无片假名的行 {no_foreign}/{len(cmw)}")
    rep.say("    高频拉丁词: " + ", ".join(f"{w}×{c}" for w, c in terms.most_common(20)))
    if profile_name == "full-ja":
        if len(terms) < prof["latin_terms_min"]:
            rep.err("E_COVERAGE", f"不同拉丁词 {len(terms)} < {prof['latin_terms_min']}")
        top = terms.most_common(40)
        if len(top) == 40 and top[-1][1] < prof["top40_min_count"]:
            rep.err("E_COVERAGE", f"高频前 40 拉丁词中最少的只出现 {top[-1][1]} 次 < {prof['top40_min_count']}")
        if len(kata) < prof["katakana_words_min"]:
            rep.err("E_COVERAGE", f"不同片假名词 {len(kata)} < {prof['katakana_words_min']}")
        if cmw and no_foreign / len(cmw) > prof["cmw_no_foreign_max"]:
            rep.err("E_COVERAGE", f"代码混说里既无拉丁词也无外来语的行占 {no_foreign / len(cmw):.3f} > {prof['cmw_no_foreign_max']}")
        if suru < prof["suru_min"]:
            rep.err("E_COVERAGE", f"外来语动词＋する {suru} < {prof['suru_min']}")
    # pairs
    groups = collections.defaultdict(list)
    for r in ok:
        if r.get("pair_group"):
            groups[r["pair_group"]].append(r)
    rep.say(f"\n[6] 同文四锚组: {len(groups)} 组，{sum(len(g) for g in groups.values())} 条")
    excluded = collections.Counter()
    for gid, g in sorted(groups.items()):
        anchors = [r["anchor"] for r in g]
        problems = []
        if len(g) != 4:
            problems.append(f"成员 {len(g)} ≠ 4")
        if len({r["text"] for r in g}) != 1:
            problems.append("文本不完全相同")
        if len({(r["category"], r.get("subcat"), r["register"]) for r in g}) != 1:
            problems.append("类别或语体不一致")
        if len({r["family"] for r in g}) != 1:
            problems.append("family 不一致")
        if len(set(anchors)) != len(anchors) or cs.DEFAULT_ANCHOR not in anchors or cs.MID in anchors:
            problems.append("锚须互不相同、含默认锚、不含 mid")
        if prof["require_split"] and len({r.get("split") for r in g}) != 1:
            problems.append("split 不一致")
        if problems:
            rep.err("E_PAIR", f"{gid}: " + "；".join(problems))
        for a in cs.ANCHORS:
            if a != cs.DEFAULT_ANCHOR and a not in anchors:
                excluded[a] += 1
    rep.say("    各非默认锚被排除的组数: " + ", ".join(f"{a}={excluded[a]}" for a in cs.ANCHORS if a != cs.DEFAULT_ANCHOR))
    if "pair_groups_min" in prof and len(groups) < prof["pair_groups_min"]:
        rep.err("E_PAIR", f"同文四锚组 {len(groups)} < {prof['pair_groups_min']}")
    if "paired_share" in prof:
        share = sum(len(g) for g in groups.values()) / n
        lo, hi = prof["paired_share"]
        if not lo <= share <= hi:
            rep.err("E_PAIR", f"配对子集占比 {share:.3f} 不在 [{lo},{hi}]")
        paired = [i for r, i in zip(ok, infos) if r.get("pair_group")]
        if paired and sum(1 for i in paired if i["len"] == "L") / len(paired) > prof["paired_L_max"]:
            rep.err("E_PAIR", f"配对子集中 L 档占比超过 {prof['paired_L_max']}")
    # duplicates
    by_text = collections.defaultdict(list)
    for r in ok:
        by_text[r["text"]].append(r)
    for t, rs in by_text.items():
        owners = {r.get("pair_group") or r["id"] for r in rs}
        if len(owners) <= 1:
            continue
        if all(r.get("subcat") in cs.ACK_SUBCATS for r in rs):
            if len(rs) > ACK_REPEAT_MAX:
                rep.err("E_DUP_TEXT", f"应答类文本「{t}」重复 {len(rs)} 次 > {ACK_REPEAT_MAX}")
        else:
            rep.err("E_DUP_TEXT", f"文本在不同组/记录间重复 {len(rs)} 次：{t}")
    template_checks(ok, infos, prof, rep)
    if prof["require_split"]:
        split_checks(ok, prof, rep, groups)


def ngrams4(text):
    out = set()
    for run_ in re.findall(f"[{HIRA}{KATA}ー々一-鿿]+", text):
        for k in range(len(run_) - 3):
            g = run_[k:k + 4]
            if re.search(f"[{KATA}一-鿿々]", g):      # pure-hiragana grammar fragments are not counted
                out.add(g)
    return out


def template_checks(ok, infos, prof, rep):
    uniq = {}
    for r, i in zip(ok, infos):
        uniq.setdefault(r["text"], (r, i))
    texts = list(uniq)
    m = len(texts)
    non_ack = [t for t in texts if uniq[t][0].get("subcat") not in cs.ACK_SUBCATS]
    rep.say(f"\n[7] 模板重复（唯一文本 {m} 条；开头与结尾统计排除应答类，余 {len(non_ack)} 条）")
    if not non_ack:
        return
    op2, op1, end = collections.Counter(), collections.Counter(), collections.Counter()
    for t in non_ack:
        u = uniq[t][1]["units"]
        op2["".join(u[:2])] += 1
        op1[u[0] if u else ""] += 1
        end["".join(u[-2:])] += 1
    for name, cnt, warn_key, err_key in (("开头（两单位）", op2, "opener_warn", "opener_error"),
                                          ("首单位", op1, "first_unit_warn", None), ("结尾", end, "ending_warn", None)):
        top, c = cnt.most_common(1)[0]
        rep.say(f"    最常见{name}「{top}」 {c} 次 = {100 * c / len(non_ack):.1f}%；前五: "
                + ", ".join(f"{k}×{v}" for k, v in cnt.most_common(5)))
        if err_key and c / len(non_ack) > prof[err_key]:
            rep.err("E_TEMPLATE", f"{name}「{top}」占 {c / len(non_ack):.3f} > {prof[err_key]}")
        elif c / len(non_ack) > prof[warn_key]:
            rep.warn("W_TEMPLATE", f"{name}「{top}」占 {c / len(non_ack):.3f} > {prof[warn_key]}")
    df = collections.Counter()
    for t in texts:
        df.update(ngrams4(t))
    wmin, wshare = prof["ngram4_warn"]
    emin, eshare = prof["ngram4_error"]
    rep.say("    最高频四字片段（含汉字或片假名）: " + ", ".join(f"{g}×{c}" for g, c in df.most_common(8)))
    for g, c in df.most_common():
        if c < wmin:
            break
        if c >= emin and c / m >= eshare:
            rep.err("E_TEMPLATE", f"四字片段「{g}」出现在 {c} 条文本（{c / m:.3f}）")
        elif c / m >= wshare:
            rep.warn("W_TEMPLATE", f"四字片段「{g}」出现在 {c} 条文本（{c / m:.3f}）")
    sets = [cs.trigram_set(t) for t in texts]
    fam = [uniq[t][0]["family"] for t in texts]
    index = collections.defaultdict(list)
    for k, s in enumerate(sets):
        for g in s:
            index[g].append(k)
    cand = collections.Counter()
    for ks in index.values():
        if len(ks) > 200:
            continue
        for x in range(len(ks)):
            for y in range(x + 1, len(ks)):
                cand[(ks[x], ks[y])] += 1
    worst = 0.0
    for (x, y), shared in cand.items():
        if fam[x] == fam[y]:
            continue
        jac = shared / len(sets[x] | sets[y])
        worst = max(worst, jac)
        if jac >= prof["jaccard_error"]:
            rep.err("E_NEAR_DUP", f"近重复（3-gram Jaccard {jac:.2f}）：{texts[x]} | {texts[y]}")
        elif jac >= prof["jaccard_warn"]:
            rep.warn("W_NEAR_DUP", f"相似（3-gram Jaccard {jac:.2f}）：{texts[x]} | {texts[y]}")
    rep.say(f"    跨 family 最大 3-gram Jaccard = {worst:.2f}")
    key_fams = collections.defaultdict(set)
    for r in ok:
        key_fams[re.sub(r"[^\w]", "", r["text"].lower())].add(r["family"])
    for k, fs in sorted(key_fams.items()):
        if len(fs) > 1:
            rep.err("E_NEAR_DUP", f"去掉标点后相同的文本「{k}」分属 {len(fs)} 个 family")


def split_checks(ok, prof, rep, groups):
    rep.say("\n[8] 切分（按 text family）")
    splits = ("train", "dev", "test", "style_holdout")
    fam_split, split_c, fam_size = collections.defaultdict(set), collections.Counter(), collections.Counter()
    for r in ok:
        s = r.get("split")
        if s not in splits:
            rep.err("E_SPLIT", f"{r['id']}: split 必须 ∈ {'/'.join(splits)}")
        fam_split[r["family"]].add(s)
        split_c[s] += 1
        fam_size[r["family"]] += 1
    for f, ss in fam_split.items():
        if len(ss) > 1:
            rep.err("E_SPLIT", f"family {f} 跨越多个 split: {sorted(map(str, ss))}")
    for s in splits:
        rep.say(cs.share_line(s, split_c[s], len(ok)))
    biggest = max(fam_size.values())
    rep.say(f"    family {len(fam_size)} 个；最大 family {biggest} 行（{biggest / len(ok):.3%}）")
    if biggest / len(ok) > prof["family_max_share"]:
        rep.warn("W_FAMILY", f"最大 family {biggest} 行超过 {prof['family_max_share']:.0%}，请实验员复核 0.35 阈值")
    ho = collections.Counter(r["anchor"] for r in ok if r.get("split") == "style_holdout")
    for a in cs.ANCHORS:
        if ho[a] != prof["holdout_per_anchor"]:
            rep.err("E_SPLIT", f"风格留出集中 {a} = {ho[a]}，应为 {prof['holdout_per_anchor']}")
    for s in ("dev", "test"):
        k = sum(1 for g in groups.values() if g[0].get("split") == s)
        if k < prof["dev_test_pair_groups_min"]:
            rep.err("E_SPLIT", f"{s} 中同文四锚组 {k} < {prof['dev_test_pair_groups_min']}")


def exclude_texts_from(paths, candidates):
    """Japanese lines of the lock corpus (lang ja or any kana) and the candidates' Japanese reference texts."""
    out = []
    for p in paths:
        for line in Path(p).read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                t = r.get("text")
                if isinstance(t, str) and (r.get("lang") == "ja" or KANA_CH.search(t)):
                    out.append(t)
    for p in candidates:
        c = json.loads(Path(p).read_text(encoding="utf-8"))
        for v in (c.get("reference_clips", {}).get("texts", {}) or {}).values():
            if isinstance(v, str) and KANA_CH.search(v):
                out.append(v)
    return out


def check_excluded(records, exclude, rep, near=0.5):
    ex_sets = [cs.trigram_set(t) for t in exclude]
    hits, worst = 0, 0.0
    for t in sorted({r["text"] for r in records if isinstance(r.get("text"), str)}):
        s = cs.trigram_set(t)
        for k, e in enumerate(exclude):
            jac = len(s & ex_sets[k]) / len(s | ex_sets[k]) if (s or ex_sets[k]) else float(t == e)
            worst = max(worst, jac)
            if t == e or jac >= near:
                rep.err("E_EXCLUDED_OVERLAP", f"与排除集重复或近重复（{jac:.2f}）：{t} | {e}")
                hits += 1
    rep.say(f"\n[9] 排除集：{len(exclude)} 条；命中 {hits}；最大 3-gram Jaccard {worst:.2f}")


def print_plan(rep):
    total = sum(PLAN_TOTAL.values())
    pg = sum(PLAN_PAIRED_GROUPS.values())
    rep.say("日语扩展批算术核对（设计值，JA-PLAN r1 第 1 节 + 用户 2026-11-26 语体七三开）")
    rep.say(f"总条数 {total}；配对组 {pg} × 4 = {4 * pg}；单条 {total - 4 * pg}；唯一文本 {pg + total - 4 * pg}")
    for c in CATEGORIES:
        singles = PLAN_TOTAL[c] - 4 * PLAN_PAIRED_GROUPS[c]
        if sum(PLAN_SINGLES[c]) != singles:
            rep.err("E_PLAN", f"{c}: 单条矩阵行和 {sum(PLAN_SINGLES[c])} ≠ {singles}")
        if sum(PAIR_EXCLUDE[c]) != PLAN_PAIRED_GROUPS[c]:
            rep.err("E_PLAN", f"{c}: 配对排除和 {sum(PAIR_EXCLUDE[c])} ≠ 组数 {PLAN_PAIRED_GROUPS[c]}")
        if sum(PLAN_LEN_PCT[c]) != 100 or sum(PLAN_LATIN_PCT[c]) != 100:
            rep.err("E_PLAN", f"{c}: 百分比之和 ≠ 100")
        rep.say(f"{c:<18s}{''.join(f'{x:>6d}' for x in PLAN_SINGLES[c])}  单条 {singles:>4d}  配对条数 {4 * PLAN_PAIRED_GROUPS[c]:>3d}"
                f"  合计 {PLAN_TOTAL[c]:>4d}  敬体 {PLAN_POLITE_SHARE[c]:.0%}")
    pa = plan_anchor_lines()
    rep.say("含配对后的锚总数: " + ", ".join(f"{a}={pa[a]} ({100 * pa[a] / total:.1f}%)" for a in ANCHOR_COLS))
    if sum(pa.values()) != total:
        rep.err("E_PLAN", "锚总数与总条数不符")
    excl = [sum(PAIR_EXCLUDE[c][i] for c in CATEGORIES) for i in range(4)]
    rep.say(f"各非默认锚被排除的组数（深夜、好奇、温和、倦怠）: {excl}")
    if sum(DUPLEX_SUBCAT_TOTAL.values()) != PLAN_TOTAL["duplex_short"]:
        rep.err("E_PLAN", "全双工子类之和 ≠ duplex_short")
    secs = sum(PLAN_TOTAL[c] * PLAN_LEN_PCT[c][i] / 100 * PLAN_DUR_S[i] for c in CATEGORIES for i in range(4))
    rep.say(f"设计总时长约 {secs / 3600:.2f} 小时/种子")
    lat = [sum(PLAN_TOTAL[c] * PLAN_LATIN_PCT[c][i] / 100 for c in CATEGORIES) / total for i in range(4)]
    rep.say("拉丁档 J0..J3 = " + " / ".join(f"{100 * x:.1f}%" for x in lat))
    pol = sum(PLAN_TOTAL[c] * PLAN_POLITE_SHARE[c] for c in CATEGORIES) / total
    rep.say(f"敬体约 {100 * pol:.1f}%")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("paths", nargs="*", type=Path)
    ap.add_argument("--profile", choices=sorted(PROFILES), default="seed-ja")
    ap.add_argument("--report", type=Path)
    ap.add_argument("--print-plan", action="store_true")
    ap.add_argument("--exclude", type=Path, action="append", default=[], help="JSONL whose Japanese lines are excluded")
    ap.add_argument("--exclude-candidates", type=Path, action="append", default=[],
                    help="candidates.json: its Japanese reference texts are excluded")
    args = ap.parse_args(argv)
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except (AttributeError, ValueError):
        pass
    rep = cs.Report()
    if args.print_plan:
        print_plan(rep)
    if args.paths:
        records = []
        for p in args.paths:
            try:
                for ln, line in enumerate(p.read_text(encoding="utf-8").splitlines(), 1):
                    if line.strip():
                        try:
                            records.append(json.loads(line))
                        except json.JSONDecodeError as e:
                            rep.err("E_JSON", f"{p.name}:{ln}: {e}")
            except OSError as e:
                print(f"cannot read {p}: {e}", file=sys.stderr)
                return 2
        rep.say("文件: " + ", ".join(p.name for p in args.paths))
        run(records, args.profile, rep)
        if args.exclude or args.exclude_candidates:
            check_excluded(records, exclude_texts_from(args.exclude, args.exclude_candidates), rep)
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
