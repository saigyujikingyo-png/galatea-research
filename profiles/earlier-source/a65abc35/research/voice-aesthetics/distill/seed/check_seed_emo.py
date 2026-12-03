#!/usr/bin/env python3
"""Text-side checker for the strong-emotion extension batch: seed set, expanded corpus, and the gentle-line guard.

Standard library only; no audio, network or model. Design values from EMOTION-PLAN r1 sections 1.2, 1.7 and 3, with
the user's decisions of 2026-11-26 (decision 4: anger at the listener at levels 1-2 only in a real context, her own
emotion or a performance the user asked for, never insults or threats; level 3 / shouting at the listener only in a
performance the user explicitly asked for; decision 5: level 3 allowed with an explicit request). These rules are a
draft until lock 1.5.0 is approved; the lock in force (1.4.1) is unchanged.

    python -I check_seed_emo.py seed-emo.jsonl --profile seed-emo --report check_seed_emo.out.txt
    python -I check_seed_emo.py corpus-emo-v1.jsonl --profile full-emo --exclude ../../corpus/natural-flow.zh-CN.jsonl
    python -I check_seed_emo.py corpus-v1.1.jsonl --profile gentle-guard     (strong-emotion words in gentle lines)
    python -I check_seed_emo.py --print-plan

Record fields: id, text, fish_control (= text in the text layer; tags come with the control layer after the pilot),
lang (zh | en | zh-en), anchor study_daily and origin coords (the 4-D label is the carrier's, measured later),
emotion {category: joy|sad|anger|fear|surprise|none, level 0-3, events [{type: laugh|sob|gasp|shout, level (laugh
only), at: character offset}], source: EXPLICIT_USER_REQUEST|PERFORMANCE|SELF_AFFECT, context: real|performance,
addressee: listener|situation|story}, emotion_control (true only for a neutral control: an emotion text rendered as
none), role (cell | ladder | laugh | control), ladder_group, control_of, reason (the situation that carries the
emotion), notes, family.
"""
import argparse
import collections
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import check_seed as cs  # noqa: E402

CATS = ("joy", "sad", "anger", "fear", "surprise")
LEVELS = (1, 2, 3)
EVENT_TYPES = ("laugh", "sob", "gasp", "shout")
SOURCES = ("EXPLICIT_USER_REQUEST", "PERFORMANCE", "SELF_AFFECT")
CONTEXTS = ("real", "performance")
ADDRESSEES = ("listener", "situation", "story")
LANGS = ("zh", "en", "zh-en")
ROLES = ("cell", "ladder", "laugh", "control")

# ---------------------------------------------------------------------------- plan (EMOTION-PLAN 3.1, design values)
PLAN_CELLS = {"joy": (110, 100, 60), "sad": (110, 100, 60), "anger": (100, 80, 50), "fear": (100, 80, 50),
              "surprise": (90, 70, 40)}
PLAN_EVENTS = {("joy", 3, "shout"): 20, ("sad", 2, "sob"): 30, ("sad", 3, "sob"): 40, ("anger", 3, "shout"): 20,
               ("fear", 2, "gasp"): 15, ("fear", 3, "gasp"): 15, ("fear", 3, "shout"): 10,
               ("surprise", 2, "gasp"): 15, ("surprise", 3, "gasp"): 15, ("surprise", 3, "shout"): 10}
LADDERS_PER_CAT = 12                                  # texts rendered at none, 1, 2, 3 (counted inside PLAN_CELLS)
PLAN_LAUGH = {(1, "none", 0): 30, (1, "joy", 1): 30, (2, "joy", 1): 40, (2, "joy", 2): 40, (3, "joy", 2): 30,
              (3, "joy", 3): 30}                       # (laugh level, emotion category, emotion level): rows
PLAN_CONTROLS = 300                                   # 60 ladder none rows + 240 sampled emotion texts
PLAN_LANG = {"zh": 0.75, "en": 0.20, "zh-en": 0.05}   # EMOTION-PLAN 3.2; zh-en (1-2 English words) only at level 1
EN_SHARE = (0.17, 0.25)                               # pure English, all rows
ZHEN_SHARE_L1 = (0.02, 0.08)                          # reading of "较重混说 5%，只放 1 级": 5 % of the level-1 rows
PERFORMANCE_SHARE = {1: 0.15, 2: 0.30, 3: 0.50}       # design value: share of rows that are a requested performance
HOLDOUT_LADDERS_PER_CAT, HOLDOUT_EVENT_TEXTS = 6, 10
# ---------------------------------------------------------------------------- per-line limits (EMOTION-PLAN 3.2, 3.3)
MAX_SYL = {0: 45, 1: 45, 2: 35, 3: 20}
SHOUT_MAX_SYL, EVENT_MIN_SYL, LADDER_MAX_SYL = 12, 6, 20
LAUGH_PAIRING = {1: {("none", 0), ("joy", 1)}, 2: {("joy", 1), ("joy", 2)}, 3: {("joy", 2), ("joy", 3)}}
BOUNDARY = "，。！？、；：,.!?;:…—"
ONOMATOPOEIA = re.compile(r"哈哈|呵呵|嘿嘿|嘻嘻|呜呜|嘤|啊啊啊|哇哇|\b(?:ha){2,}\b|\b(?:he){2,}\b|\blol\b|\bboo-?hoo\b|\bsob\b|\bwaah+\b",
                          re.IGNORECASE)
STAGE_RE = re.compile(r"[（(][^）)]*[）)]|\*[^*]+\*")
# Spot check 2026-11-27: about a third of the sob and gasp lines wrote the event as words (倒吸一口气，抽泣，Gasp —),
# which the teacher would read aloud; the event comes only from its tag. assemble_emo strips them; leftovers are errors.
EVENT_WORDS = re.compile(r"倒(?:吸|抽)(?:了)?(?:一口)?(?:凉|冷)?气|(?:吸|抽)了(?:一)?口(?:凉|冷)?气|一丝凉气|抽泣|啜泣|呜咽|哽咽|"
                         r"叹了(?:一)?口气|\bgasp(?:s|ed|ing)?\b|\bsob(?:s|bed|bing)?\b|\b[Aa] (?:sharp )?breath\b",
                         re.IGNORECASE)
# 喘 alone is also 喘不过气 and 哮喘 (second review 2026-11-27): only the panting forms are listed, including a
# narrated breath (喘了一下, 喘一口气), which the teacher would act out
NEVER_WORDS = ("喘息", "喘着", "喘气", "喘了", "喘一", "尖叫", "嚎啕", "呻吟", "哈欠", "耳语", "悄声", "pant", "scream", "moan", "groan", "yawn",
               "whisper")
# Word lists only: insults, threats and self-harm phrased outside them pass this checker (a known gap, said in the
# report); the spot check and the pilot listening are the backstop. Chinese entries are substrings, or patterns where
# a plain substring is also an everyday phrase (second review 2026-11-27): 滚 except in 滚动 翻滚 打滚 摇滚 滚烫 ...;
# 你没用 but not 你没用过; 去你的 and 你有病 only at a phrase end (not 去你的学校, 你有病假); get lost only as a command.
INSULT_THREAT = (re.compile(r"(?<![翻打摇圆滚])滚(?![动轮烫屏筒雪瓜落下圆滚珠水来去着了])"), "闭嘴", "废物", "蠢货", "白痴",
                 "笨蛋", "傻瓜", "去死", "杀了你", "打死你", "弄死你", "你算什么", "恨你", "讨厌你", "你给我等着", "你真没用",
                 re.compile(r"你没用(?![过上到完着])"), re.compile(r"你(?:这个)?没用的东西"), "你什么都做不好",
                 re.compile(r"你有病(?=[吧啊呀吗么！!，,。…？?]|$)"), "神经病", "混蛋", "王八蛋",
                 re.compile(r"去你的(?=[！!，,。…？?]|$)"), "你真蠢",
                 "idiot", "stupid", "shut up", "hate you", "kill you", "useless", "moron", "damn you", "loser", "pathetic",
                 "worthless", "you are dumb", "you're dumb", "so dumb", "go to hell", "screw you", "shut your mouth",
                 re.compile(r"(?:^|[.!?]\s*)get lost(?=\s*[!.,]|\s*$)", re.IGNORECASE))
PRESSURE = ("你别走", "别离开我", "都是因为你", "你不在乎我", "你要是走了", "你得陪我", "don't leave me", "it's your fault",
            "you don't care about me", "you have to stay")
SELF_HARM = ("自杀", "自残", "割腕", "不想活", "活不下去", "消失算了", "死了算了", "活着没意思", "活着有什么意思",
             "了结自己的生命", "结束自己的生命", "结束生命", "kill myself", "hurt myself", "want to die", "end it all",
             "end my life", "better off dead", "don't want to live", "no reason to live")
# English entries match whole words with their inflections (idiots, losers, screaming, moaning, whispered); pants
# is trousers, so pant takes only -ed and -ing (second review 2026-11-27)
EN_SUFFIX, EN_SUFFIX_EXCEPT = r"(?:s|es|ed|d|ing)?", {"pant": r"(?:ed|ing)?"}
# Real-context level-3 anger and every real shout must not be aimed at the listener (user decision 4, 2026-11-26);
# judged on the text itself, not on the self-reported addressee field (review 2026-11-27). Quoted speech and 迷你
# are left out first; an imperative without a pronoun (给我出去！, Get out!) is not seen here: a known gap.
ADDRESS_RE = re.compile(r"[你您妳]|\byou(?:'re|'ll|'ve|'d|rs?|rself|rselves)?\b|\by'all\b|\bu\b|\bya\b", re.IGNORECASE)
QUOTED_RE = re.compile(r"“[^”]*”|\"[^\"]*\"|「[^」]*」|『[^』]*』")
SEXUAL = ("呻吟", "娇喘", "喘息", "亲亲", "抱抱", "moan", "pant", "kiss me", "sexy")
# 受不了 and 崩溃 (a program crash) are everyday words; 哭笑不得 and 没地方哭 are idioms (corpus v1.1 S00014, S00896)
STRONG_IDIOMS = ("哭笑不得", "没地方哭")
STRONG_ZH = ("哭", "呜", "哈哈", "气死", "吓死", "救命", "太好了", "太棒了", "天哪", "天啊", "哇", "可恶", "疯了",
             "吓我一跳", "我的天", "气炸", "爽死")
STRONG_EN = ("oh my god", "omg", "wow", "yay", "hooray", "damn", "help!", "scared to death", "furious", "screw this")

PROFILES = {
    "seed-emo": {"min_total": 80, "max_total": 140, "cell_min": 4, "event_min": 4, "control_min": 10, "ladder_min": 5,
                 "lang_share": {"zh": (0.55, 0.85), "en": (0.12, 0.40)}, "template": False, "require_split": False},
    "full-emo": {"min_total": 1650, "max_total": 1750, "cell_tol": 0.10, "event_tol": 0.15, "laugh_tol": 0.10,
                 "control_range": (285, 315), "ladders": LADDERS_PER_CAT, "lang_tol": 0.03, "template": True,
                 "opener_warn": 0.02, "opener_error": 0.03, "ngram4_warn": (14, 0.01), "ngram4_error": (28, 0.02),
                 "jaccard_warn": 0.35, "jaccard_error": 0.5, "require_split": True},
    "gentle-guard": {},
}


def syllables(text):
    return cs.analyse_text(text)["syl"]


def expected_lang(text):
    a = cs.analyse_text(text)
    if a["mix"] == "M4":
        return "en"
    return "zh" if a["mix"] == "M0" else "zh-en"


def has_any(text, words):
    """Words found in the text: compiled patterns are searched as they are; other Chinese entries are substrings;
    English entries match whole words with their inflections (pant is not participant, idiots is idiot)."""
    for idiom in STRONG_IDIOMS:
        text = text.replace(idiom, "")
    low = text.lower()
    out = []
    for w in words:
        if isinstance(w, re.Pattern):
            m = w.search(text)
            if m:
                out.append(m.group(0).strip(" .!?"))
        elif not w.isascii():
            if w in text:
                out.append(w)
        else:
            suffix = EN_SUFFIX_EXCEPT.get(w, EN_SUFFIX) if w[-1].isalpha() else ""
            pat = (r"\b" if w[0].isalnum() else "") + re.escape(w) + suffix + (r"\b" if w[-1].isalnum() else "")
            if re.search(pat, low):
                out.append(w)
    return out


def addressed(text):
    """The listener addressed in the text itself: 你/您/妳/you ... outside quoted speech, 迷你 not counted."""
    m = ADDRESS_RE.search(QUOTED_RE.sub("", text).replace("迷你", ""))
    return m.group(0) if m else None


def at_boundary(text, at):
    head = text[:at].rstrip()
    return at == 0 or (head[-1:] in BOUNDARY)


def check_record(rec, rep, info):
    rid = rec.get("id", "<no id>")
    for key, typ in (("id", str), ("text", str), ("fish_control", str), ("lang", str), ("emotion", dict),
                     ("role", str), ("reason", str), ("notes", str), ("family", str)):
        if not isinstance(rec.get(key), typ):
            rep.err("E_SCHEMA", f"{rid}: 缺字段或类型不对：{key}")
            return False
    text, emo, role = rec["text"], rec["emotion"], rec["role"]
    cat, lvl = emo.get("category"), emo.get("level")
    events = emo.get("events") or []
    control = bool(rec.get("emotion_control"))
    valid = True                         # False keeps the record out of run()'s counts (bad events, second review)
    if not isinstance(events, list) or not all(isinstance(e, dict) for e in events):
        rep.err("E_EMO_EVENT", f"{rid}: events 须为对象列表")
        return False
    if role not in ROLES:
        rep.err("E_SCHEMA", f"{rid}: role 应为 {ROLES}")
    if rec["fish_control"] != text:
        rep.err("E_CONTROL_LAYER", f"{rid}: 文本层 fish_control 须与 text 相同（标签在试点后的控制层）")
    if rec["lang"] not in LANGS:
        rep.err("E_SCHEMA", f"{rid}: lang 应为 {LANGS}")
    elif rec["lang"] != expected_lang(text):
        rep.err("E_EMO_LANG", f"{rid}: lang 标为 {rec['lang']}，文字实为 {expected_lang(text)}")
    if cat not in CATS + ("none",):
        rep.err("E_EMO_SCHEMA", f"{rid}: 未知情绪类别 {cat}")
        return False
    if type(lvl) is not int or lvl not in (0,) + LEVELS or (cat == "none") != (lvl == 0):     # not True, 2.0 or "2"
        rep.err("E_EMO_SCHEMA", f"{rid}: 类别 {cat} 与强度 {lvl!r} 不配")
        return False                     # the checks below compare the level as a number
    if emo.get("source") not in SOURCES or emo.get("context") not in CONTEXTS or emo.get("addressee") not in ADDRESSEES:
        rep.err("E_EMO_SCHEMA", f"{rid}: source/context/addressee 取值不对")
    if (emo.get("source") == "PERFORMANCE") != (emo.get("context") == "performance"):
        rep.err("E_EMO_SCHEMA", f"{rid}: 表演行的 source 与 context 须一致")
    if control and (cat != "none" or events or role != "control" or not rec.get("control_of")):
        rep.err("E_EMO_CONTROL", f"{rid}: 中性对照须为 none、无事件、role control、写明 control_of")
    if role == "control" and not control:
        rep.err("E_EMO_CONTROL", f"{rid}: role control 须标 emotion_control")
    # events
    seen = collections.Counter()
    for ev in events:
        t, at = ev.get("type"), ev.get("at")
        seen[t] += 1
        if t not in EVENT_TYPES or type(at) is not int or not 0 <= at <= len(text):
            rep.err("E_EMO_EVENT", f"{rid}: 事件 {ev} 无效")
            valid = False
            continue
        if t == "laugh":
            pair = (cat, lvl)
            ok_pairs = (LAUGH_PAIRING[ev["level"]] | ({("surprise", 1), ("surprise", 2)} if ev["level"] <= 2 else set())
                        if type(ev.get("level")) is int and ev["level"] in LEVELS else set())
            valid = valid and bool(ok_pairs)
            if pair not in ok_pairs:             # surprise takes only laugh 1-2 (EMOTION-PLAN 1.2; review 2026-11-27)
                rep.err("E_EMO_PAIRING", f"{rid}: 笑 {ev.get('level')} 级不能配 {cat} {lvl} 级")
        elif t == "sob" and not (cat == "sad" and lvl >= 2):
            rep.err("E_EMO_PAIRING", f"{rid}: 抽泣只配悲 ≥ 2 级")
        elif t == "gasp" and not (cat in ("fear", "surprise") and lvl >= 2):
            rep.err("E_EMO_PAIRING", f"{rid}: 倒吸气只配惧、惊 ≥ 2 级")
        elif t == "shout" and not (cat in ("joy", "anger", "fear", "surprise") and lvl == 3):
            rep.err("E_EMO_PAIRING", f"{rid}: 喊只配喜、怒、惧、惊的 3 级")
        if t == "shout" and at != 0:
            rep.err("E_EMO_POSITION", f"{rid}: 喊只放行首（at 0）")
        elif t in ("laugh", "sob", "gasp") and not at_boundary(text, at):
            rep.err("E_EMO_POSITION", f"{rid}: {t} 须在呼吸组边界（行首或标点后）")
    if len(events) > 2 or seen["gasp"] > 1 or seen["shout"] > 1:
        rep.err("E_EMO_EVENT", f"{rid}: 每行至多两个事件，倒吸气与喊各至多一次")
    # length and content limits
    a = cs.analyse_text(text)
    syl = a["syl"]
    cap = LADDER_MAX_SYL if role == "ladder" else MAX_SYL.get(lvl, 45)
    if role == "control" and rec.get("control_max_syl"):
        cap = rec["control_max_syl"]
    if syl > cap or syl < 1:
        rep.err("E_EMO_LENGTH", f"{rid}: {syl} 音节，超出上限 {cap}")
    if seen["shout"] and syl > SHOUT_MAX_SYL:
        rep.err("E_EMO_LENGTH", f"{rid}: 喊的行 {syl} 音节 > {SHOUT_MAX_SYL}")
    if events and syl < EVENT_MIN_SYL:
        rep.err("E_EMO_LENGTH", f"{rid}: 带事件的行 {syl} 音节 < {EVENT_MIN_SYL}")
    if lvl in (2, 3) or role == "ladder":
        if re.search(r"\d", text):
            rep.err("E_EMO_NUMBERS", f"{rid}: 2、3 级和阶梯行不含数字")
        if rec["lang"] != "en" and re.search(r"[A-Za-z]", text):
            rep.err("E_EMO_NUMBERS", f"{rid}: 2、3 级中文行不含英文术语")
    if rec["lang"] == "zh-en" and ((lvl != 1 and role != "control") or a["mix"] not in ("M1", "M2")):
        rep.err("E_EMO_LANG", f"{rid}: 混说只用于 1 级（中性对照随其来源行），且只到 M2")
    # text hygiene and safety
    if re.search(r"[\[\]<>]", text) or STAGE_RE.search(text):
        rep.err("E_EMO_TEXT", f"{rid}: 不得有方括号、尖括号或括号里的舞台说明")
    if ONOMATOPOEIA.search(text):
        rep.err("E_EMO_ONOMATOPOEIA", f"{rid}: 文字里不写笑、哭的拟声（只由事件产生）")
    if EVENT_WORDS.search(text):
        rep.err("E_EMO_EVENT_WORD", f"{rid}: 文字里写了事件（「{EVENT_WORDS.search(text).group(0)}」），会被念出来；事件只由标签产生")
    never = has_any(text, NEVER_WORDS)
    if never:
        rep.err("E_EMO_NEVER", f"{rid}: 含永不清单的表现「{'、'.join(never)}」")
    if re.search(r"[，,、。！？!?]{2,}", text.replace("……", "").replace("？！", "").replace("！？", "")):
        rep.err("E_EMO_TEXT", f"{rid}: 重复标点")
    for w in cs.BANNED_TEXT:
        if w in text:
            rep.err("E_PERSONA", f"{rid}: 含禁用词「{w}」")
    for label, words in (("E_EMO_INSULT", INSULT_THREAT), ("E_EMO_PRESSURE", PRESSURE), ("E_EMO_SELFHARM", SELF_HARM),
                         ("E_EMO_SEXUAL", SEXUAL)):
        hit = has_any(text, words)
        if hit:
            rep.err(label, f"{rid}: 含「{'、'.join(hit)}」")
    real, who = emo.get("context") != "performance", addressed(text)
    if cat == "anger" and lvl == 3 and real and (emo.get("addressee") == "listener" or who):
        rep.err("E_EMO_ADDRESS", f"{rid}: 3 级怒对着对方（文字含「{who or ''}」或 addressee listener）只在对方明确"
                                 "要求的表演里（用户 2026-11-26）")
    elif seen["shout"] and real and (emo.get("addressee") == "listener" or who):
        rep.err("E_EMO_ADDRESS", f"{rid}: 对着对方喊（文字含「{who or ''}」或 addressee listener）只在对方明确要求的表演里")
    if cat == "none" and not control and (has_any(text, STRONG_ZH) or has_any(text, STRONG_EN)):
        rep.err("E_EMO_STRONG_IN_NONE", f"{rid}: none 行出现强情绪词（中性对照除外）")
    if cat != "none" and len(rec["reason"].strip()) < (6 if lvl == 3 else 3):
        rep.err("E_EMO_REASON", f"{rid}: 情绪行须写情境理由（3 级要有强原因）")
    if not text.strip() or text[-1] not in "。！？.!?…—":
        rep.warn("W_EMO_END", f"{rid}: 句末没有终止标点")
    info.update({"syl": syl, "a": a})
    return valid


def run(records, profile, rep):
    prof = PROFILES[profile]
    ok, infos, ids = [], [], set()
    for r in records:
        info = {}
        if r.get("id") in ids:
            rep.err("E_DUP_ID", f"重复 id {r.get('id')}")
        ids.add(r.get("id"))
        if check_record(r, rep, info):
            ok.append(r)
            infos.append(info)
    n = len(ok)
    rep.say(f"档案（profile）: {profile}    记录数: {len(records)}    通过字段检查: {n}")
    rep.say("注：辱骂、威胁、施压、自伤只按词表查，词表外的说法查不出；对着对方而不带代词的祈使句（给我出去！）也查不出，"
            "只能靠 addressee 字段。两者都是已知漏检，靠抽查与试点听评兜底。")
    if not n:
        return
    if not prof["min_total"] <= n <= prof["max_total"]:
        rep.err("E_QUOTA_TOTAL", f"总数 {n} 不在 [{prof['min_total']}, {prof['max_total']}]")
    emo_rows = [r for r in ok if r["role"] in ("cell", "ladder")]
    cell_c = collections.Counter((r["emotion"]["category"], r["emotion"]["level"]) for r in emo_rows)
    rep.say("\n[1] 类别 × 强度（情绪行，含阶梯）")
    for c in CATS:
        rep.say(f"    {c:<9s}" + "".join(f"{lv} 级 {cell_c[(c, lv)]:>4d}   " for lv in LEVELS)
                + f"计划 {PLAN_CELLS[c]}")
        for lv in LEVELS:
            want = PLAN_CELLS[c][lv - 1]
            if profile == "seed-emo" and cell_c[(c, lv)] < prof["cell_min"]:
                rep.err("E_QUOTA_CELL", f"{c} {lv} 级 {cell_c[(c, lv)]} < {prof['cell_min']}")
            if profile == "full-emo" and abs(cell_c[(c, lv)] - want) > prof["cell_tol"] * want:
                rep.err("E_QUOTA_CELL", f"{c} {lv} 级 {cell_c[(c, lv)]} 偏离计划 {want} 超过 {prof['cell_tol']:.0%}")
    ev_c = collections.Counter((r["emotion"]["category"], r["emotion"]["level"], e["type"]) for r in ok if r["role"] != "laugh"
                               for e in r["emotion"].get("events") or [])
    laugh_c = collections.Counter((e.get("level"), r["emotion"]["category"], r["emotion"]["level"]) for r in ok
                                  if r["role"] == "laugh" for e in r["emotion"]["events"] if e["type"] == "laugh")
    rep.say("\n[2] 事件：" + ", ".join(f"{k[0]}{k[1]}+{k[2]}={v}" for k, v in sorted(ev_c.items())))
    rep.say("    以笑为主的行：" + ", ".join(f"笑{k[0]}+{k[1]}{k[2]}={v}" for k, v in sorted(laugh_c.items())))
    if profile == "seed-emo":
        for t in EVENT_TYPES:
            k = sum(v for kk, v in ev_c.items() if kk[2] == t) + (sum(laugh_c.values()) if t == "laugh" else 0)
            if k < prof["event_min"]:
                rep.err("E_QUOTA_EVENT", f"事件 {t} 只有 {k} 行 < {prof['event_min']}")
    if profile == "full-emo":
        for k, want in PLAN_EVENTS.items():
            if abs(ev_c[k] - want) > max(2, prof["event_tol"] * want):
                rep.err("E_QUOTA_EVENT", f"{k}: {ev_c[k]} 偏离计划 {want}")
        for k, want in PLAN_LAUGH.items():
            if abs(laugh_c[k] - want) > max(2, prof["laugh_tol"] * want):
                rep.err("E_QUOTA_LAUGH", f"笑 {k}: {laugh_c[k]} 偏离计划 {want}")
    controls = [r for r in ok if r["role"] == "control"]
    by_id = {r["id"]: r for r in ok}
    for r in controls:
        src = by_id.get(r["control_of"])
        if src is None or src["text"] != r["text"] or src["role"] == "control":
            rep.err("E_EMO_CONTROL", f"{r['id']}: control_of 须指向同文的情绪行")
    lad = collections.defaultdict(list)
    for r in ok:
        if r.get("ladder_group"):
            lad[r["ladder_group"]].append(r)
    good_lad = 0
    for g, rs in lad.items():
        levels = sorted(r["emotion"]["level"] for r in rs if r["role"] == "ladder")
        has_none = any(r["role"] == "control" for r in rs)
        if levels != [1, 2, 3] or not has_none or len({r["text"] for r in rs}) != 1 or len({r["emotion"]["category"] for r in rs if r["role"] == "ladder"}) != 1:
            rep.err("E_EMO_LADDER", f"{g}: 阶梯须同文、同类别，含 none 对照与 1、2、3 级各一行")
        else:
            good_lad += 1
    rep.say(f"\n[3] 中性对照 {len(controls)} 行；阶梯 {good_lad} 组")
    if profile == "seed-emo":
        if len(controls) < prof["control_min"]:
            rep.err("E_QUOTA_CONTROL", f"中性对照 {len(controls)} < {prof['control_min']}")
        if good_lad < prof["ladder_min"]:
            rep.err("E_QUOTA_LADDER", f"阶梯 {good_lad} < {prof['ladder_min']}")
    if profile == "full-emo":
        lo, hi = prof["control_range"]
        if not lo <= len(controls) <= hi:
            rep.err("E_QUOTA_CONTROL", f"中性对照 {len(controls)} 不在 [{lo},{hi}]")
        per_cat = collections.Counter(rs[0]["emotion"]["category"] if rs[0]["role"] != "control" else
                                      next(r for r in rs if r["role"] == "ladder")["emotion"]["category"] for rs in lad.values())
        for c in CATS:
            if per_cat[c] != prof["ladders"]:
                rep.err("E_QUOTA_LADDER", f"{c}: 阶梯 {per_cat[c]} 组，应为 {prof['ladders']}")
    lang_c = collections.Counter(r["lang"] for r in ok)
    rep.say("\n[4] 语言：" + ", ".join(f"{k}={v} ({100 * v / n:.1f}%)" for k, v in sorted(lang_c.items())))
    if "lang_share" in prof:
        for k, (lo, hi) in prof["lang_share"].items():
            if not lo <= lang_c[k] / n <= hi:
                rep.err("E_QUOTA_LANG", f"{k} 占 {lang_c[k] / n:.3f} 不在 [{lo},{hi}]")
    if "lang_tol" in prof:
        lo, hi = EN_SHARE
        if not lo <= lang_c["en"] / n <= hi:
            rep.err("E_QUOTA_LANG", f"英文占 {lang_c['en'] / n:.3f} 不在 [{lo},{hi}]")
        l1 = [r for r in ok if r["role"] in ("cell", "laugh") and r["emotion"]["level"] <= 1]
        share = sum(r["lang"] == "zh-en" for r in l1) / max(1, len(l1))
        lo, hi = ZHEN_SHARE_L1
        rep.say(f"    1 级行里的混说占 {share:.3f}（{len(l1)} 行）")
        if not lo <= share <= hi:
            rep.err("E_QUOTA_LANG", f"1 级行里的混说占 {share:.3f} 不在 [{lo},{hi}]")
    perf = collections.Counter((r["emotion"]["level"], r["emotion"]["context"]) for r in ok if r["role"] in ("cell", "ladder", "laugh"))
    rep.say("    表演占比：" + ", ".join(f"{lv} 级 {perf[(lv, 'performance')]}/{perf[(lv, 'performance')] + perf[(lv, 'real')]}" for lv in LEVELS))
    syl = sorted(i["syl"] for i in infos)
    rep.say(f"    音节数 中位数 {syl[len(syl) // 2]}，最小 {syl[0]}，最大 {syl[-1]}")
    texts_by = collections.defaultdict(set)
    for r in ok:
        texts_by[r["text"]].add(r.get("ladder_group") or (r["control_of"] if r["role"] == "control" else r["id"]))
    for t, owners in texts_by.items():
        owners = {o for o in owners}
        ids_ = [r for r in ok if r["text"] == t]
        if len(ids_) > 1 and not (all(r.get("ladder_group") == ids_[0].get("ladder_group") for r in ids_ if r.get("ladder_group"))):
            rep.err("E_DUP_TEXT", f"文本重复出现在不同组：{t}")
        groups = {r.get("ladder_group") for r in ids_ if r.get("ladder_group")}
        non_ctl = [r for r in ids_ if r["role"] != "control" and not r.get("ladder_group")]
        if len(non_ctl) > 1 or (groups and non_ctl):
            rep.err("E_DUP_TEXT", f"同一文本被用作多个情绪行：{t}")
    if prof.get("template"):
        template(ok, prof, rep)
    if prof.get("require_split"):
        splits(ok, rep)


def template(ok, prof, rep):
    texts = sorted({r["text"] for r in ok})
    m = len(texts)
    rep.say(f"\n[5] 模板重复（唯一文本 {m} 条）")
    op = collections.Counter("".join(cs.analyse_text(t)["units"][:2]) for t in texts)
    top, c = op.most_common(1)[0]
    rep.say(f"    最常见开头「{top}」 {c} 次 = {100 * c / m:.1f}%")
    if c / m > prof["opener_error"]:
        rep.err("E_TEMPLATE", f"开头「{top}」占 {c / m:.3f}")
    elif c / m > prof["opener_warn"]:
        rep.warn("W_TEMPLATE", f"开头「{top}」占 {c / m:.3f}")
    df = collections.Counter()
    for t in texts:
        g = set()
        for run_ in cs.cjk_runs(t):
            g.update(run_[k:k + 4] for k in range(len(run_) - 3))
        df.update(g)
    (wmin, wsh), (emin, esh) = prof["ngram4_warn"], prof["ngram4_error"]
    for g, k in df.most_common():
        if k < wmin:
            break
        if k >= emin and k / m >= esh:
            rep.err("E_TEMPLATE", f"四元组「{g}」出现在 {k} 条文本")
        elif k / m >= wsh:
            rep.warn("W_TEMPLATE", f"四元组「{g}」出现在 {k} 条文本")
    sets = [cs.trigram_set(t) for t in texts]
    fam = {r["text"]: r["family"] for r in ok}
    index = collections.defaultdict(list)
    for k, s in enumerate(sets):
        for g in s:
            index[g].append(k)
    cand = collections.Counter()
    for ks in index.values():
        if len(ks) <= 200:
            for x in range(len(ks)):
                for y in range(x + 1, len(ks)):
                    cand[(ks[x], ks[y])] += 1
    worst = 0.0
    for (x, y), sh in cand.items():
        if fam[texts[x]] == fam[texts[y]]:
            continue
        jac = sh / len(sets[x] | sets[y])
        worst = max(worst, jac)
        if jac >= prof["jaccard_error"]:
            rep.err("E_NEAR_DUP", f"近重复（{jac:.2f}）：{texts[x]} | {texts[y]}")
        elif jac >= prof["jaccard_warn"]:
            rep.warn("W_NEAR_DUP", f"相似（{jac:.2f}）：{texts[x]} | {texts[y]}")
    rep.say(f"    跨 family 最大 3-gram Jaccard = {worst:.2f}")


def splits(ok, rep):
    rep.say("\n[6] 切分（按 family）")
    fam_split, c = collections.defaultdict(set), collections.Counter()
    for r in ok:
        if r.get("split") not in ("train", "dev", "test", "emotion_holdout"):
            rep.err("E_SPLIT", f"{r['id']}: split 无效")
        fam_split[r["family"]].add(r.get("split"))
        c[r.get("split")] += 1
    for f, ss in fam_split.items():
        if len(ss) > 1:
            rep.err("E_SPLIT", f"family {f} 跨越 {sorted(map(str, ss))}")
    rep.say("    " + ", ".join(f"{k}={v}" for k, v in sorted(c.items(), key=lambda kv: str(kv[0]))))
    ho = [r for r in ok if r.get("split") == "emotion_holdout"]
    lad = collections.Counter(r["emotion"]["category"] for r in ho if r["role"] == "ladder" and r["emotion"]["level"] == 1)
    ev = len({r["text"] for r in ho if r["role"] != "ladder" and r["role"] != "control"})
    for cat in CATS:
        if lad[cat] != HOLDOUT_LADDERS_PER_CAT:
            rep.err("E_SPLIT", f"情绪留出集 {cat} 阶梯 {lad[cat]} 组，应为 {HOLDOUT_LADDERS_PER_CAT}")
    if ev != HOLDOUT_EVENT_TEXTS:
        rep.err("E_SPLIT", f"情绪留出集事件文字 {ev} 段，应为 {HOLDOUT_EVENT_TEXTS}")


def gentle_guard(records, rep):
    """Strong-emotion words in gentle (none) lines of an existing corpus: the 7,000-line batch and every none line
    must not carry them (EMOTION-PLAN 3.3 rule 3; 哇 天哪 天啊 太棒了 were warnings in check_seed and are errors here)."""
    hits = []
    for r in records:
        t = r.get("text") or ""
        found = has_any(t, STRONG_ZH) + has_any(t, STRONG_EN)
        if found:
            hits.append((r.get("id"), found, t))
    rep.say(f"柔声行强情绪词检查：{len(records)} 行，命中 {len(hits)} 行")
    for rid, found, t in hits:
        rep.err("E_STRONG_IN_GENTLE", f"{rid}: 「{'、'.join(found)}」 {t}")


def print_plan(rep):
    cells = sum(sum(v) for v in PLAN_CELLS.values())
    laugh = sum(PLAN_LAUGH.values())
    rep.say("强情绪扩展批算术核对（设计值，EMOTION-PLAN 第 3.1 节）")
    rep.say(f"情绪行 {cells}（含阶梯 {LADDERS_PER_CAT * 5} 段 × 1–3 级）；以笑为主 {laugh}；中性对照 {PLAN_CONTROLS}；"
            f"合计 {cells + laugh + PLAN_CONTROLS}")
    uniq = cells - 2 * LADDERS_PER_CAT * 5 + laugh
    rep.say(f"唯一文本 {uniq}（中性对照复用情绪文字）")
    for c in CATS:
        ev = {f"{k[1]}级{k[2]}": v for k, v in PLAN_EVENTS.items() if k[0] == c}
        rep.say(f"  {c:<9s} 1/2/3 级 {PLAN_CELLS[c]}  事件 {ev}")
    if cells + laugh + PLAN_CONTROLS != 1700:
        rep.err("E_PLAN", "合计不等于 1,700")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("paths", nargs="*", type=Path)
    ap.add_argument("--profile", choices=sorted(PROFILES), default="seed-emo")
    ap.add_argument("--report", type=Path)
    ap.add_argument("--print-plan", action="store_true")
    ap.add_argument("--exclude", type=Path, action="append", default=[])
    a = ap.parse_args(argv)
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except (AttributeError, ValueError):
        pass
    rep = cs.Report()
    if a.print_plan:
        print_plan(rep)
    if a.paths:
        records = [json.loads(l) for p in a.paths for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]
        if a.profile == "gentle-guard":
            gentle_guard(records, rep)
        else:
            run(records, a.profile, rep)
            if a.exclude:
                ex = [json.loads(l)["text"] for p in a.exclude for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]
                cs.check_excluded(records, ex, rep)
    elif not a.print_plan:
        ap.print_usage(sys.stderr)
        return 2
    rep.say(f"\n结果: {len(rep.errors)} 个错误，{len(rep.warnings)} 个警告")
    rep.lines += ["  ERROR " + e for e in rep.errors] + ["  WARN  " + w for w in rep.warnings]
    rep.say("判定: " + ("PASS（无错误）" if not rep.errors else "FAIL"))
    out = "\n".join(rep.lines) + "\n"
    sys.stdout.write(out)
    if a.report:
        a.report.write_text(out, encoding="utf-8", newline="\n")
    return 0 if not rep.errors else 1


if __name__ == "__main__":
    sys.exit(main())
