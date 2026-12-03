#!/usr/bin/env python3
"""Text-side checker for the SFT-2 corpus addendum: spoken reactions, misread words and English multi-sentence lines.

The addendum is a zh-batch file (corpus v1.1 row format, categories, anchors and control layer c1). Every line goes
through check_seed.check_record (with the addendum's duplex subcats and the line-final dash of a cut-off line) and
through the rules below. Standard library only; textnorm (../../tools) supplies the non-speech rule and the readings
table, qc_ja (../run) the master's prompt text (only with --lock). Plan numbers are DESIGN values
(EXPANSION-PROMPT.sft2-add.zh-CN.md).

    python -I check_seed_sft2.py seed-sft2-add.zh-CN.jsonl --profile seed --controls none --exclude ../../corpus/natural-flow.zh-CN.jsonl
    python -I check_seed_sft2.py corpus-sft2-add-v1.jsonl --profile add --controls none --exclude exclusions.jsonl \
        --exclude-hashes corpus-v1.eval-text-sha256.json --lock ../../voice_profile.lock
    python -I check_seed_sft2.py --print-plan

Rules beside check_seed (all errors unless marked W_):
  class/category   spoken -> duplex_short (subcat required), misread -> read_hard, en_multi -> pure_en; the anchor is
                   the origin (study_daily) or the most energetic teacher tier of c1 (curious_light); no pair groups
  hygiene          no non-speech sound (嘶 咝 啧 as a sound: textnorm drops it), no brackets, no laugh, sigh or cry words;
                   a line may end with a dash (——) only when it is cut off (think_opener, stop)
  very short       backchannel: 1-5 Chinese characters, nothing else; think_opener <= 6 syllables; confirm, startle,
                   stop <= 20; every other line <= 45
  subcat form      think_opener: only thinking or hesitation words (THINK_WORDS, THINK_REST) and a final …… or ——;
                   startle: an interjection first (啊 哎 诶 呀 哟 咦 ...; 哦 噢 are realisations), and a question in
                   the last clause ends with ？; stop: a stop word first (等等 停 慢着 别 不对 ...; not 别说) or a final
                   ——; resume: a resuming phrase opens the line (接着说 回到 说回来 刚才说到哪 还没说完 ...); confirm: a
                   confirming word followed by a mark (行， 好， 可以， ...), never a final ？
  questions        question lines end with ？; intonation questions carry no particle and no question word in the
                   last clause; tag questions end with a particle or a tag (是吧？ 对吧？)
  focus            filler lines hold their filler; erhua lines a 儿化 word (没事儿 for that focus); misread lines their
                   word (似的 only as shì de, after 像 / 跟 in its clause); readings-table words are written as the word
  English          two or more sentences, shape as planned (SQ, SS, QS, S3), no dotted abbreviations (e.g. Fig. No. 3)
  duplicates       no repeated text; near duplicates by an adaptive character n-gram Jaccard (n = 3, or 2 when one
                   side has only two characters; one-character texts compare by equality), same text_key counts
  exclusion        exact, same text_key or n-gram Jaccard >= 0.5 against every --exclude text; canonical-text hashes
                   of --exclude-hashes; with --lock no character trigram of the master's prompt text. Against the
                   evaluation texts among them (dev, test and holdout rows, the regression set, the advanced pack,
                   natural-flow): no whole clause of 4+ units inside a line, and for keys of 4 characters or fewer no
                   one-character edit (review r2)
  hard-coded       (profile add) no line equal or near to a string written into the prompts or the tests (review r2)
"""
import argparse
import collections
import hashlib
import json
import math
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
VA = HERE.parents[1]                                   # research/voice-aesthetics
sys.path.insert(0, str(HERE))
import check_seed as cs  # noqa: E402

# ----------------------------------------------------------------------------
# Plan (DESIGN values). Each row: subcat or focus, study_daily lines, curious_light lines.
# ----------------------------------------------------------------------------
ANCHORS = ("study_daily", "curious_light")             # origin; the most energetic tier c1 has (no urgent tier)
STYLE_NAME = {"study_daily": "原点", "curious_light": "高唤醒"}
CLASS_CATEGORY = {"spoken": "duplex_short", "misread": "read_hard", "en_multi": "pure_en"}
CLASS_PREFIX = {"spoken": "SAS", "misread": "SAW", "en_multi": "SAE"}
PLAN_SPOKEN = (   # (subcat, focus, study_daily, curious_light)
    ("filler", "嗯", 12, 8), ("filler", "唔", 9, 6), ("filler", "呃", 6, 4), ("filler", "那个就是说", 8, 5),
    ("filler", "哎呀", 7, 6), ("filler", "行吧行吧", 7, 6), ("filler", "倒也是哦", 6, 4), ("filler", "嗯哼", 6, 5),
    ("filler", "思考起头", 9, 6),
    ("think_opener", None, 12, 8),
    ("erhua", "没事儿", 15, 10), ("erhua", "儿化", 25, 20),
    ("question", "intonation", 35, 30), ("question", "tag", 15, 10),
    ("backchannel", None, 40, 30),
    ("confirm", None, 30, 30),
    ("startle", None, 20, 40),
    ("stop", None, 20, 30),
    ("resume", None, 40, 20),
)
PLAN_MISREAD = (  # (focus, study_daily, curious_light)
    ("tests", 22, 8), ("plural_s", 8, 2), ("merge", 19, 6), ("README", 19, 6), ("readings_other", 15, 5),
    ("勉强", 22, 8), ("饼干", 22, 8), ("似的", 23, 7),
)
PLAN_EN = (("SQ", 42, 18), ("SS", 35, 15), ("QS", 28, 12), ("S3", 35, 15))   # (shape, study_daily, curious_light)
SPOKEN_SUBCATS = tuple(dict.fromkeys(r[0] for r in PLAN_SPOKEN))
NEW_SUBCATS = frozenset(s for s in SPOKEN_SUBCATS if s not in cs.DUPLEX_SUBCATS)
DASH_END = "——"
DASH_END_SUBCATS = frozenset({"think_opener", "stop"})
MAX_SYL = {"think_opener": 6, "confirm": 20, "startle": 20, "stop": 20}
MAX_SYL_DEFAULT = 45
BACKCHANNEL_MAX_CHARS = 5


def plan_units():
    """Quota units in plan order: {class, category, subcat, focus, anchor, n}."""
    out = []
    for sub, focus, *ns in PLAN_SPOKEN:
        for a, n in zip(ANCHORS, ns):
            out.append({"class": "spoken", "category": "duplex_short", "subcat": sub, "focus": focus, "anchor": a, "n": n})
    for focus, *ns in PLAN_MISREAD:
        for a, n in zip(ANCHORS, ns):
            out.append({"class": "misread", "category": "read_hard", "subcat": None, "focus": focus, "anchor": a, "n": n})
    for focus, *ns in PLAN_EN:
        for a, n in zip(ANCHORS, ns):
            out.append({"class": "en_multi", "category": "pure_en", "subcat": None, "focus": focus, "anchor": a, "n": n})
    return out


def unit_key(cls, subcat, focus, anchor):
    return (cls, subcat, focus, anchor)


PROFILES = {
    "seed": {"min_total": 40, "max_total": 200, "require_split": False},
    "add": {"min_total": 950, "max_total": 1050, "require_split": True, "class_min_share_of_plan": 0.95,
            "unit_min_share_of_plan": 0.80, "split_share": (0.03, 0.08), "intonation_min_share": 0.55,
            "opener_warn": 0.15, "ngram4_warn": 0.05},
}

# ----------------------------------------------------------------------------
# Text rules
# ----------------------------------------------------------------------------
CJK = "㐀-䶿一-鿿"
FILLER_FORMS = {
    "嗯": re.compile(r"嗯(?:——|……)"),                  # drawn out; a bare 嗯 line is regression item R06
    "唔": re.compile(r"唔"),
    "呃": re.compile(r"呃"),
    "那个就是说": re.compile(r"那个[，,]?\s*就是说"),     # one filler phrase
    "哎呀": re.compile(r"哎呀"),
    "行吧行吧": re.compile(r"行吧[，,]?\s*行吧"),
    "倒也是哦": re.compile(r"倒也是哦"),
    "嗯哼": re.compile(r"嗯哼"),
    "思考起头": re.compile(r"这个嘛|怎么说呢|怎么讲呢|我想想看|容我想想|等我想想|让我琢磨|我琢磨琢磨|我理一理|我理理"),
}
PLURAL_S = ("logs", "scripts", "requests", "commits", "docs", "results", "configs", "checkpoints", "notes", "slides",
            "papers", "runs", "jobs", "files", "branches", "patches", "issues", "comments", "datasets", "metrics")
MISREAD_FORMS = {
    "tests": re.compile(r"(?<![A-Za-z])tests(?![A-Za-z])"),
    "plural_s": re.compile(r"(?<![A-Za-z])(?:" + "|".join(PLURAL_S) + r")(?![A-Za-z])"),
    "merge": re.compile(r"(?<![A-Za-z])merge[ds]?(?![A-Za-z])"),
    "README": re.compile(r"(?<![A-Za-z0-9_])README(?![A-Za-z0-9_])"),
    "readings_other": re.compile(r"(?<![A-Za-z0-9_])(?:TODO|CUDA|JSON|YAML|RAM)(?![A-Za-z0-9_])"),
    "勉强": re.compile("勉强"),
    "饼干": re.compile("饼干"),
    "似的": re.compile(r"(?<![相类近形貌酷神恰好疑])似的"),   # 相似的, 类似的 read sì; the target is shì de (像……似的)
}
ER_FULL_BEFORE = set("女婴幼孤健宠男胎患少托侄孙")   # 儿 as a full syllable after these (女儿, 婴儿, 健儿)
ER_FULL_AFTER = set("子童科歌时媳女戏孙化")          # word-initial 儿 (儿子, 儿童, 儿化)
ER_COMMON = set("点会事这那哪块玩法边头样味门空活面份劲趟天伴圈画号眼气盖")   # 点儿时间 is 点儿 + 时间, not 儿时
Q_TAG_END = re.compile(r"(?:[呢吧么嘛啊呀哈哦啦]|是吧|对吧|好吧|行吧|是不是|对不对|好不好|行不行)？$")
Q_WORD = re.compile(r"什么|怎么|为什么|为啥|哪|谁|几|多少|啥|咋|是不是|对不对|要不要|有没有|能不能|会不会|行不行|好不好|"
                    r"可不可以|还是")
THINK_WORDS = r"呃|唔|嗯|那个|这个|那啥|怎么说|怎么讲|咋说|想|琢磨|理一理|理理|看看|瞅|瞧|让我|容我|等等|等下|稍等|缓缓"
THINK_REST = set("我你咱啊呀吧嘛呢哦一下先再稍微就还得要眼")   # all a think opener may hold beside THINK_WORDS (review r2)
RESUME_LEAD = r"(?:(?:好|行|嗯|那|对|哦|噢|那个|OK|好吧|行吧)[，,、]\s*|那(?=我))?"
RESUME_START = (r"(?:我|我们)?(?:接着(?!啊|吧)|继续(?:说|讲|聊|刚才|我刚才)|回到|绕回|说回|先说回|话说回来|转回|拉回|拿回话题|言归正传|"
                r"顺着(?:你)?刚才|刚才说到|刚才讲到|刚才说的|刚才讲的|刚才提到|刚说到|刚讲到|之前说到|说到哪|讲到哪|"
                r"刚讲到一半|说到一半|讲到一半|话说一半|(?:还|刚才还|这边还)?没(?:说|讲)完|话(?:还)?没(?:说|讲)完|"
                r"你(?:说|讲)完了|等你说完|你刚(?:才)?打断|被(?:你)?打断|打断(?:前|之前)|刚被打断|从被打断|"
                r"(?:先)?(?:让我|容我)(?:把(?:话|这句|这段|这个|这点|那句))?(?:说|讲)完|(?:说|讲)完这(?:点|个|句|段)|"
                r"把(?:话|那句|这句|这段)(?:说完|讲完|续完|续上|续一下|接上)|续上|重新接上|接前面|往下(?:说|讲)|话头|扯远了|岔开了|跑题了)")
CONFIRM_WORDS = r"行|好|成|对|嗯|得|妥|OK|可以|没问题|收到|明白|清楚|了解|知道了|放心|没事|一言为定|说定了|好的"
SUBCAT_FORMS = {   # what puts a short spoken line in its subcat (design values; prompts ask for the same)
    "think_opener": re.compile(THINK_WORDS),
    "startle": re.compile(r"^(?:啊|哎|诶|呀|嚯|哟|咦|嗬)"),     # an interjection first; 哦 噢 喔 are realisations, not startles
    "stop": re.compile(r"^(?:等等|等一下|等下|等会儿|等，|停|慢着|慢点|别(?![说看])|先别|打住|不对|哎|诶|且慢|先停|先按住|缓一下)|——$"),
    "resume": re.compile("^" + RESUME_LEAD + RESUME_START),     # the resuming phrase opens the line
    "confirm": re.compile(rf"^(?:(?:{CONFIRM_WORDS})(?=[，,。！!])|那就|就这么|我接|我来)"),
}
SUBCAT_FORM_MSG = {
    "think_opener": ("E_THINK", "思考起头只由思考或缓冲的声音、短语组成（呃、唔、那个、怎么说、琢磨……），以“……”或“——”收尾，不带内容词"),
    "startle": ("E_STARTLE", "惊跳句须以脱口的感叹词（啊、哎、诶、呀、哟、咦……）开头；“哦、噢”是恍然，不算惊跳"),
    "stop": ("E_STOP", "急停句须以叫停的词（等等、停、慢着、别、不对……）开头，或以“——”打住；“别说”“别看”不算"),
    "resume": ("E_RESUME", "接回句须以接回话头的说法开头（接着说、回到、说回来、刚才说到哪、还没说完……）"),
    "confirm": ("E_CONFIRM", "确认句须以确认的词开头（行、好、成、可以、没问题、收到……，后面接标点），且不以问号收尾"),
}
EVENT_WORDS = re.compile(r"哈{2,}|呵{2,}|嘻{2,}|嘿{2,}|呜{2,}|唉|哼哼|(?<![㐀-鿿])[哈嘿](?![㐀-鿿])|"
                         r"(?<![A-Za-z])(?:ha){2,}(?![A-Za-z])|(?<![A-Za-z])ha(?:[\s,]+ha)+(?![A-Za-z])|"
                         r"(?<![A-Za-z])(?:he){2,}(?![A-Za-z])|(?<![A-Za-z])(?:phew|ugh)(?![A-Za-z])", re.IGNORECASE)
BRACKETS = re.compile(r"[（）()【】]")
EN_ABBREV = re.compile(r"(?<![A-Za-z])(?:[A-Za-z]\.){2,}|(?<![A-Za-z])(?:Mr|Mrs|Ms|Dr|Prof|etc|vs|approx|Fig|Sec|Eq|Vol|pp|cf|al)\.|"
                       r"(?<![A-Za-z])No\.(?=\s*\d)", re.IGNORECASE)
SHIDE_LEAD = re.compile(r"像|跟|和|同|仿佛|好像|如同")       # 似的 is shì de after a comparison: 像……似的, 跟……似的


def tools():
    """textnorm from research/voice-aesthetics/tools (stdlib only), imported on first use."""
    p = str(VA / "tools")
    if p not in sys.path:
        sys.path.insert(0, p)
    import textnorm
    return textnorm


def erhua_words(text):
    """儿化 words: 儿 right after a Chinese character, not a full-syllable 儿 (女儿, 婴儿) and not word-initial (儿子)."""
    out = []
    for m in re.finditer(rf"(?<=[{CJK}])儿", text):
        i = m.start()
        common = text[i - 1] in ER_COMMON
        if text[i - 1] in ER_FULL_BEFORE or (not common and i + 1 < len(text) and text[i + 1] in ER_FULL_AFTER):
            continue
        out.append(text[i - 1: i + 1])
    return out


CLAUSE_SPLIT = re.compile(r"[，,：:；;。！!？?…—]+")


def last_clause(text):
    parts = [c for c in CLAUSE_SPLIT.split(text) if c.strip()]
    return parts[-1] if parts else ""


def asks(text):
    """True when the last clause is a question by its words (a question word, an A-not-A form, or 吗)."""
    last = last_clause(text)
    return bool(Q_WORD.search(last)) or last.endswith("吗")


def shide_ok(text):
    """似的 as shì de: inside a comparison, 像 / 跟 / 和 ... before it in the same clause."""
    for clause in CLAUSE_SPLIT.split(text):
        k = clause.find("似的")
        if k >= 0 and MISREAD_FORMS["似的"].search(clause) and SHIDE_LEAD.search(clause[:k]):
            return True
    return False


def question_form(text):
    """'intonation' (no particle, no question word in the last clause), 'tag' (a particle other than 吗, or a tag such
    as 是吧), 'other' (吗 or a question word), or None (no ？ at the end)."""
    if not text.endswith("？"):
        return None
    if text.endswith("吗？"):
        return "other"
    if Q_TAG_END.search(text):
        return "tag"
    last = re.split(r"[，,：:；;。！!？?…—]+", text[:-1])[-1]
    return "other" if Q_WORD.search(last) else "intonation"


def en_sentences(text):
    """Sentences of an English line: pieces ending in . ? or ! before a space or the line end."""
    return [p for p in re.split(r"(?<=[.?!])\s+", text.strip()) if re.search(r"[A-Za-z]", p)]


def en_shape(text):
    """SQ statement then question, SS two statements, QS question then statement, S3 three or more; else None."""
    s = en_sentences(text)
    if len(s) < 2 or not all(p.rstrip()[-1:] in (".", "?", "!") for p in s):
        return None
    if len(s) >= 3:
        return "S3"
    a, b = s[0].rstrip()[-1], s[1].rstrip()[-1]
    if a in ".!" and b == "?":
        return "SQ"
    if a == "?" and b in ".!":
        return "QS"
    if a in ".!" and b in ".!":
        return "SS"
    return None


def respelled(text):
    """Readings-table words (tools/tts_readings.json) written other than as the word: Readme, json as a word, and in
    Chinese lines the readings themselves (Read me, To do). File names and paths (config.json) are left alone."""
    tn = tools()
    out = []
    for word, reading in tn.READINGS.items():
        for m in re.finditer(r"(?<![A-Za-z0-9_/\-.])" + re.escape(word) + r"(?![A-Za-z0-9_/\-]|\.\w)", text, re.IGNORECASE):
            if m.group(0) != word:
                out.append(m.group(0))
        if " " in reading and re.search(f"[{CJK}]", text):
            pat = r"(?<![A-Za-z])" + r"\s+".join(map(re.escape, reading.split())) + r"(?![A-Za-z])"
            out += [m.group(0) for m in re.finditer(pat, text, re.IGNORECASE)]
    return out


def master_grams_from_lock(lock):
    """Character trigrams of voice.clone_reference.master.text, as qc_ja's Q-LEAK reads them."""
    p = str(VA / "distill" / "run")
    if p not in sys.path:
        sys.path.insert(0, p)
    import qc_ja
    text = qc_ja.master_prompt_text(lock)
    return text, qc_ja.trigrams(qc_ja.letters(text))


def master_hits(text, grams):
    if not grams:
        return []
    import qc_ja
    return sorted(qc_ja.trigrams(qc_ja.letters(text)) & grams)


def syllables(text):
    return cs.analyse_text(text)["syl"]


def check_add_record(rec, rep, info, master_grams=None):
    """Addendum rules for one record that passed check_seed.check_record; returns True if no rule failed."""
    rid = rec.get("id", "<no id>")
    n_err = len(rep.errors)
    text, cls, cat, sub, focus = rec["text"], rec.get("sft2_class"), rec["category"], rec.get("subcat"), rec.get("focus")
    if cls not in CLASS_CATEGORY or CLASS_CATEGORY[cls] != cat:
        rep.err("E_ADD_CLASS", f"{rid}: sft2_class {cls!r} 与类别 {cat} 不符（spoken/duplex_short、misread/read_hard、en_multi/pure_en）")
        return False
    if rec["anchor"] not in ANCHORS:
        rep.err("E_ADD_ANCHOR", f"{rid}: 补充批只用原点 study_daily 与高唤醒 curious_light，不用 {rec['anchor']}")
    if rec.get("pair_group") is not None or rec.get("toward") is not None:
        rep.err("E_ADD_SCHEMA", f"{rid}: 补充批没有配对组，也没有 mid")
    if cls == "spoken":
        if sub not in SPOKEN_SUBCATS:
            rep.err("E_ADD_SUBCAT", f"{rid}: 口语类 subcat 须 ∈ {list(SPOKEN_SUBCATS)}")
        planned = {f for s, f, *_ in PLAN_SPOKEN if s == sub}
        if focus not in planned:
            rep.err("E_ADD_FOCUS", f"{rid}: {sub} 的 focus 须 ∈ {sorted(map(str, planned))}，实为 {focus!r}")
    elif cls == "misread" and focus not in MISREAD_FORMS:
        rep.err("E_ADD_FOCUS", f"{rid}: 误读词 focus 须 ∈ {list(MISREAD_FORMS)}")
    elif cls == "en_multi" and focus not in {r[0] for r in PLAN_EN}:
        rep.err("E_ADD_FOCUS", f"{rid}: 英文多句 focus 须 ∈ {[r[0] for r in PLAN_EN]}")
    # hygiene
    tn = tools()
    if tn.drop_nonspeech(text) != text:
        rep.err("E_NONSPEECH", f"{rid}: 含当拟声用的嘶、咝或啧（等非语音事件记号，本批不写）")
    if BRACKETS.search(text):
        rep.err("E_BRACKET", f"{rid}: 不得含括号（舞台说明）")
    if EVENT_WORDS.search(text):
        rep.err("E_EVENT_WORD", f"{rid}: 含笑、叹、哭的拟声词（非语音事件，本批不写）")
    if text.endswith(DASH_END) and sub not in DASH_END_SUBCATS:
        rep.err("E_DASH_END", f"{rid}: 句末破折号只用于打住的话（think_opener、stop）")
    # length
    syl = syllables(text)
    if sub == "backchannel":
        n_cjk = len(re.findall(f"[{CJK}]", text))
        if not 1 <= n_cjk <= BACKCHANNEL_MAX_CHARS or re.search(r"[A-Za-z0-9]", text):
            rep.err("E_SHORT", f"{rid}: 附和须是 1–{BACKCHANNEL_MAX_CHARS} 个汉字，不含英文和数字（实为 {n_cjk} 字）")
    elif syl > MAX_SYL.get(sub, MAX_SYL_DEFAULT):
        rep.err("E_ADD_LENGTH", f"{rid}: {sub or cls} 至多 {MAX_SYL.get(sub, MAX_SYL_DEFAULT)} 音节，实为 {syl}")
    # spoken focus rules
    if sub in SUBCAT_FORMS:
        ok = bool(SUBCAT_FORMS[sub].search(text))
        if sub == "think_opener":
            rest = set(re.sub(r"[^\w]", "", re.sub(THINK_WORDS, "", text)))
            ok = ok and text.endswith(("……", DASH_END)) and rest <= THINK_REST
        if sub == "confirm":
            ok = ok and not text.endswith(("？", "?"))
        if not ok:
            code, msg = SUBCAT_FORM_MSG[sub]
            rep.err(code, f"{rid}: {msg}")
    if sub == "startle" and text.endswith("。") and asks(text):
        rep.err("E_STARTLE_Q", f"{rid}: 惊跳句的最后一个小句是问句，句末应为“？”")
    if sub == "filler" and focus in FILLER_FORMS and not FILLER_FORMS[focus].search(text):
        rep.err("E_FILLER", f"{rid}: 填充词行须含「{focus}」")
    if sub == "erhua":
        er = erhua_words(text)
        if not er or (focus == "没事儿" and "没事儿" not in text):
            rep.err("E_ERHUA", f"{rid}: 儿化行须含儿化词" + ("「没事儿」" if focus == "没事儿" else ""))
    if sub == "question":
        form = question_form(text)
        if form is None:
            rep.err("E_QUESTION", f"{rid}: 问句行须以「？」结尾")
        elif form != focus:
            rep.err("E_QUESTION_FORM", f"{rid}: 计划为 {focus}，实测 {form}（语调问句不用语气词和疑问词，附加问句以语气词收尾）")
    # misread words
    if cls == "misread" and focus in MISREAD_FORMS and (not MISREAD_FORMS[focus].search(text)
                                                        or (focus == "似的" and not shide_ok(text))):
        rep.err("E_FOCUS", f"{rid}: 误读词行须含「{focus}」" + ("（似的读 shì de，只用于像……似的、跟……似的）" if focus == "似的" else ""))
    bad = respelled(text)
    if bad:
        rep.err("E_RESPELLED", f"{rid}: 读法表里的词要按原词写（{', '.join(bad)}）；读法由 textnorm 在渲染时套用")
    # English multi-sentence lines
    if cls == "en_multi":
        if EN_ABBREV.search(text):
            rep.err("E_EN_ABBREV", f"{rid}: 英文行不用带点的缩写（e.g.、Dr.），会被当成句子边界")
        shape = en_shape(text)
        if shape is None:
            rep.err("E_EN_MULTI", f"{rid}: 英文行须有两句及以上，每句以 . ? ! 结尾")
        elif shape != focus:
            rep.err("E_EN_SHAPE", f"{rid}: 计划句型 {focus}，实测 {shape}")
    if master_grams:
        hits = master_hits(text, master_grams)
        if hits:
            rep.err("E_MASTER_LEAK", f"{rid}: 含母带提示文本的三元组 {''.join(hits[:3])}…（Q-LEAK 会因此失明）")
    info.update({"syl": syl})
    return len(rep.errors) == n_err


# ----------------------------------------------------------------------------
# Similarity: canonical text, text_key and the adaptive n-gram Jaccard
# ----------------------------------------------------------------------------
def text_key(t):
    """Punctuation- and case-free content (assemble_v1.text_key; check_seed.trigram_set works on the same string)."""
    return re.sub(r"[^\w]", "", t.lower())


def ngram_set(key, n):
    return {key[i:i + n] for i in range(len(key) - n + 1)} if len(key) >= n else set()


def similarity(a, b):
    """Jaccard of character n-grams, n = min(3, len): trigrams as check_seed for ordinary texts, bigrams when one
    side has only two characters (嗯嗯 / 嗯嗯好). One-character texts have no n-gram above 1 and compare by equality:
    a unigram rule would tie 行 to 不行."""
    ka, kb = text_key(a), text_key(b)
    if ka == kb:
        return 1.0
    n = min(3, len(ka), len(kb))
    if n < 2:
        return 0.0
    x, y = ngram_set(ka, n), ngram_set(kb, n)
    return len(x & y) / len(x | y) if x and y else 0.0


class SimIndex:
    """Texts searchable by canonical form, text_key and the adaptive n-gram Jaccard. Trigram candidates come from an
    inverted index; texts with a key of two characters are compared with every short text (keys up to 6 characters,
    beyond which a bigram Jaccard cannot reach 0.5)."""

    SHORT = 2

    def __init__(self):
        self.texts, self.labels = [], []
        self.canon, self.keys = {}, {}
        self.tri = collections.defaultdict(list)
        self.short = []

    def add(self, text, label=""):
        k = len(self.texts)
        self.texts.append(text)
        self.labels.append(label)
        self.canon.setdefault(cs.canon(text), k)
        key = text_key(text)
        self.keys.setdefault(key, k)
        for g in ngram_set(key, 3):
            self.tri[g].append(k)
        if len(key) <= 6:
            self.short.append(k)
        return k

    def matches(self, text, threshold):
        """[(index, how, score)] for indexed texts at or above threshold; how is canon, key or ngram."""
        out = []
        c = self.canon.get(cs.canon(text))
        if c is not None:
            out.append((c, "canon", 1.0))
        key = text_key(text)
        k = self.keys.get(key)
        if k is not None and k != c:
            out.append((k, "key", 1.0))
        seen = {i for i, _, _ in out}
        cand = set()
        if len(key) >= 3:
            for g in ngram_set(key, 3):
                cand.update(self.tri.get(g, ()))
        if len(key) <= 6:
            cand.update(self.short)
        for i in cand:
            if i in seen:
                continue
            s = similarity(text, self.texts[i])
            if s >= threshold:
                out.append((i, "ngram", s))
        return out

    def best(self, text):
        """(index, score) of the most similar indexed text, or (None, 0.0)."""
        best = (None, 0.0)
        for i, _, s in self.matches(text, 0.0001):
            if s > best[1]:
                best = (i, s)
        return best


# ----------------------------------------------------------------------------
# Exclusion sources
# ----------------------------------------------------------------------------
def load_exclusion_texts(path):
    """[(text, label)] from one exclusion source: a JSONL file with a text field (corpora, natural-flow, the
    assembler's exclusions.jsonl with its source labels), the SFT-2 regression set (every text, front-end text and
    forced-choice alternative), or the advanced listening pack's metrics.json (every clause and the joined line)."""
    path = Path(path)
    raw = path.read_text(encoding="utf-8")
    out = []
    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        data = None
    if isinstance(data, dict) and isinstance(data.get("items"), list):          # sft2_regress.json
        for it in data["items"]:
            ck = it.get("check") or {}
            for t in [it.get("text"), it.get("frontend"), ck.get("right")] + list(ck.get("wrong") or []):
                if isinstance(t, str) and t.strip():
                    out.append((t, f"{path.name}:{it.get('id')}"))
        return out
    if isinstance(data, list):                                                  # advanced pack metrics.json
        for e in data:
            clauses = [c for c in (e.get("clauses") or []) if isinstance(c, str)]
            for t in clauses + ["".join(clauses)] * (len(clauses) > 1):
                out.append((t, f"{path.name}:{e.get('item')}"))
        return out
    for ln, line in enumerate(raw.splitlines(), 1):
        if not line.strip():
            continue
        r = json.loads(line)
        t = r.get("text")
        if isinstance(t, str) and t.strip():
            src = r.get("source")      # the assembler's exclusions.jsonl labels; corpus rows carry a dict here
            label = src if isinstance(src, str) else f"{path.name}:{r.get('id', ln)}" + (f":{r['split']}" if r.get("split") else "")
            out.append((t, label))
    return out


def load_eval_hashes(path):
    """{'canon': set, 'textnorm': set} from an eval-text hash file: corpus v1's lists (sha256 of check_seed.canon) or
    the extension format (sha256 of textnorm.normalize per id); other normalisers are not comparable here."""
    d = json.loads(Path(path).read_text(encoding="utf-8"))
    out = {"canon": set(), "textnorm": set()}
    for k in ("test", "style_holdout", "dev"):
        if isinstance(d.get(k), list):
            out["canon"].update(d[k])
    if d.get("normaliser") == "textnorm" and isinstance(d.get("sha256"), dict):
        out["textnorm"].update(d["sha256"].values())
    return out


EVAL_SPLITS = {"dev", "test", "style_holdout", "emotion_holdout"}
EVAL_CLAUSE_SPLIT = re.compile(r"[，,：:；;。！!？?…—]+|\.(?=\s|$)")
CLAUSE_MIN_UNITS, CLAUSE_MIN_KEY = 4, 5      # shorter clauses are the filler words this batch teaches (没事儿, 行吧行吧)
SHORT_EDIT_MAX_KEY = 4


def is_eval_label(label):
    """Evaluation or probe texts among the exclusion sources: the dev, test and holdout rows of a corpus
    (file:id:split), and every text of a source without splits (the regression set, the advanced pack, natural-flow,
    the master's prompt text)."""
    parts = str(label).split(":")
    return parts[-1] in EVAL_SPLITS if len(parts) >= 3 else True


def clause_keys(text):
    """Keys of the clauses of an evaluation text long enough to count as a reused clause: at least 4 units (Chinese
    characters plus Latin words) and 5 key characters."""
    out = set()
    for c in EVAL_CLAUSE_SPLIT.split(text):
        k = text_key(c)
        units = len(re.findall(f"[{CJK}]", c)) + len(re.findall(r"[A-Za-z]+", c))
        if units >= CLAUSE_MIN_UNITS and len(k) >= CLAUSE_MIN_KEY:
            out.add(k)
    return out


def one_edit(a, b):
    """Levenshtein distance exactly 1 between two keys of at least two characters (a single character is one edit
    from every other single character, so those compare by equality only)."""
    if a == b or min(len(a), len(b)) < 2 or abs(len(a) - len(b)) > 1:
        return False
    if len(a) == len(b):
        return sum(x != y for x, y in zip(a, b)) == 1
    short, long_ = (a, b) if len(a) < len(b) else (b, a)
    return any(short == long_[:i] + long_[i + 1:] for i in range(len(long_)))


class EvalTexts:
    """Review r2 leak checks the n-gram rule misses, against the evaluation texts among the exclusion sources: a line
    holding a whole evaluation clause (a short evaluation line opening a longer line), and for keys of 4 characters
    or fewer a one-character edit (窗台很凉 / 窗台很冷). Examples here and in the tests are synthetic: evaluation texts
    themselves never go into the repository."""

    def __init__(self, sources):
        self.clauses, self.short = {}, []
        for text, label in sources:
            if not is_eval_label(label):
                continue
            for k in clause_keys(text):
                self.clauses.setdefault(k, (label, text))
            k = text_key(text)
            if 2 <= len(k) <= SHORT_EDIT_MAX_KEY + 1:
                self.short.append((k, text, label))

    def contained(self, text):
        key = text_key(text)
        return [(self.clauses[k][0], self.clauses[k][1], k) for k in self.clauses if k in key]

    def edited(self, text):
        key = text_key(text)
        if not 2 <= len(key) <= SHORT_EDIT_MAX_KEY:
            return []
        return [(label, t) for k, t, label in self.short if one_edit(key, k)]


def hardcoded_texts(seed_dir=HERE):
    """Sentence-like string constants of the expansion prompts (expand_sft2.py: every literal and every quoted example
    inside one) and of the tests in this directory. No corpus line may equal or nearly equal one (review r2: a test
    line was the prompt's own example)."""
    import ast
    out = []
    for p in [seed_dir / "expand_sft2.py"] + sorted(seed_dir.glob("test_*.py")):
        for node in ast.walk(ast.parse(p.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Constant) and isinstance(node.value, str):
                s = node.value
                for x in [s] + re.findall(r"“([^”]+)”", s) + re.findall(r'"([^"]+)"', s):
                    x = x.strip()
                    if re.search(f"[{CJK}]", x) or len(re.findall(r"[A-Za-z]+", x)) >= 3:
                        out.append((x, f"{p.name}:literal"))
    return out


def hardcoded_index():
    idx = SimIndex()
    for t, label in hardcoded_texts():
        idx.add(t, label)
    return idx


def hardcoded_hits(idx, text):
    """Equal to a hard-coded string (canonical form or text_key), or n-gram Jaccard >= 0.5 when both keys have 5+
    characters. Short strings compare by equality only: against test literals a one-character edit is mostly chance
    (这个好 / 这个嘛, 我就说 / 我是说), so near copies of a short prompt example are left to the review."""
    key = text_key(text)
    return [(i, how, s) for i, how, s in idx.matches(text, 0.5)
            if how != "ngram" or min(len(key), len(text_key(idx.texts[i]))) >= 5]


def line_lang(rec):
    """make_jobs.row_lang for zh-batch rows: pure_en is English, everything else zh."""
    return rec.get("lang") or ("en" if rec.get("category") == "pure_en" else "zh")


def text_hashes(rec):
    tn = tools()
    canon = hashlib.sha256(cs.canon(rec["text"]).encode("utf-8")).hexdigest()
    norm = hashlib.sha256(tn.normalize(rec["text"], line_lang(rec)).encode("utf-8")).hexdigest()
    return canon, norm


# ----------------------------------------------------------------------------
# Corpus-level checks
# ----------------------------------------------------------------------------
def check_records(records, rep, master_grams=None):
    ok, infos, seen = [], [], set()
    for rec in records:
        if rec.get("id") in seen:
            rep.err("E_DUP_ID", f"重复 id {rec.get('id')}")
        seen.add(rec.get("id"))
        info = {}
        if not cs.check_record(rec, rep, info, extra_subcats=NEW_SUBCATS, extra_end=(DASH_END,)):
            continue
        if check_add_record(rec, rep, info, master_grams):
            ok.append(rec)
            infos.append(info)
    return ok, infos


def run(records, profile, rep, master_grams=None):
    prof = PROFILES[profile]
    ok, infos = check_records(records, rep, master_grams)
    n = len(ok)
    rep.say(f"档案（profile）: {profile}    记录数: {len(records)}    通过逐行检查: {n}")
    if not prof["min_total"] <= len(records) <= prof["max_total"]:
        rep.err("E_QUOTA_TOTAL", f"总数 {len(records)} 不在 [{prof['min_total']}, {prof['max_total']}]")
    if n == 0:
        return
    units = plan_units()
    got = collections.Counter(unit_key(r["sft2_class"], r.get("subcat"), r.get("focus"), r["anchor"]) for r in ok)
    rep.say("\n[1] 三类与风格档（实际 / 计划；原点 study_daily，高唤醒 curious_light）")
    for cls in CLASS_CATEGORY:
        plan_c = sum(u["n"] for u in units if u["class"] == cls)
        got_c = sum(1 for r in ok if r["sft2_class"] == cls)
        by_a = collections.Counter(r["anchor"] for r in ok if r["sft2_class"] == cls)
        rep.say(f"    {cls:<9s}{got_c:>5d} / {plan_c:<5d}" + "".join(
            f"  {STYLE_NAME[a]} {by_a[a]} / {sum(u['n'] for u in units if u['class'] == cls and u['anchor'] == a)}" for a in ANCHORS))
        if profile == "add" and got_c < math.floor(prof["class_min_share_of_plan"] * plan_c):
            rep.err("E_QUOTA_CLASS", f"{cls}: {got_c} < 计划 {plan_c} 的 {prof['class_min_share_of_plan']:.0%}")
    rep.say("\n[2] 子类、焦点 × 风格档（实际 / 计划）")
    for u in units:
        k = unit_key(u["class"], u["subcat"], u["focus"], u["anchor"])
        if u["anchor"] == ANCHORS[0]:
            k2 = unit_key(u["class"], u["subcat"], u["focus"], ANCHORS[1])
            n2 = next(x["n"] for x in units if unit_key(x["class"], x["subcat"], x["focus"], x["anchor"]) == k2)
            rep.say(f"    {u['class']}/{u['subcat'] or '-'}/{u['focus'] or '-'}: {got[k]}+{got[k2]} / {u['n']}+{n2}")
        if profile == "add" and got[k] < math.floor(prof["unit_min_share_of_plan"] * u["n"]):
            rep.err("E_QUOTA_UNIT", f"{k}: {got[k]} < 计划 {u['n']} 的 {prof['unit_min_share_of_plan']:.0%}")
    planned_keys = {unit_key(u["class"], u["subcat"], u["focus"], u["anchor"]) for u in units}
    stray = [k for k in got if k not in planned_keys]
    if stray:
        rep.err("E_QUOTA_UNIT", f"计划外的单元：{stray[:5]}")

    rep.say("\n[3] 长度与句末")
    by_sub = collections.defaultdict(list)
    for r, i in zip(ok, infos):
        by_sub[r.get("subcat") or r["sft2_class"]].append(i["syl"])
    for s, v in sorted(by_sub.items()):
        v.sort()
        rep.say(f"    {s:<13s} 音节 中位 {v[len(v) // 2]}，最小 {v[0]}，最大 {v[-1]}（{len(v)} 行）")
    ends = collections.Counter("——" if r["text"].endswith("——") else ("……" if r["text"].endswith("……") else r["text"][-1])
                               for r in ok)
    rep.say("    句末: " + ", ".join(f"{k}×{v}" for k, v in ends.most_common()))
    forms = collections.Counter(question_form(r["text"]) for r in ok if r.get("subcat") == "question")
    intonation = sum(1 for r in ok if r["sft2_class"] != "en_multi" and question_form(r["text"]) == "intonation")
    rep.say(f"    问句子类: " + ", ".join(f"{k}={v}" for k, v in sorted(forms.items(), key=lambda kv: str(kv[0])))
            + f"；全部中文行里的语调问句 {intonation} 行")
    q_n = sum(forms.values())
    if profile == "add" and q_n and forms["intonation"] / q_n < prof["intonation_min_share"]:
        rep.err("E_QUESTION_FORM", f"问句子类里语调问句占 {forms['intonation'] / q_n:.2f} < {prof['intonation_min_share']}")
    shapes = collections.Counter(en_shape(r["text"]) for r in ok if r["sft2_class"] == "en_multi")
    sents = collections.Counter(len(en_sentences(r["text"])) for r in ok if r["sft2_class"] == "en_multi")
    rep.say("    英文句型: " + ", ".join(f"{k}={v}" for k, v in sorted(shapes.items(), key=lambda kv: str(kv[0])))
            + "；句数: " + ", ".join(f"{k} 句×{v}" for k, v in sorted(sents.items())))
    er = collections.Counter(w for r in ok if r.get("subcat") == "erhua" for w in erhua_words(r["text"]))
    rep.say("    儿化词: " + ", ".join(f"{w}×{c}" for w, c in er.most_common(15)))
    mis = collections.Counter(m.group(0) for r in ok if r["sft2_class"] == "misread"
                              for m in MISREAD_FORMS[r["focus"]].finditer(r["text"]))
    rep.say("    误读词（行内写法）: " + ", ".join(f"{w}×{c}" for w, c in mis.most_common(25)))

    rep.say("\n[4] 重复与近重复（自适应 n 元 Jaccard；跨 family ≥0.5 为错，≥0.35 为警告）")
    by_text = collections.Counter(r["text"] for r in ok)
    for t, c in by_text.items():
        if c > 1:
            rep.err("E_DUP_TEXT", f"文本重复 {c} 次：{t}")
    idx = SimIndex()
    fam = []
    worst, n_warn = 0.0, 0
    for r in ok:
        for i, how, s in idx.matches(r["text"], 0.35):
            if fam[i] == r["family"]:
                continue
            worst = max(worst, s)
            if s >= 0.5:
                rep.err("E_NEAR_DUP", f"近重复（{how} {s:.2f}）：{r['text']} | {idx.texts[i]}")
            else:
                rep.warn("W_NEAR_DUP", f"相似（{how} {s:.2f}）：{r['text']} | {idx.texts[i]}")
                n_warn += 1
        idx.add(r["text"])
        fam.append(r["family"])
    rep.say(f"    跨 family 相似度 ≥0.35 的对数 {n_warn}" + (f"，其中最大 {worst:.2f}" if n_warn else "（没有）"))
    if profile == "add":      # the seed examples are what the prompts quote, so only the corpus is held to this
        hard = hardcoded_index()
        n_hard = 0
        for r in ok:
            for i, how, s in hardcoded_hits(hard, r["text"]):
                rep.err("E_HARDCODED", f"{r['id']}: 与提示或测试里写死的文本相同或近似（{how} {s:.2f}，{hard.labels[i]}）："
                                       f"{r['text']} | {hard.texts[i]}")
                n_hard += 1
        rep.say(f"    与提示、测试里写死的文本（{len(hard.texts)} 条）相同或近似：{n_hard}")
    for cls in CLASS_CATEGORY:
        rows = [r for r, i in zip(ok, infos) if r["sft2_class"] == cls and r.get("subcat") not in
                ("filler", "think_opener", "backchannel", "startle", "stop")]
        if not rows:
            continue
        op = collections.Counter("".join(cs.analyse_text(r["text"])["units"][:2]) for r in rows)
        top, c = op.most_common(1)[0]
        rep.say(f"    {cls} 最常见开头“{top}” {c}/{len(rows)}")
        if profile == "add" and c / len(rows) > prof["opener_warn"]:
            rep.warn("W_TEMPLATE", f"{cls}: 开头“{top}”占 {c / len(rows):.3f} > {prof['opener_warn']}")
        df = collections.Counter(g for r in rows for g in {run_[k:k + 4] for run_ in cs.cjk_runs(r["text"])
                                                            for k in range(len(run_) - 3)})
        for g, c in df.most_common(5):
            if profile == "add" and c / len(rows) > prof["ngram4_warn"] and not any(g in f for f in FOCUS_WORDS):
                rep.warn("W_TEMPLATE", f"{cls}: 四元组“{g}”出现在 {c}/{len(rows)} 行")

    if prof["require_split"]:
        rep.say("\n[5] 切分（按 family）")
        fam_split = collections.defaultdict(set)
        split_c = collections.Counter()
        for r in ok:
            s = r.get("split")
            if s not in ("train", "dev", "test"):
                rep.err("E_SPLIT", f"{r['id']}: split 须 ∈ train/dev/test")
            fam_split[r["family"]].add(s)
            split_c[s] += 1
        for f, ss in fam_split.items():
            if len(ss) > 1:
                rep.err("E_SPLIT", f"family {f} 跨越多个 split: {sorted(map(str, ss))}")
        for s in ("train", "dev", "test"):
            rep.say(cs.share_line(s, split_c[s], n))
        lo, hi = prof["split_share"]
        for s in ("dev", "test"):
            if not lo <= split_c[s] / n <= hi:
                rep.err("E_SPLIT", f"{s} 占 {split_c[s] / n:.3f}，不在 [{lo}, {hi}]")
            for cls in CLASS_CATEGORY:
                if not any(r["sft2_class"] == cls and r.get("split") == s for r in ok):
                    rep.warn("W_SPLIT", f"{s} 里没有 {cls} 行")
        cell = collections.Counter((r["sft2_class"], r["anchor"], r.get("split")) for r in ok)
        rep.say("    三类 × 风格档 × 切分: " + "; ".join(
            f"{c}/{STYLE_NAME[a]} " + "/".join(str(cell[(c, a, s)]) for s in ("train", "dev", "test"))
            for c in CLASS_CATEGORY for a in ANCHORS))


FOCUS_WORDS = tuple(list(FILLER_FORMS) + ["没事儿", "倒也是哦", "行吧行吧", "那个就是说"] + [r[0] for r in PLAN_MISREAD])


def check_excluded(records, sources, rep, hashes=None):
    """Exclusion overlap of every record text: exact, same text_key or n-gram Jaccard >= 0.5 against each source;
    canonical and textnorm hashes against the eval hash files."""
    idx = SimIndex()
    for text, label in sources:
        idx.add(text, label)
    hits, worst, near = 0, 0.0, 0
    per_source = collections.Counter()
    for r in records:
        t = r.get("text")
        if not isinstance(t, str):
            continue
        best = 0.0
        for i, how, s in idx.matches(t, 0.0001):      # every text sharing an n-gram, so the maximum is the true one
            best = max(best, s)
            if s >= 0.5:
                rep.err("E_EXCLUDED_OVERLAP", f"{r.get('id')}: 与排除文本重叠（{how} {s:.2f}，{idx.labels[i]}）：{t} | {idx.texts[i]}")
                hits += 1
                per_source[idx.labels[i].split(":")[0]] += 1
        if 0.35 <= best < 0.5:
            near += 1
        worst = max(worst, best)
    rep.say(f"\n[6] 与排除语料的重叠：排除文本 {len(sources)} 条；命中 {hits}；最大相似度 {worst:.2f}；"
            f"0.35–0.5 的行 {near}（允许，记录在案）")
    if per_source:
        rep.say("    命中来源: " + ", ".join(f"{k}×{v}" for k, v in per_source.most_common()))
    ev = EvalTexts(sources)
    n_clause = n_edit = 0
    for r in records:
        t = r.get("text")
        if not isinstance(t, str):
            continue
        for label, et, k in ev.contained(t):
            rep.err("E_EVAL_CLAUSE", f"{r.get('id')}: 含评测文本的整个小句“{k}”（{label}）：{t} | {et}")
            n_clause += 1
        for label, et in ev.edited(t):
            rep.err("E_SHORT_EDIT", f"{r.get('id')}: 与评测文本只差一个字（{label}）：{t} | {et}")
            n_edit += 1
    rep.say(f"    评测文本 {len(ev.clauses)} 个小句（≥{CLAUSE_MIN_UNITS} 个字词）、{len(ev.short)} 条短文本："
            f"整句包含 {n_clause}，短文本一字之差 {n_edit}")
    if hashes is not None:
        h_hits = 0
        for r in records:
            if not isinstance(r.get("text"), str):
                continue
            canon, norm = text_hashes(r)
            if canon in hashes["canon"] or norm in hashes["textnorm"]:
                rep.err("E_EVAL_HASH", f"{r.get('id')}: 文本的哈希在评测哈希表里：{r['text']}")
                h_hits += 1
        rep.say(f"    评测哈希：canon {len(hashes['canon'])} 个、textnorm {len(hashes['textnorm'])} 个；命中 {h_hits}")


def print_plan(rep):
    units = plan_units()
    rep.say("SFT-2 补充批计划（设计值）：原点 study_daily / 高唤醒 curious_light")
    for cls in CLASS_CATEGORY:
        us = [u for u in units if u["class"] == cls]
        rep.say(f"{cls}（{CLASS_CATEGORY[cls]}）: {sum(u['n'] for u in us)} 行 = "
                + " + ".join(f"{STYLE_NAME[a]} {sum(u['n'] for u in us if u['anchor'] == a)}" for a in ANCHORS))
        rows = collections.OrderedDict()
        for u in us:
            rows.setdefault((u["subcat"], u["focus"]), []).append(u["n"])
        for (s, f), ns in rows.items():
            rep.say(f"    {s or '-'}/{f or '-'}: " + " + ".join(map(str, ns)))
    total = sum(u["n"] for u in units)
    rep.say(f"合计 {total} 行；原点 {sum(u['n'] for u in units if u['anchor'] == ANCHORS[0])}，"
            f"高唤醒 {sum(u['n'] for u in units if u['anchor'] == ANCHORS[1])}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("paths", nargs="*", type=Path)
    ap.add_argument("--profile", choices=sorted(PROFILES), default="seed")
    ap.add_argument("--controls", choices=("none", "refs"), default="none",
                    help="none: text layer (fish_control = text); refs: plus teacher_ref from --control-map")
    ap.add_argument("--control-map", type=Path)
    ap.add_argument("--exclude", type=Path, action="append", default=[],
                    help="JSONL with a text field, sft2_regress.json or the advanced pack's metrics.json (repeatable)")
    ap.add_argument("--exclude-hashes", type=Path, action="append", default=[], help="eval-text hash file (repeatable)")
    ap.add_argument("--lock", type=Path, help="voice_profile.lock: no line may hold a trigram of the master's prompt text")
    ap.add_argument("--report", type=Path)
    ap.add_argument("--print-plan", action="store_true")
    a = ap.parse_args(argv)
    if (a.controls == "refs") != (a.control_map is not None):
        print("--control-map is required with --controls refs and only allowed there", file=sys.stderr)
        return 2
    cs.CONTROL_MODE = a.controls
    if a.control_map is not None:
        cs.CONTROL_MAP = json.loads(a.control_map.read_text(encoding="utf-8"))
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except (AttributeError, ValueError):
        pass
    rep = cs.Report()
    if a.print_plan:
        print_plan(rep)
    if a.paths:
        records = []
        for p in a.paths:
            for ln, line in enumerate(p.read_text(encoding="utf-8").splitlines(), 1):
                if line.strip():
                    try:
                        records.append(json.loads(line))
                    except json.JSONDecodeError as e:
                        rep.err("E_JSON", f"{p.name}:{ln}: {e}")
        grams = None
        if a.lock:
            master, grams = master_grams_from_lock(a.lock)
        if a.print_plan:
            rep.say("")
        rep.say("文件: " + ", ".join(p.name for p in a.paths) + f"；控制层: {a.controls}"
                + (f"；排除: {', '.join(p.name for p in a.exclude)}" if a.exclude else "")
                + (f"；评测哈希: {', '.join(p.name for p in a.exclude_hashes)}" if a.exclude_hashes else "")
                + ("；母带文本三元组扫描: 开" if grams else ""))
        run(records, a.profile, rep, grams)
        sources = [x for p in a.exclude for x in load_exclusion_texts(p)]
        hashes = None
        if a.exclude_hashes:
            hashes = {"canon": set(), "textnorm": set()}
            for p in a.exclude_hashes:
                h = load_eval_hashes(p)
                hashes["canon"] |= h["canon"]
                hashes["textnorm"] |= h["textnorm"]
        if sources or hashes is not None:
            check_excluded(records, sources, rep, hashes)
        if a.controls == "refs":
            per = collections.Counter(f"{r.get('anchor')}->{r.get('teacher_ref')}" for r in records)
            rep.say("\n[控制层] " + ", ".join(f"{k}×{v}" for k, v in sorted(per.items())))
    elif not a.print_plan:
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
    if a.report:
        a.report.write_text(out, encoding="utf-8", newline="\n")
    return 0 if not rep.errors else 1


if __name__ == "__main__":
    sys.exit(main())
