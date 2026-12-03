"""One entry point for TTS text normalisation, routed by the line's language (lock 1.5.0 draft, JA-PLAN r1 3.2).

  zh, zh-en  non-speech interjections out, zh_numnorm.normalize(text, lang) (Chinese spoken forms), readings table
  en         non-speech interjections out, zh_numnorm.normalize(text, "en") (English lines keep their digits), readings
  ja         ja_numnorm.spoken(text) (Japanese v1: notation, then kana readings of times, dates, counters, percentages
             and plain numbers; never zh_numnorm), then ja_numnorm.katakana_terms (Latin terms of ja_terms.json in
             katakana; the Japanese pilot's F pack). The readings table and the interjection rule are not used.
  else       ValueError: a missing or unknown language is an error, never a silent fallback

The same function serves the teacher input, the student's training text and live text, so the three always agree.

Readings table (tts_readings.json, draft): all-caps technical words whose usual reading is a word rather than letters
(README -> "Read me": at the first student's edge acceptance, 2026-11-27, all three arms misread README). A reading
keeps the word's letters in order and changes only case and spacing, so the ASR checks still match the corpus spelling.

Non-speech interjections (NONSPEECH): 嘶, 咝 and 啧 are dropped wherever they are not part of a word on the keep list
(KEEP_RE: 嘶哑, 嘶鸣, 声嘶力竭, 啧啧称奇, 咝咝作响, 啧了一声 ...), together with the punctuation that follows them, so
the TTS never reads them as a syllable (the first student read "嘶，有点难办。" as 死, with a 240 ms onset). Live text
writes them glued to words too (嘶好冷, 疼嘶……), so position does not decide. A quoted or bracketed sound goes with its
quotes; square-bracket tags are left alone; a comma left dangling at the end becomes 。. The sound itself waits for a
non-speech event marker. A line that is nothing but such a sound normalises to "".

numbers_only() is the normalisation before the readings table and the interjection rule (number rules only; for ja,
before the katakana terms), for telling renders made under it apart (pack_sft). module_sha256() gives the LF hashes of
the modules and the two tables.
"""
import hashlib
import json
import re
from pathlib import Path

import ja_numnorm
import zh_numnorm

HERE = Path(__file__).resolve().parent
LANGS = ("zh", "zh-en", "en", "ja")
MODULES = ("textnorm.py", "zh_numnorm.py", "ja_numnorm.py", "tts_readings.json", "ja_terms.json")
READINGS_SCHEMA = "galatea.voice-distill.tts-readings/1"
NONSPEECH = "嘶咝啧"
# words and phrases that read the character as speech; matched first and kept
KEEP_RE = re.compile("声嘶力竭|人喊马嘶|马嘶|嘶哑|嘶鸣|嘶吼|嘶喊|嘶叫|嘶声|(?:嘶嘶|咝咝)(?=声|作响|地|的)"
                     "|啧啧(?:称奇|称赞|称羡|赞叹)|啧有烦言"
                     "|[“「『（(]?[嘶咝啧]+[”」』）)]?(?=了一声|的一声|地一声|了一下|了两声|了一口)")
_TRAIL = "[\\s，,、。！!？?…～~〜—―：；:;]*"           # no '-' or '.': they may start a number (嘶，-5 度)
_QUOTED = re.compile(f"[“「『（(]\\s*[{NONSPEECH}]+{_TRAIL}[”」』）)]{_TRAIL}")
NONSPEECH_RE = re.compile(f"[{NONSPEECH}]+{_TRAIL}")
_TAG = re.compile(r"\[[^\[\]]*\]")
_LEAD = re.compile("^[\\s，,、。！!？?…～~〜—―：；:;]+")


def load_readings(path=HERE / "tts_readings.json"):
    """{word: reading} from the table, each entry checked: an all-caps word, and a reading with the same letters and
    digits in the same order (only case and spacing differ)."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if data.get("schema") != READINGS_SCHEMA or not isinstance(data.get("entries"), dict):
        raise ValueError(f"{path}: not a {READINGS_SCHEMA} table")
    out = {}
    for word, entry in data["entries"].items():
        reading = entry.get("reading") if isinstance(entry, dict) else None
        if not re.fullmatch(r"[A-Z][A-Z0-9]+", word) or not isinstance(reading, str):
            raise ValueError(f"{path}: {word!r} needs an all-caps key and a reading")
        if re.sub(r"[^a-z0-9]", "", reading.lower()) != word.lower() or not re.fullmatch(r"[A-Za-z0-9 ]+", reading):
            raise ValueError(f"{path}: the reading of {word} must keep its letters in order (only case and spaces change)")
        out[word] = reading
    return out


READINGS = load_readings()
READING_RE = re.compile(r"(?<![A-Za-z0-9_])(" + "|".join(sorted(map(re.escape, READINGS), key=len, reverse=True))
                        + r")(s?)(?![A-Za-z0-9_])") if READINGS else None      # a plural s stays (TODOs -> To dos)


def drop_nonspeech(text):
    """Drop 嘶/咝/啧 used as a sound (module docstring); tags and keep-list words are masked while matching."""
    if not any(c in text for c in NONSPEECH):
        return text
    held = []

    def hold(m):
        held.append(m.group(0))
        return chr(0xE000 + len(held) - 1)              # Private Use Area: never in corpus or live text
    t = KEEP_RE.sub(hold, _TAG.sub(hold, text))
    if not any(c in t for c in NONSPEECH):
        return text
    sound = f"[“「『（(]?\\s*[{NONSPEECH}]+{_TRAIL}[”」』）)]?{_TRAIL}"
    at_start = re.match(f"\\s*{sound}", t) is not None
    at_end = re.search(f"{sound}$", t) is not None
    t = NONSPEECH_RE.sub("", _QUOTED.sub("", t))
    if at_start:
        t = _LEAD.sub("", t)                             # punctuation the sound left at the start
    if at_end:
        t = re.sub("[，,、：；:;]+$", "。", t)            # a comma left dangling at the end
    return re.sub("[-]", lambda m: held[ord(m.group(0)) - 0xE000], t)


def apply_readings(text):
    return READING_RE.sub(lambda m: READINGS[m.group(1)] + m.group(2), text) if READING_RE else text


def _reading_folds():
    folds = []
    for word, reading in sorted(READINGS.items()):
        alt = "|".join(r"[\s\-]*".join(map(re.escape, f.split())) for f in sorted({word, reading}, key=len, reverse=True))
        folds.append((re.compile(r"(?<![A-Za-z0-9])(?:" + alt + r")(s?)(?![A-Za-z0-9])", re.I), word.lower()))
    return folds


READING_FOLDS = _reading_folds()


def has_reading_word(text):
    return bool(READING_RE and READING_RE.search(text or ""))


def fold_readings(text):
    """For scoring only (QC, lang_gate): a readings-table word or its reading, in any case and with spaces or hyphens
    between its parts, becomes the word in lower case, so README, Read me, read-me and readme compare equal."""
    for pattern, token in READING_FOLDS:
        text = pattern.sub(lambda m: token + m.group(1), text)
    return text


def numbers_only(text, lang):
    """The number rules alone (this module before the readings table and the interjection rule)."""
    if lang in ("zh", "zh-en", "en"):
        return zh_numnorm.normalize(text, lang)
    if lang == "ja":
        return ja_numnorm.spoken(text)
    raise ValueError(f"unknown line language {lang!r}; expected one of {LANGS}")


def has_speech(text):
    """True when a text has something to say once square-bracket tags are out (a letter or a digit)."""
    return re.search(r"\w", _TAG.sub("", text or "")) is not None


def normalize(text, lang):
    if lang in ("zh", "zh-en", "en"):
        return apply_readings(zh_numnorm.normalize(drop_nonspeech(text), lang))
    if lang == "ja":
        return ja_numnorm.katakana_terms(ja_numnorm.spoken(text))
    return numbers_only(text, lang)                     # raises: unknown language


def module_sha256():
    return {name: hashlib.sha256((HERE / name).read_bytes().replace(b"\r\n", b"\n")).hexdigest() for name in MODULES}
