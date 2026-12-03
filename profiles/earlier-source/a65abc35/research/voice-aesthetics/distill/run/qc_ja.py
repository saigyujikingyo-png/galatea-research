"""QC v1.3-ja for Japanese teacher audio (JA-PLAN r1 section 4), after the Japanese pilot's listening (2026-11-27: one
reviewer on the A-G pack, relayed by the experimenter; labels in the pilot folder, agreement by ja_judge_calibrate.py).

v1.3 changes, each from the pilot (v1.2 against the listening: recall 0.667, false calls 0.69 on the strict set):
  Q2       numbers compared at the kana layer on both sides when the front end reads them out (ja_numnorm v1) instead
           of stripped (the kana-number variants were rejected 6 of 8 times: only digits were stripped); both sides
           kana_fold_light (long-vowel marks and small tsu dropped, small vowels and ヴ ヂ ヅ ヲ made usual; voicing
           kept, so さんぼん against さんほん still counts)
  Q-TERM   a missed reading is also looked for in the whole transcript's folded pronunciation ("sound": the ASR
           wrote PyTorch as 配当値, Jupyter as チューピター, Overleaf as オーブリーフ; readings of 4+ folded kana); soft
           line TERM_MISSED_SOFT -3.5 on the teacher-forced score (Q-TERM-SOFT flags)
  HARD     the style meter's acoustic hard limits flag (HARD_MODE; the listener called all five acoustic rejects
           wrong: A1, A2, G1, G6, G8)
  judge    --reading-judge (ja_judge.py, an audio model of another family): JA-XTALK / JA-OMIT / JA-MISREAD flags for
           Chinese cross-talk, skipped words and other misreadings, which Whisper writes back as the expected text
           (v1.2 caught 0 of 3 omissions and 4 of 7 cross-talk cases); --reading-judge-mode gate only after calibration
  Q8       unchanged: SPK-01 0.70 on clips >= 1.2 s is lock red line R3.S1; a Japanese floor or minimum length is a
           proposal for the lock's change control (A2 and G5 were rejected by it, both passed by the listener)
The v1.2 text below still describes the rules that did not change.

QC v1.2-ja, provisional until the Japanese pilot calibrates it (JA-PLAN r1 section 4).

Japanese lines (lang "ja") only. Chinese and English lines stay with qc_v1.py, which this file imports and never
changes, so the Chinese path is byte for byte what it was. Subcommands run in the environment that has their
dependencies:

  asr      (torch + transformers; GPU machines): Whisper-large-v3 transcript with language="ja"; a language-ID pass
           without a forced language (the decoder's first step after <|startoftranscript|>, softmax over the language
           tokens; the LID_TOP_K most probable languages, no transcript); --force-scores --terms: teacher-forced
           <|ja|> log-probabilities of every Latin term of the source, the higher of its Latin spelling and its
           katakana primary reading; resumable like qc_v1 asr
  spk-emb  (onnxruntime + torchaudio): SPK-01 embeddings with the METRICS 2.3 front end of tools/spk01.py (whose
           embed() is local to its main), only for the two report-only diagnostics of JA-PLAN 4.4; the red line
           itself reads spk01.py's cosines
  feats    (librosa): tools/tier_measure.feats with the mora as its unit (the job's `morae` field when present, else
           ja_reading.morae of the normalised text); ar_syl_s is morae per second here
  judge    (stdlib; readings through tools/ja_reading.pron, which needs fugashi + unidic-lite): verdicts and summary

Rules in judge (v1.2-ja; design values of JA-PLAN r1 4.1-4.5, every threshold is re-set by the Japanese pilot):
  Q1       status GENERATED, no cap hit, no clipped samples, articulation rate 3.5-12 morae/s            -> REJECT
  EDGE-01  silence before the first speech frame > 0.4 s or after the last > 0.6 s (unchanged)           -> REJECT
  Q2       reading error rate > 0.15, one recogniser (Whisper, ja), counted on the katakana pronunciation. Both
           sides: ja_numnorm v0 (width folding first); each Latin term replaced by its ja_terms primary reading
           (so loss and ロス compare equal); numerals stripped (Arabic, kanji and the kana readings of fixed
           counters; numbers are Q-NUM's; lexical 一 of 一緒 and 十分 'enough' stay); fillers えっと えー あの
           うーん まあ removed where they open the text or follow punctuation; the same pron; punctuation and
           symbols removed. Edit distance / source length                                               -> REJECT
           a think_opener made only of fillers: no transcript checks at all (Q1, EDGE-01, SPK; STYLE on pass 2)
           a backchannel of <= 4 morae: the transcript's form must be in the source's class of
           BACKCHANNEL_VARIANTS (うん, ううん and うーん never share a class)                          -> REJECT Q2:backchannel
           a known Whisper hallucination (HALLUCINATIONS) in the transcript but not in the source: treated as
           no transcript, retryable                                                                      -> REJECT Q2:hallucination
  Q-NUM    a number the source writes in Arabic digits is missing from the transcript, read either way
           (ja_numnorm.values_cover: 3本 = 三本, 10:30 = 10時半; extra numbers the recogniser finds in fixed
           words such as お腹一杯 or 二十歳 do not count against the take; review 2026-11-27)             -> REJECT
  Q-TERM   a Latin term of the source (a ja_terms key, longest first and case-insensitive after the exact
           pass, else a Latin word) heard neither as its Latin spelling (qc_v1.hear, direct matches only:
           the Chinese recogniser aliases do not apply) nor as one of its katakana readings (inside a katakana
           run of the transcript, or within normalised edit distance TERM_HEAR_MAX_DIST of a substring of one;
           a reading the source line itself already contains must occur more often in the transcript)      -> REJECT
           teacher-forced scores are recorded; Japanese has no soft line yet (the pilot G pack sets it), so a
           missed term is never softened; lowest score below TERM_LOGPROB_FLAG                            -> FLAG Q-TERM-LOW
           a Latin word without a ja_terms entry (heard only as its Latin spelling)                       -> FLAG Q-TERM-NOREADING
           Japanese alias and allow lists are empty; words enter them only after the user's ear
  Q8       SPK-01 < 0.70 on clips >= 1.2 s, or no SPK-01 (lock R3.S1, not relaxed for Japanese)             -> REJECT
  Q-LEAK   the transcript holds a character trigram of the master's prompt text (voice_profile.lock
           voice.clone_reference.master.text), or a simplified-only hanzi (in GB2312, not in Shift_JIS), more
           often than the source line itself; retryable                                                  -> REJECT
  Q-LID    clips >= 2 s whose language-ID top language is not ja (a coarse accent proxy)                  -> FLAG
  STYLE    pass 2 only, from style_meter_ja.py apply, handled as in qc_v1: hard limits or no measurable
           features reject; a coordinate outside [-1, 1] flags (the label is clamped)                     -> REJECT / FLAG
Every verdict lists its reasons; nothing is silently dropped. RETRYABLE_JA lists the reject prefixes a new take may
fix (make_jobs.py's list plus Q-LEAK).
Summary (report only): reasons and accepted counts; SPK-01 per reference with the pilot identity numbers; the two SPK
diagnostics (cosine to the Japanese d11 centre of accepted clips, cosine between the two seeds of a line); the Q-LID
distribution; asr_limit_candidates for Latin terms; the reading error rate by category, register and reference.
Known blind spot: a misread that Whisper's language model writes back correctly (3本 read さんほん, written 3本) is
invisible to the reading error rate; counter sound changes and pitch accent are judged by ear.

usage:
  python qc_ja.py asr     --items JSONL --out JSONL --asr-model DIR [--device cuda] [--force-scores --terms JSON]
  python qc_ja.py spk-emb --items JSONL --out JSONL --onnx FILE
  python qc_ja.py feats   --items JSONL --out JSONL [--jobs JSONL]
  python qc_ja.py judge   --jobs JSONL --receipts DIR --asr JSONL --spk JSON --feats JSONL --terms JSON --out DIR
                          [--spk-emb JSONL] [--meter JSONL] [--lock FILE]
items JSONL lines: {"job_id": ..., "path": ..., "text": ..., "lang": "ja"} (make_jobs.py items)
"""
import argparse
import collections
import functools
import hashlib
import json
import math
import re
import sys
import unicodedata
from pathlib import Path

HERE = Path(__file__).resolve().parent
VA = HERE.parents[1]                                  # research/voice-aesthetics
for _p in (VA / "tools", VA, HERE):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
import ja_numnorm  # noqa: E402
import ja_reading  # noqa: E402
import qc_v1  # noqa: E402
import ja_judge  # noqa: E402  (v1.3: the reading judge's flag codes)
from style_meter import BASELINE_REFS, quant  # noqa: E402

QC_VERSION = "1.3-ja"
HARD_MODE = "flag"                    # v1.3: the style meter's acoustic hard limits flag (the pilot's listener called all five
                                      # acoustic rejects wrong: A1, A2, G1, G6, G8); "reject" restores v1.2
TER_MAX = 0.15                        # JA-PLAN 4.1; one recogniser only, so the pilot recalibrates it
AR_RANGE = (3.5, 12.0)                # morae/s (JA-PLAN 4.1); the pilot calibrates it on accepted d11 clips
EDGE_MAX_S = qc_v1.EDGE_MAX_S         # unchanged (JA-PLAN 4.7)
SPK_MIN, SPK_MIN_SECONDS = qc_v1.SPK_MIN, qc_v1.SPK_MIN_SECONDS   # red line, never relaxed for Japanese (JA-PLAN 4.4)
SPK_PILOT = {"d11_median_min": 0.75, "share_ge_red_line_min": 0.90}  # JA-PLAN 4.4 / 5.5 GO item 3 (report only)
LID_MIN_SECONDS = 2.0
LID_TOP_K = 5
TERM_HEAR_MAX_DIST = 0.25             # normalised edit distance of a katakana reading (JA-PLAN 4.3)
TERM_SOUND_MIN_LEN = 4                # v1.3: shortest folded reading matched against the whole transcript's sound
TERM_MISSED_SOFT = -3.5               # v1.3, from the pilot: a missed term whose teacher-forced score is above this flags
                                      # (Q-TERM-SOFT). The listener's true miss (G3, PR read ピアノ) scored -4.78; the four
                                      # misses the listener passed scored -0.81 to -2.94 (Python twice, merge, PyTorch).
                                      # Same line as QC v1.2 for Chinese; n is small, so it stays provisional
TERM_LOGPROB_FLAG = -2.0              # flag only, provisional (Whisper's ja-mode scores of Latin spellings are uncalibrated)
TERM_ASR_ALIASES = {}                 # Japanese recogniser aliases: only after the user's ear (none yet)
TERM_ASR_ALLOWLIST = frozenset()      # whole terms, through the lock's change control only (none yet)
TERM_ASR_CANDIDATE = qc_v1.TERM_ASR_CANDIDATE
BACKCHANNEL_MAX_MORAE = 4
FILLERS = ("えーっと", "えーと", "えっと", "えー", "あのー", "あのう", "あの", "うーん", "まあ", "まぁ")   # JA-PLAN 4.2 plus spellings
# Whisper's known Japanese hallucinations on short or silent audio (JA-PLAN 4.2); matched after NFKC, lower case, no spaces
HALLUCINATIONS = ("ご視聴ありがとうございました", "ご清聴ありがとうございました", "最後までご視聴", "チャンネル登録", "高評価",
                  "字幕", "次回もお楽しみに", "thank you for watching", "thanks for watching", "♪", "(音楽)", "(拍手)", "(笑)")
# canonical katakana form of a backchannel -> class; うん (yes), ううん (no) and うーん (thinking) stay apart
BACKCHANNEL_VARIANTS = (("un", ("ウン",)), ("unun", ("ウンウン",)), ("uun", ("ウウン",)), ("hee", ("ヘエ", "ヘー", "ヘェ")),
                        ("sokka", ("ソッカ", "ソウカ", "ソーカ")), ("sousou", ("ソウソウ", "ソーソー", "ソウソー")),
                        ("naruhodo", ("ナルホド",)), ("tashikani", ("タシカニ",)), ("wakatta", ("ワカッタ",)))
BACKCHANNEL_CLASS = {form: cls for cls, forms in BACKCHANNEL_VARIANTS for form in forms}
RETRYABLE_JA = ("Q-TERM", "EDGE-01", "Q2:", "Q-NUM", "Q8:spk", "Q1:", "Q-LEAK")   # HARD:*, STYLE:*, Q8:no_spk are not
TERMS_SCHEMA = "galatea.voice-distill.ja-terms/1"
LOCK = VA / "voice_profile.lock"

PUNCT_BEFORE_FILLER = r"[\s、。，．,.？！?!…‥「」『』（）()\[\]・〜~：:；;]"
FILLER_RE = re.compile(r"(?:^|(?<=" + PUNCT_BEFORE_FILLER + r"))(?:" + "|".join(sorted(FILLERS, key=len, reverse=True)) + ")")
KATA_RUN = re.compile(r"[ァ-ヺー]+")
LETTERS_RE = re.compile(r"[A-Za-z]+")
SPELLED_RE = re.compile(r"(?<![A-Za-z0-9])[A-Za-z](?:[ .・][A-Za-z]){1,5}(?![A-Za-z0-9])")
CJK_IDEOGRAPH = re.compile(r"[㐀-䶿一-鿿]")
PUA = 0xE000                          # placeholders that hold lexical numerals while numbers are stripped
PUA_RE = re.compile("[%s-%s]" % (chr(PUA), chr(0xF8FF)))   # the Private Use Area: never in corpus text


def retryable_ja(reason):
    return reason.startswith(RETRYABLE_JA)


def read_jsonl(p):
    return qc_v1.read_jsonl(p)


def sha_file(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def sha_lf(p):
    return hashlib.sha256(Path(p).read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def master_prompt_text(lock=LOCK):
    """voice.clone_reference.master.text from voice_profile.lock (stdlib regex, as pack_sft.locked_master_sha256)."""
    text = Path(lock).read_text(encoding="utf-8")
    m = re.search(r'^\s*clone_reference:.*?^\s*master:.*?^\s*text:\s*"([^"]+)"', text, re.S | re.M)
    if not m:
        raise SystemExit(f"{lock}: voice.clone_reference.master.text not found")
    return m.group(1)


def check_ja(jobs):
    bad = sorted(jid for jid, j in jobs.items() if j.get("lang") != "ja")
    if bad:
        raise ValueError(f"{len(bad)} jobs are not lang ja (first: {bad[0]}); Chinese and English lines go to qc_v1.py")


def source_text(j):
    return qc_v1.TAG_RE.sub("", j["content"])


def job_morae(j, content):
    """The mora count written at assembly (`morae`), else ja_reading.morae of the normalised text."""
    n = j.get("morae")
    if isinstance(n, (int, float)) and not isinstance(n, bool) and n > 0:
        return int(n), "field"
    return ja_reading.morae(ja_numnorm.normalize(content))


# ---------------------------------------------------------------- ja_terms
def kata_reading(r):
    """Katakana reading with its silent separators removed: middle dots (・ ･), spaces (\\s covers U+3000) and a full
    stop between parts (ja_terms 'train.py' is written トレイン．ピーワイ), which is not read."""
    k = ja_reading.to_katakana(re.sub(r"[・･.．\s]", "", ja_numnorm.fold_width(r)))
    if not re.fullmatch(r"[ァ-ヺー]+", k):
        raise ValueError(f"reading {r!r} is not kana")
    return k


class Terms:
    """ja_terms.json "terms": Latin spellings as written in the corpus -> accepted katakana readings, primary first."""

    def __init__(self, table):
        self.entries = {}
        for key, e in table.items():
            try:
                prim = kata_reading(e["primary"])
                given = e.get("readings", [])
                given = [given] if isinstance(given, str) else list(given)
                rest = [x for r in given for x in re.split(r"[／/]", r) if x.strip()]
                reads = [prim] + [kata_reading(x) for x in rest]
            except (KeyError, TypeError, ValueError) as err:
                raise ValueError(f"ja_terms entry {key!r}: {err}") from err
            self.entries[key] = {"primary": prim, "readings": tuple(dict.fromkeys(reads))}
        order = sorted(self.entries, key=lambda k: (-len(k), k))
        bound = lambda k, fl=0: re.compile(r"(?<![A-Za-z0-9])" + re.escape(k) + r"(?![A-Za-z0-9])", fl)  # noqa: E731
        self._passes = ([(k, bound(k)) for k in order], [(k, bound(k, re.I)) for k in order])
        self._spelled = {k.lower(): k for k in order if re.fullmatch(r"[A-Z]{2,6}", k)}   # acronyms

    def spans(self, text):
        """[(start, end, term, covered)] in text order: ja_terms keys (exact, then case-insensitive, longest first),
        then keys spelled out letter by letter (G P U, as qc_v1.hear joins runs), then the remaining Latin words
        (lower case term, covered False)."""
        taken, out = [], []

        def free(s, e):
            return all(e <= a or s >= b for a, b in taken)
        for patterns in self._passes:
            for key, pat in patterns:
                for m in pat.finditer(text):
                    if free(m.start(), m.end()):
                        taken.append((m.start(), m.end()))
                        out.append((m.start(), m.end(), key, True))
        for m in SPELLED_RE.finditer(text):
            key = self._spelled.get(re.sub(r"[^a-z]", "", m.group(0).lower()))
            if key and free(m.start(), m.end()):
                taken.append((m.start(), m.end()))
                out.append((m.start(), m.end(), key, True))
        for m in ja_reading.LATIN_RE.finditer(text):
            w = m.group(0).rstrip("-'’")
            if w and free(m.start(), m.start() + len(w)):
                taken.append((m.start(), m.start() + len(w)))
                out.append((m.start(), m.start() + len(w), w.lower(), False))
        return sorted(out)

    def units(self, text):
        """Latin terms of a line for Q-TERM, first occurrence order: [(term, covered)]; English number words are
        numbers (as qc_v1), not terms."""
        seen = {}
        for _, _, key, covered in self.spans(text):
            if "".join(LETTERS_RE.findall(key)).lower() not in qc_v1.NUMBER_WORDS:
                seen.setdefault(key, covered)
        return list(seen.items())

    def substitute(self, text):
        """Covered terms -> primary reading; other Latin words lower case (Q2 compares readings, not spellings)."""
        out, pos = [], 0
        for s, e, key, covered in self.spans(text):
            out += [text[pos:s], self.entries[key]["primary"] if covered else text[s:e].lower()]
            pos = e
        out.append(text[pos:])
        return "".join(out)


def load_terms(path):
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if data.get("schema") != TERMS_SCHEMA or not isinstance(data.get("terms"), dict):
        raise SystemExit(f"{path}: not a {TERMS_SCHEMA} file")
    return Terms(data["terms"]), sha_file(path)


# ---------------------------------------------------------------- readings (Q2)
def remove_fillers(t):
    """Fillers where they open the text or follow punctuation (へえー and それであの keep theirs), repeated so a
    chain of fillers goes too."""
    while True:
        new = FILLER_RE.sub("", t)
        if new == t:
            return t
        t = new


# v1.3: spoken() reads every fixed kana counter out on both sides except an ambiguous 1日 (and 8日), which it leaves in
# digits for the teacher; only its two readings go back to digits, so 食べよっか and ひとりごと keep their kana
KANA_1DAY = {"ついたち": "1日", "いちにち": "1日"}


def strip_numerals(t, kana=None):
    """Numbers out of a normalised text for Q2, with ja_numnorm's own tables: kana readings of fixed counters become
    digits first (ついたち -> 1日; `kana`, default ja_numnorm.KANA_NUMBERS), 十分 before 後/前/... and 一時 before
    から/半/... are numbers; lexical 一 (一緒, 一番, 一応 ...), 十分 'enough' and 一時 'temporary' are held; then every
    Arabic or kanji numeral run goes."""
    held = []
    kana = ja_numnorm.KANA_NUMBERS if kana is None else kana

    def hold(m):
        held.append(m.group(0))
        return chr(PUA + len(held) - 1)
    for w in sorted(kana, key=len, reverse=True):
        t = t.replace(w, kana[w])
    t = ja_numnorm.JUUBUN_MINUTES.sub("10分", t)
    t = ja_numnorm.ICHIJI_CLOCK.sub("1時", t)
    t = re.sub("|".join(map(re.escape, sorted(ja_numnorm.LEXICAL, key=len, reverse=True))), hold, t)
    t = ja_numnorm.JUUBUN_ENOUGH.sub(hold, t)
    t = ja_numnorm.ICHIJI_LEXICAL.sub(hold, t)
    t = ja_numnorm.NUM_RUN.sub(lambda m: "" if re.search(r"[\d" + ja_numnorm.KNUM + r"]", m.group(0)) else m.group(0), t)
    return PUA_RE.sub(lambda m: held[ord(m.group(0)) - PUA], t)


def kanji_numerals_to_digits(t):
    """Kanji numeral runs to digits (三本 -> 3本, 二十三時 -> 23時, 千葉 -> 1000葉) with strip_numerals' holds (一緒, 十分
    'enough', 一時 'temporary' ...) and its 十分/一時 time readings. Q2 v1.3 runs it on both sides before
    ja_numnorm.spoken, so a transcript's 三本 is read out like the source's 3本 (さんぼん); identical spellings still
    read alike whatever it does to them (千葉 on both sides), only a kanji/kana spelling split of such a word differs."""
    held = []

    def hold(m):
        held.append(m.group(0))
        return chr(PUA + len(held) - 1)

    def digits(m):
        run = m.group(0)
        if not re.search("[" + ja_numnorm.KNUM + "]", run):
            return run
        v = ja_numnorm.run_value(run)
        return run if v is None else ja_numnorm._canon(v)
    t = ja_numnorm.JUUBUN_MINUTES.sub("10分", t)
    t = ja_numnorm.ICHIJI_CLOCK.sub("1時", t)
    t = re.sub("|".join(map(re.escape, sorted(ja_numnorm.LEXICAL, key=len, reverse=True))), hold, t)
    t = ja_numnorm.JUUBUN_ENOUGH.sub(hold, t)
    t = ja_numnorm.ICHIJI_LEXICAL.sub(hold, t)
    t = ja_numnorm.NUM_RUN.sub(digits, t)
    return PUA_RE.sub(lambda m: held[ord(m.group(0)) - PUA], t)


def letters(s):
    """NFKC; letters only (kana, ー, kanji, Latin in lower case): punctuation, symbols, spaces and digits go."""
    return "".join(c.lower() for c in unicodedata.normalize("NFKC", s) if unicodedata.category(c)[0] == "L")


# v1.3: katakana spellings an ASR varies on compare equal. Q2 (kana_fold_light): long-vowel marks and the small tsu go
# (エポック/エポク, ログー/ログ), small vowels and ヴ, ヂ, ヅ, ヲ become the usual kana; voicing stays, so さんぼん against
# さんほん still counts. Q-TERM's sound match (kana_fold) also folds voiced and semi-voiced kana to the plain ones, since
# the ASR writes a loanword it does not know with whatever kana or kanji sound near it (パイトーチ as 配当値 ハイトウチ).
_LIGHT = {**{c: None for c in "ーッ"}, **dict(zip("ァィゥェォヮヲヴヂヅ", "アイウエオワオブジズ"))}
_FOLD_LIGHT = str.maketrans(_LIGHT)
_VOICED, _PLAIN = "ガギグゲゴザジズゼゾダヂヅデドバビブベボパピプペポヴ", "カキクケコサシスセソタシステトハヒフヘホハヒフヘホフ"
assert len(_VOICED) == len(_PLAIN)                # ヂ, ヅ, ヴ as the light fold then the voicing fold: シ, ス, フ
_FOLD = str.maketrans({**_LIGHT, **dict(zip(_VOICED, _PLAIN))})


def kana_fold_light(s):
    return s.translate(_FOLD_LIGHT)


def kana_fold(s):
    return s.translate(_FOLD)


def numbers_as_kana():
    """True when the Japanese front end reads numbers out in kana (ja_numnorm v1): Q2 then compares numbers at the
    kana layer on both sides instead of stripping them (the pilot's kana-number variants were rejected because only
    digits were stripped)."""
    return str(getattr(ja_numnorm, "VERSION", "v0")) >= "v1"


def reading(text, terms, pron, version=None):
    """Katakana pronunciation characters of one side of Q2 (see the module docstring); the same steps on both sides.
    v1.3 with ja_numnorm v1: kanji numerals to digits, then the front end's spoken form (what the teacher is given:
    23時45分 -> にじゅうさんじよんじゅうごふん, 3本 -> さんぼん), so digits, kanji and kana numbers meet at the kana
    layer; the numbers spoken() leaves in digits (1日, 3箱, 3.11, 1:10) are stripped as in v1.2, with both readings
    of 1日 (KANA_1DAY), and Q-NUM checks their values. kana_fold_light on the result."""
    v13 = (version or QC_VERSION) >= "1.3" and numbers_as_kana()
    t = ja_numnorm.spoken(kanji_numerals_to_digits(text)) if v13 else ja_numnorm.normalize(text)
    t = remove_fillers(strip_numerals(terms.substitute(t), KANA_1DAY if v13 else None))
    if not t.strip():
        return []
    k = letters(ja_reading.to_katakana(pron(t)))
    return list(kana_fold_light(k) if (version or QC_VERSION) >= "1.3" else k)


def filler_only(text):
    t = remove_fillers(ja_numnorm.fold_width(text))
    return not any(unicodedata.category(c)[0] in "LN" for c in t)


def line_kind(j, content):
    if j.get("subcat") == "think_opener" and filler_only(content):
        return "filler_only"
    if j.get("subcat") == "backchannel" and job_morae(j, content)[0] <= BACKCHANNEL_MAX_MORAE:
        return "backchannel"
    return "normal"


def backchannel_form(s, pron):
    t = letters(ja_numnorm.fold_width(s))
    if ja_reading.KANJI_RE.search(t):                 # 確かに, 分かった: through the analyzer
        t = letters(pron(t))
    t = re.sub("ー+", "ー", ja_reading.to_katakana(t))
    while len(t) > 2 and t[-1] in "ーッ":              # うんっ, へえー, そっかー; ヘー keeps its ー
        t = t[:-1]
    return t


def backchannel_ok(source, transcript, pron):
    s, t = backchannel_form(source, pron), backchannel_form(transcript, pron)
    cls = BACKCHANNEL_CLASS.get(s)
    return BACKCHANNEL_CLASS.get(t) == cls if cls else bool(s) and s == t


def squash(s):
    return re.sub(r"\s+", "", unicodedata.normalize("NFKC", s).lower())


def hallucinations(transcript, source):
    t, s = squash(transcript), squash(source)
    return [h for h in HALLUCINATIONS if squash(h) in t and squash(h) not in s]


# ---------------------------------------------------------------- Q-TERM-ja
def kata_runs(s):
    return KATA_RUN.findall(ja_numnorm.fold_width(s).translate(ja_reading.LONG_VOWEL_VARIANTS))


def substring_distance(pattern, text):
    """Fewest edits that turn `pattern` into some substring of `text` (free start and end in text)."""
    prev = [0] * (len(text) + 1)
    for i, x in enumerate(pattern, 1):
        cur = [i]
        for j, y in enumerate(text, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y)))
        prev = cur
    return min(prev)


def hear_ja(term, terms, transcript, source, pron=None):
    """How a transcript heard one Latin term of the source line: "direct" (its Latin letters, qc_v1.hear's direct
    match: letter runs, 2-6 joined runs, spelling variants), "reading" (a ja_terms katakana reading), "sound" (v1.3,
    with pron: the reading, kana_folded, within TERM_HEAR_MAX_DIST of a stretch of the whole transcript's folded
    pronunciation, so an ASR that wrote the loanword in kanji or another katakana spelling still counts: PyTorch heard
    as 配当値 ハイトウチ, Jupyter as チューピター; readings shorter than TERM_SOUND_MIN_LEN after folding never match
    this way), "alias" (TERM_ASR_ALIASES, counted against the source as in qc_v1), else None."""
    lt = "".join(LETTERS_RE.findall(term)).lower()
    if len(lt) >= 2 and qc_v1.hear(lt, transcript) == "direct":
        return "direct"
    e = terms.entries.get(term)
    if e:
        runs_t, runs_s = kata_runs(transcript), kata_runs(source)
        for r in e["readings"]:
            in_src = sum(x.count(r) for x in runs_s)
            if in_src:                                # the line already says it in katakana: only extra copies count
                if sum(x.count(r) for x in runs_t) > in_src:
                    return "reading"
            elif any(r in x or substring_distance(r, x) <= TERM_HEAR_MAX_DIST * len(r) for x in runs_t):
                return "reading"
        if pron is not None:
            heard = kana_fold(letters(ja_reading.to_katakana(pron(transcript))))
            said = kana_fold(letters(ja_reading.to_katakana(pron(source))))
            for r in e["readings"]:
                fr = kana_fold(r)
                if len(fr) < TERM_SOUND_MIN_LEN or said.count(fr):
                    continue                          # too short, or the line's own kana already holds it
                if substring_distance(fr, heard) <= TERM_HEAR_MAX_DIST * len(fr):
                    return "sound"
    for a in TERM_ASR_ALIASES.get(term, ()):
        if transcript.count(a) > source.count(a):
            return "alias"
    return None


# ---------------------------------------------------------------- Q-LEAK
def trigrams(s):
    return {s[i:i + 3] for i in range(len(s) - 2)}


def simplified_only(ch):
    """A hanzi Japanese does not write: encodable in GB2312 but not in Shift_JIS (们, 这, 说; not 写 or 来)."""
    if not CJK_IDEOGRAPH.match(ch):
        return False
    try:
        ch.encode("gb2312")
    except UnicodeEncodeError:
        return False
    try:
        ch.encode("shift_jis")
    except UnicodeEncodeError:
        return True
    return False


def leak_check(transcript, source, master_grams):
    t, s = letters(transcript), letters(source)
    return {"trigrams": sorted(g for g in master_grams if t.count(g) > s.count(g)),
            "hanzi": sorted({c for c in t if simplified_only(c) and t.count(c) > s.count(c)})}


# ---------------------------------------------------------------- judge
def r3(x):
    return round(x, 3) if x is not None else None


def dist(xs, lim=None):
    xs = [x for x in xs if x is not None]
    d = {"n": len(xs), "median": r3(quant(xs, .5)), "p10": r3(quant(xs, .1)), "p90": r3(quant(xs, .9)),
         "min": r3(min(xs)) if xs else None, "max": r3(max(xs)) if xs else None}
    if lim is not None:
        d["over_max"] = sum(1 for x in xs if x > lim)
    return d


def _cos(a, b):
    na, nb = math.sqrt(sum(x * x for x in a)), math.sqrt(sum(x * x for x in b))
    return sum(x * y for x, y in zip(a, b)) / (na * nb) if na > 0 and nb > 0 else None


def spk_diagnostics(jobs, rows, receipts, spk):
    """JA-PLAN 4.4, report only: SPK-01 to the master per reference with the pilot identity numbers; with embeddings,
    the cosine of accepted clips to the Japanese d11 centre (leave-one-out for its members) and the cosine between
    the two seeds of a line. A shift with consistent seeds points to the language, a wider spread to another voice."""
    accepted = {r["job_id"] for r in rows if r["accept"]}
    ref = {jid: j.get("teacher_ref") for jid, j in jobs.items()}
    gen = {jid for jid in jobs if (receipts.get(jid) or {}).get("status") == "GENERATED"}
    by_ref = collections.defaultdict(list)
    for jid in gen:
        s = spk.get(jid)
        if s is not None and s["seconds"] >= SPK_MIN_SECONDS:
            by_ref[ref[jid]].append(s["cos"])
    out = {"spk01_to_master": {k: {**dist(v), "share_ge_red_line": r3(sum(c >= SPK_MIN for c in v) / len(v))}
                               for k, v in sorted(by_ref.items(), key=lambda kv: str(kv[0]))}}
    d11 = [c for k in BASELINE_REFS for c in by_ref.get(k, [])]
    med, share = quant(d11, .5), (sum(c >= SPK_MIN for c in d11) / len(d11) if d11 else None)
    out["pilot_identity"] = {"rule": f"JA-PLAN 5.5 GO 3: d11 median >= {SPK_PILOT['d11_median_min']} and >= "
                                     f"{SPK_PILOT['share_ge_red_line_min']:.0%} of clips >= {SPK_MIN_SECONDS} s at or above "
                                     f"{SPK_MIN}; median below {SPK_PILOT['d11_median_min']} = NO-GO candidate for the user",
                             "d11_median": r3(med), "d11_share_ge_red_line": r3(share),
                             "go_item_met": (med >= SPK_PILOT["d11_median_min"] and share >= SPK_PILOT["share_ge_red_line_min"])
                             if d11 else None,
                             "no_go_candidate": (med < SPK_PILOT["d11_median_min"]) if d11 else None}
    emb = {jid: s["emb"] for jid, s in spk.items() if jid in jobs and s.get("emb")}
    if not emb:
        out["embeddings"] = "not supplied (qc_ja.py spk-emb); the two diagnostics are not computed"
        return out
    members = [jid for jid in sorted(emb) if jid in accepted and ref[jid] in BASELINE_REFS]
    if len(members) >= 2:
        total = [sum(xs) for xs in zip(*(emb[j] for j in members))]
        cos = collections.defaultdict(list)
        for jid in sorted(emb):
            if jid in accepted:
                c = [t - x for t, x in zip(total, emb[jid])] if jid in members else total
                cos[ref[jid]].append(_cos(emb[jid], c))
        out["cos_to_ja_d11_centre"] = {"centre_clips": len(members), "note": "members leave themselves out",
                                       **{str(k): dist(v) for k, v in sorted(cos.items(), key=lambda kv: str(kv[0]))}}
    else:
        out["cos_to_ja_d11_centre"] = {"centre_clips": len(members), "note": "fewer than 2 accepted d11 clips"}
    seeds = collections.defaultdict(dict)
    for jid in sorted(emb, key=lambda k: (int(jobs[k].get("seed") or 0), k)):
        if jid in gen:
            seeds[(jobs[jid].get("row_id") or jid, ref[jid])].setdefault(jobs[jid].get("seed"), jid)
    pair = collections.defaultdict(list)
    for (_, rf), takes in seeds.items():
        if len(takes) >= 2:
            a, b = list(takes.values())[:2]
            pair[rf].append(_cos(emb[a], emb[b]))
    out["seed_pair_cos"] = {str(k): dist(v) for k, v in sorted(pair.items(), key=lambda kv: str(kv[0]))}
    return out


def lid_summary(jobs, lid, spk, feats):
    tops, ge = collections.Counter(), []
    for jid in jobs:
        L = lid.get(jid) or {}
        if not L.get("top"):
            continue
        tops[L["top"][0][0]] += 1
        secs = L.get("seconds") or (spk.get(jid) or {}).get("seconds") or (feats.get(jid) or {}).get("seconds")
        if secs is not None and secs >= LID_MIN_SECONDS:
            ge.append(L["top"])
    pja = [next((p for lang, p in top if lang == "ja"), 0.0) for top in ge]
    return {"clips_with_lid": sum(tops.values()), "clips_without_lid": len(jobs) - sum(tops.values()),
            "top_language_all": dict(tops.most_common()), f"clips_ge_{LID_MIN_SECONDS:g}s": len(ge),
            "top_language_ge_min_seconds": dict(collections.Counter(t[0][0] for t in ge).most_common()),
            "flagged": sum(1 for t in ge if t[0][0] != "ja"), "p_ja_ge_min_seconds": dist(pja)}


def ter_distribution(rows, jobs):
    groups = {"by_category": collections.defaultdict(list), "by_register": collections.defaultdict(list),
              "by_reference": collections.defaultdict(list)}
    keys = {"by_category": "category", "by_register": "register", "by_reference": "teacher_ref"}
    allv = []
    for r in rows:
        if "ter" in r:
            allv.append(r["ter"])
            for g, k in keys.items():
                groups[g][str(jobs[r["job_id"]].get(k))].append(r["ter"])
    return {"all": dist(allv, TER_MAX), **{g: {k: dist(v, TER_MAX) for k, v in sorted(d.items())} for g, d in groups.items()}}


def judge(jobs, receipts, asr, spk, feats, terms, pron, master_text, meter=None, scores=None, lid=None, score_errors=0,
          reading_judge=None, reading_judge_mode="flag"):
    """Pure function (pron injected) so it can be unit-tested; returns (rows, summary, terms_table).
    asr: {job_id: Whisper ja transcript}; lid: {job_id: {"top": [[lang, p], ...], "seconds": s}};
    scores: {job_id: {term: logprob}}; spk: {job_id: {"cos", "seconds"[, "emb"]}}; terms: Terms or the ja_terms
    "terms" mapping; pron: text -> katakana pronunciation (tools/ja_reading.pron on real data);
    master_text: the master's prompt text; meter: {job_id: style_meter_ja apply row} on pass 2;
    reading_judge: {job_id: ja_judge answer} (Chinese cross-talk, skipped words, misreadings): flags JA-XTALK:<word>,
    JA-OMIT:<word>, JA-MISREAD:<word> (reading_judge_mode "gate" makes them rejects; flag is the default while the judge
    is uncalibrated, user 2026-11-27 relayed: the audio judge only flags)."""
    if reading_judge_mode not in ("flag", "gate"):
        raise ValueError(f"reading_judge_mode {reading_judge_mode!r}")
    check_ja(jobs)
    terms = terms if isinstance(terms, Terms) else Terms(terms)
    pron = functools.lru_cache(maxsize=None)(pron)
    scores, lid = scores or {}, lid or {}
    master_grams = trigrams(letters(master_text or ""))
    if not master_grams:
        raise ValueError("Q-LEAK needs the master's prompt text")
    info = {}
    for jid, j in jobs.items():
        content = source_text(j)
        norm = ja_numnorm.normalize(content)
        info[jid] = {"content": content, "norm": norm, "kind": line_kind(j, content), "units": terms.units(norm)}
    stats = collections.defaultdict(lambda: {"texts": set(), "clips": 0, "missed": 0, "reading": 0, "alias": 0,
                                             "lp_missed": [], "lp_heard": []})
    modes_by_job = {}
    for jid, j in jobs.items():          # pass over the run first: how the transcript heard each Latin term
        rec, tr, inf = receipts.get(jid), asr.get(jid), info[jid]
        if (rec is None or rec.get("status") != "GENERATED" or tr is None or not inf["units"]
                or inf["kind"] != "normal" or hallucinations(tr, inf["content"])):
            continue
        q1_clean = not rec.get("cap_hit") and not rec.get("clipped_samples")
        trn = ja_numnorm.fold_width(tr)
        modes = {key: hear_ja(key, terms, trn, inf["norm"], pron if QC_VERSION >= "1.3" else None) for key, _ in inf["units"]}
        modes_by_job[jid] = modes
        if q1_clean:
            for key, mode in modes.items():
                st = stats[key]
                st["texts"].add(inf["content"])
                st["clips"] += 1
                st["missed"] += mode is None
                st["reading"] += mode in ("reading", "sound")
                st["alias"] += mode == "alias"
                if key in scores.get(jid, {}):
                    st["lp_heard" if mode else "lp_missed"].append(scores[jid][key])
    candidates = sorted(k for k, st in stats.items() if len(st["texts"]) >= TERM_ASR_CANDIDATE["min_texts"]
                        and st["missed"] / st["clips"] >= TERM_ASR_CANDIDATE["miss_rate"])
    rows, reasons, kinds, bc = [], collections.Counter(), collections.Counter(), collections.Counter()
    for jid, j in jobs.items():
        rec, r = receipts.get(jid), {"job_id": jid, "reject": [], "flag": []}
        f, inf = feats.get(jid) or {}, info[jid]
        kinds[inf["kind"]] += 1
        if rec is None:
            r["reject"].append("Q1:no_receipt")
        elif rec.get("status") != "GENERATED":
            r["reject"].append("Q1:" + str(rec.get("status")))
        else:
            if rec.get("cap_hit"):
                r["reject"].append("Q1:cap_hit")
            if rec.get("clipped_samples", 0) > 0:
                r["reject"].append("Q1:clipped")
            if f.get("ar_syl_s") is not None and not (AR_RANGE[0] <= f["ar_syl_s"] <= AR_RANGE[1]):
                r["reject"].append("Q1:rate")
            for edge, lim in EDGE_MAX_S.items():
                v = f.get(f"{edge}_silence_s")
                if v is not None and v > lim:
                    r["reject"].append(f"EDGE-01:{edge}")
            tr = asr.get(jid)
            if inf["kind"] == "filler_only":
                r["text_checks"] = "skipped: think_opener made only of fillers (Q1, EDGE-01, SPK only)"
            else:
                hall = hallucinations(tr, inf["content"]) if tr is not None else []
                if tr is None:
                    r["reject"].append("Q2:no_transcript")
                elif hall:                                   # treated as no transcript
                    r["reject"].append("Q2:hallucination")
                    r["hallucination"] = hall
                else:
                    if inf["kind"] == "backchannel":
                        r["q2_mode"] = "backchannel"
                        ok = backchannel_ok(inf["content"], tr, pron)
                        bc["judged"] += 1
                        bc["rejected"] += not ok
                        if not ok:
                            r["reject"].append("Q2:backchannel")
                    else:
                        src_k, tr_k = reading(inf["content"], terms, pron), reading(tr, terms, pron)
                        if not src_k:
                            r["flag"].append("Q2:no_reading")
                        else:
                            ter = qc_v1.edit_distance(src_k, tr_k) / len(src_k)
                            r["ter"] = round(ter, 3)
                            if ter > TER_MAX:
                                r["reject"].append("Q2:ter")
                                r["reading"] = {"source": "".join(src_k), "asr": "".join(tr_k)}
                    num_ok, num_missing = ja_numnorm.values_cover(inf["content"], tr)
                    if not num_ok:
                        r["reject"].append("Q-NUM")
                        r["numbers"] = {"source": ja_numnorm.numeral_values(inf["content"], digits_only=True),
                                        "asr": ja_numnorm.numeral_values(tr), "missing": num_missing}
                    modes = modes_by_job.get(jid, {})
                    missed = [k for k, m in modes.items() if m is None]
                    if missed:
                        r["terms_missed"] = missed
                        sc_job = scores.get(jid, {})
                        rest = [k for k in missed if k not in TERM_ASR_ALLOWLIST]
                        soft = [k for k in rest if TERM_MISSED_SOFT is not None and sc_job.get(k) is not None
                                and sc_job[k] > TERM_MISSED_SOFT]
                        if len(soft) < len(rest):
                            r["reject"].append("Q-TERM")
                        if soft:
                            r["flag"].append("Q-TERM-SOFT")
                            r["terms_soft"] = soft
                        if len(rest) < len(missed):
                            r["flag"].append("Q-TERM-ASR")
                    for mode, field, flag in (("reading", "terms_reading", None), ("sound", "terms_sound", "Q-TERM-SOUND"),
                                              ("alias", "terms_alias", "Q-TERM-ALIAS")):
                        ks = [k for k, m in modes.items() if m == mode]
                        if ks:                               # audit trail: heard in katakana, or only through an alias
                            r[field] = ks
                            if flag:
                                r["flag"].append(flag)
                    noread = [k for k, covered in inf["units"] if not covered]
                    if noread:
                        r["flag"].append("Q-TERM-NOREADING")
                        r["terms_noreading"] = noread
                    sc = scores.get(jid)
                    if sc:
                        w_min = min(sc, key=sc.get)
                        r["term_min_logprob"] = {"term": w_min, "logprob": sc[w_min]}
                        if TERM_LOGPROB_FLAG is not None and sc[w_min] < TERM_LOGPROB_FLAG:
                            r["flag"].append("Q-TERM-LOW")
                    if reading_judge is not None:
                        ans = reading_judge.get(jid)
                        if ans is None:
                            r["flag"].append("JA-JUDGE:no_result")
                        else:
                            codes = ja_judge.flags(ans)
                            (r["reject"] if reading_judge_mode == "gate" else r["flag"]).extend(codes)
                            if codes:
                                r["reading_judge"] = {k: ans.get(k) for k in ja_judge.LISTS}
                    leak = leak_check(tr, inf["content"], master_grams)
                    if leak["trigrams"]:
                        r["reject"].append("Q-LEAK:trigram")
                    if leak["hanzi"]:
                        r["reject"].append("Q-LEAK:hanzi")
                    if leak["trigrams"] or leak["hanzi"]:
                        r["leak"] = leak
                L = lid.get(jid) or {}
                if L.get("top"):
                    secs = L.get("seconds") or (spk.get(jid) or {}).get("seconds") or f.get("seconds")
                    r["lid_top"] = L["top"][0]
                    if secs is not None and secs >= LID_MIN_SECONDS and L["top"][0][0] != "ja":
                        r["flag"].append("Q-LID")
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
                    (r["flag"] if HARD_MODE == "flag" else r["reject"]).extend(m.get("hard", []))
                    r["flag"].extend(f"STYLE:range:{ax}" for ax in m.get("out_of_range", []))   # label clamped (v1.2)
                    r["flag"].extend(m.get("flags", []))
                    r["coords"] = m["coords"]
        r["accept"] = not r["reject"]
        for x in r["reject"] + r["flag"]:
            reasons[x] += 1
        rows.append(r)

    def med(xs):
        return r3(quant(xs, .5))
    table = {k: {"texts": len(st["texts"]), "clips": st["clips"], "missed": st["missed"], "heard_as_reading": st["reading"],
                 "alias_hits": st["alias"], "miss_rate": round(st["missed"] / st["clips"], 3),
                 "has_reading": k in terms.entries, "allowlisted": k in TERM_ASR_ALLOWLIST,
                 "forced_logprob_median_missed": med(st["lp_missed"]), "forced_logprob_median_heard": med(st["lp_heard"])}
             for k, st in sorted(stats.items())}
    acc = [r for r in rows if r["accept"]]
    summary = {"qc_version": QC_VERSION, "status": "provisional until the Japanese pilot calibrates it (JA-PLAN 4.1)",
               "items": len(rows), "accepted": len(acc), "reasons": dict(reasons),
               "accepted_by_reference": dict(collections.Counter(str(jobs[r["job_id"]].get("teacher_ref")) for r in acc)),
               "accepted_by_category": dict(collections.Counter(str(jobs[r["job_id"]].get("category")) for r in acc)),
               "pass": "2 (with style meter v1-ja)" if meter is not None else "1 (no acoustic limits)",
               "line_kinds": dict(kinds), "backchannel_variant_check": dict(bc),
               "reading_error_rate": ter_distribution(rows, jobs), "spk": spk_diagnostics(jobs, rows, receipts, spk),
               "lid": lid_summary(jobs, lid, spk, feats), "asr_limit_candidates": {k: table[k] for k in candidates},
               "term_score_errors": score_errors, "clips_with_term_scores": len(scores)}
    return rows, summary, table


# ---------------------------------------------------------------- asr (pure helpers, then the model run)
def lid_top(lang_logits, k=LID_TOP_K):
    """Softmax over the language tokens only (as Whisper's own language detection); the k most probable languages
    as [[code, p], ...], highest first."""
    if not lang_logits:
        return []
    m = max(lang_logits.values())
    ex = {c: math.exp(v - m) for c, v in lang_logits.items()}
    z = sum(ex.values())
    return [[c, round(v / z, 4)] for c, v in sorted(ex.items(), key=lambda kv: (-kv[1], kv[0]))[:k]]


def substitute_spans(text, spans, terms):
    """The text with every covered term written as its primary reading, and the spans of all terms in that text."""
    out, new, pos, n = [], [], 0, 0
    for s, e, key, covered in spans:
        rep = terms.entries[key]["primary"] if covered else text[s:e]
        out += [text[pos:s], rep]
        n += s - pos
        new.append((n, n + len(rep), key, covered))
        n += len(rep)
        pos = e
    out.append(text[pos:])
    return "".join(out), new


def span_scores(tok_lp, offsets, spans):
    """Mean token log-probability over the tokens overlapping each span; the lowest when a term occurs twice."""
    out = {}
    for s, e, key, _ in spans:
        ks = [k for k, (a, b) in enumerate(offsets) if a < e and b > s]
        if ks:
            v = sum(tok_lp[k] for k in ks) / len(ks)
            out[key] = min(out[key], v) if key in out else v
    return {k: round(v, 4) for k, v in out.items()}


def forced_term_scores(text, terms, score):
    """Scores of the Latin terms of a normalised source: one teacher-forced pass with the Latin spellings, one with
    the covered terms written as their katakana primary reading; per term the higher (a word without a reading has
    the Latin pass only). score(t) -> (token log-probabilities, token character offsets in t).
    Returns (scores, detail per form)."""
    keep = {k for k, _ in terms.units(text)}
    spans = [s for s in terms.spans(text) if s[2] in keep]
    if not spans:
        return {}, {}
    forms = {"latin": (text, spans)}
    if any(s[3] for s in spans):
        kt, ksp = substitute_spans(text, spans, terms)
        forms["katakana"] = (kt, [s for s in ksp if s[3]])
    detail = collections.defaultdict(dict)
    for form, (t, sp) in forms.items():
        lead = " " if t[:1].isascii() and t[:1].isalpha() else ""   # as qc_v1: Whisper writes " Word" at a line start
        tok_lp, offs = score(lead + t)
        for key, v in span_scores(tok_lp, offs, [(s + len(lead), e + len(lead), k, c) for s, e, k, c in sp]).items():
            detail[key][form] = v
    return {k: max(d.values()) for k, d in detail.items()}, dict(detail)


def term_scores_ja(proc, model, feats, text, terms):
    """forced_term_scores with Whisper under the prefix <|startoftranscript|><|ja|><|transcribe|><|notimestamps|>."""
    import torch
    tok = proc.tokenizer
    prefix = tok.convert_tokens_to_ids(["<|startoftranscript|>", "<|ja|>", "<|transcribe|>", "<|notimestamps|>"])

    def score(t):
        enc = tok(t, add_special_tokens=False, return_offsets_mapping=True)
        ids, offs = enc["input_ids"], enc["offset_mapping"]
        dec = torch.tensor([prefix + ids], device=feats.device)
        with torch.no_grad():
            logits = model(input_features=feats, decoder_input_ids=dec).logits[0].float()
        lp = torch.log_softmax(logits, -1)
        return [float(lp[len(prefix) + k - 1, ids[k]]) for k in range(len(ids))], offs
    return forced_term_scores(text, terms, score)


def language_token_ids(proc, model):
    lang_to_id = getattr(model.generation_config, "lang_to_id", None)
    if lang_to_id:
        return {t.strip("<|>"): int(i) for t, i in lang_to_id.items()}
    from transformers.models.whisper.tokenization_whisper import LANGUAGES
    ids = proc.tokenizer.convert_tokens_to_ids([f"<|{c}|>" for c in LANGUAGES])
    return {c: i for c, i in zip(LANGUAGES, ids) if i is not None and i != proc.tokenizer.unk_token_id}


def check_items(items):
    bad = [it["job_id"] for it in items if it.get("lang") != "ja"]
    if bad:
        raise SystemExit(f"{len(bad)} items are not lang ja (first: {bad[0]}); use qc_v1.py for them")


def cmd_asr(a):
    import librosa
    import torch
    from transformers import WhisperForConditionalGeneration, WhisperProcessor
    if a.force_scores and not a.terms:
        raise SystemExit("--force-scores needs --terms (ja_terms.json) for the katakana readings")
    terms, terms_sha = load_terms(a.terms) if a.terms else (None, None)
    items = read_jsonl(a.items)
    check_items(items)
    out = Path(a.out)
    done = {r["job_id"] for r in read_jsonl(out)} if out.exists() else set()
    dev = "cuda" if (a.device == "cuda" and torch.cuda.is_available()) else "cpu"
    proc = WhisperProcessor.from_pretrained(a.asr_model, local_files_only=True)
    if a.force_scores and not getattr(proc.tokenizer, "is_fast", False):
        raise SystemExit("--force-scores needs the fast Whisper tokenizer (tokenizer.json) for word offsets")
    model = WhisperForConditionalGeneration.from_pretrained(a.asr_model, local_files_only=True,
                                                            torch_dtype=torch.float16 if dev == "cuda" else torch.float32).to(dev).eval()
    lang_ids = language_token_ids(proc, model)
    if "ja" not in lang_ids:
        raise SystemExit("this Whisper checkpoint has no <|ja|> token")
    sot = proc.tokenizer.convert_tokens_to_ids("<|startoftranscript|>")
    with open(out, "a", encoding="utf-8") as f:
        for it in items:
            if it["job_id"] in done:
                continue
            y, _ = librosa.load(str(it["path"]), sr=16000, mono=True)
            feats = proc(y, sampling_rate=16000, return_tensors="pt").input_features.to(dev, model.dtype)
            with torch.no_grad():
                ids = model.generate(feats, language="ja", task="transcribe")
                first = model(input_features=feats, decoder_input_ids=torch.tensor([[sot]], device=dev)).logits[0, -1].float()
            r = {"job_id": it["job_id"], "engine": "whisper", "language": "ja",
                 "transcript": proc.batch_decode(ids, skip_special_tokens=True)[0].strip(),
                 "seconds": round(len(y) / 16000, 3), "lid": lid_top({c: float(first[i]) for c, i in lang_ids.items()})}
            if a.force_scores:
                src = ja_numnorm.normalize(qc_v1.TAG_RE.sub("", it["text"]))
                if terms.units(src):
                    try:
                        r["term_scores"], r["term_scores_detail"] = term_scores_ja(proc, model, feats, src, terms)
                        r["terms_sha256"] = terms_sha
                    except Exception as e:  # recorded; the judge then has no score for this clip
                        r["term_scores_error"] = f"{type(e).__name__}: {e}"[:200]
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
            f.flush()


def cmd_spk_emb(a):
    """Embeddings as tools/spk01.py computes them (METRICS 2.3: campplus.onnx at the pinned sha256, 16 kHz, 80-dim
    Kaldi fbank, mean-normalised, L2-normalised); one JSONL row per item, resumable."""
    import numpy as np
    import onnxruntime as ort
    import soundfile as sf
    import torch
    import torchaudio
    from spk01 import PIN
    if sha_file(a.onnx) != PIN:
        raise SystemExit("campplus.onnx hash differs from the METRICS pin")
    so = ort.SessionOptions()
    so.intra_op_num_threads = 4
    sess = ort.InferenceSession(a.onnx, so, providers=["CPUExecutionProvider"])

    def embed(path):
        w, sr = sf.read(path, dtype="float32")
        w = w.mean(axis=1) if w.ndim == 2 else w
        x = torch.tensor(w).reshape(1, -1)
        if sr != 16000:
            x = torchaudio.functional.resample(x, sr, 16000)
        fb = torchaudio.compliance.kaldi.fbank(x, num_mel_bins=80, dither=0, sample_frequency=16000)
        fb -= fb.mean(dim=0, keepdim=True)
        e = sess.run(None, {sess.get_inputs()[0].name: fb[None].numpy()})[0].reshape(-1)
        return e / max(1e-12, float(np.linalg.norm(e))), len(w) / sr
    items = read_jsonl(a.items)
    check_items(items)
    out = Path(a.out)
    done = {r["job_id"] for r in read_jsonl(out)} if out.exists() else set()
    with open(out, "a", encoding="utf-8") as f:
        for it in items:
            if it["job_id"] in done:
                continue
            e, dur = embed(it["path"])
            f.write(json.dumps({"job_id": it["job_id"], "seconds": round(dur, 2), "emb": [round(float(v), 6) for v in e]}) + "\n")
            f.flush()


def cmd_feats(a):
    from tier_measure import feats
    jobs = {j["job_id"]: j for j in read_jsonl(a.jobs)} if a.jobs else {}
    items = read_jsonl(a.items)
    check_items(items)
    out = Path(a.out)
    done = {r["job_id"] for r in read_jsonl(out)} if out.exists() else set()
    with open(out, "a", encoding="utf-8") as f:
        for it in items:
            if it["job_id"] in done:
                continue
            j = {**jobs.get(it["job_id"], {}), **{k: v for k, v in it.items() if k == "morae"}}
            n, how = job_morae(j, qc_v1.TAG_RE.sub("", it["text"]))
            try:
                fe = {k: (float(v) if v is not None else None) for k, v in feats(it["path"], n).items()}
            except Exception as e:  # recorded; Q1:rate cannot be judged and the meter reports NO_FEATURES
                fe = {"error": f"{type(e).__name__}: {e}"[:200]}
            f.write(json.dumps({"job_id": it["job_id"], "morae_est": n, "morae_source": how, "rate_unit": "morae/s", **fe}) + "\n")


def cmd_judge(a):
    jobs = {j["job_id"]: j for j in read_jsonl(a.jobs)}
    try:
        check_ja(jobs)
    except ValueError as e:
        raise SystemExit(str(e))
    info = ja_reading.analyzer_info()
    if info is None:
        raise SystemExit("judge needs fugashi + unidic-lite for the readings (tools/ja_reading.pron); their download "
                         "waits for the user's approval and pinned versions (JA-PLAN 6.3 question 7)")
    receipts = {}
    for p in Path(a.receipts).glob("worker-*.jsonl"):
        for r in read_jsonl(p):
            receipts[r["job_id"]] = r
    asr, lid, scores, score_errors, terms_shas = {}, {}, {}, 0, collections.Counter()
    for r in read_jsonl(a.asr):
        if r.get("language") != "ja":
            raise SystemExit(f"{a.asr}: {r['job_id']} was not transcribed in Japanese mode (qc_ja.py asr)")
        asr[r["job_id"]] = r["transcript"]
        lid[r["job_id"]] = {"top": r.get("lid"), "seconds": r.get("seconds")}
        if r.get("term_scores"):
            scores[r["job_id"]] = r["term_scores"]
            terms_shas[r.get("terms_sha256")] += 1
        score_errors += 1 if r.get("term_scores_error") else 0
    spk_items = json.loads(Path(a.spk).read_text(encoding="utf-8"))["items"]
    spk = {Path(k).stem: dict(v) for k, v in spk_items.items()}
    if a.spk_emb:
        for r in read_jsonl(a.spk_emb):
            if r["job_id"] in spk:
                spk[r["job_id"]]["emb"] = r["emb"]
    feats = {r["job_id"]: r for r in read_jsonl(a.feats)}
    terms, terms_sha = load_terms(a.terms)
    master = master_prompt_text(a.lock)
    meter = {r["job_id"]: r for r in read_jsonl(a.meter)} if a.meter else None
    rj = None
    if a.reading_judge:
        rj = {r["job_id"]: r["answer"] for r in read_jsonl(a.reading_judge)
              if r.get("status") in ("OK", "CACHED") and isinstance(r.get("answer"), dict)}
    rows, summary, table = judge(jobs, receipts, asr, spk, feats, terms, ja_reading.pron, master, meter, scores, lid, score_errors,
                                 reading_judge=rj, reading_judge_mode=a.reading_judge_mode)
    summary["inputs"] = {"script_sha256_lf": sha_lf(__file__), "qc_v1_sha256_lf": sha_lf(qc_v1.__file__),
                         "ja_numnorm_sha256_lf": sha_lf(ja_numnorm.__file__), "ja_reading_sha256_lf": sha_lf(ja_reading.__file__),
                         "analyzer": info, "terms_sha256": terms_sha, "lock_sha256": sha_file(a.lock),
                         "master_text_sha256": hashlib.sha256(master.encode("utf-8")).hexdigest(),
                         "term_scores_with_other_terms_file": sum(n for h, n in terms_shas.items() if h != terms_sha)}
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "qc.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    (out / "qc-summary.json").write_text(json.dumps({"summary": summary, "terms": table}, ensure_ascii=False, indent=1),
                                         encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=1))


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("asr")
    for k in ("--items", "--out", "--asr-model"):
        s.add_argument(k, required=True)
    s.add_argument("--device", default="cpu", choices=("cpu", "cuda"))
    s.add_argument("--force-scores", action="store_true", help="teacher-forced <|ja|> scores of the Latin terms")
    s.add_argument("--terms", help="ja_terms.json (needed with --force-scores)")
    s = sub.add_parser("spk-emb")
    for k in ("--items", "--out", "--onnx"):
        s.add_argument(k, required=True)
    s = sub.add_parser("feats")
    for k in ("--items", "--out"):
        s.add_argument(k, required=True)
    s.add_argument("--jobs", help="jobs JSONL whose `morae` field (written at assembly) is the mora count")
    s = sub.add_parser("judge")
    for k in ("--jobs", "--receipts", "--asr", "--spk", "--feats", "--terms", "--out"):
        s.add_argument(k, required=True)
    s.add_argument("--spk-emb", help="qc_ja.py spk-emb output, for the two SPK diagnostics")
    s.add_argument("--meter", help="style_meter_ja.py apply output (pass 2)")
    s.add_argument("--lock", default=str(LOCK), help="voice_profile.lock (the master's prompt text for Q-LEAK)")
    s.add_argument("--reading-judge", help="ja_judge.py output (v1.3): cross-talk, skipped words and misreadings")
    s.add_argument("--reading-judge-mode", choices=("flag", "gate"), default="flag",
                   help="flag (default, the judge only flags until calibrated) or gate")
    a = ap.parse_args(argv)
    {"asr": cmd_asr, "spk-emb": cmd_spk_emb, "feats": cmd_feats, "judge": cmd_judge}[a.cmd](a)


if __name__ == "__main__":
    main()
