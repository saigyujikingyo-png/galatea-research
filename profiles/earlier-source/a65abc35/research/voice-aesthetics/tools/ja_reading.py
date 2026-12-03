"""Japanese readings and mora counts for the Japanese extension batch (JA-PLAN r1 sections 1.4, 2.3, 4.2).

Stdlib part (always available):
  kana_morae(s)         morae of a kana string: one per kana; small ゃゅょぁぃぅぇぉゎ (and katakana) do not count;
                        っ, ん and ー count one each
  heuristic_morae(t)    text-side estimate: kana as above, a kanji 2, a Latin word by its English reading (spelled
                        acronyms by letter, other words 2 per syllable), a digit 2, a decimal point 2
  morae(t, yomi)        the count used for length bands: the kana reading `yomi` written at expansion time when it is
                        plain kana and within [0.5, 2] of the heuristic, else the heuristic; returns (n, source)
  latin_words(t)        Latin-script words of a Japanese line (GPU, Docker, batch size counts as two)
  to_katakana(s)        hiragana -> katakana; long-vowel variants unified to ー
Analyzer part (needs fugashi + unidic-lite, whose download waits for the user's approval; never fetched here):
  pron(t)               katakana pronunciation of a text through the UniDic pron field (QC reading error rate)
  analyzer_info()       versions for receipts, or None when the analyzer is not installed

usage: python ja_reading.py "text" [yomi]
"""
import re
import sys

HIRA = "ぁ-ゖ"
KATA = "ァ-ヺ"
KANA_RE = re.compile(f"[{HIRA}{KATA}ーゝゞヽヾ]")
SMALL = set("ゃゅょぁぃぅぇぉゎャュョァィゥェォヮ")
KANJI_RE = re.compile(r"[㐀-䶿一-鿿々〆]")      # 々 and 〆 count as kanji
LATIN_RE = re.compile(r"(?<![0-9])[A-Za-z][A-Za-z'’\-]*")   # letters glued after digits (1e-4, 1.7B, 3D) are numbers
DIGITS_RE = re.compile(r"\d+(?:\.\d+)?")
LONG_VOWEL_VARIANTS = str.maketrans({"ｰ": "ー", "―": "ー", "－": "ー", "—": "ー", "〜": "ー", "～": "ー"})
LETTER_MORAE = {"A": 2, "B": 2, "C": 2, "D": 3, "E": 2, "F": 2, "G": 2, "H": 3, "I": 2, "J": 2, "K": 2, "L": 2,
                "M": 2, "N": 2, "O": 2, "P": 2, "Q": 2, "R": 3, "S": 2, "T": 3, "U": 2, "V": 2, "W": 4, "X": 4,
                "Y": 2, "Z": 3}   # エー ビー シー ディー イー エフ ジー エイチ アイ ジェー ケー エル エム エヌ オー ピー キュー アール …


def kana_morae(s):
    return sum(1 for ch in s if KANA_RE.match(ch) and ch not in SMALL)


def en_syllables(word):
    lw = word.lower().replace("'", "").replace("’", "")
    n = len(re.findall(r"[aeiouy]+", lw))
    if n > 1 and lw.endswith("e") and not lw.endswith(("le", "ee", "ye")):
        n -= 1
    return max(1, n)


def latin_word_morae(word):
    letters = [c for c in word if c.isalpha()]
    if len(letters) == 1 or (word.isupper() and len(letters) <= 5):
        return sum(LETTER_MORAE.get(c.upper(), 2) for c in letters)        # spelled: GPU = ジーピーユー
    return sum(2 * en_syllables(part) for part in re.split(r"[\-]", word) if part)


def latin_words(text):
    return LATIN_RE.findall(text)


def heuristic_morae(text):
    n = kana_morae(text) + 2 * len(KANJI_RE.findall(text))
    n += sum(latin_word_morae(w) for w in latin_words(text))
    for m in DIGITS_RE.finditer(text):
        n += 2 * sum(ch.isdigit() for ch in m.group(0)) + 2 * m.group(0).count(".")
    return n


def yomi_ok(yomi):
    """A usable reading: kana (and ー), punctuation and spaces only, at least one kana."""
    if not isinstance(yomi, str) or not KANA_RE.search(yomi):
        return False
    return all(KANA_RE.match(ch) or ch in SMALL or not (ch.isalnum() or KANJI_RE.match(ch)) for ch in yomi)


def morae(text, yomi=None):
    """(count, source): the reading's kana count when it is plausible, else the heuristic."""
    h = heuristic_morae(text)
    if yomi_ok(yomi):
        y = kana_morae(yomi)
        if h == 0 or 0.5 <= y / h <= 2.0:
            return y, "yomi"
    return h, "heuristic"


def to_katakana(s):
    s = s.translate(LONG_VOWEL_VARIANTS)
    return "".join(chr(ord(c) + 0x60) if "ぁ" <= c <= "ゖ" else c for c in s)


# ---------------------------------------------------------------- analyzer (optional dependency)
class MissingAnalyzer(RuntimeError):
    pass


_TAGGER = None


def _tagger():
    global _TAGGER
    if _TAGGER is None:
        try:
            import fugashi  # noqa: F401
            import unidic_lite  # noqa: F401
        except ImportError as e:
            raise MissingAnalyzer("fugashi + unidic-lite are needed for Japanese readings (QC v1.2-ja); their download "
                                  "waits for the user's approval (JA-PLAN 6.3 question 7)") from e
        import fugashi
        _TAGGER = fugashi.Tagger()
    return _TAGGER


def analyzer_info():
    try:
        import fugashi
        import unidic_lite
    except ImportError:
        return None
    return {"fugashi": getattr(fugashi, "__version__", "?"), "unidic_lite": getattr(unidic_lite, "__version__", "?")}


def pron(text):
    """Katakana pronunciation (UniDic `pron`, falling back to `kana`, then to the surface) of every token."""
    out = []
    for w in _tagger()(text):
        f = w.feature
        p = getattr(f, "pron", None) or getattr(f, "kana", None)
        out.append(p if p and p != "*" else to_katakana(w.surface))
    return to_katakana("".join(out))


if __name__ == "__main__":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except (AttributeError, ValueError):
        pass
    t = sys.argv[1] if len(sys.argv) > 1 else "プッシュしといて。GPUは3本で足りる？"
    print({"heuristic": heuristic_morae(t), "morae": morae(t, sys.argv[2] if len(sys.argv) > 2 else None),
           "latin": latin_words(t), "analyzer": analyzer_info()})
