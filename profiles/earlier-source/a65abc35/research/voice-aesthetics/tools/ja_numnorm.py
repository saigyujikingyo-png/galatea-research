"""Japanese spoken forms for TTS input and numeral values for the Japanese ASR check, v1 (stdlib only).

tools/textnorm.py sends a Japanese line through spoken() and then katakana_terms(); each pass is idempotent.

normalize(text) is the notation pass of v0, unchanged in v1. It rewrites only notations whose reading is fixed and which
the teacher is likely to misread (JA-PLAN r1 section 3.2; in Chinese Fish read 1e-4 as 一亿发四) and leaves every digit
a digit, so QC v1.2-ja (Q2, Q-NUM), check_seed_ja and assemble_ja, which read numbers from it, are unchanged by v1.
  scientific notation   1e-4 -> 10のマイナス4乗; 5e-5 -> 5かける10のマイナス5乗; 2.5e-4 -> 2.5かける10のマイナス4乗;
                        10^-4 -> 10のマイナス4乗; 1e3 -> 10の3乗. A number right after a letter and a hyphen
                        (GPT-4e3) is a model name and stays
  thousands separators  1,280 -> 1280
  ISO date              2026-11-26 -> 2026年11月26日; 2026-11 -> 2026年11月 (years 19xx and 20xx only, no letter after)
  clock time            10:30 -> 10時30分, 9:05 -> 9時5分, 10:00 -> 10時 (hours 0-29, two-digit minutes), only with a
                        time context (CLOCK_AFTER, CLOCK_BEFORE) and never after a ratio, score or timestamp word
                        (CLOCK_BLOCK); 10:30〜11:00 -> 10時30分から11時
  slash date            11/26 -> 11月26日 only when a weekday in brackets or に, まで, から follows; 3/4 alone may be a
                        fraction, so it stays (check_seed_ja warns W_JA_SLASH)
  range                 3〜5, 3~5, 3-5 -> 3から5; never inside a longer hyphen chain (03-1234-5678)
  negative number       -5, −5 -> マイナス5 (not after a digit, letter or closing bracket)
  percent and units     40% -> 40パーセント; 120ms -> 120ミリ秒; 2.5GB -> 2.5ギガバイト; 3℃ -> 3度 (UNITS)
Width folding first: full-width ASCII becomes ASCII and half-width katakana becomes full-width; other characters
(……, 「」, 〜, ー) are kept, so this is not a full NFKC.

spoken(text) is v1 (JA-NUMNORM-v1.zh-CN.md): normalize(), then kana readings. The Japanese pilot of 2026-11-27 (one
reviewer, relayed) preferred kana numbers in 7 of 8 pairs, the one digit win being a version number, and the teacher read
2時, 11時, 23時45分 and 1階 wrongly from digits.
  clock times    23時45分 -> にじゅうさんじよんじゅうごふん; 4時 よじ, 7時 しちじ, 9時 くじ, 0時 れいじ; 10時半 じゅうじはん
  dates          2月3日 -> にがつみっか; 4月 しがつ, 7月 しちがつ, 9月 くがつ; days ついたち ... とおか, じゅうよっか, はつか,
                 にじゅうよっか, other days N + にち; 1日 is ついたち after 月 and いちにち where it counts days (1日で,
                 1日おき, 1日分), else it stays (1日に, 1日の: the 1st or one day); 5日, 7日, 8日 (いつか, なのか, ようか,
                 also everyday words) only after a month or before 間, 目, 前, 後, ほど ...; years read as plain numbers
  counters       COUNTERS, the sound change set by the last part of the number: 1本 いっぽん, 3本 さんぼん, 21本
                 にじゅういっぽん, 100回 ひゃっかい, 3階 さんがい, 6個 ろっこ, 8歳 はっさい, 20歳 はたち, 2人 ふたり, 4人 よにん;
                 numbers up to 10**12, 万 and 億 included (3万2千人 さんまんにせんにん, 1000万円 いっせんまんえん)
  percentages    40% -> よんじゅっパーセント (the pilot's ろくじゅっパーセント); a katakana counter or unit after a number
                 reads the same way (3エポック さんエポック, 10ページ じゅっページ)
  plain numbers  before a particle or punctuation: batch_sizeを16にした -> じゅうろくにした
  kept digits    decimals (0.82, 3.11), numbers glued to Latin letters or after a Latin or katakana word and a space
                 (GPT-4, v1.7, 1.7B, MP3, Python 3), chains (03-1234-5678, 3/4, 1:10, 3-2), leading zeros, version and
                 code contexts (バージョン2), plain numbers of five or more digits, numbers before a kanji or kana that is
                 not a known counter or particle (3箱, 8桁), fractions (3分の1), anything inside a [tag]
  read-back      a number is rewritten only when numeral_values reads the new text as the same numbers, so a digit
                 source and its kana form compare equal both ways (東京に16人 stays: にじゅうろくにん would read as 26人)
katakana_terms(text): each Latin term of tools/ja_terms.json -> its primary katakana reading (loss -> ロス; the pilot's F
pack, 4 of 4 for katakana); longest key first, exact case before any case, whole words only (not inside snake_case,
file names or hyphenated names: GPT-4 and config.yaml stay; a dot right before a term whose reading starts with ドット
goes with it: .env -> ドットエンブ); Latin words without an entry and [tags] stay (QC Q-TERM-NOREADING).

numeral_values(text) lists the numbers of a text as canonical strings for Q-NUM-ja, so a source and an ASR transcript
compare equal whichever way each writes a number: Arabic and kanji numerals (三百, 二〇二六, 3万2千), kana readings as
spoken() writes them (さんぼん, にじゅうさんじ, よんじゅっパーセント, にがつみっか) with the fixed counters (ついたち,
ふたり, みっつ ...), 時半 as 30 minutes, 時間半 as .5, scientific notation as "e:<mantissa>:<exponent>" with the exponent's
sign kept, マイナス as a sign. Lexicalised 一 (一緒, 一番, 一応, 一旦, 一度 ...) and 十分 meaning "enough" are not numbers.
Numbers glued to Latin letters (GPT-4, v1.7, 1.7B) are names.

usage: python ja_numnorm.py --self-test | python ja_numnorm.py [--notation | --terms] "text"
       python ja_numnorm.py --values "text"
"""
import functools
import json
import re
import sys
import unicodedata
from decimal import Decimal, InvalidOperation
from pathlib import Path

VERSION = "v1"
HERE = Path(__file__).resolve().parent
HALF_KATAKANA = re.compile(r"[｡-ﾟ]+")
NUMBER = r"\d+(?:\.\d+)?"
MODEL_NAME_BEFORE = re.compile(r"[A-Za-z]-$")
SCI = re.compile(r"(?<![A-Za-z0-9.])(\d+)(?:\.(\d+))?[eE]([-+]?)(\d+)(?![A-Za-z0-9]|\.\d)")
CARET = re.compile(r"(?<![A-Za-z0-9.])10\^([-+]?)(\d+)(?![A-Za-z0-9]|\.\d)")
THOUSANDS = re.compile(r"(?<=\d),(?=\d{3}(?!\d))")
ISO_DATE = re.compile(r"(?<![\d\-/.])(\d{4})-(\d{1,2})-(\d{1,2})(?![\d\-/])")
# A clock time only with a time context (reviews 2026-11-27): a time word before it (明日は, 朝, 締め切り ...), or a
# time-only word after it (頃, 過ぎ, 開始, 発 ...), or から/に/まで followed by an event or a move (から会議, に出る), or a
# second clock time after 〜/から. から/に/まで/前 alone are not enough (比率を1:10にする, 16:10に対応), and a ratio,
# score or timestamp word in front blocks it whatever follows (縮尺は1:50, スコアは21:19に, 動画の2:30から見て).
CLOCK = re.compile(r"(?<![\d:.])(\d{1,2}):(\d{2})(?![\d:])")
CLOCK_EVENT = (r"会議|集合|開始|打ち合わせ|ミーティング|授業|講義|面接|出発|出る|出て|出か|起き|寝|始ま|始め|行|着|来|"
               r"会|待ち合わせ|帰|終わ|閉ま|開|予約|約束|迎え|電話")
CLOCK_AFTER = re.compile(r"\s*(?:頃|ごろ|過ぎ|すぎ|ちょうど|開始|集合|スタート|発|着|"
                         r"の(?:会議|予定|電車|便|バス|約束|打ち合わせ|ミーティング|授業|飛行機|新幹線|アラーム)|"
                         r"(?:から|に|まで)(?:" + CLOCK_EVENT + r")|"
                         r"[〜~～\-]\s*\d{1,2}:\d{2}|から\s*\d{1,2}:\d{2})")
CLOCK_BEFORE = re.compile(r"(?:午前|午後|朝|夜|晩|今日|明日|昨日|今夜|今朝|明朝|毎朝|毎晩|毎日|夕方|深夜|締め切り|会議|集合|"
                          r"開始|待ち合わせ|始業|終業)[はがのも]?\s*$")
CLOCK_BLOCK = re.compile(r"比|割合|縮尺|スコア|点差|試合|アスペクト|画面|モニター|解像度|倍率|オッズ|動画|再生|曲|トラック|"
                         r"タイム|記録|ラップ|対")
CLOCK_RANGE = re.compile(r"(?<=\d[時分])\s*[〜~～]\s*(?=\d{1,2}時)")
YEAR_MONTH = re.compile(r"(?<![\d\-/.A-Za-z])((?:19|20)\d{2})-(\d{1,2})(?![\d\-/.A-Za-z])")
SLASH_DATE = re.compile(r"(?<![\d/A-Za-z.])(\d{1,2})/(\d{1,2})(?![\d/])"
                        r"(?=\s*(?:[（(][月火水木金土日](?:曜日?)?[）)]|に|まで|から))")
RANGE_TILDE = re.compile(r"(?<![\dA-Za-z.\-])(" + NUMBER + r")\s*[〜~～]\s*(" + NUMBER + r")(?![\d.])")
COUNTER_AFTER = r"(?=\s*(?:%|％|分|時間|日|週間|か月|ヶ月|カ月|年|個|回|人|本|枚|件|歳|才|割|倍|行|ページ|章|ポイント|パーセント|度|秒|ミリ|キロ|メートル|グラム|円|ドル|GB|MB|TB|ms|km|kg|cm|mm))"
# a hyphen range only before a counter or unit (3-2で勝った is a score, 第3-1節 a section number)
RANGE_HYPHEN = re.compile(r"(?<![\dA-Za-z.\-/第])(\d{1,4}(?:\.\d+)?)-(\d{1,4}(?:\.\d+)?)(?![\d.\-/])" + COUNTER_AFTER)
RANGE_PERCENT = re.compile(r"(?<![\dA-Za-z.\-])(\d+(?:\.\d+)?)\s?[%％]\s*[-〜~～]\s*(\d+(?:\.\d+)?)\s?[%％]")
RANGE_AFTER_NEGATIVE = re.compile(r"(\d\s?[%％]?)\s*[〜~～]\s*(マイナス\d)")
NEGATIVE = re.compile(r"[-−－](" + NUMBER + r")")
PERCENT = re.compile(r"(?<=\d)\s?%")
UNITS = {"GiB": "ギビバイト", "MiB": "メビバイト", "GHz": "ギガヘルツ", "MHz": "メガヘルツ", "kHz": "キロヘルツ",
         "fps": "エフピーエス", "°C": "度", "ms": "ミリ秒", "GB": "ギガバイト", "MB": "メガバイト", "KB": "キロバイト",
         "kB": "キロバイト", "TB": "テラバイト", "Hz": "ヘルツ", "dB": "デシベル", "km": "キロメートル",
         "kg": "キログラム", "cm": "センチ", "mm": "ミリ", "px": "ピクセル", "℃": "度"}
UNIT_RE = re.compile(r"(?<=\d)\s?(" + "|".join(sorted(map(re.escape, UNITS), key=len, reverse=True)) + r")(?![A-Za-z])")


FULL_ALNUM = re.compile(r"[０-９Ａ-Ｚａ-ｚ％]")
FULL_BETWEEN_DIGITS = re.compile(r"(?<=\d)[：／．，－](?=\d)")


def fold_width(text):
    """Full-width digits, Latin letters and ％ -> ASCII; full-width ：／．，－ between digits -> ASCII; half-width
    katakana -> full-width. Japanese punctuation (？！（）「」……〜ー) is kept: this is not a full NFKC, which would also
    turn ？ into ? and …… into ......"""
    out = FULL_ALNUM.sub(lambda m: chr(ord(m.group(0)) - 0xFEE0), text)
    out = FULL_BETWEEN_DIGITS.sub(lambda m: chr(ord(m.group(0)) - 0xFEE0), out)
    return HALF_KATAKANA.sub(lambda m: unicodedata.normalize("NFKC", m.group(0)), out)


def _sign(s):
    return "マイナス" if s in ("-", "−", "－") else ""


def _int(s):
    return str(int(s))


def _sub_unless_model(pattern, conv, text):
    out, pos = [], 0
    for m in pattern.finditer(text):
        if MODEL_NAME_BEFORE.search(text[:m.start()]):
            continue
        out += [text[pos:m.start()], conv(m)]
        pos = m.end()
    out.append(text[pos:])
    return "".join(out)


def _sci(m):
    digits, frac, sign, exp = m.group(1), m.group(2), m.group(3), m.group(4)
    power = f"10の{_sign(sign)}{_int(exp)}乗"
    if digits == "1" and not frac:
        return power
    return f"{digits}{'.' + frac if frac else ''}かける{power}"


def _iso(m):
    y, mo, d = m.group(1), int(m.group(2)), int(m.group(3))
    return f"{y}年{mo}月{d}日" if 1 <= mo <= 12 and 1 <= d <= 31 else m.group(0)


def _clock(m):
    """A clock time only with a time context (see CLOCK_AFTER, CLOCK_BEFORE, CLOCK_BLOCK); otherwise as written."""
    h, mi = int(m.group(1)), int(m.group(2))
    s = m.string
    head = s[max(0, m.start() - 12):m.start()]
    if h > 29 or mi > 59 or CLOCK_BLOCK.search(head) or not (CLOCK_AFTER.match(s, m.end()) or CLOCK_BEFORE.search(head)):
        return m.group(0)
    return f"{h}時" if mi == 0 else f"{h}時{mi}分"


def _slash(m):
    mo, d = int(m.group(1)), int(m.group(2))
    return f"{mo}月{d}日" if 1 <= mo <= 12 and 1 <= d <= 31 else m.group(0)


def _negative(text):
    out, pos = [], 0
    for m in NEGATIVE.finditer(text):
        before = text[:m.start()].rstrip()
        if re.match(r"[A-Za-z0-9)）\]%％]", before[-1:]):
            continue                       # 3 - 5, GPT-4, x-1: not a negative number
        out += [text[pos:m.start()], "マイナス" + m.group(1)]
        pos = m.end()
    out.append(text[pos:])
    return "".join(out)


def normalize(text):
    """The notation pass (v0, unchanged in v1) of one Japanese line: digits stay digits (idempotent)."""
    t = fold_width(text)
    t = _sub_unless_model(SCI, _sci, t)
    t = _sub_unless_model(CARET, lambda m: f"10の{_sign(m.group(1))}{_int(m.group(2))}乗", t)
    t = THOUSANDS.sub("", t)
    t = ISO_DATE.sub(_iso, t)
    t = YEAR_MONTH.sub(lambda m: f"{m.group(1)}年{int(m.group(2))}月" if 1 <= int(m.group(2)) <= 12 else m.group(0), t)
    t = CLOCK.sub(_clock, t)
    t = CLOCK_RANGE.sub("から", t)                    # 10時30分〜11時 -> 10時30分から11時
    t = SLASH_DATE.sub(_slash, t)
    t = RANGE_PERCENT.sub(r"\1%から\2%", t)
    t = RANGE_HYPHEN.sub(r"\1から\2", t)
    t = _negative(t)                                 # before the tilde ranges, so -5〜3℃ is done in one pass
    t = RANGE_TILDE.sub(r"\1から\2", t)
    t = RANGE_AFTER_NEGATIVE.sub(r"\1から\2", t)
    t = PERCENT.sub("パーセント", t)
    t = UNIT_RE.sub(lambda m: UNITS[m.group(1)], t)
    return t


# ---------------------------------------------------------------- v1: kana readings of numbers
D_KANA = ("ゼロ", "いち", "に", "さん", "よん", "ご", "ろく", "なな", "はち", "きゅう")
# written counter after the digits -> (kana, class). Classes: K, S, T: geminate the last part before k, s, t (いっかい,
# はっさい, じゅってん); Hb, Hp: は-row counters, p after a geminated part, b (Hb) or p (Hp) after 3, 千 and 万 (いっぽん,
# さんぼん, せんぼん; いっぷん, さんぷん, よんぷん); "" no sound change (いちまい); the rest are named below.
_KAGETSU = {m + "月": ("かげつ", "K") for m in "ヶか箇カヵケ"}
COUNTERS = {
    "時間半": ("じかんはん", "ji"), "時間": ("じかん", "ji"), "時半": ("じはん", "ji"), "時": ("じ", "ji"),
    "分間": ("ふんかん", "Hp"), "分": ("ふん", "Hp"), "秒間": ("びょうかん", ""), "秒": ("びょう", ""),
    "日間": ("かん", "days"), "日": ("", "day"), "週間": ("しゅうかん", "S"), "週": ("しゅう", "S"),
    "年間": ("ねんかん", "yo"), "年": ("ねん", "yo"), "月": ("がつ", "month"),
    **_KAGETSU, **{k + "間": ("かげつかん", "K") for k in _KAGETSU}, **{m + "所": ("かしょ", "K") for m in "ヶか箇カヵケ"},
    "つ": ("", "tsu"), "人": ("にん", "nin"), "本": ("ほん", "Hb"), "杯": ("はい", "Hb"), "匹": ("ひき", "Hb"),
    "回": ("かい", "K"), "階": ("かい", "kai"), "個": ("こ", "K"), "件": ("けん", "K"), "曲": ("きょく", "K"),
    "冊": ("さつ", "S"), "章": ("しょう", "S"), "歳": ("さい", "sai"), "才": ("さい", "sai"), "点": ("てん", "T"),
    "円": ("えん", "yo"), "枚": ("まい", ""), "台": ("だい", ""), "度": ("ど", ""), "倍": ("ばい", ""),
    "行": ("ぎょう", ""), "番": ("ばん", ""), "位": ("い", ""), "割": ("わり", ""), "部": ("ぶ", ""), "段": ("だん", ""),
    "問": ("もん", ""), "列": ("れつ", ""), "名": ("めい", ""), "乗": ("じょう", ""), "文字": ("もじ", ""),
}
GEMINATE = {"K": (1, 6, 8, 10, 100), "S": (1, 8, 10), "T": (1, 8, 10), "H": (1, 6, 8, 10, 100)}
H_VOICED = {"は": "ばぱ", "ひ": "びぴ", "ふ": "ぶぷ", "ほ": "ぼぽ"}
TSU = ("", "ひとつ", "ふたつ", "みっつ", "よっつ", "いつつ", "むっつ", "ななつ", "やっつ", "ここのつ")
DAYS = {1: "ついたち", 2: "ふつか", 3: "みっか", 4: "よっか", 5: "いつか", 6: "むいか", 7: "なのか", 8: "ようか",
        9: "ここのか", 10: "とおか", 14: "じゅうよっか", 20: "はつか", 24: "にじゅうよっか"}
SHORT = {"ji": {4: "よ", 7: "しち", 9: "く"}, "month": {4: "し", 7: "しち", 9: "く"}, "nin": {4: "よ"}, "yo": {4: "よ"}}


def _below_10000(n):
    """[(kana, kind)] parts of 1..9999; kind is the last digit 1-9, or the unit 10, 100 or 1000."""
    parts = []
    for unit, name, special in ((1000, "せん", {3: "さんぜん", 8: "はっせん"}),
                                (100, "ひゃく", {3: "さんびゃく", 6: "ろっぴゃく", 8: "はっぴゃく"})):
        q, n = divmod(n, unit)
        if q:
            parts.append((special.get(q, ("" if q == 1 else D_KANA[q]) + name), unit))
    q, n = divmod(n, 10)
    if q:
        parts.append((("" if q == 1 else D_KANA[q]) + "じゅう", 10))
    if n:
        parts.append((D_KANA[n], n))
    return parts


def number_parts(n):
    """Kana parts of 0 <= n < 10**12 (2026 -> にせん, にじゅう, ろく); the last part's kind sets a counter's sound change."""
    if n == 0:
        return [("ゼロ", 0)]
    parts = []
    for big, name in ((10 ** 8, "おく"), (10 ** 4, "まん")):
        q, n = divmod(n, big)
        if q:
            sec = _below_10000(q)
            if sec == [("せん", 1000)]:
                sec = [("いっせん", 1000)]                 # 1000万 いっせんまん
            parts += sec[:-1] + [(sec[-1][0] + name, big)]
    return parts + _below_10000(n)


def cardinal(n):
    """Plain reading of an integer: 16 -> じゅうろく, 2026 -> にせんにじゅうろく, 0 -> ゼロ."""
    return "".join(p for p, _ in number_parts(n))


def counted(n, counter, date=False):
    """Kana of n followed by a COUNTERS entry, the counter included (3, 本 -> さんぼん), or None when the reading is not
    fixed (11つ, 13月). date: for 日, the 1st (ついたち) rather than one day (いちにち)."""
    kana, cls = COUNTERS[counter]
    if cls == "tsu":
        return TSU[n] if 1 <= n <= 9 else None
    if cls in ("day", "days"):
        if n == 0:
            return None
        if n == 1:
            return ("ついたち" if date else "いちにち") + kana
        return DAYS.get(n, cardinal(n) + "にち") + kana
    if cls == "month" and not 1 <= n <= 12:
        return None
    if n == 0:
        return ("れい" if cls == "ji" else "ゼロ") + kana
    if cls == "nin" and n in (1, 2):
        return "ひとり" if n == 1 else "ふたり"
    if cls == "sai" and n == 20:
        return "はたち"
    parts = number_parts(n)
    head, (last, kind) = "".join(p for p, _ in parts[:-1]), parts[-1]
    if cls in SHORT:
        last = SHORT[cls].get(kind, last)
    elif cls == "kai" and kind == 3:
        kana = "がい"                                      # 3階 さんがい
    cls = {"kai": "K", "sai": "S", "Hb": "H", "Hp": "H"}.get(cls, cls)
    if cls in GEMINATE and kind in GEMINATE[cls]:
        last = last[:-1] + "っ"                           # いち いっ, ろく ろっ, はち はっ, じゅう じゅっ, ひゃく ひゃっ
        if cls == "H":
            kana = H_VOICED[kana[0]][1] + kana[1:]
    elif cls == "H" and (kind in (3, 1000, 10 ** 4) or (kind == 4 and COUNTERS[counter][1] == "Hp")):
        kana = H_VOICED[kana[0]][COUNTERS[counter][1] == "Hp"] + kana[1:]   # さんぼん, せんぼん; さんぷん, よんぷん
    return head + last + kana


def before_katakana(n, word):
    """A number before a katakana counter or unit: plain, じゅう -> じゅっ before p, k, s, t (よんじゅっパーセント)."""
    parts = number_parts(n)
    head, (last, kind) = "".join(p for p, _ in parts[:-1]), parts[-1]
    if kind == 10 and word[:1] in "パピプペポカキクケコサシスセソタチツテト":
        last = last[:-1] + "っ"
    return head + last


NUM_RE = re.compile(r"\d+(?:\.\d+)?(?:[億万千百]\d*)*")             # 3万2千, 1万5000, 2千 are one number
COUNTER_RE = re.compile("|".join(sorted(map(re.escape, COUNTERS), key=len, reverse=True)))
KATA_WORD = re.compile(r"[ァ-ヺ][ァ-ヺー]*")
# after a plain number: a particle, punctuation, the end, or a word that does not change the number's reading
BARE_AFTER = re.compile(r"(?:から|まで|より|じゃ|です|でし|だっ|だ|って|くらい|ぐらい|ほど|ずつ|しか|とか|なら|かな|"
                        r"以上|以下|未満|以内|前後|程度|近く|超|弱|強|余り|対|[でにがをはものとやへかねよ]|"
                        r"[、。，,！!？?…‥」』）)\]］】〉》\s]|$)")
LATIN_GLUE_BEFORE = re.compile(r"[A-Za-z_][\-‐.．]?$")                    # GPT4, GPT-4, x_2, No.3
LABEL_BEFORE = re.compile(r"[A-Za-zァ-ヺー][.．]?[ \t　]+$")          # Figure 3, Python 3, No. 3, エポック 3
CHAIN_BEFORE = re.compile(r"(?:\d\s*[\-‐/:.,]|[#＃№×✕*+=^＝＋])\s*$")
CHAIN_AFTER = re.compile(r"\s*(?:[\-‐/:,]\s*\d|[×✕*+=^＝＋])")
CODE_BEFORE = re.compile(r"(?:バージョン|[Vv]er\.?|VER\.?|版|ID|アイディー|電話|型番|ポート|郵便番号|パスワード|暗証番号)"
                         r"\s*[はがもをの：:=＝]?\s*$")                    # アイディー: ID after katakana_terms
FRACTION_AFTER = re.compile(r"分の\s*[\d〇一二三四五六七八九十百千]")         # 3分の1: 分 is a fraction here
FRACTION_BEFORE = re.compile(r"[\d〇一二三四五六七八九十百千]\s*分の\s*$")
DAY_DATE_BEFORE = re.compile(r"(?:月|がつ)\s*$")                           # 11月1日, 毎月1日, じゅういちがつ1日
DAY_COUNT_AFTER = re.compile(r"(?:中|じゅう|おき|ずつ|分|目|間|で|ほど|くらい|ぐらい|だけ|も|かけ|かか|あ|\d)")
TAG = re.compile(r"\[[^\[\]]*\]")                                             # [sad]: control tags pass unchanged


def _reading_at(t, m):
    """(start, end, kana) that replaces the number m and its counter, or None when the number stays as written."""
    s, e = m.span()
    digits = m.group(0)
    before, after = t[:s], t[e:]
    if ("." in digits or re.match(r"0\d", digits) or LATIN_GLUE_BEFORE.search(before)
            or re.match(r"[A-Za-z_]", after) or LABEL_BEFORE.search(before) or CHAIN_BEFORE.search(before)
            or CHAIN_AFTER.match(after) or CODE_BEFORE.search(before) or FRACTION_BEFORE.search(before)
            or any(a < s < b for a, b in (x.span() for x in TAG.finditer(t)))):
        return None
    value = run_value(digits)
    if value is None or not 0 <= value < 10 ** 12:
        return None
    n = int(value)
    c = COUNTER_RE.match(t, e)
    if c:
        counter = c.group(0)
        if counter == "分" and FRACTION_AFTER.match(t, e):
            return None                                   # 3分の1
        date = False
        if counter == "日" and n == 1:
            if DAY_DATE_BEFORE.search(before):
                date = True
            elif not DAY_COUNT_AFTER.match(t, c.end()):
                return None                               # 1日に, 1日の: the 1st or one day
        kana = counted(n, counter, date)
        return (s, c.end(), kana) if kana else None
    k = KATA_WORD.match(t, e)
    if k:
        return s, e, before_katakana(n, k.group(0))
    if not (digits.isdigit() and len(digits) > 4) and BARE_AFTER.match(t, e):     # 12345 alone may be a code
        return s, e, cardinal(n)
    return None


def spoken(text):
    """The v1 spoken form of one Japanese line: normalize(), then kana readings of numbers (module docstring). Each
    rewrite keeps numeral_values unchanged (read-back rule); idempotent."""
    t = normalize(text)
    values = numeral_values(t)
    pos = 0
    while True:
        m = NUM_RE.search(t, pos)
        if not m:
            return t
        r = _reading_at(t, m)
        if r:
            s, e, kana = r
            cand = t[:s] + kana + t[e:]
            if numeral_values(cand) == values:
                t, pos = cand, s + len(kana)
                continue
        pos = m.end()


# ---------------------------------------------------------------- v1: kana numbers back to digits
_MORPHEMES = sorted([(w, "d", v) for w, v in (("いち", 1), ("に", 2), ("さん", 3), ("よん", 4), ("ご", 5), ("ろく", 6),
                                              ("なな", 7), ("しち", 7), ("はち", 8), ("きゅう", 9))]
                    + [(w, "dg", v) for w, v in (("いっ", 1), ("ろっ", 6), ("はっ", 8))]
                    + [(w, "u", v) for w, v in (("じゅう", 10), ("ひゃく", 100), ("びゃく", 100), ("ぴゃく", 100),
                                                ("せん", 1000), ("ぜん", 1000))]
                    + [(w, "ug", v) for w, v in (("じゅっ", 10), ("じっ", 10), ("ひゃっ", 100), ("びゃっ", 100),
                                                 ("ぴゃっ", 100))]
                    + [("まん", "big", 10 ** 4), ("おく", "big", 10 ** 8), ("ゼロ", "zero", 0), ("れい", "zero", 0)],
                    key=lambda x: -len(x[0]))
# kana counter -> (written form, voiceless start: may follow いっ, じゅっ ...); longest first
_KANA_COUNTERS = sorted([
    ("じかんはん", "時間半", 0), ("じかん", "時間", 0), ("じはん", "時半", 0), ("じ", "時", 0),
    ("ふんかん", "分間", 1), ("ぷんかん", "分間", 1), ("ふん", "分", 1), ("ぷん", "分", 1),
    ("びょうかん", "秒間", 0), ("びょう", "秒", 0), ("にちかん", "日間", 0), ("にち", "日", 0),
    ("しゅうかん", "週間", 1), ("しゅう", "週", 1), ("かげつかん", "か月間", 1), ("かげつ", "か月", 1),
    ("かしょ", "か所", 1), ("がつ", "月", 0), ("ねんかん", "年間", 0), ("ねん", "年", 0), ("にん", "人", 0),
    ("ほん", "本", 1), ("ぼん", "本", 0), ("ぽん", "本", 1), ("はい", "杯", 1), ("ぱい", "杯", 1), ("ばい", "倍", 0),
    ("ひき", "匹", 1), ("びき", "匹", 0), ("ぴき", "匹", 1), ("かい", "回", 1), ("がい", "階", 0), ("こ", "個", 1),
    ("けん", "件", 1), ("きょく", "曲", 1), ("さつ", "冊", 1), ("しょう", "章", 1), ("さい", "歳", 1),
    ("てん", "点", 1), ("えん", "円", 0), ("まい", "枚", 0), ("だい", "台", 0), ("ど", "度", 0), ("ぎょう", "行", 0),
    ("ばん", "番", 0), ("い", "位", 0), ("わり", "割", 0), ("ぶ", "部", 0), ("だん", "段", 0), ("もん", "問", 0),
    ("れつ", "列", 0), ("めい", "名", 0), ("じょう", "乗", 0), ("もじ", "文字", 0)], key=lambda x: -len(x[0]))
# fixed readings: alone, or (ENDINGS) as the last digit after じゅう, にじゅう ... (じゅうよっか 14日, にじゅうよじ 24時)
ENDINGS = {"よじかんはん": (4, "時間半"), "よじかん": (4, "時間"), "よじはん": (4, "時半"), "よじ": (4, "時"),
           "くじかんはん": (9, "時間半"), "くじかん": (9, "時間"), "くじはん": (9, "時半"), "くじ": (9, "時"),
           "よにん": (4, "人"), "よねんかん": (4, "年間"), "よねん": (4, "年"), "よえん": (4, "円"),
           "よっかかん": (4, "日間"), "よっか": (4, "日")}
NATIVE = {**ENDINGS, "しがつ": (4, "月"), "くがつ": (9, "月"),
          **{w + s: (v, "日" + ("間" if s else "")) for w, v in (("ついたち", 1), ("ふつか", 2), ("みっか", 3),
                                                               ("むいか", 6), ("ここのか", 9), ("とおか", 10),
                                                               ("はつか", 20), ("いつか", 5), ("なのか", 7),
                                                               ("ようか", 8)) for s in ("", "かん") if w != "ついたち" or not s},
          **{w: (i, "つ") for i, w in enumerate(TSU) if w}, "ひとり": (1, "人"), "ふたり": (2, "人"), "はたち": (20, "歳")}
NATIVE_ORDER = sorted(NATIVE, key=len, reverse=True)
ENDINGS_ORDER = sorted(ENDINGS, key=len, reverse=True)
# いつか (someday), なのか (is it?) and ようか (shall we?) are days only after a month or before a day word
DAY_ONLY_IN_CONTEXT = ("いつか", "なのか", "ようか")
DAY_CONTEXT_AFTER = re.compile(r"かん|め|目|まえ|前|ご|後|ぶり|ほど|くらい|ぐらい|おき|ずつ|かけ|がかり|間|以内|以上")
NO_SPLIT = set("ゃゅょぁぃぅぇぉゎャュョァィゥェォヮっッーん")    # the next kana belongs to the same mora or word
COUNTER_NO_SPLIT = NO_SPLIT - set("っ")                           # にじって is 2時 and って
# い (位) only before a particle or a non-kana character: にいちまい is に + いちまい, not 2位
COUNTER_BOUNDARY = {"い": set("はがをものとやへにでかねよだじ")}
DECIMAL_DIGITS = sorted([(w, str(v)) for w, v in (("いち", 1), ("に", 2), ("さん", 3), ("よん", 4), ("ご", 5),
                                                    ("ろく", 6), ("なな", 7), ("はち", 8), ("きゅう", 9), ("ゼロ", 0),
                                                    ("れい", 0), ("まる", 0))], key=lambda x: -len(x[0]))
PARTICLE_BEFORE = set("はがをものとやへにでかて")
HIRAGANA = re.compile(r"[ぁ-ゖ]")
KANA_START = re.compile(r"[ぁ-ゖゼ]")


def _free(s, j, no_split=NO_SPLIT):
    return j >= len(s) or s[j] not in no_split


def _counter_at(s, j, kind):
    """(end, written) of a kana counter at s[j] that may follow a numeral of this kind, or None."""
    for w, written, voiceless in _KANA_COUNTERS:
        if not s.startswith(w, j) or not _free(s, j + len(w), COUNTER_NO_SPLIT):
            continue
        if not voiceless and kind in ("dg", "ug"):
            continue
        k = j + len(w)
        if w in COUNTER_BOUNDARY and k < len(s) and HIRAGANA.match(s[k]) and s[k] not in COUNTER_BOUNDARY[w]:
            continue
        return k, written
    return None


def _numeral_stops(s, i):
    """Every kana numeral starting at s[i] as (end, value, last kind, morphemes), longest first. Kinds: d digit,
    dg geminated digit (いっ, ろっ, はっ), u unit (じゅう, ひゃく, せん), ug geminated unit (じゅっ, ひゃっ), big (まん,
    おく), zero (ゼロ, れい)."""
    stops = []

    def walk(j, total, section, pending, last_unit, last_big, kind, n):
        if n:
            stops.append((j, total + section + (pending or 0), kind, n))
        if kind in ("ug", "zero"):
            return
        for w, k, v in _MORPHEMES:
            if not s.startswith(w, j) or not _free(s, j + len(w)):
                continue
            end = j + len(w)
            if k == "zero":
                if n == 0:
                    walk(end, 0, 0, 0, 0, 0, "zero", 1)
            elif k in ("d", "dg"):
                if pending is None and kind != "dg":
                    walk(end, total, section, v, last_unit, last_big, k, n + 1)
            elif k in ("u", "ug"):
                if v < last_unit:
                    walk(end, total, section + (1 if pending is None else pending) * v, None, v, last_big, k, n + 1)
            elif v < last_big and kind != "dg" and section + (pending or 0):
                walk(end, total + (section + (pending or 0)) * v, 0, None, 10 ** 4, v, "big", n + 1)
    walk(i, 0, 0, None, 10 ** 4, 10 ** 12, None, 0)
    return sorted(stops, key=lambda x: -x[0])


def _native_ok(s, i, w):
    if w not in DAY_ONLY_IN_CONTEXT:
        return True
    return s[:i].endswith(("がつ", "月")) or DAY_CONTEXT_AFTER.match(s, i + len(w)) is not None


def _decimal(s, j):
    """(end, digits) of the kana decimal part at s[j] (てん + digits), or None: two digits at least, or one that is not
    に (さんてんに is 3点 and a particle, さんてんいちいち is 3.11)."""
    if not s.startswith("てん", j):
        return None
    k, out = j + 2, ""
    while True:
        hit = next(((w, d) for w, d in DECIMAL_DIGITS if s.startswith(w, k) and _free(s, k + len(w))), None)
        if not hit:
            break
        k += len(hit[0])
        out += hit[1]
    if len(out) >= 2 or (out and s[j + 2:k] != "に"):
        return k, out
    return None


def _bare_ok(s, i, j, kind, n):
    """A numeral without a counter: before a particle, punctuation or the end. A one-part numeral (に, さん, ご, じゅう)
    also needs a particle, a non-kana character or the start before it, not a kanji when it is a digit (東京には,
    田中さんが, みなさんの), and no counted kana number right after it (週ににかい is 週に + にかい)."""
    if kind in ("dg", "ug") or not BARE_AFTER.match(s, j):
        return False
    if n > 1:
        return True
    p = s[i - 1] if i else ""
    if not (p in PARTICLE_BEFORE or s[:i].endswith(("から", "まで", "より", "って", "かける")) or not HIRAGANA.match(p)):
        return False
    if kind in ("d", "zero") and re.match(r"[㐀-䶿一-鿿々]", p):
        return False
    nxt = _kana_token(s, j) if j < len(s) and KANA_START.match(s[j]) else None
    return not (nxt and nxt[2])


def _kana_token(s, i):
    """(end, value, written counter) of a kana number at s[i], or None. For each reading of the numeral, longest first:
    a decimal part, a fixed ending (じゅう + よっか), a counter, a katakana counter or unit, else no counter."""
    for w in NATIVE_ORDER:
        if s.startswith(w, i) and _free(s, i + len(w)) and _native_ok(s, i, w):
            v, written = NATIVE[w]
            return i + len(w), Decimal(v), written
    for j, v, kind, n in _numeral_stops(s, i):
        if kind not in ("dg", "ug"):
            dec = _decimal(s, j)
            if dec:
                return dec[0], Decimal(f"{v}.{dec[1]}"), ""
        if kind in ("u", "big"):
            for w in ENDINGS_ORDER:
                if s.startswith(w, j) and _free(s, j + len(w), COUNTER_NO_SPLIT):
                    return j + len(w), Decimal(v + ENDINGS[w][0]), ENDINGS[w][1]
        c = _counter_at(s, j, kind)
        if c:
            return c[0], Decimal(v), c[1]
        if KATA_WORD.match(s, j) and not s.startswith("ゼロ", j):
            return j, Decimal(v), ""
        if _bare_ok(s, i, j, kind, n):
            return j, Decimal(v), ""
    return None


def kana_numbers(text):
    """Kana numbers as spoken() writes them, and the fixed kana counters, back to digits: さんぼん -> 3本,
    にじゅうさんじよんじゅうごふん -> 23時45分, ろくじゅっパーセント -> 60パーセント, ついたち -> 1日. A kana word that
    reads like a number is read as one too (にほん 2本, くじ 9時): harmless on the transcript side of Q-NUM, where an
    extra number never rejects a take."""
    out, i = [], 0
    while i < len(text):
        after_number = i and (text[i - 1].isdigit() or text[i - 1] in KNUM + "万億兆")    # 3に, 三に: a particle
        tok = _kana_token(text, i) if KANA_START.match(text[i]) and not after_number else None
        if tok:
            end, v, written = tok
            out.append(_canon(v) + written)
            i = end
        else:
            out.append(text[i])
            i += 1
    return "".join(out)


# ---------------------------------------------------------------- v1: katakana readings of Latin terms
TERMS_SCHEMA = "galatea.voice-distill.ja-terms/1"
TERMS_FILE = HERE / "ja_terms.json"
TERM_READING = re.compile(r"[ァ-ヺー・]+")


def load_terms(path=TERMS_FILE):
    """{Latin term: primary katakana reading} from a ja_terms file, each entry checked."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if data.get("schema") != TERMS_SCHEMA or not isinstance(data.get("terms"), dict):
        raise ValueError(f"{path}: not a {TERMS_SCHEMA} file")
    out = {}
    for key, e in data["terms"].items():
        reading = e.get("primary") if isinstance(e, dict) else None
        if not re.search(r"[A-Za-z]", key) or not isinstance(reading, str) or not TERM_READING.fullmatch(reading):
            raise ValueError(f"{path}: {key!r} needs Latin letters and a katakana primary reading")
        out[key] = reading
    return out


@functools.lru_cache(maxsize=None)
def _term_table(path):
    terms = load_terms(path)
    order = sorted(terms, key=lambda k: (-len(k), k))
    # whole words: not inside snake_case or a longer word, not a file extension (x.json) or part of a hyphenated or
    # dotted name (GPT-4, ssh-key is its own entry, config.yaml)
    edge = (r"(?<![A-Za-z0-9_])(?<![A-Za-z0-9_][.．\-])", r"(?![A-Za-z0-9_]|[.．\-][A-Za-z0-9_])")
    return terms, ([(k, re.compile(edge[0] + re.escape(k) + edge[1])) for k in order],
                   [(k, re.compile(edge[0] + re.escape(k) + edge[1], re.I)) for k in order])


def katakana_terms(text, path=TERMS_FILE):
    """Latin terms of ja_terms -> primary katakana reading (module docstring); other Latin words unchanged."""
    terms, passes = _term_table(str(path))
    taken = [(m.start(), m.end(), None) for m in TAG.finditer(text)]     # tags stay as they are
    for patterns in passes:                       # exact case first, then any case; longest key first in each
        for key, pat in patterns:
            for m in pat.finditer(text):
                s = m.start()
                if terms[key].startswith("ドット") and s and text[s - 1] in ".．":
                    s -= 1                         # .env -> ドットエンブ: the reading already says the dot
                if all(m.end() <= a or s >= b for a, b, _ in taken):
                    taken.append((s, m.end(), key))
    out, pos = [], 0
    for s, e, key in sorted(taken, key=lambda x: x[:2]):
        if key is not None:
            out += [text[pos:s], terms[key]]
            pos = e
    out.append(text[pos:])
    return "".join(out)


# ---------------------------------------------------------------- numeral values (Q-NUM)
KANJI_DIGIT = {"〇": 0, "零": 0, "一": 1, "二": 2, "三": 3, "四": 4, "五": 5, "六": 6, "七": 7, "八": 8, "九": 9}
SMALL_UNIT = {"十": 10, "百": 100, "千": 1000}
BIG_UNIT = {"万": 10 ** 4, "億": 10 ** 8, "兆": 10 ** 12}
# the fixed kana counters QC Q2 strips (qc_ja.strip_numerals); kana_numbers() reads these and spoken()'s readings
KANA_NUMBERS = {"ついたち": "1日", "ふつか": "2日", "みっか": "3日", "よっか": "4日", "むいか": "6日", "ここのか": "9日",
                "とおか": "10日", "はつか": "20日", "ひとり": "1人", "ふたり": "2人", "ひとつ": "1つ", "ふたつ": "2つ",
                "みっつ": "3つ", "よっつ": "4つ", "いつつ": "5つ", "むっつ": "6つ", "ななつ": "7つ", "やっつ": "8つ",
                "ここのつ": "9つ"}
# いつか (someday), なのか (is it?), ようか (shall we?) and とお are left out: too often not numbers
LEXICAL = ("一緒", "一番", "一応", "一旦", "一度", "一体", "一気", "一生", "一般", "一部", "一方", "一切", "一瞬", "一致",
           "一言", "一息", "一通り", "一歩", "一定", "一律", "一斉", "一段", "一層", "一安心", "一面", "一環", "一筋",
           "一目", "一休み", "唯一", "統一", "万一", "万が一", "同一", "単一", "均一", "二度と", "二の次", "五分五分",
           "万全", "千差万別", "十人十色", "一人一人", "一人ひとり")
KNUM = "〇零一二三四五六七八九十百千"
NOT_AFTER_NUMERAL = r"(?<![\d" + KNUM + r"])"
JUUBUN_MINUTES = re.compile(NOT_AFTER_NUMERAL + r"十分(?=後|前|間|程|位|以|経|遅|待|おき|くらい|ぐらい|ほど|かかる|かかっ|で[着終]|しか)")
JUUBUN_ENOUGH = re.compile(NOT_AFTER_NUMERAL + r"十分(?![\d〇一二三四五六七八九])")
ICHIJI_CLOCK = re.compile(NOT_AFTER_NUMERAL + r"一時(?=から|まで|に|半|頃|ごろ|過ぎ|すぎ|前|ちょうど|です|だ|[\d〇一二三四五六七八九十]+分)")
ICHIJI_LEXICAL = re.compile(NOT_AFTER_NUMERAL + r"一時(?![\d〇一二三四五六七八九十間])")    # 一時間 is one hour
NUM_RUN = re.compile(r"(?:\d+(?:\.\d+)?|[" + KNUM + r"万億兆])+")
SCI_TOKEN = re.compile(r"(?:(?P<m>\d+(?:\.\d+)?|[" + KNUM + r"]+)\s*(?:かける|掛ける|×|✕|x|X|\*)\s*)?"
                       r"(?:10|十)の(?P<s>マイナス|プラス|-|−|\+)?(?P<e>\d+|[" + KNUM + r"]+)乗")
PLACEHOLDER = "◇"


def _canon(d):
    s = format(d.normalize(), "f")
    return s if "." not in s else s.rstrip("0").rstrip(".")


def _segment_value(seg):
    """Value of a run below 10000 written in digits, kanji or both (2千5百, 二千八百, 二〇二六, 1.5)."""
    if re.fullmatch(r"\d+(?:\.\d+)?", seg):
        return Decimal(seg)
    total, coef = Decimal(0), None
    i = 0
    while i < len(seg):
        m = re.match(r"\d+(?:\.\d+)?", seg[i:])
        if m:
            coef = Decimal(m.group(0)) if coef is None else coef * 10 ** len(m.group(0)) + Decimal(m.group(0))
            i += len(m.group(0))
            continue
        ch = seg[i]
        if ch in KANJI_DIGIT:
            coef = Decimal(KANJI_DIGIT[ch]) if coef is None else coef * 10 + KANJI_DIGIT[ch]
        elif ch in SMALL_UNIT:
            total += (coef if coef is not None else 1) * SMALL_UNIT[ch]
            coef = None
        else:
            raise ValueError(seg)
        i += 1
    return total + (coef or 0)


def run_value(run):
    """Value of one numeral run (digits, kanji numerals and 万/億/兆 in any mix); None if it is not a number."""
    total, seg = Decimal(0), ""
    try:
        for ch in run:
            if ch in BIG_UNIT:
                total += (_segment_value(seg) if seg else Decimal(1)) * BIG_UNIT[ch]
                seg = ""
            else:
                seg += ch
        if seg:
            total += _segment_value(seg)
    except (ValueError, InvalidOperation):
        return None
    return total


def numeral_values(text, digits_only=False):
    """Numbers of a text in order, as canonical strings (see the module docstring). Kana numbers (kana_numbers) count
    wherever they occur (so 食べよっか holds a 4: harmless on the transcript side, where an extra number never rejects a
    take, while a missed one such as もうひとつ or このふたり would). digits_only=True keeps only the numbers written with
    Arabic digits (the source side of Q-NUM-ja: the corpus writes quantities in digits, and its kanji numbers are fixed
    words such as 一緒, 一杯, 二十歳 or 千葉)."""
    t = normalize(text)
    if not digits_only:
        t = kana_numbers(t)
    t = re.sub(r"(\d+|[" + KNUM + r"]+)時間半", lambda m: f"{m.group(1)}.5時間" if m.group(1).isdigit()
               else f"{run_value(m.group(1))}.5時間", t)
    t = re.sub(r"時半", "時30分", t)
    t = JUUBUN_MINUTES.sub("10分", t)
    t = ICHIJI_CLOCK.sub("1時", t)
    for w in sorted(LEXICAL, key=len, reverse=True):
        t = t.replace(w, PLACEHOLDER * len(w))
    t = JUUBUN_ENOUGH.sub(PLACEHOLDER * 2, t)          # 十分 = enough (三十分 is 30 minutes and stays)
    t = ICHIJI_LEXICAL.sub(PLACEHOLDER * 2, t)         # 一時的, 一時停止
    found = []
    for m in SCI_TOKEN.finditer(t):
        mant = run_value(m.group("m")) if m.group("m") else Decimal(1)
        exp = run_value(m.group("e"))
        if mant is None or exp is None or (digits_only and not m.group("e").isdigit()):
            continue
        sign = "-" if m.group("s") in ("マイナス", "-", "−") else ""
        found.append((m.start(), f"e:{_canon(mant)}:{sign}{_canon(exp)}"))
        t = t[:m.start()] + PLACEHOLDER * (m.end() - m.start()) + t[m.end():]
    for m in NUM_RUN.finditer(t):
        run = m.group(0)
        before, after = t[:m.start()], t[m.end():]
        if re.search(r"[A-Za-z]-?$", before) or re.match(r"[A-Za-z]", after):
            continue                                  # GPT-4, v1.7, 1.7B, 3D: names, not quantities
        if not re.search(r"[\d" + KNUM + r"]", run):
            continue                                  # a bare 万 or 億 inside a word
        if digits_only and not re.search(r"\d", run):
            continue
        v = run_value(run)
        if v is None:
            continue
        if before.endswith("マイナス"):
            v = -v
        found.append((m.start(), _canon(v)))
    return [v for _, v in sorted(found)]


def kanji_number(n):
    """1..9999 in kanji numerals (12 -> 十二, 1280 -> 千二百八十)."""
    digits, out = "〇一二三四五六七八九", ""
    for unit, ch in ((1000, "千"), (100, "百"), (10, "十")):
        q, n = divmod(n, unit)
        if q:
            out += ("" if q == 1 else digits[q]) + ch
    return out + (digits[n] if n else "") or "〇"


def values_cover(source, transcript):
    """Q-NUM-ja (reviews 2026-11-27): every number the source writes in digits must appear in the transcript, read
    whichever way (3本 = 三本 = さんぼん, 10:30 = 10時半); extra numbers the recogniser finds in fixed words (お腹一杯,
    二十歳, 一昨日) do not reject the take. A multiset comparison without order: 3本と5本 against 5本と3本 passes. A digit
    number still missing is also covered by its kanji form before the same counter (1度 = 一度, 10分 = 十分, 1番線 =
    一番線), which the lexical rules would otherwise read as words. Returns (ok, missing values)."""
    import collections
    src = collections.Counter(numeral_values(source, digits_only=True))
    hyp = collections.Counter(numeral_values(transcript))
    missing = sorted((src - hyp).elements())
    if missing:
        norm_src, tr = normalize(source), fold_width(transcript)
        still = []
        for v in missing:
            ok = False
            if re.fullmatch(r"[1-9]\d{0,3}", v):
                for m in re.finditer(rf"(?<![\d.]){v}(?![\d.])([一-龯ぁ-ゖァ-ヺ]{{1,2}})", norm_src):
                    if any(re.search(rf"(?<![\d{KNUM}万億兆]){kanji_number(int(v))}{re.escape(m.group(1)[:k])}", tr)
                           for k in (2, 1)):     # 十分 inside 二十分 is 20, not 10
                        ok = True
                        break
            if not ok:
                still.append(v)
        missing = still
    return not missing, missing


# ---------------------------------------------------------------- self-test
CASES = {
    "学習率は1e-4にしといた。": "学習率は10のマイナス4乗にしといた。",
    "5e-5まで下げる？": "5かける10のマイナス5乗まで下げる？",
    "2.5e-4も試した。": "2.5かける10のマイナス4乗も試した。",
    "10^-4でいいかな。": "10のマイナス4乗でいいかな。",
    "1e3件くらい。": "10の3乗件くらい。",
    "GPT-4e3はそのまま。": "GPT-4e3はそのまま。",
    "1,280枚あった。": "1280枚あった。",
    "締め切りは2026-11-26だよ。": "締め切りは2026年11月26日だよ。",
    "10:30から会議。": "10時30分から会議。",
    "9:05に出る。": "9時5分に出る。",
    "10:00に始めよう。": "10時に始めよう。",
    "11/26（水）が締め切り。": "11月26日（水）が締め切り。",
    "12/1までに出す。": "12月1日までに出す。",
    "3/4のデータで足りる。": "3/4のデータで足りる。",
    "3〜5分かかる。": "3から5分かかる。",
    "2-3日待って。": "2から3日待って。",
    "電話は03-1234-5678だよ。": "電話は03-1234-5678だよ。",
    "外は-5℃だって。": "外はマイナス5度だって。",
    "3 - 5は？": "3 - 5は？",
    "GPUの使用率は40%くらい。": "GPUの使用率は40パーセントくらい。",
    "レイテンシは120msだった。": "レイテンシは120ミリ秒だった。",
    "2.5GBのファイル。": "2.5ギガバイトのファイル。",
    "１２０ｍｓ、ｶﾀｶﾅ。": "120ミリ秒、カタカナ。",
    "3本、6分、8回、4人、7時……": "3本、6分、8回、4人、7時……",
    "v1.7とPython 3.12とGPT-4。": "v1.7とPython 3.12とGPT-4。",
    "えっと……「3D」の話。": "えっと……「3D」の話。",
    "比率は1:10、16:10の画面。": "比率は1:10、16:10の画面。",          # not clock times (review 2026-11-27)
    "20%-30%くらい。": "20パーセントから30パーセントくらい。",
    "3-2で勝った。": "3-2で勝った。",                                # a score, no counter after it
    "2026-11に出す。": "2026年11月に出す。",
    "第3-1節を読む。": "第3-1節を読む。",
    "気温は-5〜-3℃。": "気温はマイナス5からマイナス3度。",
    # second review 2026-11-27: ratios, scores and timestamps stay; signed ranges in one pass; clock ranges
    "比率を1:10にする。": "比率を1:10にする。",
    "16:10に対応してるモニター。": "16:10に対応してるモニター。",
    "1:10に薄めて使う。": "1:10に薄めて使う。",
    "縮尺は1:50前後。": "縮尺は1:50前後。",
    "動画の2:30から見て。": "動画の2:30から見て。",
    "スコアは21:19に。": "スコアは21:19に。",
    "10:30〜11:00に来て。": "10時30分から11時に来て。",
    "待ち合わせは10:30だよ。": "待ち合わせは10時30分だよ。",
    "気温は-5〜3℃。": "気温はマイナス5から3度。",
    "-5%〜-3%くらい。": "マイナス5パーセントからマイナス3パーセントくらい。",
    "1024-8は1016。": "1024-8は1016。",
    "ISO 8601-1の話。": "ISO 8601-1の話。",
    "2026-1Qの予定。": "2026-1Qの予定。",
}
SPOKEN_CASES = {        # v1 (spoken); the pilot's E pairs and the counter tables are in test_ja_numnorm.py
    "23時45分か、あと1本だけ。": "にじゅうさんじよんじゅうごふんか、あといっぽんだけ。",
    "5回中3回は通った。": "ごかい中さんかいは通った。",
    "2月3日の23時までに出せる？": "にがつみっかのにじゅうさんじまでに出せる？",
    "15時に3人で詰めよう。": "じゅうごじにさんにんで詰めよう。",
    "全体の60%は終わった。": "全体のろくじゅっパーセントは終わった。",
    "GPUの使用率は40%くらい。": "GPUの使用率はよんじゅっパーセントくらい。",
    "Pythonの版は3.11で合っていますか。": "Pythonの版は3.11で合っていますか。",
    "10:30から会議。": "じゅうじさんじゅっぷんから会議。",
    "4時、7時、9時、0時に起きる。": "よじ、しちじ、くじ、れいじに起きる。",
    "3階と1階と6階。": "さんがいといっかいとろっかい。",
    "batch_sizeを16にした。": "batch_sizeをじゅうろくにした。",
    "max_lenを128から256に縮めた。": "max_lenをひゃくにじゅうはちからにひゃくごじゅうろくに縮めた。",
    "学習率は1e-4にしといた。": "学習率はじゅうのマイナスよんじょうにしといた。",
    "v1.7とPython 3.12とGPT-4と1.7B。": "v1.7とPython 3.12とGPT-4と1.7B。",
    "電話は03-1234-5678、比率は1:10。": "電話は03-1234-5678、比率は1:10。",
    "3/4のデータと3分の1。": "3/4のデータと3分の1。",
    "1日に出す。": "1日に出す。",
    "11月1日に出す。": "じゅういちがつついたちに出す。",
    "1日で終わる。": "いちにちで終わる。",
    "8月12日と14日と24日。": "はちがつじゅうににちとじゅうよっかとにじゅうよっか。",
    "20歳と8歳。": "はたちとはっさい。",
    "3箱と8桁。": "3箱と8桁。",
    "東京に16人いる。": "東京に16人いる。",
}
VALUE_SAME = [
    ("学習率は1e-4", "学習率は10のマイナス4乗", "学習率は十のマイナス四乗", "学習率は10の-4乗", "学習率は10^-4",
     "学習率はじゅうのマイナスよんじょう"),
    ("1,280枚", "千二百八十枚", "1280枚", "せんにひゃくはちじゅうまい"),
    ("10:30から", "10時半から", "10時30分から", "十時三十分から", "じゅうじはんから", "じゅうじさんじゅっぷんから"),
    ("1日に出す", "ついたちに出す", "一日に出す"),
    ("3本", "三本", "さんぼん"),
    ("十分後に", "10分後に", "じゅっぷん後に", "じっぷん後に"),
    ("1時間半", "1.5時間", "いちじかんはん"),
    ("二〇二六年", "2026年", "にせんにじゅうろくねん"),
    ("3万2千", "32000", "三万二千", "さんまんにせんえん"),
    ("-5℃", "マイナス5度", "マイナスごど"),
    ("40%", "40パーセント", "四十パーセント", "よんじゅっパーセント"),
    ("5かける10のマイナス5乗", "5e-5", "五かける十のマイナス五乗", "ごかけるじゅうのマイナスごじょう"),
    ("23時45分", "にじゅうさんじよんじゅうごふん"),
    ("2月3日", "にがつみっか"),
    ("14日と24日", "じゅうよっかとにじゅうよっか"),
    ("4時と7時と9時", "よじとしちじとくじ"),
    ("8分", "はっぷん", "はちふん"),
    ("600回", "ろっぴゃっかい"),
    ("3.11で", "さんてんいちいちで"),
    ("20歳", "はたち"),
]
VALUE_EXPECT = {
    "学習率は1e-4": ["e:1:-4"], "5e-5": ["e:5:-5"], "1,280枚": ["1280"], "10:30から": ["10", "30"],
    "一緒に行こう。": [], "一番いいやつ。": [], "十分だよ。": [], "十分後に": ["10"], "GPT-4を使う": [],
    "v1.7にした": [], "1.7Bのモデル": [], "ふたりで": ["2"], "3万2千": ["32000"], "1時間半": ["1.5"],
    "一時停止した": [], "一時から": ["1"], "3分の1": ["3", "1"],
    "東京には行かない。": [], "田中さんが来た。": [], "みなさんの分。": [], "じゅうぶんだよ。": [], "ごめんなさい。": [],
    "じゅうにした": ["10"], "じゅうにのまま": ["12"], "ごじゃなくてはちだった": ["5", "8"], "週ににかい": ["2"],
    "にいちまい": ["1"], "にじって": ["2"],
}
VALUE_DIFFER = [("学習率は1e-4", "学習率は10の4乗"), ("5e-5", "1e-5"), ("3本", "4本"), ("10時30分", "10時40分"),
                ("3本", "よんほん"), ("23時", "にじゅうよじ")]


def self_test():
    bad = 0
    for src, want in CASES.items():
        got = normalize(src)
        ok = got == want and normalize(got) == got
        bad += not ok
        print(("OK  " if ok else "BAD ") + got + ("" if ok else f"   (want {want})"))
    for src, want in SPOKEN_CASES.items():
        got = spoken(src)
        ok = got == want and spoken(got) == got and numeral_values(got) == numeral_values(src)
        bad += not ok
        print(("OK  " if ok else "BAD ") + got + ("" if ok else f"   (want {want})"))
    for group in VALUE_SAME:
        vals = [numeral_values(x) for x in group]
        ok = all(v == vals[0] for v in vals) and vals[0]
        bad += not ok
        print(("OK  " if ok else "BAD ") + " = ".join(group) + f" -> {vals[0]}" + ("" if ok else f"   {vals}"))
    for src, want in VALUE_EXPECT.items():
        got = numeral_values(src)
        ok = got == want
        bad += not ok
        print(("OK  " if ok else "BAD ") + f"{src} -> {got}" + ("" if ok else f"   (want {want})"))
    for a, b in VALUE_DIFFER:
        ok = numeral_values(a) != numeral_values(b)
        bad += not ok
        print(("OK  " if ok else "BAD ") + f"{a} != {b}")
    for src, hyp, want in COVER:
        ok = values_cover(src, hyp)[0] == want
        bad += not ok
        print(("OK  " if ok else "BAD ") + f"cover {src} | {hyp} -> {values_cover(src, hyp)}")
    return bad


COVER = [("先に食べよっか。", "先に食べようか。", True), ("お腹いっぱい。", "お腹一杯。", True), ("3本ある。", "三本ある。", True),
         ("3本ある。", "4本ある。", False), ("10:30から会議。", "10時半から会議。", True), ("はたちになった。", "二十歳になった。", True),
         ("ひとりごとが多い。", "独り言が多い。", True), ("学習率は1e-4。", "学習率は10の4乗。", False),
         # second review 2026-11-27: kana numbers after particles; kanji before the same counter; order is free
         ("もう1つある。", "もうひとつある。", True), ("コーヒーを2つ頼みたい。", "コーヒーをふたつ頼みたい。", True),
         ("この2人が。", "このふたりが。", True), ("1人だ。", "ひとりだ。", True), ("1つ目。", "ひとつめ。", True),
         ("1つある。", "ふたつある。", False), ("1時間かかる。", "一時間かかる。", True), ("外は1℃。", "外は一度。", True),
         ("10分だけ。", "十分だけ。", True), ("1番線。", "一番線。", True), ("10分だけ。", "二十分だけ。", False),
         ("3本と5本。", "5本と3本。", True),
         # v1: the transcript in the spoken form's kana
         ("あと3本だけ。", "あとさんぼんだけ。", True), ("23時45分か。", "にじゅうさんじよんじゅうごふんか。", True),
         ("23時45分か。", "にじゅうさんじよんじゅっぷんか。", False), ("60%は終わった。", "ろくじゅっパーセントは終わった。", True)]


if __name__ == "__main__":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except (AttributeError, ValueError):
        pass
    args = sys.argv[1:]
    if args == ["--self-test"]:
        sys.exit(1 if self_test() else 0)
    if args[:1] == ["--values"]:
        print(numeral_values(" ".join(args[1:])))
    elif args[:1] == ["--notation"]:
        print(normalize(" ".join(args[1:])))
    elif args[:1] == ["--terms"]:
        print(katakana_terms(spoken(" ".join(args[1:]))))
    else:
        print(spoken(" ".join(args)))
