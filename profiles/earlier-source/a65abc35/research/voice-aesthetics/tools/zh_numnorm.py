"""Spoken-form number normalisation for Chinese TTS input, plus a numeral check for ASR QC (stdlib only).

User 2026-11-22: 「延迟大概 120 毫秒」 came out garbled. Every TTS input line passes normalize() so the model reads
numbers in natural spoken Chinese; the displayed corpus text is unchanged. For QC, numeral_spans() of the source
and of the ASR transcript (both normalised) must match exactly, otherwise the line is a hard reject.

Rules (in order): on lines with Chinese, scientific notation first (user 2026-11-26: 1e-4 was read as 一亿发四):
1e-4 -> 十的负四次方, 5e-5 -> 五乘十的负五次方, 2.5e-4 -> 二点五乘十的负四次方, 10^-4 -> 十的负四次方, and 的-4 -> 的负4
(model names such as GPT-4e3 stay; pure English lines are left alone); then thousands separators dropped;
NN% -> 百分之…; 4-digit + 年 -> digit by digit; decimals -> …点…;
integers -> Chinese numerals (两 for a bare 2 before a classifier, and for a leading 2 in 百/千/万);
numbers glued to Latin letters (3D, v1.7, GPT-4, 1.7B) and long digit strings (>8 digits or a leading 0) are left
alone or read digit by digit. Spaces between a converted number and adjacent Chinese are removed.

Language of the line (2026-11-26, lock 1.5.0 draft): normalize(text, lang) takes the line's language. lang "en" (a pure
English line, category pure_en) returns the text unchanged: the teacher and the student read English numbers
natively, and "a 502 again" must not become "a 五百零二 again" (corpus v1.1 S04107). lang "zh" or "zh-en" is the
rule set above. lang None keeps the earlier behaviour byte for byte (QC v1.2 calls it that way on sources and ASR
transcripts, so its verdicts do not change). Japanese never comes here: lang "ja" or any other value raises; route
through tools/textnorm.py. numeral_spans(text, "en") compares digit strings of an English line instead.

usage: python zh_numnorm.py --self-test | python zh_numnorm.py "text"
"""
import re
import sys

DIG = "零一二三四五六七八九"
CLASSIFIERS = set("个条杯页张本位件种次遍天点分秒块元号岁层年月周台套首段句步双根支只盒瓶碗口顿场盘家间所部辆架枚颗粒片份项")
CJK = re.compile(r"[一-鿿]")
NUM = re.compile(r"(?<![A-Za-z0-9.])(\d+(?:\.\d+)?)(%?)(?![A-Za-z0-9])")
SCI = re.compile(r"(?<![A-Za-z0-9.])(\d+)(?:\.(\d+))?[eE]([-+]?)(\d+)(?![A-Za-z0-9]|\.\d)")
CARET = re.compile(r"(?<![A-Za-z0-9.])10\^([-+]?)(\d+)(?![A-Za-z0-9]|\.\d)")
MODEL_NAME_BEFORE = re.compile(r"[A-Za-z]-$")


def _below_10000(n):
    parts, pending, started = [], False, False
    for d, name in zip((n // 1000, n // 100 % 10, n // 10 % 10, n % 10), ("千", "百", "十", "")):
        if d == 0:
            pending = pending or started
            continue
        if pending:
            parts.append("零")
            pending = False
        parts.append("十" if (name == "十" and d == 1 and not started) else DIG[d] + name)
        started = True
    return "".join(parts)


def int_to_zh(n):
    if n == 0:
        return "零"
    if n >= 100000000:
        return "".join(DIG[int(c)] for c in str(n))
    hi, lo = divmod(n, 10000)
    s = (_below_10000(hi) + "万" + ("零" if 0 < lo < 1000 else "") + _below_10000(lo)) if hi else _below_10000(lo)
    if s.startswith("二") and len(s) > 1 and s[1] in "百千万":
        s = "两" + s[1:]
    return s


def _convert(digits, frac, pct, before, after):
    if pct:
        body = int_to_zh(int(digits)) + (("点" + "".join(DIG[int(c)] for c in frac)) if frac else "")
        return "百分之" + body
    if not frac and len(digits) == 4 and after.lstrip().startswith("年"):
        return "".join(DIG[int(c)] for c in digits)
    if len(digits) > 8 or (len(digits) > 1 and digits[0] == "0"):
        return "".join(DIG[int(c)] for c in digits)
    if frac:
        return int_to_zh(int(digits)) + "点" + "".join(DIG[int(c)] for c in frac)
    n = int(digits)
    nxt = after.lstrip()[:1]
    if n == 2 and nxt in CLASSIFIERS and not before.rstrip().endswith("第"):
        return "两"
    return int_to_zh(n)


def _power(sign, exp):
    return "十的" + ("负" if sign == "-" else "") + int_to_zh(int(exp)) + "次方"


def _sci(m):
    digits, frac, sign, exp = m.group(1), m.group(2), m.group(3), m.group(4)
    head = "" if (digits == "1" and not frac) else (
        int_to_zh(int(digits)) + ("点" + "".join(DIG[int(c)] for c in frac) if frac else "") + "乘")
    return head + _power(sign, exp)


def _sub_spaced(pattern, conv, text):
    """Replace every match with conv(match); drop one space between the result and adjacent Chinese.
    A match right after a letter and a hyphen (GPT-4e3, resnet-1e3) is a model name and stays as written."""
    out, pos = [], 0
    for m in pattern.finditer(text):
        if MODEL_NAME_BEFORE.search(text[:m.start()]):
            continue
        seg = text[pos:m.start()]
        if seg.endswith(" ") and seg.rstrip()[-1:] and CJK.match(seg.rstrip()[-1]):
            seg = seg.rstrip(" ")
        out += [seg, conv(m)]
        pos = m.end()
        if text[pos:pos + 1] == " " and CJK.match(text[pos + 1:pos + 2] or "x"):
            pos += 1
    out.append(text[pos:])
    return "".join(out)


LANGS = (None, "zh", "zh-en", "en")


def _check_lang(lang):
    if lang not in LANGS:
        raise ValueError(f"zh_numnorm handles zh, zh-en and en lines only, not {lang!r}; "
                         "route Japanese through tools/textnorm.py (ja_numnorm)")


def normalize(text, lang=None):
    _check_lang(lang)
    if lang == "en":                           # pure English line: digits stay as written
        return text
    if CJK.search(text):                       # scientific notation first, so 1e-4,100 keeps its comma
        text = _sub_spaced(SCI, _sci, text)
        text = _sub_spaced(CARET, lambda m: _power(m.group(1), m.group(2)), text)
        text = re.sub(r"(?<=的)-(?=\d)", "负", text)      # ASR writes 10的-4次方
    text = re.sub(r"(?<=\d),(?=\d{3}(?!\d))", "", text)
    out, pos = [], 0
    for m in NUM.finditer(text):
        whole, pct = m.group(1), m.group(2)
        digits, _, frac = whole.partition(".")
        before, after = text[:m.start()], text[m.end():]
        if re.search(r"[A-Za-z]-$", before):   # model names such as GPT-4 stay as written
            continue
        zh = _convert(digits, frac, pct, before, after)
        seg = text[pos:m.start()]
        if seg.endswith(" ") and seg.rstrip()[-1:] and CJK.match(seg.rstrip()[-1]):
            seg = seg.rstrip(" ")
        out.append(seg)
        out.append(zh)
        pos = m.end()
        if text[pos:pos + 1] == " " and CJK.match(text[pos + 1:pos + 2] or "x"):
            pos += 1
    out.append(text[pos:])
    return "".join(out)


NUMERAL_SPAN = re.compile(r"(?:(?<=的)负)?[零一二两三四五六七八九十百千万点]+(?:乘[零一二两三四五六七八九十百千万点]+)*")
# the sign of an exponent (十的负四次方) and the mantissa (五乘十) stay in the span, so 1e-4 != 1e4 and 5e-5 != 1e-5


EN_NUMBER = re.compile(r"(?<![A-Za-z0-9.])\d+(?:,\d{3})*(?:\.\d+)?(?![A-Za-z0-9])")


def numeral_spans(text, lang=None):
    """Numeral spans of a normalised text, for the ASR hard-reject check (compare source vs transcript).
    lang "en": the digit strings of the line (thousands separators dropped), since English lines keep their digits."""
    _check_lang(lang)
    if lang == "en":
        return [m.group(0).replace(",", "") for m in EN_NUMBER.finditer(text)
                if not re.search(r"[A-Za-z]-$", text[:m.start()])]
    spans = []
    for s in NUMERAL_SPAN.findall(normalize(text)):
        if any(ch in s for ch in "零二两三四五六七八九十百千万") or len(s) > 1:
            spans.append(s.replace("两", "二"))
    return spans


CASES = {
    "这个 2.5 G 的文件下得有点慢，还要十来分钟。": "这个二点五 G 的文件下得有点慢，还要十来分钟。",
    "延迟大概 120 毫秒，基本听不出来。": "延迟大概一百二十毫秒，基本听不出来。",
    "第 37 页那张图，纵坐标的单位好像标错了。": "第三十七页那张图，纵坐标的单位好像标错了。",
    "这个月电费 216 块 5，比上个月多一点。": "这个月电费两百一十六块五，比上个月多一点。",
    "会议改到 10 点 15 了，你还有二十分钟。": "会议改到十点十五了，你还有二十分钟。",
    "一共 1,280 张照片，我按日期分成了 12 个文件夹。": "一共一千二百八十张照片，我按日期分成了十二个文件夹。",
    "这段音频 3 分 20 秒，开 1.5 倍速两分多钟就听完了。": "这段音频三分二十秒，开一点五倍速两分多钟就听完了。",
    "屏幕亮度调到 40% 就够了，晚上不用那么亮。": "屏幕亮度调到百分之四十就够了，晚上不用那么亮。",
    "2026 年就剩最后一个多月了，过得真快。": "二零二六年就剩最后一个多月了，过得真快。",
    "先喝 2 杯水，再看第 2 页。": "先喝两杯水，再看第二页。",
    "1005 和 10500 和 20000": "一千零五和一万零五百和两万",
    "用 GPT-4 跑 3D 模型，v1.7 版本": "用 GPT-4 跑 3D 模型，v1.7 版本",
    "这版 config 里学习率调到 1e-4，你确认下有没有写错。": "这版 config 里学习率调到十的负四次方，你确认下有没有写错。",
    "learning rate 从 1e-4 调到 5e-5 会不会稳一点": "learning rate 从十的负四次方调到五乘十的负五次方会不会稳一点",
    "从 3E-4 改到 2.5e-4，跑 10 个 epoch": "从三乘十的负四次方改到二点五乘十的负四次方，跑十个 epoch",
    "batch 1e3 条": "batch 十的三次方条",
    "版本 v1e3 和 1e-4b 不动": "版本 v1e3 和 1e-4b 不动",
    "学习率 1e-4.": "学习率十的负四次方.",
    "学习率 1.5e-4.": "学习率一点五乘十的负四次方.",
    "学习率 1e-4,100 个": "学习率十的负四次方,一百个",
    "型号 GPT-4e3 和 resnet-1e3 不动": "型号 GPT-4e3 和 resnet-1e3 不动",
    "Set the learning rate to 1e-4.": "Set the learning rate to 1e-4.",
    "学习率 10^-4 试试": "学习率十的负四次方试试",
}


def self_test():
    bad = 0
    for src, want in CASES.items():
        got = normalize(src)
        ok = got == want
        bad += not ok
        print(("OK  " if ok else "BAD ") + got + ("" if ok else f"   (want {want})"))
    assert numeral_spans("延迟大概 120 毫秒") == numeral_spans("延迟大概一百二十毫秒") == ["一百二十"]
    assert numeral_spans("延迟大概 120 毫秒") != numeral_spans("信连两毫秒")
    src = numeral_spans("学习率调到 1e-4")
    for asr in ("学习率调到十的负四次方", "学习率调到10的负4次方", "学习率调到10的-4次方", "学习率调到1e-4",
                "学习率调到1E-4", "学习率调到10^-4"):
        assert numeral_spans(asr) == src == ["十", "负四"], (asr, numeral_spans(asr))
    for wrong in ("学习率调到一亿发四", "学习率调到十的四次方", "学习率调到1e4"):
        assert numeral_spans(wrong) != src, wrong
    assert numeral_spans("从 5e-5 起") == ["五乘十", "负五"] != numeral_spans("从 1e-5 起")
    assert numeral_spans("负一层的车位") == numeral_spans("-1层的车位") == []       # a bare 负 is not an exponent
    en = "The server returned a 502 again, so I restarted it."      # corpus v1.1 S04107, lang en
    assert normalize(en, "en") == en and normalize(en) != en         # lang None keeps the earlier behaviour
    assert numeral_spans(en, "en") == numeral_spans("the server returned a 502 again", "en") == ["502"]
    assert numeral_spans("1,280 rows on GPT-4", "en") == ["1280"]
    for bad_lang in ("ja", "jp", ""):
        try:
            normalize("3本", bad_lang)
        except ValueError:
            continue
        raise AssertionError(f"lang {bad_lang!r} must raise")
    print("numeral_spans check OK")
    return bad


if __name__ == "__main__":
    if sys.argv[1:] == ["--self-test"]:
        sys.exit(1 if self_test() else 0)
    if sys.argv[1:2] == ["--lang"]:
        print(normalize(" ".join(sys.argv[3:]), sys.argv[2]))
    else:
        print(normalize(" ".join(sys.argv[1:])))
