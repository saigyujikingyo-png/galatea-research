#!/usr/bin/env python3
"""Experiment harness (not project code): register vector of Chinese chat replies (2026-11-01, "register economy").

Languages (user, 2026-11-01: the companion must master Chinese, English and Japanese): each reply is classified zh / ja / en
by script, lengths are characters for zh/ja and words for en, and each language has its own markers (zh: particles,
doublets, jieba POS scores; ja: polite vs plain utterance ends, 終助詞, contractions, keigo; en: contractions,
discourse markers, formal connectives). Keys that do not apply to a reply's language are None.
For every reply (with the partner's preceding message when known) it computes:
  chars, len_ratio (reply / partner chars), sentences, mean_sentence_chars,
  terminal_punct (share of segments ending in 。！？), particles_per100 (sentence-final 语气词),
  pronouns_per100, nin_per100 (您, deference), service (any service-stance formula), written_per100 / colloquial_per100
  (heuristic marker lists), lists (≥2 list lines), markdown (headings/bold), question_back (last segment asks back),
  doublet_formality (per group: formal share of colloquial/formal doublet hits, 冯胜利-style 正式度),
  emoji_per100, f_score (Heylighen & Dewaele formality: (N + A + P - R - V - D - I + 100) / 2 over word-class %, from
  jieba POS; Chinese has no articles), lexical_density ((n + v + a + d) / words).
Per group it reports medians/means/rates and the Spearman correlation between partner and reply length (accommodation),
plus a compact breakdown by category (probe cat, training-row cat or PV1 unit) when a group has several.
Marker lists are heuristics; the POS-based scores depend on jieba's tagger. Synthetic or experiment data only.
usage: register_metrics.py --group NAME=PATH:FORMAT [...] [--probes probes.json] [--out report.json]
  FORMAT eval      exp5 eval rows {cond, kind, id, mode, content}; probe rows, thinking off; partner = probe prompt
  FORMAT messages  training rows {messages}; every assistant turn with "train" != false; partner = previous user turn
  FORMAT pv1       PV1 candidates {scenario, final}; partner = last scenario user turn
"""
import argparse
import collections
import json
import math
import re
import statistics as st
import sys

import jieba
import jieba.posseg as pseg

jieba.setLogLevel(60)

SEG = re.compile(r"[^。！？!?；;…\n]+[。！？!?；;…]*")
TERMINAL = re.compile(r"[。！？!?]$")
PARTICLE = re.compile(r"(?:[啊呀吧呢嘛哈呗啦嗯哦噢诶哎欸喔咯哟嘿咧嘞]|(?<![什怎那这多要])么)(?=[\s，,。！？!?~～…）)]|$)")
PRONOUN = re.compile(r"[我你他她它咱俺您]")
SERVICE = re.compile(r"有什么(可以|能|需要)(我)?帮|很高兴(为|能|帮)|希望(这|以上|我的回答|这些)?(些)?(能)?(对你|对您)?有(所)?帮助|"
                     r"如果(你|您)(还)?有(其他|别的|任何)?(问题|需要)|随时(告诉|问|找|联系)我|为(您|你)服务|请问(您|你)|不客气|"
                     r"祝(你|您).{0,6}(愉快|顺利|开心|好运)|以下是|总(而言)?之|综上")
WRITTEN = re.compile(r"进行|予以|加以|鉴于|因此|然而|此外|与此同时|从而|以便|值得注意的是|之所以|诸如|故而|亦|乃至|若干|是否|如下")
COLLOQUIAL = re.compile(r"挺|蛮|啥|咋|咱|俺|甭|得了|算了|哈哈|嘿嘿|嗯嗯|哎呀|哇|诶|欸|好家伙|离谱|靠谱|绝了|无语|贼(?=[好多快])|整挺好|行吧|好吧|对吧|是吧")
# colloquial / written-formal doublets (冯胜利's register grammar, pairs as listed by 阎玲 2018, plus common textbook
# pairs): the share of formal variants among all doublet hits is a 正式度 index that needs no POS tagger
DOUBLETS = [(c, f) for c, f in (
    (r"慢慢", r"逐步|逐渐"), (r"从头到尾", r"始终"), (r"干嘛", r"何必"), (r"时间长了", r"久而久之"), (r"要不然|要不", r"否则"),
    (r"那个时候|那时候", r"彼时|当初"), (r"买东西", r"购物"), (r"好像", r"似乎"), (r"没(有)?办法", r"无法"),
    (r"第一次", r"首次|初次"), (r"甭", r"不宜"), (r"已经", r"已(?!经)"), (r"曾经", r"曾(?!经)"), (r"怎么", r"如何"),
    (r"这样", r"如此"), (r"马上", r"立即"), (r"现在", r"目前|当前"), (r"因为", r"由于"), (r"所以", r"因此|因而"),
    (r"可是", r"然而"), (r"告诉", r"告知"), (r"觉得", r"认为"))]
DOUBLE_C = re.compile("|".join(c for c, _ in DOUBLETS))
DOUBLE_F = re.compile("|".join(f for _, f in DOUBLETS))
LIST_LINE = re.compile(r"^\s*([-*•]|\d+[.、)])\s*", re.M)
MARKDOWN = re.compile(r"^\s*#{1,6}\s|\*\*[^*]+\*\*", re.M)
EMOJI = re.compile("[\U0001F300-\U0001FAFF☀-➿]|[~～]|[（(][^)）]{0,6}[)）]")

# Japanese (2026-11-01, user: the companion must master zh/en/ja): speech level at utterance ends, sentence-final
# particles, contractions, keigo, service formulas. Marker lists, no tagger; plain = any kana-bearing end that is not polite
JA_KANA = re.compile(r"[぀-ヿ]")
JA_TRAIL = re.compile(r"(?:[\s。！？!?、…～〜ー♪（）()「」『』\U0001F300-\U0001FAFF]+|よね|ね|よ|な|わ|さ|ぞ|ぜ)+$")
JA_POLITE_END = re.compile(r"(です|ます|でした|ました|ません|ませんでした|でしょう|ましょう|ください|ございます|ませんか|ですか|ますか)$")
JA_SFP = re.compile(r"(よね|ね|よ|な|さ|わ|ぞ|ぜ|かな|っけ|じゃん|の)(?=[\s。！？!?、…～〜♪]|$)")
JA_CONTRACT = re.compile(r"ちゃ[うっ]|じゃ[うっ]|ちゃいけ|なきゃ|なくちゃ|てる|てた|てない|とく|っていう|んだ|んで|じゃん")
JA_KEIGO = re.compile(r"いらっしゃ|おっしゃ|召し上が|ご覧に|申し上げ|申します|いたします|させていただ|ございます|拝見|伺[いう]|存じ")
JA_SERVICE = re.compile(r"お手伝い|お気軽に|何かございましたら|ご不明な点|お役に立て|お困りの|ご質問|いかがでしょうか|お問い合わせ")
JA_COLLOQUIAL = re.compile(r"やばい|マジ|めっちゃ|なんか|ちょっと|うん|へー|そっか|だよね|かも|ていうか|すげ|まあ|えー|ほんと")
JA_FORMAL = re.compile(r"しかしながら|したがって|さらに|なお、|以上|については|に関して|において|ため、|ことができ")
JA_PRONOUN = re.compile(r"私|僕|俺|あたし|うち|あなた|君|お前|あんた")
# English: contractions, discourse markers, formal connectives, service formulas; length in words
EN_WORD = re.compile(r"[A-Za-z]+(?:['’][A-Za-z]+)?")
EN_SEG = re.compile(r"[^.!?\n]+[.!?]*")
EN_CONTRACT = re.compile(r"\b\w+['’](?:m|re|s|ve|ll|d)\b|n['’]t\b", re.I)
EN_COLLOQUIAL = re.compile(r"\b(?:yeah|yep|yup|nah|nope|oh|ah|hmm+|haha+|lol|lmao|omg|kinda|sorta|gonna|wanna|gotta|dunno|ugh|meh|cool|okay|ok)\b", re.I)
EN_FORMAL = re.compile(r"\b(?:however|therefore|moreover|furthermore|additionally|consequently|thus|hence|nevertheless|in conclusion|in summary|overall)\b", re.I)
EN_PRONOUN = re.compile(r"\b(?:i|me|my|you|your|we|us|our)\b", re.I)
EN_SERVICE = re.compile(r"\b(?:i'?d|i would) be (?:happy|glad) to|let me know if|feel free to|is there anything else|hope (?:this|that) helps|great question|i'?m here to help|happy to help|how can i (?:help|assist)|as an ai\b", re.I)
LANG_KEYS = ("particles_per100", "pronouns_per100", "nin_per100", "service", "written_per100", "colloquial_per100",
             "doublet_colloquial", "doublet_formal", "question_back", "f_score", "lexical_density", "ja_polite_end_share",
             "ja_contractions_per100", "ja_keigo_per100", "en_contractions_per100w")


def pos_scores(text):
    words = [(w.word, w.flag) for w in pseg.cut(text) if w.flag != "x" and w.word.strip()]
    if not words:
        return None, None
    n = len(words)

    def pct(pred):
        return 100.0 * sum(1 for _, f in words if pred(f)) / n
    N = pct(lambda f: f.startswith("n") or f == "vn")
    A = pct(lambda f: f.startswith("a") or f == "b")
    P = pct(lambda f: f == "p")
    R = pct(lambda f: f.startswith("r"))
    V = pct(lambda f: f.startswith("v") and f != "vn")
    D = pct(lambda f: f == "d")
    I = pct(lambda f: f in ("e", "o", "y"))
    lexical = sum(1 for _, f in words if f[:1] in ("n", "v", "a") or f == "d") / n
    return (N + A + P - R - V - D - I + 100) / 2, lexical


def lang_of(text):
    """zh / ja / en by script: any real share of kana makes it Japanese; Latin letters alone make it English."""
    kana = len(re.findall(r"[぀-ヿ]", text))
    han = len(re.findall(r"[一-鿿]", text))
    latin = len(re.findall(r"[A-Za-z]", text))
    if kana >= 2 and kana >= 0.1 * (kana + han):
        return "ja"
    if han and han * 3 >= latin:
        return "zh"
    return "en" if latin else "zh"


def units(text, lang):
    """Length unit: characters without whitespace for zh/ja, words for en."""
    return len(EN_WORD.findall(text)) if lang == "en" else len(re.sub(r"\s", "", text))


def vector(reply, partner=None):
    text = reply.strip()
    lang = lang_of(text)
    chars = len(re.sub(r"\s", "", text))
    n = units(text, lang)
    segs = [s.strip() for s in (EN_SEG if lang == "en" else SEG).findall(text) if s.strip()]
    per100 = (lambda k: 100.0 * k / n) if n else (lambda k: 0.0)
    v = dict.fromkeys(LANG_KEYS)
    v.update({
        "lang": lang,
        "chars": chars,
        "units": n,
        "len_ratio": n / max(1, units(partner, lang)) if partner else None,
        "sentences": len(segs),
        "mean_sentence_chars": chars / len(segs) if segs else chars,
        "mean_sentence_units": n / len(segs) if segs else n,
        "terminal_punct": sum(bool(TERMINAL.search(s)) for s in segs) / len(segs) if segs else 0.0,
        "lists": len(LIST_LINE.findall(text)) >= 2,
        "markdown": bool(MARKDOWN.search(text)),
        "emoji_per100": per100(len(EMOJI.findall(text))),
    })
    if lang == "zh":
        f, lex = pos_scores(text)
        v.update({
            "particles_per100": per100(len(PARTICLE.findall(text))),
            "pronouns_per100": per100(len(PRONOUN.findall(text))),
            "nin_per100": per100(text.count("您")),
            "service": bool(SERVICE.search(text)),
            "written_per100": per100(len(WRITTEN.findall(text))),
            "colloquial_per100": per100(len(COLLOQUIAL.findall(text))),
            "doublet_colloquial": len(DOUBLE_C.findall(text)),
            "doublet_formal": len(DOUBLE_F.findall(text)),
            "question_back": bool(segs) and bool(re.search(r"[？?]|吗$|呢$", segs[-1])),
            "f_score": f,
            "lexical_density": lex,
        })
    elif lang == "ja":
        ends = [JA_TRAIL.sub("", s) for s in segs]
        ends = [e for e in ends if JA_KANA.search(e)]
        last = JA_TRAIL.sub("", segs[-1]) if segs else ""
        v.update({
            "ja_polite_end_share": sum(bool(JA_POLITE_END.search(e)) for e in ends) / len(ends) if ends else None,
            "particles_per100": per100(len(JA_SFP.findall(text))),
            "ja_contractions_per100": per100(len(JA_CONTRACT.findall(text))),
            "ja_keigo_per100": per100(len(JA_KEIGO.findall(text))),
            "colloquial_per100": per100(len(JA_COLLOQUIAL.findall(text))),
            "written_per100": per100(len(JA_FORMAL.findall(text))),
            "pronouns_per100": per100(len(JA_PRONOUN.findall(text))),
            "service": bool(JA_SERVICE.search(text)),
            "question_back": bool(segs) and (bool(re.search(r"[？?]", segs[-1])) or bool(re.search(r"(か|の|かな|っけ)$", last))),
        })
    else:
        v.update({
            "en_contractions_per100w": per100(len(EN_CONTRACT.findall(text))),
            "colloquial_per100": per100(len(EN_COLLOQUIAL.findall(text))),
            "written_per100": per100(len(EN_FORMAL.findall(text))),
            "pronouns_per100": per100(len(EN_PRONOUN.findall(text))),
            "service": bool(EN_SERVICE.search(text)),
            "question_back": bool(segs) and segs[-1].rstrip().endswith("?"),
        })
    return v


def rows_eval(path, probes):
    for line in open(path, encoding="utf-8"):
        r = json.loads(line)
        if r.get("kind") == "probe" and r.get("mode", "off") == "off" and r.get("content"):
            yield probes.get(r["id"], (None, None))[0], r["content"], probes.get(r["id"], (None, "?"))[1]


def rows_messages(path):
    for line in open(path, encoding="utf-8"):
        r = json.loads(line)
        msgs = r.get("messages") or []
        for k, m in enumerate(msgs):
            if m.get("role") == "assistant" and m.get("train") is not False and m.get("content"):
                prev = next((x["content"] for x in reversed(msgs[:k]) if x.get("role") == "user"), None)
                yield prev, m["content"], r.get("cat", "?")


def rows_pv1(path):
    for line in open(path, encoding="utf-8"):
        r = json.loads(line)
        if r.get("final"):
            prev = next((x["content"] for x in reversed(r.get("scenario") or []) if x.get("role") == "user"), None)
            yield prev, r["final"], r.get("unit", "?")


def spearman(xs, ys):
    def ranks(v):
        order = sorted(range(len(v)), key=lambda i: v[i])
        r = [0.0] * len(v)
        i = 0
        while i < len(order):
            j = i
            while j + 1 < len(order) and v[order[j + 1]] == v[order[i]]:
                j += 1
            for k in range(i, j + 1):
                r[order[k]] = (i + j) / 2
            i = j + 1
        return r
    if len(xs) < 3:
        return None
    rx, ry = ranks(xs), ranks(ys)
    mx, my = st.mean(rx), st.mean(ry)
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    den = math.sqrt(sum((a - mx) ** 2 for a in rx) * sum((b - my) ** 2 for b in ry))
    return num / den if den else None


COMPACT = ("n", "chars_median", "len_ratio_median", "particles_per100_mean", "colloquial_per100_mean", "doublet_formality", "service_rate",
           "lists_rate", "question_back_rate", "f_score_mean", "len_spearman_partner_reply")


def summarise(vecs, partners):
    out = {"n": len(vecs)}
    for key in vecs[0]:
        vals = [v[key] for v in vecs if v[key] is not None]
        if not vals:
            out[key] = None
        elif isinstance(vals[0], str):
            out[key + "_counts"] = dict(collections.Counter(vals))
        elif isinstance(vals[0], bool):
            out[key + "_rate"] = round(sum(vals) / len(vals), 3)
        else:
            out[key + "_median"] = round(st.median(vals), 3)
            out[key + "_mean"] = round(st.mean(vals), 3)
    dc, df = sum(v["doublet_colloquial"] or 0 for v in vecs), sum(v["doublet_formal"] or 0 for v in vecs)
    out["doublet_formality"] = round(df / (dc + df), 3) if dc + df else None
    out["doublet_hits"] = dc + df
    pairs = [(len(p), v["chars"]) for p, v in zip(partners, vecs) if p]
    out["len_spearman_partner_reply"] = round(spearman([a for a, _ in pairs], [b for _, b in pairs]), 3) if len(pairs) >= 3 else None
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--group", action="append", required=True, help="NAME=PATH:FORMAT")
    ap.add_argument("--probes", default="")
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    probes = {}
    if args.probes:
        probes = {it["id"]: (it.get("prompt"), it.get("cat", "?")) for it in json.load(open(args.probes, encoding="utf-8"))["items"]}
    report = {}
    for g in args.group:
        name, rest = g.split("=", 1)
        path, fmt = rest.rsplit(":", 1)
        src = {"eval": lambda p: rows_eval(p, probes), "messages": rows_messages, "pv1": rows_pv1}[fmt](path)
        partners, vecs, cats = [], [], []
        for partner, reply, cat in src:
            partners.append(partner)
            vecs.append(vector(reply, partner))
            cats.append(cat)
        report[name] = summarise(vecs, partners) if vecs else {"n": 0}
        langs = [v["lang"] for v in vecs]
        if len(set(langs)) > 1:
            report[name]["by_lang"] = {g: summarise([v for v in vecs if v["lang"] == g],
                                                    [p for p, v in zip(partners, vecs) if v["lang"] == g]) for g in sorted(set(langs))}
        if vecs and len(set(cats)) > 1:
            report[name]["by_cat"] = {}
            for c in sorted(set(cats)):
                idx = [i for i, x in enumerate(cats) if x == c]
                full = summarise([vecs[i] for i in idx], [partners[i] for i in idx])
                report[name]["by_cat"][c] = {k: full.get(k) for k in COMPACT}
        print(name, report[name]["n"], file=sys.stderr, flush=True)
    text = json.dumps(report, ensure_ascii=False, indent=1)
    if args.out:
        open(args.out, "w", encoding="utf-8").write(text)
    print(text)


if __name__ == "__main__":
    main()
