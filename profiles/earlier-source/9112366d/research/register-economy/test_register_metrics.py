#!/usr/bin/env python3
"""Experiment harness (not project code): synthetic checks of register_metrics.py in zh / ja / en (2026-11-01).
Each case states the direction a marker must take; no real chat data.
usage: python -X utf8 test_register_metrics.py
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import register_metrics as R  # noqa: E402

ok = True


def check(name, cond, detail=""):
    global ok
    ok &= bool(cond)
    print(f"{'PASS' if cond else 'FAIL'} {name}" + (f": {detail}" if detail else ""))


zc = R.vector("刚吃完饭，躺着呢。你呢？", "在干嘛")
zf = R.vector("您好！我目前正在为您提供服务。如果您有任何问题，请随时告诉我，我很高兴为您提供帮助。", "在干嘛")
check("zh: language", zc["lang"] == "zh" and zf["lang"] == "zh")
check("zh: particles casual > assistant", zc["particles_per100"] > zf["particles_per100"])
check("zh: service formula only in the assistant reply", zf["service"] and not zc["service"])
check("zh: question back", zc["question_back"] and not zf["question_back"])
check("zh: 什么 is not a particle", R.vector("你在干什么？")["particles_per100"] == 0.0)
check("zh: doublets", R.vector("好像要下雨了，要不然别出门")["doublet_colloquial"] == 2
      and R.vector("似乎即将降雨，否则不宜外出")["doublet_formal"] == 3)

jc = R.vector("えー、マジで？今日めっちゃ疲れてるんだよね。そっちはどう？", "今なにしてる？")
jf = R.vector("お疲れ様です。本日はお手伝いできることがございましたら、お気軽にお申し付けください。何かご質問はございますか？", "今なにしてる？")
check("ja: language", jc["lang"] == "ja" and jf["lang"] == "ja")
check("ja: polite end share plain=0, polite=1", jc["ja_polite_end_share"] == 0.0 and jf["ja_polite_end_share"] == 1.0,
      f"{jc['ja_polite_end_share']} / {jf['ja_polite_end_share']}")
check("ja: contractions and colloquial in the casual reply", jc["ja_contractions_per100"] > 0 and jc["colloquial_per100"] > 0)
check("ja: keigo and service in the polite reply", jf["ja_keigo_per100"] > 0 and jf["service"] and not jc["service"])
check("ja: question back in both", jc["question_back"] and jf["question_back"])
check("ja: kanji-heavy text with a few kana is still ja", R.lang_of("明日は晴れだね") == "ja")
check("zh: pure Chinese is zh", R.lang_of("今天天气很好") == "zh")

ec = R.vector("Oh nice, I'm just chilling lol. You?", "what are you up to")
ef = R.vector("Hello! I'd be happy to help. However, I am an AI assistant. Let me know if there is anything else I can do.",
              "what are you up to")
check("en: language", ec["lang"] == "en" and ef["lang"] == "en")
check("en: length in words", ec["units"] == 7, str(ec["units"]))
check("en: contractions and discourse markers in the casual reply",
      ec["en_contractions_per100w"] > 0 and ec["colloquial_per100"] > ef["colloquial_per100"])
check("en: formal connective and service formula in the assistant reply", ef["written_per100"] > 0 and ef["service"] and not ec["service"])
check("en: question back", ec["question_back"] and not ef["question_back"])
check("en: len ratio in words", abs(ec["len_ratio"] - 7 / 5) < 1e-9, str(ec["len_ratio"]))
check("zh with a few Latin letters stays zh", R.lang_of("我刚看了 Netflix 的新剧") == "zh")
sys.exit(0 if ok else 1)
