"""Unit tests for the language-routed text normalisation: zh_numnorm with a line language, ja_numnorm's notation pass,
textnorm routing and ja_reading mora counts (stdlib only: python -m unittest discover -s tools). The v1 kana readings
and katakana terms have their own file, test_ja_numnorm.py."""
import sys
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import ja_numnorm  # noqa: E402
import ja_reading  # noqa: E402
import textnorm  # noqa: E402
import zh_numnorm  # noqa: E402

S04107 = "The server returned a 502 again, so I restarted it."


class ZhNumnormLang(unittest.TestCase):
    def test_legacy_cases_unchanged(self):
        for src, want in zh_numnorm.CASES.items():
            self.assertEqual(zh_numnorm.normalize(src), want)
            self.assertEqual(zh_numnorm.normalize(src, "zh"), want)
            self.assertEqual(zh_numnorm.normalize(src, "zh-en"), want)

    def test_pure_english_line_keeps_digits(self):
        self.assertEqual(zh_numnorm.normalize(S04107, "en"), S04107)
        self.assertIn("五百零二", zh_numnorm.normalize(S04107))          # lang None: the earlier behaviour, byte for byte
        self.assertEqual(textnorm.normalize(S04107, "en"), S04107)

    def test_english_numeral_spans(self):
        self.assertEqual(zh_numnorm.numeral_spans(S04107, "en"), ["502"])
        self.assertEqual(zh_numnorm.numeral_spans("it took 1,280 steps", "en"), ["1280"])
        self.assertEqual(zh_numnorm.numeral_spans("GPT-4 and 3D models", "en"), [])
        self.assertNotEqual(zh_numnorm.numeral_spans("a 502 again", "en"), zh_numnorm.numeral_spans("a 503 again", "en"))
        self.assertEqual(zh_numnorm.numeral_spans("延迟大概 120 毫秒"), ["一百二十"])     # legacy spans unchanged

    def test_japanese_never_through_zh(self):
        for lang in ("ja", "", "auto", "zh_CN"):
            with self.assertRaises(ValueError):
                zh_numnorm.normalize("3本でいい？", lang)
            with self.assertRaises(ValueError):
                zh_numnorm.numeral_spans("3本", lang)

    def test_self_test(self):
        self.assertEqual(zh_numnorm.self_test(), 0)


class JaNumnorm(unittest.TestCase):
    def test_cases_and_idempotent(self):
        for src, want in ja_numnorm.CASES.items():
            got = ja_numnorm.normalize(src)
            self.assertEqual(got, want, src)
            self.assertEqual(ja_numnorm.normalize(got), got, src)

    def test_notation_pass_keeps_digits(self):
        # normalize() is v0's notation pass, unchanged in v1 (the QC reads numbers from it); spoken() reads them
        s = "1本、3本、6分、8回、4人、7時、9時、4月、1日、20日、300、1.5、v1.7、1.7B"
        self.assertEqual(ja_numnorm.normalize(s), s)
        self.assertEqual(ja_numnorm.spoken(s), "いっぽん、さんぼん、ろっぷん、はっかい、よにん、しちじ、くじ、しがつ、1日、はつか、"
                                               "さんびゃく、1.5、v1.7、1.7B")

    def test_values(self):
        self.assertEqual(ja_numnorm.self_test(), 0)

    def test_no_chinese_forms(self):
        out = ja_numnorm.normalize("学習率は1e-4、残り40%、1,280件。")
        for zh in ("十的", "次方", "百分之", "负"):
            self.assertNotIn(zh, out)

    def test_width_folding_keeps_japanese_punctuation(self):
        self.assertEqual(ja_numnorm.fold_width("ＧＰＵは？（２枚）……〜"), "GPUは？（2枚）……〜")


class TextnormRouting(unittest.TestCase):
    def test_routes(self):
        self.assertEqual(textnorm.normalize("延迟大概 120 毫秒。", "zh"), "延迟大概一百二十毫秒。")
        self.assertEqual(textnorm.normalize("学習率は1e-4。", "ja"), "学習率はじゅうのマイナスよんじょう。")
        self.assertEqual(textnorm.normalize("lossが3回も下がらない。", "ja"), "ロスがさんかいも下がらない。")
        with self.assertRaises(ValueError):
            textnorm.normalize("text", None)
        with self.assertRaises(ValueError):
            textnorm.normalize("text", "fr")

    def test_module_hashes(self):
        h = textnorm.module_sha256()
        self.assertEqual(set(h), set(textnorm.MODULES))
        self.assertIn("tts_readings.json", h)
        self.assertIn("ja_terms.json", h)
        self.assertTrue(all(len(v) == 64 for v in h.values()))

    def test_numbers_only_is_the_number_rules(self):
        for s in ("延迟大概 120 毫秒。", "README 有 3 处错。"):
            self.assertEqual(textnorm.numbers_only(s, "zh"), zh_numnorm.normalize(s, "zh"))
        self.assertEqual(textnorm.numbers_only(S04107, "en"), S04107)
        ja = "READMEを3回読んだ。"
        self.assertEqual(textnorm.numbers_only(ja, "ja"), "READMEをさんかい読んだ。")
        self.assertEqual(textnorm.normalize(ja, "ja"), "リードミーをさんかい読んだ。")


class Readings(unittest.TestCase):
    def test_word_readings_in_zh_and_en_lines(self):
        self.assertEqual(textnorm.normalize("README 写得太简略了。", "zh-en"), "Read me 写得太简略了。")
        self.assertEqual(textnorm.normalize("这个 JSON 少了一个括号。", "zh-en"), "这个 J son 少了一个括号。")
        self.assertEqual(textnorm.normalize("Check the README and the TODO list.", "en"), "Check the Read me and the To do list.")
        self.assertEqual(textnorm.normalize("才十六 G 的 RAM。", "zh"), "才十六 G 的 Ram。")

    def test_whole_words_case_sensitive_and_letter_words_untouched(self):
        self.assertEqual(textnorm.normalize("看 README.md 和 JSON5，RAMEN 也不算。", "zh"), "看 Read me.md 和 JSON5，RAMEN 也不算。")
        self.assertEqual(textnorm.normalize("readme 和 Json 不动。", "zh"), "readme 和 Json 不动。")
        self.assertEqual(textnorm.normalize("GPU 和 CI 照常。", "zh"), "GPU 和 CI 照常。")

    def test_japanese_lines_use_katakana_not_the_readings_table(self):
        self.assertEqual(textnorm.normalize("READMEを読んだ？", "ja"), "リードミーを読んだ？")       # ja_terms, not "Read me"
        self.assertEqual(textnorm.normalize("JSONとCUDA。", "ja"), "ジェイソンとクーダ。")

    def test_every_reading_keeps_its_letters(self):
        for word, reading in textnorm.READINGS.items():
            self.assertEqual("".join(c for c in reading.lower() if c.isalnum()), word.lower(), word)

    def test_a_reading_that_changes_letters_is_refused(self):
        import json
        import tempfile
        for entries in ({"GUI": {"reading": "Gooey"}}, {"readme": {"reading": "read me"}}, {"API": {"reading": "A-P-I"}}):
            with tempfile.TemporaryDirectory() as d:
                p = Path(d) / "t.json"
                p.write_text(json.dumps({"schema": textnorm.READINGS_SCHEMA, "entries": entries}), encoding="utf-8")
                with self.assertRaises(ValueError):
                    textnorm.load_readings(p)


class NonSpeech(unittest.TestCase):
    def test_interjections_are_dropped(self):
        for src, want in (("嘶，有点难办。", "有点难办。"), ("嘶……", ""), ("嘶——好冷。", "好冷。"), ("好冷，嘶——", "好冷。"),
                          ("啧，这代码。", "这代码。"), ("咝咝 有风。", "有风。"), ("[sad] 嘶，好疼。", "[sad] 好疼。"),
                          ("嘶：好。", "好。"), ("嘶〜好。", "好。")):
            self.assertEqual(textnorm.normalize(src, "zh"), want, src)

    def test_sounds_glued_to_words_are_dropped_too(self):
        for src, want in (("嘶好冷啊。", "好冷啊。"), ("啧真麻烦。", "真麻烦。"), ("嘶啊，疼。", "啊，疼。"), ("疼嘶……", "疼"),
                          ("我嘶了一口凉气。", "我嘶了一口凉气。")):
            self.assertEqual(textnorm.normalize(src, "zh"), want, src)

    def test_quoted_sounds_go_with_their_quotes(self):
        for src, want in (("“嘶——”他倒吸一口凉气。", "他倒吸一口凉气。"), ("(嘶)好疼。", "好疼。"), ("「嘶」", ""),
                          ("他“啧”了一声。", "他“啧”了一声。")):
            self.assertEqual(textnorm.normalize(src, "zh"), want, src)

    def test_numbers_tags_and_words_survive(self):
        self.assertEqual(textnorm.drop_nonspeech("嘶，-5 度。"), "-5 度。")      # the minus sign is not punctuation
        self.assertEqual(textnorm.normalize("[啧, 不耐烦] 好吧。", "zh"), "[啧, 不耐烦] 好吧。")
        for s in ("声音有点嘶哑。", "啧啧称奇。", "风咝咝地吹。", "马在嘶鸣。", "喊得声嘶力竭。", "锅里嘶嘶作响。"):
            self.assertEqual(textnorm.normalize(s, "zh"), s)

    def test_has_speech(self):
        self.assertTrue(textnorm.has_speech("好"))
        self.assertTrue(textnorm.has_speech("OK"))
        for s in ("", "……", "？", "[sad] 。"):
            self.assertFalse(textnorm.has_speech(s), s)


class Folding(unittest.TestCase):
    def test_a_word_and_its_reading_fold_to_one_token(self):
        for s in ("README", "Read me", "read-me", "readme", "READ ME"):
            self.assertEqual(textnorm.fold_readings(s), "readme", s)
        self.assertEqual(textnorm.fold_readings("a to-do and J-son"), "a todo and json")
        self.assertEqual(textnorm.fold_readings("TODOs"), "todos")
        self.assertEqual(textnorm.fold_readings("Jason"), "Jason")        # a homophone is not the word

    def test_plural_readings(self):
        self.assertEqual(textnorm.normalize("看看 TODOs。", "zh"), "看看 To dos。")
        self.assertTrue(textnorm.has_reading_word("README 写完了"))
        self.assertFalse(textnorm.has_reading_word("readme 写完了"))


class JaReading(unittest.TestCase):
    def test_kana_morae(self):
        self.assertEqual(ja_reading.kana_morae("きょう"), 2)          # きょ・う
        self.assertEqual(ja_reading.kana_morae("がっこう"), 4)        # が・っ・こ・う
        self.assertEqual(ja_reading.kana_morae("コンピューター"), 6)   # コ・ン・ピュ・ー・タ・ー
        self.assertEqual(ja_reading.kana_morae("うん。"), 2)

    def test_heuristic(self):
        self.assertEqual(ja_reading.heuristic_morae("GPU"), 6)        # ジーピーユー
        self.assertEqual(ja_reading.heuristic_morae("そっか"), 3)
        self.assertEqual(ja_reading.heuristic_morae("3本"), 4)        # digit 2 + kanji 2
        self.assertGreater(ja_reading.heuristic_morae("Dockerのログ、見た？"), 6)

    def test_morae_prefers_plausible_yomi(self):
        self.assertEqual(ja_reading.morae("今日はいい天気。", "きょうはいいてんき。"), (8, "yomi"))
        self.assertEqual(ja_reading.morae("今日はいい天気。", "x"), (ja_reading.heuristic_morae("今日はいい天気。"), "heuristic"))
        n, src = ja_reading.morae("今日はいい天気。", "きょ")         # implausibly short reading
        self.assertEqual(src, "heuristic")

    def test_latin_words(self):
        self.assertEqual(ja_reading.latin_words("PRのCI、batch sizeを変えた。"), ["PR", "CI", "batch", "size"])

    def test_katakana(self):
        self.assertEqual(ja_reading.to_katakana("ろす～"), "ロスー")

    def test_pron_needs_the_analyzer(self):
        if ja_reading.analyzer_info() is None:
            with self.assertRaises(ja_reading.MissingAnalyzer):
                ja_reading.pron("今日")


if __name__ == "__main__":
    unittest.main()
