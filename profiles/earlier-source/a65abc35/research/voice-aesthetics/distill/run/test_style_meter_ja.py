"""Unit tests for style_meter_ja.py (numpy; no audio): python -m unittest test_style_meter_ja"""
import contextlib
import io
import json
import math
import random
import tempfile
import unittest
from pathlib import Path

import style_meter as sm
import style_meter_ja as sj

REL = {"f0": True, "rr": True, "ar": True, "voice": True}


def cli(argv):
    """style_meter_ja.main with its JSON summary kept off the test output."""
    with contextlib.redirect_stdout(io.StringIO()):
        sj.main(argv)


def text(i, q):
    return f"だい{i}ぶん" + "ね" * (i % 4) + ("？" if q else "。")


def ys(f0=16.0, rng=7.0, hfr=-18.0, h12=13.0, cpps=12.0, ar=7.0, hnr=14.0):
    return [f0, math.log(rng), hfr, h12, cpps, math.log(ar), hnr]


def jrow(jid, ref, t, y, row_id, seed, register="plain", morae=12, accept=True):
    j = {"job_id": jid, "row_id": row_id, "teacher_ref": ref, "content": t, "category": "daily_life", "subcat": None,
         "seed": seed, "anchor": "x", "lang": "ja", "register": register}
    return jid, {"job": j, "y": list(y), "accept": accept, "rel": dict(REL), "ar_abs": math.exp(y[5]),
                 "x": sj.text_features(t, "daily_life", None, morae, register)}


def synthetic(rnd, n_texts=90, n_curious=30):
    """d11: questions rise 1 st, polite lines 0.5 st, each text has its own misfit; curious takes of the first texts
    are +1.8 st, range x1.25, +0.8 dB and 10 % faster."""
    rows, true_base = {}, {}
    for i in range(n_texts):
        q, polite = i % 3 == 0, i % 5 == 0
        t = text(i, q)
        true_base[t] = 16 + (1.0 if q else 0.0) + (0.5 if polite else 0.0) + rnd.gauss(0, 0.3)
        for s in (17, 29):
            rows.update([jrow(f"b{i}-s{s}", "d11-master", t, ys(f0=true_base[t] + rnd.gauss(0, 0.2), h12=13 + rnd.gauss(0, 0.3)),
                              f"b{i}", s, "polite" if polite else "plain", morae=8 + i % 10)])
    for i in range(n_curious):
        q, polite = i % 3 == 0, i % 5 == 0
        t = text(i, q)
        for s in (17, 29):
            rows.update([jrow(f"c{i}-s{s}", "c1-curious_light", t,
                              ys(f0=true_base[t] + 1.8 + rnd.gauss(0, 0.2), rng=7 * 1.25, hfr=-17.2, ar=7.7,
                                 h12=13 + rnd.gauss(0, 0.3)), f"c{i}", s, "polite" if polite else "plain", morae=8 + i % 10)])
    return rows, true_base


class Features(unittest.TestCase):
    def test_kana_are_tokens_and_morae_replace_syllables(self):
        x = dict(zip(sj.TEXT_FEATS, sj.text_features("GPUのログ、見た？", "code_mix_work", None, 12, "plain")))
        self.assertAlmostEqual(x["latin_frac"], 1 / 6)                 # GPU of GPU の ロ グ 見 た
        self.assertAlmostEqual(x["lmor"], math.log(12))
        self.assertEqual((x["q"], x["inner_punct"], x["polite"]), (1.0, 1.0, 0.0))
        self.assertEqual(sum(v for k, v in x.items() if k.startswith("cat_")), 0.0)   # code_mix_work is the reference
        v1 = dict(zip(sm.TEXT_FEATS, sm.text_features("GPUのログ、見た？", "code_mix_work", None, 12)))
        self.assertAlmostEqual(v1["en_frac"], 0.5)                     # v1 does not see the kana

    def test_register_categories_and_shared_features(self):
        x = dict(zip(sj.TEXT_FEATS, sj.text_features("そうですね……", "duplex_short", "backchannel", 5, "polite")))
        self.assertEqual((x["polite"], x["ack"], x["ell"], x["cat_duplex_short"]), (1.0, 1.0, 1.0, 1.0))
        self.assertNotIn("cat_pure_en", sj.TEXT_FEATS)
        self.assertEqual(len(sj.TEXT_FEATS), len(sm.TEXT_FEATS))      # style_meter.fit's minimum uses its own count
        with self.assertRaises(ValueError):
            sj.text_features("Hello.", "pure_en", None, 3, "plain")
        with self.assertRaises(ValueError):
            sj.text_features("うん。", "duplex_short", "backchannel", 2, None)

    def test_rate_reliability_in_morae(self):
        f = {"voiced_frames": 100, "speech_s": 1.0}
        v = {"voiced_cpp_frames": 50}
        self.assertFalse(sj.reliability(dict(f, morae_est=5), v)["ar"])
        self.assertTrue(sj.reliability(dict(f, morae_est=6), v)["ar"])
        self.assertFalse(sj.reliability(dict(f, morae_est=9, speech_s=0.5), v)["ar"])
        self.assertTrue(sj.reliability(dict(f, morae_est=9), v)["f0"])

    def test_v1_features_use_syllable_equivalents(self):
        x = dict(zip(sm.TEXT_FEATS, sj.v1_features("ログ、見た？", "daily_life", None, 14)))
        self.assertAlmostEqual(x["lsyl"], math.log(10))
        self.assertEqual(x["en_frac"], 0.0)


class FitApply(unittest.TestCase):
    def setUp(self):
        self.rows, self.true_base = synthetic(random.Random(7))
        self.meter = sj.fit_meter(self.rows)

    def test_meter_is_bound_to_japanese(self):
        m = self.meter
        self.assertEqual((m["language"], m["version"]), ("ja", "v1-ja"))
        self.assertEqual(m["text_feats"], list(sj.TEXT_FEATS))
        self.assertEqual(m["script_sha256_lf"], sm.sha_lf(sj.__file__))
        self.assertEqual(m["style_meter_sha256_lf"], sm.sha_lf(sm.__file__))
        self.assertEqual(m["hard"], sm.HARD)                            # hard limits keep the v1 values
        self.assertEqual(m["flag_limits"], {"AR_abs": (4.5, 8.7)})
        sj.check_meter(json.loads(json.dumps(m)))

    def test_text_model_learns_register_and_question(self):
        coef = dict(zip(sj.TEXT_FEATS, self.meter["text_model"]["f0"]["coef"]))
        self.assertGreater(coef["polite"], 0.05)
        self.assertGreater(coef["q"], 0.2)
        out = {r["job_id"]: r for r in sm.apply_rows(self.meter, self.rows)}
        polite_d11 = [out[k]["deltas"]["dF0"] for k in out if k.startswith("b") and self.rows[k]["job"]["register"] == "polite"]
        self.assertLess(abs(sum(polite_d11) / len(polite_d11)), 0.2)   # politeness is text, not style

    def test_style_recovered(self):
        out = {r["job_id"]: r for r in sm.apply_rows(self.meter, self.rows)}
        cur = [out[k] for k in out if k.startswith("c")]
        true_dev = {r["job_id"]: self.rows[r["job_id"]]["y"][0] - self.true_base[self.rows[r["job_id"]]["job"]["content"]]
                    for r in cur}
        err = [abs(r["deltas"]["dF0"] - true_dev[r["job_id"]]) for r in cur]
        self.assertLess(sum(err) / len(err), 0.15)
        for r in cur:
            self.assertGreater(r["coords"][3], 0.4)                       # brighter
            self.assertLess(r["coords"][1], -0.3)                         # faster
            self.assertEqual(r["flags"], [])                              # 7.7 morae/s is inside the Japanese band

    def test_absolute_rate_flag_in_morae(self):
        rows = dict(self.rows)
        rows.update([jrow("fast", "c1-curious_light", "はやくちのぶん。", ys(ar=9.5), "fast", 17)])
        out = {r["job_id"]: r for r in sm.apply_rows(self.meter, rows)}
        self.assertEqual(out["fast"]["flags"], ["LIMIT:AR_abs"])

    def test_too_few_baseline_clips(self):
        few = {k: r for k, r in self.rows.items() if k < "b2"}
        with self.assertRaises(SystemExit):
            sj.fit_meter(few)


class Fallback(unittest.TestCase):
    def rep(self, icc, eta):
        return {"seed_icc1": {a: {"other_references": {"rows": 10, "icc1": v}} for a, v in zip(sm.AXES, icc)},
                "eta2_by_reference": dict(zip(("energy", "brightness"), eta))}

    def test_rule(self):
        d = sj.ja_diagnostics(self.rep((0.5, 0.3, 0.1, 0.0), (0.2, 0.1)))
        self.assertFalse(d["fallback_indicated"])                         # two axes at 0.3 or above, eta2 at 0.1
        self.assertEqual(d["axes_icc1_at_least_min"], ["energy", "pace_relax"])
        self.assertTrue(sj.ja_diagnostics(self.rep((0.5, 0.29, 0.1, 0.0), (0.2, 0.2)))["fallback_indicated"])
        self.assertTrue(sj.ja_diagnostics(self.rep((0.5, 0.5, 0.5, 0.5), (0.2, 0.09)))["fallback_indicated"])
        self.assertIsNone(sj.ja_diagnostics(self.rep((None,) * 4, (0.2, 0.2)))["fallback_indicated"])
        self.assertIn("reported only", d["decision"])


class Files(unittest.TestCase):
    """The command line: fit -> apply -> report, the language binding, and diag-v1 against a frozen v1 meter."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.d = Path(self.tmp.name)
        rows, _ = synthetic(random.Random(11))
        self.paths = self.write(rows, "ja")

    def tearDown(self):
        self.tmp.cleanup()

    def write(self, rows, tag, lang="ja"):
        jobs, feats, voice, qc = [], [], [], []
        for jid, r in rows.items():
            y = r["y"]
            jobs.append(dict(r["job"], lang=lang))
            feats.append({"job_id": jid, "f0_med_st": y[0], "f0_range_st": math.exp(y[1]), "hfr_db": y[2], "h12_db": y[3],
                          "ar_syl_s": math.exp(y[5]), "voiced_frames": 200, "speech_s": 2.0,
                          "morae_est": round(math.exp(r["x"][0]))})
            voice.append({"job_id": jid, "cpps_db": y[4], "hnr_db": y[6], "voiced_cpp_frames": 150})
            qc.append({"job_id": jid, "accept": r["accept"], "reject": []})
        paths = {}
        for name, data in (("jobs", jobs), ("feats", feats), ("voice", voice), ("qc", qc)):
            paths[name] = self.d / f"{tag}-{name}.jsonl"
            sj.write_jsonl(paths[name], data)
        return paths

    def args(self, paths):
        return [x for k in ("jobs", "feats", "voice", "qc") for x in (f"--{k}", str(paths[k]))]

    def test_fit_apply_report(self):
        meter_p, out_p = self.d / "meter-ja.json", self.d / "meter-ja.jsonl"
        cli(["fit", *self.args(self.paths), "--out", str(meter_p)])
        meter = json.loads(meter_p.read_text(encoding="utf-8"))
        self.assertEqual((meter["language"], meter["version"]), ("ja", "v1-ja"))
        self.assertEqual(set(meter["inputs_sha256"]), {"jobs", "feats", "voice", "qc"})
        cli(["apply", "--meter", str(meter_p), *self.args(self.paths), "--out", str(out_p)])
        out = sm.read_jsonl(out_p)
        self.assertEqual(len(out), 240)
        self.assertTrue(all(r["status"] == "OK" for r in out))
        rep_p, lab_p = self.d / "report.json", self.d / "labels.jsonl"
        cli(["report", "--meter-out", str(out_p), "--jobs", str(self.paths["jobs"]), "--qc", str(self.paths["qc"]),
                 "--out", str(rep_p), "--labels", str(lab_p)])
        rep = json.loads(rep_p.read_text(encoding="utf-8"))
        self.assertEqual((rep["language"], rep["meter_version"]), ("ja", "v1-ja"))
        self.assertEqual(rep["labelled"], 240)
        diag = rep["ja_diagnostics"]
        self.assertEqual(diag["seed_icc1_route_c"]["brightness"]["rows"], 30)
        self.assertIn(diag["fallback_indicated"], (True, False))
        self.assertGreater(diag["eta2_reference"]["brightness"], 0.1)

    def test_language_binding(self):
        meter_p = self.d / "meter-ja.json"
        cli(["fit", *self.args(self.paths), "--out", str(meter_p)])
        good = json.loads(meter_p.read_text(encoding="utf-8"))
        for tamper in ({"language": "zh"}, {"version": "v1"}, {"style_meter_sha256_lf": "0" * 64},
                       {"script_sha256_lf": "0" * 64}):
            bad_p = self.d / "meter-bad.json"
            bad_p.write_text(json.dumps(dict(good, **tamper)), encoding="utf-8")
            with self.assertRaises(SystemExit, msg=str(tamper)):
                cli(["apply", "--meter", str(bad_p), *self.args(self.paths), "--out", str(self.d / "x.jsonl")])
        rows, _ = synthetic(random.Random(3), n_texts=30, n_curious=0)
        zh = self.write(rows, "zh", lang="zh")
        for cmd in (["fit", *self.args(zh), "--out", str(self.d / "m.json")],
                    ["apply", "--meter", str(meter_p), *self.args(zh), "--out", str(self.d / "y.jsonl")]):
            with self.assertRaises(SystemExit):
                cli(cmd)

    def test_diag_v1_reports_the_language_offset(self):
        rnd = random.Random(5)
        zh_rows = {}
        for i in range(90):                    # the v1 world: Chinese d11 takes, questions rise 1 st, 5 syllables/s
            q = i % 3 == 0
            t = f"第{i}句" + "嗯" * (i % 4) + ("吗？" if q else "了。")
            base = 16 + (1.0 if q else 0.0) + rnd.gauss(0, 0.3)
            for s in (17, 29):
                y = [base + rnd.gauss(0, 0.2), math.log(7.0), -18.0, 13 + rnd.gauss(0, 0.3), 12.0, math.log(5.0), 14.0]
                zh_rows[f"z{i}-s{s}"] = {"job": {"job_id": f"z{i}-s{s}", "row_id": f"z{i}", "teacher_ref": "d11-master",
                                                 "content": t, "category": "daily_life", "subcat": None, "seed": s},
                                         "y": y, "accept": True, "rel": dict(REL), "ar_abs": 5.0,
                                         "x": sm.text_features(t, "daily_life", None, len(t))}
        model, loo = sm.fit(zh_rows)
        v1 = {"schema": "galatea.voice-distill.style-meter/1", "version": "v1", "text_feats": list(sm.TEXT_FEATS),
              "hard": sm.HARD, "flag_limits": sm.FLAG_LIMITS, "script_sha256_lf": sm.sha_lf(sm.__file__),
              "text_model": model, "loo_pred": loo}
        v1["shrinkage"] = sm.shrinkage(v1, zh_rows)
        v1["h12_f0"] = sm.h12_f0_slope(v1, zh_rows)
        v1_p = self.d / "meter-v1.json"
        v1_p.write_text(json.dumps(v1), encoding="utf-8")
        ja_rows = {}                           # Japanese d11: 1 st lower, range x0.8, 7.7 morae/s = 5.5 syllable equivalents
        for i in range(40):
            q = i % 3 == 0
            t = text(i, q)
            for s in (17, 29):
                ja_rows.update([jrow(f"j{i}-s{s}", "d11-master", t,
                                     ys(f0=16 + (1.0 if q else 0.0) - 1.0 + rnd.gauss(0, 0.2), rng=7 * 0.8, ar=7.7),
                                     f"j{i}", s, morae=14)])
        paths = self.write(ja_rows, "diag")
        rep_p = self.d / "diag.json"
        cli(["diag-v1", "--meter", str(v1_p), *self.args(paths), "--out", str(rep_p)])
        rep = json.loads(rep_p.read_text(encoding="utf-8"))
        self.assertEqual(rep["measured"], 80)
        med = rep["median_residual_by_axis"]
        self.assertAlmostEqual(med["brightness"], 0.5 * -1.0 / 2 + 0.5 * math.log(0.8) / math.log(1.5), delta=0.1)
        self.assertAlmostEqual(med["pace_relax"], -math.log(1.1) / math.log(1.25), delta=0.1)
        self.assertAlmostEqual(med["energy"], 0.0, delta=0.1)
        self.assertEqual(rep["labels"], "none (diagnostic only)")
        bad_p = self.d / "meter-v1-bad.json"
        bad_p.write_text(json.dumps(dict(v1, script_sha256_lf="0" * 64)), encoding="utf-8")
        with self.assertRaises(SystemExit):
            cli(["diag-v1", "--meter", str(bad_p), *self.args(paths), "--out", str(rep_p)])
        ja_meter_p = self.d / "meter-ja.json"
        cli(["fit", *self.args(self.paths), "--out", str(ja_meter_p)])
        with self.assertRaises(SystemExit):     # a v1-ja meter is not the frozen v1 meter
            cli(["diag-v1", "--meter", str(ja_meter_p), *self.args(paths), "--out", str(rep_p)])


if __name__ == "__main__":
    unittest.main()
