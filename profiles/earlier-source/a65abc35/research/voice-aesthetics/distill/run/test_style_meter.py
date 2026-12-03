"""Unit tests for style_meter.py (numpy; no audio): python -m unittest test_style_meter"""
import math
import random
import unittest

import style_meter as sm

REL = {"f0": True, "rr": True, "ar": True, "voice": True}


def row(jid, ref, text, y, accept=True, category="daily_life", row_id=None, seed=17, rel=None, ar_abs=5.0):
    j = {"job_id": jid, "row_id": row_id or jid, "teacher_ref": ref, "content": text, "category": category,
         "subcat": None, "seed": seed, "anchor": "x"}
    return jid, {"job": j, "y": list(y), "accept": accept, "rel": dict(rel or REL), "ar_abs": ar_abs,
                 "x": sm.text_features(text, category, None, len(text))}


def ys(f0=16.0, rng=7.0, hfr=-18.0, h12=13.0, cpps=12.0, ar=5.0, hnr=14.0):
    return [f0, math.log(rng), hfr, h12, cpps, math.log(ar), hnr]


def build(rows):
    model, loo = sm.fit(rows)
    meter = {"text_model": model, "loo_pred": loo, "hard": sm.HARD}
    meter["shrinkage"] = sm.shrinkage(meter, rows)
    return meter


class Mapping(unittest.TestCase):
    def test_section3_anchor_points(self):
        base = {"dHFR": 0.0, "AR_ratio": 1.0, "dH12": 0.0, "dCPPS": 0.0, "dF0": 0.0, "RR": 1.0}
        self.assertAlmostEqual(sm.coords_from({**base, "dHFR": -4.0})[0], -1.0)
        self.assertAlmostEqual(sm.coords_from({**base, "dHFR": 3.0})[0], 1.0)
        self.assertAlmostEqual(sm.coords_from({**base, "AR_ratio": 0.8})[1], 1.0)
        self.assertAlmostEqual(sm.coords_from({**base, "AR_ratio": 1.25})[1], -1.0)
        self.assertAlmostEqual(sm.coords_from({**base, "dH12": 4.0, "dCPPS": -2.5})[2], 1.0)
        self.assertAlmostEqual(sm.coords_from({**base, "dF0": 2.0, "RR": 1.5})[3], 1.0)
        self.assertEqual(sm.coords_from(base), [0.0, 0.0, 0.0, 0.0])

    def test_hard_limits_respect_reliability(self):
        d = {"dF0": 0.0, "RR": 1.66, "dHFR": 0.0, "dH12": 6.5, "dCPPS": -1.0, "dHNR": 0.0, "AR_ratio": 1.25, "AR_abs": 6.5}
        self.assertEqual(sorted(sm.hard_fails(d, REL)), ["HARD:AR_ratio", "HARD:RR", "HARD:dH12"])
        self.assertEqual(sm.hard_fails(d, REL, sm.FLAG_LIMITS, "LIMIT"), ["LIMIT:AR_abs"])
        short = {"f0": True, "rr": False, "ar": False, "voice": True}
        self.assertEqual(sm.hard_fails(d, short), ["HARD:dH12"])
        self.assertEqual(sm.hard_fails(d, short, sm.FLAG_LIMITS, "LIMIT"), [])

    def test_icc(self):
        self.assertAlmostEqual(sm.icc1([(0.1, 0.1), (0.5, 0.5), (-0.3, -0.3)]), 1.0)


class FitApply(unittest.TestCase):
    def setUp(self):
        rnd = random.Random(7)
        self.rows, self.true_base = {}, {}
        for i in range(90):            # 90 texts x 2 seeds; questions rise 1 st; each text has its own misfit
            q = i % 3 == 0
            t = f"第{i}句" + "嗯" * (i % 4) + ("吗？" if q else "了。")
            misfit = rnd.gauss(0, 0.3)
            self.true_base[t] = 16 + (1.0 if q else 0.0) + misfit
            for s in (17, 29):
                self.rows.update([row(f"b{i}-s{s}", "d11-master", t, ys(f0=self.true_base[t] + rnd.gauss(0, 0.2)),
                                      row_id=f"b{i}", seed=s)])
        self.texts = sorted(self.true_base)
        for i, t in enumerate(self.texts[:30]):  # curious takes of the same texts: +1.8 st, range x1.25, +0.8 dB, 10% faster
            for s in (17, 29):
                self.rows.update([row(f"c{i}-s{s}", "c1-curious_light", t,
                                      ys(f0=self.true_base[t] + 1.8 + rnd.gauss(0, 0.2), rng=7 * 1.25, hfr=-17.2, ar=5.5),
                                      row_id=f"c{i}", seed=s)])
        self.meter = build(self.rows)

    def test_style_recovered_with_same_text_takes(self):
        out = {r["job_id"]: r for r in sm.apply_rows(self.meter, self.rows)}
        cur = [out[k] for k in out if k.startswith("c")]
        # the label should be the take's own deviation from the true baseline of its text (take noise is real)
        true_dev = {k: self.rows[k]["y"][0] - self.true_base[self.rows[k]["job"]["content"]] for k in out if k.startswith("c")}
        err = [abs(r["deltas"]["dF0"] - true_dev[r["job_id"]]) for r in cur]
        self.assertLess(sum(err) / len(err), 0.15)
        tm_only = {"text_model": self.meter["text_model"], "loo_pred": {}, "hard": sm.HARD, "shrinkage": {}}
        out_tm = {r["job_id"]: r for r in sm.apply_rows(tm_only, self.rows)}
        err_tm = [abs(out_tm[r["job_id"]]["deltas"]["dF0"] - true_dev[r["job_id"]]) for r in cur]
        self.assertLess(sum(err) / len(err), sum(err_tm) / len(err_tm))   # same-text takes help
        for r in cur:
            self.assertEqual(r["baseline"]["source"], "same_text+text_model")
            self.assertEqual(r["baseline"]["other_takes"], 2)
            self.assertGreater(r["coords"][3], 0.4)        # brighter
            self.assertLess(r["coords"][1], -0.3)          # faster = less relaxed
        k = self.meter["shrinkage"]["f0"]["k"]
        self.assertTrue(0.1 < k < 2.0, k)                  # take var 0.04 vs misfit var 0.09 -> about 0.44

    def test_baseline_takes_not_mirror_images(self):
        out = {r["job_id"]: r for r in sm.apply_rows(self.meter, self.rows)}
        a, b = out["b3-s17"]["deltas"]["dF0"], out["b3-s29"]["deltas"]["dF0"]
        w = out["b3-s17"]["baseline"]["w"]["f0"]
        self.assertTrue(0.0 < w < 1.0)
        self.assertGreater(abs(a + b), 1e-6)               # not forced antisymmetric
        self.assertIn(str("b3-s17"), self.meter["loo_pred"])  # fit-set clips get leave-one-out predictions

    def test_leave_one_text_out_ignores_sibling_takes(self):
        rows = dict(self.rows)
        rare = "这是唯一的一句感叹！"                       # the only "!" line: its own takes would fit its coefficient
        rows.update([row("x1", "d11-master", rare, ys(f0=20.0), row_id="rx", seed=17),
                     row("x2", "d11-master", rare, ys(f0=20.0), row_id="rx", seed=29)])
        model, loo = sm.fit(rows)
        self.assertLess(loo["x1"]["f0"], 19.0)              # a plain leave-one-out would return about 20 (the sibling)
        self.assertEqual(loo["x1"]["_text"], sm.text_hash(rare))

    def test_baseline_weight_capped_for_d11_targets(self):
        meter = dict(self.meter, shrinkage={n: {"k": 0.01} for n in sm.FEATS})
        out = {r["job_id"]: r for r in sm.apply_rows(meter, self.rows)}
        self.assertLessEqual(out["b3-s17"]["baseline"]["w"]["f0"], sm.W_CAP_BASELINE)
        self.assertGreater(out["c3-s17"]["baseline"]["w"]["f0"], 0.9)
        a, b = out["b3-s17"]["deltas"]["dF0"], out["b3-s29"]["deltas"]["dF0"]
        self.assertGreater(abs(a + b), 1e-6)

    def test_unreliable_takes_left_out_per_feature(self):
        rows = dict(self.rows)
        t = self.texts[0]                                   # curious c0 shares this text with baseline b-rows
        rows.update([row("u1", "d11-master", t, ys(f0=self.true_base[t], rng=40.0), row_id="ru", seed=41,
                         rel={"f0": True, "rr": False, "ar": True, "voice": True})])
        out = {r["job_id"]: r for r in sm.apply_rows(self.meter, rows)}
        cur = out["c0-s17"]["baseline"]
        self.assertEqual(cur["m"]["lrng"], 2)               # the short take does not enter the range baseline
        self.assertEqual(cur["m"]["f0"], 3)                 # but its reliable F0 does
        self.assertAlmostEqual(out["c0-s17"]["deltas"]["RR"], 1.25, delta=0.1)

    def test_twins_and_rejected_takes_not_used(self):
        rows = dict(self.rows)
        t = "完全不同的一句话。"
        rows.update([row("t1", "d11-master", t, ys(f0=15.0), row_id="r1", seed=17),
                     row("t2", "d11-master", t, ys(f0=15.0), row_id="r2", seed=17),     # same seed twin
                     row("t3", "d11-master", t, ys(f0=25.0), row_id="r3", seed=41, accept=False),
                     row("n1", "c1-late_night_low", t, ys(f0=14.7), row_id="r4", seed=17)])
        out = {r["job_id"]: r for r in sm.apply_rows(self.meter, rows)}
        self.assertEqual(out["t1"]["baseline"]["other_takes"], 0)    # its twin is the same draw, the rejected take is out
        self.assertEqual(out["n1"]["baseline"]["other_takes"], 1)    # the two twins count once

    def test_short_clip_axes_unreliable_and_filled(self):
        rows = dict(self.rows)
        rows.update([row("s1", "c1-curious_light", "嗯。", ys(f0=17.8, rng=7 * 2.0, ar=9.0),
                         rel={"f0": True, "rr": False, "ar": False, "voice": True}, ar_abs=9.0)])
        out = sm.apply_rows(self.meter, rows)
        r = next(x for x in out if x["job_id"] == "s1")
        self.assertIsNone(r["coords"][1])
        self.assertIsNone(r["coords"][3])
        self.assertNotIn("HARD:RR", r["hard"])
        self.assertEqual(r["flags"], [])
        self.assertEqual(r["out_of_range"], [])
        labs, med = sm.labels(out, {x["job_id"]: True for x in out})
        lab = next(l for l in labs if l["job_id"] == "s1")
        self.assertEqual(lab["imputed"], ["pace_relax", "brightness"])
        self.assertEqual(lab["style"][3], med["c1-curious_light"]["brightness"])
        rep = sm.report(out, labs, med)
        self.assertGreater(rep["eta2_by_reference"]["brightness"], 0.5)
        self.assertEqual(rep["imputed_axes"], {"pace_relax": 1, "brightness": 1})


if __name__ == "__main__":
    unittest.main()
