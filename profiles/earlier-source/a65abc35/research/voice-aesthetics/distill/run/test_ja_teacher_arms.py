"""CPU tests for ja_teacher_arms.py: the reference rule and the arm jobs (no audio models)."""
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ja_teacher_arms as ta  # noqa: E402


def cand(jid, text, spk, sec=8.0, accept=True, judge="ok", bad=False):
    return {"job_id": jid, "text": text, "seconds": sec, "accept": accept, "judge": judge, "labelled_problem": bad, "spk": spk}


class Refs(unittest.TestCase):
    def test_rule(self):
        cs = [cand("a", "会議が長引いた。", 0.70), cand("b", "決まったのが2つだけ。", 0.90),
              cand("c", "静かな夜だね。", 0.75, sec=3.0), cand("d", "窓を開けよう。", 0.95, judge="problem"),
              cand("e", "雨が止んだら行こう。", 0.72, bad=True)]
        c, n, how = ta.pick(cs, allow_numbers=True)
        self.assertEqual((c["job_id"], n, how), ("a", 1, "plain"))           # a plain line wins over a higher score
        c, n, how = ta.pick([x for x in cs if x["job_id"] != "a"], allow_numbers=True)
        self.assertEqual((c["job_id"], how), ("b", "numbers_v1"))
        c, n, how = ta.pick([x for x in cs if x["job_id"] != "a"], allow_numbers=False)
        self.assertIsNone(c)
        self.assertIn("v1 front end", how)


class Jobs(unittest.TestCase):
    def test_arms(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            pilot = d / "pilot.jsonl"
            pilot.write_text("".join(json.dumps({"id": f"JS{i:05d}", "text": f"文{i}です。", "category": "daily_life"},
                                                ensure_ascii=False) + "\n" for i in range(3)), encoding="utf-8")
            refs = d / "refs.json"
            refs.write_text(json.dumps({"refs": {n: {"job_id": n, "file": f"{n}.flac", "sha256": "0" * 64,
                                                     "prompt_text": "会議が終わった。"} for n in ("ja-ref-base", "ja-ref-fish")}}),
                            encoding="utf-8")
            cmap = d / "c1.json"
            cmap.write_text(json.dumps({"id": "c1", "references": {"d11-master": {"file": "m.wav", "wav_sha256": "1" * 64}}}),
                            encoding="utf-8")
            out = d / "arms"
            self.assertEqual(ta.main(["jobs", "--pilot", str(pilot), "--refs", str(refs), "--control-map", str(cmap),
                                      "--out", str(out)]), 0)
            fish = ta.read_jsonl(out / "jobs-fish.jsonl")
            base = ta.read_jsonl(out / "jobs-base.jsonl")
            self.assertEqual((len(fish), len(base)), (9, 3))
            self.assertEqual({j["teacher_ref"] for j in fish}, {"d11-master", "ja-ref-base", "ja-ref-fish"})
            self.assertTrue(all(j["seed"] == 17 and j["lang"] == "ja" for j in fish + base))
            cm = json.loads((out / "control-ja-arms.json").read_text(encoding="utf-8"))
            self.assertEqual(cm["references"]["ja-ref-fish"]["prompt_text"], "会議が終わった。")
            with self.assertRaises(SystemExit):                              # never overwritten
                ta.main(["jobs", "--pilot", str(pilot), "--refs", str(refs), "--control-map", str(cmap), "--out", str(out)])


class C1Probe(unittest.TestCase):
    def test_probe_jobs_and_map(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            (d / "old").mkdir()
            (d / "new").mkdir()
            (d / "old" / "ja-ref-fish.flac").write_bytes(b"fish")
            (d / "new" / "cmb-fm.wav").write_bytes(b"combo")
            ja = {"id": "ja-refs", "references": {
                "ja-ref-fish": {"file": "ja-ref-fish.flac", "wav_sha256": ta.sha_file(d / "old" / "ja-ref-fish.flac"),
                                "prompt_text": "会議。"}}}
            (d / "ja-refs.json").write_text(json.dumps(ja, ensure_ascii=False), encoding="utf-8")
            extra = {"references": {"cmb-fm": {"file": "cmb-fm.wav", "wav_sha256": ta.sha_file(d / "new" / "cmb-fm.wav"),
                                               "prompt_text": "会議。这本书。"}}}
            (d / "extra.json").write_text(json.dumps(extra, ensure_ascii=False), encoding="utf-8")
            cmap = {"id": "c1", "references": {"d11-master": {"file": "m.wav", "wav_sha256": "1" * 64},
                                                **{t: {"file": f"{t}.wav", "wav_sha256": "2" * 64} for t in ta.C1_TIERS}}}
            (d / "c1.json").write_text(json.dumps(cmap), encoding="utf-8")
            pd = d / "pilot"
            pd.mkdir()
            (pd / "jobs_all.jsonl").write_text("".join(
                json.dumps({"job_id": f"JS00001-{t}-s17", "fish_control": "雨。", "content": "雨。", "teacher_ref": t},
                           ensure_ascii=False) + "\n" for t in ta.C1_TIERS), encoding="utf-8")
            (d / "rows.jsonl").write_text(json.dumps({"id": "JS00001"}) + "\n", encoding="utf-8")
            args = ["c1probe", "--ja-refs", str(d / "ja-refs.json"), "--ja-refs-dir", str(d / "old"), "--add-map", str(d / "extra.json"),
                    "--add", "cmb-fm", "--add-dir", str(d / "new"), "--ref", "cmb-fm", "--rows", str(d / "rows.jsonl"),
                    "--pilot-dir", str(pd), "--control-map", str(d / "c1.json"), "--out", str(d / "out")]
            self.assertEqual(ta.main(args), 0)
            jobs = {j["job_id"]: j for j in ta.read_jsonl(d / "out" / "jobs-combos.jsonl")}
            self.assertEqual(len(jobs), 9)                                   # 1 row x 3 tiers x 3 modes
            j = jobs["JS00001-c1fmlast-tired_flat-s17"]
            self.assertEqual((j["teacher_ref"], j["fish_ref"]), ("c1-tired_flat", "cmb-fm@c1-tired_flat.last"))
            self.assertEqual(jobs["JS00001-c1fmfirst-tired_flat-s17"]["fish_ref"], "cmb-fm@c1-tired_flat")
            self.assertEqual(jobs["JS00001-c1fmonly-tired_flat-s17"]["fish_ref"], "cmb-fm")
            trial = json.loads((d / "out" / "control-ja-combos.json").read_text(encoding="utf-8"))["references"]
            self.assertEqual(trial["cmb-fm@c1-tired_flat.last"]["parts"], ["cmb-fm", "c1-tired_flat"])
            ja_out = json.loads((d / "out" / "ja-refs.json").read_text(encoding="utf-8"))["references"]
            self.assertEqual(ja_out["cmb-fm"]["prompt_text"], "会議。这本书。")    # the heard version, taken as it is
            self.assertEqual(sorted(p.name for p in (d / "out" / "refs").iterdir()), ["cmb-fm.wav", "ja-ref-fish.flac"])
            (d / "new" / "cmb-fm.wav").write_bytes(b"changed")                 # a file that differs from the map: refused
            with self.assertRaises(SystemExit):
                ta.main(args[:-1] + [str(d / "out2")])


class Compare(unittest.TestCase):
    def test_report(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            lines = d / "lines.jsonl"
            lines.write_text("".join(json.dumps({"id": r}) + "\n" for r in ("JS00001", "JS00002", "JS00003")), encoding="utf-8")
            refs = d / "refs.json"
            refs.write_text(json.dumps({"refs": {"ja-ref-base": {"job_id": "JS00002-base-s17"},
                                                 "ja-ref-fish": {"job_id": "JS00003-d11-master-s17"}}}), encoding="utf-8")
            q = lambda jid, rej: {"job_id": jid, "accept": not rej, "reject": rej, "flag": []}   # noqa: E731
            qc = [q("JS00001-fe1-d11-s17", []), q("JS00002-fe1-d11-s17", ["Q8:spk"]), q("JS00003-fe1-d11-s17", ["Q2:ter"]),
                  q("JS00001-fe1-base-s17", []), q("JS00002-fe1-base-s17", []), q("JS00003-fe1-base-s17", ["EDGE-01:tail"]),
                  q("JS00001-fe1-d11-s29", ["Q2:ter"]),                                          # another seed: ignored
                  q("JS00002-fe1-reffish-s17", []), q("JS00003-fe1-reffish-s17", [])]
            (d / "qc.jsonl").write_text("".join(json.dumps(r) + "\n" for r in qc), encoding="utf-8")
            spk = {"items": {f"audio/{r['job_id']}.flac": {"cos": c, "seconds": s} for r, c, s in
                             zip(qc, (0.80, 0.66, 0.75, 0.82, 0.83, 0.71, 0.5, 0.78, 0.90), (3, 3, 3, 3, 3, 3, 3, 1.5, 3))}}
            (d / "spk.json").write_text(json.dumps(spk), encoding="utf-8")
            judge = [{"job_id": "JS00001-fe1-d11-s17", "status": "OK",
                      "answer": {"chinese_reading": ["窓"], "omitted": [], "misread": [], "verdict": "problem"}},
                     {"job_id": "JS00002-fe1-base-s17", "status": "OK",
                      "answer": {"chinese_reading": [], "omitted": [], "misread": [], "verdict": "ok"}}]
            (d / "judge.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in judge), encoding="utf-8")
            out = d / "cmp.json"
            self.assertEqual(ta.main(["compare", "--lines", str(lines), "--refs", str(refs), "--qc", str(d / "qc.jsonl"),
                                      "--spk", str(d / "spk.json"), "--judge", str(d / "judge.jsonl"), "--out", str(out)]), 0)
            r = json.loads(out.read_text(encoding="utf-8"))["arms"]
            fe = r["fe1-d11"]
            self.assertEqual((fe["qc_accepted"], fe["with_qc"], fe["spk01"]["median"], fe["spk01"]["ge_0.70"]), (1, 3, 0.75, 2))
            self.assertEqual(fe["judge"]["xtalk"], 1)
            self.assertEqual(fe["judge"]["words"]["xtalk"], {"窓": 1})
            self.assertEqual(fe["q8_only_rejects"], ["JS00002"])
            self.assertEqual(fe["q8_floor_yield"]["0.70/1.2s"], 1)
            self.assertEqual(fe["q8_floor_yield"]["0.65/1.2s"], 2)             # JS00002 at 0.66 passes a 0.65 floor
            self.assertEqual(r["fe1-base"]["qc_accepted_and_judge_ok"], 1)
            self.assertEqual(r["fe1-reffish"]["own_reference_line"]["row"], "JS00003")
            mixed = r["mixed:fe1-d11+fe1-base"]
            self.assertEqual((mixed["covered"], mixed["from_second"], mixed["uncovered"]), (2, 1, ["JS00003"]))
            self.assertEqual(r["mixed:fe1-base+fe1-d11"]["from_second"], 0)            # Base first: Fish never needed
            self.assertFalse(ta.accepted_at({"reject": ["Q8:spk"]}, None, 0.6, 1.2))     # never passes by absence
            # combos: --own reports an arm's reference line apart; --exclude drops rows from every arm
            out2 = d / "cmp2.json"
            self.assertEqual(ta.main(["compare", "--lines", str(lines), "--refs", str(refs), "--qc", str(d / "qc.jsonl"),
                                      "--spk", str(d / "spk.json"), "--arms", "fe1-d11,fe1-reffish", "--own", "fe1-d11=JS00001",
                                      "--exclude", "JS00003", "--out", str(out2)]), 0)
            r2 = json.loads(out2.read_text(encoding="utf-8"))
            self.assertEqual((r2["lines"], r2["excluded_rows"]), (2, ["JS00003"]))
            self.assertEqual(r2["arms"]["fe1-d11"]["own_reference_line"]["row"], "JS00001")
            self.assertNotIn("own_reference_line", r2["arms"]["fe1-reffish"])          # its line was excluded
            self.assertEqual(r2["arms"]["fe1-d11"]["with_qc"], 2)
            self.assertEqual(ta.JOB_ID.match("JP00032-c1own-tired_flat-s17")["arm"], "c1own-tired_flat")


if __name__ == "__main__":
    unittest.main()
