"""Dry-run tests for render_candidates.py. Standard library only; run `python -I test_render_candidates.py`."""
import copy
import hashlib
import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))  # -I drops the script directory; this folder only holds our own modules
import render_candidates as rc  # noqa: E402

FIXTURE = HERE / "fixtures" / "corpus-fixture"
INVALID = HERE / "fixtures" / "corpus-invalid"
CANDIDATES = HERE / "candidates.json"
FISH = HERE / "fish-s2pro.json"


def plan(corpus=FIXTURE, candidates=CANDIDATES, fish=FISH, stages=rc.DEFAULT_STAGES):
    manifest, jobs, *_ = rc.build_plan(candidates, fish, corpus, stages)
    return manifest, jobs


class Workspace:
    """Temporary copies of configs/corpus for mutation tests."""

    def __enter__(self):
        self.dir = Path(tempfile.mkdtemp(prefix="va-test-"))
        self.corpus = self.dir / "corpus"
        shutil.copytree(FIXTURE, self.corpus)
        self.cand = json.loads(CANDIDATES.read_text(encoding="utf-8"))
        self.fish = json.loads(FISH.read_text(encoding="utf-8"))
        return self

    def write(self):
        c, f = self.dir / "candidates.json", self.dir / "fish-s2pro.json"
        c.write_text(json.dumps(self.cand, ensure_ascii=False), encoding="utf-8")
        f.write_text(json.dumps(self.fish, ensure_ascii=False), encoding="utf-8")
        return c, f

    def __exit__(self, *exc):
        shutil.rmtree(self.dir, ignore_errors=True)


class DryRunTests(unittest.TestCase):
    def test_fixture_plans_without_errors(self):
        manifest, jobs = plan()
        self.assertEqual(manifest["validation"]["errors"], [])
        self.assertEqual(manifest["status"], "DRY_RUN_PLANNED_NOT_RENDERED")
        by_stage = manifest["summary"]["by_stage"]
        self.assertEqual(by_stage["prescreen"]["jobs"], 15 * 12 * 2)  # fixture has 12 lines < quota 24
        self.assertEqual(by_stage["finalist"]["jobs"], 3 * 6 * 3)     # blind_pick x seeds 17/29/41
        self.assertEqual(by_stage["reference"]["jobs"], 3 * 4 * 6 + 3 * 6)  # + REF-M-SOFT contingency for unresolved slots
        self.assertEqual(by_stage["b2"]["jobs"], 3 * 2 * 2)           # 2 fresh lines left in the fixture
        self.assertEqual(by_stage["finalist"]["resolvable"], 0)       # slots still PENDING_SCREENING
        tpf = [j for j in jobs if j["job_id"].startswith("TPF-")]
        self.assertEqual(sorted(j["corpus_id"] for j in tpf), ["fx-ja-02", "fx-zhen-02"])
        self.assertFalse(any(j["resolvable"] for j in tpf))            # reference master still pending
        self.assertTrue(all(j["event_phase"] == "A" and j["leading_tag"] is None for j in jobs))
        self.assertEqual(manifest["event_phase"], "A")

    def test_manifest_binds_lock_and_metrics(self):
        manifest, _ = plan()
        lock = manifest["inputs"]["lock"]
        self.assertTrue(lock["sidecar_match"])
        self.assertTrue(lock["metric_spec"]["match"])
        self.assertEqual(manifest["lock_sha256"], hashlib.sha256((HERE / "voice_profile.lock").read_bytes()).hexdigest())
        self.assertEqual(lock["gates"], {"fish_code_licence_facl": "DECIDED_BY_USER", "preset_reference_for_fish": "DECIDED_BY_USER"})

    def test_stale_lock_pin_is_an_error(self):
        with Workspace() as ws:
            stale = ws.dir / "voice_profile.lock"
            stale.write_bytes((HERE / "voice_profile.lock").read_bytes() + b"# edited after pinning\n")
            (ws.dir / "voice_profile.lock.sha256").write_text((HERE / "voice_profile.lock.sha256").read_text(encoding="ascii"), encoding="ascii")
            c, f = ws.write()
            manifest, _, *_ = rc.build_plan(c, f, ws.corpus, rc.DEFAULT_STAGES, stale, HERE / "METRICS.zh-CN.md")
            self.assertIn("stale pin", "\n".join(manifest["validation"]["errors"]))

    def test_reference_master_instruct_rule(self):
        with Workspace() as ws:
            for slot, arm in zip(ws.cand["finalist_slots"], ("CV-SER-L0", "CV-VIV-L3", "VD-D2")):
                slot["arm_id"] = arm
            c, f = ws.write()
            manifest, jobs = plan(ws.corpus, c, f)
            self.assertEqual(manifest["validation"]["errors"], [])
            masters = {j["arm_id"]: j["instruct_key"] for j in jobs
                       if j["stage"] == "reference" and j["corpus_id"] == "ref-zh-en" and j["seed"] == 101}
            self.assertEqual(masters["F1"], "REF-M")          # preset L0 -> relaxed reference instruct
            self.assertEqual(masters["F2"], "L3")             # preset L3 keeps its own relaxed instruct
            self.assertEqual(masters["F3"], "D2")             # VoiceDesign keeps its description
            self.assertEqual(masters["F1.SOFT"], "REF-M-SOFT")
            self.assertEqual(masters["F2.SOFT"], "REF-M-SOFT")
            self.assertNotIn("F3.SOFT", masters)              # no soft contingency for VoiceDesign
            other = [j for j in jobs if j["stage"] == "reference" and j["arm_id"] == "F1" and j["corpus_id"] == "ref-zh"]
            self.assertTrue(all(j["instruct_key"] is None for j in other))  # only the zh-en master takes REF-M

    def test_b2_lines_are_fresh(self):
        manifest, _ = plan()
        p = manifest["plan"]
        heard = set(p["blind_pick"]) | set(p["long_listen"]["head_ids"]) | set(p["preflight"])
        self.assertEqual(sorted(p["b2_subset"]["ids"]), ["fx-en-02", "fx-zhen-03"])
        self.assertFalse(heard & set(p["b2_subset"]["ids"]))
        self.assertFalse(set(p["long_listen"]["excluded_ids"]) & {e["corpus_id"] for e in p["long_listen"]["entries"]})

    def test_one_call_per_line_and_no_splice(self):
        manifest, jobs = plan()
        conf = manifest["red_line_process_conformance"]
        self.assertTrue(conf["one_call_per_corpus_line"])
        self.assertEqual(conf["splices"], 0)
        self.assertEqual(conf["inserted_silence_inside_utterances"], 0)
        for j in jobs:
            self.assertEqual(j["synthesis"]["calls"], 1)
            self.assertIsNone(j["synthesis"]["derived_from"])

    def test_plan_is_deterministic(self):
        self.assertEqual(plan()[0]["jobs_sha256"], plan()[0]["jobs_sha256"])

    def test_prescreen_matrix(self):
        cand = json.loads(CANDIDATES.read_text(encoding="utf-8"))
        arms = [a for a in cand["arms"] if a["stage"] == "prescreen"]
        self.assertEqual(len(arms), 15)
        for speaker in ("Serena", "Vivian", "Sohee"):
            levels = sorted(a["instruct"] or "L0" for a in arms if a.get("speaker") == speaker)
            self.assertEqual(levels, ["L0", "L1", "L2", "L3"])
        self.assertEqual(sorted(a["instruct"] for a in arms if a["call"] == "generate_voice_design"), ["D1", "D2", "D3"])
        self.assertFalse(any(a["finalist_eligible"] for a in cand["optional_probe_arms"]))
        self.assertTrue(all(s["arm_id"] == rc.PENDING for s in cand["finalist_slots"]))

    def test_invalid_corpus_is_reported(self):
        manifest, _ = plan(corpus=INVALID)
        errors = "\n".join(manifest["validation"]["errors"])
        for needle in ("duplicate id 'bad-01'", "lang 'fr'", "square brackets", "uses contains ['sing']",
                       "truncation_points [0, 99]", "not a file-safe identifier", "category must be",
                       "text must be", "uses must be a non-empty list", "invalid JSON", "missing-id"):
            self.assertIn(needle, errors)
        self.assertEqual(manifest["status"], "DRY_RUN_VALIDATION_FAILED")

    def test_forbidden_style_terms_rejected(self):
        with Workspace() as ws:
            ws.cand["instruct_texts"]["L1"]["zh"] += "稍微撒娇一点。"
            c, f = ws.write()
            errors = "\n".join(plan(ws.corpus, c, f)[0]["validation"]["errors"])
            self.assertIn("forbidden style terms", errors)

    def test_reference_leakage_rejected(self):
        with Workspace() as ws:
            ref = ws.cand["reference_clips"]["texts"]["zh"]
            with open(ws.corpus / rc.CORPUS_FILE, "a", encoding="utf-8") as fh:
                fh.write(json.dumps({"id": "leak-01", "category": "daily", "text": ref, "lang": "zh", "uses": ["listen"]},
                                    ensure_ascii=False) + "\n")
            c, f = ws.write()
            errors = "\n".join(plan(ws.corpus, c, f)[0]["validation"]["errors"])
            self.assertIn("reference leakage", errors)

    def test_instruct_on_06b_customvoice_rejected(self):
        with Workspace() as ws:
            arm = copy.deepcopy(ws.cand["arms"][1])
            arm.update(id="CV06-SER-L1", model="qwen3-tts-0.6b-customvoice")
            ws.cand["models"]["qwen3-tts-0.6b-customvoice"]["speakers"] = ws.cand["models"]["qwen3-tts-1.7b-customvoice"]["speakers"]
            ws.cand["arms"].append(arm)
            c, f = ws.write()
            errors = "\n".join(plan(ws.corpus, c, f)[0]["validation"]["errors"])
            self.assertIn("silently drops instruct", errors)

    def test_fish_chunk_length_must_cover_each_line(self):
        with Workspace() as ws:
            ws.fish["sampling"]["chunk_length"] = 40
            c, f = ws.write()
            errors = "\n".join(plan(ws.corpus, c, f)[0]["validation"]["errors"])
            self.assertIn("chunk_length 40", errors)

    def test_phase_a_rejects_any_fish_tag(self):
        with Workspace() as ws:
            ws.fish["arms"][0]["leading_tag"] = "[calm, relaxed conversational tone]"
            c, f = ws.write()
            errors = "\n".join(plan(ws.corpus, c, f)[0]["validation"]["errors"])
            self.assertIn("phase A allows no tags", errors)

    def test_gate_mirror_must_match_lock(self):
        with Workspace() as ws:
            ws.fish["gates"]["fish_code_licence_facl"] = "PENDING_USER"
            c, f = ws.write()
            errors = "\n".join(plan(ws.corpus, c, f)[0]["validation"]["errors"])
            self.assertIn("does not mirror the lock", errors)

    def test_resolved_slot_reuses_prescreen_renders(self):
        with Workspace() as ws:
            ws.cand["finalist_slots"][0]["arm_id"] = "CV-SER-L2"
            c, f = ws.write()
            manifest, jobs = plan(ws.corpus, c, f)
            self.assertEqual(manifest["validation"]["errors"], [])
            prescreen_ids = {j["job_id"] for j in jobs if j["stage"] == "prescreen"}
            f1 = [j for j in jobs if j["stage"] == "finalist" and j["arm_id"] == "F1"]
            self.assertTrue(all(j["resolvable"] for j in f1))
            reused = [j for j in f1 if j["reuse_of"]]
            self.assertTrue(reused and all(j["reuse_of"] in prescreen_ids for j in reused))
            self.assertTrue(all(j["seed"] in (17, 29) for j in reused))  # seed 41 is new

    def test_user_pick_routes_fish_pick_jobs(self):
        with Workspace() as ws:
            ws.cand["finalist_slots"][1]["arm_id"] = "VD-D2"
            ws.cand["user_pick"]["slot"] = "F2"
            ws.fish["reference"]["clip_sha256"]["F2"] = "ab" * 32
            c, f = ws.write()
            manifest, jobs = plan(ws.corpus, c, f)
            self.assertEqual(manifest["validation"]["errors"], [])
            pick = [j for j in jobs if j["arm_id"] == "FISH-PLAIN.PICK"]
            self.assertTrue(pick and all(j["reference_slot"] == "F2" and j["resolvable"] for j in pick))
            ws.cand["user_pick"]["slot"] = "F3"  # unresolved slot cannot be the pick
            c, f = ws.write()
            self.assertIn("user_pick.slot", "\n".join(plan(ws.corpus, c, f)[0]["validation"]["errors"]))

    def test_long_listen_identical_across_slots(self):
        manifest, jobs = plan()
        ll = [j for j in jobs if j["stage"] == "long-listen"]
        per_slot = {}
        for j in ll:
            per_slot.setdefault(j["arm_id"], []).append((j["programme_position"], j["corpus_id"], j["seed"]))
        self.assertEqual(len(set(map(tuple, per_slot.values()))), 1)
        info = manifest["plan"]["long_listen"]
        self.assertEqual([e["corpus_id"] for e in info["entries"][:2]], ["fx-zh-04", "fx-zh-03"])  # monologue head first
        self.assertEqual(info["gaps_s"][0], 0.8)
        self.assertEqual(len(info["gaps_s"]), len(info["entries"]) - 1)
        self.assertTrue(all(0.6 <= g <= 1.2 for g in info["gaps_s"]))

    def test_listening_set_shapes(self):
        self.assertEqual(rc.parse_listening_set(["a", "b"])[0], {"blind_pick": ["a", "b"]})
        self.assertEqual(rc.parse_listening_set([{"id": "a"}])[0], {"blind_pick": ["a"]})
        self.assertEqual(rc.parse_listening_set({"items": [{"id": "a"}]})[0], {"blind_pick": ["a"]})
        self.assertEqual(rc.parse_listening_set({"sets": {"s2": ["b"], "s1": {"ids": ["a"]}}})[0], {"s2": ["b"], "s1": ["a"]})
        corpus_shape = {"corpus": "x.jsonl", "blind_pick": {"purpose": "p", "ids": ["a"]}, "long_listen": {"ids": ["d1", "d2"]}}
        self.assertEqual(rc.parse_listening_set(corpus_shape)[0], {"blind_pick": ["a"], "long_listen": ["d1", "d2"]})
        with self.assertRaises(ValueError):
            rc.parse_listening_set({"unknown": 1})

    def test_pause_mark_objects_validated(self):
        errors, warnings = [], []
        row = {"id": "x", "category": "a", "text": "嗯，好的。", "lang": "zh", "uses": ["listen"],
               "pause_marks": [{"at": 2, "kind": "comma"}, {"at": 9, "kind": "sigh"}]}
        self.assertFalse(rc.validate_row(row, "t", errors, warnings))
        self.assertTrue(any("pause_marks" in e for e in errors))
        self.assertTrue(any("sigh" in w for w in warnings))
        self.assertEqual(rc.licensed_pauses({"text": "嗯，好的。", "pause_marks": [{"at": 2, "kind": "breath"}]}), 3)

    def test_gpu_mode_refuses_without_confirmation(self):
        out = Path(tempfile.mkdtemp(prefix="va-gpu-")) / "out"
        self.assertEqual(rc.main(["--gpu", "--out", str(out)]), 2)
        self.assertNotIn("torch", sys.modules)
        self.assertFalse(out.exists())

    def test_missing_corpus_is_input_missing(self):
        out = Path(tempfile.mkdtemp(prefix="va-nc-")) / "out"
        self.assertEqual(rc.main(["--dry-run", "--corpus-dir", str(out.parent / "nope"), "--out", str(out)]), 2)


TARGET_ORIGINAL = "每天在书房陪伴 16 小时不累耳、温柔自然、有呼吸感、中英混排不鬼畜的年轻女声"
TARGET_REFINED = "书房陪伴 16 小时不累耳、近麦低声压、略带气声、中英切换自然、毫无播音腔的年轻女声"


class LockTests(unittest.TestCase):
    def setUp(self):
        self.raw = (HERE / "voice_profile.lock").read_bytes()
        self.text = self.raw.decode("utf-8")

    def test_lock_new_keys_parse_as_yaml(self):
        try:
            import yaml
        except ImportError:
            self.skipTest("PyYAML not installed")
        d = yaml.safe_load(self.text)
        p = d["pre_distillation_checks"]["pilot_p1"]
        self.assertEqual(p["result"], "PASSED_PER_USER")
        self.assertEqual(set(p["style_meter"]), {"file", "sha256", "script", "script_sha256"})   # no stray keys
        self.assertIn("meter-v1.json", p["style_meter"]["file"])
        self.assertEqual(set(p["qc"]), {"script", "version", "sha256"})
        self.assertEqual(p["qc"]["version"], "1.2")
        self.assertEqual(len(d["pre_distillation_checks"]["hardware_user_verbatim"]), 2)

    def test_lock_red_lines_target_and_pin(self):
        for line in ("严禁逐词拼接", "严禁人为拉长词间静音", "严禁擅自回落机械音或调高起音爆破感",
                     "任何声学/房间/截词测试必须使用完整自然语流一次性合成，波形包络难切由信号算法解决，不许糟蹋听感放水",
                     TARGET_ORIGINAL, TARGET_REFINED, "以后不执着于旧参考音色"):
            self.assertIn(line, self.text)
        self.assertIn("status: LOCKED", self.text)       # identity locked by the user's blind pick 2026-11-22
        self.assertIn("source_arm: VD-D1", self.text)
        self.assertIn("red_lines: ACTIVE_NOW", self.text)
        self.assertNotIn("\t", self.text)
        pin = (HERE / "voice_profile.lock.sha256").read_text(encoding="ascii").split()[0]
        self.assertEqual(pin, hashlib.sha256(self.raw).hexdigest(), "voice_profile.lock.sha256 is stale")

    def test_v021_definitions(self):
        metrics = (HERE / "METRICS.zh-CN.md").read_text(encoding="utf-8")
        for needle in ("version: 1.4.1", "variant: distilled_student", "precedence:", "ACOUSTIC-AESTHETICS", "PR #301",
                       "min(1, floor(speech_seconds / 8))", "-26 dBov", "D-CONTOUR", "FLAG_LISTENING_NON_GATING",
                       "P_anchor(study_daily)", "version: metrics/0.2.1"):
            self.assertIn(needle, self.text)
        for needle in ("metrics/0.2.1", "C11 发声秒数", "END-01", "END-02", "BCH-01", "−26 dBov", "P_anchor(`study_daily`)"):
            self.assertIn(needle, metrics)

    def test_target_words_recorded_only_in_the_lock(self):
        for path in sorted(HERE.glob("*.md")) + sorted(HERE.glob("*.json")):
            text = path.read_text(encoding="utf-8")
            for words in (TARGET_ORIGINAL, TARGET_REFINED):
                self.assertNotIn(words, text, f"{path.name} restates the target; reference voice_profile.lock instead")

    def test_event_table_and_gates(self):
        for needle in ("phase_A:", "phase_B:", "live:", "tags: none", '"[inhale]"', '"[sigh]"', '"[chuckle]"',
                       "stacking: at most one inhale plus one other event per line", "rate_limits_per_minute_of_her_speech"):
            self.assertIn(needle, self.text)
        self.assertIn("预置也可以", self.text)                  # preset gate: the user's own words
        self.assertIn("允许蒸馏，本项目非商用", self.text)        # FACL gate: the user's own words
        self.assertEqual(len(rc.re.findall(r"^[ \t]+status: DECIDED_BY_USER", self.text, rc.re.M)), 2)
        self.assertIn("hardware: a separate 1x H200, billed per minute", self.text)   # lock 1.3.0 (user 2026-11-26)
        self.assertIn("语音现在就去单独H200蒸馏", self.text)
        self.assertIn("accept_seconds_after_trim: [9, 12]", self.text)

    def test_metric_spec_and_corpus_pins(self):
        recorded = rc.re.search(r"^metric_spec:[ \t]*\n(?:[ \t]+.*\n)*?[ \t]+sha256:[ \t]*(\S+)", self.text, rc.re.M).group(1)
        self.assertEqual(recorded, hashlib.sha256((HERE / "METRICS.zh-CN.md").read_bytes()).hexdigest())
        corpus = HERE / "corpus" / "natural-flow.zh-CN.jsonl"
        if corpus.is_file():
            pin = rc.re.search(r"natural_flow:[ \t]*\{[^}]*sha256:[ \t]*([0-9a-f]{64})", self.text).group(1)
            self.assertEqual(pin, hashlib.sha256(corpus.read_bytes()).hexdigest())


if __name__ == "__main__":
    unittest.main(verbosity=2)
