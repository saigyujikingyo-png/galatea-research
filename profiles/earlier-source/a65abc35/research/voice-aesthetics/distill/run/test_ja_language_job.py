"""Synthetic tests for the operator's release/return handoff; models are supplied by a stub."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import ja_language_job as job


class JobTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.pkg = self.root / "release"
        self.here = self.pkg / "research/voice-aesthetics/distill/run"
        self.here.mkdir(parents=True)
        self.panel = self.pkg / "inputs/panel.json"
        self.panel.parent.mkdir()
        self.items = [{"id": "fixture-a", "seed": 99}, {"id": "fixture-b", "seed": 21}]
        job.write_json(self.panel, {"schema": "galatea.ja-language-panel.v1", "items": self.items})
        job.write_json(self.panel.with_name("assets.json"), {})
        files = {p.relative_to(self.pkg).as_posix(): job.digest(p) for p in self.pkg.rglob("*") if p.is_file()}
        job.write_json(self.pkg / "MANIFEST.json", {"schema": "galatea.ja-language-package.v1", "files": files})
        self.manifest = job.digest(self.pkg / "MANIFEST.json")
        self.pin = ["--manifest-sha256", self.manifest]
        self.out = self.root / "run"
        self.args = ["run", *self.pin, "--out", str(self.out)]
        for name in ("base", "epoch8", "master", "whisper"):
            path = self.root / name
            if name == "master":
                path.touch()
            else:
                path.mkdir()
            self.args.extend([f"--{name}", str(path)])
        self.calls = []
        self.drop = False
        self.stale_asr = False
        self.allow_score = False
        bind = patch.object(job, "HERE", self.here)
        bind.start()
        self.addCleanup(bind.stop)
        bind = patch.object(job, "call", self.invoke)
        bind.start()
        self.addCleanup(bind.stop)

    def invoke(self, python, script, *args):
        def arg(opt):
            return args[args.index(opt) + 1]

        if script == "ja_language_render.py":
            model = arg("--model")
            self.calls.append(model)
            for arm in (name for name in job.NAMES if name.startswith(model + "-")):
                loc = arg("--out") / arm
                loc.mkdir(exist_ok=True, parents=True)
                (loc / "items-ja.jsonl").write_text("fixture\n", encoding="utf-8")
                job.write_json(loc / "render.json", {"complete": True, "arm": arm,
                               "rows": [{"id": r["id"], "wav_sha256": "a" * 64} for r in self.items]})
        elif args[0] == "transcribe":
            self.calls.append("transcribe")
            loc = arg("--out")
            loc.mkdir(exist_ok=True)
            ids = [f"{arm}/{r['id']}/" + "a" * 64 for arm in job.NAMES for r in self.items]
            raw = loc / "asr.jsonl"
            raw.write_text("".join(json.dumps({"job_id": k}) + "\n" for k in (ids[:-1] if self.drop else ids)),
                           encoding="utf-8")
            bindings = {arm: {"render_sha256": job.digest(self.out / "renders" / arm / "render.json"),
                              "items_sha256": job.digest(self.out / "renders" / arm / "items-ja.jsonl")} for arm in job.NAMES}
            if self.stale_asr:
                bindings["epoch8-japanese"]["render_sha256"] = "0" * 64
            job.write_json(loc / "receipt.json", {"complete": True, "jobs": len(ids), "asr_sha256": job.digest(raw),
                           "renders": bindings,
                           "panel_sha256": job.digest(arg("--panel")), "assets_sha256": job.digest(arg("--assets"))})
        else:
            self.assertTrue(self.allow_score)
            self.calls.append("independent-score")
            job.write_json(arg("--out"), {})

    def test_operator_and_reviewer_are_separate(self):
        job.main(["verify", *self.pin])
        job.main(self.args)
        self.assertEqual(self.calls, ["base", "epoch8", "transcribe"])
        self.assertEqual(job.load(self.out / "RETURN_READY.json")["expected_utterances"], 8)
        with self.assertRaises(FileExistsError):
            job.main(self.args)
        self.allow_score = True
        score = ["score", *self.pin, "--data", str(self.out), "--out", str(self.root / "review.json"),
                 "--return-sha256", job.digest(self.out / "RETURN_READY.json")]
        with self.assertRaisesRegex(ValueError, "supplied by the experimenter"):
            job.main([*score[:-1], "0" * 64])
        job.main(score)
        (self.out / "asr/receipt.json").write_text("{}", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "evidence"):
            job.main(score)
        self.assertEqual(self.calls[-1], "independent-score")

    def test_missing_asr_or_extra_code_refused(self):
        self.drop = True
        with self.assertRaisesRegex(ValueError, "one bound transcript"):
            job.main(self.args)
        self.assertFalse((self.out / "RETURN_READY.json").exists())
        (self.here / "unlisted.py").touch()
        with self.assertRaisesRegex(ValueError, "extra files"):
            job.main([*self.args, "--resume"])

    def test_asr_from_other_render_is_rejected(self):
        self.stale_asr = True
        with self.assertRaisesRegex(ValueError, "one bound transcript"):
            job.main(self.args)
        self.assertFalse((self.out / "RETURN_READY.json").exists())

    def test_changed_file_and_wrong_manifest_refused_before_run(self):
        with self.assertRaisesRegex(ValueError, "issued digest"):
            job.main(["verify", "--manifest-sha256", "0" * 64])
        self.panel.write_text("{}", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "file changed"):
            job.main(self.args)
        self.assertEqual(self.calls, [])


if __name__ == "__main__":
    unittest.main()
