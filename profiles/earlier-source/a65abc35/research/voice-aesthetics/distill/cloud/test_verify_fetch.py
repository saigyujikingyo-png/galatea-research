"""Stdlib tests for verify_fetch.py: python -B -m unittest test_verify_fetch (run inside distill/cloud)."""
import hashlib
import tempfile
import unittest
from pathlib import Path

import verify_fetch as vf


class VerifyFetch(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.d = Path(self.tmp.name)
        files = {"labels.jsonl": b"a", "render/audio/x.flac": b"b"}
        for e in (0, 1, 2):
            files[f"sft/checkpoint-epoch-{e}/model.safetensors"] = bytes([e])
        lines = []
        for name, data in files.items():
            p = self.d / name
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(data)
            lines.append(f"{hashlib.sha256(data).hexdigest()}  ./{name}")
        (self.d / "SHA256SUMS").write_text("\n".join(lines) + "\n", encoding="utf-8")
        (self.d / "sft/checkpoint-epoch-0/model.safetensors").unlink()   # left on the machine by design

    def tearDown(self):
        self.tmp.cleanup()

    def test_passes_when_only_old_checkpoints_are_missing(self):
        res = vf.check(self.d, 2)
        self.assertTrue(res["ok"], res)
        self.assertEqual((res["checked"], res["skipped_old_checkpoints"]), (4, 1))

    def test_missing_ordinary_file_fails(self):
        (self.d / "render/audio/x.flac").unlink()
        res = vf.check(self.d, 2)
        self.assertFalse(res["ok"])
        self.assertEqual(res["missing"], ["./render/audio/x.flac"])

    def test_missing_kept_checkpoint_fails(self):
        (self.d / "sft/checkpoint-epoch-2/model.safetensors").unlink()
        self.assertFalse(vf.check(self.d, 2)["ok"])

    def test_changed_file_fails(self):
        (self.d / "labels.jsonl").write_bytes(b"changed")
        res = vf.check(self.d, 2)
        self.assertFalse(res["ok"])
        self.assertEqual(res["mismatch"], ["./labels.jsonl"])


if __name__ == "__main__":
    unittest.main()
