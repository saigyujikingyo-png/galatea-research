"""Unit tests for apply_control.py (stdlib only): python -m unittest test_apply_control"""
import json
import unittest
from pathlib import Path

from apply_control import apply

HERE = Path(__file__).resolve().parent
CMAP = json.loads((HERE / "control-c1.json").read_text(encoding="utf-8"))


def rec(i, anchor, text="好的。"):
    return {"id": f"x{i}", "anchor": anchor, "text": text, "fish_control": text, "coords": [0, 0, 0, 0]}


class ApplyControl(unittest.TestCase):
    def test_every_anchor_maps_and_order_kept(self):
        anchors = ["study_daily", "late_night_low", "curious_light", "gentle_steady", "tired_flat", "mid"]
        out = apply([rec(i, a) for i, a in enumerate(anchors)], CMAP)
        self.assertEqual([r["id"] for r in out], [f"x{i}" for i in range(len(anchors))])
        self.assertEqual([r["teacher_ref"] for r in out],
                         ["d11-master", "c1-late_night_low", "c1-curious_light", "d11-master", "c1-tired_flat", "d11-master"])
        self.assertEqual(out[1]["text"], out[1]["fish_control"])

    def test_unknown_anchor_and_tagged_text_refused(self):
        with self.assertRaises(ValueError):
            apply([rec(0, "loud")], CMAP)
        r = rec(1, "study_daily")
        r["fish_control"] = "[curious] " + r["text"]
        with self.assertRaises(ValueError):
            apply([r], CMAP)

    def test_map_references_are_hashed(self):
        for name, ref in CMAP["references"].items():
            self.assertRegex(ref["wav_sha256"], r"^[0-9a-f]{64}$", name)
        self.assertEqual(set(CMAP["anchor_to_reference"].values()), set(CMAP["references"]))


if __name__ == "__main__":
    unittest.main()
