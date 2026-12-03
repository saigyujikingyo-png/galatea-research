"""Unit tests for expand_run's top-up helpers (no network). Run: python -I -B test_expand_run.py"""
import json
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import expand_plan as ep  # noqa: E402
import expand_run as er  # noqa: E402


class TopUp(unittest.TestCase):
    def setUp(self):
        self.units = ep.units()
        self.i = next(i for i, u in enumerate(self.units) if u["length"] == "L")
        u = self.units[self.i]
        self.key = json.loads(json.dumps(er.unit_key(u["kind"], u["category"], u.get("anchor"), u.get("anchors"),
                                                     u["subcat"], u["length"], u["mix"])))

    def test_ids_use_their_own_prefix(self):
        bs = er.unit_batches(self.units, [{"unit": self.i, "need": 3, "key": self.key}], "X1")
        self.assertTrue(bs and all(b["batch_id"].startswith("fuX1-u") for b in bs))
        self.assertGreaterEqual(sum(b["n_request"] for b in bs), 9)

    def test_key_mismatch_is_refused(self):
        wrong = list(self.key)
        wrong[-1] = "M0" if wrong[-1] != "M0" else "M1"
        with self.assertRaises(SystemExit):
            er.unit_batches(self.units, [{"unit": self.i, "need": 1, "key": wrong}], "X1")

    def test_error_responses_are_not_done(self):
        with tempfile.TemporaryDirectory() as d:
            r = Path(d) / "responses"
            r.mkdir()
            content = lambda c: json.dumps({"response": {"choices": [{"message": {"content": c}}]}})
            (r / "ok.json").write_text(content(json.dumps({"lines": [{"text": "好。"}]})), encoding="utf-8")
            (r / "bad.json").write_text(json.dumps({"response": {"error": "HTTPError"}}), encoding="utf-8")
            (r / "broken.json").write_text("{", encoding="utf-8")
            (r / "garbled.json").write_text(content("not json"), encoding="utf-8")
            (r / "nolines.json").write_text(content(json.dumps({"text": "x"})), encoding="utf-8")
            (r / "empty.json").write_text(json.dumps({"response": {"choices": []}}), encoding="utf-8")
            self.assertEqual(er.done_ids(Path(d)), {"ok"})

    def test_plan_hash_is_stable(self):
        self.assertEqual(ep.plan_sha256(self.units), ep.plan_sha256(ep.units()))


if __name__ == "__main__":
    unittest.main()
