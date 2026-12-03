"""CPU tests for ja_judge.py (Japanese reading judge) and the judge profiles of emo_judge.py: no network, no key."""
import io
import json
import sys
import tempfile
import unittest
import wave
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import emo_judge as ej  # noqa: E402
import ja_judge as jj  # noqa: E402


def tiny_wav(path, n=800):
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(16000)
        w.writeframes(b"\x00\x01" * n)
    Path(path).write_bytes(buf.getvalue())


class Fake:
    def __init__(self, content):
        self.calls, self.content = [], content

    def __call__(self, url, headers, body):
        self.calls.append((url, dict(headers), json.loads(body)))
        return {"choices": [{"message": {"content": self.content}}]}


class JaJudge(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.d = Path(self.tmp.name)
        tiny_wav(self.d / "a.wav")
        self.items = [{"job_id": "a", "path": str(self.d / "a.wav"), "text": "予想より低い。", "lang": "ja"}]
        key = self.d / "keys.txt"
        key.write_text("qwen: sk-qwen-not-real\ndeepseek: sk-deep-not-real\n", encoding="utf-8")
        self.env = {ej.KEY_ENV: str(key)}

    def tearDown(self):
        self.tmp.cleanup()

    def test_validate_and_flags(self):
        a = jj.validate({"chinese_reading": [" 予想 "], "omitted": None, "misread": [], "verdict": "OK"})
        self.assertEqual(a, {"chinese_reading": ["予想"], "omitted": [], "misread": [], "verdict": "problem"})
        self.assertEqual(jj.validate({"chinese_reading": [], "omitted": [], "misread": []})["verdict"], "ok")
        for bad in ({"chinese_reading": "予想"}, {"omitted": [""]}, {"misread": [1]}, {"misread": ["x"] * 21}, []):
            with self.assertRaises(ValueError):
                jj.validate(bad)
        self.assertEqual(jj.flags(a), ["JA-XTALK:予想"])
        self.assertEqual(jj.flags({"chinese_reading": [], "omitted": ["昼"], "misread": ["1階"]}),
                         ["JA-OMIT:昼", "JA-MISREAD:1階"])
        self.assertEqual(jj.flags(None), [])

    def test_profile_request_and_cache(self):
        t = Fake(json.dumps({"chinese_reading": ["予想"], "omitted": [], "misread": [], "verdict": "problem"}))
        kw = dict(base_url="https://judge.invalid/v1", model="m", provider="p", cache_dir=self.d / "c", transport=t,
                  env=self.env, key_label="qwen", audio_data_uri=True, profile=jj.JA_READING)
        counts = ej.judge_items(self.items, self.d / "o.jsonl", **kw)
        self.assertEqual(counts, {"OK": 1, "verdict:problem": 1})
        body = t.calls[0][2]
        self.assertEqual(body["messages"][0]["content"], jj.SYSTEM_PROMPT)
        self.assertNotIn("reference", json.dumps(body["messages"][1]["content"][0]))
        self.assertEqual(t.calls[0][1]["Authorization"], "Bearer sk-qwen-not-real")
        row = ej.read_jsonl(self.d / "o.jsonl")[0]
        self.assertEqual(row["schema"], jj.SCHEMA)
        self.assertEqual(ej.judge_items(self.items, self.d / "o2.jsonl", **kw), {"CACHED": 1, "verdict:problem": 1})
        self.assertEqual(len(t.calls), 1)
        wav = (self.d / "a.wav").read_bytes()
        emo = ej.prompt_sha256(ej.build_body("m", "x", "ja", wav), "p")
        ja = ej.prompt_sha256(ej.build_body("m", "x", "ja", wav, profile=jj.JA_READING), "p", jj.SCHEMA)
        self.assertNotEqual(emo, ja)                                       # two judges never share a cache entry
        self.assertEqual(emo, ej.prompt_sha256(ej.build_body("m", "x", "ja", wav, profile=ej.EMO), "p"))


if __name__ == "__main__":
    unittest.main()
