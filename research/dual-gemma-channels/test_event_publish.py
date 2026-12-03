"""CPU controls for native artifact custody, complete split coverage and restart."""
import asyncio
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from contextlib import ExitStack, asynccontextmanager, redirect_stdout
from io import StringIO
import sys
from zipfile import ZipFile
import unittest
from unittest.mock import Mock, patch

import event_publisher as cli
import event_publish_native as native

import torch

import event_publish_shard as shards
from event_publish_plan import FULL_INDEX, RETURNS, atomic_json, file_sha, folder
from event_publisher import acquire, checked_rights, jobs_for, select_returns, worker_jobs
from pilot_worker import tensor_sha


class PublishedShards(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.pair = "1" * 24
        self.events = ["a" * 24, "b" * 24]
        self.job = {"split": "fit", "number": 0, "pairs": [self.pair]}
        self.book = {"run": "new-run", "panel": "full", "jobs": [self.job]}
        self.raw = {self.pair: {"pair": self.pair, "members": [
            {"event": event, "target": 1-i, "png_sha256": "p", "pixel_sha256": "rgb"}
            for i, event in enumerate(self.events)]}}
        self.old = [{"uid": "old-" + event, "tokens": 2, "expanded_ids_sha256": "expanded",
                     "lexical_sha256": "words"} for event in self.events]
        self.source = SimpleNamespace(sha="old-capture", data_sha="raw-archive", raw=self.raw,
                                      pair=lambda k: (self.raw[k], self.old))
        self.runtime = {"verified_model_files": shards.ASSETS | shards.SHARDS |
                       {"model.safetensors.index.json": shards.INDEX_FILE},
                        "engine_version": "0.32.0", "device": {"uuid": "fixture", "sm": [12, 1]},
                        "worker": {"model_class": "Gemma4ForConditionalGeneration",
                                   "global_sites": [6, 12, 18, 24, 30], "packed_methods": ["fixture"],
                                   "device_capability": [12, 1]}}
        self.raw_shard = self.root / folder(self.job)
        self.progress = self.raw_shard.parent / "progress"
        self.calls = []

    def capture(self, fault=None):
        # Execute the real shard journal. Only the tensor source/reader sections are synthetic.
        async def take(pair, i, archive, old, *, out):
            event = pair["members"][i]["event"]
            self.calls.append(event)
            if fault == ("before", i):
                raise RuntimeError("lost before a complete row")
            row = {"event": event, "length": 2, "uid": "new-" + event}
            target = out / ("right-" + event + ".pt")
            with target.open("xb") as handle:
                torch.save({"row": row}, handle)
            if fault == ("after", i):
                raise RuntimeError("lost after row before receipt")
            return shards.input_record(pair, i, old), dict(row, file=target.name, sha256=file_sha(target))

        async def start():
            return take, self.runtime

        def check(root, desc, pair, i, old, run, **kwargs):
            self.assertEqual(file_sha(root / desc["file"]), desc["sha256"])
            self.assertEqual(desc["event"], pair["members"][i]["event"])
            return {"uid": desc["uid"], "old_uid": old["uid"], "layers": ["one", "two"]}

        with patch.object(shards, "check_event", side_effect=check):
            return asyncio.run(shards.collect_job(self.root, self.job, self.book, "book", self.source, None, start))

    def test_recover_complete_raw_and_repeat_without_reissuing(self):
        with self.assertRaisesRegex(RuntimeError, "after row"):
            self.capture(("after", 0))
        self.assertTrue((self.progress / (self.events[0] + ".intent.json")).is_file())
        digest = self.capture()
        self.assertEqual(self.capture(), digest)
        self.assertEqual(self.events, self.calls)
        self.assertEqual(2, json.loads((self.raw_shard / "complete.json").read_bytes())["actual_event_requests"])

    def test_unknown_is_preserved_and_not_resent(self):
        with self.assertRaises(RuntimeError):
            self.capture(("before", 0))
        with self.assertRaisesRegex(ValueError, "no automatic replay"):
            self.capture()
        self.assertEqual(self.calls, self.events[:1])
        self.assertFalse((self.raw_shard / "complete.json").exists())

    def test_completed_shard_rejects_corrupt_row(self):
        self.capture()
        with (self.raw_shard / ("right-" + self.events[1] + ".pt")).open("ab") as f:
            f.write(b"x")
        with self.assertRaises(AssertionError):
            self.capture()
        self.assertEqual(self.calls, self.events)

    def test_changed_run_cannot_consume_other_scope(self):
        self.capture()
        self.book["run"] = "foreign"
        with self.assertRaisesRegex(ValueError, "existing JSON differs"):
            self.capture()
        self.assertEqual(self.calls, self.events)

    def test_lock_and_atomic_no_replacement(self):
        dest = self.root / "vote.json"
        atomic_json(dest, {"ok": 1})
        atomic_json(dest, {"ok": 1})
        with self.assertRaises(ValueError):
            atomic_json(dest, {"ok": 2})
        with shards.exclusive(self.root):
            with self.assertRaises(OSError):
                with shards.exclusive(self.root):
                    self.fail("accepted a second writer")

    def test_closed_real_run_rejected_before_any_model_access(self):
        with self.assertRaisesRegex(ValueError, "closed"):
            asyncio.run(acquire(None, {}, {"run": "dual-gemma-fit12-source24-a-261130-r01"}, None))

    def test_cloud_shards_cover_each_physical_job_once(self):
        jobs = [dict(self.job, split=split, number=i) for split, n in (("fit", 113), ("calibration", 2), ("dev", 5))
                for i in range(n)]
        book = {"jobs": jobs}
        arms = [worker_jobs(book, i, 2) for i in range(2)]
        keys = lambda rows: {(j["split"], j["number"]) for j in rows}
        self.assertTrue(keys(arms[0]).isdisjoint(keys(arms[1])))
        self.assertEqual(keys(arms[0]) | keys(arms[1]), keys(jobs))
        self.assertEqual([61, 59], list(map(len, arms)))
        one_each = {"jobs": [dict(self.job, split=s) for s in ("fit", "calibration", "dev")]}
        for i in (0, 1):
            with self.assertRaisesRegex(ValueError, "shard layout"):
                worker_jobs(one_each, i, 2)
        for i, n in ((-1, 2), (2, 2), (0, 0)):
            with self.assertRaises(ValueError):
                worker_jobs(book, i, n)

    def test_120_shards_one_engine_one_weight_check_and_one_processor(self):
        # Use the ordinary main -> batch -> acquire -> source_session path. Instrument only
        # hardware, original archive access, and the per-shard event validation/capture loop.
        jobs = []
        n = 0
        for split, count in (("fit", 5400), ("calibration", 72), ("dev", 216)):
            keys = [format(k, "024x") for k in range(n, n+count)]
            n += count
            jobs.extend({"split": split, "number": start//48, "pairs": keys[start:start+48]}
                        for start in range(0, count, 48))
        book = dict(self.book, jobs=jobs)
        dataset = self.root/"raw.zip"
        with ZipFile(dataset, "w"):
            pass
        config = self.root/"paths.json"
        atomic_json(config, {"model": str(self.root)})
        catalog = self.root/"local-return.json"
        counts = {"engine_open": 0, "engine_close": 0, "lookups": 0}
        finished = set()
        @asynccontextmanager
        async def engine(args, rt):
            counts["engine_open"] += 1
            rt.update(worker={"model_class": "Gemma4ForConditionalGeneration", "packed_methods": ["fixture"],
                              "global_sites": list(native.GLOBAL), "gpu": "fixture", "device_capability": [12, 0],
                              "torch": "fixture"})
            try:
                yield object()
            finally:
                counts["engine_close"] += 1
        async def collect(root, job, book, sha, src, archive, get_session):
            key = (job["split"], job["number"])
            if key not in finished:
                for _ in range(2*len(job["pairs"])):
                    take, runtime = await get_session()
                    self.assertTrue(callable(take))
                    counts["lookups"] += 1
                finished.add(key)
            return "fixture-shard-sha"
        hf = SimpleNamespace(AutoProcessor=Mock(), __version__="test")
        args = ["event_publisher.py", "batch", "--config", str(config), "--book", "book.json", "book",
                "--worker", "0", "--workers", "1", "--uuid", "fixture", "--root", str(self.root),
                "--receipt", str(catalog)]
        with ExitStack() as stack:
            stack.enter_context(patch.dict(sys.modules, {"transformers": hf}))
            stack.enter_context(patch.object(native, "_device", return_value={"name":"fixture","sm":[12,0],"torch":"fixture"}))
            weights = stack.enter_context(patch.object(native, "inputs_identity", return_value={}))
            stack.enter_context(patch.object(native, "native_session", engine))
            source = stack.enter_context(patch.object(cli, "OriginalSource", return_value=SimpleNamespace(data=dataset)))
            stack.enter_context(patch.object(cli, "read_book", return_value=(book, {})))
            stack.enter_context(patch.object(cli, "collect_job", collect))
            stack.enter_context(patch.object(sys, "argv", args))
            for opened in (True, False):
                stream = StringIO()
                with redirect_stdout(stream):
                    cli.main()
                result = json.loads(stream.getvalue())
                self.assertEqual((result["shards"], result["events"], result["source_engine_opened"]), (120, 11376, opened))
            self.assertEqual(weights.call_count, 1)
            self.assertEqual(hf.AutoProcessor.from_pretrained.call_count, 1)
            self.assertEqual(counts, {"engine_open": 1, "engine_close": 1, "lookups": 11376})
            self.assertEqual(source.call_count, 6)
            self.assertEqual(len(finished), 120)
            self.assertEqual(len(json.loads(catalog.read_bytes())["shards"]), 120)

    def test_incomplete_or_duplicate_shard_does_not_prepare(self):
        self.book["jobs"].append(dict(self.job, number=1))
        path = self.root / "returned.json"
        atomic_json(path, {"format": RETURNS, "book_sha256": "s", "run": "new-run", "pilot": False,
                           "shards": [{"split": "fit", "number": 0, "sha256": "first"}]})
        ref = self.root, path, file_sha(path)
        with self.assertRaisesRegex(ValueError, "incomplete"):
            select_returns(self.book, "s", [ref], "train")
        with self.assertRaisesRegex(ValueError, "repeated"):
            select_returns(self.book, "s", [ref, ref], "train")
        with self.assertRaisesRegex(ValueError, "range"):
            jobs_for(self.book, "fit", 1, 2)
        with self.assertRaises(ValueError):
            select_returns(self.book, "s", [ref], "eval")

    def rights(self, fault=None):
        real, observed, descs = [], {}, {}
        for i, event in enumerate(self.events):
            orig = torch.arange(2*2*2816, dtype=torch.float32).reshape(2, 2, 2816).bfloat16()
            orig[0, 0, 0] = -0.0
            genuine = [tensor_sha(orig[:, j]) for j in (0, 1)]
            observed[event] = {"uid": "new-"+event, "old_uid": "old-"+event, "layers": genuine}
            h = orig.clone()
            if fault == "zero":
                h.zero_()
            if fault == "sign":
                h[0, 0, 0] = 0.0
            if fault == "swap":
                h = h.flip(1)
            internal = [tensor_sha(h[:, j]) for j in (0, 1)]
            info = {"pair": self.pair, "member": i, "uid": "new-"+event, "run": "new-run",
                    "old_uid": "old-"+event, "source_sha256": str(i)*64}
            body = dict(info, event=event, hidden=h, layers=internal, lexical_sha256="lex",
                        expanded_sha256="exp", png_sha256="p", rgb_sha256="rgb")
            if fault == "member":
                body["member"] = 1-i
            file = self.root / ("event-" + event + ".pt")
            torch.save(body, file)
            descs[event] = dict(info, sha256=file_sha(file), new_layers=internal if fault == "zero" else genuine)
            real.append({"physical_uid": info["uid"], "length": 2, "sha256": info["source_sha256"],
                         "lexical_ids_sha256": "lex", "expanded_ids_sha256": "exp", "png_sha256": "p", "rgb_sha256": "rgb"})
        doc = {"format": "galatea.paired-sender.rights.v1", "status": "COMPLETE", "fixture": False,
               "index_sha256": FULL_INDEX, "import_sha256": "original", "run": "new-run", "split": "fit", "events": descs}
        path = self.root / "complete.json"
        atomic_json(path, doc)
        return checked_rights(path, file_sha(path), self.job, self.source, "original", real, observed, "new-run")

    def test_same_reduced_bf16_bytes(self):
        self.assertEqual("fit", self.rights()[0])

    def test_resigned_zero_payload(self):
        with self.assertRaises(ValueError):
            self.rights("zero")

    def test_replaced_sign_bit_of_zero(self):
        with self.assertRaisesRegex(ValueError, "observed native"):
            self.rights("sign")

    def test_reversed_layer_axis(self):
        with self.assertRaisesRegex(ValueError, "observed native"):
            self.rights("swap")

    def test_resigned_wrong_physical_member(self):
        with self.assertRaisesRegex(ValueError, "input identity"):
            self.rights("member")


if __name__ == "__main__":
    unittest.main()
