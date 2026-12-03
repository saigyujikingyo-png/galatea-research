"""CPU controls for physical member selection, processor inputs and actual worker returns."""
import asyncio
import copy
import io
import os
import sys
import tempfile
import unittest
from contextlib import ExitStack, asynccontextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch
from zipfile import ZipFile

import torch
from PIL import Image

import event_publish_native as publish
from native_alignment import read_row
from pilot_capture import GLOBAL, cpu_prepare
from pilot_inputs import IMAGE, ids_sha, sha
from pilot_worker import tensor_sha
from test_campaign_native_cache import captured


class Batch(dict):
    __getattr__ = dict.__getitem__


class SourceTest(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.addCleanup(self.temp.cleanup)
        self.stack = ExitStack()
        self.addCleanup(self.stack.close)
        self.archive = self.stack.enter_context(ZipFile(io.BytesIO(), "w"))
        self.pair = {"pair": "a" * 24, "left": "excluded question", "options": ["excluded A", "excluded B"],
                     "members": []}
        _, self.fields, batch, self.nonce, self.emitted, _, _ = captured("right")
        pos = self.fields["position_ids"]
        width = 2816
        hidden = torch.arange(pos.numel(), dtype=torch.bfloat16)[:, None].expand(-1, width).contiguous()
        self.fields.update(layer_24=hidden, layer_30=hidden + 1, encoded_image=torch.zeros(2, width),
                           sampled_hidden=hidden[-1:])
        for depth in GLOBAL:
            self.fields[f"raw_kv_{depth}"] = torch.zeros(len(pos), 1024, dtype=torch.bfloat16)
        self.batch = Batch(batch, attention_mask=torch.ones_like(batch["input_ids"]),
                           mm_token_type_ids=(batch["input_ids"] == IMAGE).long())
        self.traces = []
        self.history = []
        for i in range(2):
            event = ("b", "c")[i] * 24
            img = Image.new("RGB", (4, 4), (12, 3 + i, 6))
            png = io.BytesIO()
            img.save(png, format="PNG")
            name = f"images/{event}.png"
            self.archive.writestr(name, png.getvalue())
            src = {"event": event, "target": 1 - i, "history": f"only history {i}", "image_file": name,
                   "png_sha256": sha(png.getvalue()), "pixel_sha256": sha(img.tobytes())}
            self.pair["members"].append(src)
            nonce = "1" * 32
            uid = f"previous-source-fit-right-{event}-{nonce}"
            self.traces.append({"pair": self.pair["pair"], "event": event, "key": event, "kind": "right",
                                "target": 1 - i, "uid": uid + "-12345678", "external_uid": uid, "nonce": nonce,
                                "logical_uid": f"previous/fit/right/{event}", "backend": publish.BACKEND,
                                "tokens": len(pos), "last_position": len(pos) - 1, "last_token": 80,
                                "hidden_rows": {"24": [len(pos), width], "30": [len(pos), width]},
                                "png_sha256": src["png_sha256"], "rgb_sha256": src["pixel_sha256"],
                                "lexical_sha256": ids_sha([70, IMAGE, 80]),
                                "expanded_ids_sha256": ids_sha(self.fields["embed_ids"].tolist()),
                                "image_rows": [2, 3], "applied_pixels": self.fields["pixels"],
                                "patch_positions_sha256": tensor_sha(self.fields["patch_positions"])})
        tokenizer = Mock(side_effect=lambda *args, **kw: SimpleNamespace(input_ids=[70, IMAGE, 80]))
        def template(messages, **opts):
            self.assertEqual(opts, {"tokenize": False, "enable_thinking": False, "add_generation_prompt": False})
            parts = messages[0]["content"]
            self.assertEqual(parts[0], {"type": "image"})
            self.assertEqual([p["type"] for p in parts], ["image", "text"])
            self.history.append(parts[1]["text"])
            return parts[1]["text"]
        tokenizer.apply_chat_template.side_effect = template
        self.proc = Mock(return_value=self.batch, tokenizer=tokenizer)
        hf = SimpleNamespace(AutoProcessor=Mock(), __version__="synthetic")
        hf.AutoProcessor.from_pretrained.return_value = self.proc
        self.stack.enter_context(patch.dict(sys.modules, {"transformers": hf}))
        self.stack.enter_context(patch.object(publish, "inputs_identity", return_value={"weights": "synthetic"}))
        self.valid_uuid = "10000000-1000-2000-3000-400000000000"
        prop = SimpleNamespace(name="synthetic card", uuid=self.valid_uuid, major=12, minor=1, total_memory=2048)
        self.stack.enter_context(patch.object(torch.cuda, "is_available", return_value=True))
        self.count = self.stack.enter_context(patch.object(torch.cuda, "device_count", return_value=1))
        self.stack.enter_context(patch.object(torch.cuda, "get_device_properties", return_value=prop))
        self.calls, self.loads, self.closed = 0, 0, 0
        self.corrupt = None
        self.pause = None

        @asynccontextmanager
        async def native(args, runtime):
            self.loads += 1
            runtime.update(engine_version="synthetic", stage="native_prefills",
                           worker={"model_class": "Gemma4ForConditionalGeneration", "packed_methods": {"mock": "test"},
                                   "global_sites": list(GLOBAL), "gpu": prop.name, "device_capability": [12, 1],
                                   "torch": str(torch.__version__)})
            async def capture(proc, prompt, prefix, consume):
                batch = cpu_prepare(proc, prompt)
                self.calls += 1
                if self.pause is not None:
                    arrived, proceed = self.pause
                    arrived.set()
                    await proceed.wait()
                external = prefix + "-" + self.nonce
                runtime["active_request"] = {"external_uid": external}
                f = copy.deepcopy(self.fields)
                f["external_uid"] = external
                f["batch"]["uid"] = external + "-12345678"
                if self.corrupt:
                    self.corrupt(f)
                result = consume(f, batch, self.nonce, self.emitted, external)
                del runtime["active_request"]
                return result
            try:
                yield capture
            finally:
                self.closed += 1
        self.stack.enter_context(patch.object(publish, "native_session", native))

    def session(self):
        return publish.source_session(self.root, "new-run", self.root, self.valid_uuid)

    async def test_two_physical_members_one_load_in_separate_shards(self):
        with patch.dict(os.environ, {"VLLM_USE_V2_MODEL_RUNNER": "original"}):
            async with self.session() as (take, rt):
                self.assertEqual(os.environ["VLLM_USE_V2_MODEL_RUNNER"], "0")
                self.assertEqual(rt["device"]["uuid"], self.valid_uuid)
                for i in (0, 1):
                    old = self.traces[i]
                    out = self.root / f"shard-{i}"
                    book, row = await take(self.pair, i, self.archive, old, out=out)
                    self.assertEqual((book["member"], row["target"], book["original_uid"]), (i, 1 - i, old["uid"]))
                    identity = (self.pair["pair"], old["event"], old["lexical_sha256"], old["png_sha256"])
                    data = read_row(out, row, identity, publish.BACKEND, 2816)
                    h = torch.stack([data["actual"]["layer_24"], data["actual"]["layer_30"]], dim=1)
                    self.assertEqual((h.dtype, list(h.shape)), (torch.bfloat16, [6, 2, 2816]))
                    self.assertTrue(torch.equal(h[:, 1], h[:, 0] + 1))
                    with self.assertRaisesRegex(ValueError, "already attempted"):
                        await take(self.pair, i, self.archive, old, out=self.root / "another")
            self.assertEqual(os.environ["VLLM_USE_V2_MODEL_RUNNER"], "original")
        with self.assertRaisesRegex(ValueError, "closed"):
            await take(self.pair, 0, self.archive, self.traces[0])
        self.assertEqual((self.loads, self.calls, self.closed), (1, 2, 1))
        self.assertEqual(self.proc.call_count, 2)
        self.assertEqual(set(self.history), {"only history 0", "only history 1"})

    async def test_input_mismatches_never_dispatch(self):
        edits = [("kind", "donor"), ("uid", "another"), ("event", "c" * 24), ("lexical_sha256", "0" * 64),
                 ("rgb_sha256", "0" * 64), ("expanded_ids_sha256", "0" * 64), ("last_token", 99),
                 ("image_rows", [1, 2]), ("patch_positions_sha256", "0" * 64),
                 ("applied_pixels", {**self.traces[0]["applied_pixels"], "sha256": "0" * 64})]
        for key, changed in edits:
            async with self.session() as (take, _):
                with self.subTest(key=key), self.assertRaises(ValueError):
                    await take(self.pair, 0, self.archive, {**self.traces[0], key: changed})
        async with self.session() as (take, _):
            with self.assertRaises(ValueError):
                await take(self.pair, 1, self.archive, self.traces[0])
            with self.assertRaises(ValueError):
                await take(self.pair, True, self.archive, self.traces[0])
        self.assertEqual(self.calls, 0)

    async def test_changed_on_worker_data_preserves_failure(self):
        def corrupt_uid(f):
            f["batch"]["uid"] = "another-" + self.nonce
        def corrupt_pixel(f):
            f["pixels"]["sha256"] = "0" * 64
        def corrupt_rows(f):
            f["positions_30"] = torch.flip(f["positions_30"], [0])
        for edit in (corrupt_uid, corrupt_pixel, corrupt_rows):
            self.corrupt = edit
            with self.subTest(edit=edit.__name__), self.assertRaises(ValueError):
                async with self.session() as (take, _):
                    await take(self.pair, 0, self.archive, self.traces[0])
        self.assertEqual(self.calls, 3)
        self.assertFalse(list(self.root.glob("right-*.pt")))
        self.assertEqual(len(list(self.root.glob("native-incomplete-*.json"))), 3)

    async def test_close_waits_for_an_inflight_take(self):
        arrived, proceed = self.pause = (asyncio.Event(), asyncio.Event())
        cm = self.session()
        take, _ = await cm.__aenter__()
        first = asyncio.create_task(take(self.pair, 0, self.archive, self.traces[0]))
        await asyncio.wait_for(arrived.wait(), 1.0)
        closing = asyncio.create_task(cm.__aexit__(None, None, None))
        await asyncio.sleep(0)
        self.assertFalse(closing.done())
        self.assertEqual(self.closed, 0)
        proceed.set()
        record, _ = await first
        await closing
        self.assertEqual((self.closed, record["member"]), (1, 0))

    async def test_existing_output_and_device_identity(self):
        path = self.root / ("right-" + self.traces[0]["event"] + ".pt")
        path.write_bytes(b"previous output")
        async with self.session() as (take, _):
            with self.assertRaisesRegex(ValueError, "output exists"):
                await take(self.pair, 0, self.archive, self.traces[0])
        self.assertEqual(path.read_bytes(), b"previous output")
        with self.assertRaisesRegex(ValueError, "differs"):
            async with publish.source_session(self.root, "new-run", self.root, self.valid_uuid.replace("1", "9", 1)):
                self.fail("wrong card was accepted")
        self.count.return_value = 2
        with self.assertRaisesRegex(ValueError, "exactly one"):
            async with self.session():
                self.fail("multiple cards were accepted")
        self.assertEqual((self.loads, self.calls), (1, 0))


if __name__ == "__main__":
    unittest.main()
