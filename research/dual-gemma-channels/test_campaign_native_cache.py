"""CPU tests for native prefill attribution, independent role receipts, and once-only collection."""
import os
import tempfile
import unittest
from contextlib import asynccontextmanager, ExitStack
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from zipfile import ZipFile

import torch

from campaign_cache import collect
from campaign_native_cache import native_values, run, validate
from campaign_plan import REAL_SENDER, TRAIN
from pilot_capture import GLOBAL
from pilot_inputs import BOI, EOI, IMAGE, PILOT, Prompt, file_sha
from pilot_worker import tensor_sha


def captured(kind):
    width = 16
    nonce = "e" * 32
    uid = "cpu-fixture-" + nonce
    key = "a" * 24
    visual = kind in ("right", "donor")
    lexical = [70, IMAGE, 80] if visual else [70, 80]
    ids = [70, BOI, IMAGE, IMAGE, EOI, 80] if visual else lexical
    x = torch.tensor(ids, dtype=torch.int32)
    pos = torch.arange(len(ids))
    h = torch.arange((len(ids) if kind == "right" else 1)*width, dtype=torch.bfloat16).reshape(-1, width)
    prompt = Prompt(key, kind, key if kind != "anchor" else None, key if visual else None,
                    0 if visual else None, "synthetic", lexical, object() if visual else None,
                    "1"*64 if visual else None, "2"*64 if visual else None)
    batch = {"input_ids": x[None].long()}
    fields = {"embed_ids": x, "position_ids": pos, "batch": {"bounds": [0,len(ids)], "computed": 0,
              "uid": uid + "-12345678"}, "external_uid": uid, "sampler_argmax": 73,
              "embeddings_sha256": "3"*64, "layer_24": h, "layer_30": h+1,
              "positions_24": pos, "positions_30": pos, "native_logits": torch.zeros(1, 262144)}
    fields["native_logits"][0,73] = 10
    if visual:
        batch["pixel_values"] = torch.tensor([[[1.,2.],[3.,4.]]])
        batch["image_position_ids"] = torch.tensor([[[10,20],[20,30]]])
        p = batch["pixel_values"].reshape(-1,2).to(torch.bfloat16)
        fields.update(pixels={"dtype":str(p.dtype),"shape":[2,2],"sha256":tensor_sha(p)},
                      encoded_image=torch.ones(2,width,dtype=torch.bfloat16),
                      patch_positions=batch["image_position_ids"].reshape(-1,2))
    if kind == "right":
        for layer in GLOBAL:
            fields[f"raw_kv_{layer}"] = torch.zeros(len(ids),8,dtype=torch.bfloat16)
    return prompt, fields, batch, nonce, 73, uid, f"fixture/calibration/{kind}/{key}"


class NativeCacheTest(unittest.TestCase):
    def test_physical_rows_for_roles(self):
        for kind in ("right", "donor", "question", "anchor"):
            args = captured(kind)
            ids, h, logits, trace = native_values(*args, width=16)
            self.assertEqual(trace["uid"], args[1]["batch"]["uid"])
            self.assertEqual(trace["last_token"], int(ids[0,-1]))
            self.assertEqual(h.shape, (ids.numel() if kind == "right" else 1, 2, 16))
            self.assertEqual(trace["projected_image_sha256"] is not None, kind in ("right", "donor"))
            self.assertEqual(trace["logits_sha256"], tensor_sha(logits))

    def test_wrong_request_layer_image_and_blind_input(self):
        for invalid in ("physical", "external", "nonce", "position", "pixels", "layer", "blind", "last"):
            kind = "question" if invalid == "blind" else "donor"
            args = list(captured(kind))
            f = args[1]
            if invalid == "physical":
                f["batch"]["uid"] = "other-" + args[3]
            elif invalid == "external":
                f["external_uid"] = "foreign"
            elif invalid == "nonce":
                args[3] = "0"*32
            elif invalid == "position":
                f["positions_30"] = f["positions_30"] + 1
            elif invalid == "pixels":
                f["pixels"]["sha256"] = "0"*64
            elif invalid == "layer":
                del f["layer_24"]
            elif invalid == "blind":
                f["encoded_image"] = torch.zeros(2,16)
            else:
                f["embed_ids"] = f["embed_ids"].clone()
                f["embed_ids"][-1] += 1
            with self.subTest(invalid=invalid), self.assertRaises((KeyError,ValueError)):
                native_values(*args, width=16)

    def test_first_failure_keeps_item_and_blocks_reissue(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            p = SimpleNamespace(run="once",split="fit",role="source",data=out/"raw.zip",
                                out=out,plan_sha256="p",sender=out/"sender.pt",resume_cache=False,
                                runtime_identity={"backend":"fixture"})
            with ZipFile(p.data,"w"):
                pass
            key = "c"*24
            plan = {"scope":"fixture", "sender_sha256":"s", "splits":{"fit":{"pairs":[key],"anchors":[]}}}
            with patch("campaign_cache.raw_index",return_value=({key:{}},{})), \
                 patch("campaign_cache.read_sender",return_value=(None,None)), \
                 patch("campaign_cache.collect_pair",side_effect=RuntimeError("after dispatch")) as attempt:
                with self.assertRaisesRegex(RuntimeError,"after dispatch"):
                    collect(p,plan,None,None,None,collector={"unit":"fixture"})
                self.assertTrue((out/(key+".active")).exists())
                p.resume_cache = True
                with self.assertRaisesRegex(ValueError,"unsettled"):
                    collect(p,plan,None,None,None,collector={"unit":"fixture"})
                self.assertEqual(attempt.call_count,1)
                self.assertFalse((out/(key+".done.json")).exists())

    def test_run_uses_one_scoped_session_then_closes_it(self):
        # Only the external engine, device, signed fixture and processor are test doubles.
        # The real run, capture conversion, item commit and continuation execute on CPU.
        key = "a"*24
        plan = {"scope":"two-step-device-smoke", "sender_sha256":REAL_SENDER, "pilot_sha256":PILOT,
                "receiver_math":{"cache":"vllm-modelopt","expert":"w4a4-ste","language":"combined"},
                "splits":{"fit":{"pairs":[],"anchors":[key]}}}
        seen = []
        @asynccontextmanager
        async def session(opts, evidence):
            evidence.update(worker={"packed_methods":{"expert":"modelopt"},"global_sites":list(GLOBAL),
                                    "model_class":"Gemma4ForConditionalGeneration"},engine_version="fixture")
            seen.append("attach")
            async def one(proc, prompt, prefix, consume):
                _, f, batch, nonce, emitted, _, _ = captured("anchor")
                f["layer_24"] = torch.zeros(1,2816,dtype=torch.bfloat16)
                f["layer_30"] = torch.ones_like(f["layer_24"])
                uid = prefix+"-"+nonce
                f["external_uid"], f["batch"]["uid"] = uid, uid+"-12345678"
                seen.append("take")
                return consume(f,batch,nonce,emitted,uid)
            try:
                yield one
            finally:
                seen.append("detach")

        with tempfile.TemporaryDirectory() as tmp, ExitStack() as stack:
            root = Path(tmp)
            opts = SimpleNamespace(action="cache",cpu_fixture=False,scope=plan["scope"],plan=root/"plan",
                    plan_sha256="test",role="receiver",split="fit",run="test-run",sender=root/"sender",
                    pilot=root/"pilot",train=root/"train",data=root/"train",model=root/"model",
                    out=root/"out",resume_cache=False,reserve_mib=1)
            opts.out.mkdir()
            with ZipFile(opts.data,"w"):
                pass
            signed = {opts.sender:REAL_SENDER,opts.pilot:PILOT,opts.train:TRAIN}
            def checksummed(path):
                return signed[path] if path in signed else file_sha(path)
            stack.enter_context(patch.dict(os.environ,{}))
            for name, args in {
                "campaign_native_cache.read":{"return_value":plan},
                "campaign_native_cache.file_sha":{"side_effect":checksummed},
                "campaign_native_cache.inputs_identity":{"return_value":{"fixture":"cpu"}},
                "campaign_native_cache.native_session":{"new":session},
                "transformers.AutoProcessor.from_pretrained":{"return_value":SimpleNamespace(tokenizer=None)},
                "torch.cuda.get_device_properties":{"return_value":SimpleNamespace(name="fixture",uuid=None)},
                "torch.cuda.mem_get_info":{"return_value":(8<<20,16<<20)},
                "campaign_cache.raw_index":{"return_value":({}, {key:{"prompt":"synthetic"}})},
                "campaign_cache.read_sender":{"return_value":(None,None)},
                "campaign_cache.render":{"return_value":captured("anchor")[0]},
                "campaign_cache.current_boundary":{"return_value":1},
            }.items():
                stack.enter_context(patch(name,**args))
            first=run(opts,plan)
            self.assertEqual(seen,["attach","take","detach"])
            self.assertEqual((first["status"],first["work_units"],first["registered_prefills"]),("COMPLETE",1,1))
            self.assertEqual(first["runtime"]["successful_prefills_this_call"],1)
            opts.resume_cache=True
            resumed=run(opts,plan)
            self.assertEqual(seen,["attach","take","detach","attach","detach"])
            self.assertEqual(resumed["runtime"]["successful_prefills_this_call"],0)
            self.assertEqual(first["items"],resumed["items"])
            self.assertFalse((opts.out/"complete.json").exists())

    def test_cpu_plan_stops_before_engine(self):
        args = SimpleNamespace(action="cache",cpu_fixture=True)
        with self.assertRaisesRegex(ValueError,"device plan"):
            validate(args,{"scope":"tiny_cpu_fixture"})


if __name__ == "__main__":
    unittest.main()
