"""Exercise the real G6 batching, optimizer and checkpoint writer with a small CPU speech model."""
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest import mock

import torch
from torch import nn
from safetensors.torch import load_file

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import fakes


class NamedAttentionBlock(fakes.TinyBlock):
    """Expose the miniature attention Q and V under the official talker module names."""
    def __init__(self, width):
        super().__init__(width)
        self.self_attn = nn.Module()
        self.self_attn.q_proj = self._modules["q"]
        self.self_attn.v_proj = self._modules["v"]
        del self.q, self.v

    def __getattr__(self, name):
        if name in ("q", "v") and "self_attn" in self._modules:
            return getattr(self.self_attn, name + "_proj")
        return super().__getattr__(name)


class JapaneseTrial(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dataset, cls.trainer = fakes.load_g6()
        import ja_conditioning
        cls.ja = ja_conditioning
        fakes.TINY_CONFIG.talker_config.codec_think_id = 2154
        fakes.TINY_CONFIG.talker_config.codec_language_id = {"japanese": 2058}
        torch.set_num_threads(1)

    def lines(self):
        langs = ("ja", "zh", "en", "ja", "zh-en", "zh")
        return [dict(row, lang=langs[i % len(langs)], job_id=f"u-{i}")
                for i, row in enumerate(fakes.make_lines(fakes.CLEAN_CASES))]

    def test_mixed_condition_and_legacy_masks(self):
        lines = self.lines()
        auto = self.dataset.TTSDataset(lines, fakes.FakeProcessor(), fakes.TINY_CONFIG)
        explicit = self.ja.ConditioningDataset(lines, fakes.FakeProcessor(), fakes.TINY_CONFIG, explicit_japanese=True)
        direct = auto.collate_fn([auto[i] for i in (0, 1, 2)])
        active = explicit.collate_fn([explicit[i] for i in (0, 1, 2)])
        self.assertEqual(active["input_ids"][0, 3:7, 1].tolist(), [2154, 2156, 2058, 2157])
        self.assertEqual(active["speaker_position"].tolist(), [7, 6, 6])
        for key in ("attention_mask", "text_embedding_mask", "codec_embedding_mask", "codec_mask", "codec_ids", "codec_0_labels"):
            self.assertTrue(torch.equal(direct[key][0, :5], active[key][0, :5]), key)
            self.assertTrue(torch.equal(direct[key][0, 5:], active[key][0, 6:]), key)
            self.assertTrue(torch.equal(direct[key][1:], active[key][1:, :-1]), key)
        self.assertTrue(torch.equal(direct["input_ids"][1:], active["input_ids"][1:, :-1]))
        self.assertTrue(torch.equal(direct["input_ids"][0, 5:], active["input_ids"][0, 6:]))
        self.assertEqual(active["codec_0_labels"][0, 5].item(), -100)
        self.assertFalse(active["codec_embedding_mask"][0, 7].item())
        record = self.ja.TrialReadback()
        record.observe(active, fakes.TINY_CONFIG.talker_config)
        self.assertEqual(record.summary()["physical_prefixes"], {"ja/Japanese":1, "zh/Auto":1, "en/Auto":1})
        active["input_ids"][0, 5, 1] = 0
        with self.assertRaisesRegex(ValueError, "prefix"):
            record.observe(active, fakes.TINY_CONFIG.talker_config)

    def test_four_arms_export_and_actual_orders(self):
        from test_g6_training import TinyRun
        import test_g6_training as prior
        original = fakes.build_tiny_model
        def named_model(*args, **kwargs):
            result = original(*args, **kwargs)
            old = result.talker.model.layers[0]
            new = NamedAttentionBlock(fakes.D_MODEL)
            state = {k.replace("q.", "self_attn.q_proj.",1) if k.startswith("q.") else
                     k.replace("v.", "self_attn.v_proj.",1) if k.startswith("v.") else k:v
                     for k,v in old.state_dict().items()}
            new.load_state_dict(state)
            result.talker.model.layers[0] = new
            return result
        utils = types.ModuleType("accelerate.utils")
        utils.set_seed = torch.manual_seed
        with tempfile.TemporaryDirectory() as root, mock.patch.object(prior,"TMP_ROOT",Path(root)), \
             mock.patch.object(fakes, "build_tiny_model", named_model), \
             mock.patch.object(fakes.FakeAccelerator, "optimizer_step_was_skipped", False, create=True), \
             mock.patch.dict(sys.modules, {"accelerate.utils":utils}):
            run = TinyRun(cases=fakes.CLEAN_CASES)
            self.addCleanup(run.tmp.cleanup)
            fakes.write_jsonl(run.jsonl, self.lines())
            orders, speaker_rows = set(), set()
            for arm in ("full-auto", "full-ja", "lora-auto", "lora-ja"):
                argv = run.argv(arm, "--ja-trial", arm, "--alignment", "inference", *run.gate_args(), epochs=2)
                fakes.run_train(self.trainer, argv)
                receipt = run.receipt(arm)
                self.assertEqual((receipt["outcome"],receipt["exit_code"]), ("completed",0))
                ck = receipt["checkpoints"][-1]
                read = ck["trial_readback"]
                self.assertEqual(read["optimizer_steps"], 2)
                self.assertEqual(read["actual_examples"], 24)
                self.assertEqual(read["physical_prefixes"].get("ja/Japanese",0), 8 if arm.endswith("-ja") else 0)
                orders.add(read["order_sha256"])
                speaker_rows.add(json.dumps(ck["speaker_row_sha256"], sort_keys=True))
                path = Path(run.checkpoint(arm,1))
                trial_run = Path(__file__).resolve().parents[2] / "run"
                with mock.patch.object(sys, "path", [str(trial_run), *sys.path]):
                    from ja_trial_train import verify_endpoint
                    result = verify_endpoint(path, arm, ck, receipt["run"]["args"]["code_commit"])
                    self.assertEqual(result["speaker_row_sha256"], ck["speaker_row_sha256"]["bfloat16"])
                    # A model can survive a partial transfer while its associated style is missing.
                    if arm == "lora-ja":
                        style_file = path / "style_adapter.safetensors"
                        original_bytes = style_file.read_bytes()
                        style_file.write_bytes(b"partial transfer")
                        with self.assertRaises((ValueError, RuntimeError)):
                            verify_endpoint(path, arm, ck, receipt["run"]["args"]["code_commit"])
                        style_file.write_bytes(original_bytes)
                weights = load_file(path/ck["model_file"])
                self.assertIn("talker.model.layers.0.self_attn.q_proj.weight", weights)
                self.assertFalse(any(".lora_" in n or ".base." in n for n in weights))
                self.assertFalse(any(n.startswith("speaker_encoder.") for n in weights))
                if arm.startswith("lora"):
                    factors = load_file(path/"ja_lora.safetensors")
                    self.assertEqual(len(factors), 4)
                    self.assertTrue(all(torch.isfinite(t).all() and torch.count_nonzero(t) for t in factors.values()))
                self.assertEqual(hashlib.sha256((path/ck["model_file"]).read_bytes()).hexdigest(),ck["model_sha256"])
            self.assertEqual(len(orders), 1)
            self.assertEqual(len(speaker_rows), 1)


if __name__ == "__main__":
    unittest.main()
