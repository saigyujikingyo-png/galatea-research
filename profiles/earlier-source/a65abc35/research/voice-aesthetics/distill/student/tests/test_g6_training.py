# coding=utf-8
"""End-to-end CPU tests: the official 022e286b script and the G6 script, both run unchanged on the tiny
stand-in model (tests/fakes.py) with a 12-line synthetic corpus = 4 micro-batches of 3 = one optimizer
step per epoch (gradient_accumulation_steps=4 is hard-coded in both scripts)."""
import json
import os
import sys
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fakes  # noqa: E402

import torch  # noqa: E402
from safetensors.torch import load_file  # noqa: E402

import style_adapter as sa  # noqa: E402
import style_infer as si  # noqa: E402

TMP_ROOT = fakes.G6_DIR / "tests" / "_tmp"
REV = "fd4b254389122332181a7c3db7f27e918eec64e3"
OFF_DS = OFF_SFT = G6_DS = G6_SFT = None


def setUpModule():
    global OFF_DS, OFF_SFT, G6_DS, G6_SFT
    OFF_DS, OFF_SFT = fakes.load_official()
    G6_DS, G6_SFT = fakes.load_g6()


def read_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


class TinyRun:
    """A temporary workspace with a synthetic corpus and a fake base-model directory."""

    def __init__(self, cases=None, model_rel="base_model"):
        TMP_ROOT.mkdir(exist_ok=True)
        self.tmp = tempfile.TemporaryDirectory(dir=str(TMP_ROOT), ignore_cleanup_errors=True)
        self.root = self.tmp.name
        self.model_dir = fakes.make_model_dir(self.root, model_rel)
        self.jsonl = fakes.write_jsonl(os.path.join(self.root, "train.jsonl"), fakes.make_lines(cases or fakes.STYLE_CASES))

    def argv(self, out, *extra, epochs=1):
        """Arguments the official script also accepts, plus G6-only `extra`."""
        return [
            "--init_model_path", self.model_dir,
            "--output_model_path", os.path.join(self.root, out),
            "--train_jsonl", self.jsonl,
            "--batch_size", "3",
            "--lr", "1e-3",
            "--num_epochs", str(epochs),
            "--speaker_name", "speaker_test",
            *extra,
        ]

    def g6(self, out, *extra, epochs=1):
        """G6 arguments for the default corpus, whose 6 unusable labels are trained as the origin."""
        return self.argv(out, "--allow_origin_fallback", *extra, epochs=epochs)

    def checkpoint(self, out, epoch=0):
        return os.path.join(self.root, out, "checkpoint-epoch-%d" % epoch)

    def receipt(self, out):
        return read_json(os.path.join(self.root, out, "g6_run_receipt.json"))

    def receipt_text(self, out):
        with open(os.path.join(self.root, out, "g6_run_receipt.json"), "r", encoding="utf-8") as f:
            return f.read()

    def gate_args(self, verdict="pass", model_path=None):
        """Write a check_alignment_pretrained.py-style report and return the trainer flag that points to it."""
        path = os.path.join(self.root, "gate-%s.json" % verdict)
        report = {
            "verdict": verdict, "exit_code": {"pass": 0, "fail": 1}.get(verdict, 2), "failures": [], "premise_failures": [],
            "thresholds": {"max_ce_ratio": 0.5, "min_top1": 0.3, "max_sub_ce_ratio": 0.75, "max_sub_ce": 6.0,
                           "min_sub_top1": 0.08, "check_tolerance": 0.001},
            "model_path": os.path.abspath(model_path or self.model_dir),
            "summary": {"n_utterances": 20,
                        "official": {"g0_ce": 12.94, "g0_top1": 0.001, "sub_ce": 9.54, "sub_top1": 0.0},
                        "inference": {"g0_ce": 1.12, "g0_top1": 0.664, "sub_ce": 4.51, "sub_top1": 0.148}},
        }
        with open(path, "w", encoding="utf-8") as f:
            json.dump(report, f)
        return ["--alignment_gate_json", path]


def new_run(test, cases=None, model_rel="base_model"):
    run = TinyRun(cases, model_rel)
    test.addCleanup(run.tmp.cleanup)
    return run


def adapter_grads(result, clip_call):
    names = [name for name, _ in result["style_adapter"].named_parameters()]
    return dict(zip(names, clip_call))


def assert_same_tensors(test, a, b):
    test.assertEqual(a.keys(), b.keys())
    for key in a:
        test.assertTrue(torch.equal(a[key], b[key]), key)


class DatasetTest(unittest.TestCase):
    @staticmethod
    def make(module, lines, **kwargs):
        return module.TTSDataset(lines, fakes.FakeProcessor(), fakes.TINY_CONFIG, **kwargs)

    def test_statuses_values_and_logs(self):
        with self.assertLogs("g6.style", level="WARNING") as cm:
            ds = self.make(G6_DS, fakes.make_lines())
        self.assertEqual(ds.style_status, [status for status, _ in fakes.STYLE_CASES])
        for (status, style), values in zip(fakes.STYLE_CASES, ds.style_values):
            self.assertEqual(values, tuple(float(v) for v in style) if status == "ok" else sa.ORIGIN)
        log = "\n".join(cm.output)
        for i, (status, _) in enumerate(fakes.STYLE_CASES):
            if status != "ok":
                self.assertIn("style %s" % status, log)
                self.assertIn("at line index %d: unusable label" % i, log)
        self.assertIn("6 of 12 training lines have unusable style labels", log)
        self.assertNotIn("hello", log)  # line text never reaches the log

    def test_precomputed_styles_are_used_without_relogging(self):
        lines = fakes.make_lines()
        with self.assertLogs("g6.style", level="WARNING"):
            values, statuses = sa.parse_train_styles(lines)
        with self.assertNoLogs("g6.style", level="WARNING"):
            ds = self.make(G6_DS, lines, styles=(values, statuses))
        self.assertEqual((ds.style_values, ds.style_status), (values, statuses))
        with self.assertRaisesRegex(ValueError, "styles do not match"):
            self.make(G6_DS, lines, styles=(values[:-1], statuses[:-1]))

    def test_collate_keeps_official_layout_and_adds_styles(self):
        lines = fakes.make_lines()
        official = self.make(OFF_DS, lines)
        with self.assertLogs("g6.style", level="WARNING"):
            g6 = self.make(G6_DS, lines)
        idx = [0, 1, 2, 5, 11]
        off_batch = official.collate_fn([official[i] for i in idx])
        g6_batch = g6.collate_fn([g6[i] for i in idx])
        self.assertEqual(set(g6_batch) - set(off_batch), {"styles", "style_status"})
        for key, value in off_batch.items():
            self.assertTrue(torch.equal(value, g6_batch[key]), key)
        expected = [fakes.STYLE_CASES[i][1] if fakes.STYLE_CASES[i][0] == "ok" else [0.0] * 4 for i in idx]
        self.assertTrue(torch.equal(g6_batch["styles"], torch.tensor(expected, dtype=torch.float32)))
        self.assertEqual(g6_batch["style_status"].tolist(), [sa.STATUS_CODES[fakes.STYLE_CASES[i][0]] for i in idx])
        # The speaker slot the adapter feeds: codec placeholder 0 at position 6, masked out of the codec embedding.
        self.assertTrue(bool((g6_batch["input_ids"][:, 6, 1] == 0).all()))
        self.assertFalse(bool(g6_batch["codec_embedding_mask"][:, 6, 0].any()))
        self.assertTrue(bool(g6_batch["codec_embedding_mask"][:, 5, 0].all()))


class ZeroInitEquivalenceTest(unittest.TestCase):
    """With --alignment official, the G6 step at init must be exactly the official 022e286b step: same losses,
    same gradients of every base parameter, same update, same saved checkpoint (official forced to fp32 for a
    bitwise comparison)."""

    @classmethod
    def setUpClass(cls):
        cls.ws = TinyRun()
        cls.off_result, cls.off_acc = fakes.run_train(OFF_SFT, cls.ws.argv("official"), force_dtype=torch.float32)
        cls.off_call = fakes.FakeQwen3TTSModel.calls[-1]
        cls.off_spk = OFF_SFT.target_speaker_embedding
        cls.g6_result, cls.g6_acc = fakes.run_train(G6_SFT, cls.ws.g6("g6", "--save_dtype", "fp32", "--alignment", "official"))
        cls.g6_call = fakes.FakeQwen3TTSModel.calls[-1]
        cls.g6_spk = G6_SFT.target_speaker_embedding

    @classmethod
    def tearDownClass(cls):
        cls.ws.tmp.cleanup()

    def test_precision_settings(self):
        self.assertIs(self.off_call["torch_dtype"], torch.bfloat16)
        self.assertIs(self.g6_call["torch_dtype"], torch.float32)  # FP32 master weights
        self.assertEqual((self.off_acc.mixed_precision, self.g6_acc.mixed_precision), ("bf16", "no"))
        self.assertEqual(self.off_call["attn_implementation"], self.g6_call["attn_implementation"])

    def test_losses_identical_before_first_update(self):
        self.assertEqual(len(self.off_acc.backward_losses), 4)
        self.assertEqual(len(self.g6_acc.backward_losses), 4)
        for a, b in zip(self.off_acc.backward_losses, self.g6_acc.backward_losses):
            self.assertTrue(torch.equal(a, b), (a.item(), b.item()))

    def test_base_gradients_identical_at_first_update(self):
        self.assertEqual((len(self.off_acc.clip_calls), len(self.g6_acc.clip_calls)), (1, 2))
        official, g6 = self.off_acc.clip_calls[0], self.g6_acc.clip_calls[0]
        self.assertEqual(len(official), len(g6))
        with_grad = 0
        for a, b in zip(official, g6):
            self.assertEqual(a is None, b is None)
            if a is not None:
                with_grad += 1
                self.assertTrue(torch.equal(a, b))
        self.assertGreater(with_grad, 20)

    def test_parameters_identical_after_first_update(self):
        self.assertEqual((len(self.off_acc.snapshots), len(self.g6_acc.snapshots)), (1, 1))
        assert_same_tensors(self, self.off_acc.snapshots[0], self.g6_acc.snapshots[0])
        initial = fakes.build_tiny_model().state_dict()
        self.assertFalse(torch.equal(self.off_acc.snapshots[0]["talker.codec_head.weight"], initial["talker.codec_head.weight"]))

    def test_saved_checkpoints_identical(self):
        official = load_file(os.path.join(self.ws.checkpoint("official"), "model.safetensors"))
        g6 = load_file(os.path.join(self.ws.checkpoint("g6"), "model.safetensors"))
        assert_same_tensors(self, official, g6)
        self.assertFalse(any(k.startswith("speaker_encoder") for k in g6))
        cfg_off = read_json(os.path.join(self.ws.checkpoint("official"), "config.json"))
        cfg_g6 = read_json(os.path.join(self.ws.checkpoint("g6"), "config.json"))
        self.assertEqual(cfg_off, cfg_g6)
        self.assertEqual(cfg_g6["tts_model_type"], "custom_voice")
        self.assertEqual(cfg_g6["talker_config"]["spk_id"], {"speaker_test": 3000})
        extra = set(os.listdir(self.ws.checkpoint("g6"))) - set(os.listdir(self.ws.checkpoint("official")))
        self.assertEqual(extra, {sa.ADAPTER_WEIGHTS, sa.ADAPTER_SIDECAR})

    def test_row3000_is_the_first_batch_speaker_embedding(self):
        self.assertTrue(torch.equal(self.off_spk, self.g6_spk))
        row = load_file(os.path.join(self.ws.checkpoint("g6"), "model.safetensors"))["talker.model.codec_embedding.weight"][3000]
        self.assertTrue(torch.equal(row, self.g6_spk[0]))
        sidecar = read_json(os.path.join(self.ws.checkpoint("g6"), sa.ADAPTER_SIDECAR))
        self.assertEqual(sidecar["speaker_row"]["saved_dtype"], "float32")
        self.assertEqual(sidecar["speaker_row"]["sha256"]["float32"], sa.tensor_sha256(row))

    def test_adapter_receives_gradient_at_first_update(self):
        grads = adapter_grads(self.g6_result, self.g6_acc.clip_calls[1])
        self.assertEqual(set(grads), {"fc1.weight", "fc1.bias", "fc2.weight"})
        self.assertGreater(grads["fc2.weight"].abs().max().item(), 0.0)
        # W2 = 0 blocks the first layer's gradient at step 0; it opens after the first update.
        self.assertTrue(torch.equal(grads["fc1.weight"], torch.zeros_like(grads["fc1.weight"])))
        self.assertGreater(self.g6_result["style_adapter"].fc2.weight.abs().max().item(), 0.0)


class AdapterEquivalenceMixin:
    """With the zero-init adapter, step 0 must equal the same G6 path without the adapter (--no_style_adapter),
    bit for bit: losses, base gradients, updated parameters and the saved checkpoint."""

    EXTRA = ()

    @classmethod
    def setUpClass(cls):
        cls.ws = TinyRun()
        flags = ("--save_dtype", "fp32") + tuple(cls.EXTRA)
        cls.ref_result, cls.ref_acc = fakes.run_train(G6_SFT, cls.ws.g6("reference", "--no_style_adapter", *flags))
        cls.ref_spk = G6_SFT.target_speaker_embedding
        cls.ad_result, cls.ad_acc = fakes.run_train(G6_SFT, cls.ws.g6("adapter", *flags))
        cls.ad_spk = G6_SFT.target_speaker_embedding

    @classmethod
    def tearDownClass(cls):
        cls.ws.tmp.cleanup()

    def test_losses_identical_before_first_update(self):
        self.assertEqual((len(self.ref_acc.backward_losses), len(self.ad_acc.backward_losses)), (4, 4))
        for a, b in zip(self.ref_acc.backward_losses, self.ad_acc.backward_losses):
            self.assertTrue(torch.equal(a, b), (a.item(), b.item()))

    def test_base_gradients_identical_at_first_update(self):
        self.assertEqual((len(self.ref_acc.clip_calls), len(self.ad_acc.clip_calls)), (1, 2))
        with_grad = 0
        for a, b in zip(self.ref_acc.clip_calls[0], self.ad_acc.clip_calls[0]):
            self.assertEqual(a is None, b is None)
            if a is not None:
                with_grad += 1
                self.assertTrue(torch.equal(a, b))
        self.assertGreater(with_grad, 20)

    def test_parameters_and_checkpoint_identical_after_first_update(self):
        assert_same_tensors(self, self.ref_acc.snapshots[0], self.ad_acc.snapshots[0])
        reference = load_file(os.path.join(self.ws.checkpoint("reference"), "model.safetensors"))
        adapter = load_file(os.path.join(self.ws.checkpoint("adapter"), "model.safetensors"))
        assert_same_tensors(self, reference, adapter)
        self.assertFalse(os.path.exists(os.path.join(self.ws.checkpoint("reference"), sa.ADAPTER_SIDECAR)))

    def test_alignment_is_inference_by_default(self):
        for out in ("reference", "adapter"):
            self.assertEqual(self.ws.receipt(out)["alignment"], "inference")
        self.assertEqual(self.ws.receipt("reference")["style_entry"], "disabled")
        self.assertIsNone(self.ref_result["style_adapter"])


class InferenceFp32AdapterEquivalenceTest(AdapterEquivalenceMixin, unittest.TestCase):
    """--alignment inference (default) on the plain fp32 path."""

    def test_the_path_is_fp32(self):
        run = self.ws.receipt("adapter")["run"]
        self.assertEqual((run["autocast"], run["speaker_encoder_dtype"]), ("off", "float32"))
        self.assertIs(self.ad_acc.models[0].talker.last_logits_dtype, torch.float32)


class InferenceBf16AdapterEquivalenceTest(AdapterEquivalenceMixin, unittest.TestCase):
    """--alignment inference on the real numeric path: bf16 autocast over FP32 master weights with a bf16
    speaker encoder."""

    EXTRA = ("--autocast", "bf16", "--speaker_encoder_dtype", "bf16")

    def test_the_path_really_is_mixed_precision(self):
        for acc in (self.ref_acc, self.ad_acc):
            model = acc.models[0]
            self.assertEqual({p.dtype for p in model.talker.parameters()}, {torch.float32})  # FP32 master weights
            self.assertEqual({p.dtype for p in model.speaker_encoder.parameters()}, {torch.bfloat16})
            self.assertIs(model.speaker_encoder.last_input_dtype, torch.bfloat16)
            self.assertIs(model.talker.last_logits_dtype, torch.bfloat16)  # the talker ran under bf16 autocast
        self.assertIs(self.ad_spk.dtype, torch.bfloat16)
        self.assertTrue(torch.equal(self.ref_spk, self.ad_spk))
        run = self.ws.receipt("adapter")["run"]
        self.assertEqual((run["autocast"], run["speaker_encoder_dtype"]), ("bf16", "bfloat16"))


class AlignmentPairingTest(unittest.TestCase):
    """The pairing each --alignment trains, seen through oracle probes (fakes.AlignmentProbe) on micro-batches
    of 3 with right padding.  inference: talker logit p <-> codec-0 label p+1, lm_head[j] <-> group j+1,
    sub-talker hidden from the predicting position, text through text_projection (as measured on the
    pretrained 1.7B-Base).  official: the 022e286b pairing."""

    def run_probe(self, alignment):
        run = new_run(self, fakes.CLEAN_CASES)
        collated, projected = [], []
        collate = G6_DS.TTSDataset.collate_fn
        load = fakes.FakeQwen3TTSModel.from_pretrained

        def recording_collate(dataset, batch):
            out = collate(dataset, batch)
            collated.append(out)
            return out

        def loading(path, **kwargs):
            tts = load(path, **kwargs)
            tts.model.talker.text_projection = fakes.Doubler(projected)
            return tts

        probe = fakes.AlignmentProbe(lambda i: collated[i])
        talker_patch, sub_patch = probe.patches()
        with mock.patch.object(G6_DS.TTSDataset, "collate_fn", recording_collate), \
                mock.patch.object(fakes.FakeQwen3TTSModel, "from_pretrained", loading), talker_patch, sub_patch:
            _, acc = fakes.run_train(G6_SFT, run.argv("g6", "--no_style_adapter", "--alignment", alignment))
        batches = [call["batch"] for call in probe.talker_calls]
        self.assertEqual(len(batches), 4)
        self.assertTrue(all(b["attention_mask"].shape[0] == 3 for b in batches))
        self.assertTrue(any(bool((b["attention_mask"] == 0).any()) for b in batches))  # right padding present
        role_text = fakes.build_tiny_model().talker.model.text_embedding(batches[0]["input_ids"][:, :3, 0]).detach()
        return acc, probe, projected, batches, role_text

    def test_inference_alignment_pairs_targets_like_generate(self):
        acc, probe, projected, batches, role_text = self.run_probe("inference")
        # The oracle is confident about label p+1 at logit p and about group j+1 at lm_head[j]: the step's
        # loss is ~0 only if it pairs exactly those targets (any other pairing costs ~60 per target).
        for loss in acc.backward_losses:
            self.assertLess(loss.item(), 1e-6)
        self.assertTrue(all(call["labels"] is None for call in probe.talker_calls))  # the step computes its own CE
        for call, batch in zip(probe.sub_calls, batches):  # hidden of position p paired with the frame at p+1
            p, r = call["position"], call["row"]
            self.assertEqual(len(p), int(batch["codec_mask"].sum()))  # every frame once
            self.assertTrue(bool(batch["codec_mask"][r, p + 1].all()))
            self.assertTrue(torch.equal(call["codec_ids"], batch["codec_ids"][r, p + 1]))
        self.assertEqual(len(projected), 4)  # text_projection applied once per micro-batch
        self.assertTrue(torch.equal(probe.talker_calls[0]["inputs"][:, :3], 2.0 * role_text))

    def test_official_alignment_keeps_the_022e286b_pairing(self):
        acc, probe, projected, batches, role_text = self.run_probe("official")
        for loss in acc.backward_losses:
            self.assertGreater(loss.item(), 20.0)  # it does not train the targets generate() predicts
        self.assertTrue(all(call["labels"] is not None for call in probe.talker_calls))
        for call, batch in zip(probe.sub_calls, batches):  # hidden of the frame's own position
            p, r = call["position"], call["row"]
            self.assertTrue(bool(batch["codec_mask"][r, p].all()))
            self.assertTrue(torch.equal(call["codec_ids"], batch["codec_ids"][r, p]))
        self.assertEqual(projected, [])  # no text_projection
        self.assertTrue(torch.equal(probe.talker_calls[0]["inputs"][:, :3], role_text))

    def test_receipt_and_sidecar_record_the_alignment(self):
        for alignment in ("inference", "official"):
            with self.subTest(alignment=alignment):
                run = new_run(self, fakes.CLEAN_CASES)
                extra = () if alignment == "inference" else ("--alignment", "official")  # inference is the default
                fakes.run_train(G6_SFT, run.argv("g6", *extra))
                r = run.receipt("g6")
                self.assertEqual((r["alignment"], r["run"]["args"]["alignment"]), (alignment, alignment))
                _, sidecar = sa.load_style_adapter(run.checkpoint("g6"))
                self.assertEqual(sidecar["alignment"], alignment)


class InferenceLossTest(unittest.TestCase):
    """--alignment inference on the plain tiny model (no probe): the step's loss equals
    mean CE(talker logits, codec_0_labels[:, 1:]) + 0.3 * mean CE(sub logits, codes[:, 1:]), recomputed here with
    an independent log-softmax gather in float64, on right-padded micro-batches of 3."""

    def test_weight_and_reduction(self):
        run = new_run(self, fakes.CLEAN_CASES)
        collated, talker_logits, sub_out = [], [], []
        collate = G6_DS.TTSDataset.collate_fn
        talker_forward = fakes.TinyTalker.forward
        sub_forward = fakes.TinyTalker.forward_sub_talker_finetune

        def recording_collate(dataset, batch):
            out = collate(dataset, batch)
            collated.append(out)
            return out

        def recording_talker(module, **kwargs):
            out = talker_forward(module, **kwargs)
            talker_logits.append(out.logits.detach().clone())
            return out

        def recording_sub(module, codec_ids, talker_hidden_states):
            logits, loss = sub_forward(module, codec_ids, talker_hidden_states)
            sub_out.append((logits.detach().clone(), codec_ids.clone()))
            return logits, loss

        with mock.patch.object(G6_DS.TTSDataset, "collate_fn", recording_collate), \
                mock.patch.object(fakes.TinyTalker, "forward", recording_talker), \
                mock.patch.object(fakes.TinyTalker, "forward_sub_talker_finetune", recording_sub):
            _, acc = fakes.run_train(G6_SFT, run.argv("g6", *run.gate_args()))  # adapter at zero: penalty 0

        def mean_nll(logits, targets):
            keep = targets != -100
            log_probs = torch.log_softmax(logits.double(), dim=-1)[keep]
            return -log_probs.gather(-1, targets[keep].unsqueeze(-1)).sum() / keep.sum()

        def row_mean_nll(logits, targets):  # a different reduction, to show the test can tell them apart
            return torch.stack([mean_nll(logits[i], targets[i]) for i in range(targets.shape[0])]).mean()

        self.assertEqual(len(acc.backward_losses), 4)
        self.assertTrue(any(bool((b["attention_mask"] == 0).any()) for b in collated[:4]))  # right padding present
        weight_seen = reduction_seen = False
        for i, loss in enumerate(acc.backward_losses):  # the four micro-batches before the first update
            batch = collated[i]
            labels = batch["codec_0_labels"][:, 1:]
            sub_logits, codes = sub_out[i]
            self.assertTrue(torch.equal(codes, batch["codec_ids"][batch["codec_mask"]]))
            talker_ce = mean_nll(talker_logits[i], labels)
            sub_ce = mean_nll(sub_logits, codes[:, 1:])
            expected = (talker_ce + 0.3 * sub_ce).item()
            self.assertAlmostEqual(loss.item(), expected, delta=1e-5 * max(1.0, expected))
            # The tolerance is far tighter than what a different weight or a per-row reduction would change.
            weight_seen |= abs((talker_ce + 0.5 * sub_ce).item() - loss.item()) > 1e-4
            reduction_seen |= abs((row_mean_nll(talker_logits[i], labels) + 0.3 * sub_ce).item() - loss.item()) > 1e-4
        self.assertTrue(weight_seen and reduction_seen)


class AlignmentGateRecordTest(unittest.TestCase):
    def test_inference_without_a_gate_warns_loudly_but_runs(self):
        run = new_run(self, fakes.CLEAN_CASES)
        with self.assertLogs("g6.style", level="WARNING") as cm:
            fakes.run_train(G6_SFT, run.argv("g6"))
        self.assertEqual(len(cm.output), 1)
        self.assertIn("[G6-ALIGN] WARNING: no --alignment_gate_json", cm.output[0])
        r = run.receipt("g6")
        self.assertEqual(r["outcome"], "completed")
        self.assertIsNone(r["run"]["alignment_gate"])
        self.assertEqual(len(r["run"]["warnings"]), 1)

    def test_official_alignment_does_not_ask_for_a_gate(self):
        run = new_run(self, fakes.CLEAN_CASES)
        with self.assertNoLogs("g6.style", level="WARNING"):
            fakes.run_train(G6_SFT, run.argv("g6", "--alignment", "official"))
        self.assertNotIn("warnings", run.receipt("g6")["run"])

    def test_the_gate_report_is_recorded(self):
        run = new_run(self, fakes.CLEAN_CASES)
        flag = run.gate_args()
        with self.assertNoLogs("g6.style", level="WARNING"):
            fakes.run_train(G6_SFT, run.argv("g6", *flag))
        r = run.receipt("g6")
        gate = r["run"]["alignment_gate"]
        self.assertEqual(gate["sha256"], sa.sha256_file(flag[1]))
        self.assertEqual((gate["verdict"], gate["exit_code"], gate["n_utterances"]), ("pass", 0, 20))
        self.assertEqual(gate["thresholds"]["max_sub_ce"], 6.0)
        self.assertEqual(gate["summary"]["inference"]["sub_top1"], 0.148)
        self.assertTrue(gate["model_path_matches"])
        self.assertNotIn("warnings", r["run"])

    def test_a_failing_foreign_or_unreadable_gate_refuses_before_the_model_loads(self):
        run = new_run(self, fakes.CLEAN_CASES)
        missing = ["--alignment_gate_json", os.path.join(run.root, "no-such-gate.json")]
        for flag, text in (
            (run.gate_args(verdict="fail"), "verdict is 'fail'"),
            (run.gate_args(model_path=os.path.join(run.root, "elsewhere")), "not on --init_model_path"),
            (missing, "could not be read"),
        ):
            with self.subTest(text=text):
                calls = len(fakes.FakeQwen3TTSModel.calls)
                with self.assertLogs("g6.style", level="ERROR") as cm:
                    with self.assertRaises(SystemExit) as ex:
                        fakes.run_train(G6_SFT, run.argv("g6", *flag))
                self.assertEqual(ex.exception.code, sa.EXIT_ALIGNMENT_GATE)
                self.assertEqual(len(fakes.FakeQwen3TTSModel.calls), calls)  # nothing was loaded
                self.assertIn(text, "\n".join(cm.output))
                r = run.receipt("g6")
                self.assertEqual((r["outcome"], r["exit_code"]), ("refused_alignment_gate", 7))
                self.assertIn(text, r["message"])
                self.assertFalse(os.path.exists(run.checkpoint("g6")))


class LabelRefusalTest(unittest.TestCase):
    def test_unusable_labels_refuse_before_the_model_loads(self):
        run = new_run(self)
        calls = len(fakes.FakeQwen3TTSModel.calls)
        with self.assertLogs("g6.style", level="WARNING") as cm:
            with self.assertRaises(SystemExit) as ex:
                fakes.run_train(G6_SFT, run.argv("g6"))
        self.assertEqual(ex.exception.code, sa.EXIT_UNUSABLE_LABELS)
        self.assertEqual(len(fakes.FakeQwen3TTSModel.calls), calls)  # nothing was loaded
        r = run.receipt("g6")
        self.assertEqual((r["outcome"], r["exit_code"]), ("refused_unusable_labels", 3))
        self.assertEqual(
            r["unusable_line_index"], {"missing": [1, 3], "malformed": [4, 10], "nonfinite": [6], "out_of_range": [8]}
        )
        self.assertIn("--allow_origin_fallback", r["message"])
        self.assertEqual((r["epochs"], r["checkpoints"]), ([], []))
        self.assertFalse(os.path.exists(run.checkpoint("g6")))
        log = "\n".join(cm.output)
        for index in (1, 3, 4, 6, 8, 10):
            self.assertIn("at line index %d: unusable label" % index, log)

    def test_allow_origin_fallback_trains_them_as_the_origin(self):
        run = new_run(self)
        fakes.run_train(G6_SFT, run.g6("g6"))
        r = run.receipt("g6")
        self.assertEqual((r["outcome"], r["exit_code"]), ("completed", 0))
        self.assertEqual(r["epochs"][0]["origin_fallback_samples"], 6)
        self.assertEqual(r["unusable_line_index"]["nonfinite"], [6])

    def test_clean_corpus_needs_no_flag(self):
        run = new_run(self, fakes.CLEAN_CASES)
        with self.assertNoLogs("g6.style", level="WARNING"):  # with a passing alignment gate nothing is left to warn
            fakes.run_train(G6_SFT, run.argv("g6", *run.gate_args()))
        r = run.receipt("g6")
        self.assertEqual(r["outcome"], "completed")
        self.assertEqual(r["lines_by_status"]["ok"], 12)
        self.assertEqual(r["unusable_line_index"], {"missing": [], "malformed": [], "nonfinite": [], "out_of_range": []})

    def test_receipt_written_before_epoch_0_and_at_every_epoch_end(self):
        run = new_run(self, fakes.CLEAN_CASES)
        writes = []
        write = sa.StyleRunReceipt.write

        def recording(receipt, path):
            writes.append((receipt.outcome, len(receipt.epochs), len(receipt.checkpoints)))
            return write(receipt, path)

        with mock.patch.object(sa.StyleRunReceipt, "write", recording):
            fakes.run_train(G6_SFT, run.argv("g6", epochs=2))
        self.assertEqual(writes, [("running", 0, 0), ("running", 1, 1), ("running", 2, 2), ("completed", 2, 2)])

    def test_reference_path_without_adapter_does_not_refuse(self):
        run = new_run(self)
        result, _ = fakes.run_train(G6_SFT, run.argv("g6", "--no_style_adapter"))
        self.assertIsNone(result["style_adapter"])
        r = run.receipt("g6")
        self.assertEqual((r["outcome"], r["style_entry"]), ("completed", "disabled"))
        self.assertEqual(r["lines_by_status"]["missing"], 2)  # still counted
        self.assertFalse(os.path.exists(os.path.join(run.checkpoint("g6"), sa.ADAPTER_SIDECAR)))


class BaseModelTest(unittest.TestCase):
    SNAPSHOT = "hub/models--Qwen--Qwen3-TTS-12Hz-1.7B-Base/snapshots/" + REV

    def test_receipt_records_base_hashes_with_repo_id_and_local_path_apart(self):
        run = new_run(self, fakes.CLEAN_CASES)
        fakes.run_train(G6_SFT, run.argv("g6"))
        base = run.receipt("g6")["base"]
        self.assertEqual(base["model_id"], "Qwen/Qwen3-TTS-12Hz-1.7B-Base")
        self.assertEqual(base["local_path"], os.path.abspath(run.model_dir))
        self.assertEqual(base["revision"], REV)
        self.assertEqual(
            base["files_sha256"],
            {
                "config.json": sa.sha256_file(os.path.join(run.model_dir, "config.json")),
                "model.safetensors": sa.sha256_file(os.path.join(run.model_dir, "model.safetensors")),
            },
        )
        _, sidecar = sa.load_style_adapter(run.checkpoint("g6"))
        self.assertEqual(sidecar["base"], base)

    def test_hf_snapshot_revision_and_repo_must_match(self):
        run = new_run(self, fakes.CLEAN_CASES, model_rel=self.SNAPSHOT)
        fakes.run_train(G6_SFT, run.argv("ok"))
        self.assertEqual(run.receipt("ok")["outcome"], "completed")
        calls = len(fakes.FakeQwen3TTSModel.calls)
        for out, flag, value, text in (
            ("bad_rev", "--base_revision", "0" * 40, "snapshot revision"),
            ("bad_repo", "--base_model_id", "Qwen/Qwen3-TTS-12Hz-0.6B-Base", "snapshot repo"),
        ):
            with self.subTest(flag=flag):
                with self.assertRaises(SystemExit) as ex:
                    fakes.run_train(G6_SFT, run.argv(out, flag, value))
                self.assertEqual(ex.exception.code, sa.EXIT_BASE_MODEL)
                r = run.receipt(out)
                self.assertEqual(r["outcome"], "refused_base_model")
                self.assertIn(text, r["message"])
        self.assertEqual(len(fakes.FakeQwen3TTSModel.calls), calls)  # refused before loading

    def test_talker_must_load_as_fp32(self):
        run = new_run(self, fakes.CLEAN_CASES)
        with self.assertRaises(SystemExit) as ex:
            fakes.run_train(G6_SFT, run.argv("g6"), force_dtype=torch.bfloat16)
        self.assertEqual(ex.exception.code, sa.EXIT_NOT_FP32)
        r = run.receipt("g6")
        self.assertEqual(r["outcome"], "refused_not_fp32")
        self.assertIn("bfloat16", r["message"])


class TrainingTest(unittest.TestCase):
    def test_first_layer_learns_after_first_update(self):
        run = new_run(self)
        result, acc = fakes.run_train(G6_SFT, run.g6("g6", epochs=2))
        self.assertEqual(len(acc.clip_calls), 4)  # base + adapter, one update per epoch
        second = adapter_grads(result, acc.clip_calls[3])
        self.assertGreater(second["fc1.weight"].abs().max().item(), 0.0)

    def test_labels_reach_the_adapter_unclipped_and_bad_lines_as_origin(self):
        run = new_run(self)
        seen = []
        forward = sa.StyleAdapter.forward

        def recording(module, s):
            seen.append(s.detach().clone())
            return forward(module, s)

        with mock.patch.object(sa.StyleAdapter, "forward", recording):
            fakes.run_train(G6_SFT, run.g6("g6"))
        rows = Counter(tuple(r.tolist()) for batch in seen for r in batch)
        expected = Counter(
            tuple(torch.tensor(style if status == "ok" else [0.0] * 4, dtype=torch.float32).tolist())
            for status, style in fakes.STYLE_CASES
        )
        self.assertEqual(rows, expected)
        self.assertIn(tuple(torch.tensor([0.9, 0.0, 0.0, 0.0]).tolist()), rows)  # energy 0.9 > box 0.6, kept
        self.assertIn((-1.0, -1.0, 1.0, 1.0), rows)  # outside the box on three axes, kept

    def test_receipt_counts_origin_fallbacks(self):
        run = new_run(self)
        fakes.run_train(G6_SFT, run.g6("g6", "--code_commit", "c0ffee"))
        r = run.receipt("g6")
        expected = Counter(status for status, _ in fakes.STYLE_CASES)
        self.assertEqual(r["lines_by_status"], {s: expected.get(s, 0) for s in sa.STATUS_CODES})
        self.assertEqual(
            r["unusable_line_index"], {"missing": [1, 3], "malformed": [4, 10], "nonfinite": [6], "out_of_range": [8]}
        )
        epoch = r["epochs"][0]
        self.assertEqual(epoch["samples_by_status"], r["lines_by_status"])  # one epoch sees every line once
        self.assertEqual(epoch["origin_fallback_samples"], 6)
        self.assertEqual((epoch["norm_over_bound_samples"], epoch["norm_samples"], epoch["penalty_max"]), (0, 12, 0.0))
        self.assertEqual(r["run"]["args"]["code_commit"], "c0ffee")
        self.assertEqual(r["checkpoints"][0]["dir"], "checkpoint-epoch-0")
        self.assertGreater(r["speaker_embedding_norm"], 0.0)

    def test_norm_penalty_switches_on_only_above_the_bound(self):
        run = new_run(self)
        _, acc = fakes.run_train(G6_SFT, run.g6("g6", "--style_lr", "1.0", epochs=2))
        e0, e1 = run.receipt("g6")["epochs"]
        self.assertEqual((e0["norm_over_bound_samples"], e0["penalty_max"]), (0, 0.0))  # adapter still zero
        # One large adapter update pushes non-origin labels over the bound; origin rows stay at zero (pinned).
        self.assertGreater(e1["norm_over_bound_samples"], 0)
        self.assertLessEqual(e1["norm_over_bound_samples"], 5)  # 5 non-origin "ok" labels in the corpus
        self.assertGreater(e1["penalty_mean"], 0.0)
        self.assertIn("over norm bound %d/12" % e1["norm_over_bound_samples"], acc.printed[-1])
        # The penalty is part of the optimised loss: same run with coefficient 0 gives lower epoch-1 losses.
        run0 = new_run(self)
        _, acc0 = fakes.run_train(G6_SFT, run0.g6("g6", "--style_lr", "1.0", "--style_penalty_coef", "0", epochs=2))
        for a, b in zip(acc.backward_losses[:4], acc0.backward_losses[:4]):
            self.assertTrue(torch.equal(a, b))
        pairs = list(zip(acc.backward_losses[4:], acc0.backward_losses[4:]))
        self.assertTrue(all(a.item() >= b.item() for a, b in pairs))
        self.assertTrue(any(a.item() > b.item() for a, b in pairs))

    def test_literal_mlp_option(self):
        run = new_run(self)
        result, _ = fakes.run_train(G6_SFT, run.g6("g6", "--no-style_pin_origin"))
        self.assertIsNotNone(result["style_adapter"].fc2.bias)
        _, sidecar = sa.load_style_adapter(run.checkpoint("g6"))
        self.assertFalse(sidecar["pin_origin"])


class CheckpointBindingTest(unittest.TestCase):
    def test_sidecar_and_receipt_bind_each_saved_checkpoint(self):
        run = new_run(self, fakes.CLEAN_CASES)
        fakes.run_train(G6_SFT, run.argv("g6", epochs=2))
        r = run.receipt("g6")
        for epoch in (0, 1):
            ckpt = run.checkpoint("g6", epoch)
            digest = sa.sha256_file(os.path.join(ckpt, "model.safetensors"))
            _, sidecar = sa.load_style_adapter(ckpt)
            self.assertEqual(sidecar["checkpoint"]["model_sha256"], digest)
            self.assertEqual(sidecar["checkpoint"]["epoch"], epoch)
            self.assertEqual(r["checkpoints"][epoch]["model_sha256"], digest)
            self.assertEqual(r["checkpoints"][epoch]["style_adapter_sha256"], sidecar["weights_sha256"])
            self.assertEqual(r["checkpoints"][epoch]["speaker_row_sha256"], sidecar["speaker_row"]["sha256"])
            self.assertEqual(sa.verify_checkpoint(ckpt, sidecar), ["model.safetensors"])
        _, sidecar0 = sa.load_style_adapter(run.checkpoint("g6", 0))
        with self.assertRaisesRegex(ValueError, "wrong checkpoint"):  # epoch-0 adapter, epoch-1 weights
            sa.verify_checkpoint(run.checkpoint("g6", 1), sidecar0)

    def test_default_bf16_save_row3000_hashes_for_both_load_dtypes(self):
        run = new_run(self, fakes.CLEAN_CASES)
        result, acc = fakes.run_train(G6_SFT, run.argv("g6"))
        ckpt = run.checkpoint("g6")
        state = load_file(os.path.join(ckpt, "model.safetensors"))
        self.assertTrue(all(v.dtype == torch.bfloat16 for v in state.values() if v.is_floating_point()))
        saved = state["talker.model.codec_embedding.weight"][3000]
        spk = G6_SFT.target_speaker_embedding[0]
        self.assertTrue(torch.equal(saved, spk.to(torch.bfloat16)))
        # The row-3000 write went to a copy: the live weights still hold the trained row.
        live = acc.models[0].talker.model.codec_embedding.weight.detach()[3000]
        self.assertTrue(torch.equal(live, acc.snapshots[-1]["talker.model.codec_embedding.weight"][3000]))
        self.assertFalse(torch.equal(live, spk))
        adapter, sidecar = sa.load_style_adapter(ckpt)
        for key, value in result["style_adapter"].state_dict().items():
            self.assertTrue(torch.equal(value, adapter.state_dict()[key]), key)
        self.assertEqual(sidecar["speaker_row"]["saved_dtype"], "bfloat16")
        self.assertEqual(
            sidecar["speaker_row"]["sha256"], {"bfloat16": sa.tensor_sha256(saved), "float32": sa.tensor_sha256(saved.float())}
        )
        offset = adapter(torch.tensor([[0.6, 0.0, 0.0, 0.0]]))[0].detach()
        for dtype in (torch.bfloat16, torch.float32):  # as from_pretrained(..., dtype=...) would load the checkpoint
            with self.subTest(dtype=dtype):
                model = fakes.build_tiny_model().to(dtype)
                weight = model.talker.model.codec_embedding.weight
                with torch.no_grad():
                    weight[3000] = saved.to(dtype)
                with si.speaker_row_swapped(model, adapter, [0.9, 0.0, 0.0, 0.0], sidecar=sidecar) as info:
                    swapped = weight.detach()[3000].clone()
                self.assertEqual(info["used"], [0.6, 0.0, 0.0, 0.0])  # clipped at inference
                self.assertTrue(torch.equal(swapped, (saved.to(dtype).float() + offset).to(dtype)))
                self.assertTrue(torch.equal(weight.detach()[3000], saved.to(dtype)))
        model = fakes.build_tiny_model()  # a model whose row 3000 is not this checkpoint's
        with self.assertRaisesRegex(ValueError, "does not match"):
            with si.speaker_row_swapped(model, adapter, [0.9, 0.0, 0.0, 0.0], sidecar=sidecar):
                pass

    def test_save_fp32_last_keeps_the_final_master_weights(self):
        run = new_run(self, fakes.CLEAN_CASES)
        _, acc = fakes.run_train(G6_SFT, run.argv("g6", "--save_fp32_last", epochs=2))
        self.assertFalse(os.path.exists(os.path.join(run.checkpoint("g6", 0), sa.CHECKPOINT_FP32_FILE)))
        ckpt = run.checkpoint("g6", 1)
        fp32 = load_file(os.path.join(ckpt, sa.CHECKPOINT_FP32_FILE))
        bf16 = load_file(os.path.join(ckpt, "model.safetensors"))
        self.assertEqual(fp32.keys(), bf16.keys())
        self.assertTrue(all(v.dtype == torch.float32 for v in fp32.values() if v.is_floating_point()))
        live = acc.models[0].state_dict()
        rest = torch.ones(fakes.CODEC_VOCAB, dtype=torch.bool)
        rest[3000] = False
        for key, value in fp32.items():
            if key == "talker.model.codec_embedding.weight":
                self.assertTrue(torch.equal(value[rest], live[key][rest]))
                self.assertTrue(torch.equal(value[3000], G6_SFT.target_speaker_embedding[0].float()))
            else:
                self.assertTrue(torch.equal(value, live[key]), key)
            if value.is_floating_point():
                self.assertTrue(torch.equal(bf16[key], value.to(torch.bfloat16)), key)  # bf16 file = master rounded
        digest = sa.sha256_file(os.path.join(ckpt, sa.CHECKPOINT_FP32_FILE))
        _, sidecar = sa.load_style_adapter(ckpt)
        self.assertEqual(sidecar["checkpoint"]["model_fp32_sha256"], digest)
        r = run.receipt("g6")
        self.assertEqual(r["checkpoints"][1]["model_fp32_sha256"], digest)
        self.assertIsNone(r["checkpoints"][0]["model_fp32_sha256"])
        self.assertEqual(sa.verify_checkpoint(ckpt, sidecar, include_fp32=True), ["model.safetensors", "model.fp32.safetensors"])


class NonFiniteLossTest(unittest.TestCase):
    def test_stops_with_an_updated_receipt_and_exit_code(self):
        run = new_run(self, fakes.CLEAN_CASES)
        forward = fakes.TinyTalker.forward
        calls = {"n": 0}

        def poisoned(module, *args, **kwargs):
            out = forward(module, *args, **kwargs)
            calls["n"] += 1
            if calls["n"] == 2:  # both alignments see it: inference computes its CE from the logits
                out.logits = out.logits * float("nan")
                if out.loss is not None:
                    out.loss = out.loss * float("nan")
            return out

        with mock.patch.object(fakes.TinyTalker, "forward", poisoned):
            with self.assertLogs("g6.style", level="ERROR"):
                with self.assertRaises(SystemExit) as ex:
                    fakes.run_train(G6_SFT, run.argv("g6"))
        self.assertEqual(ex.exception.code, sa.EXIT_NONFINITE_LOSS)
        acc = fakes.FakeAccelerator.instances[-1]
        self.assertEqual(len(acc.backward_losses), 1)  # stopped before the bad backward
        r = run.receipt("g6")
        self.assertEqual((r["outcome"], r["exit_code"]), ("nonfinite_loss", 4))
        self.assertEqual((r["failure"]["epoch"], r["failure"]["step"]), (0, 1))
        self.assertEqual((r["failure"]["loss"], r["failure"]["main_loss"]), ("nan", "nan"))
        self.assertEqual(r["epochs"][0]["batches"], 1)
        self.assertFalse(os.path.exists(run.checkpoint("g6")))
        text = run.receipt_text("g6")
        self.assertNotIn("NaN", text)  # strict JSON
        self.assertNotIn("Infinity", text)


class GuardTest(unittest.TestCase):
    def test_multi_process_refused(self):
        run = new_run(self)
        fakes.FakeAccelerator.num_processes_default = 2
        try:
            with self.assertRaises(SystemExit):
                fakes.run_train(G6_SFT, run.g6("g6"))
        finally:
            fakes.FakeAccelerator.num_processes_default = 1

    def test_init_model_path_must_be_a_local_snapshot(self):
        run = new_run(self)
        argv = run.g6("g6")
        argv[1] = os.path.join(run.root, "no-such-snapshot")
        calls = len(fakes.FakeQwen3TTSModel.calls)
        with self.assertRaises(SystemExit) as ex:
            fakes.run_train(G6_SFT, argv)
        self.assertEqual(ex.exception.code, sa.EXIT_BASE_MODEL)
        self.assertEqual(len(fakes.FakeQwen3TTSModel.calls), calls)  # refused before loading anything
        self.assertEqual(run.receipt("g6")["outcome"], "refused_base_model")


if __name__ == "__main__":
    unittest.main()
