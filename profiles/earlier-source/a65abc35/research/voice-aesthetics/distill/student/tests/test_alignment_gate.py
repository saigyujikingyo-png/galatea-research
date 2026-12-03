# coding=utf-8
"""CPU tests for check_alignment_pretrained.py on the tiny stand-in with oracle probes (no model download)."""
import contextlib
import io
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fakes  # noqa: E402

import torch  # noqa: E402

TMP_ROOT = fakes.G6_DIR / "tests" / "_tmp"
G6_DS = GATE = None


def setUpModule():
    global G6_DS, GATE
    G6_DS, _ = fakes.load_g6()
    GATE = fakes.load_module("check_alignment_pretrained", fakes.G6_DIR / "check_alignment_pretrained.py")


def summary(off_g0, inf_g0, inf_top1, off_sub, inf_sub, inf_sub_top1=0.148):
    return {
        "official": {"g0_ce": off_g0, "g0_top1": 0.0, "sub_ce": off_sub, "sub_top1": 0.0},
        "inference": {"g0_ce": inf_g0, "g0_top1": inf_top1, "sub_ce": inf_sub, "sub_top1": inf_sub_top1},
    }


class GateLogicTest(unittest.TestCase):
    def test_the_reference_measurement_passes(self):
        self.assertEqual(GATE.gate(summary(12.94, 1.12, 0.664, 9.54, 4.51, 0.148)), [])

    def test_a_wrong_but_unshifted_sub_pairing_fails(self):
        # The evidence's wrong-but-unshifted sub-talker variants sit at CE 7.07-7.38 (top-1 <= 0.043); chance 7.625.
        failures = GATE.gate(summary(12.94, 1.12, 0.664, 9.54, 7.1, 0.043))
        self.assertLess(7.1, 0.75 * 9.54)  # the ratio alone would let it through
        self.assertEqual(len(failures), 2)
        self.assertTrue(any("not below 6.00" in f for f in failures))
        self.assertTrue(any("sub-codebook top-1" in f for f in failures))

    def test_each_condition_fails_on_its_own(self):
        cases = (
            summary(12.94, 6.5, 0.664, 9.54, 4.51),  # group-0 CE ratio 0.502
            summary(12.94, 1.12, 0.30, 9.54, 4.51),  # group-0 top-1 not above 0.30
            summary(12.94, 1.12, 0.664, 7.0, 5.9),  # sub CE ratio 0.84 (absolute and top-1 fine)
            summary(12.94, 1.12, 0.664, 20.0, 6.5),  # sub CE above 6.0 (ratio fine)
            summary(12.94, 1.12, 0.664, 9.54, 4.51, 0.08),  # sub top-1 not above 0.08
        )
        for case in cases:
            with self.subTest(case=case):
                self.assertEqual(len(GATE.gate(case)), 1)
        nan = float("nan")
        self.assertEqual(len(GATE.gate(summary(nan, 1.12, nan, 9.54, nan, nan))), 5)  # NaN never passes

    def test_every_threshold_is_overridable(self):
        case = summary(12.94, 6.5, 0.664, 9.54, 7.1, 0.06)
        self.assertEqual(len(GATE.gate(case)), 3)
        self.assertEqual(GATE.gate(case, max_ce_ratio=0.6, max_sub_ce=7.2, min_sub_top1=0.05), [])
        self.assertEqual(len(GATE.gate(summary(12.94, 1.12, 0.664, 9.54, 4.51), min_top1=0.7, max_sub_ce_ratio=0.4)), 2)
        self.assertEqual(
            GATE.DEFAULT_THRESHOLDS,
            {"max_ce_ratio": 0.5, "min_top1": 0.30, "max_sub_ce_ratio": 0.75, "max_sub_ce": 6.0, "min_sub_top1": 0.08},
        )


class EvaluateBatchTest(unittest.TestCase):
    """evaluate_batch pairs targets as specified, on single utterances and on a right-padded batch of 3."""

    def setUp(self):
        self.model = fakes.build_tiny_model().eval()
        with self.assertNoLogs("g6.style", level="WARNING"):
            ds = G6_DS.TTSDataset(fakes.make_lines(fakes.CLEAN_CASES), fakes.FakeProcessor(), fakes.TINY_CONFIG)
        self.batches = [ds.collate_fn([ds[0]]), ds.collate_fn([ds[5]]), ds.collate_fn([ds[i] for i in (1, 2, 3)])]
        self.assertTrue(bool((self.batches[-1]["attention_mask"] == 0).any()))  # right padding present

    def evaluate(self, offset):
        out = []
        for batch in self.batches:
            probe = fakes.AlignmentProbe(lambda i, batch=batch: batch, offset=offset)
            talker_patch, sub_patch = probe.patches()
            with talker_patch, sub_patch:
                out.append((GATE.evaluate_batch(self.model, batch), probe, batch))
        return out

    def test_inference_pairing_is_the_one_generate_uses(self):
        for r, probe, batch in self.evaluate(offset=1):  # oracle confident about label p+1 / group j+1
            inference, official = r["inference"], r["official"]
            self.assertLess(inference["g0_ce"], 1e-6)
            self.assertEqual((inference["g0_top1"], inference["sub_top1"]), (1.0, 1.0))
            self.assertLess(inference["sub_ce"], 1e-6)
            self.assertEqual(inference["g0_n"], int((batch["codec_0_labels"] != -100).sum()))  # every frame and eos
            self.assertGreater(official["g0_ce"], 20.0)
            self.assertGreater(official["sub_ce"], 20.0)
            # The installed loss_function reproduces the official pairing measured by hand.
            self.assertLess(official["check_runtime_talker_loss"], 1e-4)
            self.assertLess(official["check_runtime_sub_loss"], 1e-4)
            official_call, inference_call = probe.sub_calls
            p, row = inference_call["position"], inference_call["row"]  # the predicting position
            self.assertTrue(torch.equal(inference_call["codec_ids"], batch["codec_ids"][row, p + 1]))
            p, row = official_call["position"], official_call["row"]  # the frame's own position
            self.assertTrue(torch.equal(official_call["codec_ids"], batch["codec_ids"][row, p]))

    def test_official_pairing_scores_the_doubly_shifted_targets(self):
        for r, _, _ in self.evaluate(offset=2):  # oracle confident about label p+2 / group j+2
            self.assertLess(r["official"]["g0_ce"], 1e-6)
            self.assertLess(r["official"]["sub_ce"], 1e-6)
            self.assertGreater(r["inference"]["g0_ce"], 20.0)
            self.assertGreater(r["inference"]["sub_ce"], 20.0)


class MainTest(unittest.TestCase):
    def run_main(self, offset=1, lines=None, extra_patches=(), **probe_kwargs):
        TMP_ROOT.mkdir(exist_ok=True)
        tmp = tempfile.TemporaryDirectory(dir=str(TMP_ROOT), ignore_cleanup_errors=True)
        self.addCleanup(tmp.cleanup)
        model_dir = fakes.make_model_dir(tmp.name)
        jsonl = fakes.write_jsonl(os.path.join(tmp.name, "codes.jsonl"), lines or fakes.make_lines(fakes.CLEAN_CASES))
        out = os.path.join(tmp.name, "gate.json")
        current = {}
        collate = G6_DS.TTSDataset.collate_fn

        def recording_collate(dataset, batch):
            current["batch"] = collate(dataset, batch)
            return current["batch"]

        probe = fakes.AlignmentProbe(lambda i: current["batch"], offset=offset, **probe_kwargs)
        argv = ["--model_path", model_dir, "--jsonl", jsonl, "--n", "5", "--device", "cpu", "--out", out]
        with contextlib.ExitStack() as stack:
            stack.enter_context(mock.patch.dict(sys.modules, {"dataset": G6_DS}))
            stack.enter_context(mock.patch.object(G6_DS.TTSDataset, "collate_fn", recording_collate))
            for patch in probe.patches() + tuple(extra_patches):
                stack.enter_context(patch)
            stack.enter_context(contextlib.redirect_stdout(io.StringIO()))
            stack.enter_context(contextlib.redirect_stderr(io.StringIO()))
            code = GATE.main(argv)
        report = None
        if os.path.exists(out):
            with open(out, "r", encoding="utf-8") as f:
                report = json.load(f)
        return code, report

    def test_passes_when_the_inference_pairing_fits(self):
        code, report = self.run_main(offset=1)
        self.assertEqual(code, 0)
        self.assertEqual((report["verdict"], report["failures"], report["premise_failures"]), ("pass", [], []))
        self.assertEqual(report["summary"]["n_utterances"], 5)
        self.assertEqual(report["summary"]["inference_wins_g0_ce"], 5)
        self.assertEqual(report["summary"]["inference"]["g0_top1"], 1.0)
        self.assertEqual(report["thresholds"], dict(GATE.DEFAULT_THRESHOLDS, check_tolerance=GATE.CHECK_TOLERANCE))
        self.assertEqual((report["device"], report["dtype"]), ("cpu", "fp32"))
        call = fakes.FakeQwen3TTSModel.calls[-1]
        self.assertEqual((call["torch_dtype"], call["attn_implementation"], call["device_map"]), (torch.float32, "sdpa", "cpu"))

    def test_fails_when_the_official_pairing_fits_better(self):
        code, report = self.run_main(offset=2)
        self.assertEqual(code, 1)
        self.assertEqual(report["verdict"], "fail")
        self.assertEqual(len(report["failures"]), 5)

    def test_exit_2_when_the_talker_runtime_loss_no_longer_shifts(self):
        code, report = self.run_main(offset=1, runtime_talker_shift=False)
        self.assertEqual(code, 2)
        self.assertEqual(report["verdict"], "inconsistent_official_pairing")
        self.assertEqual(len(report["premise_failures"]), 1)
        self.assertIn("talker runtime loss", report["premise_failures"][0])
        self.assertGreater(report["summary"]["max_check_runtime_talker_loss"], 1.0)

    def test_exit_2_when_the_sub_talker_runtime_loss_no_longer_shifts(self):
        code, report = self.run_main(offset=1, runtime_sub_shift=False)
        self.assertEqual(code, 2)
        self.assertEqual(report["verdict"], "inconsistent_official_pairing")
        self.assertEqual(len(report["premise_failures"]), 1)
        self.assertIn("sub-talker runtime loss", report["premise_failures"][0])
        self.assertGreater(report["summary"]["max_check_runtime_sub_loss"], 1.0)
        self.assertLess(report["summary"]["max_check_runtime_talker_loss"], 1e-4)

    def test_premise_check_uses_the_trainers_talker_call(self):
        # The official pass must go through talker(..., labels=codec_0_labels[:, 1:]), not loss_function alone.
        def never(*args, **kwargs):
            raise AssertionError("the gate must not call loss_function directly")

        patch = mock.patch.object(fakes.TinyTalker, "loss_function", property(lambda self: never))
        code, report = self.run_main(offset=1, extra_patches=(patch,))
        self.assertEqual(code, 0)

    def test_no_usable_utterance(self):
        lines = [{key: value for key, value in line.items() if key != "audio_codes"} for line in fakes.make_lines(fakes.CLEAN_CASES)]
        code, report = self.run_main(lines=lines)
        self.assertEqual((code, report), (2, None))


if __name__ == "__main__":
    unittest.main()
