# coding=utf-8
"""CPU unit tests for style_adapter.py and style_infer.py (no model download)."""
import hashlib
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fakes  # noqa: E402  (also puts the G6 folder on sys.path)

import numpy as np  # noqa: E402
import torch  # noqa: E402

import style_adapter as sa  # noqa: E402
import style_infer as si  # noqa: E402

TMP_ROOT = fakes.G6_DIR / "tests" / "_tmp"


def temp_dir():
    TMP_ROOT.mkdir(exist_ok=True)
    return tempfile.TemporaryDirectory(dir=str(TMP_ROOT), ignore_cleanup_errors=True)


def read_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def write_json(path, data):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f)


def row_sidecar(row, ratio=0.5, alignment="inference"):
    """The parts of a sidecar the inference helpers read, for a given saved row 3000."""
    return {"speaker_row": {"sha256": sa.row_sha256_by_dtype(row)}, "norm_bound_ratio": ratio, "alignment": alignment}


class ConstantsTest(unittest.TestCase):
    def test_coordinate_order_target_box_and_pins(self):
        self.assertEqual(sa.COORDS, ("energy", "pace_relax", "breath_close", "brightness"))
        self.assertEqual(
            sa.TARGET_BOX,
            {"energy": (-1.0, 0.6), "pace_relax": (-0.6, 1.0), "breath_close": (-0.5, 0.6), "brightness": (-0.8, 0.7)},
        )
        self.assertEqual(sa.TRAIN_LABEL_RANGE, (-1.0, 1.0))
        self.assertEqual((sa.SPEAKER_SLOT, sa.SPEAKER_ROW, sa.HIDDEN_DIM, sa.NORM_BOUND_RATIO), (6, 3000, 64, 0.5))
        self.assertEqual(sa.BASE_REVISION, "fd4b254389122332181a7c3db7f27e918eec64e3")
        self.assertEqual(sa.OFFICIAL_CODE["commit"], "022e286b")

    def test_official_reference_copies_unmodified(self):
        for name, digest in fakes.OFFICIAL_SHA256.items():
            self.assertEqual(sa.sha256_file(str(fakes.OFFICIAL_DIR / name)), digest, name)


class ClipTest(unittest.TestCase):
    def test_inside_box_unchanged(self):
        s = (0.1, -0.2, 0.3, -0.4)
        self.assertEqual(sa.clip_to_target_box(s), s)

    def test_each_bound(self):
        self.assertEqual(sa.clip_to_target_box((1.0, 1.0, 1.0, 1.0)), (0.6, 1.0, 0.6, 0.7))
        self.assertEqual(sa.clip_to_target_box((-1.0, -1.0, -1.0, -1.0)), (-1.0, -0.6, -0.5, -0.8))
        self.assertEqual(sa.clip_to_target_box((5.0, -5.0, 5.0, -5.0)), (0.6, -0.6, 0.6, -0.8))

    def test_bounds_are_inclusive(self):
        lo = tuple(sa.TARGET_BOX[c][0] for c in sa.COORDS)
        hi = tuple(sa.TARGET_BOX[c][1] for c in sa.COORDS)
        self.assertEqual(sa.clip_to_target_box(lo), lo)
        self.assertEqual(sa.clip_to_target_box(hi), hi)

    def test_tensor_batch(self):
        s = torch.tensor([[1.0, 1.0, 1.0, 1.0], [-1.0, -1.0, -1.0, -1.0], [0.0, 0.0, 0.0, 0.0]])
        expected = torch.tensor([[0.6, 1.0, 0.6, 0.7], [-1.0, -0.6, -0.5, -0.8], [0.0, 0.0, 0.0, 0.0]])
        self.assertTrue(torch.equal(sa.clip_to_target_box(s), expected))


class TrainLabelTest(unittest.TestCase):
    def test_statuses(self):
        box = {"energy": 0.1, "pace_relax": 0.0, "breath_close": 0.0, "brightness": 0.0}
        cases = [
            ({"style": [0.1, -0.2, 0.3, -0.4]}, sa.OK, (0.1, -0.2, 0.3, -0.4)),
            ({"style": [1, -1, 0, 1]}, sa.OK, (1.0, -1.0, 0.0, 1.0)),  # ints, closed bounds
            ({"style": [0.9, -1.0, 1.0, 1.0]}, sa.OK, (0.9, -1.0, 1.0, 1.0)),  # outside the box: not clipped
            ({}, sa.MISSING, sa.ORIGIN),
            ({"style": None}, sa.MISSING, sa.ORIGIN),
            ({"style": [0.1, 0.2, 0.3]}, sa.MALFORMED, sa.ORIGIN),
            ({"style": [0.1, 0.2, 0.3, 0.4, 0.5]}, sa.MALFORMED, sa.ORIGIN),
            ({"style": ["0.1", 0, 0, 0]}, sa.MALFORMED, sa.ORIGIN),
            ({"style": [True, 0, 0, 0]}, sa.MALFORMED, sa.ORIGIN),
            ({"style": [[0.1], 0, 0, 0]}, sa.MALFORMED, sa.ORIGIN),
            ({"style": box}, sa.MALFORMED, sa.ORIGIN),  # training takes the JSON array form only
            ({"style": "0.1,0,0,0"}, sa.MALFORMED, sa.ORIGIN),
            ({"style": 0.5}, sa.MALFORMED, sa.ORIGIN),
            ({"style": [float("nan"), 0, 0, 0]}, sa.NONFINITE, sa.ORIGIN),
            ({"style": [0, float("-inf"), 0, 0]}, sa.NONFINITE, sa.ORIGIN),
            ({"style": [1.0000001, 0, 0, 0]}, sa.OUT_OF_RANGE, sa.ORIGIN),
            ({"style": [0, 0, 0, -1.5]}, sa.OUT_OF_RANGE, sa.ORIGIN),
        ]
        for item, status, used in cases:
            with self.subTest(item=item):
                values, got, _ = sa.parse_train_style(item)
                self.assertEqual(got, status)
                self.assertEqual(values, used)

    def test_json_non_finite_literals(self):
        for text in ('{"style": [NaN, 0, 0, 0]}', '{"style": [0, Infinity, 0, 0]}', '{"style": [1e400, 0, 0, 0]}'):
            with self.subTest(text=text):
                self.assertEqual(sa.parse_train_style(json.loads(text))[1], sa.NONFINITE)

    def test_bad_lines_logged_by_index_without_text(self):
        data = [
            {"text": "secret words", "style": [0.1, 0, 0, 0]},
            {"text": "secret words"},
            {"text": "secret words", "style": [1.5, 0, 0, 0]},
        ]
        with self.assertLogs("g6.style", level="WARNING") as cm:
            values, statuses = sa.parse_train_styles(data)
        self.assertEqual(statuses, [sa.OK, sa.MISSING, sa.OUT_OF_RANGE])
        self.assertEqual(values, [(0.1, 0.0, 0.0, 0.0), sa.ORIGIN, sa.ORIGIN])
        self.assertEqual(len(cm.output), 3)  # two lines and one summary
        log = "\n".join(cm.output)
        self.assertIn("[G6][R3.P2] style missing (absent) at line index 1: unusable label", log)
        self.assertIn("[G6][R3.P2] style out_of_range", log)
        self.assertIn("at line index 2", log)
        self.assertIn("2 of 3 training lines have unusable style labels", log)
        self.assertNotIn("secret", log)
        self.assertEqual(sa.unusable_label_summary(statuses), {"missing": 1, "out_of_range": 1})

    def test_individual_log_lines_capped_then_summary(self):
        with self.assertLogs("g6.style", level="WARNING") as cm:
            sa.parse_train_styles([{} for _ in range(30)], max_logged=5)
        self.assertEqual(len(cm.output), 6)
        self.assertIn("30 of 30", cm.output[-1])

    def test_clean_corpus_logs_nothing(self):
        with self.assertNoLogs("g6.style", level="WARNING"):
            _, statuses = sa.parse_train_styles([{"style": [0, 0, 0, 0]}, {"style": [0.5, -0.5, 0.5, -0.5]}])
        self.assertEqual(sa.unusable_label_summary(statuses), {})


class AdapterTest(unittest.TestCase):
    def test_architecture(self):
        a = sa.StyleAdapter(32)
        self.assertEqual((a.fc1.in_features, a.fc1.out_features, a.fc2.in_features, a.fc2.out_features), (4, 64, 64, 32))
        self.assertIsNone(a.fc2.bias)  # pinned origin: no output bias
        self.assertTrue(torch.equal(a.fc2.weight, torch.zeros(32, 64)))
        b = sa.StyleAdapter(32, pin_origin=False)
        self.assertTrue(torch.equal(b.fc2.bias, torch.zeros(32)))
        self.assertTrue(torch.equal(b.fc2.weight, torch.zeros(32, 64)))

    def test_zero_init_output_is_exactly_zero(self):
        s = torch.randn(16, 4, generator=torch.Generator().manual_seed(0)) * 3
        for pin in (True, False):
            with self.subTest(pin_origin=pin):
                out = sa.build_style_adapter(32, seed=1, pin_origin=pin)(s)
                self.assertTrue(torch.equal(out, torch.zeros(16, 32)))

    def test_pinned_origin_stays_zero_after_updates(self):
        a = sa.build_style_adapter(32, seed=1)
        with torch.no_grad():
            for p in a.parameters():
                p.normal_()
        self.assertTrue(torch.equal(a(torch.zeros(3, 4)), torch.zeros(3, 32)))
        self.assertGreater(a(torch.tensor([[0.5, 0.0, 0.0, 0.0]])).abs().max().item(), 0.0)
        b = sa.build_style_adapter(32, seed=1, pin_origin=False)
        with torch.no_grad():
            for p in b.parameters():
                p.normal_()
        self.assertGreater(b(torch.zeros(1, 4)).abs().max().item(), 0.0)  # the literal MLP moves its origin

    def test_computes_in_fp32_inside_bf16_autocast(self):
        a = sa.build_style_adapter(32, seed=1)
        with torch.no_grad():
            a.fc2.weight.normal_()
        s = torch.tensor([[0.3, -0.2, 0.1, 0.5]])
        reference = a(s)
        with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
            out = a(s)
            probe = torch.nn.functional.linear(s, a.fc1.weight)
        self.assertEqual(probe.dtype, torch.bfloat16)  # autocast really was on
        self.assertEqual(out.dtype, torch.float32)
        self.assertTrue(torch.equal(out, reference))

    def test_build_is_seeded_and_leaves_global_rng_alone(self):
        state = torch.get_rng_state()
        a = sa.build_style_adapter(32, seed=5)
        b = sa.build_style_adapter(32, seed=5)
        c = sa.build_style_adapter(32, seed=6)
        self.assertTrue(torch.equal(torch.get_rng_state(), state))
        self.assertTrue(torch.equal(a.fc1.weight, b.fc1.weight))
        self.assertFalse(torch.equal(a.fc1.weight, c.fc1.weight))


class NormPenaltyTest(unittest.TestCase):
    spk = torch.tensor([[3.0, 4.0]])  # ||spk|| = 5, so the bound at ratio 0.5 is 2.5

    def test_zero_below_and_at_bound(self):
        for norm in (0.0, 1.0, 2.5):
            with self.subTest(norm=norm):
                style = torch.tensor([[norm, 0.0]], requires_grad=True)
                penalty, over, ratio = sa.style_norm_penalty(style, self.spk)
                self.assertEqual(penalty.item(), 0.0)
                self.assertFalse(over.item())
                penalty.backward()
                self.assertTrue(torch.equal(style.grad, torch.zeros_like(style)))  # finite at the zero vector too
                self.assertAlmostEqual(ratio.item(), norm / 5.0, places=6)

    def test_squared_excess_above_bound(self):
        style = torch.tensor([[0.0, 3.5]], requires_grad=True)  # norm 3.5, excess 1.0
        penalty, over, _ = sa.style_norm_penalty(style, self.spk)
        self.assertAlmostEqual(penalty.item(), 1.0, places=6)
        self.assertTrue(over.item())
        penalty.backward()
        self.assertTrue(torch.allclose(style.grad, torch.tensor([[0.0, 2.0]])))  # 2 * excess * x / ||x||

    def test_batch_mean_and_over_bound_mask(self):
        spk = self.spk.repeat(4, 1)
        style = torch.tensor([[0.0, 0.0], [2.0, 0.0], [0.0, 3.5], [0.0, 4.5]])  # excess 0, 0, 1, 2
        penalty, over, _ = sa.style_norm_penalty(style, spk)
        self.assertAlmostEqual(penalty.item(), (0 + 0 + 1 + 4) / 4, places=6)
        self.assertEqual(over.tolist(), [False, False, True, True])

    def test_ratio_argument(self):
        self.assertEqual(sa.style_norm_penalty(torch.tensor([[0.0, 3.5]]), self.spk, ratio=0.8)[0].item(), 0.0)

    def test_speaker_embedding_gets_no_gradient(self):
        spk = self.spk.clone().requires_grad_(True)
        style = torch.tensor([[0.0, 4.0]], requires_grad=True)
        sa.style_norm_penalty(style, spk)[0].backward()
        self.assertIsNone(spk.grad)
        self.assertIsNotNone(style.grad)


class PinsTest(unittest.TestCase):
    def test_hf_snapshot_info(self):
        rev = "fd4b254389122332181a7c3db7f27e918eec64e3"
        path = os.path.join("hub", "models--Qwen--Qwen3-TTS-12Hz-1.7B-Base", "snapshots", rev)
        self.assertEqual(sa.hf_snapshot_info(path), ("Qwen/Qwen3-TTS-12Hz-1.7B-Base", rev))
        self.assertEqual(sa.hf_snapshot_info(path + os.sep), ("Qwen/Qwen3-TTS-12Hz-1.7B-Base", rev))
        self.assertEqual(sa.hf_snapshot_info(os.path.join("x", "snapshots", "abc")), (None, "abc"))
        self.assertEqual(sa.hf_snapshot_info(os.path.join("models", "Qwen__Qwen3-TTS-12Hz-1.7B-Base@fd4b25438912")), (None, None))

    def test_tensor_and_row_sha256(self):
        t = torch.tensor([1.0, -2.0, 0.5], dtype=torch.bfloat16)
        self.assertEqual(sa.tensor_sha256(t), hashlib.sha256(t.view(torch.int16).numpy().tobytes()).hexdigest())
        self.assertNotEqual(sa.tensor_sha256(t), sa.tensor_sha256(t.float()))
        w = torch.randn(5, 3, generator=torch.Generator().manual_seed(0))
        self.assertEqual(sa.tensor_sha256(w[2]), hashlib.sha256(w[2].numpy().tobytes()).hexdigest())
        hashes = sa.row_sha256_by_dtype(t)  # a bf16-saved row: fp32 loading is its exact upcast
        self.assertEqual(hashes, {"bfloat16": sa.tensor_sha256(t), "float32": sa.tensor_sha256(t.float())})
        r = torch.tensor([0.1, 0.2, 0.3])  # an fp32-saved row: bf16 loading rounds it
        self.assertEqual(sa.row_sha256_by_dtype(r)["bfloat16"], sa.tensor_sha256(r.to(torch.bfloat16)))


class AdapterFilesTest(unittest.TestCase):
    def setUp(self):
        self.tmp = temp_dir()
        self.dir = self.tmp.name

    def tearDown(self):
        self.tmp.cleanup()

    @staticmethod
    def trained_adapter(pin=True, seed=3):
        a = sa.build_style_adapter(32, seed=seed, pin_origin=pin)
        g = torch.Generator().manual_seed(seed + 100)
        with torch.no_grad():
            for p in a.parameters():
                p.add_(torch.randn(p.shape, generator=g) * 0.1)
        return a

    def test_round_trip_and_sidecar(self):
        row = torch.randn(32, generator=torch.Generator().manual_seed(1)).to(torch.bfloat16)
        base = {"model_id": "Qwen/Qwen3-TTS-12Hz-1.7B-Base", "local_path": "site-data/work", "revision": "rev123",
                "files_sha256": {"config.json": "c" * 64, "model.safetensors": "m" * 64}}
        checkpoint = {"epoch": 2, "model_file": "model.safetensors", "model_sha256": "a" * 64}
        for pin in (True, False):
            with self.subTest(pin_origin=pin):
                out = os.path.join(self.dir, "pin%d" % pin)
                a = self.trained_adapter(pin)
                sidecar = sa.save_style_adapter(
                    a, out, base=base, checkpoint=checkpoint, speaker_row=row, code_commit="abc123", run={"epoch": 2}
                )
                b, loaded = sa.load_style_adapter(out)
                self.assertEqual(loaded, sidecar)
                self.assertEqual(read_json(os.path.join(out, sa.ADAPTER_SIDECAR)), sidecar)
                for k, v in a.state_dict().items():
                    self.assertTrue(torch.equal(v, b.state_dict()[k]), k)
                s = torch.tensor([[0.3, -0.2, 0.1, 0.5]])
                self.assertTrue(torch.equal(a(s), b(s)))
                self.assertFalse(b.training)
                self.assertEqual(sidecar["weights_sha256"], sa.sha256_file(os.path.join(out, sa.ADAPTER_WEIGHTS)))
                self.assertEqual((sidecar["in_dim"], sidecar["hidden_dim"], sidecar["out_dim"]), (4, 64, 32))
                self.assertEqual(sidecar["coords"], ["energy", "pace_relax", "breath_close", "brightness"])
                self.assertEqual(
                    sidecar["target_box"],
                    {"energy": [-1.0, 0.6], "pace_relax": [-0.6, 1.0], "breath_close": [-0.5, 0.6], "brightness": [-0.8, 0.7]},
                )
                self.assertEqual(sidecar["target_box_applied"], "inference_only")
                self.assertEqual(sidecar["base"], base)  # repo id and local path kept apart
                self.assertEqual(sidecar["checkpoint"], checkpoint)
                self.assertEqual(
                    sidecar["speaker_row"],
                    {"index": 3000, "slot": 6, "saved_dtype": "bfloat16", "sha256": sa.row_sha256_by_dtype(row)},
                )
                self.assertEqual(sidecar["g6_code_commit"], "abc123")
                self.assertEqual(sidecar["official_code"]["commit"], "022e286b")
                self.assertEqual(sidecar["pin_origin"], pin)
                self.assertEqual(sidecar["run"], {"epoch": 2})
                self.assertEqual(
                    sidecar["g6_source_sha256"]["style_adapter.py"], sa.sha256_file(str(fakes.G6_DIR / "style_adapter.py"))
                )

    def test_default_pins(self):
        sidecar = sa.save_style_adapter(self.trained_adapter(), self.dir)
        self.assertEqual(sidecar["base"]["revision"], "fd4b254389122332181a7c3db7f27e918eec64e3")
        self.assertEqual(sidecar["base"]["model_id"], "Qwen/Qwen3-TTS-12Hz-1.7B-Base")
        self.assertEqual(sidecar["g6_code_commit"], "uncommitted")

    def test_rejects_weights_that_do_not_match_the_sidecar_hash(self):
        from safetensors.torch import save_file

        sa.save_style_adapter(self.trained_adapter(seed=3), self.dir)
        other = self.trained_adapter(seed=4)
        save_file({k: v.contiguous() for k, v in other.state_dict().items()}, os.path.join(self.dir, sa.ADAPTER_WEIGHTS))
        with self.assertRaisesRegex(ValueError, "sha256"):
            sa.load_style_adapter(self.dir)

    def test_rejects_changed_order_box_or_weights_path(self):
        sa.save_style_adapter(self.trained_adapter(), self.dir)
        path = os.path.join(self.dir, sa.ADAPTER_SIDECAR)
        original = read_json(path)
        mutations = (
            (lambda d: d.update(coords=list(reversed(d["coords"]))), "coordinate order"),
            (lambda d: d["target_box"].update(energy=[-1.0, 1.0]), "target box"),
            (lambda d: d.update(weights_file="../style_adapter.safetensors"), "weights_file"),
            (lambda d: d.update(schema="something.else"), "schema"),
        )
        for mutate, pattern in mutations:
            with self.subTest(pattern=pattern):
                data = json.loads(json.dumps(original))
                mutate(data)
                write_json(path, data)
                with self.assertRaisesRegex(ValueError, pattern):
                    sa.load_style_adapter(self.dir)

    def test_verify_checkpoint(self):
        model_path = os.path.join(self.dir, "model.safetensors")
        fp32_path = os.path.join(self.dir, "model.fp32.safetensors")
        for path, payload in ((model_path, b"bf16 weights"), (fp32_path, b"fp32 weights")):
            with open(path, "wb") as f:
                f.write(payload)
        sidecar = {"checkpoint": {"model_file": "model.safetensors", "model_sha256": sa.sha256_file(model_path),
                                  "model_fp32_file": "model.fp32.safetensors", "model_fp32_sha256": sa.sha256_file(fp32_path)}}
        self.assertEqual(sa.verify_checkpoint(self.dir, sidecar), ["model.safetensors"])
        self.assertEqual(sa.verify_checkpoint(self.dir, sidecar, include_fp32=True), ["model.safetensors", "model.fp32.safetensors"])
        with open(fp32_path, "ab") as f:
            f.write(b"!")
        self.assertEqual(sa.verify_checkpoint(self.dir, sidecar), ["model.safetensors"])  # fp32 copy only on request
        with self.assertRaisesRegex(ValueError, "wrong checkpoint"):
            sa.verify_checkpoint(self.dir, sidecar, include_fp32=True)
        with open(model_path, "ab") as f:
            f.write(b"!")
        with self.assertRaisesRegex(ValueError, "wrong checkpoint"):
            sa.verify_checkpoint(self.dir, sidecar)
        with self.assertRaisesRegex(ValueError, "does not bind"):
            sa.verify_checkpoint(self.dir, {"checkpoint": {}})
        with self.assertRaisesRegex(ValueError, "does not bind"):
            sa.verify_checkpoint(self.dir, {"checkpoint": {"model_file": "../model.safetensors", "model_sha256": "x"}})


class ReceiptTest(unittest.TestCase):
    def test_counts_statistics_and_write(self):
        statuses = [sa.OK, sa.MISSING, sa.OK, sa.NONFINITE, sa.OUT_OF_RANGE, sa.MALFORMED]
        r = sa.StyleRunReceipt(statuses, norm_bound_ratio=0.5, penalty_coef=2.0, run={"x": 1})
        r.start_epoch(0)
        r.record_batch(
            torch.tensor([0, 1, 0]), torch.tensor([False, False, True]), torch.tensor([0.0, 0.1, 0.75]),
            torch.tensor(0.25), torch.tensor([[3.0, 4.0]] * 3),
        )
        r.record_batch(torch.tensor([3, 4, 2]), torch.tensor([False] * 3), torch.zeros(3), torch.tensor(0.0))
        d = r.to_dict()
        self.assertEqual((d["outcome"], d["exit_code"], d["style_entry"]), ("running", None, "adapter"))
        self.assertEqual(d["lines_total"], 6)
        self.assertEqual(d["lines_by_status"], {"ok": 2, "missing": 1, "malformed": 1, "nonfinite": 1, "out_of_range": 1})
        self.assertEqual(d["unusable_line_index"], {"missing": [1], "malformed": [5], "nonfinite": [3], "out_of_range": [4]})
        e = d["epochs"][0]
        self.assertEqual(e["samples_by_status"], d["lines_by_status"])
        self.assertEqual(e["origin_fallback_samples"], 4)
        self.assertEqual((e["norm_over_bound_samples"], e["norm_samples"]), (1, 6))
        self.assertAlmostEqual(e["norm_over_bound_frac"], 1 / 6)
        self.assertAlmostEqual(e["penalty_mean"], 0.125)
        self.assertEqual(e["norm_ratio_max"], 0.75)
        self.assertEqual(d["speaker_embedding_norm"], 5.0)
        self.assertEqual((d["norm_bound_ratio"], d["style_penalty_coef"], d["run"]), (0.5, 2.0, {"x": 1}))
        self.assertIn("over norm bound 1/6", r.progress_line())
        with temp_dir() as tmp:
            path = os.path.join(tmp, "sub", "receipt.json")  # the directory is created on write
            r.write(path)
            self.assertEqual(read_json(path), json.loads(json.dumps(d)))
            r.complete(path)
            self.assertEqual((read_json(path)["outcome"], read_json(path)["exit_code"]), ("completed", 0))

    def test_abort_writes_outcome_and_exits_non_zero(self):
        r = sa.StyleRunReceipt([sa.OK], style_entry="disabled")
        r.start_epoch(0)
        r.record_batch(torch.tensor([0]), speaker_embedding=torch.tensor([[1.0, 0.0]]))  # no adapter statistics
        self.assertIn("style entry disabled", r.progress_line())
        with temp_dir() as tmp:
            path = os.path.join(tmp, "receipt.json")
            with self.assertLogs("g6.style", level="ERROR"):
                with self.assertRaises(SystemExit) as cm:
                    r.abort(path, "nonfinite_loss", sa.EXIT_NONFINITE_LOSS, "boom", step=3, loss=float("nan"))
            self.assertEqual(cm.exception.code, 4)
            d = read_json(path)
            self.assertEqual((d["outcome"], d["exit_code"], d["message"]), ("nonfinite_loss", 4, "boom"))
            self.assertEqual(d["failure"], {"step": 3, "loss": "nan"})  # strict JSON: no NaN literal
            self.assertEqual(d["epochs"][0]["norm_samples"], 0)


class InferenceTest(unittest.TestCase):
    def setUp(self):
        self.model = fakes.build_tiny_model()
        self.adapter = sa.build_style_adapter(fakes.D_MODEL, seed=2)
        with torch.no_grad():
            self.adapter.fc2.weight.normal_(std=0.05, generator=torch.Generator().manual_seed(9))
        self.weight = self.model.talker.model.codec_embedding.weight
        self.row = self.weight.detach()[3000].clone()
        self.sidecar = row_sidecar(self.row)

    def offset(self, s):
        return self.adapter(torch.tensor([s], dtype=torch.float32))[0].detach()

    def test_row_plus_style_of_clipped_s(self):
        out, info = si.styled_speaker_row(self.row, self.adapter, [0.9, -0.9, 0.9, 0.9], return_info=True)
        self.assertTrue(torch.equal(out, self.row + self.offset([0.6, -0.6, 0.6, 0.7])))
        self.assertEqual((info["clipped"], info["used"]), (True, [0.6, -0.6, 0.6, 0.7]))
        inside = [0.1, 0.2, -0.1, 0.0]
        out, info = si.styled_speaker_row(self.row, self.adapter, inside, return_info=True)
        self.assertTrue(torch.equal(out, self.row + self.offset(inside)))
        self.assertFalse(info["clipped"])

    def test_origin_is_row3000_itself(self):
        self.assertTrue(torch.equal(si.styled_speaker_row(self.row, self.adapter, [0, 0, 0, 0]), self.row))

    def test_missing_or_malformed_style_uses_origin_and_logs(self):
        for bad in (None, [0.1, 0.2], {"energy": 0.1}, [float("nan"), 0, 0, 0], "loud", torch.zeros(2, 4)):
            with self.subTest(bad=bad):
                with self.assertLogs("g6.style", level="WARNING") as cm:
                    out, info = si.styled_speaker_row(self.row, self.adapter, bad, return_info=True)
                self.assertTrue(torch.equal(out, self.row))
                self.assertEqual(info["used"], [0.0, 0.0, 0.0, 0.0])
                self.assertIn("[G6][R3.P2]", cm.output[0])

    def test_accepts_dict_tensor_and_array(self):
        reference = si.styled_speaker_row(self.row, self.adapter, [0.2, 0.1, 0.0, -0.1])
        forms = (
            {"energy": 0.2, "pace_relax": 0.1, "breath_close": 0.0, "brightness": -0.1},
            torch.tensor([0.2, 0.1, 0.0, -0.1]),
            np.array([0.2, 0.1, 0.0, -0.1]),
        )
        for form in forms:
            with self.subTest(form=type(form).__name__):
                self.assertTrue(torch.equal(si.styled_speaker_row(self.row, self.adapter, form), reference))

    def test_bf16_row(self):
        row = self.row.to(torch.bfloat16)
        out = si.styled_speaker_row(row, self.adapter, [0.3, 0.0, 0.0, 0.0])
        self.assertEqual(out.dtype, torch.bfloat16)
        self.assertTrue(torch.equal(out, (row.float() + self.offset([0.3, 0.0, 0.0, 0.0])).to(torch.bfloat16)))

    def test_over_norm_bound_is_flagged(self):
        big = sa.build_style_adapter(fakes.D_MODEL, seed=2)
        with torch.no_grad():
            big.fc2.weight.fill_(10.0)
        with self.assertLogs("g6.style", level="WARNING"):
            _, info = si.styled_speaker_row(self.row, big, [0.5, 0.0, 0.0, 0.0], return_info=True)
        self.assertTrue(info["over_norm_bound"])
        _, info = si.styled_speaker_row(self.row, self.adapter, [0.5, 0.0, 0.0, 0.0], return_info=True)
        self.assertFalse(info["over_norm_bound"])

    def test_swap_for_one_utterance_then_restore(self):
        before = self.weight.detach().clone()
        s = [-0.8, 0.6, 0.6, -0.3]
        expected = si.styled_speaker_row(self.row, self.adapter, s)
        seen = {}

        def fake_generate(text, speaker):
            # qwen_tts looks the custom speaker up at generation time: talker.get_input_embeddings()(spk_id)
            seen["row"] = self.model.talker.get_input_embeddings()(torch.tensor(3000)).detach().clone()
            return ["wav:" + text], 24000

        wrapper = SimpleNamespace(model=self.model)  # like Qwen3TTSModel: .model.talker...
        result = si.generate_with_style(
            wrapper, self.adapter, s, fake_generate, "hello", speaker="speaker_test", sidecar=self.sidecar
        )
        self.assertEqual(result, (["wav:hello"], 24000))
        self.assertTrue(torch.equal(seen["row"], expected))
        self.assertFalse(torch.equal(expected, self.row))
        self.assertTrue(torch.equal(self.weight.detach(), before))  # every row restored bit for bit

    def test_restore_on_error(self):
        before = self.weight.detach().clone()
        with self.assertRaises(RuntimeError):
            with si.speaker_row_swapped(self.model, self.adapter, [0.4, -0.5, -0.3, 0.6], sidecar=self.sidecar):
                self.assertFalse(torch.equal(self.weight.detach()[3000], before[3000]))
                raise RuntimeError("generation failed")
        self.assertTrue(torch.equal(self.weight.detach(), before))

    def test_sidecar_is_required(self):
        before = self.weight.detach().clone()
        with self.assertRaisesRegex(ValueError, "sidecar"):
            with si.speaker_row_swapped(self.model, self.adapter, [0.1, 0.0, 0.0, 0.0], sidecar=None):
                pass
        with self.assertRaisesRegex(ValueError, "sidecar"):
            si.generate_with_style(self.model, self.adapter, [0.1, 0.0, 0.0, 0.0], lambda: "wav", sidecar=None)
        with self.assertRaises(TypeError):  # keyword-only and without a default
            si.generate_with_style(self.model, self.adapter, [0.1, 0.0, 0.0, 0.0], lambda: "wav")
        self.assertTrue(torch.equal(self.weight.detach(), before))

    def test_row_check_uses_the_loaded_dtype(self):
        saved = self.row.to(torch.bfloat16)  # the checkpoint saved row 3000 in bf16
        sidecar = row_sidecar(saved)
        for dtype in (torch.bfloat16, torch.float32):  # loaded as bf16, or upcast exactly to fp32
            with self.subTest(dtype=dtype):
                model = fakes.build_tiny_model().to(dtype)
                with torch.no_grad():
                    model.talker.model.codec_embedding.weight[3000] = saved.to(dtype)
                with si.speaker_row_swapped(model, self.adapter, [0.1, 0.0, 0.0, 0.0], sidecar=sidecar) as info:
                    self.assertEqual(info["status"], "ok")
        model = fakes.build_tiny_model().to(torch.float16)  # no hash recorded for float16
        with torch.no_grad():
            model.talker.model.codec_embedding.weight[3000] = saved.to(torch.float16)
        with self.assertRaisesRegex(ValueError, "no row-3000 sha256 for the loaded dtype float16"):
            with si.speaker_row_swapped(model, self.adapter, [0.1, 0.0, 0.0, 0.0], sidecar=sidecar):
                pass
        before = self.weight.detach().clone()  # a different row (wrong checkpoint) is refused untouched
        with self.assertRaisesRegex(ValueError, "does not match"):
            with si.speaker_row_swapped(self.model, self.adapter, [0.1, 0.0, 0.0, 0.0], sidecar=sidecar):
                pass
        self.assertTrue(torch.equal(self.weight.detach(), before))

    def test_warns_once_when_the_adapter_was_not_trained_with_the_inference_alignment(self):
        si._ALIGNMENT_WARNED.clear()
        for alignment in ("official", None):
            with self.subTest(alignment=alignment):
                sidecar = dict(row_sidecar(self.row, alignment=alignment), weights_sha256="w-%s" % alignment)
                with self.assertLogs("g6.style", level="WARNING") as cm:
                    with si.speaker_row_swapped(self.model, self.adapter, [0.1, 0.0, 0.0, 0.0], sidecar=sidecar):
                        pass
                self.assertEqual(len(cm.output), 1)
                self.assertIn("trained with alignment %r, not 'inference'" % alignment, cm.output[0])
                with self.assertNoLogs("g6.style", level="WARNING"):  # once per adapter
                    with si.speaker_row_swapped(self.model, self.adapter, [0.1, 0.0, 0.0, 0.0], sidecar=sidecar):
                        pass
        with self.assertNoLogs("g6.style", level="WARNING"):
            with si.speaker_row_swapped(self.model, self.adapter, [0.1, 0.0, 0.0, 0.0], sidecar=self.sidecar):
                pass

    def test_lazy_generate_results_are_refused(self):
        before = self.weight.detach().clone()

        def generator_fn():
            yield "wav"

        async def coroutine_fn():
            return "wav"

        lazy = (generator_fn, lambda: iter(["wav"]), lambda: map(str, [1]), coroutine_fn)
        for fn in lazy:
            with self.subTest(fn=fn):
                with self.assertRaisesRegex(TypeError, "lazy"):
                    si.generate_with_style(self.model, self.adapter, [0.3, 0.0, 0.0, 0.0], fn, sidecar=self.sidecar)
                self.assertTrue(torch.equal(self.weight.detach(), before))
        finished = si.generate_with_style(
            self.model, self.adapter, [0.3, 0.0, 0.0, 0.0], lambda: (["wav"], 24000), sidecar=self.sidecar
        )
        self.assertEqual(finished, (["wav"], 24000))


if __name__ == "__main__":
    unittest.main()
