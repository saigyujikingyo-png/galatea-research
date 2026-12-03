# coding=utf-8
"""CPU tests for the G7-EMO emotion channel (DRAFT): emotion_adapter.py, emotion_infer.py and the opt-in
--emotion_adapter paths of dataset.py and sft_12hz.py, on the tiny stand-in model (tests/fakes.py).  No model download,
no network; training runs use the 12-line synthetic corpus = 4 micro-batches of 3 = one optimizer step per epoch."""
import contextlib
import copy
import io
import json
import os
import shutil
import statistics
import subprocess
import sys
import tempfile
import unicodedata
import unittest
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fakes  # noqa: E402  (also puts the G6 folder on sys.path)

import torch  # noqa: E402
from safetensors.torch import load_file, save_file  # noqa: E402

import emotion_adapter as ea  # noqa: E402
import emotion_infer as ei  # noqa: E402
import style_adapter as sa  # noqa: E402
import style_infer as si  # noqa: E402

TMP_ROOT = fakes.G6_DIR / "tests" / "_tmp"
G6_BASELINE = "3531dd3d76273c35f520704a0ce0b01602589df2"  # the G6 student files before the emotion channel
ABSENT = fakes.ABSENT
D = fakes.D_MODEL
G6_DS = G6_SFT = None


def setUpModule():
    global G6_DS, G6_SFT
    G6_DS, G6_SFT = fakes.load_g6()


# --------------------------------------------------------------------------- helpers


def temp_dir():
    TMP_ROOT.mkdir(exist_ok=True)
    return tempfile.TemporaryDirectory(dir=str(TMP_ROOT), ignore_cleanup_errors=True)


def read_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def write_json(path, data):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f)


def read_bytes(path):
    with open(path, "rb") as f:
        return f.read()


def bits(t):
    """The raw bits of a float32 tensor, so that -0.0 and +0.0 differ."""
    return t.detach().contiguous().view(torch.int32)


# (emotion field, events, raw text) for the 12 lines of fakes.CLEAN_CASES: the three none forms, cells of every
# category, each event type, and a content bracket that training escapes.
EMO_SPECS = [
    (ABSENT, [], None),
    ({"category": "joy", "level": 1}, [{"type": "laugh", "level": 1, "at": 4}], None),
    ({"category": "sad", "level": 2}, [{"type": "sob", "at": 2}], None),
    (None, [], None),
    ({"category": "anger", "level": 3}, [{"type": "shout", "at": 0}], None),
    ({"category": "none"}, [{"type": "laugh", "level": 2, "at": 0}], None),
    ({"category": "fear", "level": 2}, [{"type": "gasp", "at": 0}], None),
    ({"category": "surprise", "level": 1}, [], "line 7 [x] hello"),
    ({"category": "joy", "level": 1}, [], None),
    ({"category": "sad", "level": 3}, [{"type": "sob", "at": 1}, {"type": "sob", "at": 5}], None),
    (ABSENT, [], None),
    ({"category": "joy", "level": 3}, [{"type": "shout", "at": 0}, {"type": "laugh", "level": 3, "at": 6}], None),
]
NONE_SPECS = [(ABSENT, [], None), (None, [], None), ({"category": "none"}, [], None)] * 4


def spec_code(emotion):
    return ea.NONE_CODE if emotion is ABSENT or emotion is None else ea.coerce_emotion(emotion)[0]


def make_emotion_lines(specs=EMO_SPECS, cases=fakes.CLEAN_CASES):
    lines = fakes.make_lines(cases)
    for line, (emotion, events, raw) in zip(lines, specs):
        if raw is not None:
            line["text"] = raw
        elif events:
            line["text"] = ea.insert_event_markers(line["text"], events, None if emotion is ABSENT else emotion)
        if emotion is not ABSENT:
            line["emotion"] = emotion
    return lines


class Workspace:
    """A temporary root with a fake base model; corpora and run outputs go inside it."""

    def __init__(self):
        self.tmp = temp_dir()
        self.root = self.tmp.name
        self.model_dir = fakes.make_model_dir(self.root)

    def corpus(self, name, lines):
        return fakes.write_jsonl(os.path.join(self.root, name + ".jsonl"), lines)

    def out(self, name):
        return os.path.join(self.root, name)

    def argv(self, out, jsonl, *extra, epochs=1, init=None):
        return [
            "--init_model_path", init or self.model_dir,
            "--output_model_path", self.out(out),
            "--train_jsonl", jsonl,
            "--batch_size", "3",
            "--lr", "1e-3",
            "--num_epochs", str(epochs),
            "--speaker_name", "speaker_test",
            *extra,
        ]

    def checkpoint(self, out, epoch=0):
        return os.path.join(self.root, out, "checkpoint-epoch-%d" % epoch)

    def receipt(self, out):
        return read_json(os.path.join(self.root, out, "g6_run_receipt.json"))


def workspace(test):
    ws = Workspace()
    test.addCleanup(ws.tmp.cleanup)
    return ws


def assert_same_tensors(test, a, b, keys=None):
    if keys is None:
        test.assertEqual(a.keys(), b.keys())
        keys = a.keys()
    for key in keys:
        test.assertTrue(torch.equal(a[key], b[key]), key)


def assert_same_grads(test, a, b):
    test.assertEqual(len(a), len(b))
    with_grad = 0
    for x, y in zip(a, b):
        test.assertEqual(x is None, y is None)
        if x is not None:
            with_grad += 1
            test.assertTrue(torch.equal(x, y))
    return with_grad


def assert_runs_identical(test, old, new):
    """Same losses, gradients at every update, parameters after every update and printed lines."""
    (_, old_acc), (_, new_acc) = old, new
    test.assertEqual(len(old_acc.backward_losses), len(new_acc.backward_losses))
    for a, b in zip(old_acc.backward_losses, new_acc.backward_losses):
        test.assertTrue(torch.equal(a, b), (a.item(), b.item()))
    test.assertEqual(len(old_acc.clip_calls), len(new_acc.clip_calls))
    for a, b in zip(old_acc.clip_calls, new_acc.clip_calls):
        assert_same_grads(test, a, b)
    test.assertEqual(len(old_acc.snapshots), len(new_acc.snapshots))
    for a, b in zip(old_acc.snapshots, new_acc.snapshots):
        assert_same_tensors(test, a, b)
    test.assertEqual(old_acc.printed, new_acc.printed)


def output_files(root):
    return sorted(os.path.relpath(os.path.join(d, f), root) for d, _, files in os.walk(root) for f in files)


def assert_source_hashes_differ_in_g7_files_only(test, old, new):
    test.assertEqual((set(old), set(new)), (set(sa.G6_SOURCES), set(sa.G6_SOURCES)))
    test.assertEqual({name for name in old if old[name] != new[name]}, {"dataset.py", "sft_12hz.py"})


def assert_outputs_identical(test, old_dir, new_dir):
    """Every file of both runs byte for byte, except that the receipt and the style sidecar are compared as JSON with
    their source hashes (which identify the code) and the receipt's output path set aside."""
    test.assertEqual(output_files(old_dir), output_files(new_dir))
    for rel in output_files(old_dir):
        a, b = os.path.join(old_dir, rel), os.path.join(new_dir, rel)
        name = os.path.basename(rel)
        if name == "g6_run_receipt.json":
            ra, rb = read_json(a), read_json(b)
            assert_source_hashes_differ_in_g7_files_only(test, ra["run"].pop("g6_source_sha256"), rb["run"].pop("g6_source_sha256"))
            for receipt, root in ((ra, old_dir), (rb, new_dir)):
                test.assertEqual(receipt["run"]["args"].pop("output_model_path"), root)
            test.assertEqual(ra, rb)
        elif name == sa.ADAPTER_SIDECAR:
            sa_old, sa_new = read_json(a), read_json(b)
            assert_source_hashes_differ_in_g7_files_only(test, sa_old.pop("g6_source_sha256"), sa_new.pop("g6_source_sha256"))
            test.assertEqual(sa_old, sa_new)
        else:
            test.assertEqual(read_bytes(a), read_bytes(b), rel)


def load_g6_baseline(directory):
    """dataset.py, sft_12hz.py, style_adapter.py and style_infer.py at G6_BASELINE (from git), loaded as modules of
    their own; raises OSError or CalledProcessError when git or the commit is not available."""
    git = ["git", "-C", str(fakes.G6_DIR)]
    prefix = subprocess.run(git + ["rev-parse", "--show-prefix"], capture_output=True, check=True).stdout.decode("utf-8").strip()
    os.makedirs(directory)
    for name in sa.G6_SOURCES:
        blob = subprocess.run(git + ["show", "%s:%s%s" % (G6_BASELINE, prefix, name)], capture_output=True, check=True).stdout
        with open(os.path.join(directory, name), "wb") as f:
            f.write(blob)
    fakes.install_fake_modules()
    old_sa = fakes.load_module("g6_baseline_style_adapter", os.path.join(directory, "style_adapter.py"))
    old_ds = fakes.load_module("g6_baseline_dataset", os.path.join(directory, "dataset.py"), {"style_adapter": old_sa})
    return fakes.load_module(
        "g6_baseline_sft_12hz", os.path.join(directory, "sft_12hz.py"), {"dataset": old_ds, "style_adapter": old_sa}
    )


@contextlib.contextmanager
def checkpoint_loader(keep_speaker_encoder=False):
    """FakeQwen3TTSModel.from_pretrained that, like qwen_tts, loads a fine-tuned (custom_voice) checkpoint's weights
    and builds no speaker encoder for it; keep_speaker_encoder keeps the tiny one (for a reference run)."""
    load = fakes.FakeQwen3TTSModel.from_pretrained

    def loading(path, **kwargs):
        tts = load(path, **kwargs)
        if read_json(os.path.join(path, "config.json")).get("tts_model_type") == "custom_voice":
            state = load_file(os.path.join(path, "model.safetensors"))
            missing, unexpected = tts.model.load_state_dict(state, strict=False)
            assert not unexpected and missing and all(k.startswith("speaker_encoder.") for k in missing)
            if not keep_speaker_encoder:
                tts.model.speaker_encoder = None
        return tts

    with mock.patch.object(fakes.FakeQwen3TTSModel, "from_pretrained", loading):
        yield


def corpus_summary(counts):
    lines = {key: 0 for key in ea.COUNT_KEYS}
    lines.update(counts)
    return {
        "lines_by_cell": lines,
        "carrier": {key: ([0.1, -0.1, 0.0, 0.05] if lines[key] else None) for key in ea.CELL_KEYS},
        "events": {key: 0 for key in ea.EVENT_KEYS},
        "lines_with_events": 0,
        "escaped_bracket_line_index": [],
    }


def style_sidecar_for(row, model_sha="a" * 64):
    """The parts of a style sidecar the emotion code reads, for a checkpoint with this row 3000."""
    return {
        "schema": sa.SIDECAR_SCHEMA,
        "weights_file": sa.ADAPTER_WEIGHTS,
        "weights_sha256": "b" * 64,
        "checkpoint": {"epoch": 0, "dir": "checkpoint-epoch-0", "model_file": "model.safetensors", "model_sha256": model_sha,
                       "model_fp32_file": None, "model_fp32_sha256": None},
        "speaker_row": {"index": 3000, "slot": 6, "saved_dtype": str(row.dtype).replace("torch.", ""),
                        "sha256": sa.row_sha256_by_dtype(row)},
        "norm_bound_ratio": 0.5,
        "alignment": "inference",
    }


# --------------------------------------------------------------------------- codes, adapter, penalty


class ConstantsTest(unittest.TestCase):
    def test_design_values(self):
        self.assertEqual(ea.CATEGORIES, ("joy", "sad", "anger", "fear", "surprise"))
        self.assertEqual(ea.LEVELS, (1, 2, 3))
        self.assertEqual((ea.N_CODES, ea.NONE_CODE), (15, -1))
        self.assertEqual((ea.RHO_NONE, ea.RHO_BY_LEVEL), (0.5, {1: 0.5, 2: 0.6, 3: 0.7}))
        self.assertEqual((ea.WHITELIST_MIN_LINES, ea.CARRIER_CLAMP, ea.CARRIER_BREATH_CLOSE_MAX), (40, 0.2, 0.0))
        self.assertEqual(ea.SOURCES, ("EXPLICIT_USER_REQUEST", "PERFORMANCE", "SELF_AFFECT"))
        self.assertEqual(
            ea.EVENT_MARKERS,
            {"laugh:1": "[轻笑]", "laugh:2": "[笑]", "laugh:3": "[大笑]", "sob": "[抽泣]", "gasp": "[倒吸气]", "shout": "[喊]"},
        )
        self.assertEqual(ea.MAX_EVENTS_PER_LINE, 2)
        self.assertEqual(ea.EMOTION_SIDECAR_SCHEMA, "galatea.voice.emotion_adapter.v3")
        self.assertEqual((ea.EXIT_UNUSABLE_EMOTION_LABELS, ea.EXIT_INIT_STYLE_ADAPTER), (8, 9))

    def test_code_layout(self):
        for ci, category in enumerate(ea.CATEGORIES):
            for level in ea.LEVELS:
                code = ea.emotion_code(category, level)
                self.assertEqual(code, ci * 3 + level - 1)
                self.assertEqual(ea.code_cell(code), (category, level))
                self.assertEqual(ea.key_code(ea.code_key(code)), code)
        self.assertEqual((ea.code_cell(-1), ea.code_key(-1), ea.key_code("none")), (("none", 0), "none", -1))
        self.assertEqual(ea.CELL_KEYS[:3] + ea.CELL_KEYS[-1:], ("joy:1", "joy:2", "joy:3", "surprise:3"))
        for bad in (15, -2, True, 1.0):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    ea.code_cell(bad)
        for category, level in (("calm", 1), ("joy", 4), ("joy", 0), ("joy", True)):
            with self.assertRaises(ValueError):
                ea.emotion_code(category, level)

    def test_event_pairings_follow_emotion_plan_1_2(self):
        def allowed(key, category, level):
            return level in ea.EVENT_PAIRS[key].get(category, ())

        for laugh in ("laugh:1", "laugh:2", "laugh:3"):
            self.assertTrue(allowed(laugh, "none", 0))
            self.assertTrue(all(allowed(laugh, "joy", level) for level in (1, 2, 3)))
            for category in ("sad", "anger", "fear"):
                self.assertFalse(any(allowed(laugh, category, level) for level in (1, 2, 3)))
        self.assertTrue(allowed("laugh:2", "surprise", 3))
        self.assertFalse(allowed("laugh:3", "surprise", 3))  # surprise carries laugh 1-2 only
        self.assertEqual(ea.EVENT_PAIRS["sob"], {"sad": (2, 3)})
        self.assertEqual(ea.EVENT_PAIRS["gasp"], {"fear": (2, 3), "surprise": (2, 3)})
        self.assertEqual(ea.EVENT_PAIRS["shout"], {"joy": (3,), "anger": (3,), "fear": (3,), "surprise": (3,)})


class EmotionAdapterTest(unittest.TestCase):
    def test_zero_table_without_any_rng_draw(self):
        state = torch.get_rng_state()
        adapters = (ea.EmotionAdapter(D), ea.build_emotion_adapter(D))
        self.assertTrue(torch.equal(torch.get_rng_state(), state))
        for adapter in adapters:
            self.assertEqual([name for name, _ in adapter.named_parameters()], ["weight"])
            self.assertEqual(adapter.weight.dtype, torch.float32)
            self.assertTrue(torch.equal(adapter.weight, torch.zeros(15, D)))
            self.assertTrue(torch.equal(adapter(torch.tensor([-1, 0, 7, 14])), torch.zeros(4, D)))

    def test_none_is_an_exact_zero_whatever_the_table_holds(self):
        adapter = ea.EmotionAdapter(8)
        with torch.no_grad():
            adapter.weight.normal_(generator=torch.Generator().manual_seed(0))
            adapter.weight[0] = float("nan")  # none looks up no row: not even the clamped index reaches its output
        out = adapter(torch.tensor([-1, 3, -1, 14]))
        self.assertTrue(torch.equal(bits(out[[0, 2]]), torch.zeros(2, 8, dtype=torch.int32)))  # +0.0: no NaN, no -0.0
        self.assertTrue(torch.equal(out[1], adapter.weight[3]))
        self.assertTrue(torch.equal(out[3], adapter.weight[14]))

    def test_codes_outside_the_layout_raise(self):
        adapter = ea.EmotionAdapter(8)
        for codes in ([-2], [15], [0, 99]):
            with self.subTest(codes=codes):
                with self.assertRaises(ValueError):
                    adapter(torch.tensor(codes))

    def test_computes_in_fp32_inside_bf16_autocast(self):
        adapter = ea.EmotionAdapter(8)
        with torch.no_grad():
            adapter.weight.normal_(generator=torch.Generator().manual_seed(1))
        codes = torch.tensor([2, -1])
        reference = adapter(codes)
        with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
            out = adapter(codes)
            probe = torch.nn.functional.linear(torch.ones(1, 8), adapter.weight)
        self.assertEqual(probe.dtype, torch.bfloat16)  # autocast really was on
        self.assertEqual(out.dtype, torch.float32)
        self.assertTrue(torch.equal(out, reference))

    def test_gradient_reaches_only_the_rows_of_emotion_codes(self):
        adapter = ea.EmotionAdapter(8)
        codes = torch.tensor([-1, 2, -1, 2, 14])
        upstream = torch.randn(5, 8, generator=torch.Generator().manual_seed(2))
        (adapter(codes) * upstream).sum().backward()
        grad = adapter.weight.grad
        self.assertTrue(torch.equal(grad[2], upstream[1] + upstream[3]))
        self.assertTrue(torch.equal(grad[14], upstream[4]))
        rest = torch.ones(15, dtype=torch.bool)
        rest[[2, 14]] = False
        self.assertTrue(torch.equal(grad[rest], torch.zeros(13, 8)))  # row 0 too: none rows send nothing

    def test_add_emotion_offset_leaves_none_rows_bit_for_bit(self):
        slot = torch.randn(4, 8, generator=torch.Generator().manual_seed(3))
        slot[0, :3] = -0.0  # a signed zero survives on a none row
        emo = torch.randn(4, 8, generator=torch.Generator().manual_seed(4))  # even a non-zero offset is not added there
        codes = torch.tensor([-1, 5, -1, 0])
        out = ea.add_emotion_offset(slot, emo, codes)
        self.assertTrue(torch.equal(bits(out[[0, 2]]), bits(slot[[0, 2]])))
        self.assertTrue(torch.equal(out[[1, 3]], slot[[1, 3]] + emo[[1, 3]]))


class EmotionNormPenaltyTest(unittest.TestCase):
    spk = torch.tensor([[3.0, 4.0]])  # ||spk|| = 5: bounds 2.5 / 3.0 / 3.5 at levels 1 / 2 / 3

    def test_level_bounds(self):
        for level, bound in ((1, 2.5), (2, 3.0), (3, 3.5)):
            with self.subTest(level=level):
                codes = torch.tensor([ea.emotion_code("anger", level)])
                style = torch.tensor([[1.0, 0.0]])
                penalty, over, ratio = ea.emotion_norm_penalty(style, torch.tensor([[bound - 1.01, 0.0]]), self.spk, codes)
                self.assertEqual(penalty.item(), 0.0)
                self.assertFalse(over.item())
                self.assertAlmostEqual(ratio.item(), (bound - 0.01) / 5, places=6)
                penalty, over, _ = ea.emotion_norm_penalty(style, torch.tensor([[bound, 0.0]]), self.spk, codes)  # excess 1
                self.assertAlmostEqual(penalty.item(), 1.0, places=4)
                self.assertTrue(over.item())

    def test_none_rows_are_left_to_the_style_penalty(self):
        codes = torch.tensor([-1, ea.emotion_code("joy", 1)])
        style = torch.tensor([[100.0, 0.0], [1.0, 0.0]])
        spk = self.spk.repeat(2, 1)
        penalty, over, ratio = ea.emotion_norm_penalty(style, torch.zeros(2, 2), spk, codes)
        self.assertEqual(penalty.item(), 0.0)
        self.assertEqual(over.tolist(), [False, False])
        self.assertAlmostEqual(ratio[0].item(), 20.0, places=5)  # still reported
        self.assertTrue(sa.style_norm_penalty(style, spk)[1][0].item())  # the style penalty is what bounds it

    def test_batch_mean_and_gradients(self):
        codes = torch.tensor([ea.emotion_code("fear", 1), ea.emotion_code("fear", 3), -1, ea.emotion_code("fear", 2)])
        style = torch.tensor([[0.0, 1.0], [0.0, 0.0], [9.0, 0.0], [0.0, 2.0]], requires_grad=True)
        emo = torch.tensor([[0.0, 2.5], [0.0, 5.5], [9.0, 0.0], [0.0, 0.5]], requires_grad=True)  # excess 1, 2, -, 0
        spk = self.spk.repeat(4, 1).requires_grad_(True)
        penalty, over, _ = ea.emotion_norm_penalty(style, emo, spk, codes)
        self.assertAlmostEqual(penalty.item(), (1 + 4) / 4, places=4)
        self.assertEqual(over.tolist(), [True, True, False, False])
        penalty.backward()
        self.assertIsNone(spk.grad)  # only the adapters receive its gradient
        self.assertTrue(torch.equal(style.grad[2], torch.zeros(2)))  # the none row: nothing
        self.assertTrue(torch.equal(emo.grad[2], torch.zeros(2)))
        self.assertTrue(torch.equal(emo.grad[3], torch.zeros(2)))  # under its bound
        self.assertGreater(style.grad[0].abs().sum().item(), 0.0)
        self.assertTrue(torch.equal(style.grad[:2], emo.grad[:2]))  # both adapters, through ||style + emo||


# --------------------------------------------------------------------------- labels and markers


class TrainLabelTest(unittest.TestCase):
    def test_statuses(self):
        cases = [
            ({}, -1, ea.OK),
            ({"emotion": None}, -1, ea.OK),
            ({"emotion": {"category": "none"}}, -1, ea.OK),
            ({"emotion": {"category": "joy", "level": 2}}, 1, ea.OK),
            ({"emotion": {"category": "surprise", "level": 3}}, 14, ea.OK),
            ({"emotion": {"category": "calm", "level": 1}}, -1, ea.UNKNOWN_CATEGORY),
            ({"emotion": {"category": "Joy", "level": 1}}, -1, ea.UNKNOWN_CATEGORY),
            ({"emotion": {"category": "joy", "level": 0}}, -1, ea.OUT_OF_RANGE),
            ({"emotion": {"category": "joy", "level": 4}}, -1, ea.OUT_OF_RANGE),
            ({"emotion": {"category": "joy", "level": 2.0}}, -1, ea.MALFORMED),
            ({"emotion": {"category": "joy", "level": "2"}}, -1, ea.MALFORMED),
            ({"emotion": {"category": "joy", "level": True}}, -1, ea.MALFORMED),
            ({"emotion": {"category": "joy"}}, -1, ea.MALFORMED),
            ({"emotion": {"category": "joy", "level": 2, "source": "PERFORMANCE"}}, -1, ea.MALFORMED),
            ({"emotion": {"level": 2}}, -1, ea.MALFORMED),
            ({"emotion": {"category": 3, "level": 2}}, -1, ea.MALFORMED),
            ({"emotion": "joy"}, -1, ea.MALFORMED),
            ({"emotion": ["joy", 2]}, -1, ea.MALFORMED),
            ({"emotion": {"category": "none", "level": 1}}, -1, ea.LEVEL_FOR_NONE),
            ({"emotion": {"category": "none", "level": None}}, -1, ea.LEVEL_FOR_NONE),
            ("not a line", -1, ea.MALFORMED),
        ]
        for item, code, status in cases:
            with self.subTest(item=item):
                self.assertEqual(ea.parse_train_emotion(item)[:2], (code, status))

    def test_event_markers_must_pair_with_the_label(self):
        fear1, sad2 = ea.emotion_code("fear", 1), ea.emotion_code("sad", 2)
        cases = [
            ({"text": "[抽泣]oh no", "emotion": {"category": "sad", "level": 2}}, sad2, ea.OK, ""),
            ({"text": "[抽泣]oh no", "emotion": {"category": "sad", "level": 1}}, -1, ea.BAD_EVENTS, "pairing_sob_with_sad_1"),
            ({"text": "[笑]ok"}, -1, ea.OK, ""),  # laugh with none
            ({"text": "ok[喊]"}, -1, ea.BAD_EVENTS, "shout_not_at_line_start"),
            ({"text": "[笑]a[笑]b[笑]", "emotion": {"category": "joy", "level": 1}}, -1, ea.BAD_EVENTS, "too_many_events"),
            ({"text": "[倒吸气]a[倒吸气]", "emotion": {"category": "fear", "level": 2}}, -1, ea.BAD_EVENTS, "too_many_gasp"),
            ({"text": "[大笑]wow", "emotion": {"category": "surprise", "level": 2}}, -1, ea.BAD_EVENTS,
             "pairing_laugh_3_with_surprise_2"),
            ({"text": "a [x] b", "emotion": {"category": "fear", "level": 1}}, fear1, ea.OK, ""),  # escaped, not a marker
        ]
        for item, code, status, detail in cases:
            with self.subTest(text=item["text"]):
                self.assertEqual(ea.parse_train_emotion(item), (code, status, detail))

    def test_unusable_lines_logged_by_index_without_text(self):
        data = [
            {"text": "secret words", "emotion": {"category": "joy", "level": 1}},
            {"text": "secret words", "emotion": {"category": "rage", "level": 1}},
            {"text": "secret [抽泣] words", "emotion": {"category": "joy", "level": 1}},
        ]
        with self.assertLogs("g6.style", level="WARNING") as cm:
            codes, statuses = ea.parse_train_emotions(data)
        self.assertEqual((codes, statuses), ([0, -1, -1], [ea.OK, ea.UNKNOWN_CATEGORY, ea.BAD_EVENTS]))
        self.assertEqual(len(cm.output), 3)  # two lines and one summary
        log = "\n".join(cm.output)
        self.assertIn("[G7-EMO][R3.P2] emotion unknown_category (category) at line index 1: unusable label", log)
        self.assertIn("emotion bad_events (pairing_sob_with_joy_1) at line index 2", log)
        self.assertIn("2 of 3 training lines have unusable emotion labels", log)
        self.assertNotIn("secret", log)
        self.assertNotIn("rage", log)
        self.assertEqual(ea.emotion_unusable_summary(statuses), {"bad_events": 1, "unknown_category": 1})

    def test_individual_log_lines_capped_then_summary(self):
        with self.assertLogs("g6.style", level="WARNING") as cm:
            ea.parse_train_emotions([{"emotion": 1}] * 30, max_logged=5)
        self.assertEqual(len(cm.output), 6)
        self.assertIn("30 of 30", cm.output[-1])

    def test_clean_corpus_logs_nothing(self):
        with self.assertNoLogs("g6.style", level="WARNING"):
            codes, statuses = ea.parse_train_emotions(make_emotion_lines())
        self.assertEqual(codes, [spec_code(emotion) for emotion, _, _ in EMO_SPECS])
        self.assertEqual(ea.emotion_unusable_summary(statuses), {})


class MarkerTest(unittest.TestCase):
    def test_escape(self):
        self.assertEqual(ea.escape_content_brackets("a[b]c[[x]]"), "a［b］c［［x］］")
        text = "[笑] and [喊]"
        escaped = ea.escape_content_brackets(text)
        self.assertEqual(len(escaped), len(text))  # offsets into the content are offsets into the escaped content
        self.assertEqual(ea.escape_content_brackets(escaped), escaped)
        self.assertFalse(any(c in escaped for c in "[]"))
        with self.assertRaises(TypeError):
            ea.escape_content_brackets(None)

    def test_the_content_channel_cannot_smuggle_a_marker(self):
        content = "[大笑]哈[抽泣]and [喊]"
        marked = ea.insert_event_markers(content, [], None)
        self.assertEqual(ea.parse_event_markers(marked), (ea.escape_content_brackets(content), []))
        self.assertEqual(ea.parse_train_emotion({"text": marked}), (-1, ea.OK, ""))

    def test_round_trip(self):
        cases = [
            ("今天真开心", [{"type": "laugh", "level": 1, "at": 5}], {"category": "joy", "level": 1}),
            ("今天真开心", [{"type": "laugh", "level": 2, "at": 2}], None),
            ("我好难过啊", [{"type": "sob", "at": 2}, {"type": "sob", "at": 5}], {"category": "sad", "level": 3}),
            ("what was that", [{"type": "gasp", "at": 0}], ea.emotion_code("surprise", 2)),
            ("we won", [{"type": "laugh", "level": 3, "at": 6}, {"type": "shout", "at": 0}], ("joy", 3)),
            ("a [note] here", [{"type": "laugh", "level": 1, "at": 13}], None),
            ("", [{"type": "laugh", "level": 1, "at": 0}], None),
        ]
        for content, events, emotion in cases:
            with self.subTest(content=content):
                marked = ea.insert_event_markers(content, events, emotion)
                clean, parsed = ea.parse_event_markers(marked)
                self.assertEqual(clean, ea.escape_content_brackets(content))
                expected = sorted(ea.validate_events(events, emotion, len(clean)), key=lambda e: (e["at"], e["type"] != "shout"))
                self.assertEqual(parsed, expected)
                self.assertEqual(ea.validate_events(parsed, emotion, len(clean)), parsed)
                self.assertEqual(ea.insert_event_markers(clean, parsed, emotion), marked)

    def test_marked_text_layout(self):
        joy3 = ("joy", 3)
        self.assertEqual(
            ea.insert_event_markers("we won", [{"type": "laugh", "level": 3, "at": 6}, {"type": "shout", "at": 0}], joy3),
            "[喊]we won[大笑]",
        )
        self.assertEqual(  # a shout always opens the line
            ea.insert_event_markers("oh", [{"type": "laugh", "level": 1, "at": 0}, {"type": "shout", "at": 0}], joy3),
            "[喊][轻笑]oh",
        )
        self.assertEqual(ea.insert_event_markers("a]b", [{"type": "gasp", "at": 1}], ("fear", 2)), "a[倒吸气]］b")

    def test_validation_errors(self):
        def laugh(level, at):
            return {"type": "laugh", "level": level, "at": at}

        cases = [
            ([laugh(1, 0)], ("sad", 2), "pairing_laugh_1_with_sad_2"),
            ([laugh(3, 0)], ("surprise", 1), "pairing_laugh_3_with_surprise_1"),
            ([laugh(1, 0)], ("anger", 1), "pairing_laugh_1_with_anger_1"),
            ([{"type": "sob", "at": 0}], ("sad", 1), "pairing_sob_with_sad_1"),
            ([{"type": "sob", "at": 0}], None, "pairing_sob_with_none"),
            ([{"type": "gasp", "at": 0}], ("joy", 3), "pairing_gasp_with_joy_3"),
            ([{"type": "gasp", "at": 0}], ("fear", 1), "pairing_gasp_with_fear_1"),
            ([{"type": "shout", "at": 0}], ("sad", 3), "pairing_shout_with_sad_3"),
            ([{"type": "shout", "at": 0}], ("joy", 2), "pairing_shout_with_joy_2"),
            ([{"type": "shout", "at": 1}], ("anger", 3), "shout_not_at_line_start"),
            ([laugh(1, 0), laugh(1, 1), laugh(1, 2)], ("joy", 1), "too_many_events"),
            ([{"type": "gasp", "at": 0}, {"type": "gasp", "at": 2}], ("fear", 2), "too_many_gasp"),
            ([{"type": "shout", "at": 0}, {"type": "shout", "at": 0}], ("anger", 3), "too_many_shout"),
            ([laugh(1, 6)], ("joy", 1), "event_at_range"),  # "hello" has 5 characters
            ([laugh(1, -1)], ("joy", 1), "event_at_range"),
            ([laugh(1, 1.0)], ("joy", 1), "event_at_type"),
            ([laugh(1, True)], ("joy", 1), "event_at_type"),
            ([laugh(4, 0)], ("joy", 1), "laugh_level"),
            ([{"type": "laugh", "at": 0}], ("joy", 1), "laugh_level"),
            ([{"type": "sob", "level": 2, "at": 0}], ("sad", 2), "level_for_sob"),
            ([{"type": "scream", "at": 0}], ("fear", 3), "event_type"),
            ([{"type": "laugh", "level": 1, "at": 0, "text": "x"}], ("joy", 1), "event_keys"),
            ([{"type": "laugh", "level": 1}], ("joy", 1), "event_keys"),
            ("laugh", ("joy", 1), "events_type"),
        ]
        for events, emotion, code in cases:
            with self.subTest(code=code, events=events):
                with self.assertRaises(ea.EventError) as cm:
                    ea.insert_event_markers("hello", events, emotion)
                self.assertEqual(cm.exception.code, code)
        with self.assertRaises(ValueError):  # the line's emotion itself must be valid
            ea.insert_event_markers("hello", [], ("calm", 1))

    def test_parse_refuses_stray_brackets_and_a_late_shout(self):
        cases = (
            ("a[b", "stray_bracket"),
            ("a]b[笑]", "stray_bracket"),
            ("[笑]a[x]", "stray_bracket"),
            ("ok[喊]", "shout_not_at_line_start"),
            ("[笑][喊]ok", "shout_not_at_line_start"),
        )
        for text, code in cases:
            with self.subTest(text=text):
                with self.assertRaises(ea.EventError) as cm:
                    ea.parse_event_markers(text)
                self.assertEqual(cm.exception.code, code)

    def test_training_text(self):
        self.assertEqual(ea.sanitize_student_text("[笑]a [x] b[抽泣]"), "[笑]a ［x］ b[抽泣]")
        self.assertEqual(ea.sanitize_student_text("plain"), "plain")
        self.assertEqual(ea.student_training_text("[喊]a [x][大笑]"), "[喊]a ［x］[大笑]")
        self.assertEqual(ea.student_training_text("[喊]a [x][大笑]", ea.BAD_EVENTS), "a ［x］")  # a plain none line

    def test_escape_must_follow_any_nfkc_fold(self):
        escaped = ea.escape_content_brackets("[笑]")
        self.assertEqual(unicodedata.normalize("NFC", escaped), escaped)
        self.assertEqual(unicodedata.normalize("NFKC", escaped), "[笑]")  # NFKC after escaping would rebuild a marker

    def test_paired_events_after_a_downgrade(self):
        events = [{"type": "sob", "at": 3}, {"type": "laugh", "level": 1, "at": 0}, {"type": "gasp", "at": 0},
                  {"type": "boom", "at": 0}]
        with self.assertLogs("g6.style", level="WARNING") as cm:
            kept, dropped = ea.paired_events(events, ea.emotion_code("sad", 1))  # sad 3 requested, sad 1 whitelisted
        self.assertEqual(kept, [])
        self.assertEqual(dropped, ["pairing_sob_with_sad_1", "pairing_laugh_1_with_sad_1", "pairing_gasp_with_sad_1", "event_type"])
        self.assertEqual(len(cm.output), 4)
        kept, dropped = ea.paired_events(events[:2], ea.NONE_CODE)
        self.assertEqual((kept, dropped), ([{"type": "laugh", "level": 1, "at": 0}], ["pairing_sob_with_none"]))


# --------------------------------------------------------------------------- sidecar


class EmotionSidecarTest(unittest.TestCase):
    def setUp(self):
        self.tmp = temp_dir()
        self.addCleanup(self.tmp.cleanup)
        self.dir = self.tmp.name
        self.adapter = ea.EmotionAdapter(D)
        with torch.no_grad():
            self.adapter.weight.normal_(std=0.05, generator=torch.Generator().manual_seed(5))
        self.row = torch.randn(D, generator=torch.Generator().manual_seed(6)).to(torch.bfloat16)
        self.style_sidecar = style_sidecar_for(self.row)
        self.corpus = corpus_summary({"none": 300, "joy:1": 45, "joy:2": 40, "sad:2": 39})
        self.sidecar = ea.save_emotion_adapter(
            self.adapter, self.dir, checkpoint=self.style_sidecar["checkpoint"], speaker_row=self.row,
            style_sidecar=self.style_sidecar, corpus=self.corpus, code_commit="abc123", run={"epoch": 0},
        )
        self.path = os.path.join(self.dir, ea.EMOTION_SIDECAR)
        self.weights = os.path.join(self.dir, ea.EMOTION_WEIGHTS)

    def test_round_trip_and_fields(self):
        adapter, loaded = ea.load_emotion_adapter(self.dir)
        self.assertEqual(loaded, self.sidecar)
        self.assertEqual(read_json(self.path), self.sidecar)
        self.assertTrue(torch.equal(adapter.weight, self.adapter.weight))
        self.assertFalse(adapter.training)
        s = self.sidecar
        self.assertEqual(s["schema"], "galatea.voice.emotion_adapter.v3")
        self.assertEqual((s["categories"], s["levels"], s["none_code"], s["n_codes"]), (list(ea.CATEGORIES), [1, 2, 3], -1, 15))
        self.assertEqual((s["cells"]["joy:1"], s["cells"]["surprise:3"], len(s["cells"])), (0, 14, 15))
        self.assertEqual(s["norm_bound_ratio_by_level"], {"none": 0.5, "1": 0.5, "2": 0.6, "3": 0.7})
        self.assertEqual(s["event_markers"], ea.EVENT_MARKERS)
        self.assertTrue(s["zero_init"])
        self.assertEqual((s["whitelist"], s["whitelist_evidence_sha256"], s["whitelist_min_lines"]), ([], None, 40))
        self.assertEqual(s["training_counts"], self.corpus["lines_by_cell"])
        self.assertEqual(s["carrier"], self.corpus["carrier"])
        self.assertEqual(
            s["speaker_row"], {"index": 3000, "slot": 6, "saved_dtype": "bfloat16", "sha256": sa.row_sha256_by_dtype(self.row)}
        )
        self.assertEqual(s["checkpoint"], self.style_sidecar["checkpoint"])
        self.assertEqual(s["style_adapter"], {"weights_file": "style_adapter.safetensors", "weights_sha256": "b" * 64,
                                              "schema": sa.SIDECAR_SCHEMA})
        self.assertEqual((s["g7_emo_code_commit"], s["run"], s["init"]), ("abc123", {"epoch": 0}, None))
        self.assertEqual(s["weights_sha256"], sa.sha256_file(self.weights))
        self.assertEqual(s["g7_emo_source_sha256"]["emotion_adapter.py"], sa.sha256_file(str(fakes.G6_DIR / "emotion_adapter.py")))
        self.assertEqual(set(s["g7_emo_source_sha256"]), set(ea.EMO_SOURCES))

    def test_refusals(self):
        original = read_json(self.path)
        mutations = (
            (lambda d: d.update(schema="galatea.voice.emotion_adapter.v2"), "schema"),
            (lambda d: d.update(categories=list(reversed(d["categories"]))), "categories"),
            (lambda d: d.update(levels=[1, 2]), "levels"),
            (lambda d: d["cells"].update({"joy:1": 3}), "cells"),
            (lambda d: d.update(none_code=0), "none_code"),
            (lambda d: d["event_markers"].update(sob="[哭]"), "event_markers"),
            (lambda d: d.update(weights_file="../emotion_adapter.safetensors"), "weights_file"),
            (lambda d: d["norm_bound_ratio_by_level"].pop("3"), "norm_bound_ratio_by_level"),
            (lambda d: d["carrier"].update({"joy:1": [0.1, 0.2]}), "carrier"),
            (lambda d: d["carrier"].update({"joy:1": [1.5, 0.0, 0.0, 0.0]}), "carrier"),
            (lambda d: d["training_counts"].pop("none"), "training_counts"),
            (lambda d: d.update(whitelist_min_lines=10), "whitelist_min_lines"),
            (lambda d: d.update(whitelist=["sad:2"], whitelist_evidence_sha256="c" * 64), "39 training lines"),
            (lambda d: d.update(whitelist=["joy:1"]), "evidence"),
            (lambda d: d.update(whitelist=["calm:1"], whitelist_evidence_sha256="c" * 64), "unknown cell"),
            (lambda d: d.update(whitelist=["joy:1", "joy:1"], whitelist_evidence_sha256="c" * 64), "distinct"),
            (lambda d: d.update(weights_sha256="0" * 64), "sha256"),
        )
        for mutate, pattern in mutations:
            with self.subTest(pattern=pattern):
                data = json.loads(json.dumps(original))
                mutate(data)
                write_json(self.path, data)
                with self.assertRaisesRegex(ValueError, pattern):
                    ea.load_emotion_adapter(self.dir)
        write_json(self.path, original)
        ea.load_emotion_adapter(self.dir)

    def test_rejects_weights_of_another_content_shape_or_dtype(self):
        save_file({"weight": torch.ones(15, D)}, self.weights)
        with self.assertRaisesRegex(ValueError, "sha256"):
            ea.load_emotion_adapter(self.dir)
        for state, pattern in (({"weight": torch.ones(14, D)}, "table"), ({"weight": torch.ones(15, D).to(torch.bfloat16)}, "float32"),
                               ({"weight": torch.ones(15, D), "bias": torch.ones(D)}, "table")):
            with self.subTest(pattern=pattern, keys=sorted(state)):
                save_file(state, self.weights)
                data = read_json(self.path)
                data["weights_sha256"] = sa.sha256_file(self.weights)
                write_json(self.path, data)
                with self.assertRaisesRegex(ValueError, pattern):
                    ea.load_emotion_adapter(self.dir)

    def test_set_whitelist(self):
        before = read_json(self.path)
        evidence = "d" * 64
        sidecar = ea.set_whitelist(self.dir, ["joy:2", ("joy", 1)], evidence)
        self.assertEqual((sidecar["whitelist"], sidecar["whitelist_evidence_sha256"]), (["joy:1", "joy:2"], evidence))
        after = read_json(self.path)
        self.assertEqual(after, sidecar)
        unchanged = lambda d: {k: v for k, v in d.items() if not k.startswith("whitelist")}  # noqa: E731
        self.assertEqual(unchanged(after), unchanged(before))  # weights, bindings and counts as they were
        self.assertEqual(ea.load_emotion_adapter(self.path)[1]["whitelist"], ["joy:1", "joy:2"])
        refused = (
            (["sad:2"], evidence, "39 training lines"),
            (["anger:3"], evidence, "0 training lines"),
            (["calm:1"], evidence, "unknown"),
            ([("none", 0)], evidence, "none"),
            (["joy:1", "joy:1"], evidence, "twice"),
            (["joy:1"], "D" * 64, "64 lowercase"),
            (["joy:1"], "d" * 63, "64 lowercase"),
        )
        for cells, ev, pattern in refused:
            with self.subTest(pattern=pattern, cells=cells):
                with self.assertRaisesRegex(ValueError, pattern):
                    ea.set_whitelist(self.path, cells, ev)
        self.assertEqual(read_json(self.path), sidecar)  # refused rewrites leave the file alone
        self.assertEqual(ea.set_whitelist(self.path, [], evidence)["whitelist"], [])  # acceptance may clear it again

    def test_binding_to_the_style_adapter_and_checkpoint(self):
        ea.verify_emotion_binding(self.sidecar, self.style_sidecar)
        cases = (
            (lambda s: s["checkpoint"].update(model_sha256="e" * 64), "different checkpoints"),
            (lambda s: s["checkpoint"].update(model_fp32_sha256="e" * 64), "FP32"),
            (lambda s: s["speaker_row"].update(sha256={"float32": "x", "bfloat16": "y"}), "row-3000"),
            (lambda s: s.update(weights_sha256="f" * 64), "another style adapter"),
        )
        for mutate, pattern in cases:
            with self.subTest(pattern=pattern):
                style = json.loads(json.dumps(self.style_sidecar))
                mutate(style)
                with self.assertRaisesRegex(ValueError, pattern):
                    ea.verify_emotion_binding(self.sidecar, style)


# --------------------------------------------------------------------------- inference


class ResolveEmotionTest(unittest.TestCase):
    sidecar = {"whitelist": ["joy:1", "joy:3", "sad:1", "sad:2", "fear:2"]}

    def resolve(self, request):
        return ei.resolve_emotion(request, self.sidecar)

    def test_no_request_is_none_without_a_log(self):
        with self.assertNoLogs("g6.style", level="WARNING"):
            self.assertEqual(self.resolve(None), (-1, {
                "status": "no_request", "requested": {"category": None, "level": None, "source": None},
                "used": {"category": "none", "level": 0}, "code": -1, "downgraded": False}))
            for request in ({"category": "none"}, {"category": "none", "level": 2, "source": "nobody"}):
                code, info = self.resolve(request)
                self.assertEqual((code, info["status"], info["requested"]["category"]), (-1, "none_requested", "none"))

    def test_whitelisted_cell_from_each_allowed_source(self):
        for source in ea.SOURCES:
            with self.subTest(source=source):
                with self.assertNoLogs("g6.style", level="WARNING"):
                    code, info = self.resolve({"category": "sad", "level": 2, "source": source, "scope": "line"})
                self.assertEqual(code, ea.emotion_code("sad", 2))
                self.assertEqual(info, {"status": "ok", "requested": {"category": "sad", "level": 2, "source": source},
                                        "used": {"category": "sad", "level": 2}, "code": code, "downgraded": False})

    def test_other_sources_give_none(self):
        for source in (ABSENT, None, "ENGAGEMENT", "explicit_user_request", "LOCAL_REFLEX", 3):
            with self.subTest(source=source):
                request = {"category": "joy", "level": 1}
                if source is not ABSENT:
                    request["source"] = source
                with self.assertLogs("g6.style", level="WARNING") as cm:
                    code, info = self.resolve(request)
                self.assertEqual((code, info["status"], info["requested"]["source"]), (-1, "source_not_allowed", None))
                self.assertNotIn("ENGAGEMENT", cm.output[0])

    def test_downgrades_stay_within_the_category_and_never_go_up(self):
        cases = [
            ({"category": "sad", "level": 3}, ("sad", 2), "downgraded"),
            ({"category": "joy", "level": 2}, ("joy", 1), "downgraded"),  # not up to the whitelisted joy 3
            ({"category": "fear", "level": 3}, ("fear", 2), "downgraded"),
            ({"category": "fear", "level": 1}, ("none", 0), "not_whitelisted"),
            ({"category": "anger", "level": 3}, ("none", 0), "not_whitelisted"),
        ]
        for request, (category, level), status in cases:
            with self.subTest(request=request):
                request = dict(request, source="PERFORMANCE")
                with self.assertLogs("g6.style", level="WARNING") as cm:
                    code, info = self.resolve(request)
                self.assertEqual(code, ea.emotion_code(category, level))
                self.assertEqual((info["status"], info["downgraded"]), (status, True))
                self.assertEqual(info["used"], {"category": category, "level": level})
                self.assertEqual(info["requested"], request)
                self.assertEqual(len(cm.output), 1)
                self.assertIn("emotion %s level %d" % (request["category"], request["level"]), cm.output[0])
        code, info = self.resolve({"category": "joy", "level": 3, "source": "SELF_AFFECT"})
        self.assertEqual((code, info["status"]), (ea.emotion_code("joy", 3), "ok"))

    def test_malformed_requests_give_none_and_never_echo_the_raw_value(self):
        cases = [
            ("joy at level 3 please", "malformed"),
            ({"category": "rage-at-you", "level": 1, "source": "PERFORMANCE"}, "unknown_category"),
            ({"category": "joy", "level": 4, "source": "PERFORMANCE"}, "out_of_range"),
            ({"category": "joy", "level": "2", "source": "PERFORMANCE"}, "malformed"),
            ({"category": "joy", "level": True, "source": "PERFORMANCE"}, "malformed"),
            ({"category": "joy", "source": "PERFORMANCE"}, "malformed"),
            ({"category": ["joy"], "level": 1, "source": "PERFORMANCE"}, "malformed"),
        ]
        for request, status in cases:
            with self.subTest(status=status, request=request):
                with self.assertLogs("g6.style", level="WARNING") as cm:
                    code, info = self.resolve(request)
                self.assertEqual((code, info["status"], info["used"]), (-1, status, {"category": "none", "level": 0}))
                for text in ("\n".join(cm.output), json.dumps(info)):
                    self.assertNotIn("rage", text)
                    self.assertNotIn("please", text)


class CarrierClampTest(unittest.TestCase):
    def test_window_and_breath_close(self):
        carrier = (0.1, -0.1, 0.05, 0.0)
        out, changed = ei.clamp_to_carrier((0.6, -0.6, 0.2, 0.15), carrier)
        self.assertTrue(changed)
        for got, want in zip(out, (0.1 + 0.2, -0.1 - 0.2, 0.0, 0.15)):  # e, p to the window; b to 0; v inside
            self.assertAlmostEqual(got, want, places=12)
        out, changed = ei.clamp_to_carrier((0.05, 0.0, -0.1, 0.1), carrier)
        self.assertEqual((out, changed), ((0.05, 0.0, -0.1, 0.1), False))  # inside the window with b <= 0: untouched

    def test_breath_close_never_positive_even_with_a_positive_carrier(self):
        out, _ = ei.clamp_to_carrier((0.0, 0.0, 0.5, 0.0), (0.0, 0.0, 0.4, 0.0))
        self.assertEqual(out[2], 0.0)

    def test_the_target_box_stays_the_outer_envelope(self):
        out, _ = ei.clamp_to_carrier((0.6, 0.0, 0.0, 0.0), (0.9, 0.0, 0.0, 0.0))  # a carrier above the box's energy 0.6
        self.assertEqual(out[0], 0.6)


class CombinedRowTest(unittest.TestCase):
    def setUp(self):
        self.tmp = temp_dir()
        self.addCleanup(self.tmp.cleanup)
        self.model = fakes.build_tiny_model()
        self.weight = self.model.talker.model.codec_embedding.weight
        self.row = self.weight.detach()[3000].clone()
        self.style = sa.build_style_adapter(D, seed=2)
        with torch.no_grad():
            self.style.fc2.weight.normal_(std=0.05, generator=torch.Generator().manual_seed(9))
        self.emotion = ea.EmotionAdapter(D)
        with torch.no_grad():
            self.emotion.weight.normal_(std=0.05, generator=torch.Generator().manual_seed(10))
        self.style_sidecar = style_sidecar_for(self.row)
        corpus = corpus_summary({"none": 200, "joy:1": 50, "joy:2": 41, "sad:3": 60})
        corpus["carrier"]["joy:2"] = [0.1, 0.0, 0.1, -0.1]
        ea.save_emotion_adapter(self.emotion, self.tmp.name, checkpoint=self.style_sidecar["checkpoint"], speaker_row=self.row,
                                style_sidecar=self.style_sidecar, corpus=corpus)
        self.emotion_sidecar = ea.set_whitelist(self.tmp.name, ["joy:1", "joy:2", "sad:3"], "a" * 64)

    def swap(self, s, code, model=None, **sidecars):
        sidecars.setdefault("style_sidecar", self.style_sidecar)
        sidecars.setdefault("emotion_sidecar", self.emotion_sidecar)
        return ei.emotion_row_swapped(model or self.model, self.style, self.emotion, s, code, **sidecars)

    def test_none_is_the_g6_row_bit_for_bit(self):
        for s in ([0.0, 0.0, 0.0, 0.0], [0.9, -0.9, 0.9, 0.9], [-0.8, 0.6, 0.6, -0.3], None):
            with self.subTest(s=s):
                with si.speaker_row_swapped(self.model, self.style, s, sidecar=self.style_sidecar):
                    g6 = self.weight.detach()[3000].clone()
                with self.swap(s, ea.NONE_CODE) as info:
                    emo = self.weight.detach()[3000].clone()
                self.assertTrue(torch.equal(bits(emo), bits(g6)))
                self.assertEqual(info["cell"], "none")
                self.assertTrue(torch.equal(self.weight.detach()[3000], self.row))

    def test_emotion_row_is_row_plus_clamped_style_plus_emotion(self):
        code = ea.emotion_code("joy", 2)
        s = [0.9, 0.5, 0.4, 0.3]
        clamped = ei.clamp_to_carrier(sa.clip_to_target_box(s), (0.1, 0.0, 0.1, -0.1))[0]
        self.assertLessEqual(clamped[2], 0.0)
        with self.swap(s, code) as info:
            swapped = self.weight.detach()[3000].clone()
        style_offset = self.style(torch.tensor([clamped]))[0].detach()
        self.assertTrue(torch.equal(swapped, (self.row + style_offset) + self.emotion.weight.detach()[code]))
        self.assertEqual((info["cell"], info["style"]["used"], info["style"]["carrier_clamped"]), ("joy:2", list(clamped), True))
        self.assertEqual(info["style"]["requested"], s)
        self.assertTrue(torch.equal(self.weight.detach()[3000], self.row))  # restored

    def test_bf16_row(self):
        row = self.row.to(torch.bfloat16)
        code = ea.emotion_code("sad", 3)
        out = ei.emotion_speaker_row(row, self.style, self.emotion, [0.0, 0.0, 0.0, 0.0], code, emotion_sidecar=self.emotion_sidecar)
        self.assertEqual(out.dtype, torch.bfloat16)
        self.assertTrue(torch.equal(out, (row.float() + self.emotion.weight.detach()[code]).to(torch.bfloat16)))  # style(0) = 0

    def test_restore_on_error(self):
        before = self.weight.detach().clone()
        with self.assertRaises(RuntimeError):
            with self.swap([0.1, 0.0, 0.0, 0.0], ea.emotion_code("joy", 1)):
                self.assertFalse(torch.equal(self.weight.detach()[3000], before[3000]))
                raise RuntimeError("generation failed")
        self.assertTrue(torch.equal(self.weight.detach(), before))

    def test_refusals_leave_the_model_untouched(self):
        other_checkpoint = json.loads(json.dumps(self.emotion_sidecar))
        other_checkpoint["checkpoint"]["model_sha256"] = "9" * 64
        other_model = fakes.build_tiny_model(seed=99)  # another checkpoint's row 3000
        cases = (
            ({"code": ea.emotion_code("anger", 1)}, "not whitelisted"),
            ({"code": 15}, "outside"),
            ({"emotion_sidecar": other_checkpoint}, "different checkpoints"),
            ({"model": other_model}, "does not match"),
            ({"emotion_sidecar": None}, "both sidecars"),
        )
        for change, pattern in cases:
            with self.subTest(pattern=pattern):
                model = change.pop("model", self.model)
                before = model.talker.model.codec_embedding.weight.detach().clone()
                code = change.pop("code", ea.emotion_code("joy", 1))
                with self.assertRaisesRegex(ValueError, pattern):
                    with self.swap([0.1, 0.0, 0.0, 0.0], code, model=model, **change):
                        pass
                self.assertTrue(torch.equal(model.talker.model.codec_embedding.weight.detach(), before))

    def test_generate_sees_the_swapped_row_and_lazy_results_are_refused(self):
        code = ea.emotion_code("joy", 1)
        s = [0.1, 0.0, -0.1, 0.0]
        expected = ei.emotion_speaker_row(self.row, self.style, self.emotion, s, code, emotion_sidecar=self.emotion_sidecar)
        seen = {}

        def fake_generate(text, speaker):
            seen["row"] = self.model.talker.get_input_embeddings()(torch.tensor(3000)).detach().clone()
            return ["wav:" + text], 24000

        result = ei.generate_with_emotion(
            SimpleNamespace(model=self.model), self.style, self.emotion, s, code, fake_generate, "hi", speaker="speaker_test",
            style_sidecar=self.style_sidecar, emotion_sidecar=self.emotion_sidecar,
        )
        self.assertEqual(result, (["wav:hi"], 24000))
        self.assertTrue(torch.equal(seen["row"], expected))
        before = self.weight.detach().clone()

        def generator_fn():
            yield "wav"

        with self.assertRaisesRegex(TypeError, "lazy"):
            ei.generate_with_emotion(self.model, self.style, self.emotion, s, code, generator_fn,
                                     style_sidecar=self.style_sidecar, emotion_sidecar=self.emotion_sidecar)
        self.assertTrue(torch.equal(self.weight.detach(), before))

    def test_over_the_level_bound_is_flagged(self):
        big = ea.EmotionAdapter(D)
        with torch.no_grad():
            big.weight.fill_(10.0)
        with self.assertLogs("g6.style", level="WARNING") as cm:
            _, info = ei.emotion_speaker_row(self.row, self.style, big, [0.0, 0.0, 0.0, 0.0], ea.emotion_code("sad", 3),
                                             emotion_sidecar=self.emotion_sidecar, return_info=True)
        self.assertTrue(info["over_norm_bound"])
        self.assertEqual(info["norm_bound_ratio"], 0.7)
        self.assertIn("level-3 bound 0.70", cm.output[0])
        _, info = ei.emotion_speaker_row(self.row, self.style, self.emotion, [0.0, 0.0, 0.0, 0.0], ea.emotion_code("sad", 3),
                                         emotion_sidecar=self.emotion_sidecar, return_info=True)
        self.assertFalse(info["over_norm_bound"])

    def test_routing_between_the_two_checkpoints(self):
        laugh = [{"type": "laugh", "level": 1, "at": 0}]
        for text in ("好呀，那就这样。", "OK, run it once more?", "了解。"):     # kanji only: the student reads it as Chinese
            self.assertFalse(ei.uses_emotion_checkpoint(ea.NONE_CODE, [], text=text))
            self.assertTrue(ei.uses_emotion_checkpoint(ea.NONE_CODE, laugh, text=text))
            self.assertTrue(ei.uses_emotion_checkpoint(ea.emotion_code("joy", 1), [], text=text))
        for bad in ({}, {"text": None}, {"text": ["好呀"]}):                  # the text is required, as a str
            with self.assertRaises(TypeError):
                ei.uses_emotion_checkpoint(ea.NONE_CODE, [], **bad)

    def test_japanese_lines_always_go_to_the_gentle_student(self):
        self.assertFalse(ei.is_japanese("ー"))                                # the long-vowel mark alone is not kana
        self.assertFalse(ei.is_japanese(None))
        for text in ("冷めちゃうよ", "コーヒー", "ｺｰﾋｰ", "GPUがおちた"):
            self.assertTrue(ei.is_japanese(text), text)
            self.assertFalse(ei.uses_emotion_checkpoint(ea.NONE_CODE, [], text=text))
            with self.assertLogs("g6.style", level="WARNING") as cm:
                self.assertFalse(ei.uses_emotion_checkpoint(ea.emotion_code("joy", 2), [{"type": "laugh", "level": 1, "at": 0}],
                                                            text=text))
            self.assertIn("Japanese line", cm.output[0])
            self.assertNotIn(text, cm.output[0])                              # no text in the log

    def test_generate_refuses_japanese_before_touching_the_model(self):
        calls = []

        def fake_generate(*args, **kwargs):
            calls.append(1)
            return ["wav"], 24000
        cases = ((("冷めちゃうよ",), {}), ((), {"text": "冷めちゃうよ", "speaker": "speaker_test"}),
                 ((), {"text": ["好呀", "冷めちゃうよ"]}), ((("冷めちゃうよ",),), {}),
                 ((), {"text": "了解。", "language": "Japanese"}), ((), {"text": ["了解。"], "language": ["ja"]}),
                 (("了解。", "speaker_test", "Japanese"), {}), ((), {"text": "了解。", "language": "JA"}),
                 ((), {"text": "了解。", "language": "日本語"}))
        with mock.patch.object(ei, "emotion_row_swapped") as swapped:
            for args, kwargs in cases:
                with self.subTest(args=args, kwargs=kwargs), self.assertRaisesRegex(ValueError, "gentle student"):
                    ei.generate_with_emotion(self.model, self.style, self.emotion, [0.0] * 4, ea.emotion_code("joy", 1),
                                             fake_generate, *args, style_sidecar=self.style_sidecar,
                                             emotion_sidecar=self.emotion_sidecar, **kwargs)
        swapped.assert_not_called()
        self.assertEqual(calls, [])

    def test_generate_checks_only_the_text_and_the_language(self):
        def fake_generate(text, speaker, language="Auto"):
            return ["wav:" + text], 24000
        # a later positional argument with kana (a speaker name, say) is not the text
        result = ei.generate_with_emotion(self.model, self.style, self.emotion, [0.0] * 4, ea.emotion_code("joy", 1),
                                          fake_generate, "hi", "さくら", language="Chinese",
                                          style_sidecar=self.style_sidecar, emotion_sidecar=self.emotion_sidecar)
        self.assertEqual(result, (["wav:hi"], 24000))


# --------------------------------------------------------------------------- training: dataset and flag off


class EmotionDatasetTest(unittest.TestCase):
    def test_off_by_default_and_on_with_emotions(self):
        lines = make_emotion_lines()
        processor = fakes.FakeProcessor()
        off = G6_DS.TTSDataset(lines, processor, fakes.TINY_CONFIG)
        codes, statuses = ea.parse_train_emotions(lines)
        on = G6_DS.TTSDataset(lines, processor, fakes.TINY_CONFIG, emotions=(codes, statuses))
        idx = [0, 1, 7, 11]
        off_batch = off.collate_fn([off[i] for i in idx])
        on_batch = on.collate_fn([on[i] for i in idx])
        self.assertNotIn("emotion_code", off[1])
        self.assertEqual(set(on_batch) - set(off_batch), {"emotion_codes"})
        self.assertEqual((on_batch["emotion_codes"].tolist(), on_batch["emotion_codes"].dtype), ([codes[i] for i in idx], torch.long))
        self.assertEqual([on[i]["emotion_code"] for i in idx], [-1, 0, 12, 2])

        def ids(text):
            return processor(text=off._build_assistant_text(text))["input_ids"][:, :-5]

        self.assertTrue(torch.equal(on[7]["text_ids"], ids("line 7 ［x］ hello")))  # escaped only with emotions on
        self.assertTrue(torch.equal(off[7]["text_ids"], ids("line 7 [x] hello")))
        self.assertTrue(torch.equal(on[11]["text_ids"], ids("[喊]line 1[大笑]1 hello")))  # markers kept
        for key, value in off_batch.items():  # the escaped brackets of line 7 are the only difference
            self.assertEqual(torch.equal(value, on_batch[key]), key != "input_ids", key)
        with self.assertRaisesRegex(ValueError, "emotions do not match"):
            G6_DS.TTSDataset(lines, processor, fakes.TINY_CONFIG, emotions=(codes[:-1], statuses[:-1]))


class FlagOffMatchesG6BaselineTest(unittest.TestCase):
    """--emotion_adapter off: dataset.py and sft_12hz.py behave exactly like the G6 files at 3531dd3d (taken from git
    and run as their own modules, with their own style_adapter.py): same losses, gradients and parameters at every
    update, same printed lines, every saved file byte for byte, and the same receipt and style sidecar apart from the
    source hashes, which differ in dataset.py and sft_12hz.py only."""

    SCENARIOS = (
        ("fallback", lambda: fakes.make_lines(fakes.STYLE_CASES),
         ("--allow_origin_fallback", "--style_lr", "1.0", "--save_fp32_last"), 2),
        ("bf16", lambda: fakes.make_lines(fakes.CLEAN_CASES),
         ("--autocast", "bf16", "--speaker_encoder_dtype", "bf16", "--save_dtype", "fp32"), 1),
        ("no_adapter", lambda: fakes.make_lines(fakes.STYLE_CASES), ("--no_style_adapter",), 1),
        ("official", lambda: fakes.make_lines(fakes.CLEAN_CASES), ("--alignment", "official"), 1),
        # emotion fields, markers and a content bracket in the corpus: with the flag off they are plain text as before
        ("emotion_fields", make_emotion_lines, ("--style_lr", "1.0"), 2),
    )

    @classmethod
    def setUpClass(cls):
        cls.ws = Workspace()
        try:
            cls.old_sft = load_g6_baseline(os.path.join(cls.ws.root, "g6_baseline"))
        except (OSError, subprocess.CalledProcessError) as exc:
            cls.ws.tmp.cleanup()
            raise unittest.SkipTest("git or the G6 baseline %s is not available: %s" % (G6_BASELINE[:8], exc))

    @classmethod
    def tearDownClass(cls):
        cls.ws.tmp.cleanup()

    def test_the_baseline_is_the_g6_code(self):
        with open(self.old_sft.__file__, "r", encoding="utf-8") as f:
            self.assertNotIn("G7-EMO", f.read())
        with open(G6_SFT.__file__, "r", encoding="utf-8") as f:
            self.assertIn("G7-EMO", f.read())

    def test_runs_and_files_are_identical(self):
        for name, lines, extra, epochs in self.SCENARIOS:
            with self.subTest(scenario=name):
                jsonl = self.ws.corpus(name, lines())
                old = fakes.run_train(self.old_sft, self.ws.argv("old-" + name, jsonl, *extra, epochs=epochs))
                new = fakes.run_train(G6_SFT, self.ws.argv("new-" + name, jsonl, *extra, epochs=epochs))
                self.assertEqual(set(new[0]), {"style_adapter", "receipt"})
                assert_runs_identical(self, old, new)
                assert_outputs_identical(self, self.ws.out("old-" + name), self.ws.out("new-" + name))
                self.assertNotIn("emotion", self.ws.receipt("new-" + name))

    def test_refusal_is_identical(self):
        jsonl = self.ws.corpus("refuse", fakes.make_lines())
        codes = []
        for module, out in ((self.old_sft, "old-refuse"), (G6_SFT, "new-refuse")):
            with self.assertRaises(SystemExit) as cm:
                fakes.run_train(module, self.ws.argv(out, jsonl))
            codes.append(cm.exception.code)
        self.assertEqual(codes, [sa.EXIT_UNUSABLE_LABELS] * 2)
        assert_outputs_identical(self, self.ws.out("old-refuse"), self.ws.out("new-refuse"))


# --------------------------------------------------------------------------- training: flag on


class AllNoneMatchesFlagOffTest(unittest.TestCase):
    """--emotion_adapter on a corpus whose labels are all none (absent, null and {"category": "none"}): the whole run
    equals the flag-off run bit for bit (none rows are never touched, the emotion penalty is exactly 0) and the table
    gets only zero gradients, so it stays zero."""

    @classmethod
    def setUpClass(cls):
        cls.ws = Workspace()
        jsonl = cls.ws.corpus("none", make_emotion_lines(NONE_SPECS))
        extra = ("--style_lr", "1.0", "--save_fp32_last")  # the style penalty is active in epoch 1
        cls.off = fakes.run_train(G6_SFT, cls.ws.argv("off", jsonl, *extra, epochs=2))
        cls.on = fakes.run_train(G6_SFT, cls.ws.argv("on", jsonl, "--emotion_adapter", *extra, epochs=2))

    @classmethod
    def tearDownClass(cls):
        cls.ws.tmp.cleanup()

    def test_losses_gradients_and_parameters(self):
        (_, off_acc), (on_result, on_acc) = self.off, self.on
        self.assertEqual((len(off_acc.backward_losses), len(on_acc.backward_losses)), (8, 8))
        for a, b in zip(off_acc.backward_losses, on_acc.backward_losses):
            self.assertTrue(torch.equal(a, b), (a.item(), b.item()))
        self.assertEqual((len(off_acc.clip_calls), len(on_acc.clip_calls)), (4, 6))  # + the emotion table per update
        for update in (0, 1):
            self.assertGreater(assert_same_grads(self, off_acc.clip_calls[2 * update], on_acc.clip_calls[3 * update]), 20)
            assert_same_grads(self, off_acc.clip_calls[2 * update + 1], on_acc.clip_calls[3 * update + 1])
            (table_grad,) = on_acc.clip_calls[3 * update + 2]
            self.assertTrue(torch.equal(table_grad, torch.zeros(15, D)))
        for a, b in zip(off_acc.snapshots, on_acc.snapshots):
            assert_same_tensors(self, a, b)
        self.assertTrue(torch.equal(on_result["emotion_adapter"].weight, torch.zeros(15, D)))
        self.assertGreater(self.ws.receipt("off")["epochs"][1]["norm_over_bound_samples"], 0)  # the style penalty did act

    def test_saved_files(self):
        for epoch in (0, 1):
            off, on = self.ws.checkpoint("off", epoch), self.ws.checkpoint("on", epoch)
            self.assertEqual(set(os.listdir(on)) - set(os.listdir(off)), {ea.EMOTION_WEIGHTS, ea.EMOTION_SIDECAR})
            for name in os.listdir(off):
                self.assertEqual(read_bytes(os.path.join(off, name)), read_bytes(os.path.join(on, name)), name)
            _, emotion_sidecar = ea.load_emotion_adapter(on)
            _, style_sidecar = sa.load_style_adapter(on)
            ea.verify_emotion_binding(emotion_sidecar, style_sidecar)
            self.assertEqual(sa.verify_checkpoint(on, emotion_sidecar, include_fp32=epoch == 1),
                             ["model.safetensors"] + (["model.fp32.safetensors"] if epoch == 1 else []))
            self.assertEqual(emotion_sidecar["training_counts"], dict({k: 0 for k in ea.COUNT_KEYS}, none=12))
            self.assertEqual(set(emotion_sidecar["carrier"].values()), {None})
            self.assertEqual(emotion_sidecar["whitelist"], [])

    def test_receipt(self):
        off, on = self.ws.receipt("off"), self.ws.receipt("on")
        self.assertNotIn("emotion", off)
        self.assertNotIn("emotion_adapter", off["run"]["args"])  # flag off records exactly the G6 arguments
        self.assertTrue(on["run"]["args"]["emotion_adapter"])
        for key in ("lines_by_status", "unusable_line_index", "norm_bound_ratio", "speaker_embedding_norm", "outcome"):
            self.assertEqual(off[key], on[key], key)
        for e_off, e_on in zip(off["epochs"], on["epochs"]):
            em = e_on.pop("emotion")
            self.assertEqual(e_off, e_on)
            self.assertEqual(em["samples_by_cell"], dict({k: 0 for k in ea.COUNT_KEYS}, none=12))
            self.assertEqual((em["norm_samples"], em["norm_over_bound_samples"], em["penalty_max"]), (0, 0, 0.0))
        self.assertEqual(on["emotion"]["lines_by_cell"]["none"], 12)
        self.assertEqual(on["emotion"]["speaker_embedding_source"], "speaker_encoder")


class EmotionTrainingTest(unittest.TestCase):
    """--emotion_adapter on the mixed corpus (EMO_SPECS), against the flag-off run on the same texts as trained."""

    @classmethod
    def setUpClass(cls):
        cls.ws = Workspace()
        lines = make_emotion_lines()
        cls.jsonl = cls.ws.corpus("emo", lines)
        as_trained = [dict({k: v for k, v in line.items() if k != "emotion"}, text=ea.student_training_text(line["text"]))
                      for line in lines]
        cls.off = fakes.run_train(G6_SFT, cls.ws.argv("off", cls.ws.corpus("as_trained", as_trained), epochs=2))
        cls.hooks = []
        forward = ea.EmotionAdapter.forward

        def recording(module, codes):
            out = forward(module, codes)
            if out.requires_grad:
                entry = {"codes": torch.as_tensor(codes).detach().clone()}
                out.register_hook(lambda grad, entry=entry: entry.__setitem__("grad", grad.detach().clone()))
                cls.hooks.append(entry)
            return out

        with mock.patch.object(ea.EmotionAdapter, "forward", recording):
            cls.on = fakes.run_train(G6_SFT, cls.ws.argv("on", cls.jsonl, "--emotion_adapter", epochs=2))
        cls.present = sorted({spec_code(emotion) for emotion, _, _ in EMO_SPECS} - {-1})
        cls.absent = [code for code in range(15) if code not in cls.present]

    @classmethod
    def tearDownClass(cls):
        cls.ws.tmp.cleanup()

    def test_step_0_is_plain_sft(self):
        (_, off_acc), (_, on_acc) = self.off, self.on
        for a, b in zip(off_acc.backward_losses[:4], on_acc.backward_losses[:4]):
            self.assertTrue(torch.equal(a, b), (a.item(), b.item()))
        self.assertGreater(assert_same_grads(self, off_acc.clip_calls[0], on_acc.clip_calls[0]), 20)  # base, own clipping
        assert_same_grads(self, off_acc.clip_calls[1], on_acc.clip_calls[1])  # style adapter
        assert_same_tensors(self, off_acc.snapshots[0], on_acc.snapshots[0])  # base parameters after the first update
        self.assertFalse(all(torch.equal(a, b) for a, b in zip(off_acc.backward_losses[4:], on_acc.backward_losses[4:])))

    def test_the_table_learns_from_emotion_rows_only(self):
        self.assertEqual(len(self.hooks), 8)
        for entry in self.hooks:
            none = entry["codes"] == -1
            self.assertTrue(torch.equal(entry["grad"][none], torch.zeros(int(none.sum()), D)))
        first = torch.cat([entry["grad"][entry["codes"] >= 0] for entry in self.hooks[:4]])
        self.assertEqual(first.shape[0], 8)
        self.assertTrue(bool((first.abs().sum(-1) > 0).all()))  # every emotion row sends gradient from step 0
        (table_grad,) = self.on[1].clip_calls[2]
        self.assertTrue(all(table_grad[code].abs().sum().item() > 0 for code in self.present))
        self.assertTrue(torch.equal(table_grad[self.absent], torch.zeros(len(self.absent), D)))
        table = self.on[0]["emotion_adapter"].weight.detach()
        self.assertTrue(torch.equal(table[self.absent], torch.zeros(len(self.absent), D)))  # exactly zero after two updates
        self.assertTrue(all(table[code].abs().sum().item() > 0 for code in self.present))

    def test_receipt(self):
        r = self.ws.receipt("on")
        em = r["emotion"]
        cells = Counter(ea.code_key(spec_code(emotion)) for emotion, _, _ in EMO_SPECS)
        self.assertEqual(em["lines_by_cell"], {key: cells.get(key, 0) for key in ea.COUNT_KEYS})
        self.assertEqual(em["lines_by_status"], dict({s: 0 for s in ea.EMOTION_STATUSES}, ok=12))
        self.assertEqual(em["unusable_line_index"], {s: [] for s in ea.EMOTION_STATUSES if s != ea.OK})
        self.assertEqual(em["events"], {"laugh:1": 1, "laugh:2": 1, "laugh:3": 1, "sob": 3, "gasp": 1, "shout": 2})
        self.assertEqual((em["lines_with_events"], em["escaped_bracket_line_index"]), (7, [7]))
        styles = [tuple(style) for _, style in fakes.CLEAN_CASES]
        self.assertEqual(em["carrier"]["joy:1"], [statistics.median(axis) for axis in zip(styles[1], styles[8])])
        self.assertEqual(em["carrier"]["anger:3"], list(styles[4]))
        self.assertIsNone(em["carrier"]["anger:1"])
        self.assertEqual((em["whitelist"], em["init"], em["freeze_style_adapter"]), ([], None, False))
        self.assertEqual(em["norm_bound_ratio_by_level"], {"none": 0.5, "1": 0.5, "2": 0.6, "3": 0.7})
        for epoch in r["epochs"]:
            self.assertEqual(epoch["emotion"]["samples_by_cell"], em["lines_by_cell"])  # one epoch sees every line once
            self.assertEqual(epoch["emotion"]["norm_samples"], 8)
        self.assertIn("emotion rows over level bound", self.on[1].printed[-1])

    def test_sidecar_is_bound_to_each_checkpoint_and_its_style_adapter(self):
        r = self.ws.receipt("on")
        for epoch in (0, 1):
            ckpt = self.ws.checkpoint("on", epoch)
            adapter, sidecar = ea.load_emotion_adapter(ckpt)
            _, style_sidecar = sa.load_style_adapter(ckpt)
            ea.verify_emotion_binding(sidecar, style_sidecar)
            self.assertEqual(sa.verify_checkpoint(ckpt, sidecar), ["model.safetensors"])
            self.assertEqual(r["checkpoints"][epoch]["emotion_adapter_sha256"], sidecar["weights_sha256"])
            self.assertEqual(sidecar["training_counts"], r["emotion"]["lines_by_cell"])
            self.assertEqual((sidecar["carrier"], sidecar["events"]), (r["emotion"]["carrier"], r["emotion"]["events"]))
            self.assertEqual((sidecar["run"]["epoch"], sidecar["whitelist"]), (epoch, []))
        self.assertTrue(torch.equal(adapter.weight, self.on[0]["emotion_adapter"].weight))
        _, sidecar0 = ea.load_emotion_adapter(self.ws.checkpoint("on", 0))
        with self.assertRaisesRegex(ValueError, "wrong checkpoint"):  # epoch-0 adapter, epoch-1 weights
            sa.verify_checkpoint(self.ws.checkpoint("on", 1), sidecar0)

    def test_the_level_penalty_switches_on_above_the_bound(self):
        ws = workspace(self)
        _, acc = fakes.run_train(G6_SFT, ws.argv("big", self.jsonl, "--emotion_adapter", "--emotion_lr", "5.0", epochs=2))
        e0, e1 = [epoch["emotion"] for epoch in ws.receipt("big")["epochs"]]
        self.assertEqual((e0["norm_over_bound_samples"], e0["penalty_max"]), (0, 0.0))  # the table is still zero
        self.assertGreater(e1["norm_over_bound_samples"], 0)
        self.assertLessEqual(e1["norm_over_bound_samples"], 8)  # emotion rows only
        self.assertGreater(e1["penalty_mean"], 0.0)
        self.assertGreater(e1["norm_ratio_max_by_level"]["3"], 0.7)
        _, acc0 = fakes.run_train(G6_SFT, ws.argv("big0", self.jsonl, "--emotion_adapter", "--emotion_lr", "5.0",
                                                  "--emotion_penalty_coef", "0", epochs=2))
        for a, b in zip(acc.backward_losses[:4], acc0.backward_losses[:4]):
            self.assertTrue(torch.equal(a, b))
        pairs = list(zip(acc.backward_losses[4:], acc0.backward_losses[4:]))
        self.assertTrue(all(a.item() >= b.item() for a, b in pairs))  # the penalty is part of the optimised loss
        self.assertTrue(any(a.item() > b.item() for a, b in pairs))


class EmotionRefusalTest(unittest.TestCase):
    @staticmethod
    def bad_lines():
        lines = make_emotion_lines()
        lines[3]["emotion"] = {"category": "rage", "level": 1}
        lines[5]["emotion"] = {"category": "none", "level": 2}
        lines[8]["emotion"] = {"category": "joy", "level": 7}
        lines[9]["emotion"] = {"category": "sad", "level": 1}  # its sob markers need sad >= 2
        return lines

    def test_unusable_emotion_labels_refuse_before_the_model_loads(self):
        ws = workspace(self)
        jsonl = ws.corpus("bad", self.bad_lines())
        calls = len(fakes.FakeQwen3TTSModel.calls)
        with self.assertLogs("g6.style", level="WARNING") as cm:
            with self.assertRaises(SystemExit) as ex:
                fakes.run_train(G6_SFT, ws.argv("bad", jsonl, "--emotion_adapter"))
        self.assertEqual(ex.exception.code, ea.EXIT_UNUSABLE_EMOTION_LABELS)
        self.assertEqual(len(fakes.FakeQwen3TTSModel.calls), calls)  # nothing was loaded
        r = ws.receipt("bad")
        self.assertEqual((r["outcome"], r["exit_code"]), ("refused_unusable_emotion_labels", 8))
        self.assertEqual(r["emotion"]["unusable_line_index"],
                         {"malformed": [], "unknown_category": [3], "out_of_range": [8], "level_for_none": [5], "bad_events": [9]})
        self.assertIn("--allow_emotion_none_fallback", r["message"])
        self.assertEqual((r["epochs"], r["checkpoints"]), ([], []))
        self.assertFalse(os.path.exists(ws.checkpoint("bad")))
        log = "\n".join(cm.output)
        for index in (3, 5, 8, 9):
            self.assertIn("at line index %d: unusable label" % index, log)
        self.assertNotIn("hello", log)
        self.assertNotIn("rage", log)

    def test_fallback_trains_them_as_plain_none_lines(self):
        ws = workspace(self)
        jsonl = ws.corpus("bad", self.bad_lines())
        texts = []
        tokenize = fakes.FakeProcessor.__call__

        def recording(processor, text, **kwargs):
            texts.append(text)
            return tokenize(processor, text, **kwargs)

        with mock.patch.object(fakes.FakeProcessor, "__call__", recording):
            fakes.run_train(G6_SFT, ws.argv("fallback", jsonl, "--emotion_adapter", "--allow_emotion_none_fallback"))
        r = ws.receipt("fallback")
        self.assertEqual(r["outcome"], "completed")
        self.assertEqual(r["emotion"]["lines_by_status"],
                         {"ok": 8, "malformed": 0, "unknown_category": 1, "out_of_range": 1, "level_for_none": 1, "bad_events": 1})
        self.assertEqual(r["emotion"]["lines_by_cell"]["none"], 6)  # lines 0, 3, 5 and 10 were none already
        self.assertEqual(r["epochs"][0]["emotion"]["samples_by_cell"]["none"], 6)
        joined = "\n".join(texts)
        self.assertIn("line 9 hello", joined)  # the sad-1 line lost its sob markers
        self.assertIn("line 5 hello", joined)  # the level-for-none line lost its laugh
        self.assertNotIn("[笑]line 5", joined)
        self.assertIn("li[抽泣]ne 2 hello", joined)  # usable lines keep theirs
        self.assertEqual(r["emotion"]["events"]["sob"], 1)

    def test_emotion_options_need_the_flag_and_the_style_adapter(self):
        ws = workspace(self)
        jsonl = ws.corpus("clean", fakes.make_lines(fakes.CLEAN_CASES))
        cases = (
            ("--emotion_lr", "0.5"),
            ("--emotion_penalty_coef", "2"),
            ("--allow_emotion_none_fallback",),
            ("--init_style_adapter", ws.model_dir),
            ("--freeze_style_adapter",),
            ("--emotion_adapter", "--no_style_adapter"),
            ("--emotion_adapter", "--freeze_style_adapter"),
        )
        for extra in cases:
            with self.subTest(extra=extra):
                calls = len(fakes.FakeQwen3TTSModel.calls)
                with self.assertRaises(SystemExit) as ex, contextlib.redirect_stderr(io.StringIO()):
                    fakes.run_train(G6_SFT, ws.argv("x", jsonl, *extra))
                self.assertEqual(ex.exception.code, 2)
                self.assertEqual(len(fakes.FakeQwen3TTSModel.calls), calls)
                self.assertFalse(os.path.exists(ws.out("x")))


class T3ContinuationTest(unittest.TestCase):
    """T3 (two checkpoints): the emotion checkpoint continues the first student; --init_model_path and
    --init_style_adapter both name its checkpoint directory.  A custom_voice checkpoint has no speaker encoder in
    qwen_tts (checkpoint_loader mimics that), so its row 3000 is the speaker of every line."""

    @classmethod
    def setUpClass(cls):
        cls.ws = Workspace()
        first_jsonl = cls.ws.corpus("first", fakes.make_lines(fakes.CLEAN_CASES))
        fakes.run_train(G6_SFT, cls.ws.argv("first", first_jsonl, "--style_lr", "0.05", "--save_fp32_last", epochs=2))
        cls.first = cls.ws.checkpoint("first", 1)
        cls.first_adapter, cls.first_sidecar = sa.load_style_adapter(cls.first)
        cls.first_row = load_file(os.path.join(cls.first, "model.safetensors"))["talker.model.codec_embedding.weight"][3000]
        cls.emo_jsonl = cls.ws.corpus("emo", make_emotion_lines())
        cls.none_jsonl = cls.ws.corpus("none", make_emotion_lines(NONE_SPECS))

    @classmethod
    def tearDownClass(cls):
        cls.ws.tmp.cleanup()

    def t3_argv(self, out, jsonl, *extra, epochs=1, init=None):
        init = init or self.first
        return self.ws.argv(out, jsonl, "--emotion_adapter", "--init_style_adapter", init, *extra, epochs=epochs, init=init)

    def test_the_first_student_is_non_trivial(self):
        self.assertGreater(self.first_adapter.fc2.weight.abs().max().item(), 0.0)  # its style adapter has learned
        self.assertTrue(os.path.isfile(os.path.join(self.first, sa.CHECKPOINT_FP32_FILE)))
        self.assertEqual(read_json(os.path.join(self.first, "config.json"))["tts_model_type"], "custom_voice")

    def test_all_none_t3_is_the_plain_continuation_of_the_first_student(self):
        row = self.first_row.float()
        adapter = self.first_adapter
        with checkpoint_loader():
            t3_result, t3_acc = fakes.run_train(G6_SFT, self.t3_argv("t3-none", self.none_jsonl, epochs=2))

        def speaker(module, mels):
            return row.unsqueeze(0).expand(mels.shape[0], -1).clone()

        with checkpoint_loader(keep_speaker_encoder=True), mock.patch.object(fakes.TinySpeakerEncoder, "forward", speaker), \
                mock.patch.object(G6_SFT, "build_style_adapter", lambda d, seed=0, pin_origin=True: copy.deepcopy(adapter)):
            _, ref_acc = fakes.run_train(G6_SFT, self.ws.argv("ref-none", self.none_jsonl, epochs=2, init=self.first))
        for a, b in zip(ref_acc.backward_losses, t3_acc.backward_losses):
            self.assertTrue(torch.equal(a, b), (a.item(), b.item()))
        self.assertEqual((len(ref_acc.backward_losses), len(ref_acc.clip_calls), len(t3_acc.clip_calls)), (8, 4, 6))
        for update in (0, 1):
            ref_base, t3_base = ref_acc.clip_calls[2 * update], t3_acc.clip_calls[3 * update]
            self.assertGreater(assert_same_grads(self, ref_base[: len(t3_base)], t3_base), 20)
            self.assertTrue(all(g is None for g in ref_base[len(t3_base):]))  # the reference's unused speaker encoder
            assert_same_grads(self, ref_acc.clip_calls[2 * update + 1], t3_acc.clip_calls[3 * update + 1])
        for a, b in zip(ref_acc.snapshots, t3_acc.snapshots):
            self.assertFalse(any(k.startswith("speaker_encoder") for k in b))
            assert_same_tensors(self, a, b, keys=list(b))
        for epoch in (0, 1):
            ref, t3 = self.ws.checkpoint("ref-none", epoch), self.ws.checkpoint("t3-none", epoch)
            for name in ("model.safetensors", "config.json", sa.ADAPTER_WEIGHTS, sa.ADAPTER_SIDECAR):
                self.assertEqual(read_bytes(os.path.join(ref, name)), read_bytes(os.path.join(t3, name)), name)
            saved = load_file(os.path.join(t3, "model.safetensors"))["talker.model.codec_embedding.weight"][3000]
            self.assertTrue(torch.equal(saved, self.first_row))  # both checkpoints share row 3000 exactly
            # The G6 path keeps the first student's FP32 copy that copytree brought along; T3 removes it.
            self.assertTrue(os.path.isfile(os.path.join(ref, sa.CHECKPOINT_FP32_FILE)))
            self.assertFalse(os.path.isfile(os.path.join(t3, sa.CHECKPOINT_FP32_FILE)))
        self.assertTrue(torch.equal(t3_result["emotion_adapter"].weight, torch.zeros(15, D)))

    def test_frozen_style_adapter_lineage_and_bindings(self):
        with checkpoint_loader():
            result, acc = fakes.run_train(G6_SFT, self.t3_argv("t3-freeze", self.emo_jsonl, "--freeze_style_adapter",
                                                               "--save_fp32_last", epochs=2))
        for key, value in self.first_adapter.state_dict().items():
            self.assertTrue(torch.equal(result["style_adapter"].state_dict()[key], value), key)
        self.assertTrue(all(g is None for g in acc.clip_calls[1] + acc.clip_calls[4]))  # no gradient for the frozen adapter
        self.assertGreater(result["emotion_adapter"].weight.abs().sum().item(), 0.0)
        r = self.ws.receipt("t3-freeze")
        self.assertEqual((r["outcome"], r["emotion"]["speaker_embedding_source"]), ("completed", "init_checkpoint_row3000"))
        self.assertTrue(r["emotion"]["freeze_style_adapter"])
        for epoch in (0, 1):
            ckpt = self.ws.checkpoint("t3-freeze", epoch)
            _, style_sidecar = sa.load_style_adapter(ckpt)
            emotion, emotion_sidecar = ea.load_emotion_adapter(ckpt)
            ea.verify_emotion_binding(emotion_sidecar, style_sidecar)
            self.assertEqual(style_sidecar["weights_sha256"], self.first_sidecar["weights_sha256"])  # the same adapter file
            self.assertEqual(style_sidecar["speaker_row"]["sha256"], self.first_sidecar["speaker_row"]["sha256"])  # row 3000
            init = emotion_sidecar["init"]
            self.assertEqual(init, r["emotion"]["init"])
            self.assertEqual((init["style_adapter_sha256"], init["checkpoint"]), (self.first_sidecar["weights_sha256"],
                                                                                  self.first_sidecar["checkpoint"]))
            self.assertEqual((init["style_adapter_dir"], init["alignment"]), (os.path.abspath(self.first), "inference"))
            fp32 = epoch == 1  # only this run's final epoch has an FP32 copy (the first student's was not kept)
            self.assertEqual(os.path.isfile(os.path.join(ckpt, sa.CHECKPOINT_FP32_FILE)), fp32)
            verified = ["model.safetensors"] + (["model.fp32.safetensors"] if fp32 else [])
            self.assertEqual(sa.verify_checkpoint(ckpt, emotion_sidecar, include_fp32=True), verified)
            self.assertEqual(sa.verify_checkpoint(ckpt, style_sidecar, include_fp32=True), verified)
        self.assertTrue(torch.equal(emotion.weight, result["emotion_adapter"].weight))

    def test_init_style_adapter_refusals_before_the_model_loads(self):
        tampered = os.path.join(self.ws.root, "tampered")
        shutil.copytree(self.first, tampered)
        with open(os.path.join(tampered, "model.safetensors"), "ab") as f:
            f.write(b"!")
        cases = (
            ("tampered", self.t3_argv("r-tampered", self.emo_jsonl, init=tampered), "wrong checkpoint"),
            ("base_init", self.ws.argv("r-base", self.emo_jsonl, "--emotion_adapter", "--init_style_adapter", self.first),
             "wrong checkpoint"),  # --init_model_path is the base, not the first student
            ("missing", self.ws.argv("r-missing", self.emo_jsonl, "--emotion_adapter", "--init_style_adapter",
                                     os.path.join(self.ws.root, "nowhere"), init=self.first), "FileNotFoundError"),
            ("pin_origin", self.t3_argv("r-pin", self.emo_jsonl, "--no-style_pin_origin"), "pin_origin"),
            ("alignment", self.t3_argv("r-align", self.emo_jsonl, "--alignment", "official"), "alignment"),
        )
        for name, argv, text in cases:
            with self.subTest(case=name):
                calls = len(fakes.FakeQwen3TTSModel.calls)
                with self.assertLogs("g6.style", level="ERROR"):
                    with self.assertRaises(SystemExit) as ex:
                        with checkpoint_loader():
                            fakes.run_train(G6_SFT, argv)
                self.assertEqual(ex.exception.code, ea.EXIT_INIT_STYLE_ADAPTER)
                self.assertEqual(len(fakes.FakeQwen3TTSModel.calls), calls)  # refused before the model load
                r = read_json(os.path.join(argv[argv.index("--output_model_path") + 1], "g6_run_receipt.json"))
                self.assertEqual((r["outcome"], r["exit_code"]), ("refused_init_style_adapter", 9))
                self.assertIn(text, r["message"])

    def test_a_loaded_model_that_is_not_the_checkpoint_is_refused(self):
        calls = len(fakes.FakeQwen3TTSModel.calls)
        with self.assertLogs("g6.style", level="ERROR"):
            with self.assertRaises(SystemExit) as ex:  # the plain stand-in loader ignores the checkpoint's weights
                fakes.run_train(G6_SFT, self.t3_argv("r-row", self.emo_jsonl))
        self.assertEqual(ex.exception.code, ea.EXIT_INIT_STYLE_ADAPTER)
        self.assertEqual(len(fakes.FakeQwen3TTSModel.calls), calls + 1)
        r = self.ws.receipt("r-row")
        self.assertEqual(r["outcome"], "refused_init_style_adapter")
        self.assertIn("does not match", r["message"])
        self.assertFalse(os.path.exists(self.ws.checkpoint("r-row")))


if __name__ == "__main__":
    unittest.main()
