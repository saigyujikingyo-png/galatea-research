"""Bounded synthetic tests: kernel class zero steps, consumer class three once.

Run the two classes separately. Never rerun the consumer after training without
fresh authorization; its output and failed evidence deliberately remain on disk.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import torch

import fp32_absorption as core
import fp32_absorption_reference as worker


def reseal(value):
    value["inputDigest"] = worker.original.digest({k: v for k, v in value.items() if k != "inputDigest"})
    return value


def fresh_directory(prefix):
    worker.check_temp()
    return Path(tempfile.mkdtemp(prefix=prefix, dir=os.environ["TEMP"]))


class AbsorptionKernelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        worker.configure_cpu()
        worker.check_temp()

    def test_checkpoint_bytes_preserve_real_dtype_and_signed_zero(self):
        for dtype, width in ((torch.float32, 4), (torch.bfloat16, 2), (torch.uint8, 1)):
            with self.subTest(dtype=dtype):
                source = torch.tensor([[0, 1, 2], [3, 4, 5]], dtype=dtype).T
                record = core.tensor_record(source)
                self.assertEqual(record["bytes"], source.numel() * width)
                self.assertEqual(len(bytes.fromhex(record["data"])), source.numel() * width)
                result = core.restore_tensor(record)
                self.assertEqual(result.dtype, dtype)
                self.assertTrue(torch.equal(source, result))
                self.assertEqual(core.tensor_record(result), record)
                self.assertNotEqual(source.data_ptr(), result.data_ptr())
        for dtype in (torch.float32, torch.bfloat16):
            record = core.tensor_record(torch.tensor(-0., dtype=dtype))
            result = core.restore_tensor(record)
            self.assertEqual(result.ndim, 0)
            self.assertTrue(bool(torch.signbit(result)))

    def test_checkpoint_rejects_forged_dtype_hash_shape_and_nonfinite(self):
        original = core.tensor_record(torch.ones((2, 2), dtype=torch.bfloat16))
        for key, value in (("dtype", "torch.float32"), ("sha256", "0" * 64), ("shape", [4, 2]),
                           ("dtype", "torch.float64"), ("bytes", True)):
            with self.subTest(key=key, value=value):
                record = {**original, key: value}
                with self.assertRaises(ValueError):
                    core.restore_tensor(record)
        for dtype in (torch.float32, torch.bfloat16):
            raw = bytes(torch.tensor([float("inf")], dtype=dtype).view(torch.uint8).tolist())
            record = {"dtype": str(dtype), "shape": [1], "bytes": len(raw),
                      "sha256": hashlib.sha256(raw).hexdigest(), "data": raw.hex()}
            with self.assertRaisesRegex(ValueError, "NONFINITE"):
                core.restore_tensor(record)

    def test_delta_uses_fp32_matmul_explicit_scale_and_separate_storage(self):
        a = torch.tensor([[1., 2.], [-1., 3.]], dtype=torch.float32)
        b = torch.tensor([[2., 1.], [4., -2.]], dtype=torch.float32)
        before = (core.tensor_record(a), core.tensor_record(b))
        delta = core.adapter_delta(a, b, alpha_over_rank=2., scale=.1)
        self.assertTrue(torch.equal(delta, torch.tensor([[1., 7.], [6., 2.]], dtype=torch.float32) * 2 * .1))
        self.assertEqual(delta.dtype, torch.float32)
        delta.zero_()
        self.assertEqual(before, (core.tensor_record(a), core.tensor_record(b)))
        zero = core.adapter_delta(a, b, alpha_over_rank=1., scale=0.)
        metrics = core.increment_metrics(a, a, zero, 16)
        self.assertEqual(metrics["status"], "ZERO_REQUESTED_DELTA")
        self.assertIsNone(metrics["realizedProjection"])
        self.assertIsNone(metrics["relativeL2"])

    def test_fp32_parent_accumulates_below_bf16_ulp_without_reusing_serving(self):
        master0 = torch.ones((2, 2), dtype=torch.float32)
        delta = torch.full_like(master0, .001)
        master, direct = master0.clone(), master0.to(torch.bfloat16)
        parents = []
        for _ in range(16):
            parent = master
            parent_record = core.tensor_record(parent)
            master, serving = core.absorb_fp32(parent, delta)
            self.assertEqual(core.tensor_record(parent), parent_record)
            self.assertNotEqual(master.data_ptr(), parent.data_ptr())
            self.assertEqual(serving.dtype, torch.bfloat16)
            direct = core.accumulate_bf16(direct, delta)
            parents.append(parent)
        self.assertTrue(torch.equal(direct, torch.ones_like(direct)))
        self.assertTrue(torch.all(serving > direct))
        self.assertAlmostEqual(float(master[0, 0]), 1.016, places=5)
        self.assertTrue(torch.equal(serving, master.to(torch.bfloat16)))
        self.assertAlmostEqual(core.increment_metrics(master, master0, delta, 16)["realizedProjection"], 1., places=4)
        self.assertEqual(core.increment_metrics(direct, master0.to(torch.bfloat16), delta, 16)["realizedProjection"], 0.)
        self.assertTrue(torch.equal(master0, torch.ones_like(master0)))

    def test_nonfinite_conversion_wrong_dtype_shape_and_scale_fail_closed(self):
        master = torch.ones((2, 2), dtype=torch.float32)
        before = core.tensor_record(master)
        with self.assertRaises(ValueError):
            core.absorb_fp32(master.to(torch.bfloat16), master)
        with self.assertRaises(ValueError):
            core.absorb_fp32(master, torch.ones((2, 1)))
        with self.assertRaisesRegex(ValueError, "NONFINITE"):
            core.absorb_fp32(torch.full_like(master, 3.e38), torch.full_like(master, 3.e38))
        with self.assertRaisesRegex(ValueError, "NONFINITE"):
            core.absorb_fp32(torch.full_like(master, torch.finfo(torch.float32).max), torch.zeros_like(master))
        for scale in (-.1, float("nan"), True):
            with self.assertRaises(ValueError):
                core.adapter_delta(master, master, alpha_over_rank=1., scale=scale)
        with self.assertRaisesRegex(ValueError, "NONFINITE"):
            core.adapter_delta(torch.full_like(master, 3.e38), master, alpha_over_rank=1., scale=.1)
        self.assertEqual(core.tensor_record(master), before)

    def test_actual_serving_forward_consumes_merged_bf16_matrix(self):
        value = worker.prepare_input("micro")
        template = worker.load_state(value["initialState"])
        before = worker.state_records(template)
        matrix = (template.input_weight + template.old_plastic).to(torch.bfloat16)
        serving = worker.effective_model(template, matrix, torch.bfloat16)
        self.assertTrue(all(p.dtype == torch.bfloat16 and not p.requires_grad for p in serving.parameters()))
        self.assertTrue(torch.equal(serving.input_weight, matrix))
        for parameter in (serving.old_plastic, serving.adapter_a, serving.adapter_b):
            self.assertEqual(int(torch.count_nonzero(parameter)), 0)
        actual = worker.original.completion_logits(serving, [0, 1, 4], [10, 11, 12, 15])
        self.assertEqual(actual.dtype, torch.bfloat16)
        removed = worker.effective_model(template, torch.zeros_like(matrix), torch.bfloat16)
        self.assertFalse(torch.equal(actual, worker.original.completion_logits(removed, [0, 1, 4], [10, 11, 12, 15])))
        self.assertEqual(worker.state_records(template), before)

    def test_new_profile_binds_seed_masks_anchors_and_preserves_old_config(self):
        config_before = copy.deepcopy(worker.original.CONFIG)
        value = worker.prepare_input("micro")
        worker.validate_input(value)
        self.assertEqual(worker.original.CONFIG, config_before)
        self.assertEqual(value["profile"]["seed"], 2026110532)
        self.assertEqual(value["profile"]["updates"], 3)
        self.assertEqual(worker.profile("formal")["updates"], 64)
        self.assertEqual(sum(sum(row["responseMask"]) for row in value["rows"]), 36)
        self.assertEqual(sum(sum(row["ceMask"]) for row in value["rows"]), 12)
        self.assertEqual(sum(sum(row["klMask"]) for row in value["rows"]), 36)
        self.assertNotEqual(value["cycleAnchor"], value["nightAnchor"])
        changed_mask = copy.deepcopy(value)
        row = {k: v for k, v in changed_mask["rows"][0].items() if k != "rowDigest"}
        row["ceMask"][2] = 0
        changed_mask["rows"][0] = worker.original.sealed_row(row)
        with self.assertRaisesRegex(ValueError, "ROW_PROTOCOL"):
            worker.validate_input(reseal(changed_mask))
        changed_initial = copy.deepcopy(value)
        changed_initial["initialState"]["bias"] = core.tensor_record(torch.zeros(16))
        with self.assertRaisesRegex(ValueError, "SEEDED_INITIAL_STATE"):
            worker.validate_input(reseal(changed_initial))
        changed_source = copy.deepcopy(value)
        changed_source["sources"]["fp32_absorption.py"] = "0" * 64
        with self.assertRaisesRegex(ValueError, "FROZEN_PROFILE"):
            worker.validate_input(reseal(changed_source))

    def test_dream_is_generated_from_new_cycle_teacher_without_updates(self):
        value = worker.prepare_input("micro")
        teacher = worker.load_state(value["cycleAnchor"])
        for row in value["rows"][6:]:
            expected = []
            for _ in range(4):
                expected.append(int(teacher(row["teacherPrefixIds"] + expected, False)[-1].argmax()))
            self.assertEqual(row["completionIds"], expected)
        self.assertEqual(worker.state_records(teacher), value["cycleAnchor"])
        self.assertTrue(all(p.grad is None for p in teacher.parameters()))

    def test_output_is_exclusive_and_input_hash_json_and_paths_are_checked(self):
        folder = fresh_directory("fp32-kernel-")
        path = folder / "value.json"
        digest = worker.write_json(path, {"status": "ZERO_OPTIMIZER_UPDATES"})
        self.assertEqual(worker.read_json(path, digest)["status"], "ZERO_OPTIMIZER_UPDATES")
        with self.assertRaises(FileExistsError):
            worker.write_json(path, {})
        with self.assertRaisesRegex(ValueError, "JSON_HASH"):
            worker.read_json(path, "0" * 64)
        duplicate = folder / "duplicate.json"
        duplicate.write_bytes(b'{"a":1,"a":2}')
        with self.assertRaisesRegex(ValueError, "DUPLICATE_JSON_KEY"):
            worker.read_json(duplicate)
        with self.assertRaises(ValueError):
            worker.external_path(worker.SOURCE_ROOT / "runtime")
        with self.assertRaises(ValueError):
            worker.external_path("relative-output")
        if os.name == "nt":
            with self.assertRaises(ValueError):
                worker.external_path("C:/synthetic-output")


class AbsorptionConsumerTests(unittest.TestCase):
    """Exactly one three-update run; prepare/reload are separate OS processes."""

    def test_single_micro_training_absorbs_serves_and_reloads_in_fresh_process(self):
        worker.configure_cpu()
        folder = fresh_directory("fp32-consumer-")
        source = str(Path(worker.__file__).resolve())
        observed = []

        def invoke(name, arguments):
            process = subprocess.run([sys.executable, "-I", "-B", source, *arguments], cwd=folder,
                                     env=os.environ.copy(), capture_output=True, timeout=90, check=False)
            (folder / (name + ".stdout.log")).write_bytes(process.stdout)
            (folder / (name + ".stderr.log")).write_bytes(process.stderr)
            observed.append({"command": name, "exitCode": process.returncode})
            self.assertEqual(process.returncode, 0, process.stderr.decode("utf-8", errors="replace"))
            return json.loads(process.stdout)

        frozen = folder / "input.json"
        prepared = invoke("prepare", ["prepare", "--profile", "micro", "--output", str(frozen)])
        input_hash = hashlib.sha256(frozen.read_bytes()).hexdigest()
        self.assertEqual(prepared["inputSha256"], input_hash)
        output = folder / "run"
        executed = invoke("run", ["run", "--input", str(frozen), "--input-sha256", input_hash, "--output", str(output)])
        self.assertEqual(executed["optimizerUpdates"], 3)
        receipt_path = output / "receipt.json"
        receipt_hash = hashlib.sha256(receipt_path.read_bytes()).hexdigest()
        receipt = worker.read_json(receipt_path, receipt_hash)
        self.assertEqual(receipt["numericalAbsorptions"], 16)
        self.assertEqual(receipt["trainingRuns"], 1)
        self.assertEqual((receipt["responseExposures"], receipt["ceExposures"], receipt["klExposures"]), (108, 36, 108))
        self.assertEqual(receipt["qualityDecision"], "NOT_EVALUATED")
        self.assertEqual(receipt["auditScope"], "SYNTHETIC_OVERLAP_NOT_HOLDOUT")
        self.assertEqual(receipt["originalTrainAdapter"], "NOT_CONNECTED")
        self.assertFalse(receipt["cudaInitialized"])
        self.assertEqual(set(receipt["measurements"]), {"1", "2", "4", "8", "16"})
        for result in [receipt["baseline"], *(r["forward"] for r in receipt["measurements"].values())]:
            for branch, metrics in result.items():
                self.assertEqual(metrics["tokens"], 48)
                self.assertEqual(metrics["forwardDtype"], "torch.float32" if branch == "master" else "torch.bfloat16")
                self.assertEqual(metrics["direction"], "CANDIDATE_TO_ANCHOR")
                self.assertTrue(all(math.isfinite(metrics[key]) for key in ("ce", "cycleKL", "nightKL")))
        saved = worker.read_json(output / "pre-absorption.json", receipt["files"]["pre-absorption.json"])
        self.assertEqual(saved["cursor"], 3)
        self.assertEqual(len(saved["history"]), 3)
        self.assertTrue(any(row["gradientL1"] > 0 for row in saved["history"]))
        value = worker.read_json(frozen, input_hash)
        self.assertNotEqual(saved["student"]["adapter_b"], value["initialState"]["adapter_b"])
        for name in worker.SHAPES:
            if name not in ("adapter_a", "adapter_b"):
                self.assertEqual(saved["student"][name], value["initialState"][name])
        reloaded = invoke("reload", ["reload", "--run", str(output), "--receipt-sha256", receipt_hash,
                                    "--output", str(folder / "reload.json")])
        self.assertEqual(reloaded["status"], "RELOAD_EQUAL")
        self.assertEqual(reloaded["horizons"], [1, 2, 4, 8, 16])
        self.assertEqual((reloaded["optimizerUpdatesExecuted"], reloaded["absorptionsExecuted"]), (0, 0))
        self.assertEqual(hashlib.sha256(receipt_path.read_bytes()).hexdigest(), receipt_hash)
        worker.write_json(folder / "test-result.json", {"status": "PASS", "commands": observed,
                          "optimizerUpdatesExecutedTotal": 3, "receiptSha256": receipt_hash,
                          "formal64": "NOT_RUN", "realModel": "NOT_RUN", "evidenceRetained": True})
        print(json.dumps({"microEvidence": str(folder), "optimizerUpdatesExecutedTotal": 3}))


if __name__ == "__main__":
    unittest.main()
