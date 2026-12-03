# SPDX-License-Identifier: Apache-2.0
"""CPU tensor/actual patched-method tests. Set fixed source root explicitly for overlay tests."""
from __future__ import annotations
import ast
import importlib.util
import hashlib
import pickle
import sys
from copy import copy
from dataclasses import dataclass
import os
from pathlib import Path
from types import SimpleNamespace, ModuleType
import tempfile
import unittest
import torch

HERE = Path(__file__).resolve().parent
def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module
helper = load("response_preparation_local", HERE / "response_preparation.py")
patcher = load("response_preparation_patcher", HERE / "patch_vllm.py")
KEY = "synthetic-service-model-template-sampling-grammar"

def extra(values):
    return {"response_preparation_version": 1, "response_preparation_tokens": list(values),
            "response_preparation_target_key": KEY}

class TensorTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.device = torch.device(os.environ.get("PREPARATION_TEST_DEVICE", "cpu"))
        self.p = helper.ResponsePreparation(4, 5, 100, KEY, self.device)
        self.rows = torch.full((4, 128), -1, dtype=torch.int64, device=self.device)
        self.prompt = torch.tensor([2, 4, 6, 8], device=self.device)
        self.total = self.prompt.clone()
    def set_output(self, slot, values):
        begin = int(self.prompt[slot])
        self.rows[slot, begin:begin + len(values)] = torch.tensor(values, device=self.device)
        self.total[slot] = begin + len(values)
    def prep(self, slots, sampled=None):
        ids = torch.tensor(slots, device=self.device)
        self.p.prepare(self.rows, self.total, self.prompt, ids,
                       torch.tensor(sampled or [1] * len(slots), device=self.device))
        return ids
    def chosen(self, ids, step=0, original=91):
        return self.p.choose(torch.full((len(ids),), original, device=self.device), ids,
                             torch.tensor(step, device=self.device)).tolist()
    def test_flat_request_validation_and_vocab(self):
        valid = extra(range(64))
        self.assertEqual(helper.parse_proposal(valid, KEY, 100), list(range(64)))
        for bad in [None, {}, extra([]), extra(range(65)), extra([True]), extra([1.0]),
                    extra([-1]), extra([100]), {**valid, "response_preparation_target_key": "other"},
                    {**valid, "response_preparation_version": True}]:
            self.assertEqual(helper.parse_proposal(bad, KEY, 100), [])
    def test_reordered_batch_maps_by_request_slot_not_row(self):
        self.p.add(0, extra(range(10, 30))); self.p.add(2, extra(range(40, 60)))
        self.set_output(0, [10]); self.set_output(2, [40, 41])
        ids = self.prep([2, 0])
        self.assertEqual(self.chosen(ids), [42, 11])
        self.assertEqual(self.chosen(ids, 4), [46, 15])
        self.assertEqual(self.chosen(self.prep([0, 2])), [11, 42])
    def test_device_step_and_reordered_int32_slots_read_each_current_block(self):
        self.p.blocks[0] = torch.tensor([11, 12, 13, 14, 15], device=self.device)
        self.p.blocks[2] = torch.tensor([41, 42, 43, 44, 45], device=self.device)
        ids = torch.tensor([2, 0, 3], dtype=torch.int32, device=self.device)
        step = torch.tensor(0, dtype=torch.int32, device=self.device)
        original = torch.tensor([91, 92, 93], device=self.device)
        for offset in range(5):
            step.fill_(offset)
            self.assertEqual(self.p.choose(original, ids, step).tolist(),
                             [41 + offset, 11 + offset, 93])
        ids.copy_(torch.tensor([0, 3, 2], dtype=torch.int32, device=self.device))
        self.p.blocks[2].fill_(-1)
        step.fill_(1)
        self.assertEqual(self.p.choose(original, ids, step).tolist(), [12, 92, 93])

    def test_graph_padding_minus_one_preserves_original_last_row_indexing(self):
        self.p.blocks[3] = torch.tensor([71, 72, 73, 74, 75], device=self.device)
        ids = torch.tensor([-1, 0, -1], dtype=torch.int32, device=self.device)
        for offset in range(5):
            self.assertEqual(self.chosen(ids, offset), [71 + offset, 91, 71 + offset])
        self.p.reset_blocks()
        self.assertEqual(self.chosen(ids, 4), [91, 91, 91])

    def test_slot_reuse_missing_or_wrong_request_has_no_old_branch(self):
        self.p.add(0, extra(range(10, 20))); self.set_output(0, [10])
        self.assertEqual(self.chosen(self.prep([0])), [11])
        self.p.clear(0)
        self.p.add(0, None)
        self.assertEqual(self.chosen(self.prep([0])), [91])
        self.p.add(0, {**extra(range(10, 20)), "response_preparation_target_key": "other"})
        self.assertEqual(self.chosen(self.prep([0])), [91])
    def test_mismatch_cannot_restart_on_a_later_matching_suffix(self):
        self.p.add(1, extra(range(10, 30)))
        self.set_output(1, [10, 55]); self.assertEqual(self.chosen(self.prep([1])), [91])
        self.set_output(1, [10, 55, 10, 11]); self.assertEqual(self.chosen(self.prep([1])), [91])
    def test_actual_partial_rejection_and_bonus_define_next_position(self):
        self.p.add(0, extra(range(10, 40))); self.set_output(0, [10])
        self.assertEqual(self.chosen(self.prep([0])), [11])
        self.set_output(0, [10, 11, 12, 55])  # target accepts two, rejects one and samples a correction
        self.assertEqual(self.chosen(self.prep([0], [3])), [91])
        self.set_output(0, list(range(10, 17)))  # accepted five + independently matching bonus
        self.assertEqual(self.chosen(self.prep([0], [6])), [17])
    def test_two_full_blocks_then_short_remainder_falls_back_as_whole_block(self):
        self.p.add(0, extra(range(10, 26)))
        self.set_output(0, [10]); self.assertEqual(self.chosen(self.prep([0]), 4), [15])
        self.set_output(0, list(range(10, 16))); self.assertEqual(self.chosen(self.prep([0]), 4), [20])
        self.set_output(0, list(range(10, 23))); self.assertEqual(self.chosen(self.prep([0])), [91])
    def test_no_candidate_during_partial_prefill_or_zero_output(self):
        self.p.add(0, extra(range(10, 30)))
        self.assertEqual(self.chosen(self.prep([0], [0])), [91])
        self.set_output(0, [10])
        self.assertEqual(self.chosen(self.prep([0], [0])), [91])
    def test_dummy_reset_does_not_destroy_the_request_proposal(self):
        self.p.add(0, extra(range(10, 30))); self.set_output(0, [10])
        ids = self.prep([0]); self.assertEqual(self.chosen(ids), [11])
        self.p.reset_blocks(); self.assertEqual(self.chosen(ids), [91])
        self.assertEqual(self.chosen(self.prep([0])), [11])
    def test_long_target_output_cannot_wrap_around_proposal(self):
        self.p.add(0, extra(range(64))); self.set_output(0, list(range(64)) + [1])
        self.assertEqual(self.chosen(self.prep([0])), [91])
    def test_point_mass_rejection_preserves_filtered_target_distribution(self):
        for p, d in [([.6, .3, .1], 0), ([0., .75, .25], 0), ([.2, 0., .8], 1)]:
            # Enumerate acceptance and residual events independently.
            accepted = p[d]
            residual = [0. if i == d else value / (1. - accepted) for i, value in enumerate(p)]
            marginal = [(accepted if i == d else 0.) + (1. - accepted) * residual[i] for i in range(3)]
            for actual, expected in zip(marginal, p):
                self.assertAlmostEqual(actual, expected)
        self.assertAlmostEqual(.6 + .4 * .6, .84)  # Wrong residual rule would change the distribution.

class PatchedSourceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        value = os.environ.get("VLLM_FIXED_SOURCE_ROOT")
        if not value:
            raise unittest.SkipTest("VLLM_FIXED_SOURCE_ROOT not provided; upstream method integration unrun")
        cls.source = Path(value)
        cls.owned = tempfile.TemporaryDirectory(prefix="response-preparation-overlay-")
        cls.output = Path(cls.owned.name) / "overlay"
        cls.r5_scheduler = Path(os.environ["VLLM_R5_SCHEDULER"])
        cls.pins = patcher.materialize(cls.source, cls.output, cls.r5_scheduler)
        output_source = Path(os.environ["VLLM_OUTPUT_SOURCE"])
        data = output_source.read_bytes()
        if hashlib.sha256(data).hexdigest() != "2a3454c78ba1e7ffcb96cb2839cea900a662829d495ed3d411a731aaccc1ba00":
            raise ValueError("fixed NewRequestData source SHA mismatch")
        # Execute the actual fixed dataclass/classmethod; no vLLM runtime or model imports.
        node = next(n for n in ast.parse(data.decode("utf-8")).body
                    if isinstance(n, ast.ClassDef) and n.name == "NewRequestData")
        cls.packet_module = ModuleType("fixed_new_request_data_test")
        sys.modules[cls.packet_module.__name__] = cls.packet_module
        cls.packet_module.__dict__.update(dataclass=dataclass,
            strip_covered_mm_data=lambda values, _covered, **_kw: values)
        unit = ast.Module(body=[ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0), node], type_ignores=[])
        exec(compile(ast.fix_missing_locations(unit), str(output_source), "exec"), cls.packet_module.__dict__)
        cls.packet_class = cls.packet_module.NewRequestData
    @classmethod
    def tearDownClass(cls):
        cls.owned.cleanup()
        sys.modules.pop(cls.packet_module.__name__, None)
    def sampler(self, patched=True):
        path = self.output / "vllm/v1/worker/gpu/spec_decode/speculator.py" if patched else self.source / "vllm__v1__worker__gpu__spec_decode__speculator.py"
        parsed = ast.parse(path.read_text(encoding="utf-8"))
        method = next(n for n in ast.walk(parsed) if isinstance(n, ast.FunctionDef) and n.name == "sample_draft")
        # Run the actual selected method with a tiny deterministic draft model, not a second implementation.
        unit = ast.Module(body=[method], type_ignores=[])
        namespace = {"torch": torch}
        exec(compile(ast.fix_missing_locations(unit), str(path), "exec"), namespace)
        return namespace["sample_draft"]
    def test_actual_patched_sampler_both_returns_and_disabled_baseline(self):
        p = helper.ResponsePreparation(4, 5, 100, KEY, torch.device("cpu"))
        p.blocks[2] = torch.tensor([7, 8, 9, 10, 11])
        ids = torch.tensor([2, 0]); logits = torch.tensor([[1., 9., 0.], [1., 0., 9.]])
        for fast in [False, True]:
            obj = SimpleNamespace(response_preparation=p, use_local_argmax_reduction=fast,
                get_draft_top_tokens=lambda _h, _s: logits.argmax(dim=-1),
                compute_draft_logits=lambda _h, _s: logits,
                _maybe_predict_acceptance=lambda *_: None)
            args = (obj, torch.zeros(2, 1), torch.zeros(2, dtype=torch.int64), ids,
                    torch.ones(4), torch.zeros(4), torch.tensor(1), None)
            self.assertEqual(self.sampler()(*args).tolist(), [8, 2])
            self.assertEqual(self.sampler(False)(*args).tolist(), [1, 2])
            obj.response_preparation = None
            self.assertTrue(torch.equal(self.sampler()(*args), self.sampler(False)(*args)))
    def test_only_four_overlay_sources_and_fixed_sampler_unchanged(self):
        self.assertEqual(len(self.pins), 4)
        before_path = self.source / "vllm__v1__worker__gpu__model_runner.py"
        after_path = self.output / "vllm/v1/worker/gpu/model_runner.py"
        def function(path, name):
            tree = ast.parse(path.read_text(encoding="utf-8"))
            return ast.dump(next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == name))
        self.assertEqual(function(before_path, "sample"), function(after_path, "sample"))
        self.assertEqual(function(before_path, "postprocess_num_computed_tokens"), function(after_path, "postprocess_num_computed_tokens"))

    def scheduler_assembly(self, patched=True):
        path = self.output / "vllm/v1/core/sched/scheduler.py" if patched else self.r5_scheduler
        parsed = ast.parse(path.read_text(encoding="utf-8"))
        candidates = [
            n for n in ast.walk(parsed) if isinstance(n, ast.If)
            and ast.unparse(n.test) == "self.use_v2_model_runner"
            and any(isinstance(a, ast.Name) and a.id == "new_reqs_data" for a in ast.walk(n))
        ]
        self.assertEqual(len(candidates), 1)
        unit = ast.parse("def assemble(self, scheduled_new_reqs, scheduled_resumed_reqs, req_to_new_blocks):\n    pass\n")
        unit.body[0].body = [candidates[0], ast.Return(value=ast.Name(id="new_reqs_data", ctx=ast.Load()))]
        namespace = {"NewRequestData": self.packet_class, "copy": copy}
        exec(compile(ast.fix_missing_locations(unit), str(path), "exec"), namespace)
        return namespace["assemble"]

    @staticmethod
    def request(extra_args):
        return SimpleNamespace(
            request_id="synthetic-request", prompt_token_ids=[1, 2], _all_token_ids=[1, 2],
            mm_features=[], num_computed_tokens=0, pooling_params=None, lora_request=None,
            prompt_embeds=None, prompt_is_token_ids=None, replay_start=0,
            sampling_params=SimpleNamespace(extra_args=extra_args, temperature=1., top_p=.95,
                                            max_tokens=512, structured_outputs={"grammar": "original"}),
        )

    def assemble(self, request, patched=True, resumed=False, v2=True):
        return self.scheduler_assembly(patched)(
            SimpleNamespace(use_v2_model_runner=v2, model_uses_mrope=False),
            [] if resumed else [request], [request] if resumed else [],
            {request.request_id: SimpleNamespace(get_block_ids=lambda: ([3, 4],))},
        )[0]

    def test_first_packet_preserves_all_sampling_and_serializes_identically_to_two_ranks(self):
        original_extra = {**extra(range(10, 30)), "other_extension": {"kept": True}}
        req = self.request(original_extra)
        params = req.sampling_params
        packet = self.assemble(req)
        self.assertIsNot(packet.sampling_params, params)
        self.assertIsNot(packet.sampling_params.extra_args, original_extra)
        self.assertIsNot(packet.sampling_params.extra_args["response_preparation_tokens"],
                         original_extra["response_preparation_tokens"])
        self.assertEqual(req.sampling_params.extra_args, {"other_extension": {"kept": True}})
        self.assertEqual({k: v for k, v in vars(packet.sampling_params).items() if k != "extra_args"},
                         {k: v for k, v in vars(params).items() if k != "extra_args"})
        wire = pickle.dumps(packet)
        rank0, rank1 = pickle.loads(wire), pickle.loads(wire)
        self.assertEqual(rank0, rank1)
        self.assertEqual(helper.parse_proposal(rank0.sampling_params.extra_args, KEY, 100), list(range(10, 30)))
        self.assertEqual(packet.prefill_token_ids, [1, 2])
        original_extra["response_preparation_tokens"][0] = 99
        self.assertEqual(packet.sampling_params.extra_args["response_preparation_tokens"][0], 10)

    def test_actual_resumed_new_request_cannot_reintroduce_consumed_hint(self):
        for patched in [False, True]:
            req = self.request(extra(range(10, 30)))
            first = self.assemble(req, patched=patched)
            worker = helper.ResponsePreparation(2, 5, 100, KEY, torch.device("cpu"))
            worker.add(0, first.sampling_params.extra_args)
            self.assertEqual(worker.lengths[0].item(), 20)
            worker.clear(0)  # actual runner remove_request calls this on preemption
            resumed = self.assemble(req, patched=patched, resumed=True)
            worker.add(0, resumed.sampling_params.extra_args)
            self.assertEqual(worker.lengths[0].item(), 0 if patched else 20)
        # The unpatched source's 20 is the retained resurrection counterexample.

    def test_no_hint_and_v1_keep_original_packet_identity_and_arguments(self):
        for values in [None, {}, {"other": 3}]:
            req = self.request(values)
            packet = self.assemble(req)
            self.assertIs(packet.sampling_params, req.sampling_params)
            self.assertIs(packet.sampling_params.extra_args, values)
        req = self.request(extra([10, 11]))
        packet = self.assemble(req, v2=False)
        self.assertIs(packet.sampling_params, req.sampling_params)
        self.assertEqual(helper.parse_proposal(req.sampling_params.extra_args, KEY, 100), [10, 11])

    def test_composition_preserves_both_frozen_r5_grammar_fixes(self):
        before = ast.parse(self.r5_scheduler.read_text(encoding="utf-8"))
        after = ast.parse((self.output / "vllm/v1/core/sched/scheduler.py").read_text(encoding="utf-8"))
        for name in ["update_draft_token_ids", "update_draft_token_ids_in_output"]:
            def method(tree):
                return next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == name)
            self.assertEqual(ast.dump(method(before)), ast.dump(method(after)))
        self.assertEqual(hashlib.sha256(self.r5_scheduler.read_bytes()).hexdigest(),
                         "faf1181ae3c2c1294c03ccbe08d63ac65d766b01b16f3cdff893c84e01b52525")

    def test_existing_output_is_never_overwritten(self):
        with self.assertRaises(FileExistsError):
            patcher.materialize(self.source, self.output, self.r5_scheduler)

if __name__ == "__main__":
    unittest.main(verbosity=2)
