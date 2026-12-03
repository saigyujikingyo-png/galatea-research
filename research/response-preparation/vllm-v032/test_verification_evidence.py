# SPDX-License-Identifier: Apache-2.0
"""Request-source attribution on CPU. Fixed-source cases run the upstream methods
with synthetic requests, a no-op copy-stream fixture and an actual pickle round trip.
"""
from __future__ import annotations

import ast
import contextlib
from dataclasses import dataclass, field
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import pickle
import sys
import tempfile
from types import ModuleType, SimpleNamespace as NS
import unittest
from unittest.mock import patch

import torch
from torch.utils._python_dispatch import TorchDispatchMode

HERE = Path(__file__).resolve().parent
def local(name):
    spec = importlib.util.spec_from_file_location(name, HERE / (name + ".py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module

helper, patcher = local("response_preparation"), local("patch_vllm")
KEY = "synthetic-source-test"
RIDS = ["native", "external"]

def prepped():
    p = helper.ResponsePreparation(3, 3, 128, KEY, torch.device("cpu"), evidence=True)
    p.add(2, {"response_preparation_version": 1, "response_preparation_target_key": KEY,
              "response_preparation_tokens": [10, 11, 12, 13]})
    history = torch.full((3, 80), -1, dtype=torch.int64)
    history[2, 2] = 10
    p.prepare(history, torch.tensor([3, 2, 3]), torch.tensor([2, 2, 2]),
              torch.tensor([2, 0]), torch.tensor([1, 1]))
    return p

def batch():
    # The real batch order is reversed after proposing. Row 0 is a bonus input.
    return NS(req_ids=list(RIDS), num_draft_tokens=6, num_draft_tokens_per_req=[3, 3],
              idx_mapping=torch.tensor([0, 2], dtype=torch.int32), cu_num_logits=torch.tensor([0, 4, 8]),
              logits_indices=torch.tensor([5, 6, 7, 8, 0, 1, 2, 3]), positions=torch.tensor([2, 3, 4, 5, 6, 2, 3, 4, 5]),
              input_ids=torch.tensor([10, 11, 12, 13, -1, 30, 21, 22, 23]))

def inputs():
    return torch.tensor([2, 0, -1], dtype=torch.int32)

class SourceTests(unittest.TestCase):
    def test_exact_source_for_equal_token_reorder_padding_and_slot_reuse(self):
        p, slots = prepped(), inputs()
        cols = [p.choose(torch.tensor([11 if i == 0 else 60, 21 + i, 31 + i]), slots, torch.tensor(i))[:2] for i in range(3)]
        p.sources.commit(slots[:2], torch.stack(cols, dim=1))
        before = p.sources.issued.clone()
        p.reset_blocks()
        self.assertTrue(torch.equal(p.sources.issued, before))
        b = batch()
        self.assertEqual(p.sources.verification(b, torch.tensor([2] * 3)).tolist(), [[0]*3, [1, 2, 2]])
        # Neither the negative graph-padding lane nor an identical original MTP token
        # can turn an externally selected token into a native MTP attribution.
        p.add(2, None)
        self.assertEqual(p.sources.verification(b, torch.tensor([2] * 3)).tolist(), [[0]*3, [-1]*3])
        b.input_ids[7] = 75
        self.assertEqual(p.sources.verification(b, torch.tensor([2] * 3)).tolist()[0], [0, -1, 0])
        self.assertEqual(p.sources.verification(b, torch.tensor([3] * 3)).tolist()[0], [-1]*3)

    def test_device_step_and_source_snapshot_do_not_read_a_tensor_scalar_on_host(self):
        class NoScalarRead(TorchDispatchMode):
            def __torch_dispatch__(self, op, types, args=(), kwargs=None):
                if op == torch.ops.aten._local_scalar_dense.default:
                    raise AssertionError("tensor scalar was read by Python")
                return op(*args, **(kwargs or {}))
        p, slots, b = prepped(), inputs(), batch()
        step = torch.tensor(0)
        with NoScalarRead():
            cols = []
            for i in range(3):
                step.fill_(i)
                cols.append(p.choose(torch.tensor([72, 21+i, 101]), slots, step)[:2])
            p.sources.commit(slots[:2], torch.stack(cols, dim=1))
            tags = p.sources.verification(b, torch.tensor([2]*3))
        self.assertEqual(tags.tolist(), [[0]*3, [2]*3])

    def test_missing_stale_truncated_drafts_unsettled_or_aborted_stay_unknown(self):
        for rows, n, bonus, stale in [
                (None, 3, 1, False), ({}, 3, 1, False), ({"q": "bad"}, 2, 1, False),
                ({"q": ([1, 1], 2, 1)}, 2, 1, False), ({"q": ([True, True], 2, 1, None)}, 2, 1, False),
                ({"q": ([1, 1], 2, 1, -1)}, 2, 1, False), ({"q": (None, 2, 1, None)}, 2, 1, False),
                ({"q": ([1, -1], 2, 1, None)}, 2, 1, False),
                ({"q": ([1, 1], 1, 0, None)}, 1, 1, False),
                ({"q": ([1, 1], 2, 1, None)}, 3, 1, False),
                ({"q": ([1, 1], 2, 1, None)}, 2, 0, False),
                ({"q": ([1, 1], 2, 1, None)}, 2, 1, True)]:
            ev = helper.RequestVerification()
            ev.observe(rows, "q", 2, n, bonus, stale)
            self.assertIsNone(ev.finish("q", "STOP", 0)["counts"])
        ev = helper.RequestVerification()
        self.assertEqual(ev.finish("q", "STOP", 0)["status"], "unknown")
        ev.observe({}, "q", 0, 1, 1, False)
        self.assertEqual(ev.finish("q", "STOP", 0)["counts"]["external"], {"drafted": 0, "accepted": 0})
        self.assertEqual(ev.finish("q", "ABORT", 0)["status"], "unknown")
        self.assertEqual(ev.finish("q", "LENGTH", 1)["status"], "unknown")
        ev.observe({"q": ([1], 1, 1, None)}, "q", 0, 1, 1, False)
        self.assertIsNone(ev.finish("q", "LENGTH", 0)["counts"])

    def test_full_prefix_bonus_partial_rejection_and_first_fallback(self):
        ev = helper.RequestVerification()
        for tags, n, rejected, grammar in [([1]*3, 4, 0, None), ([1,2], 2, 1, None), ([0]*3, 1, 3, None)]:
            ev.observe({"q": (tags, n, rejected, grammar)}, "q", len(tags), n, 1, False)
        receipt = ev.finish("q", "LENGTH", 0)
        self.assertEqual(receipt["counts"], {"external": {"drafted": 5, "accepted": 4}, "mtp": {"drafted": 3, "accepted": 0}})
        self.assertEqual(receipt["first_external_rejection"], {"block": 1, "draft_index": 1, "cause": "target"})
        self.assertEqual(receipt["first_mtp_after_external_block"], 2)
        self.assertEqual(receipt["first_external_difference_from_mtp"], {"block": 1, "draft_index": 1, "accepted": False})
        self.assertEqual([b["accepted_prefix"] for b in receipt["blocks"]], [3, 1, 0])

    def test_numeric_join_requires_unique_witnessed_ids_and_drops_private_fields(self):
        ev = helper.RequestVerification()
        ev.observe({'internal-B': ([2], 2, 0, None)}, 'internal-B', 1, 2, 1, False)
        row = ev.finish('internal-B', 'STOP', 0, ('internal-B', 'reply-A'))
        other = dict(row, request_id='internal-A', external_request_id='reply-B')
        row['payload'] = 'must not leave RAM'
        project = helper.counts_for_admissions
        known = project(['reply-A'], [row])[0]
        self.assertEqual(known['counts']['external'], {'drafted': 1, 'accepted': 1})
        self.assertEqual(known['first_external_difference_from_mtp'], {'block': 0, 'draft_index': 0, 'accepted': 1})
        def leaves(value):
            if isinstance(value, dict):
                return [item for nested in value.values() for item in leaves(nested)]
            return [value]
        self.assertTrue(all(v is None or type(v) is int for v in leaves(known)))
        self.assertEqual(project(['reply-A', 'reply-A'], [row]), [None, None])
        self.assertEqual(project(['reply-A', 'reply-B'], [row, other, dict(row, request_id='another')]), [None, known])
        self.assertEqual(project(['reply-A', 'reply-B'], [row, dict(other, request_id='internal-B')]), [None, None])
        self.assertEqual(project(['reply-A', 'missing'], [row]), [known, None])
        self.assertEqual(project(['internal-B', 'reply-A-extra'], [row]), [None, None])
        self.assertEqual(project(['reply-A'], [dict(row, status='unknown')]), [None])
        self.assertEqual(project(['reply-A'], [dict(row, counts={'external': {'drafted': 'text', 'accepted': 0}})]), [None])
        swapped = ev.finish('internal-B', 'STOP', 0, ('internal-A', 'reply-A'))
        self.assertIsNone(swapped['external_request_id'])
        self.assertEqual(project(['reply-A'], [swapped, other]), [None])


def node(tree, name):
    return next(n for n in ast.walk(tree) if isinstance(n, (ast.ClassDef, ast.FunctionDef)) and n.name == name)

def run_nodes(nodes, namespace):
    future = ast.parse("from __future__ import annotations").body
    exec(compile(ast.fix_missing_locations(ast.Module(body=future+nodes, type_ignores=[])), "<fixed-source>", "exec"), namespace)

def pinned_tree(root, path, digest):
    raw = (root / path).read_bytes()
    if hashlib.sha256(raw).hexdigest() != digest:
        raise AssertionError("source SHA mismatch: " + path)
    return ast.parse(raw)

@unittest.skipUnless(os.environ.get("VLLM_EVIDENCE_SOURCE_ROOT") and os.environ.get("VLLM_FIXED_SOURCE_ROOT"),
                     "fixed model-runner and AsyncOutput sources not provided")
class FrozenFlowTests(unittest.TestCase):
    def test_ordinary_worker_copy_output_and_scheduler_terminal(self):
        fixed = Path(os.environ["VLLM_EVIDENCE_SOURCE_ROOT"])
        with tempfile.TemporaryDirectory(prefix="source-attribution-") as tmp:
            target = Path(tmp) / "overlay"
            scheduler_path = Path(os.environ["VLLM_R5_SCHEDULER"])
            core_path = Path(os.environ.get("VLLM_R5_CORE", scheduler_path.parents[2] / "engine/core.py"))
            pins = patcher.materialize(Path(os.environ["VLLM_FIXED_SOURCE_ROOT"]), target, scheduler_path, core_path)
            self.assertEqual(set(pins), {*patcher.FILES, patcher.R5_CORE, "vllm/v1/worker/gpu/spec_decode/response_preparation.py"})
            self.assertEqual(json.loads((target / "source-pins.json").read_text())[patcher.R5_CORE], patcher.R5_CORE_SHA)
            corrupt = Path(tmp) / "corrupt-core.py"
            corrupt.write_bytes(core_path.read_bytes() + b"# wrong base\n")
            with self.assertRaisesRegex(ValueError, "source SHA mismatch"):
                patcher.materialize(Path(os.environ["VLLM_FIXED_SOURCE_ROOT"]), Path(tmp) / "bad", scheduler_path, corrupt)
            def source(path):
                return ast.parse((target / ("vllm/v1/" + path)).read_text(encoding="utf8"))
            runner = node(source("worker/gpu/model_runner.py"), "sample_tokens")
            spec = node(source("worker/gpu/spec_decode/speculator.py"), "sample_draft")
            sched = source("core/sched/scheduler.py")
            admit = node(source("engine/core.py"), "preprocess_add_request")
        source_output = pinned_tree(fixed, "vllm__v1__outputs.py", "40b3aec867bca3a419f7b5ed8a33bfebe431f1085a09ff9d45ca4c4640377b19")
        async_tree = pinned_tree(fixed, "vllm__v1__worker__gpu__async_utils.py", "1797a8abdb46bba9d30d0507d725796ec72ad836f6778a1ece4590fd74b911c9")
        upstream_request = pinned_tree(fixed, "vllm__v1__request.py", "dd7c30bf8b0894dc123a739c299c0133566f8cc075b081e45905f1c29506e69d")
        module = ModuleType("fixed_source_worker_output")
        sys.modules[module.__name__] = module
        self.addCleanup(sys.modules.pop, module.__name__)
        calls = []
        ns = module.__dict__
        ns.update(torch=torch, contextlib=contextlib, dataclass=dataclass, field=field, AsyncModelRunnerOutput=object)
        run_nodes([node(source_output, "ModelRunnerOutput"), node(async_tree, "stream"),
                   node(async_tree, "async_copy_to_np"), node(async_tree, "AsyncOutput"), spec], ns)
        run_nodes([admit, node(sched, "add_request"), node(upstream_request, "from_engine_core_request")], ns)
        class Request(NS):
            from_engine_core_request = ns['from_engine_core_request']
            use_structured_output = False
            num_in_flight_tokens = 0
            def get_finished_reason(self):
                return NS(name='STOP')
        class EngineInput(NS):
            # The fixed constructor copies many optional inputs absent from these synthetic requests.
            def __getattr__(self, _name):
                return None
        ns.update(Request=Request, RequestVerification=helper.RequestVerification)
        enabled = {"response_preparation_source_evidence": True}
        engine = NS(vllm_config=NS(additional_config=enabled), mm_receiver_cache=None, request_block_hasher=None)
        queue = []
        scheduler = NS(response_preparation_draining={}, requests={}, _enqueue_waiting_request=queue.append, spec_decode_metrics_level='none',
                       connector=None, log_stats=False, response_preparation_evidence=True, num_sampled_tokens_per_step=1)
        external_ids = ['observed-B', 'observed-A']
        for rid, external_id in reversed(list(zip(RIDS, external_ids))):
            wire = EngineInput(request_id=rid, external_req_id=external_id, current_wave=6, resumable=False)
            off, _ = ns['preprocess_add_request'](NS(**{**vars(engine), 'vllm_config': NS(additional_config={})}), wire)
            self.assertFalse(hasattr(off, 'response_preparation_identity'))
            request, wave = ns['preprocess_add_request'](engine, wire)
            self.assertEqual(wave, 6)
            ns['add_request'](scheduler, request)
        self.assertEqual([r.request_id for r in queue], list(reversed(RIDS)))
        p, slots = prepped(), inputs()
        speculator = NS(response_preparation=p, use_local_argmax_reduction=True,
            get_draft_top_tokens=lambda h, _step: (calls.append("mtp-forward") or h))
        drafts = torch.stack([ns["sample_draft"](speculator, torch.tensor([11 if i == 0 else 51+i,21+i,31+i]), None, slots, None,
                             None, torch.tensor(i), None)[:2] for i in range(3)], dim=1)
        ns.update(preparation_sources=p.sources, input_batch=NS(idx_mapping=slots[:2]), draft_tokens=drafts,
                  self=NS(req_states=NS(draft_tokens=torch.zeros(3, 3, dtype=torch.int64))))
        # Execute the actual publish hook and original per-slot draft write.
        publish = next(n for n in ast.walk(runner) if isinstance(n, ast.If) and ast.unparse(n.test) == "preparation_sources is not None")
        original_write = next(n for n in ast.walk(runner) if isinstance(n, ast.Assign) and
                             ast.unparse(n.targets[0]) == "self.req_states.draft_tokens[input_batch.idx_mapping]")
        run_nodes([publish, original_write], ns)
        self.assertEqual(calls.count("mtp-forward"), 3)
        b = batch()
        output = ns["ModelRunnerOutput"](req_ids=b.req_ids, req_id_to_index={"native": 0, "external": 1})
        prior = NS(enqueue_cpu_copy=lambda **_: calls.append("aux-copy"), process_output=lambda: (calls.append("aux-output") or {"old": 7}))
        ns.update(self=NS(speculator=speculator, model_state=NS(num_new_sampled_tokens_per_step=1), rejection_sampler=object(),
                          req_states=NS(prefill_len=NS(gpu=torch.tensor([2]*3)))),
                  input_batch=b, model_runner_output=output, pending_aux_output=prior, DraftModelSpeculator=type(speculator),
                  grammar_output=NS(structured_output_request_ids=["external"], num_acceptable_drafts=[2]),
                  PendingVerification=helper.PendingVerification)
        prepare = next(i for i,n in enumerate(runner.body) if isinstance(n, ast.Assign) and ast.unparse(n.targets[0]) == "preparation_sources")
        run_nodes(runner.body[prepare:prepare+2], ns)
        sampler = NS(sampled_token_ids=torch.tensor([[21,22,23,97],[11,12,92,-1]]), num_rejected=torch.tensor([0,1]),
                     logprobs_tensors=None, num_nans=None, sampling_mask_tensors=None)
        fake_stream = NS(wait_stream=lambda _: calls.append("wait-stream"))
        event = NS(record=lambda _: calls.append("event-record"), synchronize=lambda: calls.append("existing-host-wait"))
        with patch.object(torch.cuda, "Event", return_value=event), patch.object(torch.cuda, "set_stream", lambda _: None):
            async_out = ns["AsyncOutput"](output, sampler, torch.tensor([4,3]), fake_stream, fake_stream, False, ns["pending_aux_output"])
            self.assertEqual(output.response_preparation_verification, {})
            p.clear(0); p.clear(2)  # Reuse after async enqueue cannot alter the old snapshot.
            out = pickle.loads(pickle.dumps(async_out.get_output(), protocol=5))
        self.assertEqual(out.aux_output_connector_output, {"old": 7}); self.assertEqual(calls.count("existing-host-wait"), 1)
        self.assertLess(calls.index("aux-copy"), calls.index("event-record")); self.assertLess(calls.index("existing-host-wait"), calls.index("aux-output"))
        observe = next(n for n in ast.walk(node(sched, "update_from_output")) if isinstance(n, ast.If) and
                       ast.unparse(n.test) == "evidence is not None" and "evidence.observe" in ast.unparse(n))
        closing = node(sched, "_free_request").body
        close = next(i for i,n in enumerate(closing) if isinstance(n,ast.Assign) and ast.unparse(n.targets[0]) == "evidence")
        results = []
        for i,rid in enumerate(b.req_ids):
            request = scheduler.requests[rid]
            ns.update(self=scheduler, evidence=request.response_preparation_evidence, model_runner_output=out,
                      request=request, req_id=rid, scheduled_spec_token_ids=[0]*3, generated_token_ids=out.sampled_token_ids[i],
                      output_is_stale=False, json=json, logger=NS(info=lambda fmt, payload: results.append(json.loads(payload))))
            run_nodes([observe, *closing[close:close+2]], ns)
            self.assertIsNone(request.response_preparation_evidence)
        self.assertEqual([r['external_request_id'] for r in results], external_ids)
        joined = helper.counts_for_admissions(list(reversed(external_ids)), results)
        self.assertEqual(joined[0]['counts']['external']['accepted'], 2)
        self.assertEqual(joined[1]['counts']['mtp']['accepted'], 3)
        self.assertEqual(results[0]["counts"]["mtp"], {"drafted": 3, "accepted": 3})
        self.assertEqual(results[1]["counts"]["external"], {"drafted": 3, "accepted": 2})
        self.assertEqual(results[1]["external_different_from_mtp"], {"drafted": 2, "accepted": 1})
        self.assertEqual(results[1]["first_external_difference_from_mtp"], {"block": 0, "draft_index": 1, "accepted": True})
        self.assertEqual(results[1]["first_external_rejection"], {"block": 0, "draft_index": 2, "cause": "grammar_limit"})
        self.assertEqual(out.sampled_token_ids, [[21,22,23,97],[11,12,92]])
        print(json.dumps(results, separators=(",", ":")))

if __name__ == "__main__":
    torch.set_num_threads(1)
    unittest.main(verbosity=2)
