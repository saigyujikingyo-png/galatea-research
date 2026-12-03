# SPDX-License-Identifier: Apache-2.0
"""Source settlement after the native queue has already scheduled a later batch."""
import ast
from collections import defaultdict, deque
from concurrent.futures import Future
from contextlib import nullcontext
from dataclasses import dataclass, field
from enum import Enum
from functools import cached_property
import gc
import hashlib
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace as NS
from typing import cast
import unittest
import weakref

sys.path.insert(0, str(Path(__file__).resolve().parent))
import patch_vllm as patcher
from response_preparation import RequestVerification, counts_for_admissions


class Batch:
    def __init__(self, drafted):
        self.num_scheduled_tokens = {"r": len(drafted) + 1}
        self.total_num_scheduled_tokens = len(drafted) + 1
        self.scheduled_spec_decode_tokens = {"r": drafted}
        self.has_structured_output_requests = self.pending_structured_output_tokens = False
        self.num_invalid_spec_tokens = None


def worker(tags, sampled):
    return NS(req_ids=["r"], req_id_to_index={"r": 0}, sampled_token_ids=[sampled],
              response_preparation_verification={"r": (tags, len(sampled), len(tags) + 1 - len(sampled), None)},
              logprobs=None, prompt_logprobs_dict={}, prompt_token_id_logprobs_dict={}, pooler_output=None,
              num_nans_in_logits=None, kv_connector_output=None, ec_connector_output=None, cudagraph_stats=None)


def committed():
    evidence = RequestVerification()
    evidence.observe({"r": ([2, 1], 2, 1, None)}, "r", 2, 2, 1, False)
    return evidence


class SettlementTests(unittest.TestCase):
    def test_each_distinct_issued_callback_is_required_before_publication(self):
        first, second = Batch([6]), Batch([7])
        ev = committed()
        ev.issued(first, 2)
        ev.issued(second, 2)
        self.assertIsNone(ev.stop("r", "STOP", 4, ("r", "external")))
        self.assertIsNone(ev.discard_return(second, worker([0], [3]), "r", 2, 1, True))
        # No final row exists when the other callback is absent.
        self.assertEqual(counts_for_admissions(["external"], []), [None])
        self.assertIsNone(ev.discard_return(second, worker([0], [3]), "r", 2, 1, True))
        row = ev.discard_return(first, worker([0], [3]), "r", 2, 1, True)
        self.assertEqual(row["status"], "unknown")
        self.assertEqual(counts_for_admissions(["external"], [row]), [None])

    def test_unowned_missing_stale_or_overlapping_work_cannot_settle_the_request(self):
        for case in ["new-owner", "stale", "missing-row", "wrong-index", "wrong-size", "unknown-issue", "abort"]:
            with self.subTest(case=case):
                ev = committed()
                tail = Batch([7])
                ev.issued(tail, 2)
                result = ev.stop("r", "ABORT" if case=="abort" else "LENGTH",
                                 3 if case=="unknown-issue" else 2, ("r","external"))
                if result is None:
                    model = worker([0], [3])
                    if case=="missing-row":
                        model.response_preparation_verification = {}
                    if case=="wrong-index":
                        model.req_ids = ["different"]
                    result = ev.discard_return(tail, model, "r", 3 if case=="wrong-size" else 2,
                                               1, case not in ("new-owner","stale"))
                self.assertEqual(result["status"], "unknown")
                self.assertIsNone(result["counts"])

    def test_disappearing_native_batch_releases_old_owner_as_unknown_and_allows_fresh_identity(self):
        ev = committed()
        first, lost = Batch([11]), Batch([12])
        ev.issued(first, 2)
        ev.issued(lost, 2)
        self.assertIsNone(ev.stop("r", "STOP", 4, ("r","old-external")))
        draining, published = {}, []
        ev.defer(draining, published.append)
        ref = weakref.ref(lost)
        del lost
        gc.collect()
        self.assertIsNone(ref())
        self.assertEqual(len(published), 1)
        self.assertEqual(published[0]["status"], "unknown")
        self.assertEqual(published[0]["settlement"]["missing_return"], 1)
        self.assertIsNone(published[0]["counts"])
        self.assertEqual(draining, {})
        self.assertEqual(ev.pending, {})
        self.assertEqual(ev.blocks, [])
        self.assertIsNone(ev.terminal)
        self.assertIsNone(ev.on_missing_return)
        del first
        gc.collect()
        self.assertEqual(len(published), 1)
        fresh = committed()
        self.assertEqual(fresh.stop("r", "STOP", 0, ("r","fresh-external"))["status"], "complete")

    def test_missing_or_malformed_discarded_row_is_request_local_unknown(self):
        for field, value in [("sampled_token_ids",[None]), ("sampled_token_ids",[-1]),
                             ("sampled_token_ids",[[-1]]), ("sampled_token_ids",[]),
                             ("req_id_to_index",None), ("req_ids",None),
                             ("response_preparation_verification",None)]:
            with self.subTest(field=field, value=value):
                ev, tail = committed(), Batch([37])
                ev.issued(tail, 2)
                self.assertIsNone(ev.stop("r","STOP",2,("r","external")))
                model = worker([0],[4])
                setattr(model,field,value)
                row = ev.discard_return(tail,model,"r",2,1,True)
                self.assertEqual(row["status"],"unknown")
                self.assertIsNone(row["counts"])

    def test_normal_zero_inflight_and_uncertain_zero_draft_are_distinct(self):
        for row, known in [({},True),(None,False),({"r":([],0,0,None)},False)]:
            ev = committed()
            ev.observe(row, "r", 0, 0, 1, False)
            result = ev.stop("r","STOP",0,("r","external"))
            self.assertEqual(result["status"]=="complete", known)
            self.assertEqual(result["settlement"]["missing_zero_draft"], int(row is None))
            self.assertEqual(result["settlement"]["conflicting_zero_draft"], int(bool(row)))


class Request:
    def __init__(self, evidence, status):
        self.response_preparation_evidence = evidence
        self.response_preparation_identity = ("r", "external")
        self.status = status.RUNNING
        self.request_id, self.client_index = "r", 0
        self.num_in_flight_tokens = self.num_stale_output_tokens = self.num_output_placeholders = 0
        self.num_computed_tokens = self.num_tokens = 1
        self.has_encoder_inputs = self.use_structured_output = self.resumable = False
        self.sampling_params = self.spec_decode_metrics = self.prefill_stats = None
        self.stop_reason = self.trace_headers = self.num_nans_in_logits = None
        self.output = []
    def append_output_token_ids(self, token):
        self.output.append(token)
    def is_finished(self):
        return self.status.name == "STOP"
    def get_finished_reason(self):
        return self.status if self.is_finished() else None
    def take_prefill_stats(self):
        return None
    def take_events(self):
        return None


def fixed_methods(text, names, ns):
    tree = ast.parse(text)
    methods = [n for n in ast.walk(tree) if isinstance(n,ast.FunctionDef) and n.name in names]
    assert {m.name for m in methods} == set(names) and len(methods)==len(names)
    body = ast.parse("from __future__ import annotations").body + methods
    exec(compile(ast.Module(body=body,type_ignores=[]), "<pinned-vllm>", "exec"), ns)
    return type("FrozenMethods", (), {name:ns[name] for name in names})


def queued_trace(sched_text, core_text, evidence_type=RequestVerification, *, structured_tail=False, companion_on_tail=False):
    status = Enum("Status", ["RUNNING", "STOP"])
    req = Request(evidence_type(),status)
    markers, events = [], []
    def check_stop(r,_):
        if r.output[-1]==17:
            r.status=status.STOP
            return True
        return False
    ns=dict(defaultdict=defaultdict, json=json, cast=cast, Future=Future, ModelRunnerOutput=object,
            RequestStatus=status, check_stop=check_stop, EngineCoreOutputs=NS, EngineCoreOutput=NS,
            remove_all=lambda seq,rows:[r for r in seq if r not in rows],
            logger=NS(info=lambda _,payload:markers.append(json.loads(payload))))
    names=("_update_after_schedule","update_from_output","_update_request_with_output",
           "_handle_stopped_request","_free_request","_free_blocks","update_draft_token_ids_in_output")
    sched=fixed_methods(sched_text,names,ns)()
    sched.requests={"r":req}
    sched.running=[req]
    sched.response_preparation_evidence=True
    sched.response_preparation_draining={}
    sched.num_sampled_tokens_per_step=1
    sched.max_model_len=2048
    sched.defer_block_free=sched.perf_metrics=sched.is_mm_encoder_only=sched.return_sampling_mask=False
    sched.connector=sched.ec_connector=sched.aux_output_connector=sched.finished_req_ids_dict=None
    sched.grammar_compile_error_reqs=set()
    sched.encoder_cache_mismatch_reqs=set()
    sched._inflight_prefills=set()
    sched.structured_output_manager=NS(accept_tokens=lambda *_:True)
    sched.encoder_cache_manager=NS(free=lambda *_:None)
    sched.kv_cache_manager=NS(take_events=lambda:None)
    sched.make_stats=sched.make_spec_decoding_stats=lambda *a,**kw:None
    sched._free_request_blocks=sched._set_kv_fetch_stage=lambda *_:None
    sched._connector_finished=lambda *_:(False,None)
    first, tail = Batch([1,2]), Batch([7])
    tail.pending_structured_output_tokens=structured_tail
    batches=deque([first,tail])
    # Exact original worker contract, with a STOP in the first result. The later
    # request row has an independently observed MTP acceptance which cannot be delivered.
    outputs={first:worker([2,1],[8,17]),tail:worker([0],[4,3])}
    if companion_on_tail:
        q=Request(evidence_type(),status)
        q.request_id="q"
        q.response_preparation_identity=("q","other-external")
        tail.num_scheduled_tokens["q"]=2
        tail.total_num_scheduled_tokens+=2
        tail.scheduled_spec_decode_tokens["q"]=[18]
        model=outputs[tail]
        model.req_ids=["r","q"]
        model.req_id_to_index={"r":0,"q":1}
        model.sampled_token_ids=[None,[18,17]]
        model.response_preparation_verification["q"]=([0],2,0,None)
    def schedule(_):
        batch=batches.popleft()
        if companion_on_tail and batch is tail:
            sched.requests["q"]=q
            sched.running.append(q)
        sched._update_after_schedule(batch)
        events.append(req.num_in_flight_tokens)
        return batch
    sched.schedule=schedule
    sched.has_requests=lambda:bool(batches)
    sched.get_grammar_bitmask=lambda batch:batch
    engine=fixed_methods(core_text,["step_with_batch_queue"],ns)()
    engine.scheduler=sched
    engine.batch_queue=deque(maxlen=2)
    engine.batch_queue_size=2
    engine.is_mm_encoder_only=engine.is_pooling_model=False
    engine.check_for_draft_tokens=True
    engine.log_error_detail=engine.capture_iteration_details=lambda *_:nullcontext(None)
    engine._should_throttle_prefills=lambda:False
    engine._process_aborts_queue=engine._attach_iteration_details=engine._attach_weight_version=lambda *_:None
    def future_for(batch,non_block):
        assert non_block is True
        future=Future();future.set_result(outputs[batch])
        return future
    engine.model_executor=NS(execute_model=future_for,sample_tokens=future_for,
                             take_draft_token_ids=lambda:NS(req_ids=['r'],draft_token_ids=[[7]]))
    a,_=engine.step_with_batch_queue()
    b,_=engine.step_with_batch_queue()
    at_stop=len(markers)
    c,_=engine.step_with_batch_queue()
    return events,[a,b[0].outputs[0].new_token_ids,c],at_stop,markers,req.output


@unittest.skipUnless(os.environ.get("VLLM_R5_CORE") and os.environ.get("VLLM_R5_SCHEDULER"), "frozen R5 sources not provided")
class NativeQueueTests(unittest.TestCase):
    def test_terminal_and_later_discard_go_through_pinned_engine_queue_and_full_scheduler(self):
        core=Path(os.environ["VLLM_R5_CORE"]).read_bytes()
        sched=Path(os.environ["VLLM_R5_SCHEDULER"]).read_bytes()
        self.assertEqual(hashlib.sha256(core).hexdigest(),patcher.R5_CORE_SHA)
        self.assertEqual(hashlib.sha256(sched).hexdigest(),patcher.FILES["vllm/v1/core/sched/scheduler.py"])
        for deferred in (False,True):
            with self.subTest(deferred_grammar=deferred):
                outstanding,returned,at_stop,rows,visible=queued_trace(patcher.patch_scheduler(sched.decode()),core.decode(),structured_tail=deferred)
                self.assertEqual(outstanding,[3,5])
                self.assertEqual(returned,[None,[8,17],{}])
                self.assertEqual(visible,[8,17])
                self.assertEqual(at_stop,0)
                self.assertEqual(len(rows),1)
                row=rows[0]
                self.assertEqual(row["status"],"complete")
                joined,=counts_for_admissions(["external"],rows)
                self.assertEqual(joined["counts"],{"external":{"drafted":2,"accepted":1},"mtp":{"drafted":0,"accepted":0}})
                self.assertEqual(set(joined), {"counts", "external_different_from_mtp", "first_mtp_block",
                    "first_mtp_after_external_block", "first_external_difference_from_mtp", "first_external_rejection"})
                self.assertEqual(row["discarded_after_terminal"],{"batches":1,"scheduled_tokens":2,"draft_tokens":1,"sampled_tokens":2})
                self.assertEqual(row["settlement"]["inflight_at_stop"],2)

    def test_reclaimed_batch_and_actual_shutdown_release_the_original_rid_before_readmission(self):
        source=Path(os.environ["VLLM_R5_SCHEDULER"]).read_bytes()
        self.assertEqual(hashlib.sha256(source).hexdigest(),patcher.FILES["vllm/v1/core/sched/scheduler.py"])
        text=patcher.patch_scheduler(source.decode())
        methods=fixed_methods(text,["add_request","shutdown"],dict(RequestVerification=RequestVerification,
                              logger=NS(debug_once=lambda *_:None)))
        for way in ("collected","shutdown"):
            with self.subTest(way=way):
                scheduler=methods()
                scheduler.requests={}
                scheduler.response_preparation_evidence=True
                scheduler.response_preparation_draining={}
                scheduler.spec_decode_metrics_level="none"
                scheduler.log_stats=False
                scheduler.kv_event_publisher=scheduler.connector=scheduler.ec_connector=None
                scheduler._enqueue_waiting_request=lambda _:None
                published=[]
                old, batch=committed(),Batch([1])
                old.issued(batch,2)
                self.assertIsNone(old.stop("r","STOP",2,("r","old-external")))
                old.defer(scheduler.response_preparation_draining, published.append)
                if way=="shutdown":
                    scheduler.shutdown()
                del batch
                gc.collect()
                self.assertEqual([(row["status"],row["settlement"]["missing_return"]) for row in published],[("unknown",1)])
                self.assertEqual(scheduler.response_preparation_draining,{})
                r=Request(None,Enum("Status",["RUNNING","STOP"]))
                r.response_preparation_identity=("r","fresh-external")
                scheduler.add_request(r)
                ev=r.response_preparation_evidence
                fresh=Batch([6])
                ev.issued(fresh,2)
                self.assertTrue(ev.returned(fresh,2))
                ev.observe({"r":([0],2,0,None)},"r",1,2,1,False)
                self.assertEqual(ev.stop("r","STOP",0,r.response_preparation_identity)["status"],"complete")

    def test_stale_none_row_cannot_interrupt_the_other_request_in_its_actual_batch(self):
        core=Path(os.environ["VLLM_R5_CORE"]).read_bytes()
        sched=Path(os.environ["VLLM_R5_SCHEDULER"]).read_bytes()
        self.assertEqual(hashlib.sha256(core).hexdigest(),patcher.R5_CORE_SHA)
        self.assertEqual(hashlib.sha256(sched).hexdigest(),patcher.FILES["vllm/v1/core/sched/scheduler.py"])
        _,returned,at_stop,rows,_=queued_trace(patcher.patch_scheduler(sched.decode()),core.decode(),companion_on_tail=True)
        self.assertEqual(at_stop,0)
        self.assertEqual([(r["request_id"],r["status"]) for r in rows],[("r","unknown"),("q","complete")])
        self.assertEqual(returned[2][0].outputs[0].new_token_ids,[18,17])
        self.assertEqual(returned[2][0].outputs[0].request_id,"q")
        self.assertIsNone(rows[0]["counts"])
        self.assertEqual(rows[1]["counts"]["mtp"],{"drafted":1,"accepted":1})


class NativeOutputIdentityTests(unittest.TestCase):
    @unittest.skipUnless(os.environ.get("VLLM_OUTPUT_SOURCE"), "frozen SchedulerOutput source not provided")
    def test_original_make_empty_batches_support_distinct_weak_references(self):
        original=Path(os.environ["VLLM_OUTPUT_SOURCE"]).read_bytes()
        self.assertEqual(hashlib.sha256(original).hexdigest(),
                         "2a3454c78ba1e7ffcb96cb2839cea900a662829d495ed3d411a731aaccc1ba00")
        classes=[n for n in ast.parse(original).body if isinstance(n,ast.ClassDef)
                 and n.name in {"CachedRequestData","SchedulerOutput"}]
        ns=dict(dataclass=dataclass,field=field,cached_property=cached_property,__name__=__name__)
        exec(compile(ast.Module(body=ast.parse("from __future__ import annotations").body+classes,
                                type_ignores=[]),"<pinned-scheduler-output>","exec"),ns)
        first = ns["SchedulerOutput"].make_empty()
        second = ns["SchedulerOutput"].make_empty()
        self.assertEqual(first,second)
        self.assertIs(weakref.ref(first)(),first)
        ev=committed()
        ev.issued(first,2)
        self.assertFalse(ev.returned(second,2))
        self.assertTrue(ev.returned(first,2))
        self.assertEqual(ev.stop("r","STOP",0,("r","external"))["status"],"unknown")


if __name__=="__main__":
    unittest.main()
