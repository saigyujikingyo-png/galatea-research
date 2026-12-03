"""Portable synthetic CPU checks; artifacts stay under the caller's temp root.

No archived weights, training corpus, device/service call, install or old sweep.
The tiny optimizer check proves gradient startup, not affect quality.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("aligned_gain_kernel", HERE / "kernel.py")
k = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = k
spec.loader.exec_module(k)
torch = k.torch


def model(*, aligned=True, learned=False, dtype=torch.float64, seed=990171, random_k=False):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        result = k.AlignedGainObservationFlow(8, aligned=aligned, learned_gain=learned).to(dtype=dtype)
        if random_k:
            with torch.no_grad():
                result.innovation_K.uniform_(-.3, .3)
                result.history_U.uniform_(-.12, .12)
                result.history_dt.uniform_(-.1, .1)
    return result


def encoded(rows=1, *, values=None, slots=tuple(range(16)), ages=0., dtype=torch.float64):
    values = torch.full((rows, 16), .8, dtype=dtype) if values is None else torch.as_tensor(values, dtype=dtype).reshape(rows, 16)
    mask = torch.zeros((rows, 16), dtype=dtype)
    mask[:, list(slots)] = 1
    raw = torch.as_tensor(ages, dtype=torch.float64)
    raw = raw.expand(rows, 16).clone()
    x = torch.cat((values * mask, mask, (torch.log1p(raw) / k.AGE_LOG).clamp(max=1).to(dtype)), dim=1)
    return x, raw


def step(m, state, dt=0., *, slots=tuple(range(16)), values=None, ages=0., event=True, current=False):
    x, age = encoded(state.h.shape[0], slots=slots, values=values, ages=ages, dtype=m.input.weight.dtype)
    elapsed = torch.as_tensor(dt, dtype=torch.float64).expand(state.h.shape[0]).clone()
    return m.step(x, state, elapsed, age_ms=age, event=event, return_current=current)


def simple(aligned=True, learned=False):
    """Known h=0, p=.5, K[0,0]=1; context is zero, first correction analytic."""
    m = model(aligned=aligned, learned=learned)
    with torch.no_grad():
        for p in m.parameters():
            p.zero_()
        m.innovation_K[0, 0] = 1
        m.head.weight[0, 0] = 2
    return m


def replay(m):
    state = m.initial(1)
    records = []
    for dt, slots, age, event in [(0, tuple(range(16)), 0, True),
                                  (5000, (), 0, True),
                                  (5000, (0, 5, 11), 0, True),
                                  (5000, (1, 4, 6, 7, 8, 9, 12, 13, 14, 15), 10000, True),
                                  (1234.5, (), 0, False)]:
        before_tick = {name: getattr(state, name).detach().clone()
                       for name in ("cursor", "anchor_ms", "valid")} if not event else None
        prediction, state = step(m, state, dt, slots=slots, ages=age, event=event)
        if before_tick is not None:
            for name, previous in before_tick.items():
                if not torch.equal(getattr(state, name), previous):
                    raise AssertionError("REPLAY_TICK_CHANGED_ANCHORS:" + name)
        records.append(prediction.detach().tolist())
    return {"predictions": records, "state": {name: value.detach().tolist() for name, value in zip(state._fields, state)}}


class KernelTests(unittest.TestCase):
    def assert_tensor(self, a, b, tol=0.):
        self.assertEqual(a.shape, b.shape)
        if a.dtype in (torch.bool, torch.int64) or tol == 0:
            self.assertTrue(torch.equal(a, b), f"tensor mismatch: {a} != {b}")
        else:
            self.assertLessEqual(float((a-b).abs().max().detach()), tol)

    def assert_state(self, a, b, tol=0., exclude=()):
        for name in a._fields:
            if name not in exclude:
                with self.subTest(field=name):
                    self.assert_tensor(getattr(a, name), getattr(b, name), tol)

    def test_capacity_and_parameter_budget(self):
        for learned, expected in [(False, 6304), (True, 6356)]:
            m = k.AlignedGainObservationFlow(32, aligned=True, learned_gain=learned)
            self.assertEqual(sum(p.numel() for p in m.parameters()), expected)
            self.assertEqual("gain_theta" in dict(m.named_parameters()), learned)
            self.assertEqual(tuple(m.export_tensors()), k.BASE_ORDER + (("gain_theta",) if learned else ()))
            self.assertEqual(m.initial(2).seen.shape, (2, 64, 16))
            if learned:
                self.assertEqual(tuple(m.gain_theta.shape), (13, 4))
        for flag in (0, 1, "true", None):
            with self.assertRaisesRegex(ValueError, "ALIGNED_FLAGS"):
                k.AlignedGainObservationFlow(8, aligned=flag, learned_gain=False)

    def test_initialization_and_current_before_correction(self):
        m = model(random_k=True)
        x, age = encoded()
        old = m.initial(1)
        prediction, state, current = m.step(x, old, torch.zeros(1, dtype=torch.float64), age_ms=age, return_current=True)
        self.assert_tensor(state.h, torch.tanh(m.input(x)))
        self.assert_tensor(current["prediction"], k.normalized(k.decoded(m.head(old.h))))
        self.assertFalse(bool(current["initialized"][0]))
        self.assertEqual(state.diagnostics.tolist(), [[16, 0, 0, 0, 0, 0, 0]])
        self.assertEqual(int(state.seen.sum()), 16)
        self.assert_tensor(prediction, k.decoded(m.head(k._held_flow(state.h, state.mu, state.tau, x.new_tensor([15000.])))))
        _, duplicate = step(m, state)
        self.assert_tensor(duplicate.h, state.h)
        self.assertEqual(duplicate.diagnostics.tolist(), [[0, 0, 0, 16, 0, 0, 0]])
        self.assertEqual(int(old.seen.sum()), 0)

    def test_known_measurement_reference_and_shared_transport(self):
        a, u = simple(True), simple(False)
        for m in (a, u):
            _, s = step(m, m.initial(1), slots=())  # p(0)=.5, not yet seen
            s = s._replace(h=torch.full_like(s.h, .4), mu=torch.full_like(s.mu, .4),
                           tau=torch.full_like(s.tau, 1000), initialized=torch.ones_like(s.initialized))
            _, out = step(m, s, 1000, slots=(0,), ages=1000)
            ref = .5 if m.aligned else float(torch.sigmoid(torch.tensor(.8, dtype=torch.float64)))
            wanted = .4 + .6 * math.tanh(math.exp(-1) * (.8-ref))
            self.assertAlmostEqual(float(out.h[0, 0]), wanted, places=13)
            self.assertEqual(out.diagnostics.tolist(), [[1, 1, 0, 0, 0, 0, 1]])
        self.assertNotEqual(float(step(a, s, 1000, slots=(0,), ages=1000)[1].h[0,0]),
                            float(step(u, s, 1000, slots=(0,), ages=1000)[1].h[0,0]))

    def test_piecewise_transport_uses_historical_rates(self):
        m = simple()
        _, s = step(m, m.initial(1), slots=())
        s = s._replace(initialized=torch.ones_like(s.initialized), tau=torch.full_like(s.tau, 1000))
        _, s = step(m, s, 1000, slots=(), event=False)
        s = s._replace(tau=torch.full_like(s.tau, 2000))
        _, out = step(m, s, 1000, slots=(0,), ages=2000)
        wanted = math.tanh(.3 * math.exp(-1.5))
        self.assertAlmostEqual(float(out.h[0,0]), wanted, places=13)
        self.assertGreater(abs(float(out.h[0,0]) - math.tanh(.3 * math.exp(-1))), .03)
        self.assertAlmostEqual(float(out.log_survival[0,0,0]), -1.5, places=14)

    def test_fresh_aligned_unaligned_values_and_gradients(self):
        for learned in (False, True):
            a, u = model(learned=learned, random_k=True), model(aligned=False, learned=learned, random_k=True)
            states, outputs = [], []
            for m in (a, u):
                s = m.initial(1)
                loss = 0
                for dt, slots in [(0, (0,)), (0, (1, 5)), (1000, tuple(range(16))), (0, (1,)), (321.5, (4, 11))]:
                    p, s = step(m, s, dt, slots=slots)
                    loss = loss + p.square().sum() + s.h.square().sum()
                loss.backward()
                states.append(s)
                outputs.append(p)
            self.assert_tensor(*outputs)
            self.assert_state(*states)
            for (name, pa), (_, pu) in zip(a.named_parameters(), u.named_parameters()):
                with self.subTest(learned=learned, parameter=name):
                    self.assert_tensor(pa.grad, pu.grad)

    def test_fixed_and_zero_gain_identical_with_delays(self):
        for aligned in (False, True):
            fixed = model(aligned=aligned, random_k=True)
            learned = model(aligned=aligned, learned=True, random_k=True)
            self.assertEqual(replay(fixed), replay(learned))

    def test_same_stamp_cross_slot_immutability_and_init_seen(self):
        m = model(random_k=True)
        _, s = step(m, m.initial(1), slots=(0,))
        before = s.clone()
        _, s2, cur = step(m, s, slots=(1, 5), current=True)
        self.assert_tensor(s2.prior, before.prior)
        self.assert_tensor(s2.anchor_ms, before.anchor_ms)
        self.assert_tensor(s2.cursor, before.cursor)
        self.assert_tensor(cur["prediction"], k.normalized(k.decoded(m.head(s.h))))
        self.assertEqual(s2.diagnostics.tolist(), [[2, 0, 0, 0, 0, 0, 2]])
        _, s3 = step(m, s2, slots=(0, 1, 5))
        self.assertEqual(s3.diagnostics.tolist(), [[0, 0, 0, 3, 0, 0, 0]])
        self.assert_tensor(s3.h, s2.h)
        self.assert_state(s, before)

    def test_reordered_first_arrival_is_not_duplicate(self):
        m = simple()
        _, s = step(m, m.initial(1), slots=(1,))
        _, s = step(m, s, 1000, slots=())  # unseen sample stamp 1000
        _, s = step(m, s, 1000, slots=(0,))  # newer sample stamp 2000 first
        _, out = step(m, s, 1000, slots=(0,), ages=2000)  # older stamp 1000 first
        self.assertEqual(out.diagnostics.tolist(), [[1, 1, 1, 0, 0, 0, 1]])
        self.assertTrue(bool(out.seen[0,1,0]))
        _, repeated = step(m, out, 1000, slots=(0,), ages=3000)
        self.assertEqual(repeated.diagnostics.tolist(), [[0, 0, 0, 1, 0, 0, 0]])
        self.assert_tensor(repeated.last_arrival_ms, out.last_arrival_ms)

    def test_same_value_new_time_is_new_but_cached_sample_is_not(self):
        m = simple()
        _, s = step(m, m.initial(1), slots=(0,))
        _, new = step(m, s, 1000, slots=(0,))
        self.assertEqual(int(new.diagnostics[0,6]), 1)
        _, cached = step(m, new, 1000, slots=(0,), ages=1000)
        self.assertEqual(int(cached.diagnostics[0,3]), 1)
        self.assertEqual(int(cached.diagnostics[0,6]), 0)
        self.assert_tensor(cached.h, k._held_flow(new.h,new.mu,new.tau,new.h.new_tensor([1000.])))

    def test_history_absence_shared_but_context_retained(self):
        for aligned in (False, True):
            m = model(aligned=aligned, random_k=True)
            _, s = step(m, m.initial(1))
            x, age = encoded(ages=250., slots=(0,5))
            x.requires_grad_()
            _, out = m.step(x,s,torch.tensor([1000.],dtype=torch.float64),age_ms=age)
            self.assertEqual(out.diagnostics.tolist(), [[0,0,0,0,2,0,0]])
            self.assert_tensor(out.h,k._held_flow(s.h,s.mu,s.tau,s.h.new_tensor([1000.])))
            self.assertGreater(float((out.mu-s.mu).abs().max()),0)
            out.mu.sum().backward()
            self.assertGreater(float(x.grad[:,:16].abs().sum()),0)
            _, older = step(m,s,1000,slots=(0,),ages=2000)
            self.assertEqual(older.diagnostics.tolist(),[[0,0,0,0,0,1,0]])

    def test_ring_eviction_and_ticks_do_not_evict(self):
        m = model()
        s = m.initial(1)
        for i in range(64):
            _, s = step(m,s,0 if i==0 else 1000,slots=())
        before = s.clone()
        for _ in range(70):
            _, s = step(m,s,1,slots=(),event=False)
        for name in ("prior","anchor_ms","valid","seen","cursor"):
            self.assert_tensor(getattr(s,name),getattr(before,name))
        self.assertEqual(int(s.diagnostics.sum()),0)
        _, out = step(m,s,930,slots=(0,),ages=64000)
        self.assertEqual(int(out.valid.sum()),64)
        self.assertEqual(int(out.cursor[0]),1)
        self.assertEqual(out.diagnostics.tolist(),[[0,0,0,0,0,1,0]])
        self.assertNotIn(0.,out.anchor_ms[0].tolist())
        _, edge = step(m,out,0,slots=(0,),ages=63000)
        self.assertEqual(int(edge.diagnostics[0,0]),1)
        self.assertEqual(int(edge.diagnostics[0,1]),1)

    def test_tick_split_and_no_input_replay(self):
        m = model(random_k=True)
        _, s = step(m,m.initial(1))
        _, s = step(m,s,1000,slots=())
        p, one = step(m,s,9876.5,slots=(0,),ages=1000,event=False)
        _, two = step(m,s,3000.,slots=(1,5),event=False)
        p2, two = step(m,two,6876.5,slots=(),event=False)
        self.assert_tensor(p,p2,2e-6)
        self.assert_state(one,two,2e-6)
        self.assertEqual(int(one.diagnostics.sum()),0)
        self.assert_tensor(one.mu,s.mu)
        self.assert_tensor(one.tau,s.tau)

    def test_mixed_batch_matches_independent_calls_and_partial_reset(self):
        m = model(random_k=True)
        batch = m.initial(2)
        singles = [m.initial(1),m.initial(1)]
        for index in range(4):
            xs, ags = [encoded(slots=((0,5) if row==0 else (1,)),ages=0) for row in range(2)], []
            x = torch.cat([p[0] for p in xs])
            age = torch.cat([p[1] for p in xs])
            dt = torch.tensor([0. if index<2 else 1000., index*731.5],dtype=torch.float64)
            _, batch = m.step(x,batch,dt,age_ms=age)
            for row in range(2):
                _, singles[row] = m.step(x[row:row+1],singles[row],dt[row:row+1],age_ms=age[row:row+1])
            for field in batch._fields:
                # Batched vs rowwise BLAS may round a ~1e6 ms tau by <1e-9 ms.
                self.assert_tensor(getattr(batch,field),torch.cat([getattr(s,field) for s in singles]),
                                   1e-9 if field=="tau" else 1e-14)
        reset = batch.reset(torch.tensor([True,False]))
        clean = m.initial(1)
        for field in batch._fields:
            self.assert_tensor(getattr(reset,field)[:1],getattr(clean,field))
            self.assert_tensor(getattr(reset,field)[1:],getattr(batch,field)[1:])
        _, restarted = step(m,reset,slots=(0,),ages=0)
        self.assertEqual(int(restarted.diagnostics[0,0]),1)
        self.assertEqual(int(restarted.diagnostics[0,6]),0)
        with self.assertRaisesRegex(ValueError,"ALIGNED_RESET_MASK"):
            batch.reset(torch.tensor([1,0]))

    def test_missing_rows_do_not_initialize_or_correct(self):
        m = model(random_k=True)
        x, age = encoded(2)
        x[1,:32] = 0
        _, s, current = m.step(x,m.initial(2),torch.zeros(2,dtype=torch.float64),age_ms=age,return_current=True)
        self.assertEqual(s.initialized.tolist(),[True,False])
        self.assertEqual(current["indices"].tolist(),[0])
        self.assertEqual(int(s.diagnostics[1].sum()),0)
        self.assertEqual(int(s.valid[1].sum()),1)  # an event prior, not an observation
        self.assert_tensor(s.h[1],torch.zeros_like(s.h[1]))

    def test_binary_mask_and_signed_slots(self):
        for slot in (2,3,10,5,11):
            m = simple()
            with torch.no_grad():
                m.innovation_K.zero_()
                m.innovation_K[0,slot] = 1
            _, s = step(m,m.initial(1),slots=())
            s = s._replace(initialized=torch.ones_like(s.initialized))
            values = [0.]*16
            values[slot] = -.8 if slot in (5,11) else 1.
            _, out = step(m,s,1000,slots=(slot,),values=values)
            wanted = math.tanh(-.4) if slot in (5,11) else 0.
            self.assertAlmostEqual(float(out.h[0,0]),wanted,places=13)
            self.assertEqual(int(out.diagnostics[0,6]),int(slot in (5,11)))

    def test_raw_age_required_precision_and_encoding(self):
        m = model()
        x, age = encoded()
        s, dt = m.initial(1), torch.zeros(1,dtype=torch.float64)
        with self.assertRaises(TypeError):
            m.step(x,s,dt)
        for bad in (None,age.float(),age[:,:15],age-1,age+float("nan")):
            with self.assertRaises(ValueError):
                m.step(x,s,dt,age_ms=bad)
        with self.assertRaisesRegex(ValueError,"ALIGNED_METADATA"):
            m.step(x,s,dt.float(),age_ms=age)
        for bad in (x.clone(),x.clone()):
            bad[0,32] = .01
            with self.assertRaisesRegex(ValueError,"ALIGNED_AGE_ENCODING"):
                m.step(bad,s,dt,age_ms=age)
        tiny = age.clone(); tiny[0,0] = 1e-12
        with self.assertRaisesRegex(ValueError,"ALIGNED_AGE_ENCODING"):
            m.step(x,s,dt,age_ms=tiny)  # positive raw age cannot masquerade as zero
        _, s = step(m,s,16777216.,slots=())
        _, s = step(m,s,.125,slots=())
        _, out = step(m,s,1.,slots=(0,),ages=1.125)
        self.assertEqual(int(out.diagnostics[0,0]),1)
        self.assertTrue(bool(out.seen[0,0,0]))

    def test_clipped_age_does_not_collapse_exact_stamp(self):
        m = model()
        _, s = step(m,m.initial(1),slots=())
        _, s = step(m,s,1000,slots=())
        raw = torch.full((1,16),3600001.,dtype=torch.float64)
        raw[0,1] = 3601001.
        _, out = step(m,s,3600001.,slots=(0,1),ages=raw)
        self.assertEqual(out.diagnostics.tolist(),[[2,2,0,0,0,0,0]])
        self.assertTrue(bool(out.seen[0,1,0]))
        self.assertTrue(bool(out.seen[0,0,1]))
        self.assertEqual(float((torch.log1p(raw)/k.AGE_LOG).clamp(max=1).min()),1.)

    def test_reset_flag_flushes_history_and_clock(self):
        m = model(random_k=True)
        _, s = step(m,m.initial(1))
        _, s = step(m,s,5000,slots=())
        before = s.clone()
        x, age = encoded(ages=1000,slots=(0,))
        p, reset = m.step(x,s,torch.zeros(1,dtype=torch.float64),age_ms=age,reset=True)
        p2, clean = m.step(x,m.initial(1),torch.zeros(1,dtype=torch.float64),age_ms=age)
        self.assert_state(reset,clean)
        self.assert_tensor(p,p2)
        self.assertEqual(int(reset.diagnostics[0,5]),1)
        self.assert_state(s,before)

    def test_state_clone_quiet_branch_and_bptt_no_inplace(self):
        m = model(random_k=True,learned=True)
        _, s = step(m,m.initial(1))
        original = s.clone()
        query = s.clone()
        _, q = step(m,query,2000,slots=(),event=False)
        _, future = step(m,s,1000,slots=(0,5))
        (q.h.square().sum()+future.h.square().sum()+future.prior.square().sum()).backward()
        self.assert_state(s,original)
        self.assertGreater(float(m.input.weight.grad.abs().sum()),0)
        self.assertTrue(torch.isfinite(m.innovation_K.grad).all())

    def test_gain_startup_and_all_52_parameters_learn(self):
        m = model(learned=True)
        optimizer = torch.optim.SGD(m.parameters(),lr=.01)
        def loss():
            _, s = step(m,m.initial(1))
            _, s = step(m,s,1000,slots=())
            _, s = step(m,s,2000,slots=k.CONTINUOUS,ages=2000)
            return s.h.sum()
        loss().backward()
        self.assertEqual(float(m.gain_theta.grad.abs().sum()),0.)  # K=0 at first backward
        self.assertGreater(float(m.innovation_K.grad.abs().sum()),0.)
        optimizer.step(); optimizer.zero_grad(set_to_none=True)
        before = m.gain_theta.detach().clone()
        loss().backward()
        self.assertEqual(int(torch.count_nonzero(m.gain_theta.grad)),52)
        self.assertTrue(torch.isfinite(m.gain_theta.grad).all())
        optimizer.step()
        self.assertEqual(int(torch.count_nonzero(m.gain_theta-before)),52)

    def test_historical_readout_transport_and_gain_gradients(self):
        m = model(learned=True,random_k=True)
        with torch.no_grad():
            m.gain_theta.fill_(.05)
        def loss():
            _, s = step(m,m.initial(1),slots=(1,))
            # Nonzero h at an intermediate observation makes history_U affect
            # the held rate before the delayed correction (init h/time were 0).
            _, s = step(m,s,500,slots=(1,))
            _, s = step(m,s,500,slots=())
            _, s = step(m,s,2000,slots=(0,5,11),ages=2000)
            return s.h.square().sum()
        loss().backward()
        for parameter,index in [(m.gain_theta,(0,1)),(m.head.weight,(0,0)),
                                (m.rate.bias,(0,)),(m.history_U,(0,0)),(m.innovation_K,(0,0))]:
            analytic = float(parameter.grad[index])
            original = float(parameter[index].detach())
            eps=1e-5
            with torch.no_grad():
                parameter[index]=original+eps; plus=float(loss())
                parameter[index]=original-eps; minus=float(loss())
                parameter[index]=original
            numeric=(plus-minus)/(2*eps)
            self.assertGreater(abs(analytic),1e-10)
            self.assertAlmostEqual(analytic,numeric,delta=2e-7)

    def test_gain_is_bounded_and_arrival_gap_is_not_sample_gap(self):
        m = simple(learned=True)
        with torch.no_grad():
            m.gain_theta[0,3]=2.
        _, s = step(m,m.initial(1),slots=(0,))
        _, s = step(m,s,1000,slots=())
        _, s = step(m,s,1000,slots=(0,))  # last arrival=2000
        before=s.clone()
        _, out=step(m,s,1000,slots=(0,),ages=2000)  # sample 1000, arrival 3000
        hminus=k._held_flow(before.h,before.mu,before.tau,before.h.new_tensor([1000.]))
        residual=.8-float(before.prior[0,1,0])
        gain=2/(1+math.exp(-2*math.log1p(1000)/k.AGE_LOG))
        survival=float(before.log_survival[0,1,0]-1000/before.tau[0,0])
        expected=float(hminus[0,0])+(1-abs(float(hminus[0,0])))*math.tanh(math.exp(survival)*gain*residual)
        self.assertAlmostEqual(float(out.h[0,0]),expected,places=12)
        self.assertEqual(float(out.last_arrival_ms[0,0]),3000.)
        for logit in (-1e4,1e4):
            with torch.no_grad():
                m.gain_theta.zero_();m.gain_theta[:,0]=logit
            _, end=step(m,before,1000,slots=(0,),ages=2000)
            self.assertTrue(torch.isfinite(end.h).all())
            self.assertGreater(float(end.h[0,0]-hminus[0,0]),0.)
            self.assertLessEqual(float(end.h[0,0]-hminus[0,0]),(1-abs(float(hminus[0,0])))*math.tanh(2*residual))

    def test_numerical_and_state_metadata_rejections(self):
        m=model()
        x,age=encoded()
        s=m.initial(1)
        dt=torch.zeros(1,dtype=torch.float64)
        for bad in (s._replace(cursor=torch.tensor([64])),s._replace(tau=s.tau*0),
                    s._replace(log_survival=s.log_survival+1),s._replace(now_ms=s.now_ms-1)):
            with self.assertRaises(ValueError):
                m.step(x,bad,dt,age_ms=age)
        with self.assertRaisesRegex(ValueError,"STEP_FLAGS"):
            m.step(x,s,dt,age_ms=age,event=1)
        huge=s._replace(now_ms=torch.full_like(s.now_ms,k.MAX_MS))
        with self.assertRaisesRegex(ValueError,"ALIGNED_CLOCK"):
            m.step(x,huge,dt+1,age_ms=age)
        with torch.no_grad():
            m.innovation_K.fill_(float("inf"))
        with self.assertRaisesRegex(ValueError,"HELD_NONFINITE_F32"):
            m.step(x,s,dt,age_ms=age)

    def test_export_modes_cold_replay_and_caller_rng(self):
        root=Path(tempfile.mkdtemp(prefix="aligned-cold-"))
        payload=[]
        for aligned in (False,True):
            for learned in (False,True):
                m=model(aligned=aligned,learned=learned,dtype=torch.float32,random_k=True)
                if learned:
                    with torch.no_grad():m.gain_theta.fill_(.2)
                path=root/f"model-{int(aligned)}-{int(learned)}"
                manifest=k.export_model(path,m,k.snapshot(m))
                rng=torch.get_rng_state().clone()
                loaded,actual=k.load_model(path,manifest["weightsSha256"],aligned=aligned,learned_gain=learned)
                self.assert_tensor(torch.get_rng_state(),rng)
                self.assertEqual(actual,manifest)
                self.assertFalse(any(p.requires_grad for p in loaded.parameters()))
                self.assertEqual(replay(m),replay(loaded))
                for a,l in ((not aligned,learned),(aligned,not learned)):
                    with self.assertRaisesRegex(ValueError,"ALIGNED_MANIFEST"):
                        k.load_model(path,manifest["weightsSha256"],aligned=a,learned_gain=l)
                payload.append({"path":str(path),"sha":manifest["weightsSha256"],"aligned":aligned,
                                "learned":learned,"expected":replay(m)})
        request=root/"request.json"
        request.write_text(json.dumps(payload),encoding="utf-8")
        completed=subprocess.run([sys.executable,str(Path(__file__).resolve()),"--cold",str(request)],
                                 capture_output=True,text=True,timeout=45,env=dict(os.environ))
        (root/"cold.stdout.txt").write_text(completed.stdout,encoding="utf-8")
        (root/"cold.stderr.txt").write_text(completed.stderr,encoding="utf-8")
        self.assertEqual(completed.returncode,0,completed.stderr)
        self.assertEqual(json.loads(completed.stdout),{"models":4,"maxAbs":0.0,"stateReplay":"MATCH"})

    def test_artifact_tamper_not_misrouted_as_old_format(self):
        root=Path(tempfile.mkdtemp(prefix="aligned-tamper-"))
        m=model(dtype=torch.float32)
        for index,mutate in enumerate((lambda j:j.update(format="affect-held-continuous-innovation-observation-flow-v1"),
                                       lambda j:j.update(aligned=1),lambda j:j.update(historyCapacity=63),
                                       lambda j:j.update(extra=1))):
            path=root/f"manifest-{index}"
            j=k.export_model(path,m,k.snapshot(m));mutate(j)
            (path/"manifest.json").write_text(json.dumps(j),encoding="utf-8")
            with self.assertRaisesRegex(ValueError,"ALIGNED_MANIFEST"):
                k.load_model(path,j["weightsSha256"],aligned=True,learned_gain=False)
        path=root/"new-format"
        j=k.export_model(path,m,k.snapshot(m))
        old_spec=importlib.util.spec_from_file_location("old_innovation_test",HERE.parent/"affect-held-innovation-1"/"kernel.py")
        old=importlib.util.module_from_spec(old_spec)
        old_spec.loader.exec_module(old)
        with self.assertRaisesRegex(ValueError,"INNOVATION_MANIFEST"):
            old.load_model(path,j["weightsSha256"],continuous_innovation=True)
        for label,transform in (("bytes",lambda b:bytes([b[0]^1])+b[1:]),
                                ("short",lambda b:b[:-4]),("extra",lambda b:b+b"1234")):
            path=root/label
            j=k.export_model(path,m,k.snapshot(m))
            weight=path/"weights.f32le"
            weight.write_bytes(transform(weight.read_bytes()))
            with self.assertRaises(ValueError):
                k.load_model(path,j["weightsSha256"],aligned=True,learned_gain=False)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--report")
    parser.add_argument("--cold")
    args=parser.parse_args()
    torch.set_num_threads(1)
    if args.cold:
        payload=json.loads(Path(args.cold).read_text(encoding="utf-8"))
        for item in payload:
            m,_=k.load_model(item["path"],item["sha"],aligned=item["aligned"],learned_gain=item["learned"])
            if replay(m)!=item["expected"]:
                raise AssertionError("COLD_REPLAY_MISMATCH")
        print(json.dumps({"models":len(payload),"maxAbs":0.0,"stateReplay":"MATCH"}))
        return 0
    result=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(KernelTests))
    report={"testsRun":result.testsRun,"failures":[{"test":str(t),"trace":s} for t,s in result.failures],
            "errors":[{"test":str(t),"trace":s} for t,s in result.errors],"skipped":len(result.skipped),
            "ok":result.wasSuccessful(),"python":sys.version,"torch":torch.__version__,"device":"cpu",
            "tempfileRoot":str(Path(tempfile.gettempdir()).resolve()),
            "tempBound":all(Path(os.environ.get(name,".")).resolve()==Path(tempfile.gettempdir()).resolve()
                            for name in ("TEMP","TMP","TMPDIR")),
            "sourceSha256":{name:hashlib.sha256((HERE/name).read_bytes()).hexdigest()
                            for name in ("kernel.py","test_kernel.py")}}
    if args.report:
        Path(args.report).write_text(json.dumps(report,indent=2)+"\n",encoding="utf-8")
    return 0 if result.wasSuccessful() else 1


if __name__=="__main__":
    raise SystemExit(main())
