"""Temporal slot reconciliation on the registered full-prefill B receiver."""
import unittest
from contextlib import ExitStack
from dataclasses import replace

import torch

from campaign_model import build_arm
from campaign_slots import Grant, SlotHandle
from pilot_hf_check import small_model
from pilot_worker import same, tensor_sha
from shared_receiver import TextView
from static_b_slots import StaticBSlots
from temporal_slots import TemporalSlots


class TemporalMemory(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.g = Grant("session", frozenset({"vision"}), "encoder", "sender")
        self.r = self.ring()
        rng = torch.Generator().manual_seed(77)
        self.wires = {i: torch.randn(1, 8, 16, generator=rng).bfloat16() for i in range(1, 6)}

    def ring(self, *, tick_ns=10, **options):
        return TemporalSlots("session", 16, tick_ns=tick_ns, clock_domain="core-boot", **options)

    def publish(self, r, seq, *, version=None, time=None, event=None, x=None, expires=10000,
                third=False, slow=True, permission=None):
        x = self.wires[seq] if x is None else x
        time = 10 * seq if time is None else time
        h = SlotHandle("session", event or str(seq), version or seq, "vision", "encoder", "sender",
                       10 * seq, expires, third, tensor_sha(x))
        result = r.publish(h, x, ordinal=seq, slow_landmark=slow, grant=permission or self.g,
                           now_ns=time, clock_domain="core-boot")
        return result, h

    def consume(self, r, t, *, uid="uid", boundary=2, grant=None):
        g = grant or self.g
        read, x, status = r.acquire(g, t)
        self.assertEqual(status, "ALLOWED")
        observed = {"stock": False, "wire_sha256": tensor_sha(x), "slot_lags": read.handle.lags,
                    "caps": g.caps, "sites": [6, 12, 18, 24, 30], "first_affected": boundary, "read_position": 5}
        return r.finish(read, g, t, uid, observed, completed=True)

    def test_revision_revoke_expiry_and_policy_use_actual_committed_positions(self):
        self.publish(self.r, 1, expires=70)
        self.assertTrue(self.consume(self.r, 12)["commit"])
        self.publish(self.r, 2)
        self.assertTrue(self.consume(self.r, 20, uid="next", boundary=3)["commit"])
        self.assertEqual(self.r.rebuild_from(replace(self.g, max_rms=0.01), 21), {"uid": 2, "next": 3})
        self.assertEqual(self.r.rebuild_from(replace(self.g, caps=(1., 1., .5, 1., 1.)), 22), {"uid": 2, "next": 3})
        with self.assertRaises(ValueError):
            self.r.rebuild_from(replace(self.g, session="other"), 23)
        self.assertEqual(self.publish(self.r, 1, version=3, time=24, x=self.wires[3])[0], "PUBLISHED")
        self.assertEqual(self.r.rebuild_from(self.g, 24), {"uid": 2, "next": 3})
        self.r.recover_clean_prefix("uid", 2)
        self.assertEqual(self.r.rebuild_from(self.g, 24), {"next": 3})
        self.assertEqual(self.r.revoke("foreign", "1"), {})
        self.assertEqual(self.r.revoke("session", "1"), {"next": 3})
        self.assertIn(self.publish(self.r, 1, version=4, time=25)[0], ("STALE_OR_REVOKED", "REVOKED_OR_OUTSIDE_WINDOW"))
        r = self.ring()
        self.publish(r, 1, expires=12)
        self.consume(r, 11)
        r.advance(2, 12, clock_domain="core-boot")
        self.assertEqual(r.rebuild_from(self.g, 12), {"uid": 2})
        self.assertTrue(all(bank is None for bank in r.buffers))

    def test_owned_payload_mutation_pending_read_and_rebuild(self):
        x = self.wires[1].clone()
        result, handle = self.publish(self.r, 1, x=x)
        self.assertEqual(result, "PUBLISHED")
        x.zero_()
        a, borrowed, _ = self.r.acquire(self.g, 10)
        self.assertEqual(tensor_sha(borrowed), handle.sha256)
        b, _, _ = self.r.acquire(self.g, 10)
        borrowed.add_(1)
        physical = dict(stock=False, caps=self.g.caps, wire_sha256=handle.sha256, slot_lags=a.handle.lags,
                        sites=[6], first_affected=1, read_position=3)
        self.assertFalse(self.r.finish(a, self.g, 10, "lost", physical, completed=True)["commit"])
        good, z, _ = self.r.acquire(self.g, 11)
        self.assertEqual(tensor_sha(z), handle.sha256)
        self.assertNotEqual(good.slot, b.slot)
        self.r.abort(b)
        self.assertIsNone(self.r.buffers[b.slot])
        self.r.disconnect()
        self.assertFalse(self.r.finish(good, self.g, 11, "stale", physical, completed=True)["commit"])
        self.assertEqual(self.r.buffers, [None, None])
        self.assertEqual(self.r.revoke("session", "1"), {})

    def test_pinned_read_revalidated_during_actual_execution(self):
        self.publish(self.r, 1)
        calls = []
        def execute(x, g, ages):
            calls.append(x is not None)
            if x is None:
                return 0, {"stock": True, "wire_sha256": None}
            self.r.revoke("session", "1")
            return 42, {"stock": False, "wire_sha256": tensor_sha(x), "slot_lags": ages,
                        "caps": g.caps, "sites": [6], "first_affected": 1, "read_position": 2}
        row, _, result = self.r.read_at_boundary(lambda: self.g, lambda: 10, "unstable", execute)
        self.assertEqual((row, calls), (0, [True, False]))
        self.assertEqual(result["reason"], "CONTRIBUTOR_CHANGED")
        self.assertEqual(self.r.uses, {})
        self.assertEqual(self.r.buffers, [None, None])

    def test_permissions_gaps_deterministic_capacity_and_private_source(self):
        private = replace(self.g, third_party_allowed=True)
        result, _ = self.publish(self.r, 1, third=True)
        self.assertEqual(result, "DENIED")
        self.publish(self.r, 1, third=True, permission=private)
        self.assertIsNone(self.r.acquire(self.g, 11)[0])
        self.consume(self.r, 11, grant=private)
        self.assertEqual(self.r.rebuild_from(self.g, 11), {"uid": 2})
        self.assertEqual(self.r.acquire(replace(private, caps=(0,)*5), 11)[2], "NO_ELIGIBLE_EVENT")
        default = self.ring(slots=32, tick_ns=100)
        sparse = self.ring(slots=32, fast_recent=8, tick_ns=100)
        for ordinal in range(1, 81):
            # One time-bucket spans ten physical observations; only a registered landmark enters the slow bank.
            for ring in (default, sparse):
                time = 10 * ordinal
                h = SlotHandle("session", str(ordinal), ordinal, "vision", "encoder", "sender", time, 10000, False,
                               tensor_sha(self.wires[1]))
                self.assertEqual(ring.publish(h, self.wires[1], ordinal=ordinal, slow_landmark=ordinal % 10 == 0,
                                 grant=self.g, now_ns=time, clock_domain="core-boot"), "PUBLISHED")
                self.assertLessEqual(len(ring.events), 16)
        self.assertEqual(set(default.events), {str(n) for n in range(65,81)})
        self.assertIn("10", sparse.events)
        sparse.advance(110, 1100, clock_domain="core-boot")
        self.assertNotIn("10", sparse.events)
        self.assertIn("50", sparse.events)
        with self.assertRaises(ValueError):
            sparse.advance(110, 1099, clock_domain="core-boot")
        a, x, _ = sparse.acquire(self.g, 1100)
        self.assertTrue(all(v > 0 for v in a.handle.lags))
        self.assertLessEqual(x.shape[1], 24)
        sparse.abort(a)

    def test_disconnected_owners_cannot_starve_or_reuse_new_epoch_banks(self):
        self.publish(self.r, 1)
        self.consume(self.r, 10, uid="emitted")
        old1, a, _ = self.r.acquire(self.g, 10)
        self.publish(self.r, 2)
        old2, b, _ = self.r.acquire(self.g, 20)
        pointers = {a.data_ptr(), b.data_ptr()}
        self.assertEqual(len(pointers), 2)
        self.r.disconnect()
        self.assertFalse(self.r.readers)
        self.assertEqual(self.r.rebuild_from(self.g, 20), {"emitted":2})
        self.publish(self.r, 3)
        fresh, c, _ = self.r.acquire(self.g, 30)
        self.assertNotIn(c.data_ptr(), pointers)
        self.assertFalse(self.r.finish(old1, self.g, 30, "lost", {}, completed=True)["commit"])
        self.r.abort(old2)
        self.assertEqual(len(self.r.readers), 1)
        self.r.abort(fresh)

    def test_foreign_clock_cannot_expire_local_event_and_slow_age_uses_read_boundary(self):
        self.publish(self.r, 1, expires=50)
        foreign = replace(self.g, session="other")
        self.assertEqual(self.r.acquire(foreign, 60), (None,None,"DENIED"))
        self.consume(self.r, 11)
        self.publish(self.r, 2)
        read, x, _ = self.r.acquire(self.g, 20)
        self.assertEqual(read.handle.lags[-1], 2)
        ph=dict(stock=False,wire_sha256=tensor_sha(x),slot_lags=read.handle.lags,caps=self.g.caps,
                sites=[6,12,18,24,30],first_affected=1,read_position=3)
        result=self.r.finish(read,self.g,30,"snapshot",ph,completed=True)
        self.assertTrue(result["commit"])
        self.assertEqual((result["read_ns"], result["commit_ns"]), (20,30))
        next_read, _, _ = self.r.acquire(self.g, 30)
        self.assertEqual(next_read.handle.lags[-1],3)
        self.r.abort(next_read)

    def test_real_edge_and_thl1_decoders_bind_inputs_to_projection(self):
        from pathlib import Path
        import json
        import subprocess

        program = """
        import {createTemporalIngress} from './temporal_ingress.ts';
        import {encodeThalamus} from '../../src/thalamus-bus.ts';
        const input=createTemporalIngress({session:'session',body:'edge',featureClock:'sensor',coreClock:'core-boot',
          busDomain:5n,busAdapters:{body:2},nowMs:()=>10,maxTransitMs:1});
        const e=input.edge({iface:'edge-perception/0.5',kind:'affect_features',session:'session',body_id:'edge',
          seq:2,t_start:0,t_end:1,clock:'sensor',sourceRef:{session:'session',body_id:'edge',seq:1},
          groups:{D6:{values:[1,2,3,4,5,6],mask:[true,false,true,false,true,false],sourceVersion:'d6'}}},4,50);
        const t=input.thalamus(encodeThalamus({channel:'body',status:'fresh',adapter:2,clock_domain:5n,
          seq:1n,turn:0n,revision:0n,edge_elapsed_ms:2,values:new Float32Array(6).fill(3)}),50);
        console.log(JSON.stringify([e,t]));
        """
        proc = subprocess.run(["node","--input-type=module","-e",program], cwd=Path(__file__).parent,
                              text=True, encoding="utf-8", capture_output=True, check=True)
        rows = json.loads(proc.stdout)
        grant = replace(self.g, allowed_sources=frozenset(r["source"] for r in rows))
        for i, origin in enumerate(rows, 1):
            # Shape-only test projector; the real learned projection comes from the registered sender.
            values = torch.tensor(origin["groups"][0]["values"])
            payload = values.repeat(22)[:128].reshape(1,8,16).bfloat16()
            h = SlotHandle("session",origin["event"],i,origin["source"],"encoder","sender",
                           int(origin["visibleNs"]),int(origin["expiresNs"]), False,tensor_sha(payload))
            arguments = dict(ordinal=i, slow_landmark=False, grant=grant, now_ns=h.visible_ns)
            submit = self.r.publish_projected
            with self.assertRaises(ValueError):
                submit(origin, "0"*64, h, payload, **arguments)
            with self.assertRaises(ValueError):
                submit(origin, origin["sourceSha256"], replace(h, expires_ns=h.expires_ns+1), payload, **arguments)
            self.assertEqual(submit(origin, origin["sourceSha256"],h,payload,**arguments), "PUBLISHED")
            result = self.consume(self.r, h.visible_ns, uid="edge-"+str(i), grant=grant)
            self.assertEqual(result["contributors"][0]["input_sha256"],origin["sourceSha256"])
        self.assertEqual([r["source"] for r in rows],["edge-perception/0.5","THL1/body"])

    def test_removed_event_equals_never_seen_in_actual_full_receiver_and_kv(self):
        torch.manual_seed(13)
        device = torch.device("cpu")
        view = TextView(small_model().eval().requires_grad_(False))
        adapter = build_arm("B", view, device).eval()
        for site in adapter.sites.values():
            site.gate.data.fill_(2.)
        r, twin = self.r, self.ring()
        for seq in range(1, 6):
            self.publish(r, seq)
            if seq != 3:
                self.publish(twin, seq)
        layout = StaticBSlots(16, device, capacity=16, temporal=True)
        ids = torch.tensor([[2, 7, 13, 11, 19, 5]])
        def observed(ring, uid):
            state = {}
            def request(_module, _args, kwargs):
                self.assertIsNone(kwargs.get("past_key_values"))
                return _args, {**kwargs, "use_cache": True}
            def result(_module, _args, out):
                state["kv"] = tuple((tensor_sha(layer.keys), tensor_sha(layer.values))
                                    for layer in out.past_key_values.layers)
            def positions(_module, _args, kwargs):
                state["position"] = kwargs["position_ids"][0].tolist()
            with ExitStack() as hooks:
                hooks.callback(view.network.register_forward_pre_hook(request, with_kwargs=True).remove)
                hooks.callback(view.network.register_forward_hook(result).remove)
                hooks.callback(view.model.layers[0].register_forward_pre_hook(positions, with_kwargs=True).remove)
                scores, receipt = layout.run(ring, lambda:self.g, lambda:50, uid, adapter, view, ids, 2)
            self.assertEqual(len(state["kv"]), 30)
            self.assertEqual(state["position"], list(range(6)))
            self.assertFalse(layout.data.any())
            return scores, receipt, state
        before, first, old = observed(r, "session-request")
        self.assertEqual(r.revoke("session", "3"), {"session-request": 2})
        r.recover_clean_prefix("session-request", 2)
        after, receipt, clean = observed(r, "session-request")
        expected, baseline, separate = observed(twin, "never-e3")
        self.assertNotEqual(first["sha256"], receipt["sha256"])
        self.assertFalse(same(before, after))
        self.assertNotEqual(old["kv"], clean["kv"])
        self.assertTrue(same(after, expected))
        self.assertEqual(receipt["groups"], baseline["groups"])
        self.assertEqual(clean, separate)
        self.assertEqual(receipt["sites"], [6,12,18,24,30])
        self.assertEqual(r.rebuild_from(self.g, 50), {})


if __name__ == "__main__":
    unittest.main()
