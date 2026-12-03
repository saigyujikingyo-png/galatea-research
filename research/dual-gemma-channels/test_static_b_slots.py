import unittest
from dataclasses import replace
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier

import torch

from campaign_model import build_arm, forward
from campaign_slots import Grant, SlotExchange, SlotHandle
from pilot_hf_check import small_model
from pilot_worker import same, tensor_sha
from shared_receiver import TextView
from static_b_slots import ModelBinding, StaticBSlots, receiver_dispatch_lock


class FixedExternalSlots(unittest.TestCase):
    def test_changes_of_width_version_and_permission_on_same_addresses(self):
        torch.set_num_threads(1)
        torch.manual_seed(13)
        device = torch.device("cpu")
        view = TextView(small_model().eval().requires_grad_(False))
        adapter = build_arm("B", view, device).eval()
        for site in adapter.sites.values():
            site.gate.data.fill_(1.0)
        route = StaticBSlots(16, device)
        exchange = SlotExchange(16, capacity=64)
        g = Grant("s", frozenset({"vision"}), "enc", "send")
        ids = torch.tensor([[2, 3, 4, 5]])
        pointers = [t.data_ptr() for t in (route.data, route.valid, route.versions, route.selector, route.ceiling)]
        base = view(input_ids=ids, use_cache=False).logits[0,-1]
        wires = []
        for version, size in enumerate((8, 32, 64, 8), 1):
            wire = torch.randn(1, size, 16).bfloat16()
            wires.append(wire)
            handle = SlotHandle("s", str(version), version, "vision", "enc", "send", 0, 50, False, tensor_sha(wire))
            self.assertEqual(exchange.publish(handle,wire), "PUBLISHED")
            row, result = route.run(exchange, lambda:g, lambda:1, "request", adapter, view, ids, 2)
            self.assertEqual(result["version"], version)
            self.assertEqual(result["first_affected"], 2)
            self.assertEqual(route.valid[route.bank].sum().item(), size)
            self.assertEqual(route.data[route.bank,size:].count_nonzero().item(), 0)
            self.assertFalse(same(row, base))
            if size == 8:
                eager = forward("B", adapter, view, ids, 2, wire, "matched")[0]
                self.assertTrue(torch.allclose(eager.float(), row.float(), rtol=0, atol=1e-4))
        self.assertEqual([t.data_ptr() for t in (route.data,route.valid,route.versions,route.selector,route.ceiling)], pointers)
        partial = replace(g,caps=(1.,0.,.5,0.,0.))
        row, read = route.run(exchange,lambda:partial,lambda:1,"partial",adapter,view,ids,2)
        self.assertEqual(read["sites"],[6,18])
        expected=forward("B", adapter, view, ids, 2, wires[-1], "matched", caps=partial.caps)[0]
        self.assertTrue(torch.allclose(expected.float(),row.float(),rtol=0,atol=1e-4))
        closed = replace(g,caps=(0,)*5)
        grants = iter((g,closed))
        row, receipt=route.run(exchange,lambda:next(grants),lambda:1,"revoked",adapter,view,ids,2)
        self.assertTrue(same(row,base))
        self.assertEqual(receipt["reason"],"CLOSED")
        self.assertNotIn("revoked",exchange.revoke("s","4"))
        self.assertTrue(same(route.run(exchange,lambda:g,lambda:99,"expired",adapter,view,ids,2)[0],base))



    def test_abort_with_broken_clock_and_version_ownership(self):
        torch.set_num_threads(1)
        view = TextView(small_model().eval().requires_grad_(False))
        adapter = build_arm("B", view, torch.device("cpu")).eval()
        exchange = SlotExchange(16, capacity=64)
        payload = torch.randn(1, 8, 16).bfloat16()
        valid = SlotHandle("s","one",1,"v","enc","send",0,100,False,tensor_sha(payload))
        with self.assertRaises(ValueError):
            exchange.publish(replace(valid,version=2**63),payload)
        self.assertEqual(exchange.publish(valid,payload),"PUBLISHED")
        grant = Grant("s",frozenset({"v"}),"enc","send")
        route = StaticBSlots(16,"cpu")
        ids = torch.tensor([[2,3,4]])
        def second_read_fails():
            yield 1
            raise OSError("clock disconnected")
        for _ in range(2):
            clock = second_read_fails().__next__
            with self.assertRaisesRegex(OSError,"clock disconnected"):
                route.run(exchange, lambda:grant, clock, "failed", adapter, view, ids, 1)
            self.assertFalse(exchange.readers)
        self.assertEqual(exchange.publish(replace(valid,version=2),payload),"PUBLISHED")
        route._empty_for_capture()
        for field in (route.data, route.valid, route.versions, route.ceiling, route.selector, route.boundary):
            self.assertEqual(field.count_nonzero().item(), 0)

    def test_static_receiver_and_weight_binding(self):
        torch.set_num_threads(1)
        view = TextView(small_model().eval().requires_grad_(False))
        ids = torch.tensor([[2, 7, 24, 3]])
        adapter = build_arm("B",view,torch.device("cpu")).eval()
        with torch.no_grad():
            fixed = view.for_static_bucket(ids)
            for tokens in (ids, ids.flip(1)):
                fixed.validate_tokens(tokens)
                self.assertTrue(same(view(input_ids=tokens).logits, fixed(input_ids=tokens).logits))
            with self.assertRaisesRegex(ValueError,"media placeholders"):
                fixed.validate_tokens(torch.full_like(ids,view.network.config.image_token_id))
            binding = ModelBinding(adapter,view)
            site = next(iter(adapter.sites.values()))
            site.gate.fill_(0.3)
            binding.verify()
            site.gate = torch.nn.Parameter(site.gate.clone())
            with self.assertRaisesRegex(RuntimeError,"storage or execution mode"):
                binding.verify()

    def test_concurrent_buckets_share_receiver_hook_scope(self):
        torch.set_num_threads(1)
        torch.manual_seed(31)
        device = torch.device("cpu")
        first = TextView(small_model().eval().requires_grad_(False))
        second = TextView(first.network)
        self.assertIs(receiver_dispatch_lock(first),receiver_dispatch_lock(second))
        ids = torch.tensor([[2,3,4,5]])
        routes = []
        for i,view in enumerate((first,second)):
            adapter = build_arm("B",view,device).eval()
            for site in adapter.sites.values():
                site.gate.data.fill_(1.0)
            route = StaticBSlots(16,device)
            x = SlotExchange(16,capacity=64)
            wire = torch.randn(1,8,16).bfloat16()
            name = f"session-{i}"
            grant = Grant(name,frozenset({"v"}),"enc","send")
            handle = SlotHandle(name,"e",1,"v","enc","send",0,9,False,tensor_sha(wire))
            self.assertEqual(x.publish(handle,wire),"PUBLISHED")
            routes.append((route,x,grant,adapter,view))
        gate = Barrier(2)
        def run(case, together):
            route,x,g,adapter,view = case
            if together:
                gate.wait(timeout=10)
            scores, receipt = route.run(x,lambda:g,lambda:1,"uid",adapter,view,ids,2)
            self.assertEqual(receipt["session"],g.session)
            return scores
        expected = [run(case,False) for case in routes]
        self.assertFalse(same(*expected))
        with ThreadPoolExecutor(max_workers=2) as pool:
            calls = [pool.submit(run,case,True) for case in routes]
            for exp,call in zip(expected,calls):
                self.assertTrue(same(exp,call.result(timeout=20)))


if __name__ == "__main__":
    unittest.main()
