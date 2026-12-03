"""Exercise the research sender through the same Core-owned memory and B receiver."""
import unittest
from dataclasses import replace

import torch

from campaign_model import build_arm
from campaign_slots import Grant, SlotExchange
from pilot_hf_check import small_model
from pilot_worker import same, tensor_sha
from sender_module import DeployedSender, EventSender, RightEvent, SenderOptions
from sender_warmup import SharedSender
from shared_receiver import TextView
from static_b_slots import StaticBSlots
from temporal_slots import TemporalSlots


class SenderTemporalIntegration(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(18)
        self.base = SharedSender(torch.zeros(16), key_dim=4)
        self.deployment = DeployedSender(EventSender(self.base, SenderOptions(), trainable=False), "revision")
        self.grant = Grant("s", frozenset({"vision"}), "encoder", "revision")
        self.events = []
        for i in range(5):
            hidden = torch.randn(13 + i, 2, 16).bfloat16()
            self.events.append(RightEvent(f"e{i+1}", "pair", "run", f"source-{i+1}", tensor_sha(hidden), "encoder", hidden))

    def test_actual_publication_to_receiver_revoke_and_source(self):
        full, clean = (TemporalSlots("s", 16, slots=16, tick_ns=10, clock_domain="core") for _ in range(2))
        for i, right in enumerate(self.events, 1):
            public = dict(version=i, source="vision", visible_ns=i*10, expires_ns=900, third_party=False,
                          ordinal=i, slow_landmark=True, grant=self.grant, now_ns=i*10, clock_domain="core")
            for ring in ([full] if i == 3 else [full, clean]):
                got = ring.publish_sender(self.deployment, right, **public)
                self.assertEqual(got["status"], "PUBLISHED")
                self.assertEqual(got["handle"].sha256, tensor_sha(self.base(right.hidden).unsqueeze(0)))
                self.assertEqual(ring.events[right.event].input_sha256, right.source_sha256)
        denied = full.publish_sender(self.deployment, self.events[-1], **{**public,"grant":replace(self.grant, allowed_sources=frozenset())})
        self.assertEqual(denied["status"], "DENIED")
        view = TextView(small_model().eval().requires_grad_(False))
        arm = build_arm("B", view, torch.device("cpu")).eval()
        with torch.no_grad():
            for site in arm.sites.values():
                site.gate.fill_(2.)
        layout = StaticBSlots(16, torch.device("cpu"), capacity=16, temporal=True)
        ids = torch.tensor([[5, 3, 18, 22, 9]])
        def real_read(ring, uid):
            return layout.run(ring, lambda: self.grant, lambda:50, uid, arm, view, ids, 2)
        original, first = real_read(full, "rid")
        self.assertEqual(full.revoke("s", "e3"), {"rid":2})
        full.recover_clean_prefix("rid", 2)
        current, accepted = real_read(full, "rid")
        other, reference = real_read(clean, "never-saw-e3")
        self.assertFalse(same(original, current))
        self.assertTrue(same(current, other))
        self.assertNotEqual(first["groups"], accepted["groups"])
        self.assertEqual(accepted["groups"], reference["groups"])
        self.assertEqual(accepted["sites"], [6,12,18,24,30])

    def test_deployed_sender_replays_five_independently_timed_reads(self):
        from temporal_replay import CoreContext, TemporalReplay, ring_snapshot

        tokens = torch.tensor([[5, 13, 21, 2, 11, 20, 25, 15, 22, 10, 12, 9]])
        def world(skip):
            torch.manual_seed(27)
            view = TextView(small_model().eval().requires_grad_(False))
            arm = build_arm("B", view, torch.device("cpu")).eval().requires_grad_(False)
            for site in arm.sites.values():
                site.gate.fill_(1.5)
            ring = TemporalSlots("s", 16, slots=16, tick_ns=10, clock_domain="core")
            replay = TemporalReplay(ring, "rid", arm, view)
            for i, right in enumerate(self.events, 1):
                ring.advance(i, i*10, clock_domain="core")
                if skip != i:
                    receipt = ring.publish_sender(self.deployment, right, version=i, source="vision",
                              visible_ns=i*10, expires_ns=900, third_party=False, ordinal=i, slow_landmark=True,
                              grant=self.grant, now_ns=i*10, clock_domain="core")
                    self.assertEqual(receipt["status"], "PUBLISHED")
                current = CoreContext(tokens[:, :2*i+2], i, self.grant, i, i*10, "core", ring_snapshot=ring_snapshot(ring), boundary=2*i)
                result = replay.read(lambda:current, boundary=2*i)
                self.assertEqual(result["status"], "COMMITTED", result.get("reason"))
            return ring, replay, current, result
        ring, replay, current, original = world(None)
        _, _, _, never = world(3)
        self.assertEqual(ring.revoke("s", "e3"), {"rid":6})
        rebuilt = replay.read(lambda:current)
        self.assertEqual(rebuilt["status"], "COMMITTED")
        self.assertEqual(tuple(rebuilt["logits"].shape), (1,12,262144))
        self.assertTrue(same(rebuilt["logits"], never["logits"]))
        self.assertFalse(same(rebuilt["logits"][:,6], original["logits"][:,6]))
        self.assertEqual(rebuilt["receipt"], never["receipt"])
        self.assertEqual(len(rebuilt["receipt"]["keys_values"]), 30)
        for a,b in zip(rebuilt["kv"].layers, never["kv"].layers, strict=True):
            self.assertTrue(same(a.keys,b.keys))
            self.assertTrue(same(a.values,b.values))

    def test_shared_event_store_refuses_request_bound_publications(self):
        from sender_module import BarePrompt, ids_sha
        conditional = DeployedSender(EventSender(self.base, SenderOptions(question_selector=True), trainable=False), "rev-q")
        ids = torch.tensor([[2, 7, 11]])
        prompt = BarePrompt("pair", "question", "run", "capture", "e"*64, ids_sha(ids[0].tolist()))
        question = dict(uid="one", prompt=prompt, ids=ids, embedding=torch.nn.Embedding(32,16))
        g = replace(self.grant, sender=conditional.request_revision("one", prompt, ids))
        publication = dict(version=1, source="vision", visible_ns=0, expires_ns=100, third_party=False)
        ring = TemporalSlots("s",16,clock_domain="core")
        live = dict(ordinal=1, slow_landmark=True, grant=g, now_ns=1, clock_domain="core")
        self.assertEqual(ring.publish_sender(conditional,self.events[0],**publication,**live,**question),
                         {"status":"REQUEST_SCOPED_SENDER"})
        handle,wire,_ = conditional.build_publication(self.events[0],session="s",**publication,**question)
        self.assertEqual(ring.publish(handle,wire,**live), "REQUEST_SCOPED_SENDER")
        self.assertFalse(ring.events)
        exchange = SlotExchange(16)
        self.assertEqual(exchange.publish(handle,wire), "PUBLISHED")
        self.assertEqual(exchange.acquire(g,1)[2], "WRONG_REQUEST_SCOPE")
        self.assertEqual(exchange.acquire(g,1,uid="two",prompt_ids_sha256=prompt.ids_sha256)[2], "WRONG_REQUEST_SCOPE")
        self.assertEqual(exchange.acquire(g,1,uid="one",prompt_ids_sha256="0"*64)[2], "WRONG_REQUEST_SCOPE")
        read,actual,reason=exchange.acquire(g,1,uid="one",prompt_ids_sha256=prompt.ids_sha256)
        self.assertEqual(reason,"ALLOWED")
        self.assertEqual(tensor_sha(actual),handle.sha256)
        self.assertEqual(exchange.finish(read,g,1,"two",{},completed=True)["reason"], "WRONG_REQUEST_SCOPE")

    def test_wrong_expected_event_releases_ticket_before_any_second_clock(self):
        exchange = SlotExchange(16)
        got = self.deployment.publish(exchange, self.events[0], session="s", version=1, source="vision",
                                      visible_ns=1, expires_ns=90, third_party=False)
        wrong = replace(got["handle"], event="wrong")
        def run_bare(wire, _):
            self.assertIsNone(wire)
            return 42, {"stock":True,"wire_sha256":None}
        for _ in range(2):
            times = iter([2])
            row, _, receipt = self.deployment.read_at_boundary(exchange, lambda:self.grant, lambda:next(times),
                                                               "rid", run_bare, expected_handle=wrong)
            self.assertEqual((42,"WRONG_EVENT_OR_VERSION"), (row,receipt["reason"]))
            self.assertEqual(exchange.readers, {})


if __name__ == "__main__":
    unittest.main()
