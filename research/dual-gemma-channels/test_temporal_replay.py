"""Synthetic CPU checks for per-boundary reception and a clean, revoked-event replay."""
import json
import os
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import torch

from campaign_model import build_arm
from campaign_slots import Grant, SlotHandle
from pilot_hf_check import small_model
from pilot_worker import tensor_sha
from shared_receiver import TextView
from temporal_replay import CoreContext, TemporalReplay, ring_snapshot
from temporal_slots import TemporalSlots


def new_receiver():
    torch.manual_seed(1703)
    view = TextView(small_model().eval().requires_grad_(False))
    adapter = build_arm("B", view, torch.device("cpu")).eval().requires_grad_(False)
    with torch.no_grad():
        for unit in adapter.sites.values():
            unit.gate.fill_(1.5)
    return adapter, view


class Timeline(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.text = torch.tensor([[199, 284, 550, 587, 26, 94, 233, 712, 49, 204, 88, 73]])
        cls.grant = Grant("session", frozenset({"vision"}), "encoder", "sender", True)

    def world(self, **kw):
        adapter, view = new_receiver()
        ring = TemporalSlots("session", 16, tick_ns=10, clock_domain="boot", **kw)
        return ring, TemporalReplay(ring, "request", adapter, view)

    def note(self, ring, k, *, slow=True, expires=1000):
        wire = torch.randn(1,8,16, generator=torch.Generator().manual_seed(k)).bfloat16()
        handle = SlotHandle("session", f"e{k}", k, "vision", "encoder", "sender", k*10,
                            expires, True, tensor_sha(wire))
        self.assertEqual(ring.publish(handle, wire, ordinal=k, slow_landmark=slow, grant=self.grant,
                          now_ns=k*10, clock_domain="boot", input_sha256=tensor_sha(wire + 1)), "PUBLISHED")

    def at(self, ring, k, grant=None):
        return CoreContext(self.text[:,:2*k+2], k, grant or self.grant, k, 10*k, "boot", ring_snapshot(ring), boundary=2*k)

    def history(self, missing=None):
        ring, replay = self.world()
        results = []
        for k in range(1, 6):
            ring.advance(k, 10*k, clock_domain="boot")
            if k != missing:
                self.note(ring, k)
            caps = (.5,1.,0.,1.,.25) if k==2 else self.grant.caps
            c = self.at(ring, k, replace(self.grant,caps=caps))
            got = replay.read(lambda: c, boundary=2*k)
            self.assertEqual(got["status"], "COMMITTED", got)
            results.append(got)
        return ring, replay, results

    def test_five_reads_revoke_third_matches_independent_never_world(self):
        ring, replay, history = self.history()
        twin, twin_replay, baseline = self.history(missing=3)
        before = history[-1]
        self.assertEqual(ring.revoke("session","e3"), {"request":6})
        c=self.at(ring, 5)
        rebuilt=replay.read(lambda:c)
        self.assertEqual(rebuilt["status"],"COMMITTED")
        expected=baseline[-1]
        self.assertEqual(rebuilt["receipt"],expected["receipt"])
        self.assertEqual(rebuilt["logits"].shape,(1,12,262144))
        self.assertTrue(torch.equal(rebuilt["logits"].view(torch.int16),expected["logits"].view(torch.int16)))
        self.assertTrue(torch.equal(before["logits"][:,:6].view(torch.int16),
                                    rebuilt["logits"][:,:6].view(torch.int16)))
        self.assertFalse(torch.equal(before["logits"][:,6].view(torch.int16),
                                     rebuilt["logits"][:,6].view(torch.int16)))
        kv_changed = []
        for layer,(r,s,u) in enumerate(zip(rebuilt["kv"].layers,expected["kv"].layers,before["kv"].layers,strict=True),1):
            for name in ("keys","values"):
                rv,sv,uv=(getattr(cache,name) for cache in (r,s,u))
                self.assertTrue(torch.equal(rv.view(torch.int16),sv.view(torch.int16)))
                if not torch.equal(rv.view(torch.int16),uv.view(torch.int16)):
                    kv_changed.append([layer,name])
        self.assertEqual(len(rebuilt["kv"].layers),30)
        self.assertGreater(len(kv_changed),0)
        self.assertEqual(rebuilt["receipt"]["positions"],list(range(12)))
        self.assertEqual(ring.earliest,twin.earliest)
        self.assertNotIn(("session","e3","request"),ring.earliest)
        self.assertEqual(len(twin_replay.frames),5)
        frames=rebuilt["receipt"]["frames"]
        self.assertEqual([f["groups"][0]["members"][0]["event"] for f in frames],["e1","e2","e2","e4","e5"])
        self.assertEqual([f["ordinal"] for f in frames],[1,2,3,4,5])
        self.assertEqual([s["layer"] for s in rebuilt["receipt"]["sites"]],[6,12,18,24,30])
        offsets=[sum(len(p["positions"]) for p in frames[:i]) for i in range(5)]
        for site,n in zip(rebuilt["receipt"]["sites"],range(5),strict=True):
            mask=torch.zeros(1,12,sum(len(f["positions"]) for f in frames),dtype=torch.bool)
            caps=torch.zeros(12)
            positions=[]
            for f,offset in zip(frames,offsets,strict=True):
                a,b=f["boundary"],f["end"]
                for group in f["groups"]:
                    positions.extend([max(a-1,0)-group["age_code"]]*8)
                caps[a:b]=f["caps"][n]
                if f["caps"][n]>0:
                    mask[:,a:b,offset:offset+len(f["positions"])]=True
            self.assertEqual(tensor_sha(mask),site["mask_sha256"])
            self.assertEqual(site["caps"],caps.tolist())
            self.assertEqual(site["slot_positions"],positions)
        # Counterexample: let only the final observation act on all original query rows.
        naive_ring, naive_replay=self.world()
        for k in (1,2,4,5):
            self.note(naive_ring,k)
        naive=naive_replay.read(lambda:replace(c,ring_snapshot=ring_snapshot(naive_ring),boundary=2),boundary=2)
        self.assertEqual(naive["status"],"COMMITTED")
        naive_diff=(naive["logits"].view(torch.int16)!=rebuilt["logits"].view(torch.int16)).sum(-1)[0].tolist()
        self.assertGreater(naive_diff[2],0)
        evidence=os.environ.get("GALATEA_TEMPORAL_REPLAY_RECEIPT")
        if evidence:
            def rows(x):
                return [tensor_sha(t) for t in x["logits"][0]]
            result={"device":"cpu","fixture":"30-layer BF16 Gemma4 eager","capture":"actual forward hooks and HF KV",
                    "read_lengths":[x["logits"].shape[1] for x in history],
                    "physical_ordinals":[x["receipt"]["frames"][-1]["ordinal"] for x in baseline],
                    "before":before["receipt"],"revoked":rebuilt["receipt"],"never":expected["receipt"],
                    "before_vocab_rows":rows(before),"revoked_vocab_rows":rows(rebuilt),"never_vocab_rows":rows(expected),
                    "changed_kv_on_withdrawal":kv_changed,"naive_latest_different_words_per_position":naive_diff,
                    "rebuild_attempts":replay.attempts,"never_attempts":twin_replay.attempts}
            with Path(evidence).open("x",encoding="utf8") as stream:
                json.dump(result,stream,sort_keys=True,indent=2)

    def test_foreign_clock_cannot_advance_or_expire_the_ring(self):
        ring, replay = self.world()
        self.note(ring, 1, expires=80)
        original = self.at(ring, 1)
        wrong = replace(original, now_ns=90000, clock_domain="other-boot")
        self.assertEqual(replay.read(lambda:wrong, boundary=2), {"status":"WRONG_CORE_CLOCK_DOMAIN"})
        self.assertEqual(ring.clock_ns, 10)
        reads = iter((original, wrong))
        self.assertEqual(replay.read(lambda:next(reads), boundary=2), {"status":"WRONG_CORE_CLOCK_DOMAIN"})
        self.assertEqual(ring.clock_ns, 10)
        self.assertFalse(replay.frames)
        self.assertEqual(replay.read(lambda:original, boundary=2)["status"], "COMMITTED")

    def test_failed_execution_and_core_races_keep_prior_ledger_then_retry(self):
        ring,replay=self.world()
        self.note(ring,1)
        c=self.at(ring, 1)
        self.assertEqual(replay.read(lambda:c,boundary=2)["status"],"COMMITTED")
        old=(replay.frames,dict(ring.uses),dict(ring.earliest))
        self.note(ring,2)
        two=self.at(ring, 2)
        edited=two.ids.clone()
        edited[0,0]+=1
        for after,reason in ((replace(two,ids=edited),"COMMITTED_PREFIX_CHANGED"),
                             (replace(two,grant=replace(self.grant,third_party_allowed=False),
                                      policy_revision=3),"AUTHORITY_CHANGED_DURING_PREFILL")):
            samples=iter((two,after))
            self.assertEqual(replay.read(lambda:next(samples),boundary=4),{"status":reason})
            self.assertEqual((replay.frames,ring.uses,ring.earliest),old)
        with patch.object(replay.receiver.network,"forward",side_effect=RuntimeError("fixture execution failure")):
            with self.assertRaisesRegex(RuntimeError,"fixture execution failure"):
                replay.read(lambda:two,boundary=4)
        self.assertEqual((replay.frames,ring.uses,ring.earliest),old)
        self.assertEqual(replay.read(lambda:two,boundary=4)["status"],"COMMITTED")
        self.assertEqual([x["status"] for x in replay.attempts],
            ["COMMITTED","COMMITTED_PREFIX_CHANGED","AUTHORITY_CHANGED_DURING_PREFILL","EXECUTION_FAILED","COMMITTED"])
        self.assertEqual(replay.read(lambda:replace(two,ids=edited)),{"status":"COMMITTED_PREFIX_CHANGED"})
        self.assertEqual(replay.read(lambda:replace(two,policy_revision=1)),{"status":"STALE_POLICY_REVISION"})
        self.assertEqual(replay.read(lambda:replace(two,grant=replace(self.grant,caps=(0.,)*5))),
                         {"status":"STALE_POLICY_REVISION"})

    def test_no_retained_third_party_bytes_lost_source_and_new_policy(self):
        ring,replay=self.world(horizon=2,fast_recent=2,slots=16)
        self.note(ring,1,slow=False)
        c=self.at(ring, 1)
        held=replay.read(lambda:c,boundary=2)
        self.assertEqual(held["status"],"COMMITTED")
        self.assertFalse(any(isinstance(v,torch.Tensor) for v in vars(replay.frames[0].members[0]).values()))
        ring.advance(9,90,clock_domain="boot")
        now=replace(c,now_ns=90,ring_snapshot=ring_snapshot(ring))
        old=dict(ring.uses)
        self.assertEqual(replay.read(lambda:now),{"status":"NEED_CLEAN_PARENT_MISSING_ORIGINAL"})
        self.assertEqual(ring.uses,old)
        denied=replace(now,grant=replace(self.grant,third_party_allowed=False),policy_revision=2)
        blank=replay.read(lambda:denied)
        self.assertEqual(blank["status"],"COMMITTED")
        self.assertEqual(blank["receipt"]["sites"],[])
        stock_ring, stock_replay=self.world(horizon=2,fast_recent=2,slots=16)
        stock_ring.advance(1,90,clock_domain="boot")
        stock=stock_replay.read(lambda:replace(denied,ring_snapshot=ring_snapshot(stock_ring)),boundary=2)
        self.assertEqual(blank["receipt"]["keys_values"],stock["receipt"]["keys_values"])
        self.assertTrue(torch.equal(blank["logits"],stock["logits"]))
        self.assertFalse(ring.uses)
        ring.disconnect()
        self.assertEqual(replay.read(lambda:denied),{"status":"NEED_CLEAN_PARENT_DISCONNECTED"})

    def test_core_binds_first_affected_token_at_both_snapshots(self):
        ring, replay = self.world()
        self.note(ring, 1)
        selected = self.at(ring, 1)
        self.assertEqual(replay.read(lambda:selected, boundary=1), {"status":"CORE_BOUNDARY_MISMATCH"})
        samples = iter((selected, replace(selected, boundary=1)))
        self.assertEqual(replay.read(lambda:next(samples), boundary=2), {"status":"CORE_BOUNDARY_MISMATCH"})
        self.assertFalse(replay.frames)
        self.assertFalse(ring.uses)
        original = replay.read(lambda:selected, boundary=2)
        self.assertEqual(original["receipt"]["sites"][0]["allowed_per_query"], [0,0,8,8])
        past = replay.read(lambda:replace(selected, boundary=None))
        self.assertEqual(past["receipt"], original["receipt"])

    def test_snapshot_is_checked_at_registration_and_commit_in_the_same_clock_tick(self):
        def same_tick_publication(ring):
            wire = torch.arange(128).view(1,8,16).bfloat16()
            handle = SlotHandle("session", "later", 2, "vision", "encoder", "sender", 10,
                                1000, True, tensor_sha(wire))
            self.assertEqual(ring.publish(handle, wire, ordinal=2, slow_landmark=False,
                             grant=self.grant, now_ns=10, clock_domain="boot"), "PUBLISHED")

        for when in ("before", "during_stale", "during_fresh"):
            with self.subTest(when=when):
                ring, replay = self.world()
                self.note(ring, 1)
                old = self.at(ring, 1)
                if when == "before":
                    same_tick_publication(ring)
                calls = 0
                def current():
                    nonlocal calls
                    calls += 1
                    if calls == 2 and when != "before":
                        same_tick_publication(ring)
                        if when == "during_fresh":
                            return replace(old, ring_snapshot=ring_snapshot(ring))
                    return old
                reason = ("OBSERVATION_CHANGED_DURING_PREFILL" if when == "during_fresh"
                          else "CORE_RING_SNAPSHOT_CHANGED")
                self.assertEqual(replay.read(current, boundary=2), {"status": reason})
                self.assertFalse(replay.frames)
                self.assertFalse(ring.uses)
                fresh = replace(old, ring_snapshot=ring_snapshot(ring))
                receipt = replay.read(lambda:fresh, boundary=2)["receipt"]
                self.assertEqual(receipt["frames"][0]["groups"][0]["members"][0]["event"], "later")
        other, other_replay = self.world()
        self.note(other, 1)
        same_tick_publication(other)
        self.assertEqual(other_replay.read(lambda:fresh, boundary=2), {"status":"CORE_RING_SNAPSHOT_CHANGED"})

    def test_past_permissions_cannot_be_reopened_through_a_cached_causal_prefix(self):
        for restriction in (replace(self.grant, third_party_allowed=False),
                            replace(self.grant, caps=(.25, 0., .5, .75, .125))):
            with self.subTest(restriction=restriction):
                ring, replay = self.world()
                self.note(ring, 1)
                narrow = self.at(ring, 1)
                self.assertEqual(replay.read(lambda:narrow, boundary=2)["status"], "COMMITTED")
                ring.advance(2, 20, clock_domain="boot")
                narrow = self.at(ring, 2, restriction)
                reduced = replay.read(lambda:narrow, boundary=4)
                self.assertEqual(reduced["status"], "COMMITTED")
                ring.advance(3, 30, clock_domain="boot")
                restored = self.at(ring, 3)
                opened = replay.read(lambda:restored, boundary=6)
                self.assertEqual(opened["status"], "COMMITTED")
                for i,site in enumerate(opened["receipt"]["sites"]):
                    effective = restriction.caps[i] if restriction.third_party_allowed else 0.
                    self.assertEqual(site["caps"][2:6], [effective]*4)
                    self.assertEqual(site["caps"][6:], [1., 1.])
                self.assertTrue(torch.equal(reduced["logits"], opened["logits"][:, :6]))
                for old, new in zip(reduced["kv"].layers, opened["kv"].layers, strict=True):
                    for name in ("keys", "values"):
                        past = getattr(old, name)
                        self.assertTrue(torch.equal(past, getattr(new,name)[..., :past.shape[-2], :]))

    def test_same_name_reused_at_another_observation_is_not_a_correction(self):
        ring, replay = self.world()
        self.note(ring, 1, slow=False, expires=15)
        ring.advance(3, 10, clock_domain="boot")
        original = self.at(ring, 1)
        self.assertEqual(replay.read(lambda:original,boundary=2)["status"], "COMMITTED")
        previous = ring.events["e1"]
        handle = replace(previous.handle, version=2, visible_ns=20, expires_ns=60)
        self.assertEqual(ring.publish(handle, previous.entry[1], ordinal=2, slow_landmark=False,
                         grant=self.grant, now_ns=20, clock_domain="boot"), "PUBLISHED")
        current = self.at(ring, 2)
        self.assertEqual(replay.read(lambda:current, boundary=4), {"status":"UNREGISTERED_OR_REPEATED_BOUNDARY"})

    def test_true_correction_opens_new_text_only_and_retired_source_stays_retired(self):
        ring, replay = self.world(horizon=2, fast_recent=2)
        # Two real UIDs. The second stops at the first physical text boundary.
        adapter, view = new_receiver()
        old_only = TemporalReplay(ring, "early-stop", adapter, view)
        self.note(ring, 1, slow=False)
        initial = self.at(ring, 1)
        for reader in (replay, old_only):
            self.assertEqual(reader.read(lambda:initial, boundary=2)["status"], "COMMITTED")
        wire = torch.linspace(-1, 1, 128).view(1,8,16).bfloat16()
        revised = replace(ring.events["e1"].handle, version=2, sha256=tensor_sha(wire))
        self.assertEqual(ring.publish(revised, wire, ordinal=1, slow_landmark=False, grant=self.grant,
                         now_ns=20, clock_domain="boot", input_sha256=tensor_sha(wire+1)), "PUBLISHED")
        old_context = replace(initial, now_ns=20, ring_snapshot=ring_snapshot(ring))
        for reader in (replay, old_only):
            cut = reader.read(lambda:old_context)
            self.assertEqual(cut["receipt"]["frames"][0]["groups"], [])
        fresh = self.at(ring, 2)
        resumed = replay.read(lambda:fresh, boundary=4)
        past, present = resumed["receipt"]["frames"]
        self.assertEqual((past["ordinal"], present["ordinal"]), (1,1))
        self.assertEqual(past["groups"], [])
        self.assertEqual(present["groups"][0]["members"][0]["version"], 2)
        self.assertTrue(torch.equal(resumed["logits"][:, :4], cut["logits"]))
        self.assertEqual(ring.earliest, {("session","e1","request"):4})
        # More text without a new observation or correction does not reuse this update.
        repeated = replace(fresh, ids=self.text[:,:8], text_revision=3, boundary=6)
        self.assertEqual(replay.read(lambda:repeated, boundary=6), {"status":"UNREGISTERED_OR_REPEATED_BOUNDARY"})
        ring.advance(4, 40, clock_domain="boot")
        delayed = replace(old_context, now_ns=40, ring_snapshot=ring_snapshot(ring))
        after_evict = old_only.read(lambda:delayed)
        self.assertEqual(after_evict["status"], "COMMITTED")
        self.assertTrue(torch.equal(after_evict["logits"], cut["logits"]))
        still_needed = replace(fresh, now_ns=40, ring_snapshot=ring_snapshot(ring))
        self.assertEqual(replay.read(lambda:still_needed), {"status":"NEED_CLEAN_PARENT_MISSING_ORIGINAL"})

    def test_revoke_during_prefill_bytes_and_frame_bound(self):
        ring,replay=self.world()
        self.note(ring,1,expires=100)
        c=self.at(ring, 1)
        self.assertEqual(replay.read(lambda:c,boundary=2)["status"],"COMMITTED")
        wire=ring.events["e1"].entry[1]
        wire[0,0,0]+=1
        self.assertEqual(replay.read(lambda:c),{"status":"ORIGINAL_BYTES_CHANGED"})
        expired=replace(c,now_ns=100)
        self.assertEqual(replay.read(lambda:expired)["receipt"]["frames"][0]["groups"],[])
        ring,replay=self.world()
        self.note(ring,1)
        c=self.at(ring, 1)
        calls=0
        def revoke_after():
            nonlocal calls
            calls+=1
            if calls==2:
                ring.revoke("session","e1")
            return c
        self.assertEqual(replay.read(revoke_after,boundary=2),{"status":"CONTRIBUTORS_CHANGED_DURING_PREFILL"})
        self.assertFalse(replay.frames)
        self.assertFalse(ring.uses)
        for k in range(1,17):
            ring.advance(k,k*10,clock_domain="boot")
            cur=CoreContext(torch.arange(k).unsqueeze(0),k,self.grant,k,k*10,"boot",ring_snapshot(ring),boundary=k-1)
            self.assertEqual(replay.read(lambda:cur,boundary=k-1)["status"],"COMMITTED")
        ring.advance(17,170,clock_domain="boot")
        cur=CoreContext(torch.arange(17).unsqueeze(0),17,self.grant,17,170,"boot",ring_snapshot(ring),boundary=16)
        self.assertEqual(replay.read(lambda:cur,boundary=16),{"status":"FRAME_LIMIT"})


if __name__ == "__main__":
    unittest.main()
