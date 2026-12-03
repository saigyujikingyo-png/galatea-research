"""Exercise actual receiver policies and the lifetime of an asynchronously borrowed event."""
from dataclasses import replace
import unittest

import torch

from campaign_slots import Grant, SlotHandle, SlotExchange
from campaign_model import build_arm, forward
from pilot_hf_check import small_model
from pilot_worker import same, tensor_sha
from shared_receiver import TextView


class SlotControls(unittest.TestCase):
    def setUp(self):
        self.exchange=SlotExchange(16)
        self.grant=Grant("session",frozenset({"vision"}),"encoder","sender")
        self.x=torch.arange(128).reshape(1,8,16).to(torch.bfloat16)

    def publish(self, n=1, **overrides):
        fields=dict(session="session",event="e"+str(n),version=n,source="vision",sender="sender",
                    encoder="encoder",visible_ns=10,expires_ns=20,third_party=False,sha256=tensor_sha(self.x))
        fields.update(overrides)
        handle=SlotHandle(**fields)
        return self.exchange.publish(handle,self.x),handle

    def read(self, grant=None, now=15):
        return self.exchange.acquire(grant or self.grant,now)

    def test_scope_expiry_range_ceiling(self):
        self.assertEqual(self.publish()[0],"PUBLISHED")
        for policy,now,reason in [
            (self.grant,9,"REVOKED_OR_OUTSIDE_WINDOW"),(self.grant,20,"REVOKED_OR_OUTSIDE_WINDOW"),
            (replace(self.grant,session="other"),12,"DENIED"),(replace(self.grant,encoder="old"),12,"WRONG_REVISION"),
            (replace(self.grant,caps=(0,)*5),12,"CLOSED"),(replace(self.grant,max_rms=.1),12,"OUTSIDE_REGISTERED_RANGE")]:
            self.assertEqual(self.read(policy,now)[2],reason)
        self.assertEqual(self.publish(2,third_party=True)[0],"PUBLISHED")
        self.assertEqual(self.read()[2],"DENIED")
        allowed=replace(self.grant,third_party_allowed=True)
        read,_,reason=self.read(allowed)
        self.assertEqual(reason,"ALLOWED")
        self.exchange.finish(read,allowed,15,"u",{},completed=False)

    def test_pinned_buffers_and_no_aba(self):
        self.publish()
        a,borrowed,_=self.read()
        self.x.fill_(5)
        self.assertNotEqual(tensor_sha(borrowed),tensor_sha(self.x))
        self.publish(2)
        b,_,_=self.read()
        self.assertEqual(self.publish(3)[0],"BUSY")
        self.exchange.finish(a,self.grant,15,"u",{},completed=False)
        with self.assertRaises(ValueError):
            self.exchange.finish(a,self.grant,15,"u",{},completed=False)
        self.assertEqual(self.publish(3)[0],"PUBLISHED")
        self.exchange.disconnect()
        self.assertFalse(self.exchange.finish(b,self.grant,15,"u",{},completed=True)["commit"])
        self.assertEqual(self.read()[2],"EMPTY")

    def test_corruption(self):
        self.publish()
        r,_,_=self.read()
        self.assertEqual(self.publish(2,sha256="0"*64)[0],"INVALID_PAYLOAD")
        self.assertFalse(self.exchange.finish(r,self.grant,15,"u",{},completed=True)["commit"])
        self.assertEqual(self.read()[2],"EMPTY")

    def test_model_consumption_rollback_and_policy_race(self):
        torch.manual_seed(19)
        view=TextView(small_model().eval().requires_grad_(False))
        adapter=build_arm("B",view,torch.device("cpu")).eval()
        for site in adapter.sites.values():
            site.gate.data.fill_(.5)
        ids=torch.tensor([[2,3,4,5]])
        caps=(1.,0.,.25,0.,0.)
        g=replace(self.grant,caps=caps)
        _,h=self.publish()
        def execute(data, policy):
            r,_,meta=forward("B",adapter,view,ids,2,data,"off" if data is None else "matched",
                             caps=policy.caps,observe=True)
            return r,meta
        with torch.no_grad():
            _,ph,use=self.exchange.read_at_boundary(lambda:g,lambda:15,"u",execute)
            self.assertEqual(ph["observed_maps"],[(6,h.sha256),(18,h.sha256)])
            self.assertEqual(ph["external_rope_positions"],[1]*8)
            self.assertEqual((use["event"],use["first_affected"],use["last_read"]),("e1",2,3))
            self.assertEqual(self.exchange.revoke("session","e1"),{"u":2})
            bare,_=execute(None,g)
            row,_,receipt=self.exchange.read_at_boundary(lambda:g,lambda:15,"other",execute)
            self.assertTrue(same(bare,row))
            self.assertEqual(receipt["reason"],"REVOKED_OR_OUTSIDE_WINDOW")
            self.publish(2)
            grants=iter([g,replace(g,caps=(0,)*5),replace(g,caps=(0,)*5)])
            row,meta,receipt=self.exchange.read_at_boundary(lambda:next(grants),lambda:15,"raced",execute)
            self.assertTrue(same(bare,row) and meta["stock"])
            self.assertEqual(receipt["reason"],"CLOSED")
            self.assertEqual(self.exchange.revoke("session","e2"),{})


if __name__=="__main__":
    unittest.main()
