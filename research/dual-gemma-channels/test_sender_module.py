"""Exercise sender updates, cold deployment and the original 30-layer inference consumer on CPU."""
from dataclasses import replace
import hashlib
import tempfile
from pathlib import Path
from types import SimpleNamespace
import unittest

import torch
import bridge_fit
from campaign_model import build_arm, forward
from campaign_slots import Grant, SlotExchange
from pilot_inputs import file_sha, ids_sha
from pilot_worker import tensor_sha
from sender_campaign import consume
from sender_module import BarePrompt, DeployedSender, EventSender, RightEvent, SenderOptions
from sender_training import adam_for_sender, update
from sender_warmup import SharedSender
from shared_receiver import create_view, fresh_parameters


def signature(text):
    return hashlib.sha256(text.encode()).hexdigest()


class Fixture:
    def __init__(self, base):
        self.events, self.prompts, self.pairs, self.anchors = {},{},{},{}
        self.batch = {"pairs":[],"anchors":[]}
        g = torch.Generator().manual_seed(61)
        for i in range(6):
            key = f"p{i}"
            members = []
            for j in range(2):
                name = f"{key}-e{j}"
                h = torch.randn(13+j,2,16,generator=g).bfloat16()
                self.events[name] = RightEvent(name,key,"fixture",name+"-right",signature(name),"tiny-1",h)
                members.append(name)
            ids = torch.tensor([[11,12,13+i]])
            self.prompts["question",key] = BarePrompt(key,"question","fixture",key+"-q",signature(key),
                                                     ids_sha(ids[0].tolist()))
            self.batch["pairs"].append(key)
            self.pairs[key] = {"pair":key,"kind":f"k{i}","family":f"f{i}","events":members,"ids":ids,
                    "boundary":1,"wires":torch.stack([base(self.events[e].hidden) for e in members]).detach(),
                    "targets":[i%2,1-i%2],"teacher_h":torch.randn(2,2,16,generator=g).bfloat16(),
                    "donor_scores":torch.randn(2,2,generator=g).bfloat16()}
        for i in range(4):
            key = f"a{i}"
            ids = torch.tensor([[19,20+i]])
            self.prompts["anchor",key] = BarePrompt(key,"anchor","fixture",key+"-q",signature(key),
                                                   ids_sha(ids[0].tolist()))
            self.batch["anchors"].append(key)
            self.anchors[key] = {"anchor":key,"ids":ids,"boundary":1,
                                 "logits":torch.randn(1,262144,generator=g).bfloat16()}

    def right(self, event):
        return self.events[event]

    def prompt(self, kind, key):
        return self.prompts[kind,key]

    def pair(self, key):
        return self.pairs[key]

    def anchor(self, key):
        return self.anchors[key]


class SenderControls(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(71)
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.base = SharedSender(torch.zeros(16))
        self.orig = self.root/"original.pt"
        torch.save({"sender":self.base.state_dict(),"layer_scale":torch.ones(2),"steps":1},self.orig)
        self.original_sha = file_sha(self.orig)
        self.data = Fixture(self.base)
        self.right = self.data.right("p0-e0")
        self.question = self.data.prompt("question","p0")
        self.ids = self.data.pair("p0")["ids"]
        self.device = torch.device("cpu")

    def model(self, options=SenderOptions(), trainable=False):
        return EventSender.from_original(self.orig,self.original_sha,options,trainable=trainable)

    def test_original_blind_rng_eight_slots_and_no_parameter_group(self):
        state = torch.get_rng_state().clone()
        m = self.model()
        self.assertTrue(torch.equal(torch.get_rng_state(),state))
        self.assertFalse(m.parameter_groups())
        self.assertIsNone(adam_for_sender(m,.001))
        for row in self.data.events.values():
            out,_ = m.encode(row)
            self.assertTrue(torch.equal(out,self.base(row.hidden)))
        with self.assertRaisesRegex(ValueError,"blind sender"):
            m.encode(self.right,prompt=self.question,ids=self.ids)

    def test_options_zero_init_same_values_and_visible_input_checks(self):
        m = self.model(SenderOptions(question_selector=True),True)
        emb = torch.nn.Embedding(100,16)
        old,_ = self.model().encode(self.right)
        args = dict(prompt=self.question,ids=self.ids,embedding=emb)
        actual,_ = m.encode(self.right,**args)
        self.assertTrue(torch.equal(old,actual))
        with torch.no_grad():
            m.question_projection.weight.normal_(0,1)
        a,_ = m.encode(self.right,**args)
        b,_ = m.encode(self.right,prompt=self.data.prompt("question","p1"),ids=self.data.pair("p1")["ids"],embedding=emb)
        self.assertFalse(torch.equal(a,b))
        for key in ("zero","constant"):
            h = torch.full_like(self.right.hidden, 0 if key=="zero" else 1.5)
            r = replace(self.right,hidden=h)
            first,_ = m.encode(r,**args)
            second,_ = m.encode(r,prompt=self.data.prompt("question","p1"),ids=self.data.pair("p1")["ids"],embedding=emb)
            self.assertTrue(torch.equal(first,second))
        a.float().sum().backward()
        self.assertIsNone(emb.weight.grad)
        self.assertFalse(self.right.hidden.requires_grad)
        for change in ({"prompt":replace(self.question,kind="donor")},{"ids":self.ids+1},
                       {"prompt":replace(self.question,run="another")}):
            with self.assertRaises(ValueError):
                m.encode(self.right,**(args|change))
        self.assertTrue(torch.equal(self.model(SenderOptions(expanded_values=True),True).encode(self.right)[0],old))
        _,div = self.model(SenderOptions(diversity_weight=.25),True).encode(self.right)
        self.assertTrue(torch.isfinite(div) and div.requires_grad)

    def test_checkpoint_and_request_bound_deployment(self):
        module = self.model(SenderOptions(question_selector=True),True)
        checkpoint = self.root/"sender.pt"
        receipt = module.save(checkpoint,original_sha=self.original_sha,training={"trial":"small"})
        with self.assertRaises(ValueError):
            DeployedSender.open(self.orig,self.original_sha,learned=checkpoint,learned_sha="0"*64)
        with self.assertRaisesRegex(ValueError,"another receiver"):
            DeployedSender.open(self.orig,self.original_sha,learned=checkpoint,learned_sha=receipt,
                                expected_training={"trial":"other"})
        model = DeployedSender.open(self.orig,self.original_sha,learned=checkpoint,learned_sha=receipt)
        exchange = SlotExchange(16)
        view = create_view()
        adapter = build_arm("B",view,self.device).eval().requires_grad_(False)
        arguments = {"prompt":self.question,"ids":self.ids}
        record = model.publish(exchange,self.right,session="s",version=1,source="test",visible_ns=5,
                          expires_ns=10,third_party=False,uid="u",embedding=view.get_input_embeddings(),**arguments)
        h = record["handle"]
        g = Grant("s",frozenset({"test"}),h.encoder,h.sender)
        def execute(wire, grant):
            z,_,physical = forward("B",adapter,view,self.ids,1,wire,"matched" if wire is not None else "off",
                                   caps=grant.caps,observe=True)
            return z,physical
        with torch.no_grad():
            for uid,success in [("u",True),("other-request",False)]:
                _,physical,use = model.read_at_boundary(exchange,lambda:g,lambda:7,uid,execute,**arguments)
                self.assertEqual(physical["stock"],not success)
                self.assertEqual(use.get("event")==self.right.event,success)
            _,physical,use = model.read_at_boundary(exchange,lambda:g,lambda:7,"u",execute,
                                                    expected_handle=replace(h,event="other-event"),**arguments)
            self.assertTrue(physical["stock"])
            self.assertEqual(use["reason"],"WRONG_EVENT_OR_VERSION")
            self.assertEqual(exchange.revoke("s",self.right.event),{"u":1})
            _,physical,_ = model.read_at_boundary(exchange,lambda:g,lambda:7,"u",execute,**arguments)
            self.assertTrue(physical["stock"])

    def test_real_suffix_updates_and_cold_handback_both_arms(self):
        for arm in ("A","B"):
            view = create_view()
            adapter = build_arm(arm,view,self.device)
            masters,opt = fresh_parameters(adapter)
            # The original receiver really learns its gates, then is held fixed in the sender trial.
            for stage in ("local","behavior"):
                bridge_fit.update(arm,adapter,view,self.device,self.data,self.data.batch,torch.ones(2),
                                  masters,opt,stage,False)
            adapter.eval().requires_grad_(False)
            suffix = [(p,p._version) for p in [*view.network.parameters(),*adapter.parameters()]]
            module = self.model()
            frozen = update(module,None,arm,adapter,view,self.device,self.data,self.data,self.data.batch,torch.ones(2),"behavior")
            self.assertFalse(frozen["optimizer_step"])
            for item in frozen["pairs"]:
                d = self.data.pair(item["pair"])
                with torch.no_grad():
                    ref,_,_ = bridge_fit.pair_rows(arm,adapter,view,d,d["wires"],"matched",self.device)
                self.assertEqual(item["logits_sha256"],tensor_sha(ref))
            train = self.model(SenderOptions(question_selector=True),True)
            optimizer = adam_for_sender(train,.002)
            for i,stage in enumerate(("local","behavior"),1):
                packet = update(train,optimizer,arm,adapter,view,self.device,self.data,self.data,self.data.batch,
                                torch.ones(2),stage,gradients=True)
                self.assertEqual((len(packet["pairs"]),len(packet["anchors"])),(6,4))
                for stats in packet["groups"].values():
                    self.assertGreater(stats["gradient_nonzero"],0)
                    self.assertGreater(stats["changed_parameters"],0)
                    self.assertTrue(all(step == i for step in stats["adam_steps"]))
                    self.assertGreater(stats["component_l2"]["local"],0)
                    if stage=="behavior":
                        self.assertGreater(stats["component_l2"]["vocabulary"],0)
            self.assertTrue(all(p._version == version for p,version in suffix))
            checkpoint = self.root/(arm+".pt")
            digest = train.save(checkpoint,original_sha=self.original_sha,training={"updates":2},optimizer=optimizer)
            saved = torch.load(checkpoint,map_location="cpu",weights_only=True)
            self.assertEqual([len(g) for g in saved["parameter_order"]],[2,2,1])
            self.assertTrue(all(int(v["step"]) == 2 for v in saved["optimizer"]["state"].values()))
            deployed = DeployedSender.open(self.orig,self.original_sha,learned=checkpoint,learned_sha=digest)
            dest = self.root/arm
            dest.mkdir()
            for m,condition in [(0,"matched"),(1,"swapped")]:
                path = dest/(condition+str(m))
                path.mkdir()
                argv = SimpleNamespace(arm=arm,pair="p0",member=m,condition=condition,run="test",uid="u",out=path)
                r = consume(argv,deployed,view,adapter,self.data,self.data,self.device)
                expected,_ = train.encode(self.right,prompt=self.question,ids=self.ids,embedding=view.get_input_embeddings())
                self.assertEqual(r["physical"]["wire_sha256"],tensor_sha(expected))
                self.assertEqual(r["vocabulary"],262144)
                self.assertEqual(r["publication"]["source_uid"],self.right.uid)


if __name__ == "__main__":
    unittest.main()
