"""CPU checks for fit-only blind sender distillation and cold Core publication."""
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import torch

from pilot_inputs import REV, file_sha
from pilot_worker import tensor_sha
from sender_distill import (PILOT_INDEX, PILOT_PLAN, FitPanel, component_loss, fit, oracle_module, pair_components, run,
                            preflight, scale_record)
from sender_module import DeployedSender, EventSender, RightEvent, SenderOptions
from sender_warmup import SharedSender


def sha(value):
    return hashlib.sha256(value.encode()).hexdigest()


class Fixture:
    def __init__(self, root):
        g = torch.Generator().manual_seed(92)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(38)
            base = SharedSender(torch.randn(16,generator=g), key_dim=4)
        self.original = root/"parent.pt"
        torch.save({"sender":base.state_dict(),"steps":1,"layer_scale":torch.ones(2)}, self.original)
        self.parent_sha = file_sha(self.original)
        self.base = EventSender.from_original(self.original,self.parent_sha,SenderOptions(),trainable=False)
        self.raw, self.states, self.pairs = {}, {}, {}
        for i, kind in enumerate(("detail", "detail", "tracking", "tracking")):
            pid = f"p{i}"
            order = (1,0) if i % 2 == 0 else (0,1)
            events = [f"{pid}-e{j}" for j in range(2)]
            teacher = torch.randn(2,2,16,generator=g).bfloat16()
            rights, donors, wires = [], [], []
            for j,event in enumerate(events):
                hidden = torch.randn(7+i+j,2,16,generator=g).bfloat16()
                state = RightEvent(event,pid,"native",event+"-right",sha(event),REV,hidden)
                self.states[event] = state
                wire = self.base.encode(state)[0].detach()
                wires.append(wire)
                rights.append({"uid":state.uid,"kind":"right","event":event,"pair":pid,"key":event,
                    "target":order[j],"tokens":len(hidden),"sender_wire_sha256":tensor_sha(wire),
                    "hidden_sha256":{str(n):tensor_sha(hidden[:,k]) for k,n in enumerate((24,30))},
                    "hidden_rows":{str(n):list(hidden[:,k].shape) for k,n in enumerate((24,30))},
                    "original":{"run":"native","role":"source","physical_uid":state.uid,"file_sha256":state.source_sha256}})
                donors.append({"kind":"donor","pair":pid,"event":event,"uid":event+"-donor",
                    "hidden_sha256":{str(n):tensor_sha(teacher[j,k:k+1]) for k,n in enumerate((24,30))}})
            self.pairs[pid] = {"pair":pid,"kind":kind,"events":events,"targets":list(order),
                    "teacher_h":teacher,"wires":torch.stack(wires),"source_trace":rights,"donor_trace":donors}
            self.raw[pid] = {"kind":kind,"members":[{"event":e,"target":v} for e,v in zip(events,order)]}
        keys = list(self.raw)
        self.design = {"pairs":keys,"donor_pool":keys,"batches":[keys,list(reversed(keys))],
                       "lr":.015,"seed":918,"split":"fit"}
        self.cache = SimpleNamespace(parts={r:(root,{"split":"fit"}) for r in ("source","receiver")},
                                     pair=self.pairs.__getitem__,pair_ids=keys)
        self.inputs = SimpleNamespace(right=self.states.__getitem__)
        self.oracle = oracle_module()

    def panel(self):
        return FitPanel(self.cache,self.raw,self.inputs,self.design,self.oracle,16,"native")


class SenderDistillTests(unittest.TestCase):
    def test_group_mean_has_six_free_coordinates_per_dimension(self):
        # Independently vary three even and three odd slots; the fourth cancels within its own group.
        g = torch.Generator().manual_seed(471)
        template = torch.randint(-6,7,(2,2,12),generator=g).float().repeat(1,4,1)
        displaced = template.clone().reshape(2,4,2,12)
        delta = torch.randint(1,9,(2,3,2,12),generator=g).float()
        displaced[:,:3] += delta
        displaced[:,3] -= delta.sum(1)
        displaced = displaced.reshape_as(template)
        self.assertFalse(torch.equal(displaced,template))
        for a,b in zip(pair_components(displaced),pair_components(template)):
            self.assertTrue(torch.equal(a,b))
        scales = {n:scale_record(16.,4) for n in ("half_difference","common")}
        self.assertEqual([x.item() for x in component_loss(displaced,template,scales)],[0.,0.])
        displaced[1,2,0] += 1
        self.assertTrue(all(x.item() > 0 for x in component_loss(displaced,template,scales)))

    def test_zero_scale_and_physical_order(self):
        base = torch.full((2,8,3),2,dtype=torch.bfloat16)
        diff,common = pair_components(base)
        self.assertEqual((diff.count_nonzero().item(),common.mean().item()),(0,2))
        scale = scale_record(0.,diff.numel())
        self.assertTrue(scale["zero_target"])
        self.assertEqual(scale["divisor"],1.)
        predicted = base.clone()
        predicted[0] += 1
        losses = component_loss(predicted,base,{"common":scale,"half_difference":scale})
        self.assertEqual([x.item() for x in losses],[.25,.25])
        self.assertTrue(torch.equal(pair_components(predicted.flip(0))[0],-pair_components(predicted)[0]))
        with self.assertRaises(ValueError):
            scale_record(float("inf"), 4)

    def test_two_conditions_cold_and_budget(self):
        with tempfile.TemporaryDirectory() as tmp:
            result = exercise(Path(tmp))
            self.assertEqual(result["conditions"]["O"]["updates"],2)
            self.assertEqual(result["conditions"]["S"]["updates"],2)

    def test_training_rejects_mismatched_sources_before_update(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            f = Fixture(root)
            key = f.design["pairs"][0]
            first,second = f.pairs[key]["events"]
            saved = f.states[first]
            for state in (replace(saved,event=second),replace(saved,run="unused"),replace(saved,uid="other-uid"),
                          replace(saved,source_sha256=sha("other")), replace(saved,hidden=saved.hidden.flip(0))):
                f.states[first] = state
                with self.assertRaises(ValueError):
                    preflight(f.panel(),f.base,f.panel().mapping("O"))
            f.states[first] = saved
            f.pairs[key]["events"].reverse()
            with self.assertRaises(ValueError):
                preflight(f.panel(),f.base,f.panel().mapping("O"))
            f.pairs[key]["events"].reverse()
            f.pairs[key]["teacher_h"][0,0,0] += 4
            with self.assertRaisesRegex(ValueError,"teacher"):
                fit(f.panel(),f.original,f.parent_sha,"O",{},root/"failed")
            self.assertTrue((root/"failed/failed.json").is_file())
            self.assertFalse(any((root/"failed").glob("step-*")))
            self.assertFalse((root/"failed/event-sender.pt").exists())

    def test_pilot_native_manifests_are_bound_to_the_prior_index(self):
        with tempfile.TemporaryDirectory() as tmp:
            for source,receiver in [
                    ("1"*64,"7e2421cd63a69f0e461ad769435ab8127a83be066d9a0eacc1574630161e5de9"),
                    ("7204045ea3b48e971c7982735452fd1047048fd59d033bed5ca3a24e7b1d74fe","2"*64)]:
                args = SimpleNamespace(out=Path(tmp)/"never-started",plan_sha256=PILOT_PLAN,index_sha256=PILOT_INDEX,
                                       source_sha256=source,receiver_sha256=receiver)
                with self.assertRaisesRegex(ValueError,"original native manifests"):
                    run(args)
                self.assertFalse(args.out.exists())

    def test_freezing_wire_distinguishes_signed_zero(self):
        with tempfile.TemporaryDirectory() as tmp:
            f = Fixture(Path(tmp))
            row = f.pairs["p0"]
            previous = f.base.encode
            def return_zero(right):
                slots,_ = previous(right)
                if right.event == row["events"][0]:
                    slots = slots.clone()
                    slots[0,0] = 0.
                return slots,None
            f.base.encode = return_zero
            row["wires"][0,0,0] = -0.
            self.assertTrue(torch.equal(f.base.encode(f.states[row["events"][0]])[0],row["wires"][0]))
            with self.assertRaisesRegex(ValueError,"eight slots do not reproduce"):
                preflight(f.panel(),f.base,f.panel().mapping("O"))

    def test_splits_and_donor_pool(self):
        with tempfile.TemporaryDirectory() as tmp:
            f = Fixture(Path(tmp))
            f.cache.parts["receiver"][1]["split"] = "calibration"
            with self.assertRaisesRegex(ValueError,"fit"):
                f.panel()
            f.cache.parts["receiver"][1]["split"] = "fit"
            f.design["donor_pool"] = list(f.design["pairs"]) + ["held-out"]
            with self.assertRaisesRegex(ValueError,"unregistered"):
                f.panel()
            f.design["pairs"] = f.design["donor_pool"] = ["p0","p2"]
            f.design["batches"] = [f.design["pairs"]] * 2
            with self.assertRaisesRegex(ValueError,"at least two"):
                f.panel().mapping("S")


def exercise(root):
    f = Fixture(root)
    outputs, targets, steps = {}, {}, {}
    for condition in ("O","S"):
        out = root/condition
        outputs[condition] = fit(f.panel(),f.original,f.parent_sha,condition,{"run":"small-"+condition},out)
        targets[condition] = json.loads((out/"targets.json").read_bytes())
        steps[condition] = [json.loads((out/f"step-{n:06d}.json").read_bytes()) for n in (1,2)]
    assert targets["O"]["scales"] == targets["S"]["scales"]
    assert all(row["donor"] == row["pair"] for row in targets["O"]["sources"])
    assert all(row["donor"] != row["pair"] and f.raw[row["donor"]]["kind"] == row["kind"] for row in targets["S"]["sources"])
    assert [s["pairs"] for s in steps["O"]] == [s["pairs"] for s in steps["S"]]
    for result in outputs.values():
        assert result["actual_train_members"] == 16 and len(result["cold_publications"]) == 8
    for packets in steps.values():
        for step in packets:
            assert all(g["nonzero"] > 0 for g in step["gradients"].values())
            assert all(p["changed"] > 0 for p in step["parameters"].values())
    assert outputs["O"]["cold_publications"] != outputs["S"]["cold_publications"]
    # Only the original sender and inference weights remain in this read path.
    state = next(iter(f.states.values()))
    f.pairs.clear()
    f.raw.clear()
    for condition in ("O","S"):
        result = outputs[condition]
        model = DeployedSender.open(f.original,f.parent_sha,learned=root/condition/"event-sender.pt",
                                    learned_sha=result["export_sha256"])
        handle,slots,evidence = model.build_publication(state,session="cold",version=1,source="right",
                                                       visible_ns=0,expires_ns=100,third_party=False)
        assert not any(p.requires_grad for p in model.module.parameters())
        assert slots.shape == (1,8,16) and evidence["query"] is None and handle.event == state.event
        assert tensor_sha(slots) == result["cold_publications"][0]["payload_sha256"]
        record=torch.load(root/condition/"event-sender.pt",map_location="cpu",weights_only=True)
        assert set(record) == {"format","original_sha256","options","sender","training"}
    # The receiving process gets only an authorized bare prompt and the sender's original events.
    from campaign_model import build_arm
    from sender_campaign import consume
    from shared_receiver import create_view
    device = torch.device("cpu")
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(123)
        view = create_view()
        adapter = build_arm("B",view,device).eval().requires_grad_(False)
    view.network.eval().requires_grad_(False)
    # An independently fixed, open read site makes correct matched/swapped routing observable.
    with torch.no_grad():
        for site in adapter.sites.values():
            site.gate.fill_(1.5)
    versions = [(p,p._version) for p in [*view.network.parameters(),*adapter.parameters()]]
    ordered = ("p0-e0","p0-e1")
    visible = SimpleNamespace(pair=lambda key:{"events":ordered, "boundary":1, "ids":torch.tensor([[11,12,13]])})
    result = outputs["O"]
    model = DeployedSender.open(f.original,f.parent_sha,learned=root/"O"/"event-sender.pt",
                                learned_sha=result["export_sha256"])
    measured = {}
    for condition, event in (("matched",ordered[0]),("swapped",ordered[1])):
        out = root/("frozen-B-"+condition)
        out.mkdir()
        args = SimpleNamespace(arm="B",pair="p0",member=0,condition=condition,run="small-B",uid=condition,out=out)
        readout = consume(args,model,view,adapter,visible,f.inputs,device)
        assert readout["consumption"]["event"] == event and readout["vocabulary"] == 262144
        assert readout["physical"]["wire_sha256"] == next(x["payload_sha256"] for x in result["cold_publications"] if x["event"] == event)
        measured[condition] = {"event":event, "vocabulary":readout["vocabulary"],
                               "wire_sha256":readout["physical"]["wire_sha256"],"logits_sha256":readout["logits_sha256"]}
    assert all(p._version == v for p,v in versions)
    return {"conditions":outputs,"fixed_scales":targets["O"]["scales"],"steps":steps,
            "frozen_tiny_B":measured, "gpu_calls":0}


if __name__ == "__main__":
    import sys
    if len(sys.argv) == 3 and sys.argv[1] == "--receipt":
        path = Path(sys.argv[2])
        path.mkdir(exist_ok=False, parents=True)
        evidence = exercise(path)
        (path/"comparison.json").write_text(json.dumps(evidence,sort_keys=True,allow_nan=False),encoding="utf8")
    else:
        unittest.main()
