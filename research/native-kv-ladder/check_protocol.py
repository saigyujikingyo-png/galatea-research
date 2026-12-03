"""Exercise the shipped drive function end to end with CPU RPC fixtures and real vocabulary gates."""
import argparse
import asyncio
from collections import Counter
import hashlib
import io
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import torch


class Fixture:
    def __init__(self, fault):
        self.fault = fault
        self.wire = None
        self.detached = False
        self.history = []
        self.ids = set()
        self.nonces = set()

    async def collective_rpc(self, name, args):
        from native_attention import GLOBAL, enabled_depths
        assert name == "native_ladder"
        action, data = args
        if action=="attach":
            return [dict(global_sites=list(GLOBAL), model_class="Gemma4ForConditionalGeneration",
                         device_capability=[12,1], packed_methods={"expert":"CPU fixture"})]
        if action=="detach":
            self.detached = True
            return [True]
        if action=="arm":
            assert self.wire is None and data["nonce"] not in self.nonces
            self.nonces.add(data["nonce"])
            self.history.append((data["arm"],data["row_id"]))
            self.wire = data
            return [True]
        assert action=="take" and self.wire is not None
        m, self.wire = self.wire, None
        arm = m["arm"]
        o = {"argmax":0, "uid":self.uid, "event":m["event"], "arm":arm, "row_id":m["row_id"],
             "nonce":m["nonce"], "last_position":len(m["ids"])-1, "kv_diffs":{}}
        if arm not in ("capture","stock","repeat"):
            for depth in enabled_depths(arm):
                count=(m["end"]-m["start"])*(1024 if depth in GLOBAL else 2048)
                stat={"elements":count,"mean_abs":0.,"max_abs":0.,"unequal":0}
                o["kv_diffs"][depth]={"start":m["start"],"end":m["end"],"K":stat,"V":stat}
        if arm!="capture":
            # Expanded storage keeps fixture files small; the numeric gate still sees all 262144 items.
            x=torch.zeros(1).expand(262144)
            o.update(native_logits=x,sampler_logits=x)
            if self.history.count((arm,m["row_id"])) != 1:
                raise AssertionError("repeated physical row")
            if self.fault==arm:
                previous=sum(a==arm for a,_ in self.history)
                if previous==3:
                    y=x.clone()
                    y[236776]=-0.5
                    o["sampler_logits"]=y
            if self.fault=="truncated_stats" and arm=="C0":
                del o["kv_diffs"][6]
        buf=io.BytesIO()
        torch.save(o,buf)
        return [buf.getvalue()]

    async def generate(self, model_input, sampling, uid):
        assert self.wire is not None and uid not in self.ids
        nonce=self.wire["nonce"]
        assert (model_input["cache_salt"] == sampling.extra_args["gemma_pilot"] ==
                sampling.extra_args["native_kv_nonce"] == nonce)
        self.ids.add(uid)
        self.uid=uid
        yield SimpleNamespace(finished=True, request_id=uid, outputs=[SimpleNamespace(token_ids=[0])])


async def case(device, out, name):
    from first_wave import SELF_FEED_IDS, evaluate
    book=json.loads((device/"wave-inputs.json").read_bytes())
    questions=[r["id"] for r in book["questions"]]
    engine=Fixture(name)
    calls=[]
    def guard(reservation, *, arm=None, row_id=None):
        assert reservation=="CPU_ONLY"
        calls.append((arm,row_id))
        if name=="lease_stop" and len(calls)==5:
            raise TimeoutError("synthetic lease expired")
    def legacy_guard(reservation):
        assert reservation=="CPU_ONLY"
        calls.append(None)
    def may_start(arm):
        return arm != {"cap112":"L0","cap144":"L1","cap176":"L2"}.get(name)
    target=out/name
    try:
        success=await evaluate(engine,book,device/"event.png",target,reservation="CPU_ONLY",
                               assert_live=legacy_guard if name=="cap112" else guard,can_start_arm=may_start)
    except (ValueError,TimeoutError):
        if name not in ("truncated_stats","lease_stop"): raise
        success=None
    status=json.loads((target/"wave-status.json").read_bytes())
    receipt=[json.loads(l) for l in (target/"receipts.jsonl").read_bytes().splitlines()]
    intents=[r for r in receipt if "request" in r]
    returned=[r for r in receipt if "returned" in r]
    assert engine.detached and len(intents)==status["intents"]==len(engine.history)==len(engine.ids)
    assert len(returned)==status["returned"]
    assert [(r["arm"],r["row_id"]) for r in intents]==engine.history
    for sent, got in zip(intents,returned):
        assert all(sent[k]==got[k] for k in ("arm","row_id","event","nonce","uid"))
        assert sent["request"]==got["returned"] and got["worker_uid"]==sent["uid"]
        assert hashlib.sha256((target/(sent["request"]+".pt")).read_bytes()).hexdigest()==got["sha256"]
    counts=Counter(a for a,_ in engine.history)
    if name in ("lease_stop","truncated_stats"):
        assert success is None and status["outcome"]=="interrupted" and not (target/"l0.json").exists()
        if name=="lease_stop":
            assert len(intents)==3 and status["returned"]==3
        else:
            assert counts["C0"]==1 and len(intents)==status["returned"]+1
    else:
        assert len(intents)==len(returned) and len(calls)==len(returned)+1
        if name=="cap112":
            assert all(c is None for c in calls)
        else:
            assert calls[1:]==engine.history
        assert [i for a,i in engine.history if a=="self_feed"]==list(SELF_FEED_IDS)
        assert [i for a,i in engine.history if a=="stock"]==questions
        assert [i for a,i in engine.history if a=="repeat"]==questions
        assert [i for a,i in engine.history if a=="C0"]==questions
        arms=[a for a,_ in engine.history]
        assert max(i for i,a in enumerate(arms) if a=="self_feed") < arms.index("C0")
        c0=json.loads((target/"c0.json").read_bytes())
        assert c0["measured"]==32 and set(c0["self_vs_external"])==set(SELF_FEED_IDS)
        assert sum(len(pair) for r in c0["rows"].values() for pair in r.values())==144
        if name in ("self_feed","C0","cap112"):
            assert counts["L0"]==counts["L1"]==counts["L2"]==0 and len(intents)==112
            assert not (target/"l0.json").exists() and success==(name=="cap112")==c0["pass"]
        else:
            l0=json.loads((target/"l0.json").read_bytes())
            assert c0["pass"] and success==l0["pass"]==(name!="L0")
            if name=="L0":
                assert l0["failed_row"]==questions[2] and l0["measured"]==3
                assert counts["L0"]==3 and counts["L1"]==counts["L2"]==0
            else:
                assert counts["L0"]==l0["measured"]==32
                assert counts["L1"]==(0 if name=="cap144" else 32)
                assert counts["L2"]==(32 if name=="complete" else 0)
                assert len(intents)=={"complete":208,"cap144":144,"cap176":176}[name]
        outcome="numerical_stop" if name in ("C0","L0","self_feed") else "boundary_stop" if name.startswith("cap") else "complete"
        assert status["outcome"]==outcome
    return {"fixture":name, "arms":dict(counts), **status}


async def run(device,out):
    out.mkdir(exist_ok=False)
    sys.path.insert(0,str(device.resolve()))
    sys.modules["vllm"]=SimpleNamespace(SamplingParams=lambda **kw:SimpleNamespace(**kw))
    results=[]
    for name in ("complete","self_feed","C0","L0","cap112","cap144","cap176","lease_stop","truncated_stats"):
        results.append(await case(device,out,name))
    (out/"protocol.json").write_text(json.dumps({"synthetic":True,"model_forwards":0,"cases":results},
                                               ensure_ascii=False,sort_keys=True,indent=2)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("device","out"):
        p.add_argument("--"+key,type=Path,required=True)
    args=p.parse_args()
    asyncio.run(run(args.device,args.out))
