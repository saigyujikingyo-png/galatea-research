"""Synthetic CPU-only counterexamples for data, gradients and continuous inference."""
import importlib.util,json,sys,tempfile,unittest
from pathlib import Path
import numpy as np
import torch
from config_v3 import C,STEPS,WINDOW,CONTRACT_SHA,ARMS
from frontend_v3 import Frontend,extract,powers,short_features,FINE_BINS
from data_v3 import group,build,source_track
from model_v3 import AmbientNet,AttentionRuntime,tensor_batch
from loss_v3 import base_loss,objective,conditional_loss,transition_loss
from evaluation_v3 import event_lags
from adapter_v3 import AmbientFeatureAdapter,binding
torch.set_num_threads(2)

def load_old():
    path=Path(__file__).resolve().parent.parent/"ambient-attention-v2"
    sys.path.insert(0,str(path))
    try:
        spec=importlib.util.spec_from_file_location("ambient_old_model",path/"model.py")
        module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    finally:sys.path.pop(0)
    return module

class Mechanisms(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.groups=[group("train",i,True) for i in range(4)]
        cls.items=[x[0] for g in cls.groups for x in g]
        cls.b=tensor_batch(cls.items)
        cls.old=load_old()

    def test_no_test_split(self):
        with self.assertRaisesRegex(ValueError,"TRAIN_DEV_ONLY"):group("test",0)
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaisesRegex(ValueError,"TRAIN_DEV_ONLY"):build("test",Path(d)/"data.npz")

    def test_counterfactual_prefix_and_query(self):
        checked=0
        for g in self.groups:
            np.testing.assert_array_equal(g[0][2],g[1][2])
            np.testing.assert_array_equal(g[2][2],g[3][2])
            schedules=g[2][1]["events"][g[2][1]["target"]]
            if schedules and schedules[0]["start"]>0:
                start=schedules[0]["start"]
                np.testing.assert_array_equal(g[0][2][:start],g[2][2][:start]);checked+=1
            self.assertEqual(g[0][1]["gain"],g[2][1]["gain"])
        self.assertGreater(checked,0)

    def test_rng_does_not_depend_on_generation_order(self):
        before=self.groups[1][2][2]
        group("dev",6);again=group("train",1,True)
        np.testing.assert_array_equal(before,again[2][2])

    def test_stream_frontend_and_gap_history(self):
        data,_,pcm=self.groups[0][3];front=Frontend()
        rows=[front.push(x,bool(v)) for x,v in zip(pcm.reshape(-1,WINDOW),data["valid"])]
        for k in ("x","short","fine","fine_valid","power","rms"):
            actual=np.stack([r[k] for r in rows])
            np.testing.assert_allclose(actual,data[k],rtol=0,atol=2e-5,equal_nan=False)
        gaps=np.flatnonzero(data["valid"]==0)
        self.assertGreater(len(gaps),0)
        self.assertEqual(data["fine_valid"][0],0)
        for i in gaps:
            self.assertEqual(data["fine_valid"][i],0)
            if i+1<STEPS:self.assertEqual(data["fine_valid"][i+1],0)

    def test_future_pcm_cannot_change_prefix_features(self):
        d,_,pcm=self.groups[1][3];changed=pcm.copy();changed[20*WINDOW:]*=7
        a=extract(pcm,d["valid"]);b=extract(changed,d["valid"])
        for k in a:np.testing.assert_array_equal(a[k][:20],b[k][:20])

    def test_order_information_exists_before_average(self):
        r=np.random.default_rng(602);pcm=r.normal(size=WINDOW).astype(np.float32)
        pcm*=np.repeat(np.linspace(.1,2,8).astype(np.float32),512)
        reverse=pcm.reshape(8,512)[::-1].reshape(-1)
        np.testing.assert_allclose(powers(pcm),powers(reverse),rtol=0,atol=2e-5)
        self.assertGreater(float(abs(short_features(pcm)-short_features(reverse)).max()),.01)

    def test_physical_partial_windows_retained(self):
        found=False
        for g in self.groups:
            item,meta,_=g[2];c=meta["target"]
            for ev in meta["events"][c]:
                i=ev["start"]//WINDOW
                if ev["start"]%WINDOW:
                    self.assertEqual(item["presence"][i,c],1);found=True
        self.assertTrue(found)
        self.assertTrue(np.isfinite(self.b["fine"].numpy()).all())

    def test_n0_exact_old_d_forward_and_loss(self):
        torch.manual_seed(73);old=self.old.AmbientNet("D")
        new=AmbientNet("N0");new.load_state_dict(old.state_dict())
        b={k:v[:4] for k,v in self.b.items()}
        with torch.no_grad():
            a,ha=old(b["x"],b["query"],b["valid"],rms=b["rms"])
            z,hz=new(b)
        for k in a:torch.testing.assert_close(a[k],z[k],rtol=0,atol=2e-5)
        torch.testing.assert_close(ha,hz,rtol=0,atol=2e-5)
        b["passive_valid"]=torch.ones_like(b["presence"])
        old_loss,_=self.old.loss(a,b,"D");new_loss,_,_=objective(z,b,"N0")
        torch.testing.assert_close(old_loss,new_loss,rtol=0,atol=2e-5)

    def test_loss_arms_identical_initial_architecture(self):
        states=[]
        for arm in ("N2","N3","N4","N5"):
            torch.manual_seed(73);m=AmbientNet(arm);states.append(m.state_dict())
        for state in states[1:]:
            self.assertEqual(state.keys(),states[0].keys())
            for k in state:torch.testing.assert_close(state[k],states[0][k],rtol=0,atol=0)

    def test_query_cannot_change_acoustic_state(self):
        b={k:v[:2,:16] for k,v in self.b.items()};other={**b,"query":1-b["query"]}
        for arm in ARMS:
            torch.manual_seed(73);m=AmbientNet(arm)
            with torch.no_grad():a,ha=m(b);z,hz=m(other)
            for k in ("presence","masks","future"):torch.testing.assert_close(a[k],z[k],rtol=0,atol=0)
            torch.testing.assert_close(ha,hz,rtol=0,atol=0)

    def test_condition_reaches_presence_and_encoder(self):
        m=AmbientNet("N3");out,_=m(self.b)
        value,counts=conditional_loss(out,self.b);value.backward()
        self.assertGreater(sum(counts.values()),0)
        self.assertGreater(float(m.presence.weight.grad.norm()),0)
        self.assertGreater(float(m.encoder[0].weight.grad.norm()),0)
        self.assertTrue(torch.isfinite(m.cell.weight_hh.grad).all())

    def test_empty_query_condition_has_zero_loss(self):
        m=AmbientNet("N3");b={**self.b,"query":torch.zeros_like(self.b["query"])}
        out,_=m(b);value,counts=conditional_loss(out,b)
        self.assertEqual(float(value.detach()),0);self.assertEqual(sum(counts.values()),0)

    def test_transition_and_persistence_penalize_actual_error(self):
        shape=(1,12,C);truth=torch.zeros(shape);truth[:,4:8]=1
        b={"valid":torch.ones(1,12),"presence":truth,"active":truth,"passive":truth,
           "passive_valid":torch.ones(shape),"query":torch.ones(shape)}
        good={k:truth*.9+.05 for k in ("presence","active","passive")}
        bad={k:1-good[k] for k in good}
        bg,pg,cg=transition_loss(good,b);bb,pb,cb=transition_loss(bad,b)
        self.assertLess(float(bg),float(bb));self.assertLess(float(pg),float(pb))
        self.assertEqual(cg,cb);self.assertGreater(cg["persistentWindows"],0)

    def test_event_missing_not_excluded_or_fabricated_latency(self):
        truth=np.zeros((1,12),bool);truth[:,2:8]=1;valid=np.ones_like(truth)
        miss=event_lags(np.zeros_like(truth),truth,valid)
        self.assertEqual(miss["opportunities"],1);self.assertEqual(miss["misses"],1)
        self.assertTrue(miss["p95IsMiss"]);self.assertIsNone(miss["p95Windows"])
        self.assertFalse(miss["deadlinePass"])

    def test_event_gap_and_short_are_separate(self):
        truth=np.zeros((2,12),bool);truth[0,2:4]=1;truth[1,2:9]=1
        valid=np.ones_like(truth);valid[1,1]=0
        result=event_lags(truth,truth,valid)
        self.assertEqual(result["exclusionReasonCounts"]["short_span"],1)
        self.assertEqual(result["exclusionReasonCounts"]["unobserved_boundary"],1)

    def test_fall_counts_two_confirmations(self):
        truth=np.ones((1,12),bool);truth[:,3:]=0
        result=event_lags(truth,truth,np.ones_like(truth),fall=True)
        self.assertEqual(result["p95Windows"],2)

    def test_cpu_cross_segment_continuation(self):
        # One continuous128window acquisition; don't reset history at the64window boundary.
        d1,_,pcm1=self.groups[1][3];d2,_,pcm2=self.groups[2][3]
        pcm=np.concatenate((pcm1,pcm2));valid=np.concatenate((d1["valid"],d2["valid"]))
        features=extract(pcm,valid);query=np.concatenate((d1["query"],d2["query"]))
        b={k:torch.from_numpy(np.asarray(v)[None]) for k,v in features.items()}
        b["query"]=torch.from_numpy(query[None]);b["valid"]=torch.from_numpy(valid[None])
        for arm in ("N0","N2","N5"):
            m=AmbientNet(arm).eval()
            with torch.no_grad():
                whole,h=m(b);left,h1=m({k:v[:,:64] for k,v in b.items()})
                right,h2=m({k:v[:,64:] for k,v in b.items()},h1)
            for k in whole:torch.testing.assert_close(whole[k],torch.cat((left[k],right[k]),1),rtol=0,atol=2e-5)
            torch.testing.assert_close(h,h2,rtol=0,atol=2e-5)
        front=Frontend();a=[];z=[]
        for chunk,vs in ((pcm1,d1["valid"]),(pcm2,d2["valid"])):
            rows=[front.push(x,bool(v)) for x,v in zip(chunk.reshape(-1,WINDOW),vs)]
            a.extend(r["fine"] for r in rows);z.extend(r["fine_valid"] for r in rows)
        np.testing.assert_allclose(np.stack(a),features["fine"],rtol=0,atol=2e-5)
        np.testing.assert_array_equal(z,features["fine_valid"])

    def test_runtime_stream_matches_batch_all_arms(self):
        data,_,pcm=self.groups[1][3]
        batch=tensor_batch([data])
        for arm in ARMS:
            torch.manual_seed(73);model=AmbientNet(arm).eval()
            with torch.no_grad():expected,_=model(batch)
            runtime=AttentionRuntime(model);rows=[]
            for x,q,v in zip(pcm.reshape(-1,WINDOW),data["query"],data["valid"]):
                target=None if not q.any() else ("motor_texture","hiss_texture","chirp_texture","ring_texture")[int(np.argmax(q))]
                rows.append(runtime.push(x,target,bool(v)))
            for field,key in (("presence","backgroundPresence"),("active","activeAttention"),("passive","passiveAttention")):
                actual=np.stack([row[key] for row in rows])
                np.testing.assert_allclose(actual,expected[field][0].numpy(),rtol=0,atol=2e-5,equal_nan=False)

    def test_frozen_group_sampler_pairs_all_variants(self):
        from train_v3 import batches
        first=list(batches(73,3,384));again=list(batches(73,3,384))
        for a,b in zip(first,again):
            np.testing.assert_array_equal(a,b)
            groups=a.reshape(4,4)//4
            np.testing.assert_array_equal(groups%4,np.arange(4)[:,None]*np.ones((1,4),int))
            np.testing.assert_array_equal(a.reshape(4,4)%4,np.tile(np.arange(4),(4,1)))

    def test_a12_adapter_cpu_round_trip(self):
        torch.manual_seed(73);m=AmbientNet("N2")
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/"untrained-mechanism.pt"
            torch.save({"format":"ambient-attention-research-v3","contractSha256":CONTRACT_SHA,
                "binding":binding(),"arm":"N2","state":m.state_dict()},path)
            a=AmbientFeatureAdapter(path,"synthetic-mechanism-epoch")
            pcm=self.groups[1][3][2]
            first=a.push(pcm[:WINDOW],sample_start=0,query="motor_texture")
            second=a.push(pcm[WINDOW:2*WINDOW],sample_start=WINDOW)
            self.assertEqual(len(first["values"]),12);self.assertEqual(second["seq"],2)
            self.assertTrue(all(0<=x<=1 for x in first["values"]))
            with self.assertRaisesRegex(ValueError,"SAMPLE_SEQUENCE"):a.push(pcm[:WINDOW],sample_start=0)

if __name__=="__main__":unittest.main()
