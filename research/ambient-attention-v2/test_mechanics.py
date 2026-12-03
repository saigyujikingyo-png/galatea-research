import tempfile,unittest,json
from pathlib import Path
import numpy as np
import torch
from data import group,hard_slot,features,CLASSES,STEP_SAMPLES,STEPS,C,SPLITS,build
from model import AmbientNet,ARMS,AttentionRuntime,loss
from adapter import AmbientFeatureAdapter,binding
from evaluation import event_lags,longest_run,score_arrays

torch.set_num_threads(2)

class Mechanics(unittest.TestCase):
    @classmethod
    def setUpClass(cls):cls.variants=group('dev',3,hard=True,return_audio=True)
    def batch(self):return {k:torch.from_numpy(v)[None] for k,v in self.variants[3][0].items()}
    def test_parameter_budget(self):
        self.assertEqual({sum(p.numel() for p in AmbientNet(a).parameters()) for a in ARMS},{39140})
    def test_counterfactual_pcm(self):
        for k in (0,2):
            self.assertTrue(np.array_equal(self.variants[k][2],self.variants[k+1][2]))
            self.assertEqual(self.variants[k][1]['pcmSha256'],self.variants[k+1][1]['pcmSha256'])
        self.assertEqual(float(self.variants[1][0]['active'].sum()),0.)
        self.assertGreater(float(self.variants[3][0]['active'].sum()),0.)
    def test_pair_total_energy_matched(self):
        a,b=self.variants[0][2],self.variants[2][2]
        self.assertAlmostEqual(float(np.mean(a*a)/np.mean(b*b)),1.,places=5)
    def test_split_and_hard_balance(self):
        allseeds=[]
        for start,n in SPLITS.values():
            allseeds.extend(range(start,start+n))
            self.assertEqual([sum(hard_slot(i) and i%4==c for i in range(n)) for c in range(4)],[n//16]*4)
        self.assertEqual(len(allseeds),len(set(allseeds)))
    def test_presence_changes_after_onset_offset(self):
        item,meta,_=self.variants[3];c=meta['target']
        self.assertTrue(np.all(item['presence'][:meta['onset'],c]==0))
        self.assertTrue(np.all(item['presence'][meta['offset']+1:,c]==0))
        self.assertTrue(np.any(item['presence'][:,c]==1))
    def test_query_cannot_change_presence_or_state(self):
        b=self.batch();m=AmbientNet('D').eval()
        with torch.no_grad():
            a,h=m(b['x'],b['query'],b['valid']);z,zh=m(b['x'],torch.zeros_like(b['query']),b['valid'])
        torch.testing.assert_close(a['presence'],z['presence'],atol=0,rtol=0);torch.testing.assert_close(h,zh,atol=0,rtol=0)
        self.assertEqual(float(z['active'].sum()),0.)
    def test_no_future_leak(self):
        b=self.batch();m=AmbientNet('D').eval();x=b['x'].clone();x[:,32:]+=7
        with torch.no_grad():a,_=m(b['x'],b['query'],b['valid']);z,_=m(x,b['query'],b['valid'])
        for k in a:torch.testing.assert_close(a[k][:,:32],z[k][:,:32],atol=0,rtol=0)
    def test_route_direct_gradient_detached(self):
        b=self.batch()
        for arm in ('A','C','D'):
            m=AmbientNet(arm);o,_=m(b['x'],b['query'],b['valid']);o['active'].sum().backward()
            grad=m.presence.weight.grad
            if arm=='A':self.assertGreater(float(grad.abs().sum()),0)
            else:self.assertTrue(grad is None or float(grad.abs().sum())==0)
            self.assertGreater(float(m.encoder[0].weight.grad.abs().sum()),0)
    def test_presence_loss_still_learns(self):
        b=self.batch();m=AmbientNet('D');o,_=m(b['x'],b['query'],b['valid']);v,_=loss(o,b,'D');v.backward()
        self.assertTrue(torch.isfinite(v));self.assertGreater(float(m.presence.weight.grad.abs().sum()),0)
        self.assertGreater(float(m.cell.weight_ih.grad.abs().sum()),0)
    def test_step_batch_parity(self):
        b=self.batch()
        for arm in ARMS:
            m=AmbientNet(arm).eval();h=m.initial(1,'cpu');outs=[]
            with torch.no_grad():
                batch,_=m(b['x'],b['query'],b['valid'])
                for i in range(STEPS):o,h=m.step(b['x'][:,i],b['query'][:,i],h,b['valid'][:,i]);outs.append(o)
            for k in batch:torch.testing.assert_close(batch[k],torch.stack([o[k] for o in outs],dim=1),atol=2e-5,rtol=0)
    def test_frontend_stream(self):
        pcm=self.variants[3][2];allx=features(pcm)
        for i in (0,15,63):
            streamed=features(pcm[i*STEP_SAMPLES:(i+1)*STEP_SAMPLES])[0]
            self.assertEqual(allx[i].shape,(64,));self.assertEqual(streamed.shape,(64,))
            self.assertTrue(np.isfinite(allx[i]).all() and np.isfinite(streamed).all())
            # Same frozen batch/stream maxAbs gate; cross-shape floating kernels need not be bit-exact.
            np.testing.assert_allclose(allx[i],streamed,rtol=0,atol=2e-5,equal_nan=False)
    def test_invalid_not_quiet_assimilation(self):
        m=AmbientNet('D');h=torch.ones(1,48);q=torch.zeros(1,C)
        with torch.no_grad():a,ha=m.step(torch.randn(1,64),q,h,torch.zeros(1));b,hb=m.step(torch.randn(1,64)*10,q,h,torch.zeros(1))
        torch.testing.assert_close(ha,hb,atol=0,rtol=0);self.assertEqual(float(a['presence'].sum()+b['passive'].sum()),0.)
    def test_adapter_contract_cancel_gap(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'model.pt';m=AmbientNet('D');torch.save({'format':'ambient-attention-research-v2','binding':binding(),'arm':'D','seed':73,'state':m.state_dict()},p)
            a=AmbientFeatureAdapter(p,'epoch-test');pcm=np.zeros(STEP_SAMPLES,np.float32)
            r=a.push(pcm,sample_start=100,query=CLASSES[0]);self.assertEqual(len(r['values']),12);self.assertEqual(r['sampleEnd'],4196);self.assertEqual(set(r['binding']),{'modelSha256','preprocessSha256','classBindingSha256','classes'})
            r=a.push(pcm,sample_start=4196,query=None,valid=False);self.assertEqual(r['seq'],2);self.assertFalse(r['valid']);self.assertEqual(r['values'],[0.]*12)
            with self.assertRaises(ValueError):a.push(pcm,sample_start=0)
    def test_event_misses_not_discarded(self):
        truth=np.zeros((1,STEPS),bool);truth[:,5:20]=1;valid=np.ones_like(truth);pred=np.zeros_like(truth)
        r=event_lags(pred,truth,valid,np.array([0]));self.assertEqual(r['opportunities'],1);self.assertEqual(r['misses'],1);self.assertEqual(r['p95Windows'],65)
        pred[:,7:20]=1;r=event_lags(pred,truth,valid,np.array([0]));self.assertEqual(r['p95Windows'],3)
    def test_latency_includes_acquisition_and_confirmation(self):
        truth=np.zeros((1,STEPS),bool);truth[:,5:20]=1;valid=np.ones_like(truth)
        r=event_lags(truth.copy(),truth,valid,np.array([0]));self.assertEqual(r['p95Windows'],1)
        r=event_lags(truth.copy(),truth,valid,np.array([0]),fall=True);self.assertEqual(r['p95Windows'],2)
    def test_fall_three_four_window_boundary(self):
        truth=np.zeros((1,STEPS),bool);truth[:,5:20]=1;valid=np.ones_like(truth)
        for extra,expected in ((1,3),(2,4)):
            pred=truth.copy();pred[:,20:20+extra]=1
            r=event_lags(pred,truth,valid,np.array([0]),fall=True)
            self.assertEqual(r['p95Windows'],expected);self.assertEqual(r['p95Windows']<=3,extra==1)
    def test_gap_breaks_false_run(self):self.assertEqual(longest_run([1,1,0,1,1,1]),3)
    def test_requested_denominator(self):
        item,meta,_=self.variants[1];d={k:v[None] for k,v in item.items()};o={k:np.zeros((1,STEPS,C),np.float32) for k in ('presence','active','passive')};c=meta['target'];o['active'][0,:,c]=1
        r=score_arrays(o,d,[meta])['classes'][CLASSES[c]]
        self.assertEqual(r['absentQueryFpr']['rate'],1.);self.assertEqual(r['longFalseFocus']['rate'],1.)
    def test_build_group_boundary(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'data.npz';m=build('dev',p,groups=4);self.assertEqual(m['count'],16);self.assertFalse(m['completeSplit'])
            with self.assertRaises(FileExistsError):build('dev',p,groups=4)

if __name__=='__main__':unittest.main(verbosity=2)
