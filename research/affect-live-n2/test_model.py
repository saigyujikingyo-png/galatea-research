"""CPU forward/format oracles by default. Optimizer tests require an explicit edge-only flag."""
import hashlib
import importlib.util
import json
import math
import os
import socket
import struct
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import torch

HERE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('_n2_train_tests',HERE/'train.py')
T=importlib.util.module_from_spec(spec);sys.modules[spec.name]=T;spec.loader.exec_module(T)
M=T.M


def config(hidden=2, projection=3, layers=1, gain='learned'):
    binding={'modelSha256':'1'*64,'preprocessVersion':'synthetic-only-v1','language':'en'}
    return {'hidden':hidden,'projection':projection,'layers':layers,'gainMode':gain,
        'sourceVersions':{'native19':'synthetic-native19','B12':'synthetic-B12','D6':'synthetic-D6',
                          'E64':M.e64_source_version(binding)},'e64Binding':binding}


def event(at=0, names=('native19',), external=True):
    cfg=config();groups={}
    for name in names:
        n=M.GROUPS[name];values=[(i+1)/(n+1) for i in range(n)]
        if name=='native19':values=[1.0]+[0.0]*6+[.2]*6+[1.0]*6
        groups[name]={'sourceVersion':cfg['sourceVersions'][name],'values':values,'mask':[True]*n,'ageMs':0}
    return {'arrivalMs':at,'externalStimulus':external,'groups':groups}


def scene(sid='s',fid='f'):
    events=[{'recordRef':sid+'-e0',**event(0,tuple(M.GROUPS))},
            {'recordRef':sid+'-e1',**event(2000,tuple(M.GROUPS),False)}]
    points=[]
    for k,at in enumerate((0,1000,2000)):
        labels={name:{'y':(k+h)%2,'status':'known','targetRef':f'{sid}-{name}-{k}'} for h,name in enumerate(M.HEADS)}
        points.append({'asOfMs':at,'phase':'inserted_quiet' if at==1000 else 'original','labels':labels})
    return {'sceneId':sid,'familyId':fid,'startMs':0,'endMs':2000,'events':events,'points':points}


def data_manifest(rows):
    cfg=config()
    return {'schemaVersion':T.SCHEMA,'purpose':'synthetic-closed-loop','clock':'core-monotonic-ms',
        'contractSha256':hashlib.sha256((HERE/'CONTRACT.md').read_bytes()).hexdigest(),
        'labelRuleSha256':hashlib.sha256(b'synthetic-mechanical-label-fixture').hexdigest(),
        'sourceVersions':cfg['sourceVersions'],'e64Binding':cfg['e64Binding'],'scenes':rows}


class PureForwardTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.backward=patch.object(torch.Tensor,'backward',side_effect=AssertionError('CPU_BACKWARD_FORBIDDEN'))
        self.step=patch.object(torch.optim.Adam,'step',side_effect=AssertionError('CPU_OPTIMIZER_FORBIDDEN'))
        self.backward.start();self.step.start()
        self.addCleanup(self.backward.stop);self.addCleanup(self.step.stop)

    def test_layout_independent_parameter_count(self):
        # d*(2*101+4*4)+2d + first GRU + second GRU + seven heads.
        fixed=M.LiveN2(config(1,2,2,'fixed'));learned=M.LiveN2(config(1,2,2,'learned'))
        self.assertEqual(sum(p.numel() for p in fixed.parameters()),483)
        self.assertEqual(sum(p.numel() for p in learned.parameters()),507)
        self.assertEqual(len(M.native_bytes(fixed)),483*4)
        self.assertEqual(len(M.native_bytes(learned)),507*4)
        self.assertFalse(any('gain' in e['name'] for e in M.tensor_layout(fixed.config)))

    def test_fixed_and_zero_gain_shared_initialization_exact(self):
        torch.manual_seed(67);fixed=M.LiveN2(config(gain='fixed'))
        torch.manual_seed(67);learned=M.LiveN2(config(gain='learned'))
        for name,value in fixed.state_dict().items():self.assertTrue(torch.equal(value,learned.state_dict()[name]),name)
        with torch.no_grad():
            fs,fo,_=fixed.read(fixed.start(0),1000,[event(0,tuple(M.GROUPS)),event(500,('B12',),False)])
            ls,lo,g=learned.read(learned.start(0),1000,[event(0,tuple(M.GROUPS)),event(500,('B12',),False)])
        self.assertTrue(torch.equal(fs.hidden[-1],ls.hidden[-1]))
        self.assertTrue(torch.equal(fo['probabilities'],lo['probabilities']))
        self.assertEqual(g[0].tolist(),[[1.0]*4]);self.assertEqual(g[1].tolist(),[[0.0,1.0,0.0,0.0]])

    def test_gru_reset_applies_to_complete_recurrent_candidate(self):
        model=M.LiveN2(config(1,1,1,'fixed')).double()
        with torch.no_grad():
            for p in model.parameters():p.zero_()
            model._native_tau=True;model.taus[0].fill_(10000)
            model.groups['native19'].bias.fill_(.8)
            cell=model.cells[0]
            cell.weight_ih.copy_(torch.tensor([[.3],[-.5],[.7]],dtype=torch.float64))
            cell.weight_hh.copy_(torch.tensor([[-.2],[.6],[.8]],dtype=torch.float64))
            cell.bias_ih.copy_(torch.tensor([.1,.2,-.3],dtype=torch.float64))
            cell.bias_hh.copy_(torch.tensor([-.4,.5,1.2],dtype=torch.float64))
            state=M.Session((torch.tensor([[.4]],dtype=torch.float64),),0,0,0)
            state,_,_=model.read(state,1000,[event(1000)])
        h=.4*math.exp(-.1);sig=lambda x:1/(1+math.exp(-x))
        r=sig(.3*.8+.1-.2*h-.4);z=sig(-.5*.8+.2+.6*h+.5)
        n=math.tanh(.7*.8-.3+r*(.8*h+1.2))
        self.assertAlmostEqual(state.hidden[0].item(),(1-z)*n+z*h,places=14)

    def test_missing_present_masked_zero_and_unknown_fresh_age_differ(self):
        model=M.LiveN2(config(1,1,1,'fixed')).double()
        with torch.no_grad():
            for p in model.parameters():p.zero_()
            model.groups['native19'].bias.fill_(.4)
            model.groups['native19'].missing.fill_(-.3)
            model.groups['native19'].weight[0,-1]=.5
            model.cells[0].weight_ih[2,0]=1
            missing=event(0,('B12',));fresh=event()
            fresh['groups']['native19']['mask']=[False]*19
            unknown=json.loads(json.dumps(fresh));unknown['groups']['native19']['ageMs']=None
            values=[model.read(model.start(0),0,[e])[0].hidden[0].item() for e in (missing,unknown,fresh)]
        self.assertLess(values[0],values[1]);self.assertLess(values[1],values[2])
        self.assertEqual(M.encode_group(unknown['groups']['native19'])[-2:],[0.0,0.0])
        self.assertEqual(M.encode_group(fresh['groups']['native19'])[-2:],[0.0,1.0])

    def test_gain_uses_projection_decayed_old_top_and_metadata(self):
        model=M.LiveN2(config(2,2,2,'learned')).double()
        with torch.no_grad():
            g=model.groups['native19'];g.weight.zero_();g.bias.copy_(torch.tensor([2.,-1.]))
            g.gainProjection.copy_(torch.tensor([.5,.6],dtype=torch.float64))
            g.gainHidden.copy_(torch.tensor([.7,.8],dtype=torch.float64))
            g.gainAgeKnown.fill_(.9);g.gainObservedFraction.fill_(1.1);g.gainBias.fill_(-.4)
            e=event();e['groups']['native19']['mask']=[True]*9+[False]*10
            state=M.Session((torch.tensor([[9.,8.]],dtype=torch.float64),torch.tensor([[.3,.4]],dtype=torch.float64)),0,0,0)
            _,_,gains=model.read(state,0,[e])
        expected=2/(1+math.exp(-(1-.6+.21+.32+.9+1.1*9/19-.4)))
        self.assertAlmostEqual(gains[0][0,0].item(),expected,places=14)

    def test_empty_query_split_and_dense_internal_quiet_anchor(self):
        torch.manual_seed(2);model=M.LiveN2(config(3,4,2)).double()
        with torch.no_grad():
            initial,_,_=model.read(model.start(0),0,[event()])
            one,one_out,_=model.read(initial,600000,[event(599000,('D6','E64'),False)])
            mid,_,_=model.read(initial,120000,[])
            split,out,_=model.read(mid,600000,[event(599000,('D6','E64'),False)])
        for a,b in zip(one.hidden,split.hidden):torch.testing.assert_close(a,b,rtol=1e-13,atol=1e-14)
        torch.testing.assert_close(one_out['probabilities'],out['probabilities'],rtol=1e-13,atol=1e-14)
        self.assertEqual(split.last_external_ms,0);self.assertEqual(split.last_event_ms,599000)
        self.assertEqual(out['excess'].tolist(),[[0.,0.,0.]])
        self.assertEqual(out['modulation'].tolist(),[[.5]*5])

    def test_stable_large_bias_and_quiet_boundary(self):
        model=M.LiveN2(config(1,1,1,'fixed')).double()
        with torch.no_grad():
            model.heads.weight.fill_(1);model.heads.bias.fill_(40)
            state=M.Session((torch.ones((1,1),dtype=torch.float64),),120000,0,0)
            out=model.readout(state)
            self.assertAlmostEqual(out['excessRaw'][0,1].item(),-math.expm1(-1),places=14)
            capped=model.readout(M.Session(state.hidden,600000,0,0))
        self.assertGreater(out['probabilities'][0,1].item(),.999999)
        self.assertEqual(capped['excess'].tolist(),[[0.,0.,0.]])
        self.assertTrue(torch.equal(capped['excessRaw'],out['excessRaw']))

    def test_external_flag_not_masks_or_magnitude_controls_origin(self):
        model=M.LiveN2(config()).double()
        with torch.no_grad():
            state,_,_=model.read(model.start(0),500000,[event(499000,('B12','D6'),False)])
            self.assertEqual(state.last_external_ms,0)
            state,_,_=model.read(state,600000,[event(599000,('B12',),True)])
            self.assertEqual(state.last_external_ms,599000)

    def test_validation_rejects_bad_source_age_mask_and_disabled_e64(self):
        cfg=config();model=M.LiveN2(cfg)
        cases=[]
        bad=event();bad['groups']['native19']['sourceVersion']='other';cases.append(bad)
        bad=event();bad['groups']['native19']['ageMs']=-1;cases.append(bad)
        bad=event();bad['groups']['native19']['mask'][0]=1;cases.append(bad)
        bad=event();bad['groups']['native19']['values'][0]=float('nan');cases.append(bad)
        for bad in cases:
            with self.subTest(bad=bad),self.assertRaises(ValueError):model.read(model.start(0),0,[bad])
        cfg['e64Binding']=None;disabled=M.LiveN2(cfg)
        with self.assertRaises(ValueError):disabled.read(disabled.start(0),0,[event(0,('E64',))])
        with self.assertRaises(ValueError):model.read(model.start(2),1,[])

    def test_native_export_cold_read_and_tau_endpoints(self):
        for layers in (1,2):
            for gain in ('fixed','learned'):
                with self.subTest(layers=layers,gain=gain),tempfile.TemporaryDirectory() as d:
                    model=M.LiveN2(config(2,2,layers,gain))
                    info=M.export_native(Path(d)/'native',model)
                    manifest=json.loads((Path(d)/'native/manifest.json').read_text())
                    data=(Path(d)/'native/weights.f32').read_bytes()
                    cold=M.load_native(manifest,data,info['weightsSha256'])
                    self.assertEqual(M.native_bytes(cold),data)
                    with self.assertRaises(ValueError):M.load_native(manifest,data+b'x',info['weightsSha256'])
                    values=list(struct.unpack('<'+'f'*(len(data)//4),data))
                    for entry in M.tensor_layout(model.config):
                        if entry['name'].endswith('tauMs'):
                            values[entry['offset']:entry['offset']+2]=[M.TAU_MIN,M.TAU_MAX]
                    endpoint=struct.pack('<'+'f'*len(values),*values)
                    manifest['weightsSha256']=hashlib.sha256(endpoint).hexdigest()
                    cold=M.load_native(manifest,endpoint,manifest['weightsSha256'])
                    self.assertEqual(M.native_bytes(cold),endpoint)

    def test_old20_native_gap_ignores_dense_only_arrivals(self):
        s=scene();s['events'].insert(1,{'recordRef':'dense',**event(1000,('D6',),False)})
        s['points'][1]['phase']='original'
        compiled=T.compile_scene(s,old=True)
        self.assertEqual(len(compiled['steps'][1]['events']),0)
        x,dt=compiled['steps'][2]['events'][0]
        self.assertEqual(x[:19],s['events'][2]['groups']['native19']['values'])
        self.assertEqual(x[19],M.phi(2000));self.assertEqual(dt,1000)
        self.assertNotEqual(x[19],M.phi(1000))

    def test_packed_sequence_matches_direct_read_with_same_time_order(self):
        a=scene('a','f1');b=scene('b','f2')
        a['events'].insert(1,{'recordRef':'a-same',**event(0,('B12',),False)})
        b['events']=b['events'][:1]
        model=M.LiveN2(config(2,3,2)).double()
        batch=T.pack_batch([T.compile_scene(x) for x in (a,b)],'cpu',torch.float64)
        with torch.no_grad():
            logits=torch.cat([x for _,x in model.chunks(batch,1)],dim=1)
            for row,s in enumerate((a,b)):
                state=model.start(s['startMs']);index=0
                for col,p in enumerate(s['points']):
                    events=[]
                    while index<len(s['events']) and s['events'][index]['arrivalMs']<=p['asOfMs']:
                        events.append({k:v for k,v in s['events'][index].items() if k!='recordRef'});index+=1
                    state,out,_=model.read(state,p['asOfMs'],events)
                    torch.testing.assert_close(torch.sigmoid(logits[row,col]),out['probabilities'][0],rtol=1e-13,atol=1e-14)

    def test_scene_head_weighting_and_chunk_sum_independent_oracle(self):
        counts=[[2,0,0,0,0,0,0],[1,0,0,0,0,0,0],[0,0,0,0,0,0,1]]
        weights=torch.tensor(T.loss_weights([{'counts':c} for c in counts]),dtype=torch.float64)
        logits=torch.zeros((3,2,7),dtype=torch.float64);y=torch.zeros_like(logits);mask=torch.zeros_like(logits,dtype=torch.bool)
        logits[0,1,0]=math.log(3);logits[1,0,0]=math.log(3);y[1,0,0]=1
        mask[0,:,0]=True;mask[1,0,0]=True;mask[2,0,6]=True
        batch={'y':y,'mask':mask}
        expected=(((math.log(2)+math.log(4))/2+math.log(4/3))/2+math.log(2))/2
        self.assertAlmostEqual(T.objective(logits,batch,weights).item(),expected,places=14)
        chunks=T.objective(logits[:,:1],batch,weights,0)+T.objective(logits[:,1:],batch,weights,1)
        self.assertAlmostEqual(chunks.item(),expected,places=14)

    def test_loader_sealed_metadata_only_and_family_leak_refused(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);entries=[]
            for split in ('train','dev'):
                s=scene(split,split+'-family');path=root/(split+'.json');T.write_json(path,s)
                entries.append({'sceneId':split,'familyId':split+'-family','split':split,'path':path.name,'sha256':T.sha256(path)})
            entries.append({'sceneId':'sealed','familyId':'test-family','split':'test','path':'sealed/DO-NOT-OPEN.json','sha256':'f'*64})
            manifest=data_manifest(entries);path=root/'manifest.json';T.write_json(path,manifest)
            _,splits,pins=T.load_numeric(path,T.sha256(path))
            self.assertEqual(set(splits),{'train','dev'});self.assertEqual(len(pins),2)
            manifest['scenes'][2]['familyId']='train-family';other=root/'leak.json';T.write_json(other,manifest)
            with self.assertRaisesRegex(ValueError,'FAMILY_LEAKAGE'):T.load_numeric(other,T.sha256(other))

    def test_unknown_labels_must_remain_null(self):
        s=scene();s['points'][0]['labels']['p3_next']={'status':'unknown','y':0,'targetRef':'attempt'}
        with self.assertRaisesRegex(ValueError,'MASKED_LABEL'):
            T.validate_scene(s,{'sceneId':'s','familyId':'f'},data_manifest([]))

    def test_masked_batch_does_not_step_or_invent_zero_loss_target(self):
        s=scene()
        for p in s['points']:
            for label in p['labels'].values():label.update(status='unknown',y=None)
        model=M.LiveN2(config());batch=T.pack_batch([T.compile_scene(s)],'cpu');counts=T.counters()
        class Optimizer:
            def zero_grad(self,**kw):pass
            def step(self):raise AssertionError('MUST_NOT_STEP')
        result=T.train_batch(model,Optimizer(),batch,{'chunkPoints':256,'clipNorm':1.},counts,lambda:None)
        self.assertIsNone(result);self.assertEqual(counts['updates'],0);self.assertEqual(counts['emptyBatches'],1)

    def test_cold_checkpoint_state_and_prediction_equal_without_training(self):
        arm={'id':'fixture','kind':'n2','hidden':2,'projection':3,'layers':2,'gainMode':'learned','tauInitMs':30000.}
        manifest=data_manifest([]);model=T.make_model(arm,manifest)
        with tempfile.TemporaryDirectory() as d,torch.no_grad():
            path=Path(d)/'state.pt';T.save_checkpoint(path,model,arm,manifest)
            cold=T.load_checkpoint(path,T.sha256(path))
            self.assertEqual(T.parameter_pin(model),T.parameter_pin(cold))
            a=model.read(model.start(0),4000,[event(0,tuple(M.GROUPS))])[1]['probabilities']
            b=cold.read(cold.start(0),4000,[event(0,tuple(M.GROUPS))])[1]['probabilities']
            self.assertTrue(torch.equal(a,b))


    def test_fit_exports_persisted_selection_without_live_tau_derivation(self):
        arms=[{'id':'old','kind':'old20-n1','hidden':2,'tauInitMs':30000.},
              {'id':'new','kind':'n2','hidden':2,'projection':3,'layers':2,'gainMode':'learned','tauInitMs':30000.}]
        cfg={'training':{'batchScenes':16,'chunkPoints':256,'maxEpochs':1,'maxUpdatesPerFit':1},
             'optimizer':{'learningRate':.003,'weightDecay':0.,'clipNorm':1.}}
        splits={'train':[scene('a','train')],'dev':[scene('d','dev')]}
        for arm in arms:
            with self.subTest(kind=arm['kind']),tempfile.TemporaryDirectory() as d:
                created=[];original_make=T.make_model
                def make(*args):
                    model=original_make(*args);created.append(model)
                    if len(created)==1:
                        # Stand in for a device-dependent derived value: the live model
                        # must not be consulted by the final exporter after selection.
                        model.tau_ms=lambda *a: (_ for _ in ()).throw(AssertionError('LIVE_TAU_EXPORT'))
                    return model
                def counted_no_optimizer(model,optimizer,batch,training,counts,budget,old=False):
                    counts['updates']+=1;counts['optimizerAttempts']+=1
                    return {'loss':0.,'preClipGradientNorm':0.}
                metrics={'commonMacroNll':1.,'heads':{n:{'nll':1.} for n in M.HEADS}}
                predictions=[[[.5]*7 for _ in splits['dev'][0]['points']]]
                out=Path(d)/'fit';receipt={}
                with patch.object(T,'make_model',side_effect=make), \
                     patch.object(T,'train_batch',side_effect=counted_no_optimizer), \
                     patch.object(T,'evaluate',return_value=(metrics,predictions)):
                    live=T.fit(arm,11,splits,data_manifest([]),cfg,'cpu',out,receipt,lambda:None)
                self.assertIs(live,created[0]);self.assertGreaterEqual(len(created),2)
                self.assertEqual(T.parameter_pin(live),receipt['selectedParameterSha256'])
                cold=T.load_checkpoint(out/'best-state.pt',receipt['checkpointSha256'],'cpu')
                expected=T.N1.native_bytes(cold) if arm['kind']=='old20-n1' else M.native_bytes(cold)
                self.assertEqual((out/'native/weights.f32').read_bytes(),expected)
                self.assertEqual(receipt['native']['weightsSha256'],hashlib.sha256(expected).hexdigest())

    def test_checkpoint_export_checks_both_pins_before_creating_output(self):
        arm={'id':'new','kind':'n2','hidden':2,'projection':3,'layers':2,'gainMode':'learned','tauInitMs':30000.}
        model=T.make_model(arm,data_manifest([]))
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/'state.pt';T.save_checkpoint(path,model,arm,data_manifest([]))
            checkpoint_sha,selected_sha=T.sha256(path),T.parameter_pin(model)
            with self.assertRaisesRegex(ValueError,'CHECKPOINT_HASH'):
                T.export_checkpoint(Path(d)/'bad-checkpoint',path,'0'*64,selected_sha)
            self.assertFalse((Path(d)/'bad-checkpoint').exists())
            with self.assertRaisesRegex(ValueError,'SELECTED_CHECKPOINT_PARAMETER'):
                T.export_checkpoint(Path(d)/'bad-selection',path,checkpoint_sha,'0'*64)
            self.assertFalse((Path(d)/'bad-selection').exists())
            # Mutating the live object cannot alter what was persisted and selected.
            with torch.no_grad():model.heads.bias.add_(1)
            first=T.export_checkpoint(Path(d)/'first',path,checkpoint_sha,selected_sha)
            second=T.export_checkpoint(Path(d)/'second',path,checkpoint_sha,selected_sha)
            self.assertEqual(first,second)
            self.assertEqual((Path(d)/'first/weights.f32').read_bytes(),(Path(d)/'second/weights.f32').read_bytes())
            self.assertEqual(T.sha256(path),checkpoint_sha)


    def test_prior_estimator_is_known_only_scene_macro_and_refuses_undefined_heads(self):
        a,b=scene('a','train-a'),scene('b','train-b')
        a['points']=a['points'][:1]
        for point in a['points']:
            for label in point['labels'].values():label['y']=1
        for point in b['points']:
            for label in point['labels'].values():label['y']=0
        # One positive scene vs three negative points: macro .5, pooled .25.
        baseline=T.train_readout_baseline([a,b],'1'*64,'2'*64)
        self.assertEqual(baseline['probabilities'],[.5]*7)
        self.assertEqual(T.constant_baseline([a,b],[scene('d','dev')])['trainProbabilities'],[.5]*7)
        b['points'][0]['labels']['p1_10'].update(status='unknown',y=None)
        self.assertEqual(T.train_macro_priors([a,b])[0],.5)
        for row in (a,b):
            for point in row['points']:point['labels']['p3_next'].update(status='unexposed',y=None,targetRef=None)
        self.assertIsNone(T.train_macro_priors([a,b])[6])
        for rows in ([],[a,b]):
            with self.assertRaisesRegex(ValueError,'PRIOR_WITHOUT_KNOWN_TRAIN_LABELS'):
                T.train_readout_baseline(rows,'1'*64,'2'*64)

    def test_prior_buffer_keeps_shared_rng_and_is_not_an_optimizer_parameter(self):
        baseline={'estimator':'scene-macro-known-v1','probabilities':[.2,.3,.8,.1,.2,.4,.1],
                  'trainManifestSha256':'1'*64,'labelRuleSha256':'2'*64}
        cfg=config(gain='fixed');torch.manual_seed(181);old=M.LiveN2(cfg)
        cfg['readoutBaseline']=baseline;torch.manual_seed(181);fixed=M.LiveN2(cfg)
        cfg['gainMode']='learned';torch.manual_seed(181);learned=M.LiveN2(cfg)
        for name,value in old.state_dict().items():
            if name!='heads.bias':self.assertTrue(torch.equal(value,fixed.state_dict()[name]),name)
        for name,value in fixed.state_dict().items():self.assertTrue(torch.equal(value,learned.state_dict()[name]),name)
        self.assertNotIn('heads.bias',dict(fixed.named_parameters()))
        self.assertIn('heads.bias',dict(fixed.named_buffers()))
        self.assertFalse(fixed.heads.bias.requires_grad);self.assertIsNone(fixed.heads.bias.grad)
        self.assertEqual(fixed.heads.bias.tolist(),M.prior_bias(baseline))
        self.assertEqual(sum(p.numel() for p in old.parameters())-sum(p.numel() for p in fixed.parameters()),7)
        self.assertEqual(len(M.native_bytes(old)),len(M.native_bytes(fixed)))
        # A single analytic derivative, no backward/optimizer step or fitting.
        logits=fixed.heads(torch.ones(1,fixed.hidden))
        loss=torch.nn.functional.binary_cross_entropy_with_logits(logits,torch.zeros_like(logits))
        gradient=torch.autograd.grad(loss,fixed.heads.weight)[0]
        self.assertTrue(bool(torch.isfinite(gradient).all()));self.assertGreater(float(gradient.abs().sum()),0)
        self.assertIsNone(fixed.heads.bias.grad)

    def test_prior_zero_state_is_neutral_but_subhalf_risk_above_prior_is_not(self):
        baseline={'estimator':'scene-macro-known-v1','probabilities':[0,1,.8,.1,.2,.4,.1],
                  'trainManifestSha256':'1'*64,'labelRuleSha256':'2'*64}
        model=M.LiveN2({**config(1,1,1,'fixed'),'readoutBaseline':baseline}).double()
        with torch.no_grad():
            model.heads.weight.fill_(1)
            rest=model.readout(model.start(0))
            state=M.Session((torch.tensor([[.4]],dtype=torch.float64),),0,0,0)
            out=model.readout(state)
        self.assertTrue(torch.equal(rest['excessRaw'],torch.zeros((1,7),dtype=torch.float64)))
        self.assertEqual(rest['modulation'].tolist(),[[.5]*5])
        self.assertTrue(bool(((rest['probabilities']>0)&(rest['probabilities']<1)).all()))
        p=out['probabilities'][0,6].item();r=rest['probabilities'][0,6].item()
        self.assertLess(p,.5);self.assertGreater(p,r)
        self.assertAlmostEqual(out['excessRaw'][0,6].item(),(p-r)/(1-r),places=14)
        self.assertGreater(out['modulation'][0,4].item(),.5)

    def test_prior_native_and_checkpoint_coldload_validate_pinned_bias(self):
        baseline={'estimator':'scene-macro-known-v1','probabilities':[.2,.3,.8,.1,.2,.4,.1],
                  'trainManifestSha256':'1'*64,'labelRuleSha256':'2'*64}
        arm={'id':'prior','kind':'n2','hidden':2,'projection':3,'layers':2,'gainMode':'learned',
             'tauInitMs':30000.,'readoutMode':'train-prior-v1'}
        model=T.make_model(arm,data_manifest([]),baseline)
        root=Path(tempfile.mkdtemp(prefix='n2-prior-cold-'))
        path=root/'state.pt';T.save_checkpoint(path,model,arm,data_manifest([]))
        cold=T.load_checkpoint(path,T.sha256(path))
        self.assertEqual(T.parameter_pin(model),T.parameter_pin(cold))
        self.assertNotIn('heads.bias',dict(cold.named_parameters()))
        info=T.export_checkpoint(root/'native',path,T.sha256(path),T.parameter_pin(model))
        manifest=json.loads((root/'native/manifest.json').read_text());data=(root/'native/weights.f32').read_bytes()
        self.assertEqual(info['format'],M.PRIOR_FORMAT);self.assertEqual(manifest['readoutBaseline'],baseline)
        loaded=M.load_native(manifest,data,info['weightsSha256'])
        self.assertEqual(M.native_bytes(loaded),data)
        with torch.no_grad():
            expected=cold.read(cold.start(0),4000,[event(0,tuple(M.GROUPS))])[1]['probabilities']
            actual=model.read(model.start(0),4000,[event(0,tuple(M.GROUPS))])[1]['probabilities']
        self.assertTrue(torch.equal(expected,actual))
        bad=dict(manifest,format=M.FORMAT)
        with self.assertRaises(ValueError):M.load_native(bad,data,info['weightsSha256'])
        changed=data[:-4]+struct.pack('<f',.1);bad=dict(manifest,weightsSha256=hashlib.sha256(changed).hexdigest())
        with self.assertRaisesRegex(ValueError,'PRIOR_BIAS'):M.load_native(bad,changed,bad['weightsSha256'])
        checkpoint=torch.load(path,weights_only=True);checkpoint['stateDict']['heads.bias'][0]+=.1
        changed_path=root/'changed.pt';torch.save(checkpoint,changed_path)
        with self.assertRaisesRegex(ValueError,'PRIOR_BIAS'):T.load_checkpoint(changed_path,T.sha256(changed_path))
        with torch.no_grad():model.heads.bias[0]+=.1
        with self.assertRaisesRegex(ValueError,'PRIOR_BIAS'):M.native_bytes(model)

    def test_prior_fit_uses_train_only_and_undefined_prior_stops_before_optimizer(self):
        arm={'id':'prior','kind':'n2','hidden':2,'projection':3,'layers':1,'gainMode':'fixed',
             'tauInitMs':30000.,'readoutMode':'train-prior-v1'}
        cfg={'training':{'batchScenes':16,'chunkPoints':256,'maxEpochs':1,'maxUpdatesPerFit':1},
             'optimizer':{'learningRate':.003,'weightDecay':0.,'clipNorm':1.}}
        train=[scene('a','train-a'),scene('b','train-b')];manifest=data_manifest([])
        root=Path(tempfile.mkdtemp(prefix='n2-prior-fit-mock-'));baselines=[]
        def counted_no_optimizer(model,optimizer,batch,training,counts,budget,old=False):
            self.assertNotIn('heads.bias',dict(model.named_parameters()))
            counts['updates']+=1;counts['optimizerAttempts']+=1
            return {'loss':0.,'preClipGradientNorm':0.}
        metrics={'commonMacroNll':1.,'heads':{n:{'nll':1.} for n in M.HEADS}}
        for variant in (0,1):
            dev=scene('dev','dev-family')
            for point in dev['points']:
                for label in point['labels'].values():label['y']=variant
            receipt={};predictions=[[[.5]*7 for _ in dev['points']]]
            with patch.object(T,'train_batch',side_effect=counted_no_optimizer),                  patch.object(T,'evaluate',return_value=(metrics,predictions)):
                model=T.fit(arm,13,{'train':train,'dev':[dev]},manifest,cfg,'cpu',root/str(variant),receipt,
                            lambda:None,train_manifest_sha256='3'*64)
            baselines.append(receipt['readoutBaseline'])
            self.assertEqual(receipt['native']['format'],M.PRIOR_FORMAT)
            self.assertEqual(receipt['readoutBaseline']['probabilities'],T.train_macro_priors(train))
            self.assertEqual(receipt['readoutBaseline']['trainManifestSha256'],'3'*64)
            self.assertEqual(receipt['readoutBaseline']['labelRuleSha256'],manifest['labelRuleSha256'])
        self.assertEqual(baselines[0],baselines[1])
        with patch.object(torch.optim,'Adam',side_effect=AssertionError('OPTIMIZER_MUST_NOT_EXIST')):
            with self.assertRaisesRegex(ValueError,'PRIOR_WITHOUT_KNOWN_TRAIN_LABELS'):
                T.fit(arm,13,{'train':[],'dev':[scene()]},manifest,cfg,'cpu',root/'invalid',{},lambda:None,
                      train_manifest_sha256='3'*64)
        self.assertFalse((root/'invalid').exists())

    def test_prior_config_is_explicit_and_gain_pairs_do_not_cross_readout_conditions(self):
        arm={'id':'prior','kind':'n2','hidden':2,'projection':3,'layers':1,'gainMode':'fixed',
             'tauInitMs':30000.,'readoutMode':'train-prior-v1'}
        cfg={'schemaVersion':T.CONFIG_SCHEMA,'purpose':'synthetic-closed-loop',
             'sourceSha256':{p:'0'*64 for p in T.SOURCE_PATHS},'runtime':{'python':'synthetic','torch':'synthetic'},
             'execution':{'hostname':'synthetic','device':'cpu','deviceName':'synthetic','cpuThreads':1,'maxSeconds':30},
             'arms':[arm],'seeds':[1],'optimizer':{'learningRate':.003,'weightDecay':0.,'clipNorm':1.},
             'training':{'batchScenes':16,'chunkPoints':256,'maxEpochs':1,'maxUpdatesPerFit':1},
             'selectionHeads':[M.HEADS[i] for i in T.COMMON]}
        T.validate_config(cfg)
        for invalid in (None,'posthoc'):
            bad=json.loads(json.dumps(cfg));bad['arms'][0]['readoutMode']=invalid
            with self.assertRaisesRegex(ValueError,'READOUT_MODE'):T.validate_config(bad)
        bad=json.loads(json.dumps(cfg));bad['arms'][0]={'id':'old','kind':'old20-n1','hidden':2,
            'tauInitMs':30000.,'readoutMode':'train-prior-v1'}
        with self.assertRaises(ValueError):T.validate_config(bad)
        fits=[]
        for prior in (False,True):
            for gain in ('fixed','learned'):
                a={**arm,'id':str(prior)+'-'+gain,'gainMode':gain}
                if not prior:del a['readoutMode']
                fits.append({'arm':a,'seed':1,'counters':T.counters(),'initialSharedParameterSha256':str(prior),
                    'bestDev':{'commonMacroNll':.6,'heads':{n:{'nll':.6} for n in M.HEADS}}})
        pairs=T.comparisons(fits)
        self.assertEqual(len(pairs),2);self.assertTrue(all(p['matchedBudgetAndSharedInit'] for p in pairs))
        self.assertTrue(all(p['learned'].split('-')[0]==p['fixed'].split('-')[0] for p in pairs))


@unittest.skipUnless(os.environ.get('AFFECT_N2_EDGE_OPTIMIZER')=='1','edge optimizer scope not enabled')
class EdgeOptimizerTests(unittest.TestCase):
    def setUp(self):
        expected=os.environ.get('AFFECT_N2_EXPECTED_HOST')
        if not expected or expected!=socket.gethostname():raise RuntimeError('EXPLICIT_EDGE_HOST_REQUIRED')
        if 'RTX PRO 4000' not in torch.cuda.get_device_name(0):raise RuntimeError('EDGE_GPU_REQUIRED')
        if os.environ.get('CUBLAS_WORKSPACE_CONFIG') not in (':4096:8',':16:8'):raise RuntimeError('CUBLAS_CONFIG')
        torch.set_num_threads(1);torch.use_deterministic_algorithms(True);self.device=torch.device('cuda:0')

    def test_real_backward_one_step_gain_update_and_cold(self):
        torch.manual_seed(9);model=M.LiveN2(config(3,4,2)).to(self.device)
        rows=[T.compile_scene(scene('a','a')),T.compile_scene(scene('b','b'))]
        batch=T.pack_batch(rows,self.device);counts=T.counters()
        optimizer=torch.optim.Adam(model.parameters(),lr=.01)
        before=T.parameter_pin(model)
        result=T.train_batch(model,optimizer,batch,{'chunkPoints':1,'clipNorm':1.},counts,lambda:None)
        self.assertEqual(counts['updates'],1);self.assertEqual(counts['optimizerAttempts'],1)
        self.assertFalse(counts['optimizerInflight']);self.assertEqual(counts['pointExposures'],6)
        self.assertEqual(counts['eventExposures'],4);self.assertNotEqual(before,T.parameter_pin(model))
        self.assertTrue(math.isfinite(result['preClipGradientNorm']))
        self.assertTrue(any(v['nonzero']>0 for v in T.gain_summary(model).values()))

    def test_prior_real_step_updates_weights_but_not_frozen_bias(self):
        torch.manual_seed(29)
        baseline=T.train_readout_baseline([scene('a','train-a')],'1'*64,'2'*64)
        model=M.LiveN2({**config(3,4,1),'readoutBaseline':baseline}).to(self.device)
        batch=T.pack_batch([T.compile_scene(scene('a','train-a'))],self.device)
        counts=T.counters();optimizer=torch.optim.Adam(model.parameters(),lr=.01,weight_decay=.02)
        before=model.heads.bias.detach().clone();weight=model.heads.weight.detach().clone()
        T.train_batch(model,optimizer,batch,{'chunkPoints':256,'clipNorm':1.},counts,lambda:None)
        self.assertEqual(counts['updates'],1);self.assertEqual(counts['optimizerAttempts'],1)
        self.assertTrue(torch.equal(before,model.heads.bias));self.assertIsNone(model.heads.bias.grad)
        self.assertFalse(torch.equal(weight,model.heads.weight));M.validate_prior_buffer(model)

    def test_failed_optimizer_preserves_attempt_and_inflight_counts(self):
        torch.manual_seed(5);model=M.LiveN2(config()).to(self.device)
        batch=T.pack_batch([T.compile_scene(scene())],self.device);counts=T.counters()
        optimizer=torch.optim.Adam(model.parameters(),lr=.001)
        with patch.object(optimizer,'step',side_effect=RuntimeError('synthetic optimizer failure')):
            with self.assertRaisesRegex(RuntimeError,'synthetic optimizer'):
                T.train_batch(model,optimizer,batch,{'chunkPoints':256,'clipNorm':1.},counts,lambda:None)
        self.assertEqual(counts['updates'],0);self.assertEqual(counts['optimizerAttempts'],1)
        self.assertTrue(counts['optimizerInflight']);self.assertEqual(counts['eventExposures'],2)

    def test_tiny_actual_fit_checkpoint_and_native_export(self):
        arm={'id':'tiny','kind':'n2','hidden':2,'projection':3,'layers':1,'gainMode':'learned','tauInitMs':30000.}
        cfg={'training':{'batchScenes':16,'chunkPoints':256,'maxEpochs':2,'maxUpdatesPerFit':2},
             'optimizer':{'learningRate':.005,'weightDecay':0.,'clipNorm':1.}}
        splits={'train':[scene('a','train-a'),scene('b','train-b')],'dev':[scene('d','dev-family')]}
        receipt={}
        with tempfile.TemporaryDirectory() as d:
            out=Path(d)/'fit';model=T.fit(arm,11,splits,data_manifest([]),cfg,self.device,out,receipt,lambda:None)
            cold=T.load_checkpoint(out/'best-state.pt',receipt['checkpointSha256'],self.device)
            self.assertEqual(receipt['state'],'COMPLETE');self.assertEqual(receipt['counters']['updates'],2)
            self.assertEqual(T.parameter_pin(model),T.parameter_pin(cold))
            self.assertEqual((out/'native/weights.f32').stat().st_size,receipt['native']['bytes'])



class RetentionProfileTests(unittest.TestCase):
    """CPU derivatives and forward mechanics only. No optimizer is constructed."""
    def setUp(self):
        torch.set_num_threads(1)
        guard=patch.object(torch.optim.Adam,'__init__',side_effect=AssertionError('NO_OPTIMIZER'))
        guard.start();self.addCleanup(guard.stop)

    def cfg(self, h=3, d=4, layers=1, bounded=True, chrono=True):
        cfg=config(h,d,layers)
        cfg.update(taskFeedbackProfile=M.TASK_FEEDBACK_PROFILE, inputUnits=M.INPUT_UNITS)
        cfg['sourceVersions']['T15']=M.TASK_SOURCE_VERSION
        if bounded:cfg['transitionProfile']=M.TRANSITION_PROFILE
        if chrono:cfg['updateInitialization']=M.UPDATE_INITIALIZATION
        return cfg

    def task(self, at=0, result=1.):
        return {'arrivalMs':at,'externalStimulus':False,'groups':{'T15':{
            'sourceVersion':M.TASK_SOURCE_VERSION, 'values':[1.,0.,result,1.]+[0.,0.,1.,0.,0.,0.,0.]+[1.,.5,.25,.75],
            'mask':[True]*15,'ageMs':None}}}

    def test_exact_extra_layout_and_explicit_sources(self):
        old=config(16,64);cfg=self.cfg(16,64)
        self.assertEqual(M.GROUPS,{'native19':19,'B12':12,'D6':6,'E64':64})
        old_count=sum(p.numel() for p in M.LiveN2(old).parameters())
        new=M.LiveN2(cfg)
        self.assertEqual(sum(p.numel() for p in new.parameters())-old_count,2259)
        self.assertEqual(list(new.group_dimensions),[*M.GROUPS,'T15'])
        task_rows=[r for r in M.tensor_layout(cfg) if r['name'].startswith('groups.T15.')]
        self.assertEqual([r['shape'] for r in task_rows],[[64,32],[64],[64],[64],[16],[1],[1],[1]])
        for change in ({'taskFeedbackProfile':None},{'taskFeedbackProfile':'wrong'},
                       {'sourceVersions':config()['sourceVersions']},
                       {'sourceVersions':{**cfg['sourceVersions'],'T15':'wrong'}}):
            with self.subTest(change=change),self.assertRaises(ValueError):M.LiveN2({**cfg,**change})
        with self.assertRaises(ValueError):M.LiveN2(old).read(M.LiveN2(old).start(0),0,[self.task()])
        for key in ('transitionProfile','updateInitialization'):
            with self.subTest(key=key),self.assertRaises(ValueError):M.LiveN2({**cfg,key:None})

    def test_chrono_changes_only_z_bias_keeps_rng_and_trainability(self):
        for h in (1,16):
            torch.manual_seed(211);old=M.LiveN2(self.cfg(h,4,2,False,False));after_old=torch.rand(8)
            torch.manual_seed(211);new=M.LiveN2(self.cfg(h,4,2,False,True));after_new=torch.rand(8)
            self.assertTrue(torch.equal(after_old,after_new))
            self.assertEqual(sum(p.numel() for p in old.parameters()),sum(p.numel() for p in new.parameters()))
            for name,value in old.state_dict().items():
                actual=new.state_dict()[name]
                if name.startswith('cells.') and name.endswith(('bias_ih','bias_hh')):
                    self.assertTrue(torch.equal(value[:h],actual[:h]));self.assertTrue(torch.equal(value[2*h:],actual[2*h:]))
                else:self.assertTrue(torch.equal(value,actual),name)
            expected=torch.tensor([math.log(4*8**(i/max(h-1,1))-1) for i in range(h)])
            for cell in new.cells:
                self.assertTrue(torch.equal(cell.bias_ih[h:2*h],expected))
                self.assertEqual(cell.bias_hh[h:2*h].tolist(),[0.]*h)
                self.assertTrue(cell.bias_ih.requires_grad and cell.bias_hh.requires_grad)

    def test_scalar_same_time_retention_gradient_and_new_evidence(self):
        for chrono in (False,True):
            model=M.LiveN2(self.cfg(1,1,1,False,chrono)).double()
            with torch.no_grad():
                z_bias=model.cells[0].bias_ih[1].clone()
                for p in model.parameters():p.zero_()
                if chrono:model.cells[0].bias_ih[1].copy_(z_bias)
                model._native_tau=True;model.taus[0].fill_(30000)
            initial=torch.tensor([[1.]],dtype=torch.float64,requires_grad=True)
            state=M.Session((initial,),0,0,0)
            out,_,_=model.read(state,0,[event(0,('native19',),False),event(0,('B12',),False),event(0,('D6',),False)])
            z=torch.sigmoid(model.cells[0].bias_ih[1])
            self.assertAlmostEqual(out.hidden[0].item(),float(z.detach()**3),places=14)
            grad=torch.autograd.grad(out.hidden[0].sum(),initial,retain_graph=True)[0]
            self.assertAlmostEqual(grad.item(),float(z.detach()**3),places=14)
            if chrono:self.assertAlmostEqual(out.hidden[0].item(),.75**3,places=7)
            else:self.assertEqual(out.hidden[0].item(),.125)
            with torch.no_grad():
                model.groups['T15'].weight[0,2]=1.;model.cells[0].weight_ih[2,0]=1.
            new,_,_=model.read(model.start(0),0,[self.task(result=-1)])
            self.assertLess(new.hidden[0].item(),0)
            z_grad=torch.autograd.grad(new.hidden[0].sum(),model.cells[0].bias_ih)[0][1]
            self.assertNotEqual(z_grad.item(),0)

    def test_bounded_radial_map_value_and_analytic_jacobian(self):
        x=torch.tensor([[3.,-4.],[.2,.8]],dtype=torch.float64,requires_grad=True)
        actual=M.bounded_projection(x);expected=x/torch.sqrt(1+x.square().mean(dim=-1,keepdim=True))
        torch.testing.assert_close(actual,expected,rtol=1e-15,atol=1e-15)
        self.assertTrue(torch.autograd.gradcheck(M.bounded_projection,(x,),eps=1e-6,atol=1e-8,rtol=1e-6))
        self.assertTrue(bool((actual.square().mean(dim=-1)<1).all()))
        self.assertAlmostEqual((actual[0,0]/actual[0,1]).item(),-.75,places=15)
        huge=torch.tensor([[1e300,-1e300]],dtype=torch.float64)
        self.assertTrue(bool(torch.isfinite(M.bounded_projection(huge)).all()))
        torch.testing.assert_close(M.bounded_projection(huge),torch.tensor([[1.,-1.]],dtype=torch.float64),rtol=1e-15,atol=0)

    def test_t15_filter_and_arbitrary_query_partitions(self):
        for bounded in (False,True):
            for chrono in (False,True):
                cfg={**self.cfg(layers=2,bounded=bounded,chrono=chrono),'measurementProfile':M.MEASUREMENT_PROFILE}
                torch.manual_seed(87);model=M.LiveN2(cfg).double()
                dense=event(10,('B12',),False)
                dense['groups']['B12']['measurement']={'sourceEpoch':'original-synthetic','sampleSeq':1}
                events=[event(0),dense,self.task(10),self.task(37,-1)]
                with torch.no_grad():
                    one,_,_=model.read(model.start(0),2000,events)
                    split,_,_=model.read(model.start(0),5,events[:1])
                    split,_,_=model.read(split,10,events[1:2])
                    split,_,_=model.read(split,20,events[2:3])
                    split,_,_=model.read(split,2000,events[3:])
                    for a,b in zip(one.hidden,split.hidden):torch.testing.assert_close(a,b,rtol=1e-13,atol=1e-14)
                    pre,_,_=model.read(model.start(0),10,events[:2])
                    mixed=self.task(10);mixed['groups'].update(dense['groups'])
                    got,_,_=model.read(pre,10,[mixed]);expected,_,_=model.read(pre,10,[self.task(10)])
                    for a,b in zip(got.hidden,expected.hidden):self.assertTrue(torch.equal(a,b))
                    self.assertEqual(got.measurement_reports[0]['status'],'duplicate')
                    quiet,out,_=model.read(one,600000,[self.task(600000)])
                    self.assertEqual(quiet.last_external_ms,0);self.assertEqual(out['modulation'].tolist(),[[.5]*5])

    def test_batch_and_value_backbone_receive_t15_with_gradients(self):
        cfg=self.cfg();model=M.LiveN2(cfg)
        sc=scene();sc['events']=[{'recordRef':'task0',**self.task(0)}, {'recordRef':'task1',**self.task(2000,-1)}]
        compiled=T.compile_scene(sc,input_units=M.INPUT_UNITS,task_feedback_profile=M.TASK_FEEDBACK_PROFILE)
        batch=T.pack_batch([compiled],'cpu');counts=T.counters(M.TASK_FEEDBACK_PROFILE)
        logits=torch.cat([x for _,x in model.chunks(batch,256,counts)],dim=1)
        self.assertEqual(counts['groupExposures']['T15'],2);self.assertEqual(counts['eventExposures'],2)
        grad=torch.autograd.grad(logits.sum(),model.groups['T15'].weight)[0]
        self.assertTrue(bool(torch.isfinite(grad).all()));self.assertGreater(float(grad.abs().sum()),0)
        self.assertIn('T15',T.gain_summary(model))
        # Original Q head, original hidden size, no separate T15 encoder.
        A=T.module_from('_retention_original_action_value',HERE.parent/'affect-action-value-1/model.py')
        q=A.ActionValueNetwork(cfg,'MC');batch['goals']=torch.tensor([[[1.,.5,.25,.75]]*3])
        counts=T.counters(M.TASK_FEEDBACK_PROFILE)
        value=next(q.chunks(batch,counts=counts))[2]
        self.assertEqual(counts['groupExposures']['T15'],2)
        grad=torch.autograd.grad(value.sum(),q.backbone.groups['T15'].weight)[0]
        self.assertGreater(float(grad.abs().sum()),0)

    def test_checkpoint_native_profiles_and_changed_learned_bias_cold(self):
        cfg=self.cfg();arm={'id':'new','kind':'n2',**{k:cfg[k] for k in ('hidden','projection','layers','gainMode',
            'inputUnits','taskFeedbackProfile','transitionProfile','updateInitialization')},'tauInitMs':30000.}
        manifest={k:cfg[k] for k in ('sourceVersions','e64Binding','taskFeedbackProfile')}
        model=T.make_model(arm,manifest)
        with torch.no_grad():model.cells[0].bias_ih[model.hidden:2*model.hidden].add_(.17)
        directory=Path(tempfile.mkdtemp(prefix='retained-n2-retention-'))
        print('RETAINED_SYNTHETIC_RETENTION:',directory)
        checkpoint=directory/'state.pt';T.save_checkpoint(checkpoint,model,arm,manifest)
        cold=T.load_checkpoint(checkpoint,T.sha256(checkpoint))
        self.assertEqual(T.parameter_pin(model),T.parameter_pin(cold))
        artifact=M.export_native(directory/'native',cold);mf=json.loads((directory/'native/manifest.json').read_text())
        self.assertNotIn('updateInitialization',mf);self.assertEqual(mf['transitionProfile'],M.TRANSITION_PROFILE)
        self.assertEqual(mf['taskFeedbackProfile'],M.TASK_FEEDBACK_PROFILE)
        raw=(directory/'native/weights.f32').read_bytes();loaded=M.load_native(mf,raw,artifact['weightsSha256'],torch.float32)
        with torch.no_grad():
            a=cold.read(cold.start(0),1000,[self.task()])[0]
            b=loaded.read(loaded.start(0),1000,[self.task()])[0]
        for h,j in zip(a.hidden,b.hidden):self.assertTrue(torch.equal(h,j))
        self.assertEqual(M.native_bytes(loaded),raw)
        with self.assertRaises(ValueError):M.load_native({**mf,'updateInitialization':M.UPDATE_INITIALIZATION},raw,artifact['weightsSha256'])
        with self.assertRaises(ValueError):T.make_model({k:v for k,v in arm.items() if k!='taskFeedbackProfile'},manifest)

    def test_gain_comparisons_do_not_cross_transition_initialization_or_task_profiles(self):
        base={'id':'l','kind':'n2','hidden':3,'projection':4,'layers':1,'tauInitMs':30000.,'gainMode':'learned'}
        for key,value in [('transitionProfile',M.TRANSITION_PROFILE),('updateInitialization',M.UPDATE_INITIALIZATION),
                          ('taskFeedbackProfile',M.TASK_FEEDBACK_PROFILE)]:
            a={'arm':{**base,key:value},'seed':11}
            b={'arm':{**base,'id':'f','gainMode':'fixed'},'seed':11}
            self.assertEqual(T.comparisons([a,b]),[])


if __name__=='__main__':unittest.main(verbosity=2)
