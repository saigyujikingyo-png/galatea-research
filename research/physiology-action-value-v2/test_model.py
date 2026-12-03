"""Synthetic CPU forward/gradient/format tests. No optimizer, device, or dataset."""
from __future__ import annotations
import copy
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
import torch

HERE = Path(__file__).resolve().parent
def module(name, path):
    spec = importlib.util.spec_from_file_location(name,path)
    value = importlib.util.module_from_spec(spec); sys.modules[name] = value; spec.loader.exec_module(value); return value
V = module('_physiology_value_tests',HERE/'model.py')
T = module('_physiology_targets_tests',HERE/'targets.py')
N = module('_physiology_original_trainer_tests',HERE.parent/'affect-live-n2/train.py')
M = V.M

def config(*, split=False, ambient=True):
    c = {'hidden':4,'projection':3,'layers':1,'gainMode':'learned','e64Binding':None,
        'sourceVersions':{'native19':'core-native19/1','B12':'synthetic-B','D6':'synthetic-D','E64':'disabled',
                          'T15':'core-task-feedback/1','P16':'core-physiology/1'},
        'taskFeedbackProfile':'observed-task-v1','physiologyProfile':'P16-v1','physiologyMaxAgeMs':30000,
        'measurementProfile':'source-sample-v1','transitionProfile':'rms-bounded-v1'}
    if ambient: c.update(ambientProfile='A12-v1'); c['sourceVersions']['A12']='ambient-attention/1'
    if split: c['writeProfile']='source-time-split-v1'
    return c

def event(name, at, seq=1, known=True):
    if name == 'P16': values=[.7,.4,-.5,.5,.3,.6,7200,0,0,0,100,3600,1,0,0,0]
    elif name == 'A12': values=[.1,.2,.3,.4]*3
    else: values=[0.0]*M.group_dimensions('observed-task-v1','P16-v1','A12-v1')[name]
    return {'arrivalMs':at,'externalStimulus':False,'groups':{name:{'sourceVersion':config()['sourceVersions'][name],
        'values':values,'mask':[known]*len(values),'ageMs':0,
        **({'measurement':{'sourceEpoch':'synthetic-owner','sampleSeq':seq}} if name in ('P16','A12','B12','D6') else {})}}}

GOAL={'id':'synthetic-goal','revision':1,'values':[1,.5,.4,.3]}
def context(goal=GOAL, act='ENTER_SLEEP'):
    return {'goal':goal,'candidates':[{'option':'ACT','act':act},{'option':'REST','act':None}]}

class OwnerInputTests(unittest.TestCase):
    def test_masks_units_and_profiles(self):
        self.assertEqual(M.owner_values('P16',[0,0,-.5,.5,0,0,86400,43200,0,43200,200000,43200,1,0,0,0],[True]*16),
                         [0,0,-.5,.5,0,0,1,1,0,1,1,1,1,0,0,0])
        self.assertEqual(M.owner_values('P16',[-10]*16,[False]*16),[0]*16)
        for mutation in ({'physiologyMaxAgeMs':30001},{'measurementProfile':None},{'physiologyProfile':'bad'},
                         {'physiologyProfile':None},{'ambientProfile':None}):
            with self.assertRaises(ValueError): M.LiveN2({**config(),**mutation})
        with self.assertRaises(ValueError): M.owner_values('A12',[1.1]*12,[True]*12)

    def test_live_and_compiled_forward_share_measurements_and_source_clocks(self):
        labels={h:{'status':'known','y':0,'targetRef':None} for h in M.HEADS}
        events=[event('P16',1000),event('A12',1000),event('P16',2000),event('P16',3000,2),event('A12',3000,2)]
        scene={'startMs':0,'events':events,'points':[{'asOfMs':3000,'labels':labels},{'asOfMs':5000,'labels':labels}]}
        for split in (False,True):
            c=config(split=split); torch.manual_seed(7); model=M.LiveN2(c).double()
            compiled=N.compile_scene(scene,measurement_profile=c['measurementProfile'],task_feedback_profile=c['taskFeedbackProfile'],
                physiology_profile=c['physiologyProfile'],ambient_profile=c['ambientProfile'],write_profile=c.get('writeProfile'))
            self.assertEqual([x['status'] for x in compiled['measurementReports']],['new','new','duplicate','new','new'])
            batch=N.pack_batch([compiled],'cpu',torch.float64)
            actual=torch.sigmoid(next(model.chunks(batch,256))[1])
            state=model.start(0); expected=[]
            state,out,_=model.read(state,3000,events); expected.append(out['probabilities'])
            state,out,_=model.read(state,5000,[]); expected.append(out['probabilities'])
            torch.testing.assert_close(actual,torch.stack(expected,1),rtol=0,atol=1e-14)

    def test_new_sample_identity_conflicts_and_query_semigroup(self):
        c=config(split=True); model=M.LiveN2(c).double()
        events=[event('P16',1000),event('A12',2000),event('P16',3000,2)]
        whole,_,_=model.read(model.start(0),4000,events)
        split,_,_=model.read(model.start(0),1500,events[:1]); split,_,_=model.read(split,4000,events[1:])
        torch.testing.assert_close(whole.hidden[0],split.hidden[0],rtol=0,atol=1e-14)
        self.assertEqual(whole.source_arrivals,split.source_arrivals)
        conflict=event('P16',4000,2);conflict['groups']['P16']['values'][0]=.1
        with self.assertRaisesRegex(ValueError,'CONFLICT'): model.read(whole,4000,[conflict])

    def test_shared_initial_parameters_collapsed_context_and_gradients(self):
        torch.manual_seed(19); typed=V.PhysiologyActionValueNetwork(config(),candidate_profile='act-kind-v1').double()
        torch.manual_seed(19); collapsed=V.PhysiologyActionValueNetwork(config(),candidate_profile='act-kind-collapsed-v1').double()
        self.assertEqual(V.A.parameter_pin(typed),V.A.parameter_pin(collapsed))
        points=[{'atMs':1000,'eventCut':1,'context':context()}]
        rows=typed.forward_records(0,[event('P16',1000)],points)
        loss=rows[0]['values'].square().sum(); loss.backward()
        self.assertGreater(float(typed.backbone.groups['P16'].weight.grad.abs().sum()),0)
        p=typed.backbone.groups['P16'].weight; analytic=float(p.grad[0,0]); original=float(p[0,0].detach()); eps=1e-5
        with torch.no_grad():
            p[0,0]=original+eps; plus=float(typed.forward_records(0,[event('P16',1000)],points)[0]['values'].square().sum())
            p[0,0]=original-eps; minus=float(typed.forward_records(0,[event('P16',1000)],points)[0]['values'].square().sum());p[0,0]=original
        self.assertAlmostEqual(analytic,(plus-minus)/(2*eps),places=8)
        h=torch.ones((1,4),dtype=torch.float64)
        a=torch.tensor([V.context_features(None,{'option':'ACT','act':'ENTER_SLEEP'},'act-kind-v1')],dtype=torch.float64)
        b=torch.tensor([V.context_features(None,{'option':'ACT','act':'READ_MAIL'},'act-kind-v1')],dtype=torch.float64)
        self.assertEqual(float(typed.value(h,a)[0,0].detach()),0)
        torch.testing.assert_close(collapsed.value(h,a),collapsed.value(h,b),rtol=0,atol=0)

    def test_native_cold_export_and_real_typescript_parity(self):
        node=os.environ.get('NODE_EXECUTABLE') or shutil.which('node')
        if node is None: self.skipTest('Node executable unavailable')
        directory=Path(tempfile.mkdtemp(prefix='physiology-value-parity-'))
        print('RETAINED_SYNTHETIC_PARITY',directory)
        root=HERE.parent.parent
        for split in (False,True):
            d=directory/str(split);d.mkdir();torch.manual_seed(23)
            model=V.PhysiologyActionValueNetwork(config(split=split)).eval()
            b=M.export_native(d/'backbone',model.backbone)
            binding={'format':b['format'],'physiologyProfile':'P16-v1','manifestSha256':b['manifestSha256'],'weightsSha256':b['weightsSha256']}
            v=V.export_value(d/'value',model.value,binding,['SPEAK','ACT'],list(V.A.OPTIONS))
            vm=json.loads((d/'value/manifest.json').read_text()); bm=json.loads((d/'backbone/manifest.json').read_text())
            cold=V.load_value(vm,(d/'value/weights.f32').read_bytes(),v['weightsSha256'])
            self.assertEqual(V.native_bytes(cold),(d/'value/weights.f32').read_bytes())
            sources=['src/affect-live-network-n2.ts','src/affect-n2-unit-scaling.ts','src/cognitive-action-value-v2.ts',
                'src/cognitive-action-value.ts','src/cognitive-decision-codec.ts','src/affect-live-state.ts','research/physiology-action-value-v2/parity.ts']
            calls=[{'atMs':1000,'events':[event('P16',1000),event('A12',1000)],'context':context()},
                   {'atMs':2000,'events':[event('P16',2000)],'context':context(None)},
                   {'atMs':610000,'events':[event('P16',610000,2)],'context':context(GOAL,'READ_MAIL')}]
            def pin(name,p):return {'manifestPath':str(d/name/'manifest.json'),'weightsPath':str(d/name/'weights.f32'),
                                    'manifestSha256':p['manifestSha256'],'weightsSha256':p['weightsSha256']}
            request={'format':'physiology-action-value-v2-parity-request-v1','nodeVersion':subprocess.check_output([node,'--version'],text=True).strip(),
                'sourceSha256':{p:V.A.sha256(root/p) for p in sources},'backbone':pin('backbone',b),'value':pin('value',v),'startMs':0,'calls':calls}
            V.A.write_json(d/'request.json',request)
            child=subprocess.run([node,str(HERE/'parity.ts'),'--request',str(d/'request.json'),'--request-sha256',V.A.sha256(d/'request.json'),
                                  '--output',str(d/'ts.json')],capture_output=True,text=True,timeout=30)
            (d/'node.stdout.log').write_text(child.stdout);(d/'node.stderr.log').write_text(child.stderr)
            self.assertEqual(child.returncode,0,child.stderr)
            actual=json.loads((d/'ts.json').read_text())
            errors={}
            for dtype in (torch.float64,torch.float32):
                backbone=M.load_native(bm,(d/'backbone/weights.f32').read_bytes(),b['weightsSha256'],dtype)
                head=V.load_value(vm,(d/'value/weights.f32').read_bytes(),v['weightsSha256'],dtype);state=backbone.start(0); maximum=0
                for call,row in zip(calls,actual['rows'],strict=True):
                    state,out,_=backbone.read(state,call['atMs'],call['events'])
                    h={'atMs':call['atMs'],'weightsSha256':b['weightsSha256'],'topHidden':state.hidden[-1][0].tolist()}
                    expected=V.read_values(head,vm,h,call['context'])
                    left=[*h['topHidden'],*out['probabilities'][0].tolist()]
                    right=[*row['hidden'][-1],*row['probabilities']]
                    for field in ('task','physiology','combined'):
                        if expected[field] is None:self.assertIsNone(row['value'][field]);continue
                        left.extend(expected[field][o] for o in V.A.OPTIONS);right.extend(row['value'][field][o] for o in V.A.OPTIONS)
                    maximum=max(maximum,max(abs(a-b) for a,b in zip(left,right,strict=True)))
                    self.assertEqual(state.last_external_ms,row['lastExternalMs'])
                self.assertLess(maximum,2e-12 if dtype==torch.float64 else 2e-6);errors[str(dtype)]=maximum
            V.A.write_json(d/'comparison.json',{'status':'PASS','maxAbsoluteError':errors,'optimizerUpdates':0,'calls':len(calls)})

class TargetTests(unittest.TestCase):
    def interval(self,start,end,p=.4,d=.2,status='known',ref='r'):
        return {'recordRef':ref,'fromMs':start,'toMs':end,'status':status,
                'awakePressureIntegralMs':p*(end-start) if status=='known' else None,
                'activityDutyIntegralMs':d*(end-start) if status=='known' else None}
    def target(self,segments,end=T.HORIZON_MS,termination='horizon'):
        return T.physiology_target({'asOfMs':0,'throughMs':end,'termination':termination,'segments':segments})
    def test_continuous_discount_and_partition_invariance(self):
        h=T.HORIZON_MS; one=self.target([self.interval(0,h)])
        split=self.target([self.interval(0,h/2,ref='before-revision'),self.interval(h/2,h,ref='after-revision')])
        rate=math.log(2)/T.HALF_LIFE_MS
        expected=-.6*(-math.expm1(-rate*h))/(rate*h)/2
        self.assertAlmostEqual(one['value'],expected,places=14);self.assertAlmostEqual(one['value'],split['value'],places=14)
        self.assertTrue(one['fullHorizon'])
    def test_actual_sleep_activity_cost_and_shorter_end_are_not_zero_future(self):
        h=T.HORIZON_MS
        busy=self.target([self.interval(0,h,p=0,d=.8,ref='actual-activity-while-asleep')]);self.assertLess(busy['value'],0)
        short=self.target([self.interval(0,1000)],1000,'episode_end')
        self.assertEqual(short['coverageMs'],1000);self.assertFalse(short['fullHorizon'])
        with self.assertRaises(ValueError):self.target([self.interval(0,1000)],1000,'horizon')
    def test_unknown_censored_gaps_and_duplicate_evidence(self):
        h=T.HORIZON_MS
        self.assertIsNone(self.target([self.interval(0,h,status='unknown')])['value'])
        self.assertIsNone(self.target([self.interval(0,h)],h,'censored')['value'])
        with self.assertRaises(ValueError):self.target([self.interval(1,h)])
        with self.assertRaises(ValueError):self.target([self.interval(0,h/2),self.interval(h/2,h)])
        with self.assertRaises(ValueError):self.target([self.interval(0,h,p=1.01)])
    def test_task_null_and_same_revision_delegate(self):
        scene={'points':[{'asOfMs':0},{'asOfMs':1000}], 'decisions':[
            {'pointIndex':0,'goal':None}, {'pointIndex':1,'goal':GOAL,'execution':'confirmed',
            'rewardInterval':{'status':'known','throughMs':2000,'terminal':True,'rewards':[]}}]}
        self.assertEqual(T.task_targets(scene),[{'I':None,'MC':None},{'I':0.0,'MC':0.0}])


class ContinuationTests(unittest.TestCase):
    def input(self):
        return {'asOfMs':1000,'throughMs':1000+T.HORIZON_MS,'coverageStatus':'known',
            'currentGoal':{'id':'current','revision':1},'tasks':[
                {'goal':{'id':name,'revision':1},'releaseRef':'release-'+name,'releasedAtMs':1000+minute*60000,
                 'terminalRef':'terminal-'+name,'terminalAtMs':1000+(minute+1)*60000,'status':'achieved'}
                for name,minute in (('current',0),('next-a',22),('next-b',28),('next-c',34))]}
    def test_completion_ranking_fixed_denominator_and_current_excluded(self):
        value=self.input();actual=T.continuation_task_target(value)
        expected=sum(2**(-minute/20)/3 for minute in (23,29,35))
        self.assertAlmostEqual(actual['value'],expected,places=15)
        self.assertEqual(actual['denominator'],3);self.assertEqual(actual['includedTasks'],3)
        self.assertEqual(actual['excludedCurrentTasks'],[{'id':'current','revision':1}])
        missed=copy.deepcopy(value)
        for task in missed['tasks'][1:]:task['status']='not-achieved'
        self.assertEqual(T.continuation_task_target(missed)['value'],0)
        one=copy.deepcopy(missed);one['tasks'][1]['status']='achieved'
        self.assertGreater(T.continuation_task_target(one)['value'],0)
        self.assertLess(T.continuation_task_target(one)['value'],expected)
        value['tasks'][0]['status']='unknown'
        self.assertEqual(T.continuation_task_target(value)['value'],actual['value'])
    def test_unknown_missing_coverage_and_same_time_do_not_make_zero(self):
        for status in ('unknown','censored'):
            value=self.input();value['tasks'][2]['status']=status
            self.assertIsNone(T.continuation_task_target(value)['value'])
        value=self.input();value['tasks'].pop();self.assertIsNone(T.continuation_task_target(value)['value'])
        value=self.input();value['coverageStatus']='unknown';self.assertIsNone(T.continuation_task_target(value)['value'])
        value=self.input();value['tasks'][1]['releasedAtMs']=1000
        self.assertRaisesRegex(ValueError,'NOT_AFTER_CAPTURE',T.continuation_task_target,value)
        value=self.input();value['tasks'][2]=copy.deepcopy(value['tasks'][1])
        self.assertRaisesRegex(ValueError,'DUPLICATE_GOAL',T.continuation_task_target,value)
        value=self.input();value['tasks'][2].update(status='unknown',terminalRef=None,terminalAtMs=None)
        self.assertIsNone(T.continuation_task_target(value)['value'])
    def test_third_head_gradient_is_actual_and_null_goal_does_not_mask_it(self):
        torch.manual_seed(51);model=V.PhysiologyActionValueNetwork(config(),continuation_profile=V.CONTINUATION_PROFILE).double()
        point={'atMs':1000,'eventCut':1,'context':context(None)}
        def value():return model.forward_records(0,[event('P16',1000)],[point])[0]['values'][0,2]
        output=value();output.backward()
        self.assertGreater(float(model.backbone.groups['P16'].weight.grad.abs().sum()),0)
        weight=model.value.out.weight;analytic=float(weight.grad[2,0]);saved=float(weight[2,0].detach());eps=1e-5
        with torch.no_grad():
            weight[2,0]=saved+eps;plus=float(value());weight[2,0]=saved-eps;minus=float(value());weight[2,0]=saved
        self.assertAlmostEqual(analytic,(plus-minus)/(2*eps),places=9)
        self.assertEqual(float(model.forward_records(0,[event('P16',1000)],[point])[0]['values'][0,0].detach()),0)
    def test_legacy_dual_artifacts_and_values_exact_against_frozen_a482(self):
        git=shutil.which('git')
        if git is None:self.skipTest('git unavailable')
        old_source=subprocess.check_output([git,'show','a48265e:research/physiology-action-value-v2/model.py'],cwd=HERE.parent.parent,text=True,encoding='utf8')
        import types
        old=types.ModuleType('_continuation_legacy_value');old.__file__=str(HERE/'model.py');sys.modules[old.__name__]=old
        exec(compile(old_source,old.__file__,'exec'),old.__dict__)
        out=Path(tempfile.mkdtemp(prefix='continuation-legacy-dual-'));print('RETAINED_SYNTHETIC_LEGACY',out)
        for candidate in ('act-kind-v1','act-kind-collapsed-v1'):
            torch.manual_seed(53);before=old.PhysiologyActionValueNetwork(config(),candidate_profile=candidate).eval()
            torch.manual_seed(53);after=V.PhysiologyActionValueNetwork(config(),candidate_profile=candidate).eval()
            self.assertEqual(old.A.parameter_pin(before),V.A.parameter_pin(after))
            binding={'format':'affect-live-n2','physiologyProfile':'P16-v1','manifestSha256':'a'*64,'weightsSha256':'b'*64}
            a=out/(candidate+'-old');b=out/(candidate+'-new')
            old.export_value(a,before.value,binding,['ACT'],['ACT','REST']);V.export_value(b,after.value,binding,['ACT'],['ACT','REST'])
            for name in ('manifest.json','weights.f32'):self.assertEqual((a/name).read_bytes(),(b/name).read_bytes())
            manifest=json.loads((a/'manifest.json').read_text());hidden={'atMs':1000,'weightsSha256':'b'*64,'topHidden':[.1,-.2,.3,-.4]}
            for goal in (None,GOAL):self.assertEqual(old.read_values(before.value,manifest,hidden,context(goal)),V.read_values(after.value,manifest,hidden,context(goal)))
    def test_closed_profile_and_cold_bytes(self):
        out=Path(tempfile.mkdtemp(prefix='continuation-cold-'));torch.manual_seed(59)
        head=V.DualValueHead(4,3,continuation_profile=V.CONTINUATION_PROFILE)
        binding={'format':'affect-live-n2','physiologyProfile':'P16-v1','manifestSha256':'a'*64,'weightsSha256':'b'*64}
        v=V.export_value(out/'value',head,binding,['ACT'],['ACT'],['ACT'])
        manifest=json.loads((out/'value/manifest.json').read_text());data=(out/'value/weights.f32').read_bytes()
        cold=V.load_value(manifest,data,v['weightsSha256']);self.assertEqual(V.native_bytes(cold),data)
        for profile in (None,'invalid'):
            with self.assertRaises(ValueError):V.validate_manifest({**manifest,'continuationTaskProfile':profile})
        with self.assertRaises(ValueError):V.validate_manifest({**manifest,'supportedContinuationOptions':[]})

if __name__=='__main__':
    torch.set_num_threads(1)
    unittest.main()
