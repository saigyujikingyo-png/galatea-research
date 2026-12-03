"""CPU-only mechanics: no optimizer, heldout enumeration, device or native collection."""
import copy
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
import torch
HERE=Path(__file__).resolve().parent
def module(name,path):
    spec=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(spec);sys.modules[name]=m;spec.loader.exec_module(m);return m
R=module('_phys_study_train_test',HERE/'train.py')
S=module('_phys_study_score_test',HERE/'score.py')
P,V,M,N=R.P,R.V,R.M,R.N
VERSIONS={'native19':'core-native19/1','B12':'disabled-B12','D6':'disabled-D6','E64':'disabled-E64','T15':'core-task-feedback/1','P16':'core-physiology/1'}
MANIFEST={'sourceVersions':VERSIONS}
GOAL={'id':'synthetic-current-goal','revision':1,'values':[1,1,0,0]}
CANDIDATES=[{'option':'SPEAK','act':None},{'option':'ACT','act':'ENTER_SLEEP'},{'option':'REST','act':None},{'option':'SILENT','act':None}]
def event(at,seq,pressure=.7):
    return {'recordRef':'p-'+str(seq),'arrivalMs':at,'externalStimulus':False,'groups':{'P16':{'sourceVersion':'core-physiology/1',
        'values':[pressure,.8,.5,.5,0,0,1800,0,0,0,100,0,1,0,0,0],'mask':[True]*5+[False]+[True]*5+[False]+[True]*4,
        'ageMs':0,'measurement':{'sourceEpoch':'synthetic-owner','sampleSeq':seq}}}}
def row():
    events=[event(i*10000,i) for i in range(1,4)]
    scene={'startMs':0,'anchorMs':30000,'events':events,'anchor':{'eventCut':3,'context':{'goal':GOAL,'candidates':CANDIDATES},'selected':CANDIDATES[0]}}
    return {'scene':scene,'derived':{'task':.5,'physiology':-.2,'continuation':.3}}

class AblationTests(unittest.TestCase):
    def test_explicit_math_configuration_cpu_only(self):
        self.assertEqual(R.configure_math(),R.MATH)
        self.assertFalse(torch.backends.cuda.matmul.allow_tf32)
        self.assertFalse(torch.backends.cudnn.allow_tf32)
        self.assertEqual(torch.get_float32_matmul_precision(),'highest')
    def test_same_all_parameters_and_expected_count(self):
        rows=R.initializations(MANIFEST,5209)
        self.assertEqual({r['parameterCount'] for r in rows},{23692})
        self.assertEqual(len({r['parameterSha256'] for r in rows}),1)
    def test_zero_only_values_not_masks_age_or_identity(self):
        c=R.model_config(MANIFEST,'zero-typed');torch.manual_seed(11);model=M.LiveN2(c).double()
        a=event(1000,1,.1);b=event(1000,1,.9)
        def read(e):return model.read(model.start(0),1000,[{k:v for k,v in e.items() if k!='recordRef'}])[0]
        sa,sb=read(a),read(b);torch.testing.assert_close(sa.hidden[0],sb.hidden[0],rtol=0,atol=0)
        masked=copy.deepcopy(a);masked['groups']['P16']['mask'][0]=False
        self.assertFalse(torch.equal(sa.hidden[0],read(masked).hidden[0]))
        aged=copy.deepcopy(a);aged['groups']['P16']['ageMs']=1234
        self.assertFalse(torch.equal(sa.hidden[0],read(aged).hidden[0]))
        with self.assertRaisesRegex(ValueError,'CONFLICT'):
            model.read(sa,2000,[{k:v for k,v in b.items() if k!='recordRef'}|{'arrivalMs':2000}])
        bad=copy.deepcopy(a);bad['groups']['P16']['values'][0]=2
        with self.assertRaises(ValueError):read(bad)
        for change in ({'physiologyValueAblation':None},{'physiologyValueAblation':'anything'}):
            with self.assertRaises(ValueError):M.LiveN2({**c,**change})
    def test_batch_equals_original_records_and_value_gradient_ablation(self):
        for arm in P.ARMS:
            torch.manual_seed(19);model=V.PhysiologyActionValueNetwork(R.model_config(MANIFEST,arm),candidate_profile=R.FACTORS[arm]['candidateProfile'],continuation_profile=V.CONTINUATION_PROFILE).double()
            source=row();compiled=R.compile_anchor(source)
            loss,pred,_,_,hidden=R.batch_forward(model,[compiled,compiled],'cpu')
            scene=source['scene'];events=[{k:v for k,v in e.items() if k!='recordRef'} for e in scene['events']]
            expected=model.forward_records(0,events,[{'atMs':30000,'eventCut':3,'context':scene['anchor']['context']}])[0]
            torch.testing.assert_close(hidden[0],expected['hidden'][-1][0],rtol=0,atol=1e-14)
            torch.testing.assert_close(pred[0],expected['values'][0],rtol=0,atol=1e-14)
            loss.backward();g=model.backbone.groups['P16'].weight.grad
            self.assertIsNotNone(g);self.assertTrue(bool(torch.isfinite(g).all()))
            if arm.startswith('zero-'):self.assertTrue(bool((g[:,:16]==0).all()))
            else:self.assertGreater(float(g[:,:16].abs().sum()),0)
            self.assertGreater(float(g[:,16:].abs().sum()),0)
    def test_unknown_continuation_is_masked_without_a_zero_label_gradient(self):
        torch.manual_seed(67);model=V.PhysiologyActionValueNetwork(R.model_config(MANIFEST,'full-typed'),continuation_profile=V.CONTINUATION_PROFILE).double()
        source=row();source['derived']['continuation']=None
        loss,pred,target,mask,_=R.batch_forward(model,[R.compile_anchor(source)],'cpu')
        self.assertEqual(mask.tolist(),[[True,True,False]])
        torch.testing.assert_close(loss,(pred[0,:2]-target[0,:2]).square().mean(),rtol=0,atol=0)
        loss.backward();self.assertTrue(bool((model.value.out.weight.grad[2]==0).all()))
        self.assertEqual(float(model.value.out.bias.grad[2]),0.)
        self.assertGreater(float(model.value.out.weight.grad[:2].abs().sum()),0.)
    def test_exact_cut_excludes_same_time_postchoice_event(self):
        source=row();future=event(30000,4,.1);source['scene']['events'].append(future)
        compiled=R.compile_anchor(source);self.assertEqual(len(compiled['steps'][0]['events']),3)
        source['scene']['anchor']['eventCut']=4
        self.assertEqual(len(R.compile_anchor(source)['steps'][0]['events']),4)
    def test_schedule_fixed_budget_and_paired_exposure(self):
        for seed in P.SEEDS:
            schedule=R.schedule(512,seed);self.assertEqual(len(schedule),128)
            flat=[i for b in schedule for i in b];self.assertEqual(len(flat),2048)
            self.assertTrue(all(flat.count(i)==4 for i in range(512)))
        self.assertNotEqual(R.schedule(512,5209),R.schedule(512,6211))
    def test_legacy_default_exact_weights_and_read(self):
        root=P.ROOT;git=shutil.which('git')
        if git is None:self.skipTest('git unavailable for exact frozen baseline')
        original=subprocess.check_output([git,'show','8693a2b:research/affect-live-n2/model.py'],cwd=root,text=True,encoding='utf8')
        import types
        old=types.ModuleType('_phys_study_original_n2');old.__file__=str(root/'research/affect-live-n2/model.py');sys.modules[old.__name__]=old
        exec(compile(original,old.__file__,'exec'),old.__dict__)
        c=R.model_config(MANIFEST,'full-typed');torch.manual_seed(29);a=old.LiveN2(c).double();torch.manual_seed(29);b=M.LiveN2(c).double()
        self.assertEqual(old.native_bytes(a),M.native_bytes(b))
        e={k:v for k,v in event(1000,1).items() if k!='recordRef'}
        sa,oa,_=a.read(a.start(0),1000,[e]);sb,ob,_=b.read(b.start(0),1000,[e])
        torch.testing.assert_close(sa.hidden[0],sb.hidden[0],rtol=0,atol=0)
        for key in ('probabilities','excessRaw','excess','modulation'):torch.testing.assert_close(oa[key],ob[key],rtol=0,atol=0)
    def test_real_ts_torch_export_parity_zero_and_full(self):
        node=os.environ.get('NODE_EXECUTABLE') or shutil.which('node')
        if node is None:self.skipTest('Node unavailable')
        output=Path(tempfile.mkdtemp(prefix='physiology-study-parity-'));print('RETAINED_SYNTHETIC_PARITY',output)
        root=P.ROOT
        for arm in ('full-typed','zero-typed'):
            directory=output/arm;directory.mkdir();torch.manual_seed(31)
            model=V.PhysiologyActionValueNetwork(R.model_config(MANIFEST,arm),continuation_profile=V.CONTINUATION_PROFILE).eval()
            b=M.export_native(directory/'backbone',model.backbone)
            binding={'format':b['format'],'physiologyProfile':'P16-v1','manifestSha256':b['manifestSha256'],'weightsSha256':b['weightsSha256']}
            v=V.export_value(directory/'value',model.value,binding,list(P.SUPPORTED),list(P.SUPPORTED),list(P.SUPPORTED))
            bm=P.strict_json(directory/'backbone/manifest.json');vm=P.strict_json(directory/'value/manifest.json')
            calls=[{'atMs':1000,'events':[{k:v for k,v in event(1000,1,.9).items() if k!='recordRef'}],'context':{'goal':GOAL,'candidates':CANDIDATES}},
                   {'atMs':2000,'events':[],'context':{'goal':None,'candidates':CANDIDATES}}]
            def pin(name,p):return {'manifestPath':str(directory/name/'manifest.json'),'weightsPath':str(directory/name/'weights.f32'),
                'manifestSha256':p['manifestSha256'],'weightsSha256':p['weightsSha256']}
            sources=['src/affect-live-network-n2.ts','src/affect-n2-unit-scaling.ts','src/cognitive-action-value-v2.ts',
                'src/cognitive-action-value.ts','src/cognitive-decision-codec.ts','src/affect-live-state.ts','research/physiology-action-value-v2/parity.ts']
            request={'format':'physiology-action-value-v2-parity-request-v1','nodeVersion':subprocess.check_output([node,'--version'],text=True).strip(),
                'sourceSha256':{p:P.sha256(root/p) for p in sources},'backbone':pin('backbone',b),'value':pin('value',v),'startMs':0,'calls':calls}
            P.write_json(directory/'request.json',request)
            child=subprocess.run([node,str(HERE.parent/'parity.ts'),'--request',str(directory/'request.json'),'--request-sha256',P.sha256(directory/'request.json'),
                '--output',str(directory/'ts.json')],capture_output=True,text=True,timeout=30)
            (directory/'stdout.log').write_text(child.stdout);(directory/'stderr.log').write_text(child.stderr)
            self.assertEqual(child.returncode,0,child.stderr);actual=P.strict_json(directory/'ts.json');errors={}
            for dtype in (torch.float64,torch.float32):
                backbone=M.load_native(bm,(directory/'backbone/weights.f32').read_bytes(),b['weightsSha256'],dtype)
                head=V.load_value(vm,(directory/'value/weights.f32').read_bytes(),v['weightsSha256'],dtype);state=backbone.start(0);maximum=0
                for call,native in zip(calls,actual['rows'],strict=True):
                    state,read,_=backbone.read(state,call['atMs'],call['events'])
                    hidden={'atMs':call['atMs'],'weightsSha256':b['weightsSha256'],'topHidden':state.hidden[-1][0].tolist()}
                    values=V.read_values(head,vm,hidden,call['context'])
                    x=[*hidden['topHidden'],*read['probabilities'][0].tolist()];y=[*native['hidden'][-1],*native['probabilities']]
                    for key in ('task','physiology','continuation','combined'):
                        if values[key] is None:self.assertIsNone(native['value'][key]);continue
                        x.extend(values[key][o] for o in V.A.OPTIONS);y.extend(native['value'][key][o] for o in V.A.OPTIONS)
                    maximum=max(maximum,max(abs(a-b) for a,b in zip(x,y,strict=True)))
                self.assertLess(maximum,2e-12 if dtype==torch.float64 else 2e-6);errors[str(dtype)]=maximum
            P.write_json(directory/'parity.json',{'status':'PASS','optimizerUpdates':0,'maxAbsoluteError':errors})

class GateTests(unittest.TestCase):
    def values(self):
        return {'full-typed':{'net':.6,'success':.8,'urgent':1,'highFRecovery':.7,'cost':.2},
                'zero-typed':{'net':.56,'success':.8,'urgent':1,'highFRecovery':.6,'cost':.24},
                'full-collapsed':{'net':.55,'success':.8,'urgent':1,'highFRecovery':.6,'cost':.25},
                'zero-collapsed':{'net':.5,'success':.8,'urgent':1,'highFRecovery':.6,'cost':.3}}
    def test_gates_require_task_and_recovery_not_sleep_count(self):
        v=self.values();self.assertEqual(S.gates(v)['status'],'PASS')
        v['full-typed']['urgent']=.97;self.assertEqual(S.gates(v)['status'],'FAIL')
        v=self.values();v['full-typed']['highFRecovery']=.61;self.assertFalse(S.gates(v)['checks']['usefulRecovery'])
        v=self.values();v['zero-typed']['net']=.6;self.assertFalse(S.gates(v)['checks']['factorContribution'])
    def test_unknown_continuation_evidence_cannot_pass_own_episode_scoring(self):
        row={'scene':{'sceneId':'synthetic','familyId':'synthetic-family','spec':{'mode':'own','urgent':False,'fatigue':.8},'anchor':{'execution':'confirmed'}},
             'derived':{'physiology':-.2,'continuation':None,'goalTerminals':[{'status':'not-achieved','task':{'kind':'recovery'}} for _ in range(3)]}}
        self.assertRaisesRegex(ValueError,'UNKNOWN_EPISODE',S.episode_metrics,row)
        row['derived']['continuation']=0.;self.assertEqual(S.episode_metrics(row)['success'],0.)
    def test_no_zero_denominator_or_pooled_seed_rescue(self):
        v=self.values();v['zero-collapsed']['cost']=0;self.assertIsNone(S.gates(v)['costRatio']);self.assertEqual(S.gates(v)['status'],'FAIL')
    def test_path_and_source_representation_exact_limits(self):
        directory=Path(tempfile.mkdtemp(prefix='physiology-study-source-'));p=directory/'source.ts';p.write_bytes(b'a\r\nb\r\n')
        import hashlib
        pin=hashlib.sha256(b'a\nb\n').hexdigest();self.assertEqual(P.representation(p,pin)['representation'],'same-text-LF-CRLF')
        p.write_bytes(b'changed\r\n');self.assertRaises(ValueError,P.representation,p,pin)
        self.assertRaises(ValueError,P.safe,directory,'../outside.json')

class QualificationTests(unittest.TestCase):
    def fixture(self):
        sid='phys-q0-k0-slo-flo-free-SILENT';family='phys-q0-k0';anchor=600000;end=3000000
        spec={'schemaVersion':'physiology-recovery-v1','sceneId':sid,'familyId':family,'split':'train','mode':'balanced',
              'workload':19,'circadianPhase':0,'pressure':.2,'fatigue':.2,'urgent':False,'actRotation':0,'firstAction':'SILENT'}
        candidates=copy.deepcopy(CANDIDATES);candidates[1]['act']='READ_MAIL'
        events=[event(i*10000,i,.2) for i in range(0,301)]
        a={'atMs':anchor,'eventCut':61,'context':{'goal':None,'candidates':candidates},'selected':candidates[-1],
           'execution':'confirmed','requestId':'request-0','actionRef':None,'traceRef':'call-0'}
        terminals=[]
        for index,minute in enumerate((22,28,34)):
            task={'id':sid+'-task-'+str(index),'revision':1,'kind':'recovery','code':'code-'+str(index),
                'releasedAtMs':anchor+minute*60000,'deadlineMs':anchor+minute*60000+60000,'workload':39,
                'goal':{'id':sid+'-task-'+str(index),'revision':1,'values':[1,1,0,0]}}
            terminals.append({'kind':'task_terminal','task':task,'atMs':task['deadlineMs'],'status':'not-achieved','cause':None})
        points=[];decisions=[];calls=[]
        for i in range(20):
            at=anchor+i*120000;terminal=next((t for t in terminals if t['task']['releasedAtMs']==at),None)
            goal=terminal['task']['goal'] if terminal else None
            points.append({'asOfMs':at})
            interval={'status':'known','throughMs':terminal['atMs'] if terminal else min(end,at+120000),'coverageRef':'coverage-'+str(i),
                'terminal':terminal is not None,'terminalRef':'terminal-'+str(i) if terminal else None,
                'rewards':[{'ref':'reward-'+str(i),'atMs':terminal['atMs'],'completionOutcome':0,'effort':0,'interruption':0}] if terminal else []}
            decisions.append({'pointIndex':i,'goal':goal,'option':'SILENT','execution':'confirmed','rewardInterval':interval})
            calls.append({'recordRef':'call-'+str(i),'requestId':'request-'+str(i),'atMs':at,'eventCut':int(at/10000)+1,
                          'goal':goal,'candidates':candidates,'result':{'option':'SILENT'}})
        rows=[];segments=[]
        for i in range(240):
            start=anchor+i*10000;ref='phys-'+str(i)
            rows.append({'recordRef':ref,'fromMs':start,'toMs':start+10000,'status':'known',
                'pressureCostBeforeSeconds':i*2,'pressureCostAfterSeconds':(i+1)*2,'activityDuty':0,
                'ownerEpoch':'synthetic-owner','clockDomain':'CORE_MONOTONIC_MS','configDigest':'a'*64})
            segments.append({'recordRef':ref,'fromMs':start,'toMs':start+10000,'status':'known',
                             'awakePressureIntegralMs':2000,'activityDutyIntegralMs':0})
        scene={'schemaVersion':P.SCENE_SCHEMA,'sceneId':sid,'familyId':family,'spec':spec,'startMs':0,'anchorMs':anchor,'endMs':end,
            'events':events,'anchor':a,'taskTrajectory':{'points':points,'decisions':decisions},
            'physiology':{'asOfMs':anchor,'throughMs':end,'termination':'horizon','segments':segments},'evidence':{}}
        native={'schemaVersion':'physiology-study-native-v1','source':'CONTROLLED_SYNTHETIC_NATIVE_MODULES','anchor':copy.deepcopy(a),
                'events':copy.deepcopy(events),'calls':calls}
        native['ownerSnapshots']=[{'recordRef':e['recordRef'],'snapshot':{'physiology':{'atMs':e['arrivalMs'],'v2':{'awakePressureCostSeconds':max(0,e['arrivalMs']-anchor)/5000,'p16':{
            'sourceVersion':'core-physiology/1','ownerEpoch':g['measurement']['sourceEpoch'],'sampleSeq':g['measurement']['sampleSeq'],
            'clockDomain':'CORE_MONOTONIC_MS','configDigest':'a'*64,'atMs':e['arrivalMs'],'values':list(g['values']),'known':list(g['mask'])}}}}}
            for e in events for g in [e['groups']['P16']]]
        native['taskFeedback']=[];native['completed']=True;native['closeErrors']=[]
        native['activityIntervals']=[{'fromMs':0,'toMs':end,'activityDuty':0}]
        world={'schemaVersion':'physiology-recovery-v1','spec':copy.deepcopy(spec),'completed':True,'anchorMs':anchor,'atMs':end,'events':[]}
        for terminal in terminals:
            release={'kind':'goal_set','task':copy.deepcopy(terminal['task']),'atMs':terminal['task']['releasedAtMs']}
            for item in (release,terminal):
                world['events'].append(item);kind='goal_set' if item['kind']=='goal_set' else 'task_result'
                fact={'schema':'task-feedback-v1','kind':kind,'goal':copy.deepcopy(item['task']['goal'])}
                if kind=='task_result':fact['status']=item['status']
                native['taskFeedback'].append({'recordRef':'task-'+str(len(native['taskFeedback'])),'world':copy.deepcopy(item),
                    'result':{'outcome':'ADMITTED','networkInput':'ELIGIBLE','record':{'arrivalMs':item['atMs'],'feedback':fact}},'projection':None})
        prefix=[{**rows[0],'recordRef':'prefix-'+str(i),'fromMs':i*10000,'toMs':(i+1)*10000,
                'pressureCostBeforeSeconds':0,'pressureCostAfterSeconds':0} for i in range(60)]
        return scene,{'sceneId':sid,'familyId':family,'split':'train'},MANIFEST,native,world,{'intervals':prefix+rows}
    def test_exact_coverage_native_cut_and_omitted_terminal_reward_reject(self):
        fixture=self.fixture();derived=P.validate_scene(*fixture)
        self.assertIsNone(derived['task']);self.assertLess(derived['physiology'],0)
        self.assertEqual(derived['physiologyEvidence']['coverageMs'],2400000)
        self.assertEqual(derived['continuation'],0);self.assertEqual(derived['continuationEvidence']['includedTasks'],3)
        bad=copy.deepcopy(fixture);bad[0]['taskTrajectory']['decisions'][11]['rewardInterval']['rewards']=[]
        self.assertRaisesRegex(ValueError,'TASK_REWARD_MISSING',P.validate_scene,*bad)
        bad=copy.deepcopy(fixture);bad[3]['ownerSnapshots'][0]['snapshot']['physiology']['v2']['p16']['values'][0]=.3
        self.assertRaisesRegex(ValueError,'OWNER_P16_BINDING',P.validate_scene,*bad)
        bad=copy.deepcopy(fixture);bad[3]['calls'][0]['eventCut']-=1
        self.assertRaisesRegex(ValueError,'NATIVE_ANCHOR_CALL',P.validate_scene,*bad)
        bad=copy.deepcopy(fixture);bad[5]['intervals'][77]['pressureCostBeforeSeconds']+=.1
        self.assertRaisesRegex(ValueError,'PHYSIOLOGY_COST_SOURCE|PHYSIOLOGY_CUMULATIVE_GAP',P.validate_scene,*bad)
    def test_unknown_not_zero_and_changed_owner_not_continuous(self):
        fixture=self.fixture();s=fixture[0]['physiology']['segments'][17];w=fixture[5]['intervals'][77]
        s.update(status='unknown',awakePressureIntegralMs=None,activityDutyIntegralMs=None);w['status']='unknown'
        self.assertIsNone(P.validate_scene(*fixture)['physiology'])
        bad=self.fixture();bad[5]['intervals'][78]['ownerEpoch']='new-owner'
        self.assertRaisesRegex(ValueError,'PHYSIOLOGY_OWNER_CHANGED|PHYSIOLOGY_COST_SOURCE',P.validate_scene,*bad)
        bad=self.fixture();bad[0]['spec']['workload']=20;bad[4]['spec']['workload']=20
        self.assertRaisesRegex(ValueError,'FAMILY_PARAMETERS',P.validate_scene,*bad)
    def test_missing_or_conflicting_future_native_record_is_not_a_zero_label(self):
        fixture=self.fixture();fixture[3]['taskFeedback'].pop(3)
        derived=P.validate_scene(*fixture);self.assertIsNone(derived['continuation'])
        fixture=self.fixture();fixture[3]['taskFeedback'][3]['result']['record']['feedback']['status']='achieved'
        self.assertRaisesRegex(ValueError,'CONTINUATION_NATIVE_STATUS',P.validate_scene,*fixture)
        fixture=self.fixture();fixture[3]['completed']=False
        self.assertIsNone(P.validate_scene(*fixture)['continuation'])
        fixture=self.fixture();fixture[4]['events'].pop(0)
        self.assertIsNone(P.validate_scene(*fixture)['continuation'])
    def test_continuation_components_are_masked_and_combined_in_original_trace(self):
        from unittest.mock import patch
        directory=Path(tempfile.mkdtemp(prefix='continuation-native-trace-'))
        goal=None;at=600000;parts={name:dict.fromkeys(V.A.OPTIONS,0.) for name in ('physiology','continuation','combined')}
        parts['physiology']['ACT']=.4;parts['continuation']['ACT']=.8;parts['combined']['ACT']=1.
        raw={'schemaVersion':'physiology-study-native-v1','source':'CONTROLLED_SYNTHETIC_NATIVE_MODULES','calls':[{
            'recordRef':'call-0','requestId':'request','atMs':at,'goal':goal,'candidates':[{'option':'ACT','act':'ENTER_SLEEP'}],
            'result':{'option':'ACT','observation':{'diagnostic':{'status':'AVAILABLE','decision':{
              'actionValueV2':{'source':'learned-candidate-value','weightsSha256':'a'*64,'values':{'task':None,**parts},
                              'asOfMs':at,'goal':goal,'candidates':[{'option':'ACT','act':'ENTER_SLEEP'}]},
              'affect':{'weightsSha256':'b'*64,'usePredictedModulation':False},'seed':1,'mask':{'ACT':True},
              'modulation':dict.fromkeys(('explorationTemperature','proactiveThreshold','restBias','verbosity','riskAversion'),.5)}}}}}],
             'posts':[{'synthetic':True}]}
        path=directory/'native.json';P.write_json(path,raw)
        scene={'anchor':{'traceRef':'call-0'},'evidence':{'native':{'path':'native.json','sha256':P.sha256(path)}}}
        bundle={'value':{'weightsSha256':'a'*64},'backbone':{'weightsSha256':'b'*64}}
        with patch.object(S,'owner_report',return_value={}):
            got=S.native_consumer(scene,directory/'scene.json',bundle)
            self.assertEqual(got['clipping']['clipped'],1);self.assertEqual(got['decisions'][0]['continuation']['ACT'],.8)
            raw['calls'][0]['result']['observation']['diagnostic']['decision']['actionValueV2']['values']['combined']['ACT']=.5
            path=directory/'native-invalid.json';P.write_json(path,raw);scene['evidence']['native']={'path':path.name,'sha256':P.sha256(path)}
            self.assertRaisesRegex(ValueError,'NATIVE_COMPONENT_COMBINATION',S.native_consumer,scene,directory/'scene.json',bundle)
    def test_joint_cold_export_no_optimizer_and_five_bytes(self):
        from unittest.mock import patch
        output=Path(tempfile.mkdtemp(prefix='physiology-study-cold-'))
        torch.manual_seed(31);model=V.PhysiologyActionValueNetwork(R.model_config(MANIFEST,'zero-collapsed'),candidate_profile='act-kind-collapsed-v1',continuation_profile=V.CONTINUATION_PROFILE)
        checkpoint=output/'synthetic-checkpoint.pt'
        torch.save({'format':'physiology-recovery-checkpoint-v1','config':model.backbone.config,'candidateProfile':model.value.candidate_profile,
            'continuationTaskProfile':V.CONTINUATION_PROFILE,'arm':'zero-collapsed','seed':5209,'updates':128,'stateDict':model.state_dict(),'parameterSha256':P.A.parameter_pin(model),
            'sourceSha256':{'synthetic-only':'a'*64},'manifestSha256':'b'*64},checkpoint)
        with patch('torch.optim.Adam',side_effect=AssertionError('NO_OPTIMIZER_ALLOWED')):
            first=R.export_checkpoint(checkpoint,output/'first');second=R.export_checkpoint(checkpoint,output/'cold')
        files=('bundle.json','backbone/manifest.json','backbone/weights.f32','value/manifest.json','value/weights.f32')
        self.assertEqual(first,second)
        for relative in files:self.assertEqual((output/'first'/relative).read_bytes(),(output/'cold'/relative).read_bytes())
        P.write_json(output/'fixture-receipt.json',{'syntheticCheckpointNotTraining':True,'actualOptimizerUpdates':0,'fiveFilesExact':True})
    def test_paired_bootstrap_and_ties_are_diagnostic_only(self):
        from unittest.mock import patch
        values={}
        for arm,offset in (('full-typed',.1),('zero-typed',.05),('full-collapsed',.04),('zero-collapsed',0)):
            values[arm]={'byFamily':[{'familyId':'synthetic-family-'+str(i),'net':offset,'success':.5+offset,
                  'cost':.3-offset,'urgent':.6+offset,'highFRecovery':.4+offset} for i in range(8)]}
        with patch.object(S,'BOOTSTRAP_REPLICATES',64):a=S.paired_uncertainty(values);b=S.paired_uncertainty(values)
        self.assertEqual(a,b);self.assertFalse(a['gateUsed']);self.assertEqual(a['comparisons']['zero-collapsed']['families'],8)
        rank=S.ranks(dict.fromkeys(P.SUPPORTED,.5),{'SPEAK':1,'ACT':.1,'REST':0,'SILENT':0})
        self.assertEqual(rank['strictObservedPairs'],5);self.assertEqual(rank['signMatches'],1)
        self.assertEqual(rank['firstArgmaxRegret'],0)


if __name__=='__main__':
    torch.set_num_threads(1);unittest.main()
