"""CPU-only fixtures: invented counters, untrained weights, zero optimizer updates.
The real eight-fit artifacts and all study families are left to Root acceptance.
"""
from __future__ import annotations
import copy
import importlib.util
import math
import os
from pathlib import Path
import shutil
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import torch

HERE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('_task_posttrain_test',HERE/'posttrain.py')
P=importlib.util.module_from_spec(spec);sys.modules[spec.name]=P;spec.loader.exec_module(P)
R,A,M=P.R,P.A,P.M
torch.set_num_threads(1)
PIN='a'*64
VERSIONS={'native19':'core-native19/1','B12':'synthetic-B12','D6':'synthetic-D6','E64':'disabled','T15':'core-task-feedback/1'}
MANIFEST={'sourceVersions':VERSIONS,'e64Binding':None,'protocolSha256':R.COLLECTION_PROTOCOL_SHA256}
GOAL={'id':'synthetic-goal','revision':0,'values':[1,1,.5,.5]}


def directory():
    result=Path(tempfile.mkdtemp(prefix='task-posttrain-'))
    print('RETAINED_SYNTHETIC_ROOT:',result)
    return result


def metadata():
    source=R.source_pins();runtime={'python':'3.12.14','torch':'synthetic-edge-runtime'}
    config={'schemaVersion':'affect-task-feedback-training-v1','purpose':'synthetic-closed-loop',
        'arms':list(R.ARMS),'seeds':list(R.SEEDS),'training':R.PLAN,'factors':R.FACTORS,'sourceSha256':source,'runtime':runtime}
    fits=[];cold=[]
    for seed in R.SEEDS:
        for arm in R.ARMS:
            counts=R.T.counters();counts.update(updates=128,optimizerAttempts=128)
            row={'arm':arm,'seed':seed,'state':'COMPLETE','valueArm':'MC','selection':'fixed-terminal',
                'counters':counts,'epochs':[{'epoch':i+1,'updates':u,'batches':6 if i<21 else 2}
                    for i,u in enumerate([*range(6,127,6),128])],
                'parameterCount':21197,'measurementProfile':M.MEASUREMENT_PROFILE,'inputUnits':M.INPUT_UNITS,
                'taskFeedbackProfile':M.TASK_FEEDBACK_PROFILE,'factors':R.FACTORS[arm],
                **{k:PIN for k in ('checkpointSha256','selectedParameterSha256','initialSharedExceptZSha256',
                                  'initialValueParameterSha256','shuffleOrderSha256')},
                'initialParameterSha256':('b' if 'chrono' in arm else 'c')*64,'native':{'bundleSha256':PIN}}
            fits.append(row);cold.append({'arm':arm,'seed':seed,'byteExact':True,'files':list(P.NATIVE_FILES),
                'bundleSha256':PIN,'checkpointSha256':PIN,'selectedParameterSha256':PIN})
    result={'status':'COMPLETE','actualUpdatesThisRun':1024,'plannedFits':8,'plannedUpdates':1024,
        'testOpened':False,'fits':fits,'sourceSha256':source,'runtime':runtime}
    return result,{'status':'PASS','optimizerUpdates':0,'fits':cold,'sourceSha256':source},config


def labels():return {name:{'status':'known','y':int(i%2),'targetRef':'synthetic-'+name} for i,name in enumerate(M.HEADS)}


def event(ref,at,name,values,mask=None,seq=1,age=0):
    group={'sourceVersion':VERSIONS[name],'values':values,'mask':mask or [True]*len(values),'ageMs':age}
    if name in ('B12','D6'):group['measurement']={'sourceEpoch':'synthetic-epoch','sampleSeq':seq}
    return {'recordRef':ref,'arrivalMs':at,'externalStimulus':name=='native19','groups':{name:group}}


def scene():
    events=[event('goal',0,'T15',[0,1,0,1]+[0]*7+GOAL['values'],[True,True,False,True]+[False]*7+[True]*4),
        event('b',1000,'B12',[12]+[0]*11,[True]+[False]*11),
        event('heard',1000,'native19',[1]+[0]*18),event('d',1000,'D6',[.2]*6),
        event('b-repeat',2000,'B12',[12]+[0]*11,[True]+[False]*11,age=1000),
        event('result',4000,'T15',[1,0,1,1]+[0,0,1,0,0,0,0]+GOAL['values'])]
    points=[{'asOfMs':at,'eventCut':cut,'phase':phase,'labels':labels()} for at,cut,phase in
        ((0,1,'original'),(1000,2,'original'),(1000,4,'original'),(2000,5,'original'),
         (3000,5,'inserted_quiet'),(4000,6,'original'),(5000,6,'inserted_quiet'))]
    return {'sceneId':'synthetic-scene','familyId':'synthetic-family','task':'retention-result',
        'startMs':0,'endMs':6000,'events':events,'points':points,'decisions':[{'id':'choice','pointIndex':4,
        'goal':copy.deepcopy(GOAL),'option':'SPEAK','selectionRef':'selected','actionRef':'sent','execution':'confirmed',
        'rewardInterval':{'status':'known','throughMs':6000,'coverageRef':'synthetic-coverage','terminal':True,
            'terminalRef':'synthetic-end','rewards':[{'ref':'synthetic-reward','atMs':5500,
                'completionOutcome':1,'effort':1,'interruption':0}]}}]}


def export_fixture(root,arm='bounded-chrono',seed=1103):
    torch.manual_seed(seed);model=A.ActionValueNetwork(R.model_config(MANIFEST,arm),'MC')
    root.mkdir();checkpoint=root/'terminal.pt'
    # Counter 128 is an invented binding fixture, not an optimizer execution claim.
    A.save_checkpoint(checkpoint,model,seed,128)
    exported=A.export_checkpoint(root/'native',checkpoint,A.sha256(checkpoint),A.parameter_pin(model))
    return model,exported


def bound_fixture(root):
    training=root/'training';cold_root=root/'cold';training.mkdir();cold_root.mkdir()
    result,cold,config=metadata();protocol=R.protocol_binding(R.COLLECTION_PROTOCOL_SHA256)
    for fit,cf in zip(result['fits'],cold['fits'],strict=True):
        folder=f"{fit['arm']}-seed{fit['seed']}";model,native=export_fixture(training/folder,fit['arm'],fit['seed'])
        fit.update(native=native,checkpointSha256=native['checkpointSha256'],selectedParameterSha256=native['selectedParameterSha256'],
            initialParameterSha256=A.parameter_pin(model),initialSharedExceptZSha256=R.shared_initial_pin(model),
            initialValueParameterSha256=A.parameter_pin(model.value))
        cf.update({k:native[k] for k in ('bundleSha256','checkpointSha256','selectedParameterSha256')})
        shutil.copytree(training/folder/'native',cold_root/folder)
    A.write_json(root/'manifest.json',MANIFEST);A.write_json(root/'config.json',config)
    qualified={'status':'READY','testOpened':False,'manifestSha256':A.sha256(root/'manifest.json'),
        'sourceSha256':result['sourceSha256'],'dataSha256':{},'qualificationRule':'synthetic-binding-only','protocolAmendment':protocol}
    A.write_json(root/'qualification.json',qualified)
    result.update(configSha256=A.sha256(root/'config.json'),manifestSha256=qualified['manifestSha256'],
        qualificationSha256=A.sha256(root/'qualification.json'),dataSha256={},qualificationRule=qualified['qualificationRule'],protocolAmendment=protocol)
    A.write_json(training/'result.json',result);cold['trainingSha256']=A.sha256(training/'result.json')
    A.write_json(cold_root/'result.json',cold)
    return SimpleNamespace(training=training/'result.json',training_sha=cold['trainingSha256'],cold=cold_root/'result.json',
        cold_sha=A.sha256(cold_root/'result.json'),config=root/'config.json',manifest=root/'manifest.json',qualification=root/'qualification.json')


class PosttrainMechanics(unittest.TestCase):
    def setUp(self):
        self.guards=[]
        for name in ('torch.optim.Adam.step','torch.Tensor.backward','torch.autograd.backward'):
            guard=patch(name,side_effect=AssertionError('NO_LOCAL_OPTIMIZER'));guard.start();self.guards.append(guard)
    def tearDown(self):
        for guard in reversed(self.guards):guard.stop()

    def test_exact_paired_factor_budget_and_cold_metadata(self):
        result,cold,config=metadata();self.assertEqual(len(P.validate_training(result,cold,config)),8)
        cases=[('FIT_BUDGET',lambda t,c,k:t['fits'][0]['counters'].update(updates=127)),
            ('EPOCH_BUDGET',lambda t,c,k:t['fits'][0]['epochs'][-1].update(batches=6)),
            ('FIT_PROFILE',lambda t,c,k:t['fits'][0].update(factors=R.FACTORS['chrono'])),
            ('PAIRED_FIT',lambda t,c,k:t['fits'][1].update(initialSharedExceptZSha256='d'*64)),
            ('COLD_CHECKPOINT',lambda t,c,k:c['fits'][0].update(checkpointSha256='d'*64)),
            ('COLD_FILES',lambda t,c,k:c['fits'][0].update(files=list(P.NATIVE_FILES)[:-1])),
            ('FIT_SET',lambda t,c,k:c['fits'].pop())]
        for code,change in cases:
            with self.subTest(code=code):
                t,c,k=copy.deepcopy((result,cold,config));change(t,c,k)
                with self.assertRaisesRegex(ValueError,code):P.validate_training(t,c,k)

    def test_real_checkpoint_native_cold_binding_and_runtime_separation(self):
        root=directory();args=bound_fixture(root)
        with patch.object(R,'validate_config',side_effect=AssertionError('NO_LOCAL_CUDA_RUNTIME_GATE')):
            _,_,records,evidence=P.bind(args)
        self.assertEqual(len(records),8);self.assertEqual(evidence['trainingRuntime']['torch'],'synthetic-edge-runtime')
        self.assertEqual(evidence['parityRuntime']['torch'],torch.__version__)
        self.assertEqual(evidence['optimizerUpdatesThisEntry'],0)
        first=next(iter(records.values()));p=Path(args.cold).parent/first['directory'].name/'value/weights.f32'
        original=p.read_bytes();(root/'original-cold-value.f32').write_bytes(original)
        p.write_bytes(bytes([original[0]^1])+original[1:])
        with self.assertRaisesRegex(ValueError,'COLD_BYTE_MISMATCH'):P.bind(args)

    def test_cold_receipt_cannot_bind_a_different_training_run(self):
        result,cold,config=metadata();root=directory()
        A.write_json(root/'config.json',config);result['configSha256']=A.sha256(root/'config.json')
        A.write_json(root/'training.json',result);cold['trainingSha256']='f'*64
        A.write_json(root/'cold.json',cold)
        args=SimpleNamespace(training=root/'training.json',training_sha=A.sha256(root/'training.json'),
            cold=root/'cold.json',cold_sha=A.sha256(root/'cold.json'),config=root/'config.json')
        with self.assertRaisesRegex(ValueError,'COLD_TRAINING_BINDING'):P.bind(args)

    def test_original_cell_gate_observer_and_hook_cleanup(self):
        torch.manual_seed(1);cell=torch.nn.GRUCell(3,2).double();x=torch.tensor([[.2,-.3,2]],dtype=torch.float64)
        h=torch.tensor([[.7,-.1]],dtype=torch.float64);out=cell(x,h)
        observed=P.gate_observation(cell,(x,h),out)
        self.assertLessEqual(observed['reconstructedOutputMaxError'],1e-15)
        with self.assertRaisesRegex(ValueError,'GRU_OBSERVER_MISMATCH'):P.gate_observation(cell,(x,h),out+.1)
        model=A.ActionValueNetwork(R.model_config(MANIFEST,'neither'),'MC').double();source=P.P.trace_input(scene())
        source['events'][0]['arrivalMs']=-1
        with self.assertRaises(ValueError):P.observed_replay(model.backbone,model.value,source)
        self.assertTrue(all(not cell._forward_hooks for cell in model.backbone.cells))

    def test_original_native_ts_parity_and_observed_forward_are_unchanged(self):
        node=os.environ.get('TASK_POSTTRAIN_NODE') or shutil.which('node')
        if not node:self.skipTest('Node unavailable: original TS parity NOT_RUN')
        root=directory();_,native=export_fixture(root/'model')
        b,v,_=A.load_bundle(root/'model/native',native['bundleSha256']);before=(A.parameter_pin(b),A.parameter_pin(v))
        source=P.P.trace_input(scene());A.write_json(root/'input.json',source)
        expected,diag=P.observed_replay(b,v,source)
        direct=A.forward_records(b,v,source['startMs'],source['events'],source['points'])
        self.assertEqual(P.P.compare_rows(expected,direct,0),0)
        actual=P.P.node_parity(node,None,root/'model/native',native['bundleSha256'],root/'input.json',root/'ts.json',root/'node')
        self.assertLessEqual(P.P.compare_rows(actual,expected,1e-10),1e-10)
        b32,v32,_=A.load_bundle(root/'model/native',native['bundleSha256'],torch.float32)
        self.assertLessEqual(P.P.compare_rows(actual,A.forward_records(b32,v32,source['startMs'],source['events'],source['points']),2e-5),2e-5)
        self.assertEqual(len(diag['gates']),5)  # Goal, B, native, D, later result; duplicate and quiet never update.
        self.assertEqual([r['pointIndex'] for r in diag['gates']],[0,1,2,2,5])
        self.assertTrue(all(r['input']['rms']<=1 for r in diag['gates']))
        self.assertEqual(before,(A.parameter_pin(b),A.parameter_pin(v)))
        self.assertFalse(any(p.grad is not None for p in b.parameters()))

    def test_prefix_gradient_matches_actual_forward_finite_difference(self):
        root=directory();_,native=export_fixture(root/'model');b,v,_=A.load_bundle(root/'model/native',native['bundleSha256'])
        s=scene();result=P.first_history_gradient(b,v,s)
        self.assertEqual(result['status'],'MEASURED');self.assertEqual(result['firstB12Ordinal'],1)
        self.assertGreater(result['historyHiddenGradientL2'],0)
        def contrast(raw):
            other=copy.deepcopy(s)
            for e in other['events']:
                if 'B12' in e['groups']:e['groups']['B12']['values'][0]=raw
            source=P.P.trace_input(other,first_only=True)
            q=A.forward_records(b,v,source['startMs'],source['events'],source['points'])[-1]['utilities']
            return q[A.OPTIONS.index('SPEAK')]-q[A.OPTIONS.index('ASK')]
        epsilon=.001;finite_difference=(contrast(12+epsilon)-contrast(12-epsilon))/(2*epsilon)
        g=result['observedInputValueGradients']['B12'];self.assertEqual(g['coordinates'],1)
        self.assertAlmostEqual(g['l2']/12,abs(finite_difference),delta=1e-9)
        changed=copy.deepcopy(s);changed['events'][-1]['groups']['T15']['values'][2]=-1
        changed['decisions'][0]['rewardInterval']['rewards'][0]['completionOutcome']=-1
        self.assertEqual(result,P.first_history_gradient(b,v,changed))
        self.assertTrue(all(not cell._forward_hooks for cell in b.cells));self.assertFalse(v._forward_hooks)
        self.assertTrue(all(p.grad is None for p in [*b.parameters(),*v.parameters()]))

    def test_missing_history_is_not_reported_as_zero_gradient(self):
        model=A.ActionValueNetwork(R.model_config(MANIFEST,'neither'),'MC').double();s=scene()
        for e in s['events']:
            if 'B12' in e['groups']:e['groups']={'native19':copy.deepcopy(s['events'][2]['groups']['native19'])}
        result=P.first_history_gradient(model.backbone,model.value,s)
        self.assertEqual(result['status'],'NOT_SUPPORTED');self.assertNotIn('historyHiddenGradientL2',result)

    def test_history_pairs_are_dev_only_and_not_policy_acceptance(self):
        scenes=[];outputs={}
        for spec in R.W.specs('dev'):
            s=scene();s.update(sceneId=spec['sceneId'],familyId=spec['familyId'],task=spec['task']);scenes.append(s)
            match=spec['historyClearanceSign']==spec['initialDesiredOutcome'];q=[0.]*7;q[2]=.2 if match else -.1
            outputs[s['sceneId']]=[{'hidden':[[.2 if match else -.2]],'utilities':q} for _ in s['points']]
        with patch.object(R.W,'specs',wraps=R.W.specs) as specs:
            result=P.history_pairs(scenes,outputs)
            self.assertTrue(all(call.args==('dev',) for call in specs.call_args_list))
        self.assertEqual(len(result['pairs']),12)
        self.assertTrue(all(abs(r['contrastDifference']-.3)<1e-12 for r in result['pairs']))
        self.assertTrue(all(r['groups']['B12']['encodedExact'] for r in [
            {'groups':p['currentObservation']} for p in result['pairs']]))
        self.assertIn('not held-out quality',result['scope'])


if __name__=='__main__':unittest.main()
