"""CPU forward/target oracles by default. Optimizer test is explicit edge CUDA only."""
from __future__ import annotations
import copy
import hashlib
import importlib.util
import json
import math
import os
import re
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
import torch

HERE=Path(__file__).resolve().parent
def module(name,path):
    spec=importlib.util.spec_from_file_location(name,path);value=importlib.util.module_from_spec(spec)
    sys.modules[name]=value;spec.loader.exec_module(value);return value
T=module('_action_value_test_train',HERE/'train.py');A=T.A
W=module('_action_value_test_worlds',HERE/'scenarios.py')
VERSIONS={n:'synthetic-action-value-'+n for n in A.M.GROUPS}
CONFIG={'hidden':2,'projection':3,'layers':1,'gainMode':'learned','sourceVersions':VERSIONS,'e64Binding':None}
GOAL={'id':'synthetic-goal','revision':0,'values':[1,1,1,1]}
torch.set_num_threads(1)


def event(at,ref,value):
    return {'recordRef':ref,'arrivalMs':at,'externalStimulus':False,
            'groups':{'B12':{'sourceVersion':VERSIONS['B12'],'values':[value]+[0.0]*11,'mask':[True]*12,'ageMs':None}}}


def labels():
    return {name:{'status':'known','y':int(i%2==1),'targetRef':'synthetic-target-'+name} for i,name in enumerate(A.M.HEADS)}


def fixture(sid='s',fid='f'):
    points=[{'asOfMs':at,'eventCut':cut,'phase':'original','labels':labels()} for at,cut in ((0,1),(1000,1),(1000,2),(2000,2),(62000,2))]
    first={'id':'d0','pointIndex':1,'goal':copy.deepcopy(GOAL),'option':'ASK','selectionRef':'choice0',
           'actionRef':'action0','execution':'confirmed','rewardInterval':{'status':'known','throughMs':2000,
           'coverageRef':'coverage0','terminal':False,'terminalRef':None,
           'rewards':[{'ref':'effort0','atMs':1000,'completionOutcome':None,'effort':1,'interruption':0}]}}
    second={'id':'d1','pointIndex':3,'goal':copy.deepcopy(GOAL),'option':'SPEAK','selectionRef':'choice1',
            'actionRef':'action1','execution':'confirmed','rewardInterval':{'status':'known','throughMs':62000,
            'coverageRef':'coverage1','terminal':True,'terminalRef':'terminal1',
            'rewards':[{'ref':'result1','atMs':62000,'completionOutcome':1,'effort':0,'interruption':0}]}}
    return {'sceneId':sid,'familyId':fid,'task':'effort-conflict','startMs':0,'endMs':62000,
            'events':[event(0,'e0',.2),event(1000,'e1',-.3)],'points':points,'decisions':[first,second]}


def validate(scene):
    return T.validate_scene(scene,{k:scene[k] for k in ('sceneId','familyId','task')},
                            {'sourceVersions':VERSIONS,'e64Binding':None})


def model(arm='MC',seed=9):
    torch.manual_seed(seed);return A.ActionValueNetwork(CONFIG,arm,bottleneck=3).eval()


class PureCpuTests(unittest.TestCase):
    def setUp(self):
        self.stack=[]
        for target in ('torch.Tensor.backward','torch.autograd.backward','torch.optim.Adam.step'):
            p=patch(target,side_effect=AssertionError('CPU_OPTIMIZER_FORBIDDEN'));p.start();self.stack.append(p)
    def tearDown(self):
        for p in reversed(self.stack):p.stop()

    def test_half_life_and_immediate_vs_mc_have_independent_numeric_oracle(self):
        s=validate(fixture());targets=T.value_targets(s)
        self.assertEqual(targets[0]['I'],-.05)
        self.assertAlmostEqual(targets[0]['MC'],-.05+2**(-61000/60000),places=14)
        self.assertEqual(targets[1],{'I':.5,'MC':.5})

    def test_unknown_interior_and_missing_terminal_censor_mc_not_known_early_cost(self):
        s=fixture();s['decisions'][1]['rewardInterval']['status']='unknown'
        self.assertEqual(T.value_targets(validate(s))[0],{'I':-.05,'MC':None})
        self.assertEqual(T.value_targets(s)[1],{'I':None,'MC':None})
        s=fixture();s['decisions'][1]['rewardInterval'].update(terminal=False,terminalRef=None)
        self.assertIsNone(T.value_targets(validate(s))[0]['MC'])
        self.assertEqual(T.value_targets(s)[1]['I'],.5)
        s=fixture();s['decisions'][1]['execution']='unknown'
        self.assertIsNone(T.value_targets(validate(s))[0]['MC'])

    def test_known_empty_is_zero_but_unresolved_execution_is_not_zero(self):
        s=fixture();s['decisions'][0]['rewardInterval']['rewards']=[]
        self.assertEqual(T.value_targets(validate(s))[0]['I'],0)
        s['decisions'][0]['execution']='not_sent'
        self.assertIsNone(T.value_targets(validate(s))[0]['I'])
        s['decisions'][0]['execution']='unknown'
        self.assertIsNone(T.value_targets(validate(s))[0]['MC'])

    def test_revision_stops_old_return_and_repeated_success_is_refused(self):
        s=fixture();s['decisions'][1]['goal']['revision']=1
        self.assertIsNone(T.value_targets(validate(s))[0]['MC'])
        self.assertEqual(T.value_targets(s)[1]['MC'],.5)
        s['decisions'][0]['rewardInterval']['rewards'].append({'ref':'another','atMs':2000,'completionOutcome':1,'effort':0,'interruption':0})
        with self.assertRaisesRegex(ValueError,'REVISION_REWARD_BOUND'):validate(s)

    def test_reward_cost_bounds_duplicate_refs_and_unknown_fields_are_not_clipped(self):
        s=fixture();s['decisions'][0]['rewardInterval']['rewards'][0]['effort']=1.01
        with self.assertRaises(ValueError):validate(s)
        s=fixture();s['decisions'][1]['rewardInterval']['rewards'][0]['ref']='effort0'
        with self.assertRaisesRegex(ValueError,'DUPLICATE_REWARD'):validate(s)
        s=fixture();s['decisions'][0]['goal']['correctAction']='ASK'
        with self.assertRaises(ValueError):validate(s)

    def test_equal_time_event_cut_excludes_post_action_feedback(self):
        a=validate(fixture());b=copy.deepcopy(a);b['events'][1]['groups']['B12']['values'][0]=4
        net=model();ba=T.pack_batch([T.compile_scene(a)]);bb=T.pack_batch([T.compile_scene(validate(b))])
        with torch.no_grad():
            _,pa,qa=next(net.chunks(ba));_,pb,qb=next(net.chunks(bb))
        self.assertTrue(torch.equal(pa[:,1],pb[:,1]));self.assertTrue(torch.equal(qa[:,1],qb[:,1]))
        self.assertFalse(torch.equal(pa[:,2],pb[:,2]))
        b=fixture();b['points'][1]['asOfMs']=1001
        with self.assertRaisesRegex(ValueError,'EXCLUDED_PAST_EVENT'):validate(b)

    def test_future_label_or_reward_cannot_change_forward_inputs(self):
        a=validate(fixture());b=copy.deepcopy(a)
        b['decisions'][1]['rewardInterval']['rewards'][0]['completionOutcome']=-1
        for p in b['points']:
            for label in p['labels'].values():label['y']=1-label['y']
        ba=T.pack_batch([T.compile_scene(a)]);bb=T.pack_batch([T.compile_scene(validate(b))]);net=model()
        with torch.no_grad():
            _,pa,qa=next(net.chunks(ba));_,pb,qb=next(net.chunks(bb))
        self.assertTrue(torch.equal(pa,pb) and torch.equal(qa,qb))
        self.assertFalse(torch.equal(ba['targets']['MC'],bb['targets']['MC']))

    def test_goal_changes_value_but_not_the_backbone_trajectory(self):
        a=fixture();b=copy.deepcopy(a)
        for d in b['decisions']:d['goal']['values'][0]=-1
        ba=T.pack_batch([T.compile_scene(validate(a))]);bb=T.pack_batch([T.compile_scene(validate(b))]);net=model()
        with torch.no_grad():
            _,pa,qa=next(net.chunks(ba));_,pb,qb=next(net.chunks(bb))
        self.assertTrue(torch.equal(pa,pb));self.assertFalse(torch.equal(qa,qb))

    def test_shared_initialization_and_i_mc_capacity_are_exact(self):
        nets=[model(a) for a in A.ARMS]
        self.assertEqual(len({A.parameter_pin(n.backbone) for n in nets}),1)
        self.assertEqual(A.parameter_pin(nets[1].value),A.parameter_pin(nets[2].value))
        self.assertIsNone(nets[0].value)
        self.assertLess(sum(p.numel() for p in nets[0].parameters()),sum(p.numel() for p in nets[1].parameters()))

    def test_value_denominator_is_scene_mean_not_number_of_repeated_labels(self):
        s0=T.compile_scene(validate(fixture('a','fa')));s1=copy.deepcopy(s0);s2=copy.deepcopy(s0)
        for s in (s0,s1,s2):
            for p in s['steps']:p['target']={'I':None,'MC':None}
        s0['steps'][1]['target']['MC']=0.;s0['steps'][3]['target']['MC']=1.
        s1['steps'][1]['target']['MC']=1.
        batch=T.pack_batch([s0,s1,s2]);logits=torch.zeros_like(batch['y']);values=torch.zeros_like(logits)
        values[0,1,:]=.5;values[0,3,:]=.5
        forecast,value=T.loss_parts(logits,values,batch,'MC')
        self.assertAlmostEqual(float(forecast),math.log(2),places=6)
        self.assertAlmostEqual(float(value),(.25+1)/2,places=7)
        batch['valueMasks']['MC'].zero_()
        self.assertEqual(float(T.loss_parts(logits,values,batch,'MC')[1]),0)

    def test_chunk_boundary_preserves_forward_and_actual_event_point_counts(self):
        batch=T.pack_batch([T.compile_scene(validate(fixture()))]);net=model();c=T.counters()
        with torch.no_grad():
            one=list(net.chunks(batch,256));many=list(net.chunks(batch,2,c))
        self.assertTrue(torch.equal(one[0][1],torch.cat([x[1] for x in many],1)))
        self.assertTrue(torch.equal(one[0][2],torch.cat([x[2] for x in many],1)))
        self.assertEqual((c['eventExposures'],c['pointExposures']),(2,5))

    def test_canonical_cpu_checkpoint_export_is_cold_byte_exact(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);net=model();p=root/'terminal.pt';A.save_checkpoint(p,net,9,0)
            sha=A.sha256(p);pin=A.parameter_pin(net)
            a=A.export_checkpoint(root/'one',p,sha,pin);b=A.export_checkpoint(root/'two',p,sha,pin)
            self.assertEqual(a,b);cold,_=A.load_checkpoint(p,sha)
            self.assertEqual(A.parameter_pin(cold),pin)
            with self.assertRaisesRegex(ValueError,'CHECKPOINT_PARAMETERS'):
                A.export_checkpoint(root/'bad',p,sha,'0'*64)
            self.assertFalse((root/'bad').exists())

    def test_loader_accepts_train_dev_only_and_refuses_test_entries_before_open(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);entries=[]
            for split in ('train','dev'):
                scene=fixture(split,split+'-family');path=root/(split+'.json');A.write_json(path,scene)
                entries.append({'sceneId':split,'familyId':split+'-family','task':'effort-conflict','split':split,'path':path.name,'sha256':A.sha256(path)})
            manifest={'schemaVersion':T.SCHEMA,'purpose':'synthetic-closed-loop','clock':'core-monotonic-ms',
                'protocolSha256':A.sha256(HERE/'PROTOCOL.md'),'labelRuleSha256':'b'*64,'behaviorPolicyId':'synthetic-mu',
                'sourceVersions':VERSIONS,'e64Binding':None,'scenes':entries}
            p=root/'manifest.json';A.write_json(p,manifest)
            _,splits,pins=T.load_numeric(p,A.sha256(p),study=False)
            self.assertEqual({k:len(v) for k,v in splits.items()},{'train':1,'dev':1})
            self.assertEqual(len(pins),2);self.assertFalse((root/'never-created').exists())
            manifest['scenes'].append({'sceneId':'sealed','familyId':'sealed-family','task':'effort-conflict','split':'test',
                                      'path':'never-created/test.json','sha256':'a'*64})
            p2=root/'test-entry.json';A.write_json(p2,manifest)
            with self.assertRaisesRegex(ValueError,'TEST_DATA_FORBIDDEN'):
                T.load_numeric(p2,A.sha256(p2),study=False)
            self.assertFalse((root/'never-created').exists())

    def test_loader_refuses_train_dev_family_leakage_before_reading_scene_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            manifest={'schemaVersion':T.SCHEMA,'purpose':'synthetic-closed-loop','clock':'core-monotonic-ms',
                'protocolSha256':A.sha256(HERE/'PROTOCOL.md'),'labelRuleSha256':'b'*64,'behaviorPolicyId':'synthetic-mu',
                'sourceVersions':VERSIONS,'e64Binding':None,'scenes':[
                    {'sceneId':split,'familyId':'same-family','task':'effort-conflict','split':split,
                     'path':split+'.json','sha256':'a'*64} for split in ('train','dev')]}
            p=root/'overlap.json';A.write_json(p,manifest)
            with self.assertRaisesRegex(ValueError,'FAMILY_LEAKAGE'):
                T.load_numeric(p,A.sha256(p),study=False)

    def test_world_history_goal_crossing_and_only_executed_choice_changes_task(self):
        rows=[s for s in W.specs('train') if s['task']=='delayed-completion' and s['familyId'].endswith('00')]
        self.assertEqual(len(rows),4);self.assertEqual(len({s['muSeed'] for s in rows}),1)
        outcomes=[]
        for s in rows:
            w=W.World(s);early=w.advance(0);current=w.advance(20000)
            self.assertEqual(early[0]['f0'],4*s['historyClearanceSign']);self.assertEqual(current[-1]['f0'],0)
            w.choose(20000,'SPEAK','confirmed');facts=w.advance(180000)
            completions=[f['completionOutcome'] for f in facts if f['kind']=='task-reward' and f['completionOutcome'] is not None]
            outcomes.append(completions[0]==s['initialDesiredOutcome'])
        self.assertEqual(sorted(outcomes),[False,False,True,True])
        w=W.World(rows[0]);w.advance(20000);self.assertEqual(w.choose(20000,'SPEAK','not_sent')[0]['kind'],'action-not-sent')
        self.assertFalse(w.committed)

    def test_world_ids_fit_original_native_collector_and_family_splits_do_not_overlap(self):
        families={split:{s['familyId'] for s in W.specs(split)} for split in ('train','dev','test')}
        self.assertEqual([len(families[s]) for s in ('train','dev','test')],[24,6,12])
        self.assertFalse(families['train'] & families['dev'] or families['train'] & families['test'] or families['dev'] & families['test'])
        for split,size in (('train',96),('dev',24),('test',48)):
            rows=W.specs(split);self.assertEqual(len(rows),size)
            self.assertTrue(all(re.fullmatch(r'[A-Za-z0-9_.-]{1,100}',s['sceneId']) for s in rows))

    @unittest.skipUnless(os.environ.get('ACTION_VALUE_EDGE_SOURCE'),'explicit source-only edge DSP path required')
    def test_actual_dsp_common_clip_has_no_hidden_history_sign_or_goal_input(self):
        producer=W.FrameProducer(os.environ['ACTION_VALUE_EDGE_SOURCE'])
        row=W.specs('train')[0];a=W.World(row)
        b=W.World(next(s for s in W.specs('train') if s['familyId']==row['familyId']
                       and s['historyClearanceSign']==-row['historyClearanceSign'] and s['initialDesiredOutcome']==row['initialDesiredOutcome']))
        ha=a.advance(0)[0];hb=b.advance(0)[0]
        first_a,_=producer.cue(ha,1_000_000);first_b,_=producer.cue(hb,1_000_000)
        self.assertEqual(first_a[1]['groups']['B12']['values'][0],-first_b[1]['groups']['B12']['values'][0])
        self.assertEqual(abs(first_a[1]['groups']['B12']['values'][0]),4)
        ca=a.advance(20000)[-1];cb=b.advance(20000)[-1]
        common_a,pa=producer.cue(ca,1_000_000);common_b,pb=producer.cue(cb,1_000_000)
        self.assertEqual(common_a,common_b);self.assertEqual(pa,pb)
        self.assertEqual(pa['frameCount'],97)
        self.assertEqual([set(r['groups']) for r in common_a if r['kind']=='features'],[{'B12'},{'D6'}])
        self.assertTrue(all(r['sampleEndMs']<=r['atMs'] for r in common_a))

    def test_world_clarification_then_submission_helps_and_revision_does_not_double_pay(self):
        spec=next(s for s in W.specs('train') if s['task']=='effort-conflict' and s['historyClearanceSign']!=s['initialDesiredOutcome'])
        w=W.World(spec);w.advance(20000);cost=w.choose(20000,'ASK','confirmed')
        self.assertEqual(cost[0]['effort'],1);self.assertFalse(w.ready[spec['initialDesiredOutcome']])
        evidence=w.advance(40000);self.assertTrue(any(f['kind']=='clearance-observed' for f in evidence))
        w.choose(40000,'SPEAK','confirmed');facts=w.advance(180000)
        self.assertTrue(any(f.get('completionOutcome')==spec['initialDesiredOutcome'] for f in facts if f['kind']=='task-reward'))
        spec=next(s for s in W.specs('train') if s['task']=='goal-revision')
        w=W.World(spec);w.advance(20000);w.choose(20000,'SPEAK','confirmed');facts=w.advance(80000)
        self.assertEqual(w.goal()['revision'],1);self.assertFalse(w.committed)
        self.assertIn(0,[f['completionOutcome'] for f in facts if f['kind']=='task-reward'])
        self.assertTrue(any(f['kind']=='cancelled-old-feedback' for f in facts))

    def test_unknown_world_action_never_invents_terminal_failure(self):
        w=W.World(W.specs('train')[0]);w.advance(20000);w.choose(20000,'SPEAK','unknown')
        facts=w.advance(180000)
        self.assertFalse(any(f['kind']=='task-reward' and f['completionOutcome'] is not None for f in facts))
        self.assertEqual(facts[-1]['coverage'],'unknown')

    @unittest.skipUnless(os.environ.get('ACTION_VALUE_NODE'),'explicit existing Node runtime required')
    def test_real_native_ts_forward_matches_same_bytes_torch_float64_and_float32(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);net=model();checkpoint=root/'c.pt';A.save_checkpoint(checkpoint,net,9,0)
            export=A.export_checkpoint(root/'native',checkpoint,A.sha256(checkpoint),A.parameter_pin(net))
            scene=fixture();events=[{k:v for k,v in e.items() if k!='recordRef'} for e in scene['events']]
            data={'startMs':0,'events':events,'points':[
                {'atMs':1000,'eventCut':1,'goal':GOAL}, {'atMs':1000,'eventCut':2,'goal':GOAL},
                {'atMs':62000,'eventCut':2,'goal':{**GOAL,'revision':1,'values':[-1,1,1,1]}},
                {'atMs':602000,'eventCut':2,'goal':None}]}
            request=root/'input.json';A.write_json(request,data);out=root/'ts.json'
            child=subprocess.Popen([os.environ['ACTION_VALUE_NODE'],str(HERE/'parity.ts'),'--native',str(root/'native'),
                '--bundle-sha',export['bundleSha256'],'--input',str(request),'--output',str(out)],stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True)
            try:
                stdout,stderr=child.communicate(timeout=30)
            except subprocess.TimeoutExpired:
                child.terminate()
                try:child.communicate(timeout=5)
                except subprocess.TimeoutExpired:child.kill();child.communicate(timeout=5)
                raise
            self.assertEqual(child.returncode,0,stderr);native=A.strict_json(out)
            self.assertEqual(native['pid'],child.pid);self.assertEqual(native['inputSha256'],A.sha256(request))
            for dtype,tol in ((torch.float64,1e-10),(torch.float32,2e-5)):
                backbone,value,_=A.load_bundle(root/'native',export['bundleSha256'],dtype)
                reference=A.forward_records(backbone,value,data['startMs'],data['events'],data['points'])
                for got,want in zip(native['rows'],reference,strict=True):
                    for field in ('hidden','predictions','utilities'):
                        if want[field] is None:self.assertIsNone(got[field]);continue
                        def flat(v):
                            return [x for row in v for x in flat(row)] if v and isinstance(v[0],list) else v
                        for x,y in zip(flat(got[field]),flat(want[field]),strict=True):
                            self.assertLessEqual(abs(x-y),tol+tol*abs(y),(dtype,field,x,y))


@unittest.skipUnless(os.environ.get('ACTION_VALUE_EDGE_OPTIMIZER')=='1','edge-only optimizer acceptance not requested')
class EdgeOptimizerTests(unittest.TestCase):
    def test_each_arm_actual_backward_update_and_checkpoint_export(self):
        self.assertTrue(torch.cuda.is_available())
        device=os.environ.get('ACTION_VALUE_DEVICE','')
        self.assertTrue(device.startswith('cuda:'))
        self.assertIn('RTX PRO 4000',torch.cuda.get_device_name(torch.device(device)))
        compiled=T.compile_scene(validate(fixture()))
        for arm in A.ARMS:
            with self.subTest(arm=arm),tempfile.TemporaryDirectory() as tmp:
                net=model(arm).to(device).train();before=A.parameter_pin(net)
                optimizer=torch.optim.Adam(net.parameters(),lr=.003);counts=T.counters()
                receipt=T.train_batch(net,optimizer,T.pack_batch([compiled],device),counts,lambda:None)
                self.assertIsNotNone(receipt);self.assertNotEqual(A.parameter_pin(net),before)
                self.assertEqual((counts['updates'],counts['optimizerAttempts'],counts['optimizerInflight']),(1,1,False))
                self.assertEqual((counts['eventExposures'],counts['pointExposures'],counts['decisionExposures']),(2,5,2))
                path=Path(tmp)/'terminal.pt';A.save_checkpoint(path,net,9,1)
                a=A.export_checkpoint(Path(tmp)/'one',path,A.sha256(path),A.parameter_pin(net))
                b=A.export_checkpoint(Path(tmp)/'two',path,A.sha256(path),A.parameter_pin(net))
                self.assertEqual(a,b)


if __name__=='__main__':unittest.main(verbosity=2)
