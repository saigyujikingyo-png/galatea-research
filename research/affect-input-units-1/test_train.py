"""New-profile compiler/qualification mechanics. No optimizer, collection or test worlds."""
from __future__ import annotations
import copy
import importlib.util
import json
import math
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
import torch

HERE=Path(__file__).resolve().parent
sp=importlib.util.spec_from_file_location('_test_units_training',HERE/'train.py')
U=importlib.util.module_from_spec(sp);sys.modules[sp.name]=U;sp.loader.exec_module(U)
A,M=U.A,U.M
torch.set_num_threads(1)
VERSIONS={name:'synthetic-units-'+name for name in M.GROUPS};VERSIONS['native19']='core-native19/1'
MANIFEST={'sourceVersions':VERSIONS,'e64Binding':None,'measurementProfile':U.PROFILE}
GOAL={'id':'synthetic-goal','revision':0,'values':[1,1,1,1]}


def labels():return {name:{'status':'known','y':int(i%2==1),'targetRef':'target-'+name} for i,name in enumerate(M.HEADS)}
def event(at,ref,seq,value):
    return {'recordRef':ref,'arrivalMs':at,'externalStimulus':False,'groups':{'B12':{
        'sourceVersion':VERSIONS['B12'],'values':[value,0,0,0,-23,0,0,0,1,1,0,6.0],
        'mask':[True]*11+[False],'ageMs':0,'measurement':{'sourceEpoch':'synthetic-B','sampleSeq':seq}}}}
def fixture(sid='synthetic',fid='family'):
    duplicate=event(500,'cached',0,.2);duplicate['groups']['B12']['ageMs']=500
    points=[{'asOfMs':at,'eventCut':cut,'phase':'original','labels':labels()}
            for at,cut in ((0,1),(500,2),(1000,2),(1000,3),(2000,3),(62000,3))]
    first={'id':'d0','pointIndex':2,'goal':copy.deepcopy(GOAL),'option':'ASK','selectionRef':'choice0','actionRef':'action0','execution':'confirmed',
        'rewardInterval':{'status':'known','throughMs':2000,'coverageRef':'c0','terminal':False,'terminalRef':None,
          'rewards':[{'ref':'effort','atMs':1000,'completionOutcome':None,'effort':1,'interruption':0}]}}
    second={'id':'d1','pointIndex':4,'goal':copy.deepcopy(GOAL),'option':'SPEAK','selectionRef':'choice1','actionRef':'action1','execution':'confirmed',
        'rewardInterval':{'status':'known','throughMs':62000,'coverageRef':'c1','terminal':True,'terminalRef':'terminal',
          'rewards':[{'ref':'completion','atMs':62000,'completionOutcome':1,'effort':0,'interruption':0}]}}
    return {'sceneId':sid,'familyId':fid,'task':'effort-conflict','startMs':0,'endMs':62000,
        'events':[event(0,'first',0,.2),duplicate,event(1000,'new',1,-.3)],'points':points,'decisions':[first,second]}
def validate(scene):return U.validate_scene(scene,{k:scene[k] for k in ('sceneId','familyId','task')},MANIFEST)
def make(arm,seed=101):
    torch.manual_seed(seed);return A.ActionValueNetwork(U.model_config(MANIFEST,arm),'MC').to(dtype=torch.float64).eval()


class UnitStudyMechanicalTests(unittest.TestCase):
    def setUp(self):
        self.patches=[]
        for name in ('torch.Tensor.backward','torch.autograd.backward','torch.optim.Adam.step'):
            p=patch(name,side_effect=AssertionError('LOCAL_OPTIMIZER_FORBIDDEN'));p.start();self.patches.append(p)
    def tearDown(self):
        for p in reversed(self.patches):p.stop()

    def test_original_mc_target_and_unknown_mask_are_reused(self):
        s=validate(fixture());targets=U.T.value_targets(s)
        self.assertEqual(targets[0]['I'],-.05)
        self.assertAlmostEqual(targets[0]['MC'],-.05+2**(-61000/60000),places=14)
        s['decisions'][1]['execution']='unknown'
        self.assertIsNone(U.T.value_targets(validate(s))[0]['MC'])

    def test_identity_duplicate_does_not_reinject_or_restart_gap(self):
        s=validate(fixture());a=U.compile_scene(s,'raw');b=U.compile_scene(s,'units')
        self.assertEqual([r['status'] for r in a['measurementReports']],['new','duplicate','new'])
        self.assertEqual(a['measurementReports'],b['measurementReports'])
        self.assertEqual([len(p['events']) for p in a['steps']],[1,0,0,1,0,0])
        self.assertEqual(a['steps'][3]['events'][0]['gap'],M.phi(1000))
        self.assertEqual(a['steps'][3]['events'][0]['dt'],0)

    def test_units_applied_once_and_mask_age_identity_remain_unchanged(self):
        s=validate(fixture());a=U.compile_scene(s,'raw');b=U.compile_scene(s,'units')
        ra=a['steps'][0]['events'][0]['groups']['B12'];rb=b['steps'][0]['events'][0]['groups']['B12']
        self.assertEqual(ra[4],-23);self.assertEqual(rb[4],1);self.assertEqual(rb[0],.2/12)
        self.assertEqual((ra[11],rb[11]),(0,0));self.assertEqual(ra[12:],rb[12:])
        self.assertEqual(a['measurementReports'],b['measurementReports']);self.assertEqual(s,fixture())

    def test_conflicting_or_changed_epoch_measurement_is_rejected(self):
        for key,value in [('values',[99]+[0]*11),('measurement',{'sourceEpoch':'replacement','sampleSeq':0})]:
            s=fixture();s['events'][1]['groups']['B12'][key]=value
            with self.assertRaises(ValueError):validate(s)
        s=fixture();del s['events'][0]['groups']['B12']['measurement']
        with self.assertRaises(ValueError):validate(s)

    def test_compiled_original_chunks_match_public_identity_aware_read(self):
        s=validate(fixture());events=[{k:v for k,v in e.items() if k!='recordRef'} for e in s['events']]
        for arm in U.ARMS:
            compiled=U.compile_scene(s,arm);net=make(arm);batch=U.T.pack_batch([compiled],dtype=torch.float64)
            with torch.no_grad():parts=list(net.chunks(batch))
            pp=torch.sigmoid(torch.cat([p[1] for p in parts],1))[0];qq=torch.cat([p[2] for p in parts],1)[0]
            points=[{'atMs':p['asOfMs'],'eventCut':p['eventCut'],'goal':{'id':'query','revision':0,'values':step['goal']}}
                    for p,step in zip(s['points'],compiled['steps'],strict=True)]
            rows=A.forward_records(net.backbone,net.value,0,events,points)
            torch.testing.assert_close(pp,torch.tensor([r['predictions'] for r in rows],dtype=torch.float64),atol=1e-13,rtol=1e-13)
            torch.testing.assert_close(qq,torch.tensor([r['utilities'] for r in rows],dtype=torch.float64),atol=1e-13,rtol=1e-13)

    def test_equal_time_cut_and_future_labels_do_not_change_earlier_forward(self):
        a=validate(fixture());b=copy.deepcopy(a);b['events'][2]['groups']['B12']['values'][0]=8
        c=copy.deepcopy(a);c['decisions'][1]['rewardInterval']['rewards'][0]['completionOutcome']=-1
        for p in c['points']:
            for label in p['labels'].values():label['y']=1-label['y']
        net=make('units');outputs=[]
        with torch.no_grad():
            for s in (a,validate(b),validate(c)):
                outputs.append(next(net.chunks(U.T.pack_batch([U.compile_scene(s,'units')],dtype=torch.float64)))[1:])
        for first,changed in zip(outputs[0],outputs[1],strict=True):
            self.assertTrue(torch.equal(first[:,:3],changed[:,:3]));self.assertFalse(torch.equal(first[:,3:],changed[:,3:]))
        for original,future in zip(outputs[0],outputs[2],strict=True):self.assertTrue(torch.equal(original,future))

    def test_same_seed_equal_all_parameters_and_configuration_only_input_units_differs(self):
        for seed in (101,503):
            result=U.initialization(MANIFEST,seed);self.assertEqual(result['raw'],result['units'])
        raw=U.model_config(MANIFEST,'raw');units=U.model_config(MANIFEST,'units')
        self.assertNotIn('inputUnits',raw);self.assertEqual(units.pop('inputUnits'),'physical-units-v1');self.assertEqual(raw,units)

    def test_checkpoint_and_cold_export_retain_both_profiles(self):
        directory=Path(tempfile.mkdtemp(prefix='units-adapter-cold-'))
        print('RETAINED_SYNTHETIC: '+str(directory))
        for arm in U.ARMS:
            net=make(arm).float();checkpoint=directory/(arm+'.pt');A.save_checkpoint(checkpoint,net,101,0)
            h=A.sha256(checkpoint);p=A.parameter_pin(net)
            a=A.export_checkpoint(directory/(arm+'-one'),checkpoint,h,p)
            b=A.export_checkpoint(directory/(arm+'-cold'),checkpoint,h,p);self.assertEqual(a,b)
            manifest=A.strict_json(directory/(arm+'-one')/'backbone/manifest.json')
            self.assertEqual(manifest['measurementProfile'],U.PROFILE)
            self.assertEqual(manifest.get('inputUnits'),'physical-units-v1' if arm=='units' else None)
            cold,_=A.load_checkpoint(checkpoint,h);self.assertEqual(A.parameter_pin(cold),p)

    def test_test_metadata_is_rejected_before_resolving_or_reading_its_path(self):
        directory=Path(tempfile.mkdtemp(prefix='units-adapter-meta-'));p=directory/'manifest.json'
        manifest={'schemaVersion':U.SCHEMA,'purpose':'synthetic-closed-loop','clock':'core-monotonic-ms',
          'protocolSha256':U.sha256(HERE/'PROTOCOL.md'),'labelRuleSha256':U.sha256(U.ROOT/'research/affect-live-n1/native-labels.ts'),
          'behaviorPolicyId':U.W.BEHAVIOR,**MANIFEST,'scenes':[{'sceneId':'sealed','familyId':'sealed','task':'effort-conflict',
            'split':'test','path':'must-not-resolve/a.json','sha256':'1'*64}]}
        A.write_json(p,manifest)
        with patch.object(U,'strict_json',side_effect=lambda f:manifest if Path(f)==p else self.fail('unexpected data read')) as reads:
            with self.assertRaisesRegex(ValueError,'TEST_DATA_FORBIDDEN'):U.load_numeric(p,U.sha256(p))
        self.assertEqual(reads.call_count,1)

    def test_support_and_train_baseline_do_not_impute_unknown_or_accept_one_class(self):
        a=validate(fixture());b=copy.deepcopy(a);b['decisions'][1]['rewardInterval']['rewards'][0]['completionOutcome']=-1
        report=U.summarize_support([a,validate(b)])
        ask=report['firstActionReturns']['ASK'];self.assertEqual((ask['known'],ask['positive'],ask['negative']),(2,1,1))
        self.assertAlmostEqual(ask['sceneMacroMean'],(-.1+2**(-61000/60000))/2,places=14)
        self.assertIsNone(report['firstActionReturns']['SPEAK']['sceneMacroMean'])
        reasons=U.support_reasons({'train':report});self.assertNotIn('train:first-return-support:ASK',reasons)
        self.assertIn('train:first-return-support:SPEAK',reasons)
        a['decisions'][1]['execution']='unknown';report=U.summarize_support([validate(a)])
        self.assertEqual(report['firstActionReturns']['ASK']['unknown'],1)
        self.assertIsNone(report['firstActionReturns']['ASK']['sceneMacroMean'])

    def test_prepare_constructs_and_compiles_only_without_optimizer(self):
        directory=Path(tempfile.mkdtemp(prefix='units-prepare-'))/'prepare';s=validate(fixture())
        with patch.object(U,'load_numeric',return_value=(MANIFEST,{'train':[s],'dev':[s]},{},{})),\
             patch.object(U,'qualify',return_value={'status':'READY','reasons':[]}),\
             patch('torch.optim.Adam',side_effect=AssertionError('PREPARE_OPTIMIZER_FORBIDDEN')):
            result=U.prepare('synthetic-unused','1'*64,directory)
        self.assertEqual(result['status'],'READY');self.assertEqual(result['optimizerUpdates'],0)
        self.assertEqual(set(result['pairedInitializations']),set(map(str,U.SEEDS)))
        self.assertEqual(result['compiledExposure']['train']['events'],2)

    def test_collection_source_accepts_only_exact_line_ending_representations(self):
        directory=Path(tempfile.mkdtemp(prefix='units-source-lines-'));p=directory/'synthetic.py'
        lf=b'value = 1\nother = 2\n';crlf=lf.replace(b'\n',b'\r\n')
        import hashlib
        for data in (lf,crlf):
            p.write_bytes(data)
            for original in (lf,crlf):
                result=U.source_representation(p,hashlib.sha256(original).hexdigest())
                self.assertEqual(result['canonicalLfSha256'],hashlib.sha256(lf).hexdigest())
            with self.assertRaisesRegex(ValueError,'COLLECTION_SOURCE_CHANGED'):
                U.source_representation(p,hashlib.sha256(lf.replace(b'1',b'9')).hexdigest())


    def test_frozen_collector_source_names_are_covered_by_training_source_pins(self):
        import re
        text=(HERE/'collect.ts').read_text(encoding='utf8')
        block=text.split('const sourceNames = [',1)[1].split('];',1)[0]
        names=re.findall(r"'([^']+)'",block)
        self.assertGreater(len(names),10)
        self.assertTrue(set(names)<=set(U.source_pins()),set(names)-set(U.source_pins()))


    def test_target_refs_are_local_to_a_scene_not_global_across_instances(self):
        a=validate(fixture('one','fa'));b=validate(fixture('two','fb'))
        report=U.summarize_support([a,b])
        for head in report['forecastHeads'].values():self.assertEqual(head['uniqueTargets'],2)
        # Repeated labels inside each instance still count only one physical target.
        self.assertGreater(report['forecastHeads']['p1_10']['known'],2)


    def test_dev_support_is_reported_but_cannot_select_or_gate_train_identifiability(self):
        report={'firstActionReturns':{a:{'positive':1,'negative':1,'unknown':0} for a in U.W.ACTIONS}}
        support={'train':copy.deepcopy(report),'dev':copy.deepcopy(report)}
        support['dev']['firstActionReturns']['ASK']['negative']=0
        self.assertEqual(U.support_reasons(support),[])
        self.assertEqual(support['dev']['firstActionReturns']['ASK']['negative'],0)
        support['train']['firstActionReturns']['ASK']['negative']=0
        self.assertEqual(U.support_reasons(support),['train:first-return-support:ASK'])


    def test_fixed_training_plan_rejects_extra_seeds_updates_or_cpu(self):
        config={'schemaVersion':'affect-input-units-training-v1','purpose':'synthetic-closed-loop','sourceSha256':U.source_pins(),
            'runtime':{'python':'.'.join(map(str,sys.version_info[:3])),'torch':torch.__version__},
            'execution':{'device':'cuda:0','expectedDeviceName':'NVIDIA RTX PRO 4000','expectedHost':'synthetic-host','maxSeconds':2400},
            'arms':list(U.ARMS),'seeds':list(U.SEEDS),'training':copy.deepcopy(U.PLAN)}
        self.assertEqual(U.validate_config(config),config)
        for field in ('seed','updates','cpu'):
            bad=copy.deepcopy(config)
            if field=='seed':bad['seeds'].append(607)
            elif field=='updates':bad['training']['updatesPerFit']=97
            else:bad['execution']['device']='cpu'
            with self.assertRaises(ValueError):U.validate_config(bad)

if __name__=='__main__':unittest.main()
