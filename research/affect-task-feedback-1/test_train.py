"""CPU-only synthetic mechanics. Never instantiate or step a real optimizer."""
from __future__ import annotations
import copy
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
import torch

HERE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('_task_retention_training',HERE/'train.py')
R=importlib.util.module_from_spec(spec);sys.modules[spec.name]=R;spec.loader.exec_module(R)
M=R.M
VERSIONS={'native19':'core-native19/1','B12':'synthetic-B12','D6':'synthetic-D6','E64':'disabled','T15':'core-task-feedback/1'}
MANIFEST={'sourceVersions':VERSIONS,'e64Binding':None}
GOAL={'id':'synthetic-goal','revision':0,'values':[1,1,.5,.5]}

def labels():return {name:{'status':'known','y':int(i%2),'targetRef':'target-'+name} for i,name in enumerate(M.HEADS)}
def task(ref,at,result=False):
    values=[int(result),int(not result),int(result),1]+[0]*7+GOAL['values']
    masks=[True,True,result,True]+[False]*7+[True]*4
    return {'recordRef':ref,'arrivalMs':at,'externalStimulus':False,'groups':{'T15':{
        'sourceVersion':M.TASK_SOURCE_VERSION,'values':values,'mask':masks,'ageMs':None if result else 0}}}

def native(ref,at):return {'recordRef':ref,'arrivalMs':at,'externalStimulus':True,'groups':{'native19':{
    'sourceVersion':'core-native19/1','values':[1]+[0]*18,'mask':[True]*19,'ageMs':0}}}

def fixture(sid='scene',task_name='retention-result'):
    events=[task('goal',10),native('heard',10),task('observed',20,True)]
    points=[{'asOfMs':at,'eventCut':cut,'phase':phase,'labels':labels()} for at,cut,phase in
            ((10,1,'original'),(10,2,'original'),(20,3,'original'),(40,3,'inserted_quiet'))]
    return {'sceneId':sid,'familyId':'family','task':task_name,'startMs':0,'endMs':1000,'events':events,'points':points,
        'decisions':[{'id':'choice','pointIndex':2,'goal':copy.deepcopy(GOAL),'option':'SPEAK',
            'selectionRef':'selection','actionRef':'action','execution':'confirmed',
            'rewardInterval':{'status':'known','throughMs':1000,'coverageRef':'coverage','terminal':True,
                'terminalRef':'terminal','rewards':[{'ref':'reward','atMs':30,'completionOutcome':1,'effort':1,'interruption':0}]}}]}

def validate(scene):return R.validate_scene(scene,{k:scene[k] for k in ('sceneId','familyId','task')},MANIFEST)

def directory():
    result=Path(tempfile.mkdtemp(prefix='task-retention-'))
    print('RETAINED_SYNTHETIC_ROOT:',result)
    return result


class RetentionTrainingMechanics(unittest.TestCase):
    def test_default_validator_keeps_original_four_group_call_and_actual_values(self):
        scene=fixture();scene['events']=[native(e['recordRef'],e['arrivalMs']) for e in scene['events']]
        manifest={'sourceVersions':{k:v for k,v in VERSIONS.items() if k!='T15'},'e64Binding':None}
        before=copy.deepcopy(scene)
        with patch.object(R.T.A.M,'validate_event',wraps=R.T.A.M.validate_event) as called:
            self.assertIs(R.T.validate_scene(scene,{k:scene[k] for k in ('sceneId','familyId','task')},manifest),scene)
            self.assertEqual(called.call_count,3)
            for invocation in called.call_args_list:self.assertEqual(len(invocation.args),3)
        self.assertEqual(scene,before)
        self.assertEqual(R.T.value_targets(scene),R.T.value_targets(before))
        with self.assertRaisesRegex(ValueError,'GROUPS'):
            s=fixture();R.T.validate_scene(s,{k:s[k] for k in ('sceneId','familyId','task')},MANIFEST)

    def test_optional_validator_extends_only_events_not_reward_constraints(self):
        scene=fixture();self.assertIs(validate(scene),scene)
        bad=copy.deepcopy(scene);bad['decisions'][0]['rewardInterval']['terminalRef']=None
        with self.assertRaisesRegex(ValueError,'TERMINAL_REF'):validate(bad)
        bad=copy.deepcopy(scene);bad['decisions'][0]['execution']='unknown'
        self.assertIsNone(R.T.value_targets(validate(bad))[0]['MC'])
        bad=copy.deepcopy(scene);bad['decisions'][0]['rewardInterval']['status']='censored'
        self.assertIsNone(R.T.value_targets(validate(bad))[0]['MC'])

    def test_five_group_profile_rejects_wrong_source_shape_and_false_freshness(self):
        for field in ('source','length','finite','mask'):
            with self.subTest(field=field):
                scene=fixture();g=scene['events'][0]['groups']['T15']
                if field=='source':g['sourceVersion']='other-source'
                elif field=='length':g['values'].pop()
                elif field=='finite':g['values'][0]=float('nan')
                else:g['mask'][0]=1
                with self.assertRaises(ValueError):validate(scene)
        scene=fixture();scene['events'][0]['groups']['T15']['measurement']={'epoch':'synthetic','ordinal':1}
        with self.assertRaises(ValueError):validate(scene)

    def test_same_time_cuts_keep_distinct_records_and_quiet_adds_no_event(self):
        compiled=R.compile_scene(validate(fixture()))
        self.assertEqual(compiled['taskFeedbackProfile'],M.TASK_FEEDBACK_PROFILE)
        self.assertEqual([len(p['events']) for p in compiled['steps']],[1,1,1,0])
        self.assertEqual([p['events'][0]['dt'] for p in compiled['steps'][:3]],[10,0,10])
        self.assertEqual(compiled['steps'][3]['dt'],20)
        self.assertEqual(set(compiled['steps'][0]['events'][0]['groups']),{'T15'})
        self.assertEqual(set(compiled['steps'][1]['events'][0]['groups']),{'native19'})

    def test_batch_profile_and_direct_native_forward_match_without_an_optimizer(self):
        scene=validate(fixture());compiled=R.compile_scene(scene)
        torch.manual_seed(1103)
        model=R.A.ActionValueNetwork(R.model_config(MANIFEST,'bounded-chrono'),'MC').double()
        batch=R.T.pack_batch([compiled],dtype=torch.float64)
        self.assertIn('T15',batch['groups'])
        with torch.no_grad():
            chunks=list(model.chunks(batch));logits,values=chunks[0][1:]
            points=[{'atMs':p['asOfMs'],'eventCut':p['eventCut'],'goal':GOAL} for p in scene['points']]
            direct=R.A.forward_records(model.backbone,model.value,scene['startMs'],
                [{k:v for k,v in e.items() if k!='recordRef'} for e in scene['events']],points)
        for i,row in enumerate(direct):
            self.assertTrue(torch.allclose(torch.sigmoid(logits[0,i]),torch.tensor(row['predictions'],dtype=torch.float64),atol=1e-14,rtol=0))
        self.assertTrue(torch.allclose(values[0,2],torch.tensor(direct[2]['utilities'],dtype=torch.float64),atol=1e-14,rtol=0))

    def test_targets_do_not_enter_recurrent_inputs(self):
        a=fixture();b=copy.deepcopy(a);b['decisions'][0]['rewardInterval']['rewards'][0]['completionOutcome']=0
        ca=R.compile_scene(validate(a));cb=R.compile_scene(validate(b))
        self.assertNotEqual(ca['steps'][2]['target']['MC'],cb['steps'][2]['target']['MC'])
        for pa,pb in zip(ca['steps'],cb['steps'],strict=True):
            self.assertEqual(pa['events'],pb['events']);self.assertEqual(pa['dt'],pb['dt'])

    def test_task_events_bind_original_journal_and_single_canonical_projection(self):
        scene=fixture();scene['_sourceVersions']=VERSIONS;scene['events']=[scene['events'][0]]
        event=scene['events'][0];event['recordRef']='task-step-goal'
        projection={k:v for k,v in event.items() if k!='recordRef'}
        record={'feedback':{'kind':'goal_set'},'arrivalMs':10,'ageMs':0}
        row={'recordRef':'step-goal','atMs':10,'result':{'outcome':'ADMITTED','networkInput':'ELIGIBLE','record':record},'projection':projection}
        raw={'taskFeedback':[row]};journal={'records':[{'stream':'events','value':{'event':'task_feedback','record':record}}]}
        R.bind_task_evidence(scene,raw,journal)
        for bad in ('journal','projection','duplicate','time'):
            s,r,j=copy.deepcopy(scene),copy.deepcopy(raw),copy.deepcopy(journal)
            if bad=='journal':j['records']=[]
            elif bad=='projection':r['taskFeedback'][0]['projection']['groups']['T15']['values'][0]=1
            elif bad=='duplicate':r['taskFeedback'][0]['result']['outcome']='DUPLICATE'
            else:r['taskFeedback'][0]['atMs']=11
            with self.subTest(bad=bad),self.assertRaises(ValueError):R.bind_task_evidence(s,r,j)

    def test_exact_128_batch_budget_and_paired_order(self):
        for seed in R.SEEDS:
            rows=R.batch_schedule(96,seed)
            self.assertEqual(len(rows),128);self.assertTrue(all(len(r['indices'])==16 for r in rows))
            self.assertEqual([sum(r['epoch']==e for r in rows) for e in range(1,23)],[6]*21+[2])
            counts=[sum(i in row['indices'] for row in rows) for i in range(96)]
            self.assertEqual(counts.count(22),32);self.assertEqual(counts.count(21),64)
            self.assertEqual(sum(counts),2048);self.assertEqual(rows,R.batch_schedule(96,seed))
        self.assertNotEqual(R.batch_schedule(96,1103),R.batch_schedule(96,2207))

    def test_four_arm_initialization_keeps_all_but_explicit_chrono_z_exact(self):
        for seed in R.SEEDS:
            got=R.initialization(MANIFEST,seed)
            self.assertEqual(got['neither'],got['bounded']);self.assertEqual(got['chrono'],got['bounded-chrono'])
            self.assertNotEqual(got['neither']['parameters'],got['chrono']['parameters'])
            self.assertEqual(len({r['count'] for r in got.values()}),1)
            self.assertEqual(len({r['sharedExceptZ'] for r in got.values()}),1)
            self.assertEqual(len({r['value'] for r in got.values()}),1)

    def test_test_entry_is_rejected_before_scene_or_collection_path_access(self):
        root=directory();path=root/'manifest.json'
        manifest={'schemaVersion':R.SCHEMA,'purpose':'synthetic-closed-loop','clock':'core-monotonic-ms',
            'protocolSha256':R.COLLECTION_PROTOCOL_SHA256,'labelRuleSha256':'a'*64,'behaviorPolicyId':R.BEHAVIOR,'sourceVersions':VERSIONS,
            'e64Binding':None,'measurementProfile':M.MEASUREMENT_PROFILE,'taskFeedbackProfile':M.TASK_FEEDBACK_PROFILE,
            'scenes':[{'sceneId':'forbidden','familyId':'sealed','task':'retention-result','split':'test',
                       'path':'DO_NOT_TOUCH/action-value.scene.json','sha256':'a'*64}]}
        path.write_text(json.dumps(manifest),encoding='utf8')
        original=R.strict_json
        def guarded(p):
            self.assertEqual(Path(p),path,'a scene/collection was opened');return original(p)
        with patch.object(R,'sha256',return_value='a'*64),patch.object(R,'strict_json',side_effect=guarded):
            with self.assertRaisesRegex(ValueError,'TEST_DATA_FORBIDDEN'):R.load_numeric(path,'a'*64)

    def test_frozen_train_dev_catalog_order_and_world_variants(self):
        specs=[s for split in ('train','dev') for s in R.W.specs(split)]
        entries=[{k:s[k] for k in ('sceneId','familyId','task','split')}|
                 {'path':s['sceneId']+'/action-value.scene.json','sha256':'a'*64} for s in specs]
        original=R.W.specs
        def train_dev_only(split):
            self.assertIn(split,('train','dev'));return original(split)
        with patch.object(R.W,'specs',side_effect=train_dev_only):
            self.assertEqual(len(R.validate_entries(entries)),120)
            for change in ('missing','order','family','test'):
                bad=copy.deepcopy(entries)
                if change=='missing':bad.pop()
                elif change=='order':bad[0],bad[1]=bad[1],bad[0]
                elif change=='family':bad[0]['familyId']='invented-family'
                else:bad[0]['split']='test'
                with self.subTest(change=change),self.assertRaises(ValueError):R.validate_entries(bad)

    def test_current_history_diagnostic_does_not_claim_equal_inputs_from_masked_values(self):
        scenes=[]
        for spec in R.W.specs('train')[:4]:
            scene=fixture(spec['sceneId']);scene['familyId']=spec['familyId']
            values=[0.0]*12;values[0]=100*spec['historyClearanceSign']
            scene['events'][0]={'recordRef':'body','arrivalMs':10,'externalStimulus':False,'groups':{'B12':{
                'sourceVersion':VERSIONS['B12'],'values':values,'mask':[False]+[True]*11,'ageMs':0,
                'measurement':{'sourceEpoch':'synthetic-epoch','sampleSeq':1}}}}
            scenes.append(scene)
        rows=R.current_history_pairs({'train':scenes})
        self.assertEqual(len(rows),2)
        self.assertTrue(all(r['groups']['B12']['encodedExact'] for r in rows))
        self.assertTrue(all(r['groups']['B12']['observedCoordinateDifferences']==[] for r in rows))
        self.assertTrue(all(r['groups']['D6']=={'bothPresent':False} for r in rows))
        for scene in scenes:scene['events'][0]['groups']['B12']['mask'][0]=True
        changed=R.current_history_pairs({'train':scenes})
        self.assertTrue(all(not r['groups']['B12']['encodedExact'] for r in changed))
        self.assertTrue(all(r['groups']['B12']['maxEncodedDifference']>0 for r in changed))
        self.assertTrue(all(r['groups']['B12']['observedCoordinateDifferences'][0]['index']==0 for r in changed))

    def test_only_exact_pre_optimizer_protocol_amendment_is_accepted(self):
        binding=R.protocol_binding(R.COLLECTION_PROTOCOL_SHA256)
        self.assertEqual(binding['trainingSha256'],R.TRAINING_PROTOCOL_SHA256)
        self.assertEqual(binding['binding'],'explicit-pre-optimizer-amendment')
        self.assertFalse(binding['worldAndDataChanged'])
        for pin in ('a'*64,R.TRAINING_PROTOCOL_SHA256):
            with self.assertRaisesRegex(ValueError,'COLLECTION_PROTOCOL_HASH'):R.protocol_binding(pin)
        root=directory();original=(R.HERE/'PROTOCOL.md').read_bytes()
        (root/'PROTOCOL.md').write_bytes(original+b'\nUnapproved changed gate.\n')
        with patch.object(R,'HERE',root),self.assertRaisesRegex(ValueError,'COLLECTION_SOURCE_CHANGED'):
            R.protocol_binding(R.COLLECTION_PROTOCOL_SHA256)

    def test_changed_plan_seed_factor_or_cpu_cannot_enter_training(self):
        config={'schemaVersion':'affect-task-feedback-training-v1','purpose':'synthetic-closed-loop','sourceSha256':{'synthetic':'a'*64},
            'runtime':{'python':'.'.join(map(str,sys.version_info[:3])),'torch':torch.__version__},
            'execution':{'device':'cuda:0','expectedDeviceName':'NVIDIA RTX PRO 4000','expectedHost':'synthetic-host','maxSeconds':1200},
            'arms':list(R.ARMS),'seeds':list(R.SEEDS),'training':copy.deepcopy(R.PLAN),'factors':copy.deepcopy(R.FACTORS)}
        with patch.object(R,'source_pins',return_value=config['sourceSha256']):
            self.assertEqual(R.validate_config(config),config)
            for change in ('seed','updates','factor','cpu'):
                bad=copy.deepcopy(config)
                if change=='seed':bad['seeds'][0]=11
                elif change=='updates':bad['training']['updatesPerFit']=127
                elif change=='factor':bad['factors']['neither']['transitionProfile']=M.TRANSITION_PROFILE
                else:bad['execution']['device']='cpu'
                with self.subTest(change=change),self.assertRaises(ValueError):R.validate_config(bad)

    def test_mocked_fit_accounts_128_steps_and_exports_terminal_not_best_dev(self):
        scene=validate(fixture());train=[copy.deepcopy(scene) for _ in range(96)]
        for i,s in enumerate(train):s['sceneId']='synthetic-'+str(i)
        counts=[]
        def fake_batch(model,optimizer,batch,counters,budget,chunk):
            self.assertEqual(chunk,256);self.assertEqual(len(batch['scenes']),16);budget()
            counters['batchesStarted']+=1;counters['batchesCompleted']+=1;counters['sceneExposures']+=16
            counters['optimizerAttempts']+=1;counters['updates']+=1
            counts.append(counters['updates'])
            return {'forecastLoss':1.0,'valueLoss':.25,'preClipGradientNorm':.5}
        receipt={};root=directory()
        with patch.object(torch.optim,'Adam',return_value=object()) as optimizer,patch.object(R.T,'train_batch',side_effect=fake_batch),             patch.object(R.T,'evaluate',return_value=({'valueMse':999},{'scenes':[]})):
            R.fit('chrono',1103,MANIFEST,{'train':train,'dev':[scene]},root/'fit','cpu',receipt,lambda:None)
        self.assertEqual(optimizer.call_count,1);self.assertEqual(counts,list(range(1,129)))
        self.assertEqual(receipt['selection'],'fixed-terminal');self.assertEqual(receipt['counters']['sceneExposures'],2048)
        self.assertEqual(receipt['epochs'][-1]['batches'],2);self.assertEqual(receipt['valueArm'],'MC')
        bundle=R.strict_json(root/'fit/native/bundle.json');self.assertEqual(bundle['arm'],'MC');self.assertEqual(bundle['updates'],128)
        checkpoint=R.A.load_checkpoint(root/'fit/terminal.pt',receipt['checkpointSha256'])[1]
        self.assertEqual(checkpoint['config']['updateInitialization'],M.UPDATE_INITIALIZATION)
        exported=R.strict_json(root/'fit/native/backbone/manifest.json');self.assertNotIn('updateInitialization',exported)


if __name__=='__main__':
    torch.set_num_threads(1);unittest.main()
