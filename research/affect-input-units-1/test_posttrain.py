"""Synthetic CPU mechanics only. No study test worlds, Host collection or optimizer."""
from __future__ import annotations
import copy
import importlib.util
import json
import os
from pathlib import Path
from types import SimpleNamespace
import sys
import tempfile
import unittest
from unittest.mock import patch
import torch

HERE=Path(__file__).resolve().parent
sp=importlib.util.spec_from_file_location('_test_posttrain',HERE/'posttrain.py')
P=importlib.util.module_from_spec(sp);sys.modules[sp.name]=P;sp.loader.exec_module(P)
sp=importlib.util.spec_from_file_location('_test_posttrain_fixtures',HERE/'test_train.py')
F=importlib.util.module_from_spec(sp);sys.modules[sp.name]=F;sp.loader.exec_module(F)
A,U=P.A,P.U
torch.set_num_threads(1)
PIN='a'*64

def metadata():
    fits=[];cold=[]
    for seed in U.SEEDS:
        for arm in U.ARMS:
            counts=U.T.counters();counts.update(updates=96,optimizerAttempts=96)
            fits.append({'arm':arm,'seed':seed,'state':'COMPLETE','valueArm':'MC','selection':'fixed-terminal',
                'counters':counts,'epochs':[{'epoch':e,'updates':e*6} for e in range(1,17)],
                'parameterCount':42,'measurementProfile':U.PROFILE,'inputUnits':P.M.INPUT_UNITS if arm=='units' else None,
                **{k:PIN for k in ('checkpointSha256','selectedParameterSha256','initialParameterSha256',
                   'initialBackboneParameterSha256','initialValueParameterSha256','shuffleOrderSha256')},'native':{'bundleSha256':PIN}})
            cold.append({'arm':arm,'seed':seed,'byteExact':True,'files':list(P.NATIVE_FILES),'bundleSha256':PIN})
    return {'status':'COMPLETE','actualUpdatesThisRun':960,'plannedFits':10,'plannedUpdates':960,'testOpened':False,'fits':fits}, \
           {'status':'PASS','optimizerUpdates':0,'fits':cold}

def gates_fixture():
    q={s:{a:{'firstQMuMse':.2 if a=='raw' else .1,'trainOnlyBaselineMse':.3,'historyContrastMse':.2 if a=='raw' else .1}
          for a in U.ARMS} for s in U.SEEDS}
    behavior={s:{a:{p:.1 if a=='raw' else .2 for p in P.POLICIES} for a in U.ARMS} for s in U.SEEDS}
    return q,behavior

def directory():return Path(tempfile.mkdtemp(prefix='units-posttrain-'))

def collection_fixture(root,mode='greedy'):
    """One invented six-call scene; original validators still execute. Not a frozen world."""
    sid='synthetic-episode';fid='synthetic-family';start=1000000;goal=copy.deepcopy(F.GOAL)
    spec={'sceneId':sid,'familyId':fid,'task':'effort-conflict','muSeed':123,'firstAction':'SILENT',
          'opportunitiesMs':[20000,40000,60000,80000,100000,120000]}
    points=[{'asOfMs':start+t,'eventCut':0,'phase':'original','labels':F.labels()} for t in spec['opportunitiesMs']+[180000]]
    decisions=[];choices=[];raw_decisions=[];coverage=[]
    reward={'kind':'task-reward','goal':goal,'localIndex':0,'atMs':180000,'completionOutcome':1,'effort':0,'interruption':0}
    terminal={'kind':'goal-terminal','goal':goal,'localIndex':1,'atMs':180000}
    for i in range(6):
        at=points[i]['asOfMs'];through=points[i+1]['asOfMs'];last=i==5
        interval={'status':'known','throughMs':through,'coverageRef':'coverage-'+str(i),'terminal':last,
                  'terminalRef':'world-1' if last else None,'rewards':[] if not last else [
                    {'ref':'world-0','atMs':start+180000,'completionOutcome':1,'effort':0,'interruption':0}]}
        d={'id':'d'+str(i),'pointIndex':i,'goal':goal,'option':'SILENT','selectionRef':'raw-evidence.json:decisions:'+str(i),
           'actionRef':None,'execution':'confirmed','rewardInterval':interval};decisions.append(d)
        choices.append({'id':d['id'],'atMs':at,'eventCut':0,'goal':goal,'option':'SILENT','actionRef':None,
                        'execution':'confirmed','worldKnown':True,'worldStart':0})
        trace={'mask':{o:True for o in A.OPTIONS},'seed':11,'selection':{'status':'SELECTED','selected':{'option':'SILENT'}},
            'affect':{'source':'network','weightsSha256':PIN,'fallback':None,'usePredictedModulation':False},
            'actionValue':{'source':'learned-option-value','weightsSha256':PIN,'goal':goal,'asOfMs':at}}
        result={'kind':'SELECTED','option':'SILENT','observation':{'selectedOption':'SILENT','execution':{'status':'COMPLETED_NO_OUTPUT'},
                'diagnostic':{'semantics':'COGNITIVE_CYCLE_DIAGNOSTIC_V2','status':'AVAILABLE','decision':trace}}}
        raw_decisions.append({'id':d['id'],'atMs':at,'result':result})
        coverage.append({'recordRef':interval['coverageRef'],'known':True,'startMs':at,'throughMs':through,
                         'fromWorldIndex':0,'toWorldIndex':2 if last else 0})
    scene={'sceneId':sid,'familyId':fid,'task':'effort-conflict','startMs':start,'endMs':start+180000,
           'events':[],'points':points,'decisions':decisions}
    world={'spec':spec,'policy':mode,'continuousEpisode':True,'choices':choices,'emissions':[reward,terminal]}
    task={'source':'CONTROLLED_SYNTHETIC_TASK','allReturnsKnown':True,**P.recompute_task(world),
        'nativeCalls':6,'actualSends':0,'unknownDecisions':0,'choiceCounts':{'SILENT':6,'SPEAK':0,'ASK':0}}
    raw={'completed':True,'captureErrors':[],'closeErrors':[],'processId':'synthetic-process','model':'SCRIPTED_RAW_NOT_A_MODEL',
         'arm':'n2','decisions':raw_decisions,'arrivals':[]}
    sub=root/sid;sub.mkdir()
    for name,value in [('action-value.scene.json',scene),('world-evidence.json',world),('task-metrics.json',task),
        ('raw-evidence.json',raw),('world-coverage.json',coverage),('n2.scene.json',{'events':[]})]:A.write_json(sub/name,value)
    names=['scenario.json','raw-evidence.json','journal.json','label-input.json','labels-detailed.json','n1.scene.json','n1.audit.json','n2.scene.json']
    for name in names:
        if not (sub/name).exists():A.write_json(sub/name,{'synthetic':True})
    native={'schema':'controlled-native-loop-result/1','sceneId':sid,'familyId':fid,'processId':'synthetic-process','arm':'n2','nativeCalls':6,'opportunities':6,'actualSends':0,
            'actualPlaybackStarts':0,'admittedReceipts':0,'guardRejected':0,'files':{n:A.sha256(sub/n) for n in names}}
    A.write_json(sub/'result.json',native)
    A.write_json(root/'dev-world-specs.json',[spec])
    A.write_json(root/'collection-result.json',{'completed':True,'failure':None,'mode':mode,'split':'dev','testOpened':False,
        'measurementProfile':U.PROFILE,'sourceVersions':F.VERSIONS,'sourcePins':{name:A.sha256(U.ROOT/name) for name in P.COLLECTOR_SOURCES},'bundleSha256':PIN,'seed':101,
        'arm':'MC','inputUnits':None,'totalScenes':1,'results':[{'sceneId':sid,'familyId':fid,'task':'effort-conflict',**task}]})
    record={'fit':{'seed':101,'inputUnits':None,'native':{'bundleSha256':PIN,'backbone':{'weightsSha256':PIN},'value':{'weightsSha256':PIN}}}}
    return spec,record


class PosttrainMechanics(unittest.TestCase):
    def setUp(self):
        self.guards=[]
        for name in ('torch.Tensor.backward','torch.autograd.backward','torch.optim.Adam.step'):
            p=patch(name,side_effect=AssertionError('NO_LOCAL_OPTIMIZER'));p.start();self.guards.append(p)
    def tearDown(self):
        for p in reversed(self.guards):p.stop()

    def test_exact_ten_fits_and_original_budget(self):
        train,cold=metadata();self.assertEqual(len(P.validate_training(train,cold)),10)
        for change in ('missing','duplicate','budget','profile','cold','pair','epochs'):
            a,b=copy.deepcopy((train,cold))
            if change=='missing':a['fits'].pop()
            elif change=='duplicate':a['fits'][-1]=a['fits'][0]
            elif change=='budget':a['fits'][0]['counters']['updates']=95
            elif change=='profile':a['fits'][0]['inputUnits']='physical-units-v1'
            elif change=='cold':b['fits'][0]['byteExact']=False
            elif change=='pair':a['fits'][1]['initialParameterSha256']='b'*64
            else:a['fits'][0]['epochs'][-1]['updates']=97
            with self.subTest(change=change),self.assertRaises((ValueError,KeyError)):P.validate_training(a,b)

    def test_causal_cut_and_goal_only_at_actual_decision(self):
        scene=F.validate(F.fixture());value=P.trace_input(scene,first_only=True)
        self.assertEqual(len(value['events']),2);self.assertEqual(len(value['points']),3)
        self.assertIsNone(value['points'][0]['goal']);self.assertEqual(value['points'][-1]['goal'],F.GOAL)
        self.assertNotIn('labels',json.dumps(value));self.assertNotIn('reward',json.dumps(value))
        changed=copy.deepcopy(scene);changed['events'][2]['groups']['B12']['values'][0]=999
        changed['decisions'][1]['goal']['values'][0]=-1
        self.assertEqual(value,P.trace_input(changed,first_only=True))

    def test_parity_does_not_zip_away_missing_rows_or_accept_nan(self):
        row={'atMs':0,'hidden':[[.2]],'predictions':[.5],'utilities':None}
        self.assertEqual(P.compare_rows([row],[row],1e-10),0)
        for other in ([],[{**row,'hidden':[[.2,.3]]}],[{**row,'hidden':[[float('nan')]]}],[{**row,'utilities':[0]}],[{**row,'atMs':1}]):
            with self.assertRaises(ValueError):P.compare_rows([row],other,1e-10)

    def test_history_contrast_is_within_goal_action_not_raw_class_mean(self):
        rows=[]
        for action in ('SPEAK','ASK','SILENT'):
            for h in (-1,1):rows.append({'familyId':'family','goal':1,'action':action,'history':h,'predicted':h*.2,
                'target':h*.5,'baseline':0,'hidden':[.999 if h==1 else .2]})
        result=P.q_metrics(rows)
        self.assertAlmostEqual(result['firstQMuMse'],.09);self.assertAlmostEqual(result['historyContrastMse'],.36)
        self.assertEqual(result['firstHiddenAbsGe099Fraction'],.5)
        with self.assertRaisesRegex(ValueError,'MISSING_HISTORY'):P.q_metrics(rows[:-1])
        with self.assertRaisesRegex(ValueError,'DUPLICATE_HISTORY'):P.q_metrics(rows+[rows[0]])

    def test_all_four_frozen_gates_remain_separate(self):
        q,b=gates_fixture();self.assertEqual(P.frozen_gates(q,b,0)['frozenGate'],'PASS')
        b[101]['units']['greedy']=-1
        result=P.frozen_gates(q,b,0)
        self.assertEqual(result['frozenGate'],'FAIL');self.assertTrue(result['gates']['single-deviation']['pass'])
        self.assertFalse(result['gates']['greedy']['pass'])
        q,b=gates_fixture()
        for seed in U.SEEDS[:2]:q[seed]['units']['historyContrastMse']=.2
        self.assertFalse(P.frozen_gates(q,b,0)['gates']['historyContrast']['pass'])

    def test_one_bad_seed_and_tied_behavior_cannot_pass(self):
        q,b=gates_fixture();q[503]['units']['firstQMuMse']=.21
        self.assertFalse(P.frozen_gates(q,b,0)['gates']['firstQMu']['pass'])
        q,b=gates_fixture()
        for seed in U.SEEDS:b[seed]['units']['single-deviation']=.1
        self.assertFalse(P.frozen_gates(q,b,0)['gates']['single-deviation']['pass'])
        del q[503]
        with self.assertRaisesRegex(ValueError,'GATE_SEEDS'):P.frozen_gates(q,b,0)

    def test_plan_does_not_open_test_or_launch_any_child(self):
        records={(a,s):{'fit':{'arm':a,'seed':s,'native':{'bundleSha256':PIN}},'native':Path('synthetic')/f'{a}-{s}'} for a in U.ARMS for s in U.SEEDS}
        args=SimpleNamespace(collections_root=str(directory()),node='node',loader=None,python='python',edge_source='synthetic-source',max_seconds=600)
        with (patch.object(P,'bind',return_value=({}, {},records,{})),patch.object(P.W,'worlds',side_effect=AssertionError('TEST_NOT_OPEN')),
              patch.object(P.subprocess,'Popen',side_effect=AssertionError('NO_CHILD'))):
            result=P.collector_plan(args,directory())
        self.assertEqual((len(result['commands']),result['referenceNativeCalls'],result['policyNativeCalls'],result['totalNativeCalls']),(41,288,2880,3168))
        self.assertFalse(result['testOpened']);self.assertEqual(result['status'],'PLANNED_NOT_EXECUTED')

    def test_factual_collection_is_read_and_counterfactual_is_not_return(self):
        root=directory();spec,record=collection_fixture(root)
        with patch.object(P.W,'worlds',return_value=[spec]):
            rows,_=P.collection(root,'dev','greedy',F.MANIFEST,record)
        self.assertEqual(rows[0]['metrics']['undiscountedNetReturn'],1)
        self.assertEqual(len(rows[0]['decisions']),6)
        self.assertEqual(rows[0]['decisions'][0]['diagnostic']['actionValue']['weightsSha256'],PIN)

    def test_nested_v2_trace_ignores_top_level_decoy(self):
        root=directory();spec,record=collection_fixture(root);sub=root/spec['sceneId']
        path=sub/'raw-evidence.json';raw=A.strict_json(path);result=raw['decisions'][0]['result']
        self.assertNotIn('diagnostic',result)
        result['diagnostic']=copy.deepcopy(result['observation']['diagnostic'])
        result['diagnostic']['decision']['mask']['SILENT']=False
        path.write_text(json.dumps(raw),encoding='utf8');native=A.strict_json(sub/'result.json')
        native['files']['raw-evidence.json']=A.sha256(path);(sub/'result.json').write_text(json.dumps(native),encoding='utf8')
        with patch.object(P.W,'worlds',return_value=[spec]):
            rows,_=P.collection(root,'dev','greedy',F.MANIFEST,record)
        self.assertTrue(rows[0]['decisions'][0]['diagnostic']['mask']['SILENT'])

    def test_top_level_or_unavailable_diagnostic_is_not_actual_trace(self):
        for change in ('top-level-only','semantics','status'):
            root=directory();spec,record=collection_fixture(root);sub=root/spec['sceneId']
            path=sub/'raw-evidence.json';raw=A.strict_json(path);result=raw['decisions'][0]['result']
            for witness in raw['decisions']:
                r=witness['result'];r['diagnostic']=copy.deepcopy(r['observation']['diagnostic'])
            if change=='top-level-only':del result['observation']['diagnostic']
            elif change=='semantics':result['observation']['diagnostic']['semantics']='COGNITIVE_CYCLE_DIAGNOSTIC_V1'
            else:result['observation']['diagnostic']['status']='UNAVAILABLE'
            path.write_text(json.dumps(raw),encoding='utf8');native=A.strict_json(sub/'result.json')
            native['files']['raw-evidence.json']=A.sha256(path);(sub/'result.json').write_text(json.dumps(native),encoding='utf8')
            with self.subTest(change=change),patch.object(P.W,'worlds',return_value=[spec]),self.assertRaisesRegex(ValueError,'ACTUAL_TRACE'):
                P.collection(root,'dev','greedy',F.MANIFEST,record)

    def test_scene_reward_edit_cannot_override_actual_world_feedback(self):
        root=directory();spec,record=collection_fixture(root);path=root/spec['sceneId']/'action-value.scene.json';scene=A.strict_json(path)
        scene['decisions'][-1]['rewardInterval']['rewards'][0]['completionOutcome']=-1
        path.write_text(json.dumps(scene),encoding='utf8')
        with patch.object(P.W,'worlds',return_value=[spec]),self.assertRaisesRegex(ValueError,'FACTUAL_REWARD_BINDING'):
            P.collection(root,'dev','greedy',F.MANIFEST,record)

    def test_actual_bundle_or_receipt_missing_never_becomes_behavior_pass(self):
        for what in ('bundle','receipt','unknown','source'):
            root=directory();spec,record=collection_fixture(root)
            if what=='bundle':record['fit']['native']['bundleSha256']='b'*64
            elif what=='source':
                p=root/'collection-result.json';data=A.strict_json(p);data['sourcePins'].pop(P.COLLECTOR_SOURCES[0]);p.write_text(json.dumps(data),encoding='utf8')
            elif what=='receipt':
                p=root/spec['sceneId']/'result.json';data=A.strict_json(p);data['admittedReceipts']=1;p.write_text(json.dumps(data),encoding='utf8')
            else:
                p=root/spec['sceneId']/'task-metrics.json';data=A.strict_json(p);data['allReturnsKnown']=False;p.write_text(json.dumps(data),encoding='utf8')
            with self.subTest(what=what),patch.object(P.W,'worlds',return_value=[spec]),self.assertRaises(ValueError):P.collection(root,'dev','greedy',F.MANIFEST,record)

    @unittest.skipUnless(os.environ.get('INPUT_UNITS_POSTTRAIN_NODE'),'explicit CPU Node parity not requested')
    def test_original_native_cli_with_both_untrained_profiles(self):
        root=directory();scene=F.validate(F.fixture());source=P.trace_input(scene)
        for arm in U.ARMS:
            torch.manual_seed(55);model=A.ActionValueNetwork(U.model_config(F.MANIFEST,arm),'MC').eval()
            dest=root/arm;dest.mkdir();checkpoint=dest/'synthetic-untrained.pt'
            A.save_checkpoint(checkpoint,model,55,0)
            native=A.export_checkpoint(dest/'native',checkpoint,A.sha256(checkpoint),A.parameter_pin(model))
            path=dest/'input.json';A.write_json(path,source)
            got=P.node_parity(os.environ['INPUT_UNITS_POSTTRAIN_NODE'],os.environ.get('INPUT_UNITS_POSTTRAIN_LOADER'),
                dest/'native',native['bundleSha256'],path,dest/'ts.json',dest/'node')
            for dtype,tol in ((torch.float64,1e-10),(torch.float32,2e-5)):
                backbone,value,_=A.load_bundle(dest/'native',native['bundleSha256'],dtype)
                want=A.forward_records(backbone,value,source['startMs'],source['events'],source['points'])
                self.assertLessEqual(P.compare_rows(got,want,tol),tol)
            self.assertEqual(native['updates'],0)
            self.assertTrue(A.strict_json(dest/'node.process.json')['naturalExit'])

if __name__=='__main__':
    print('SYNTHETIC_TEST_PID='+str(os.getpid()),flush=True)
    unittest.main(verbosity=2)
