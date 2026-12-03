"""CPU mechanics: real forward/packing, no backward, optimizer or sealed catalog."""
from __future__ import annotations
import copy
import importlib.util
from pathlib import Path
import sys
import unittest
from unittest.mock import patch
import torch

HERE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('_stw_training_checks',HERE/'train.py')
R=importlib.util.module_from_spec(spec);sys.modules[spec.name]=R;spec.loader.exec_module(R)
spec=importlib.util.spec_from_file_location('_stw_original_fixture',HERE.parent/'affect-task-feedback-1/test_train.py')
F=importlib.util.module_from_spec(spec);sys.modules[spec.name]=F;spec.loader.exec_module(F)


def dense(ref,at,seq):
    return {'recordRef':ref,'arrivalMs':at,'externalStimulus':False,'groups':{'D6':{
        'sourceVersion':F.VERSIONS['D6'],'values':[.3]*6,'mask':[True]*6,'ageMs':0,
        'measurement':{'sourceEpoch':'synthetic-dsp','sampleSeq':seq}}}}


class TrainingMechanics(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.guards=[patch.object(torch.Tensor,'backward',side_effect=AssertionError('NO_BACKWARD')),
                    patch.object(torch.optim.Adam,'step',side_effect=AssertionError('NO_OPTIMIZER'))]
        for guard in cls.guards:guard.start()

    @classmethod
    def tearDownClass(cls):
        for guard in reversed(cls.guards):guard.stop()

    def test_exact_128_batches_and_all_parameter_paired_initialization(self):
        for seed in R.SEEDS:
            schedule=R.batch_schedule(288,seed)
            self.assertEqual([sum(r['epoch']==e for r in schedule) for e in range(1,9)],[18]*7+[2])
            counts=[sum(i in r['indices'] for r in schedule) for i in range(288)]
            self.assertEqual((counts.count(8),counts.count(7),sum(counts)),(32,256,2048))
            self.assertEqual(schedule,R.batch_schedule(288,seed))
            initial=R.initialization(F.MANIFEST,seed)
            self.assertEqual(initial[R.ARMS[0]],initial[R.ARMS[1]])
            self.assertEqual(initial[R.ARMS[0]]['count'],21197)
        self.assertNotEqual(R.batch_schedule(288,R.SEEDS[0]),R.batch_schedule(288,R.SEEDS[1]))

    def test_causal_cut_and_accepted_only_source_clock(self):
        scene=F.fixture();scene['events']=[dense('d1',10,1),dense('dup',20,1),dense('d2',30,2),F.task('feedback',30,True)]
        # Same physical duplicate has the same measured timestamp, so its age increases.
        scene['events'][1]['groups']['D6']['ageMs']=10
        scene['points']=[{'asOfMs':t,'eventCut':cut,'phase':'original','labels':F.labels()}
                         for t,cut in ((10,1),(20,2),(30,3),(30,4),(40,4))]
        scene['decisions'][0]['pointIndex']=2
        compiled=R.compile_scene(scene,'source-time-split')
        self.assertEqual([len(p['events']) for p in compiled['steps']],[1,0,1,1,0])
        events=[e for p in compiled['steps'] for e in p['events']]
        self.assertEqual([e['sourceDt'] for e in events],[0,5,0])
        self.assertEqual([e['sourceInitial'] for e in events],[True,False,True])
        self.assertEqual(set(compiled['steps'][2]['events'][0]['groups']),{'D6'})
        self.assertEqual(set(compiled['steps'][3]['events'][0]['groups']),{'T15'})
        self.assertEqual(compiled['steps'][-1]['events'],[])
        original=R.compile_scene(scene)
        self.assertNotIn('writeProfile',original)
        self.assertFalse(any('sourceDt' in e for p in original['steps'] for e in p['events']))

    def test_batch_and_direct_forward_match_with_actual_source_time_profile(self):
        scene=F.fixture();scene['events'].insert(2,dense('d',15,1))
        scene['points'][2]['eventCut']=scene['points'][3]['eventCut']=4
        R.validate_scene(scene,{k:scene[k] for k in ('sceneId','familyId','task')},F.MANIFEST)
        points=[{'atMs':p['asOfMs'],'eventCut':p['eventCut'],'goal':F.GOAL} for p in scene['points']]
        for arm in R.ARMS:
            torch.manual_seed(31);model=R.A.ActionValueNetwork(R.model_config(F.MANIFEST,arm),'MC').double()
            batch=R.T.pack_batch([R.compile_scene(scene,arm)],dtype=torch.float64)
            with torch.no_grad():
                chunks=list(model.chunks(batch));logits,values=chunks[0][1:]
                direct=R.A.forward_records(model.backbone,model.value,scene['startMs'],
                    [{k:v for k,v in e.items() if k!='recordRef'} for e in scene['events']],points)
            for i,row in enumerate(direct):
                self.assertTrue(torch.allclose(torch.sigmoid(logits[0,i]),torch.tensor(row['predictions'],dtype=torch.float64),atol=1e-14,rtol=0))
            self.assertTrue(torch.allclose(values[0,2],torch.tensor(direct[2]['utilities'],dtype=torch.float64),atol=1e-14,rtol=0))

    def test_reward_changes_targets_only_and_unknown_stays_masked(self):
        a=F.fixture();b=copy.deepcopy(a);b['decisions'][0]['rewardInterval']['rewards'][0]['completionOutcome']=-1
        ca=R.compile_scene(a,'source-time-split');cb=R.compile_scene(b,'source-time-split')
        self.assertNotEqual(ca['steps'][2]['target']['MC'],cb['steps'][2]['target']['MC'])
        self.assertEqual([p['events'] for p in ca['steps']],[p['events'] for p in cb['steps']])
        b['decisions'][0]['execution']='unknown'
        self.assertIsNone(R.compile_scene(b,'source-time-split')['steps'][2]['target']['MC'])

    def test_test_metadata_rejected_before_any_path_open(self):
        rows=[{**{k:s[k] for k in ('sceneId','familyId','task','split')},'path':s['sceneId']+'/action-value.scene.json','sha256':'a'*64}
              for split in ('train','dev') for s in R.W.specs(split)]
        self.assertEqual(len(R.validate_entries(rows)),360)
        rows[0]['split']='test';rows[0]['path']='sealed/do-not-open.json'
        with patch.object(Path,'read_bytes',side_effect=AssertionError('NO_DATA_READ')):
            with self.assertRaisesRegex(ValueError,'TEST_DATA_FORBIDDEN'):R.validate_entries(rows)

    def test_current_signature_compares_physical_age_not_last_arrival(self):
        a=F.fixture();a['events']=[dense('a',10,1)];a['points'][2]['eventCut']=1
        b=copy.deepcopy(a);b['events'][0]['arrivalMs']=15;b['events'][0]['groups']['D6']['ageMs']=5
        self.assertEqual(R.current_signature(a,0),R.current_signature(b,0))
        self.assertEqual(R.current_signature(a,0)['D6']['sampleSeq'],1)
        b['events'].append(dense('cached',19,1));b['points'][2]['eventCut']=2
        self.assertEqual(R.current_signature(a,0),R.current_signature(b,0))
        b['events'][0]['groups']['D6']['ageMs']=0
        self.assertNotEqual(R.current_signature(a,0),R.current_signature(b,0))

    def test_age_tolerance_is_absolute_finite_and_only_after_exact_other_fields(self):
        left={'D6':{'values':[1.0],'mask':[True],'sourceVersion':'same','sampleSeq':7,'ageAtDecisionMs':0.0}}
        right=copy.deepcopy(left);right['D6']['ageAtDecisionMs']=1e-6
        self.assertTrue(R.current_match(left,right)['matches'])
        self.assertEqual(R.current_match(left,right)['ageMaxErrorMs'],1e-6)
        right['D6']['ageAtDecisionMs']=1.00000001e-6
        self.assertFalse(R.current_match(left,right)['matches'])
        for value in (float('nan'),float('inf'),float('-inf')):
            right['D6']['ageAtDecisionMs']=value
            with self.subTest(value=value),self.assertRaises(ValueError):R.current_match(left,right)
        for key,value in (('sourceVersion','other'),('values',[1.00000000001]),('mask',[False]),('sampleSeq',8)):
            right=copy.deepcopy(left);right['D6'][key]=value
            self.assertFalse(R.current_match(left,right)['matches'])
            self.assertFalse(R.current_match(left,right)['nonAgeExact'])
        right=copy.deepcopy(left);right['D6']['ageAtDecisionMs']=None
        self.assertFalse(R.current_match(left,right)['matches'])
        left['D6']['ageAtDecisionMs']=None
        self.assertTrue(R.current_match(left,right)['matches']);self.assertIsNone(R.current_match(left,right)['ageMaxErrorMs'])
        right['D6'].pop('ageAtDecisionMs')
        with self.assertRaises(KeyError):R.current_match(left,right)

    def test_density_qualification_needs_distinct_fresh_exposure_and_exact_physical_stream(self):
        rows=[{'uniqueD':n,'frameCount':100,'frameSha256':'a'*64,
               'cuts':[{'current':{'B12':{'sampleEndMs':i,'values':[0]}},'frameSha256':'b'*64,
                        'atMs':i,'frameCount':i+1} for i in range(6)]}
              for n in (8,12,20)]
        R.verify_producer_triplet(rows)
        for kind in ('duplicate','frame','sample','count'):
            bad=copy.deepcopy(rows)
            if kind=='duplicate':bad[1]['uniqueD']=bad[0]['uniqueD']
            elif kind=='frame':bad[2]['frameSha256']='c'*64
            elif kind=='sample':bad[2]['cuts'][0]['current']['B12']['sampleEndMs']+=1
            else:bad[2]['cuts'][0]['frameCount']+=1
            with self.subTest(kind=kind),self.assertRaises(ValueError):R.verify_producer_triplet(bad)


if __name__=='__main__':unittest.main()
