"""CPU-only observation preparation tests. No Torch import, optimizer, model or device.
All temporary evidence is retained; callers bind TEMP/TMP/TMPDIR outside the source tree.
"""
from copy import deepcopy
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location('observation_study', HERE/'observation-study.py')
S = importlib.util.module_from_spec(spec)
spec.loader.exec_module(S)
ROOT = HERE.parents[1]


def base_fixture(split='train', family='test-family'):
    events, samples = [], {}
    for i, at in enumerate((1000, 4000, 7000, 10000)):
        ref = 'dense-'+str(i)
        events.append({'recordRef':ref, 'arrivalMs':at, 'externalStimulus':False,
            'groups':{'D6':{'sourceVersion':'synthetic-d6/1', 'values':[float(i)]*6, 'mask':[True]*6, 'ageMs':100.}}})
        samples[ref] = {'sampleStartMs':at-200, 'sampleEndMs':at-100}
    events.insert(1, {'recordRef':'fact-0','arrivalMs':2000,'externalStimulus':True,
        'groups':{'native19':{'sourceVersion':'core-native19/1','values':[0.]*19,'mask':[True]*19,'ageMs':0}}})
    return {'scenario':{'sceneId':family+'-v0','familyId':family,'split':split},
        'scene':{'sceneId':family+'-v0','familyId':family,'startMs':0,'endMs':20000,
                 'events':events,'points':[{'asOfMs':0},{'asOfMs':20000}]}, 'samples':samples}


def labels(value, ref='target'):
    return {h:{'y':value,'status':'known','targetRef':ref if value or h.startswith(('p2','p3')) else None}
            for h in S.HEADS}


class ObservationTests(unittest.TestCase):
    def setUp(self):
        self.base = base_fixture()
        self.pools = {g:[[.25,.75] for _ in range(n)] for g,n in S.GROUP_DIMS.items()}

    def test_stale_and_delayed_first_have_different_physical_identity(self):
        stale, sa = S.transform(self.base, 'stale', self.pools)
        delay, da = S.transform(self.base, 'delay', self.pools)
        sr = next(a for a in sa if a['recordRef']=='dense-2-D6-r0')
        dr = next(a for a in da if a['recordRef']=='dense-2-D6-r0')
        self.assertEqual((sr['sourceSampleRef'],sr['arrivalMs'],sr['repeatedCache']), ('dense-1/D6',7000,True))
        self.assertEqual((dr['sourceSampleRef'],dr['arrivalMs'],dr['delayedFirst']), ('dense-2/D6',11500,True))
        self.assertFalse(dr['repeatedCache'])
        self.assertEqual(next(e for e in stale if e['recordRef']==sr['recordRef'])['groups']['D6']['ageMs'],3100)
        self.assertEqual(next(e for e in delay if e['recordRef']==dr['recordRef'])['groups']['D6']['ageMs'],4600)
        # Newer sample 3 reaches the system before old sample 2's first arrival. No retroactive insertion.
        self.assertLess([e['recordRef'] for e in delay].index('dense-3-D6-r0'), [e['recordRef'] for e in delay].index('dense-2-D6-r0'))

    def test_reporting_cadence_keeps_physical_samples_and_native_events(self):
        uniques, counts = [], []
        native = [e for e in self.base['scene']['events'] if 'native19' in e['groups']]
        for view in ('cadence_slow','clean','cadence_fast'):
            events, audit = S.transform(self.base,view,self.pools)
            uniques.append({a['sourceSampleRef'] for a in audit}); counts.append(len(audit))
            self.assertEqual([e for e in events if 'native19' in e['groups']], native)
            self.assertTrue(all(not e['externalStimulus'] for e in events if 'D6' in e['groups']))
        self.assertEqual(uniques[0],uniques[1]); self.assertEqual(uniques[1],uniques[2])
        self.assertEqual(counts,[4,8,12])

    def test_unknown_age_not_replaced_with_fresh_zero(self):
        self.base['scene']['events'][0]['groups']['D6']['ageMs']=None
        events, _ = S.transform(self.base,'clean',self.pools)
        self.assertIsNone(events[0]['groups']['D6']['ageMs'])
        self.assertIsNone(events[1]['groups']['D6']['ageMs'])

    def test_same_time_order_is_stable_and_inputs_not_mutated(self):
        original = deepcopy(self.base)
        self.base['scene']['events'][1]['arrivalMs']=1500  # Same time as first repeated D observation.
        before = deepcopy(self.base)
        events, _ = S.transform(self.base,'clean',self.pools)
        self.assertEqual([e['recordRef'] for e in events if e['arrivalMs']==1500],['dense-0-D6-r1','fact-0'])
        self.assertEqual(self.base,before); self.assertNotEqual(original,before)

    def test_noise_is_frozen_per_physical_sample_not_each_repeat(self):
        events,_=S.transform(self.base,'noise',self.pools)
        dense=[e for e in events if e['recordRef'].startswith('dense-0')]
        self.assertEqual(dense[0]['groups']['D6']['values'],dense[1]['groups']['D6']['values'])
        self.assertEqual(dense[1]['groups']['D6']['ageMs']-dense[0]['groups']['D6']['ageMs'],500)

    def test_missing_mechanism_does_not_depend_on_prior_input_mask(self):
        a={'values':[.4]*6,'mask':[True]*6,'ageMs':4,'sourceVersion':'d'}
        b=deepcopy(a); b['mask'][0]=False; b['values'][0]=0
        x=S.corrupt_group(a,'D6','missing',S.seeded('fixed'),self.pools)
        y=S.corrupt_group(b,'D6','missing',S.seeded('fixed'),self.pools)
        self.assertEqual(x['mask'][1:],y['mask'][1:])
        self.assertEqual(x['values'][1:],y['values'][1:])

    def test_irrelevant_pool_uses_train_only_no_dev_extremes(self):
        dev=base_fixture('dev','dev-family')
        for e in dev['scene']['events']:
            if 'D6' in e['groups']: e['groups']['D6']['values']=[999.]*6
        pools=S.train_marginals([self.base,dev])
        self.assertEqual(pools['D6'][0],[0.,1.,2.,3.]); self.assertNotIn(999,pools['D6'][0])
        a,_=S.transform(self.base,'irrelevant',pools)
        self.assertTrue(all(v in pools['D6'][i] for e in a if 'D6' in e['groups']
                            for i,v in enumerate(e['groups']['D6']['values'])))

    def test_common_grid_and_mask_removal_keep_labels_times_and_record_counts(self):
        views={v:S.transform(self.base,v,self.pools)[0] for v in S.VIEWS}
        grid=S.common_grid(self.base,views)
        detailed=[{'asOfMs':t,'labels':labels(int(i%2))} for i,t in enumerate(grid)]
        for view,events in views.items():
            full=S.numeric_scene(self.base,view,events,detailed)
            masked=S.numeric_scene(self.base,view,events,detailed,True)
            self.assertEqual(full['points'],masked['points'])
            self.assertEqual([e['arrivalMs'] for e in full['events']],[e['arrivalMs'] for e in masked['events']])
            self.assertEqual([p['asOfMs'] for p in full['points']],grid)
            for e in masked['events']:
                self.assertEqual(set(e),{'recordRef','arrivalMs','externalStimulus','groups'})
                if 'D6' in e['groups']:
                    self.assertEqual(e['groups']['D6']['values'],[0.]*6)
                    self.assertEqual(e['groups']['D6']['mask'],[False]*6)
                    self.assertIsNone(e['groups']['D6']['ageMs'])
        self.assertLess(len(grid),256)

    def test_grid_limit_is_measured_not_assumed(self):
        self.base['scene']['points']=[{'asOfMs':i} for i in range(256)]
        with self.assertRaisesRegex(ValueError,'COMMON_GRID_LIMIT'): S.common_grid(self.base,{})

    def test_macro_prior_not_point_weighted_and_unknown_not_negative(self):
        scenes=[{'sceneId':'a--clean','points':[{'labels':labels(1)}]},
                {'sceneId':'b--clean','points':[{'labels':labels(0)} for _ in range(9)]}]
        result=S.support(scenes)
        self.assertEqual(result['p1_30']['sceneMacroPrior'],.5)
        scenes[1]['points'][0]['labels']['p1_30']={'y':None,'status':'unexposed','targetRef':None}
        result=S.support(scenes)
        self.assertEqual(result['p1_30']['negative'],8); self.assertEqual(result['p1_30']['unexposed'],1)
        bad=deepcopy(scenes); bad[1]['points'][0]['labels']['p1_30']['y']=0
        with self.assertRaisesRegex(ValueError,'UNKNOWN_NOT_NEGATIVE'): S.support(bad)

    def test_qualification_missing_class_is_not_ready(self):
        rows=[]
        for split in ('train','dev'):
            for view in S.VIEWS:
                rows.append(({'sceneId':split+'--'+view,'points':[{'labels':labels(1)}]}, {'split':split,'view':view}))
        result=S.qualification(rows)
        self.assertEqual(result['status'],'NOT_READY')
        self.assertIn('train/stale/p2_30:MISSING_CLASS',result['reasons'])
        # Views are not independent target counts.
        self.assertEqual(S.support([s for s,m in rows if m['split']=='train'])['p2_30']['uniqueTargets'],1)

    def test_real_label_helper_unknown_exposure_and_split_queries(self):
        input={'sceneId':'empty','familyId':'empty-family','source':{'kind':'controlled-synthetic','recordRef':'source'},
            'start':{'recordRef':'start','processId':'process','affectSession':{'startMs':1000,'timeBasis':'CORE_MONOTONIC_MS'}},
            'endMs':421000,'records':[],'commands':[],'playbacks':[],'attempts':[],'receipts':[],
            'coverage':[{'recordRef':'capture','startMs':1000,'endMs':421000}],'insertedQuiet':[]}
        combined=S.label_grids(ROOT,[{'input':input,'times':[31000,41000]}])[0]
        separate=S.label_grids(ROOT,[{'input':input,'times':[31000]},{'input':input,'times':[41000]}])
        self.assertEqual(combined,[separate[0][0],separate[1][0]])
        self.assertEqual(combined[0]['labels']['p1_30']['y'],0)
        self.assertEqual(combined[0]['labels']['p2_30']['status'],'unexposed')
        self.assertIsNone(combined[0]['labels']['p3_next']['y'])

    def test_plan_budget_and_shared_sources(self):
        plan=S.training_plan(ROOT,{})
        self.assertEqual(plan['expectedUpdates'],1024)
        self.assertEqual(plan['training']['maxEpochs']*128//16,128)
        self.assertEqual(plan['trainableParameters']['learned']-plan['trainableParameters']['fixed'],332)
        self.assertEqual(plan['seeds'],[11,22])
        self.assertEqual(set(plan['sourceSha256']),set(S.SOURCE_PATHS))

    def test_full_prepare_emits_not_ready_for_unexposed_labels(self):
        # Explicit file-boundary stub, not a claim of actual Host execution.
        root=Path(tempfile.mkdtemp(prefix='observation-prepare-stub-'))
        collection=root/'collection'; collection.mkdir()
        scenarios=[]; receipts=[]
        for split,n in (('train',8),('dev',4)):
            for f in range(n):
                for variant in (0,1):
                    family='stub-'+split+'-'+str(f); sid=family+'-v'+str(variant)
                    scenario={'sceneId':sid,'familyId':family,'split':split,'startMs':S.START,'endMs':S.START+S.DURATION,
                              'schedule':[{'id':'b-4','atMs':S.START+2000,'groups':{}}]}
                    scenarios.append(scenario)
                    groups={g:{'sourceVersion':'synthetic-'+g+'/1','values':[.5]*d,'mask':[True]*d,'ageMs':100}
                            for g,d in S.GROUP_DIMS.items()}
                    scene={'sceneId':sid,'familyId':family,'startMs':S.START,'endMs':S.START+S.DURATION,
                        'events':[{'recordRef':'dense-1','arrivalMs':S.START+2000,'externalStimulus':False,'groups':groups}],
                        'points':[{'asOfMs':S.START+2000}]}
                    label_input={'sceneId':sid,'familyId':family,'source':{'kind':'controlled-synthetic','recordRef':'stub'},
                        'start':{'recordRef':'start','processId':'stub-process','affectSession':{'startMs':S.START,'timeBasis':'CORE_MONOTONIC_MS'}},
                        'endMs':S.START+S.DURATION,'records':[],'commands':[],'playbacks':[],'attempts':[],'receipts':[],
                        'coverage':[{'recordRef':'capture','startMs':S.START,'endMs':S.START+S.DURATION}],'insertedQuiet':[]}
                    files={name:{} for name in S.COLLECTOR_FILES}
                    files.update({'scenario.json':scenario,'n2.scene.json':scene,'label-input.json':label_input,
                        'raw-evidence.json':{'completed':True,'captureErrors':[],'closeErrors':[],'arm':'neutral',
                            'model':'SCRIPTED_RAW_NOT_A_MODEL','tokenizer':'SYNTHETIC_MESSAGE_COUNT_NOT_A_TOKENIZER'},
                        'journal.json':{'records':[{'stream':'events','value':{'event':'affect_features','ref':{'seq':1},
                            'record':{'t_start':S.START/1000,'t_end':(S.START+1900)/1000}}}]}})
                    hashes={name:S.write_json(collection/sid/name,value) for name,value in files.items()}
                    receipt={'schema':'controlled-native-loop-result/1','sceneId':sid,'familyId':family,'split':split,
                             'arm':'neutral','retainedAfterEnd':0,'files':hashes}
                    S.write_json(collection/sid/'result.json',receipt); receipts.append(receipt)
        sha=S.write_json(root/'scenarios.json',scenarios)
        S.write_json(root/'provenance.json',{'schema':S.SCHEMA,'generatorSha256':S.digest(S.__file__),
                                           'scenariosSha256':sha,'testOpened':False})
        S.write_json(collection/'INDEX.json',{'arm':'neutral','weightsSha256':None,'noModelOrTokenizer':True,
                                            'noTraining':True,'scenariosSha256':sha})
        S.write_json(collection/'results.json',receipts)
        report=S.prepare(root/'scenarios.json',root/'provenance.json',collection,root/'prepared',ROOT)
        self.assertEqual(report['status'],'NOT_READY')
        self.assertEqual(report['expandedScenes'],{'train':128,'dev':64})
        self.assertEqual(report['maximumPoints'],3)
        self.assertTrue(all(v is None for h,v in report['trainPriors'].items() if h.startswith(('p2','p3'))))
        self.assertEqual(S.read_json(root/'prepared/training-plan.json')['status'],'NOT_READY')
        for mode in ('full','maskBD'):
            manifest=S.read_json(root/'prepared'/mode/'manifest.json')
            self.assertEqual(len(manifest['scenes']),192)
            for entry in manifest['scenes']:
                self.assertEqual(S.digest(root/'prepared'/mode/entry['path']),entry['sha256'])
        # No silent read of corrupt original evidence, even if the other hashes match.
        corrupt=collection/scenarios[0]['sceneId']/'n2.scene.json'
        corrupt.write_bytes(corrupt.read_bytes()+b' ')
        with self.assertRaisesRegex(ValueError,'COLLECTION_HASH'):
            S.load_collection(collection,scenarios,sha)
        print('RETAINED_PREPARE_STUB:',root)

    @unittest.skipUnless(os.environ.get('OBSERVATION_EDGE_SOURCE'),'Explicit source-only DSP path not provided')
    def test_actual_dsp_generation_matches_current_observation_and_split(self):
        out=Path(tempfile.mkdtemp(prefix='observation-generate-'))/'generated'
        receipt=S.generate(os.environ['OBSERVATION_EDGE_SOURCE'],out)
        values=S.read_json(out/'scenarios.json')
        self.assertEqual((receipt['trainBaseScenes'],receipt['devBaseScenes']),(16,8))
        self.assertEqual(len(values),24)
        self.assertEqual({s['familyId'] for s in values if s['split']=='train'} & {s['familyId'] for s in values if s['split']=='dev'},set())
        self.assertEqual(next(r for r in values[0]['schedule'] if r['id']=='b-4'),next(r for r in values[1]['schedule'] if r['id']=='b-4'))
        self.assertNotEqual(next(r for r in values[0]['schedule'] if r['id']=='b-0')['groups'],next(r for r in values[1]['schedule'] if r['id']=='b-0')['groups'])
        for s in values:
            self.assertEqual([r['outcome']['dispatch'] for r in s['schedule'] if r['kind']=='decide'],
                             ['not_sent','handed_over','not_sent','handed_over'])
            self.assertTrue(all(r['sampleEndMs']<=r['atMs'] for r in s['schedule'] if 'sampleEndMs' in r))
            self.assertTrue(all(r['turn']['endProbability']==.5 for r in s['schedule'] if r['kind']=='heard'))
        print('RETAINED_DSP_FIXTURE:',out)


if __name__=='__main__':
    unittest.main(verbosity=2)
