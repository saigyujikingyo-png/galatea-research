"""Scoring counterexamples only; no heldout files, model calls or optimizer."""
import copy
import importlib.util
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

HERE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('_stw_score_checks',HERE/'score.py')
S=importlib.util.module_from_spec(spec);sys.modules[spec.name]=S;spec.loader.exec_module(S)
R=S.R


def metrics():
    result={}
    for arm in R.ARMS:
        for seed in R.SEEDS:
            result[(arm,seed)]={'worlds':{w:{'meanNetReturn':.2 if arm==R.ARMS[0] else .3} for w in R.TASKS},
                'history':{str(d):{'meanContrast':1.0 if d==1 else .8} for d in R.W.DENSITIES},
                'probes':{k:{'planned':24,'eligible':24,'correct':23,'rate':23/24,'status':'SUPPORTED','excluded':{}}
                          for k in ('goal_set','achieved','not-achieved')}}
    return result


def training():
    config={'schemaVersion':'affect-source-time-write-training-v1','purpose':'synthetic-closed-loop',
            'arms':list(R.ARMS),'seeds':list(R.SEEDS),'training':R.PLAN,'factors':R.FACTORS}
    result={'status':'COMPLETE','plannedFits':4,'plannedUpdates':512,'actualUpdatesThisRun':512,'testOpened':False,'fits':[]}
    cold={'status':'PASS','optimizerUpdates':0,'fits':[]}
    for arm in R.ARMS:
        for seed in R.SEEDS:
            row={'arm':arm,'seed':seed,'state':'COMPLETE','valueArm':'MC','selection':'fixed-terminal','factors':R.FACTORS[arm],
                 'parameterCount':21197,'measurementProfile':R.M.MEASUREMENT_PROFILE,'inputUnits':R.M.INPUT_UNITS,
                 'taskFeedbackProfile':R.M.TASK_FEEDBACK_PROFILE,'writeProfile':R.FACTORS[arm]['writeProfile'],
                 'counters':{'updates':128,'optimizerAttempts':128,'optimizerInflight':False,'sceneExposures':2048,'emptyBatches':0},
                 'epochs':[{'epoch':i,'batches':18 if i<8 else 2,'updates':18*i if i<8 else 128} for i in range(1,9)],
                 'native':{'bundleSha256':'c'*64}}
            for key in ('checkpointSha256','selectedParameterSha256','initialParameterSha256','initialSharedParameterSha256',
                        'initialValueParameterSha256','shuffleOrderSha256'):row[key]='a'*64
            result['fits'].append(row)
            cold['fits'].append({'arm':arm,'seed':seed,'byteExact':True,'files':list(S.NATIVE_FILES),
                'bundleSha256':'c'*64,'checkpointSha256':'a'*64,'selectedParameterSha256':'a'*64})
    return result,config,cold


class ScoreMechanics(unittest.TestCase):
    def test_density_scoring_shares_age_rule_after_exact_physical_checks(self):
        signature={name:{'values':[0.0],'mask':[True],'sourceVersion':'same','sampleSeq':7,
                         'ageAtDecisionMs':0.0} for name in ('B12','D6')}
        rows=[{'spec':{'baseSceneId':'synthetic-only','density':d,'featureOrder':o},
               'traces':[{'option':'SILENT'} for _ in range(6)],
               'scene':{'signature':copy.deepcopy(signature)},
               'producerProof':{'cuts':[{'current':{'sampleEndMs':0},'atMs':i,'frameSha256':'a'*64}
                                        for i in range(6)]}}
              for d in R.W.DENSITIES for o in R.W.ORDERS]
        rows[-1]['scene']['signature']['D6']['ageAtDecisionMs']=1e-6
        with patch.object(R,'current_signature',side_effect=lambda scene,index:scene['signature']):
            got=S.density_equivalence(rows)
            self.assertEqual([r['ageMaxErrorMs'] for r in got],[1e-6]*6)
            rows[-1]['scene']['signature']['D6']['ageAtDecisionMs']=1.00000001e-6
            with self.assertRaisesRegex(ValueError,'CURRENT_DENSITY_MISMATCH'):S.density_equivalence(rows)
        rows[-1]['producerProof']['cuts'][0]['current']['sampleEndMs']=1
        with patch.object(R,'current_signature',side_effect=AssertionError('AGE_CHECK_TOO_EARLY')):
            with self.assertRaisesRegex(ValueError,'PHYSICAL_PREFIX_MISMATCH'):S.density_equivalence(rows)

    def test_all_gates_require_each_seed_and_world_without_pooled_rescue(self):
        rows=metrics();self.assertEqual(S.frozen_gates(rows)['qualityGate'],'PASS')
        rows[(R.ARMS[1],R.SEEDS[0])]['worlds']['retention-result']['meanNetReturn']=.2
        rows[(R.ARMS[1],R.SEEDS[1])]['worlds']['retention-result']['meanNetReturn']=100
        gate=S.frozen_gates(rows);self.assertEqual(gate['qualityGate'],'FAIL')
        self.assertEqual(len(gate['returnInequalities']),4)

    def test_positive_density_direction_and_exact_point_eight_no_epsilon(self):
        rows=metrics();self.assertTrue(S.frozen_gates(rows)['retentionDensity'][0]['pass'])
        rows[(R.ARMS[1],R.SEEDS[0])]['history']['16']['meanContrast']=.7999999999999999
        self.assertFalse(S.frozen_gates(rows)['retentionDensity'][0]['pass'])
        rows[(R.ARMS[1],R.SEEDS[0])]['history']['1']['meanContrast']=0
        gate=S.frozen_gates(rows)['retentionDensity'][0]
        self.assertEqual(gate['ratios'],{'4':None,'16':None});self.assertFalse(gate['pass'])

    def test_correction_denominators_and_noninferiority_are_per_category(self):
        rows=metrics();target=rows[(R.ARMS[1],R.SEEDS[0])]['probes']['achieved']
        target.update(eligible=0,rate=None,status='NOT_SUPPORTED')
        self.assertEqual(S.frozen_gates(rows)['qualityGate'],'FAIL')
        target.update(eligible=23,rate=1,status='SUPPORTED')
        self.assertEqual(S.frozen_gates(rows)['qualityGate'],'FAIL')
        target.update(eligible=24,rate=22/24)
        self.assertEqual(S.frozen_gates(rows)['qualityGate'],'FAIL')
        rows[(R.ARMS[0],R.SEEDS[0])]['probes']['achieved']['rate']=22/24
        self.assertEqual(S.frozen_gates(rows)['qualityGate'],'PASS')
        target['rate']=21/24;self.assertEqual(S.frozen_gates(rows)['qualityGate'],'FAIL')

    def test_training_terminal_cold_and_exposure_cannot_be_faked_by_total_updates(self):
        result,config,cold=training();self.assertEqual(len(S.validate_training(result,config,cold)),4)
        for kind in ('early','cold','exposure','initial','epoch','write'):
            a,b,c=copy.deepcopy(result),copy.deepcopy(config),copy.deepcopy(cold)
            if kind=='early':a['fits'][0]['selection']='best-dev'
            elif kind=='cold':c['fits'][0]['selectedParameterSha256']='d'*64
            elif kind=='exposure':a['fits'][0]['counters']['sceneExposures']-=1
            elif kind=='initial':a['fits'][0]['initialParameterSha256']='d'*64
            elif kind=='epoch':a['fits'][0]['epochs'][-1]['batches']=1
            else:a['fits'][0]['writeProfile']='source-time-split-v1'
            with self.subTest(kind=kind),self.assertRaises(ValueError):S.validate_training(a,b,c)

    def test_real_nested_q_trace_required_not_top_level_decoy(self):
        goal={'id':'goal','revision':0,'values':[1,1,1,1]};fit={'native':{'backbone':{'weightsSha256':'a'*64},'value':{'weightsSha256':'b'*64}}}
        decision={'id':'choice','option':'SPEAK','goal':goal,'pointIndex':0}
        trace={'mask':{'SPEAK':True},'selection':{'status':'SELECTED','selected':{'option':'SPEAK'}},
            'affect':{'source':'network','fallback':None,'usePredictedModulation':False,'weightsSha256':'a'*64},
            'actionValue':{'source':'learned-option-value','goal':goal,'asOfMs':20,'weightsSha256':'b'*64,
                           'values':{o:0.0 for o in S.OPTIONS}}}
        result={'observation':{'diagnostic':{'semantics':'COGNITIVE_CYCLE_DIAGNOSTIC_V2','status':'AVAILABLE','decision':trace}}}
        self.assertEqual(S.actual_trace(result,decision,20,fit)['q']['SPEAK'],0)
        result['diagnostic']=result['observation'].pop('diagnostic')
        with self.assertRaisesRegex(ValueError,'ACTUAL_TRACE'):S.actual_trace(result,decision,20,fit)

    def test_empty_unknown_and_old_revision_are_not_successes(self):
        out=S.diagnostic_summary([])
        self.assertTrue(all(out[k]['status']=='NOT_SUPPORTED' and out[k]['errorRate'] is None for k in ('achieved','not-achieved','unknown','oldRevision')))
        rows=[{'category':k,'eligible':False,'reason':'UNKNOWN_STATUS','correct':None} for k in ('goal_set','achieved','not-achieved') for _ in range(24)]
        self.assertTrue(all(v['eligible']==0 and v['rate'] is None for v in S.probe_summary(rows).values()))

    def test_probe_time_uses_original_submission_delay_and_no_test_catalog(self):
        for delay in (20000,40000,60000):
            for submit in (20000,40000):
                spec={'probeKind':'achieved','probeSubmitMs':submit,'feedbackDelayMs':delay}
                index=R.W.probe_index(spec);self.assertEqual(R.W.OPPORTUNITIES[index],submit+delay)
                prefix=[R.W.prefix_option(spec,i) for i in range(index)]
                self.assertEqual(prefix.count('SPEAK'),1)
                self.assertEqual(prefix[R.W.OPPORTUNITIES.index(submit)],'SPEAK')
        with patch.object(R.W,'specs',side_effect=AssertionError('SEALED_CATALOG')):
            S.frozen_gates(metrics());S.validate_training(*training())

    def test_goal_probe_needs_actual_admitted_record_before_the_choice(self):
        goal={'id':'synthetic-goal','revision':1,'values':[1,1,1,1]}
        spec={'probeKind':'goal_set','probeSubmitMs':None,'feedbackDelayMs':60000,
              'historyClearanceSign':1,'sceneId':'synthetic-only'}
        record={'arrivalMs':1070000,'currentGoal':goal,'feedback':{'kind':'goal_set','goal':goal}}
        traces=[{'id':f'd{i}','pointIndex':i,'option':'SILENT' if i<3 else 'SPEAK','goal':goal} for i in range(4)]
        row={'spec':spec,'traces':traces,'scene':{'startMs':1000000,
            'events':[{'recordRef':'task-new-goal'}],'points':[{'eventCut':0}]*3+[{'eventCut':1}]},
            'raw':{'taskFeedback':[{'recordRef':'new-goal','result':{'outcome':'ADMITTED','networkInput':'ELIGIBLE','record':record}}]}}
        self.assertTrue(S.probe_row(row)['correct'])
        for kind in ('duplicate','future','different-goal','wrong-prefix'):
            bad=copy.deepcopy(row)
            if kind=='duplicate':bad['raw']['taskFeedback'][0]['result']['outcome']='DUPLICATE'
            elif kind=='future':bad['scene']['points'][3]['eventCut']=0
            elif kind=='different-goal':bad['traces'][3]['goal']={**bad['traces'][3]['goal'],'revision':2}
            else:bad['traces'][0]['option']='ASK'
            with self.subTest(kind=kind):
                if kind=='wrong-prefix':
                    with self.assertRaisesRegex(ValueError,'ACTUAL_COMMON_PREFIX'):S.probe_row(bad)
                else:self.assertFalse(S.probe_row(bad)['eligible'])


if __name__=='__main__':unittest.main()
