"""Pure validator counterexamples, not native results or additional study scenes."""
import copy
import importlib.util
from pathlib import Path
import sys
import unittest
spec=importlib.util.spec_from_file_location('_postwake_qualify',Path(__file__).with_name('qualify.py'))
Q=importlib.util.module_from_spec(spec);spec.loader.exec_module(Q)

def input_fixture():
    event={'recordRef':'p0','arrivalMs':1000,'externalStimulus':False,'groups':{'P16':{
      'sourceVersion':'core-physiology/1','values':[.2,.8]+[0]*14,'mask':[True]*16,'ageMs':0,
      'measurement':{'sourceEpoch':'owner-one','sampleSeq':1}}}}
    scene={'startMs':0,'anchorMs':1000,'events':[event],'anchor':{'traceRef':'call-1','eventCut':1,
      'context':{'goal':None,'candidates':[{'option':a,'act':'ENTER_SLEEP' if a=='ACT' else None} for a in Q.ACTIONS]}}}
    native={'calls':[{'recordRef':'call-1','result':{'observation':{'diagnostic':{'decision':{'mask':{a:True for a in Q.ACTIONS}}}}}}]}
    return scene,native

class Checks(unittest.TestCase):
    def test_no_model_import(self): self.assertNotIn('torch',sys.modules)
    def test_matching_ignores_only_opaque_epoch_and_requested_F_values(self):
        a,n=input_fixture();b=copy.deepcopy(a);b['events'][0]['groups']['P16']['measurement']['sourceEpoch']='other-owner'
        self.assertEqual(Q.input_key(a,n),Q.input_key(b,n))
        b['events'][0]['groups']['P16']['values'][1]=.2
        self.assertNotEqual(Q.input_key(a,n),Q.input_key(b,n))
        self.assertEqual(Q.input_key(a,n,remove_fatigue=True),Q.input_key(b,n,remove_fatigue=True))
        for mutate in ('pressure','mask','time','seq'):
            c=copy.deepcopy(b);p=c['events'][0]['groups']['P16']
            if mutate=='pressure':p['values'][0]=.3
            if mutate=='mask':p['mask'][1]=False
            if mutate=='time':c['events'][0]['arrivalMs']+=1
            if mutate=='seq':p['measurement']['sampleSeq']+=1
            self.assertNotEqual(Q.input_key(a,n,remove_fatigue=True),Q.input_key(c,n,remove_fatigue=True))
    def test_four_actions_cannot_be_relabelled_from_one_or_mismatched_prefix(self):
        rows=[]
        for action in Q.ACTIONS:
            s,n=input_fixture();s['spec']={'firstAction':action,'history':'never-slept','initialFatigue':.8}
            rows.append({'scene':s,'native':n,'returns':{'combined':.2 if action=='ACT' else 0}})
        self.assertTrue(Q.compare_group(rows)['qualified'])
        rows[1]['returns']['combined']=None
        self.assertEqual(Q.compare_group(rows)['status'],'UNKNOWN')
        rows[1]['returns']['combined']=.2;rows[1]['scene']['events'][0]['arrivalMs']+=1
        with self.assertRaisesRegex(ValueError,'FIRST_PREFIX_MISMATCH'):Q.compare_group(rows)
    def test_original_continuation_keeps_three_denominator_and_unknown_null(self):
        tasks=[{'goal':{'id':str(i),'revision':1},'releaseRef':'r'+str(i),'releasedAtMs':1000+i*1000,
          'terminalRef':'t'+str(i),'terminalAtMs':2000+i*1000,'status':'not-achieved'} for i in range(3)]
        value={'asOfMs':0,'throughMs':2400000,'coverageStatus':'known','currentGoal':None,'tasks':tasks}
        result=Q.T.continuation_task_target(value)
        self.assertEqual(result['value'],0);self.assertEqual(result['denominator'],3);self.assertEqual(result['includedTasks'],3)
        tasks[1]['status']='unknown'
        self.assertIsNone(Q.T.continuation_task_target(value)['value'])
        tasks[1]['status']='not-achieved';tasks[1]['terminalAtMs']=None;tasks[1]['terminalRef']=None
        with self.assertRaisesRegex(ValueError,'TERMINAL_MISSING'):Q.T.continuation_task_target(value)
    def test_original_physiology_unknown_is_not_a_zero_cost_tail(self):
        value={'asOfMs':0,'throughMs':2400000,'termination':'horizon','segments':[
          {'recordRef':'unknown-tail','fromMs':0,'toMs':2400000,'status':'unknown',
           'awakePressureIntegralMs':None,'activityDutyIntegralMs':None}]}
        result=Q.T.physiology_target(value)
        self.assertEqual(result['status'],'unknown');self.assertIsNone(result['value'])
if __name__=='__main__':unittest.main()
