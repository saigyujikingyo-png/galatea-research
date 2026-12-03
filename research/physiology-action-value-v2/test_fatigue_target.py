"""Pure target checks plus the actual original TypeScript F owner; no Torch or data."""
from pathlib import Path
import copy,importlib.util,json,math,os,shutil,subprocess,sys,tempfile,unittest
HERE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('_fatigue_targets',HERE/'targets.py')
T=importlib.util.module_from_spec(spec);spec.loader.exec_module(T)
H=T.HORIZON_MS

def example(f=.2):
    return {'asOfMs':0,'throughMs':H,'termination':'horizon','segments':[
      {'recordRef':'synthetic-observation','fromMs':0,'toMs':H,'status':'known',
       'awakePressureIntegralMs':.2*H,'activityDutyIntegralMs':.3*H,'fatigueIntegralMs':f*H}]}

def legacy(value):
    value=copy.deepcopy(value)
    for r in value['segments']:r.pop('fatigueIntegralMs')
    return value

class FatigueTargetTests(unittest.TestCase):
    def test_default_exact_shape_and_explicit_kind_boundary(self):
        self.assertNotIn('torch',sys.modules)
        value=legacy(example());result=T.physiology_target(value)
        self.assertEqual(list(result),['status','value','coverageMs','fullHorizon','termination','knownAwakePressureIntegralMs','knownActivityDutyIntegralMs'])
        r=math.log(2)/T.HALF_LIFE_MS
        self.assertAlmostEqual(result['value'],-.5*(-math.expm1(-r*H))/(r*H)/2,places=15)
        self.assertEqual(result,T.physiology_target(value,kind=T.PHYSIOLOGY_KIND))
        with self.assertRaisesRegex(ValueError,'INTERVAL'):T.physiology_target(example())
        with self.assertRaisesRegex(ValueError,'INTERVAL'):T.physiology_target(value,kind=T.FATIGUE_KIND)
        with self.assertRaisesRegex(ValueError,'KIND'):T.physiology_target(value,kind='unknown')

    def test_identical_S_and_occupation_have_different_value_for_low_and_high_F(self):
        a=T.physiology_target(example(.2),kind=T.FATIGUE_KIND);b=T.physiology_target(example(.8),kind=T.FATIGUE_KIND)
        self.assertEqual(a['kind'],T.FATIGUE_KIND);self.assertEqual(a['fatigueWeight'],1)
        self.assertEqual(a['knownAwakePressureIntegralMs'],b['knownAwakePressureIntegralMs'])
        self.assertEqual(a['knownActivityDutyIntegralMs'],b['knownActivityDutyIntegralMs'])
        self.assertLess(b['value'],a['value']);r=math.log(2)/T.HALF_LIFE_MS
        self.assertAlmostEqual(b['value']-a['value'],-.6*(-math.expm1(-r*H))/(r*H)/2,places=15)

    def test_unknown_F_coverage_and_censoring_never_become_zero_cost(self):
        value=example();value['segments'][0]['fatigueIntegralMs']=None
        result=T.physiology_target(value,kind=T.FATIGUE_KIND);self.assertEqual(result['status'],'unknown');self.assertIsNone(result['value'])
        self.assertGreater(result['knownAwakePressureIntegralMs'],0)
        for bad in (-1,H+1,float('nan'),True):
            value=example(bad/H if type(bad) is not bool else bad);value['segments'][0]['fatigueIntegralMs']=bad
            with self.assertRaisesRegex(ValueError,'NUMBER'):T.physiology_target(value,kind=T.FATIGUE_KIND)
        value=example();row=value['segments'][0];row.update(status='unknown',awakePressureIntegralMs=None,activityDutyIntegralMs=None,fatigueIntegralMs=None)
        self.assertIsNone(T.physiology_target(value,kind=T.FATIGUE_KIND)['value'])
        row['fatigueIntegralMs']=0
        with self.assertRaisesRegex(ValueError,'UNKNOWN'):T.physiology_target(value,kind=T.FATIGUE_KIND)
        value=example();value['termination']='censored';self.assertIsNone(T.physiology_target(value,kind=T.FATIGUE_KIND)['value'])

    def test_mean_discount_retains_constant_rate_additivity_only(self):
        whole=example(.8);split=copy.deepcopy(whole);split['segments']=[]
        for i,(a,b) in enumerate(zip([0,12345,700000],[12345,700000,H])):
            split['segments'].append({'recordRef':str(i),'fromMs':a,'toMs':b,'status':'known',
              'awakePressureIntegralMs':.2*(b-a),'activityDutyIntegralMs':.3*(b-a),'fatigueIntegralMs':.8*(b-a)})
        self.assertAlmostEqual(T.physiology_target(whole,kind=T.FATIGUE_KIND)['value'],T.physiology_target(split,kind=T.FATIGUE_KIND)['value'],places=15)
        # Exponentially changing F uses each recorded interval mean; no claim that its discount is split-invariant.

    def test_original_owner_integrals_flow_to_targets_without_action_rewards(self):
        node=os.environ.get('NODE_EXECUTABLE') or shutil.which('node')
        if node is None:self.skipTest('Node24.16 required for original owner fixture')
        out=Path(tempfile.mkdtemp(prefix='fatigue-owner-target-'))
        (out/'INDEX.md').write_text('Synthetic original owner -> pure target. No model/training/task/old data. All outputs retained.\n')
        script="""
import {createSleepPhysiology,readSleepFatigueIntegralMs} from IMPORT;
const config={wakeTauMs:57600000,sleepTauMs:1800000,circadianPeriodMs:86400000,circadianAmplitude:0,
 sleepThreshold:.7,wakeThreshold:.1,minimumSleepMs:600000,maximumSleepMs:1200000,
 v2:{profile:'PHYSIOLOGY_V2',fatigueWorkTauMs:1800000,fatigueIdleTauMs:28800000,fatigueSleepTauMs:720000,
 criticalPressure:.97,criticalDwellMs:60000,reentryDelayMs:60000,
 stages:{lightMs:300000,deepMs:600000,replayMs:300000},recovery:{light:1,deep:1,replay:1},fatigueCostProfile:'fatigue-integral-v1'}};
const rows={};
for(const [name,f,mode] of [['low',.2,'awake'],['high',.8,'awake'],['restored',.8,'restore'],['held',.8,'hold']]){
 const p=createSleepPhysiology(config,{atMs:0,pressure:.2,circadianPhase:0,v2:{fatigue:f,awakeElapsedMs:0,awakePressureCostSeconds:0,lastSleep:null}},
  {ownerEpoch:name,clockDomain:'synthetic-core-ms'});
 if(mode!=='awake'){p.setSleepState('ENTERING',0);p.setSleepState('ASLEEP',0);if(mode==='hold')p.setRestorationEligible(false,0);}
 const start=p.snapshot(),segments=[],fatigue=[];
 for(let to=10000;to<=2400000;to+=10000){
  if(to===610000&&mode==='restore'){p.setSleepState('WAKING',600000);p.setSleepState('AWAKE',600000);}
  const a=p.snapshot();p.advanceTo(to,{fromMs:to-10000,toMs:to,activityDuty:0,light:null});const b=p.snapshot();
  segments.push({recordRef:name+':'+to,fromMs:to-10000,toMs:to,status:'known',
   awakePressureIntegralMs:(b.v2.awakePressureCostSeconds-a.v2.awakePressureCostSeconds)*1000,
   activityDutyIntegralMs:0,fatigueIntegralMs:readSleepFatigueIntegralMs(a,b)});fatigue.push(b.v2.p16.values[1]);
 }
 rows[name]={input:{asOfMs:0,throughMs:2400000,termination:'horizon',segments},start,end:p.snapshot(),fatigue};
}
process.stdout.write(JSON.stringify(rows));
""".replace('IMPORT',json.dumps((HERE.parent.parent/'src/sleep-physiology.ts').as_uri()))
        with (out/'node.stdout.json').open('x') as stdout,(out/'node.stderr.log').open('x') as stderr:
            run=subprocess.run([node,'--max-old-space-size=128','--input-type=module','-e',script],stdout=stdout,stderr=stderr,text=True,timeout=30)
        self.assertEqual(run.returncode,0,(out/'node.stderr.log').read_text());rows=json.loads((out/'node.stdout.json').read_text())
        values={k:T.physiology_target(v['input'],kind=T.FATIGUE_KIND) for k,v in rows.items()}
        self.assertLess(values['high']['value'],values['low']['value'])
        self.assertEqual(T.physiology_target(legacy(rows['high']['input'])),T.physiology_target(legacy(rows['low']['input'])))
        for a,b in zip(rows['held']['input']['segments'],rows['high']['input']['segments']):
            self.assertAlmostEqual(a['fatigueIntegralMs'],b['fatigueIntegralMs'],places=9)
        self.assertGreater(rows['restored']['fatigue'][0],0)
        self.assertLess(sum(x['fatigueIntegralMs'] for x in rows['restored']['input']['segments'][60:]),sum(x['fatigueIntegralMs'] for x in rows['high']['input']['segments'][60:]))
        self.assertEqual(rows['restored']['end']['v2']['lastSleep']['restorationMs'],600000)
        self.assertEqual(rows['held']['end']['v2']['p16']['values'][9],0)
        (out/'targets.json').write_text(json.dumps(values,indent=2,allow_nan=False)+'\n');print('RETAINED_FATIGUE_OWNER_TARGET',out)

if __name__=='__main__':unittest.main()
