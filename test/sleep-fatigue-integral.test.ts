import assert from 'node:assert/strict';
import {createHash} from 'node:crypto';
import test from 'node:test';
import {createSleepPhysiology,captureSleepPhysiologyConfig,captureSleepPhysiologyView,
  readSleepFatigueIntegralMs,SLEEP_FATIGUE_COST_PROFILE} from '../src/sleep-physiology.ts';
import type {SleepPhysiologyConfig,SleepPhysiologyContinuity,SleepPhysiologyInterval} from '../src/sleep-physiology.ts';
const base:SleepPhysiologyConfig={wakeTauMs:10000,sleepTauMs:1000,circadianPeriodMs:86400000,circadianAmplitude:0,
 sleepThreshold:.7,wakeThreshold:.1,minimumSleepMs:100,maximumSleepMs:10000,
 v2:{profile:'PHYSIOLOGY_V2',fatigueWorkTauMs:1000,fatigueIdleTauMs:2000,fatigueSleepTauMs:1000,
 criticalPressure:.9,criticalDwellMs:100,reentryDelayMs:1000,
 stages:{lightMs:100,deepMs:200,replayMs:100},recovery:{light:1,deep:2,replay:1}}};
const enabled:SleepPhysiologyConfig={...base,v2:{...base.v2!,fatigueCostProfile:SLEEP_FATIGUE_COST_PROFILE}};
const initial=(fatigue:number|null=.8):SleepPhysiologyContinuity&{atMs:number}=>({atMs:0,pressure:.4,circadianPhase:0,
 v2:{fatigue,awakeElapsedMs:0,awakePressureCostSeconds:0,lastSleep:null}});
const identity={ownerEpoch:'fatigue-owner-1',clockDomain:'synthetic-monotonic-ms'};
const make=(fatigue:number|null=.8)=>createSleepPhysiology(enabled,initial(fatigue),identity);
const obs=(fromMs:number,toMs:number,activityDuty:number|null=0):SleepPhysiologyInterval=>({fromMs,toMs,activityDuty,light:null});
const near=(a:number,b:number)=>assert(Math.abs(a-b)<=1e-10*Math.max(1,Math.abs(b)),`${a} vs ${b}`);
const sleeping=(p:ReturnType<typeof make>)=>{p.setSleepState!('ENTERING',0);p.setSleepState!('ASLEEP',0);};

test('default v2 snapshot and continuity retain their exact original JSON shape',()=>{
 const p=createSleepPhysiology(base,initial(),identity),v=p.snapshot(),digest=createHash('sha256').update(JSON.stringify(base)).digest('hex');
 assert.equal(JSON.stringify(captureSleepPhysiologyConfig(base)),JSON.stringify(base));
 const expected={semantics:'ENGINEERED_TWO_PROCESS_SLEEP_DRIVE',atMs:0,phase:'AWAKE',pressure:.4,circadianPhase:0,
  circadianDrive:0,drive:.4,sleepElapsedMs:0,recommendation:'NONE',v2:{profile:'PHYSIOLOGY_V2',state:'AWAKE',phase:'AWAKE',
  phaseElapsedMs:0,phaseDurationMs:0,cycleIndex:0,restorationEligible:false,awakePressureCostSeconds:0,criticalSinceMs:null,
  mustSleep:false,lightSource:null,lastSleep:null,p16:{sourceVersion:'core-physiology/1',...identity,configDigest:digest,sampleSeq:0,atMs:0,
   values:[.4,.8,0,1,0,0,0,0,0,0,0,0,1,0,0,0],
   known:[true,true,true,true,false,false,true,true,true,true,false,false,true,true,true,true]}}};
 assert.equal(JSON.stringify(v),JSON.stringify(expected));
 assert.equal(JSON.stringify(p.continuity()),JSON.stringify({pressure:.4,circadianPhase:0,v2:initial().v2}));
 assert.equal(Object.hasOwn(v.v2!,'fatigueIntegral'),false);
 assert.equal(Object.hasOwn(p.continuity().v2!,'fatigueIntegral'),false);
});

test('opt-in measures the original exponential F without changing P16 values, masks or dynamics',()=>{
 const p=make(),old=createSleepPhysiology(base,initial(),identity),before=p.snapshot();
 assert.equal(before.v2!.fatigueIntegral!.integralSeconds,0);assert.deepEqual(captureSleepPhysiologyView(before),before);
 assert.deepEqual(p.snapshot(),before);assert.deepEqual(p.advanceTo(0),before);
 const duty=.35,dt=1200,up=duty/1000,down=(1-duty)/2000,rate=up+down,mean=up/rate;
 for(const q of [p,old])q.advanceTo(dt,obs(0,dt,duty));
 const expected=mean*dt+(.8-mean)*-Math.expm1(-rate*dt)/rate;
 near(readSleepFatigueIntegralMs(before,p.snapshot())!,expected);
 assert.deepEqual(p.snapshot().v2!.p16.values,old.snapshot().v2!.p16.values);
 assert.deepEqual(p.snapshot().v2!.p16.known,old.snapshot().v2!.p16.known);
 assert.equal(p.snapshot().v2!.p16.sampleSeq,old.snapshot().v2!.p16.sampleSeq);
 assert.equal(p.snapshot().pressure,old.snapshot().pressure);
 assert.equal(p.snapshot().v2!.awakePressureCostSeconds,old.snapshot().v2!.awakePressureCostSeconds);
});

test('analytic fatigue area is additive across observed tick splits',()=>{
 const a=make(),b=make(),start=a.snapshot();a.advanceTo(1200,obs(0,1200,.35));
 for(const at of [200,450,1200])b.advanceTo(at,obs(b.snapshot().atMs,at,.35));
 near(a.snapshot().v2!.fatigueIntegral!.integralSeconds!,b.snapshot().v2!.fatigueIntegral!.integralSeconds!);
 near(a.snapshot().v2!.p16.values[1]!,b.snapshot().v2!.p16.values[1]!);
 near(readSleepFatigueIntegralMs(start,a.snapshot())!,a.snapshot().v2!.fatigueIntegral!.integralSeconds!*1000);
});

test('real restoration without any task reduces later fatigue cost but never erases residual F immediately',()=>{
 const awake=make(),rested=make();sleeping(rested);const entry=rested.snapshot();
 assert.equal(entry.v2!.p16.values[1],.8);assert.equal(entry.v2!.fatigueIntegral!.integralSeconds,0);
 awake.advanceTo(1000,obs(0,1000));rested.advanceTo(1000,obs(0,1000));const wake=rested.snapshot();
 near(wake.v2!.p16.values[1]!, .8*Math.exp(-1));near(readSleepFatigueIntegralMs(entry,wake)!, .8*1000*-Math.expm1(-1));
 assert(wake.v2!.p16.values[1]!>0);assert(wake.v2!.fatigueIntegral!.integralSeconds!>0);
 rested.setSleepState!('WAKING',1000);rested.setSleepState!('AWAKE',1000);
 const a=awake.snapshot(),b=rested.snapshot();awake.advanceTo(2000,obs(1000,2000));rested.advanceTo(2000,obs(1000,2000));
 assert(readSleepFatigueIntegralMs(b,rested.snapshot())!<readSleepFatigueIntegralMs(a,awake.snapshot())!);
 assert.equal(rested.snapshot().v2!.lastSleep!.restorationMs,1000);
});

test('ASLEEP and WAKING holds retain the same residual fatigue area as awake activity',()=>{
 const awake=make(),held=make();sleeping(held);held.setRestorationEligible!(false,0);
 for(const at of [300,550,1000]){
  if(at===550)held.setSleepState!('WAKING',300);
  for(const p of [awake,held])p.advanceTo(at,obs(p.snapshot().atMs,at,.6));
  near(held.snapshot().v2!.fatigueIntegral!.integralSeconds!,awake.snapshot().v2!.fatigueIntegral!.integralSeconds!);
  near(held.snapshot().v2!.p16.values[1]!,awake.snapshot().v2!.p16.values[1]!);
 }
 assert.equal(held.snapshot().v2!.p16.values[9],0);assert.notEqual(held.snapshot().v2!.phase,'AWAKE');
 assert(held.snapshot().v2!.fatigueIntegral!.integralSeconds!>0);
});

test('unknown F or missing interval coverage makes cost unknown and later known ticks cannot fill it',()=>{
 const unknown=make(null);unknown.advanceTo(100,obs(0,100));assert.equal(unknown.snapshot().v2!.fatigueIntegral!.integralSeconds,null);
 const p=make();sleeping(p);const start=p.snapshot();p.advanceTo(100); // F can evolve, but coverage was not observed.
 assert.equal(p.snapshot().v2!.p16.known[1],true);assert.equal(readSleepFatigueIntegralMs(start,p.snapshot()),null);
 p.advanceTo(300,obs(100,300));assert.equal(p.snapshot().v2!.fatigueIntegral!.integralSeconds,null);
 const restored=createSleepPhysiology(enabled,{...p.continuity(),atMs:300},identity);
 restored.advanceTo(400,obs(300,400));assert.equal(restored.snapshot().v2!.fatigueIntegral!.integralSeconds,null);
 const fresh=createSleepPhysiology(enabled,{...p.continuity(),atMs:9000},{...identity,ownerEpoch:'new-measurement'});
 assert.equal(fresh.snapshot().v2!.fatigueIntegral!.fromMs,9000);assert.equal(fresh.snapshot().v2!.fatigueIntegral!.integralSeconds,0);
 fresh.advanceTo(9100,obs(9000,9100));assert(fresh.snapshot().v2!.fatigueIntegral!.integralSeconds!>0);
 assert.throws(()=>readSleepFatigueIntegralMs(p.snapshot(),fresh.snapshot()),/WINDOW/);
});

test('continuity retains only a matching observed window; new epoch cannot bridge old or offline time',()=>{
 const p=make();p.advanceTo(500,obs(0,500));const snapshot=p.snapshot(),state=p.continuity();
 const same=createSleepPhysiology(enabled,{...state,atMs:500},identity);assert.deepEqual(same.snapshot().v2!.fatigueIntegral,snapshot.v2!.fatigueIntegral);
 const unavailable=createSleepPhysiology(enabled,{...state,atMs:500,v2:{...state.v2!,fatigue:null}},identity);
 assert.equal(unavailable.snapshot().v2!.fatigueIntegral!.integralSeconds,null);
 assert.throws(()=>createSleepPhysiology(enabled,{...state,atMs:501},identity),/CONTINUITY/);
 const legacy=createSleepPhysiology(enabled,{...initial(),atMs:500},identity);
 assert.equal(legacy.snapshot().v2!.fatigueIntegral!.fromMs,500);assert.equal(legacy.snapshot().v2!.fatigueIntegral!.integralSeconds,0);
 assert.throws(()=>readSleepFatigueIntegralMs(snapshot,legacy.snapshot()),/WINDOW/);
 const cold=createSleepPhysiology(enabled,{...state,atMs:9000},{...identity,ownerEpoch:'cold-owner'});
 assert.equal(cold.snapshot().v2!.p16.values[1],snapshot.v2!.p16.values[1]);assert.equal(cold.snapshot().v2!.state,'AWAKE');
 assert.equal(cold.snapshot().v2!.fatigueIntegral!.fromMs,9000);assert.equal(cold.snapshot().v2!.fatigueIntegral!.integralSeconds,0);
 assert.throws(()=>readSleepFatigueIntegralMs(snapshot,cold.snapshot()),/WINDOW/);
});

test('invalid coverage and forged measurement bindings fail before mutating the owner',()=>{
 const p=make(),before=p.snapshot();assert.throws(()=>p.advanceTo(10,obs(1,10)),/COVERAGE/);assert.deepEqual(p.snapshot(),before);
 assert.throws(()=>captureSleepPhysiologyView({...before,v2:{...before.v2!,fatigueIntegral:{...before.v2!.fatigueIntegral!,throughMs:1}}}),/WINDOW/);
 assert.throws(()=>captureSleepPhysiologyView({...before,v2:{...before.v2!,fatigueIntegral:{...before.v2!.fatigueIntegral!,ownerEpoch:'wrong'}}}),/WINDOW/);
 assert.throws(()=>captureSleepPhysiologyConfig({...base,v2:{...base.v2!,fatigueCostProfile:'bad' as typeof SLEEP_FATIGUE_COST_PROFILE}}),/PROFILE/);
 assert.throws(()=>readSleepFatigueIntegralMs(createSleepPhysiology(base,initial(),identity).snapshot(),before),/WINDOW/);
});
