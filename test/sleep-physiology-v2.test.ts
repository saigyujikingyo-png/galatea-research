import assert from 'node:assert/strict';
import test from 'node:test';
import {createSleepPhysiology,captureSleepPhysiologyView,SLEEP_P16_FIELDS} from '../src/sleep-physiology.ts';
import type {SleepPhysiologyConfig,SleepPhysiologyInterval} from '../src/sleep-physiology.ts';
const config:SleepPhysiologyConfig={wakeTauMs:10000,sleepTauMs:1000,circadianPeriodMs:86400000,circadianAmplitude:.1,
 sleepThreshold:.7,wakeThreshold:.1,minimumSleepMs:100,maximumSleepMs:10000,
 v2:{profile:'PHYSIOLOGY_V2',fatigueWorkTauMs:1000,fatigueIdleTauMs:2000,fatigueSleepTauMs:1000,
 criticalPressure:.9,criticalDwellMs:100,reentryDelayMs:1000,
 stages:{lightMs:100,deepMs:200,replayMs:100},recovery:{light:1,deep:2,replay:1}}};
const initial={atMs:0,pressure:.8,circadianPhase:.25,v2:{fatigue:.2,awakeElapsedMs:0,awakePressureCostSeconds:0,lastSleep:null}};
const identity={ownerEpoch:'synthetic-owner-1',clockDomain:'synthetic-core-ms'};
const make=()=>createSleepPhysiology(config,initial,identity);
const near=(a:number,b:number)=>assert(Math.abs(a-b)<1e-11,`${a} vs ${b}`);
const observation=(fromMs:number,toMs:number,activityDuty:number|null=0):SleepPhysiologyInterval=>({fromMs,toMs,activityDuty,light:null});
test('P16 raw order, identity, masks and snapshots have one explicit sample identity',()=>{
 const p=make(),first=p.snapshot();assert.equal(SLEEP_P16_FIELDS.length,16);
 assert.equal(first.v2!.p16.sourceVersion,'core-physiology/1');assert.equal(first.v2!.p16.values.length,16);
 assert.deepEqual(first.v2!.p16.known,[true,true,true,true,false,false,true,true,true,true,false,false,true,true,true,true]);
 assert.equal(first.v2!.p16.values[12],1);assert.equal(first.v2!.p16.sampleSeq,0);
 assert.deepEqual(captureSleepPhysiologyView(first),first);
 assert.deepEqual(p.snapshot(),first);assert.deepEqual(p.advanceTo(0),first);
 const next=p.advanceTo(10000,{...observation(0,10000,.25),light:{lux:250,observedAtMs:9999,maxAgeMs:100,source:'MEASURED'}});
 assert.equal(next.v2!.p16.values[6],10);assert.equal(next.v2!.p16.values[10],250);
 assert.equal(next.v2!.p16.sampleSeq,1);assert.equal(next.v2!.p16.ownerEpoch,identity.ownerEpoch);
 assert.equal(next.v2!.p16.clockDomain,identity.clockDomain);assert.match(next.v2!.p16.configDigest,/^[a-f0-9]{64}$/);
 assert(Object.isFrozen(next.v2!.p16.values));assert.equal(p.snapshot().v2!.p16.sampleSeq,1);
 assert.equal(p.advanceTo(10100,observation(10000,10100)).v2!.p16.known[10],false);
});
test('critical onset and awake pressure cost use elapsed-time integration, not tick count',()=>{
 const a=make(),b=make();const cross=10000*Math.log(2);
 assert.equal(a.advanceTo(cross+99,observation(0,cross+99)).v2!.mustSleep,false);
 assert.equal(a.advanceTo(cross+100,observation(cross+99,cross+100)).v2!.mustSleep,true);
 for(const at of [100,1000,3000,cross+100])b.advanceTo(at,observation(b.snapshot().atMs,at));
 near(a.snapshot().pressure,b.snapshot().pressure);near(a.snapshot().v2!.criticalSinceMs!,cross);
 near(a.snapshot().v2!.awakePressureCostSeconds,b.snapshot().v2!.awakePressureCostSeconds);
 near(a.snapshot().v2!.awakePressureCostSeconds,(cross+100-.2*10000*(1-Math.exp(-(cross+100)/10000)))/1000);
});
test('ENTERING never restores or starts the phase clock; independent phases preserve exact recovery across split ticks',()=>{
 const a=make(),b=make();
 for(const p of [a,b]){p.setSleepState!('ENTERING',0);p.advanceTo(1000,observation(0,1000));
  assert.equal(p.snapshot().v2!.phase,'AWAKE');assert.equal(p.snapshot().sleepElapsedMs,0);
  assert.equal(p.snapshot().v2!.p16.values[9],0);assert(p.snapshot().pressure>.8);
  p.setSleepState!('ASLEEP',1000);}
 const start=a.snapshot().pressure;
 const whole=a.advanceTo(1000+400*1000+250);
 for(const at of [1050,1100,1300,1400,10000,401250])b.advanceTo(at);
 near(whole.pressure,b.snapshot().pressure);near(whole.circadianPhase,b.snapshot().circadianPhase);
 assert.equal(whole.v2!.cycleIndex,1000);assert.equal(whole.v2!.phase,'DEEP');assert.equal(whole.v2!.phaseElapsedMs,150);
 assert.equal(whole.v2!.p16.values[9],400.25);assert.equal(whole.v2!.p16.values[14],1);
 near(whole.pressure,start*Math.exp(-(1000*600+100+150*2)/1000));
 assert.throws(()=>a.setPhase('LIGHT',401250),/AUTOMATIC_PHASE/);
});
test('unknown activity and restoration hold remain unknown rather than healthy or poor-quality labels',()=>{
 const p=make();p.advanceTo(1000,observation(0,1000,1));near(p.snapshot().v2!.p16.values[1]!,1-.8*Math.exp(-1));
 p.advanceTo(1100);assert.equal(p.snapshot().v2!.p16.known[1],false);assert.equal(p.snapshot().v2!.p16.values[1],0);
 p.setSleepState!('ENTERING',1100);p.setSleepState!('ASLEEP',1100);p.advanceTo(1150);
 p.setRestorationEligible!(false,1150);const held=p.snapshot();p.advanceTo(1450,observation(1150,1450));
 assert.equal(p.snapshot().v2!.phase,'REPLAY');assert.equal(p.snapshot().v2!.phaseElapsedMs,50);assert.equal(p.snapshot().v2!.p16.values[9],.05);
 const awakeReference=createSleepPhysiology(config,{...held,atMs:held.atMs,
  v2:{fatigue:null,awakeElapsedMs:0,awakePressureCostSeconds:held.v2!.awakePressureCostSeconds,lastSleep:null}},identity);
 awakeReference.advanceTo(1450,observation(1150,1450));
 near(p.snapshot().v2!.awakePressureCostSeconds,awakeReference.snapshot().v2!.awakePressureCostSeconds);
 assert(p.snapshot().v2!.awakePressureCostSeconds>held.v2!.awakePressureCostSeconds);
 assert.equal(p.snapshot().v2!.p16.values[6],0,'nonrestorative cost does not claim awake duration');
 p.setRestorationEligible!(true,1450);p.advanceTo(1500);p.setSleepState!('AWAKE',1500);
 assert.equal(p.snapshot().v2!.lastSleep!.quality,null);assert.equal(p.snapshot().v2!.p16.known[5],false);
 assert.equal(p.snapshot().v2!.p16.values[11],.4);
});
test('cold continuity retains numerical history without sleep phase, elapsed offline recovery or old sample epoch',()=>{
 const p=make();p.setSleepState!('ENTERING',0);p.setSleepState!('ASLEEP',0);p.advanceTo(400);p.setSleepState!('AWAKE',400);
 const state=p.continuity(),r=createSleepPhysiology(config,{...state,atMs:900000},{...identity,ownerEpoch:'synthetic-owner-2'});
 assert.equal(r.snapshot().pressure,p.snapshot().pressure);assert.equal(r.snapshot().v2!.state,'AWAKE');
 assert.equal(r.snapshot().sleepElapsedMs,0);assert.equal(r.snapshot().v2!.p16.sampleSeq,0);
 assert.deepEqual(r.snapshot().v2!.lastSleep,p.snapshot().v2!.lastSleep);assert.equal(r.snapshot().v2!.lastSleep!.quality,1);
 assert.equal(r.snapshot().v2!.p16.values[11],.4);
});
test('bad input fails before mutation; entering cancellation never creates a zero-duration recovery loop',()=>{
 const p=make(),before=p.snapshot();
 assert.throws(()=>p.advanceTo(10,observation(1,10)),/COVERAGE/);assert.deepEqual(p.snapshot(),before);
 assert.throws(()=>p.setSleepState!('ASLEEP',10),/TRANSITION/);assert.deepEqual(p.snapshot(),before);
 assert.throws(()=>p.advanceTo(10,{...observation(0,10),light:{lux:NaN,observedAtMs:0,maxAgeMs:10,source:'MEASURED'}}),/INPUT/);
 assert.deepEqual(p.snapshot(),before);p.setSleepState!('ENTERING',0);p.setSleepState!('WAKING',0);
 p.setRestorationEligible!(true,0);p.advanceTo(100);assert.equal(p.snapshot().v2!.restorationEligible,false);
 p.setSleepState!('AWAKE',100);assert.equal(p.snapshot().v2!.lastSleep,null);
});
test('legacy profile preserves its exact readout/continuity shape and rejects an accidental v2 ownerless construction',()=>{
 const {v2,...old}=config;const p=createSleepPhysiology(old,{atMs:0,pressure:.8,circadianPhase:0});
 assert.deepEqual(Object.keys(p.snapshot()),['semantics','atMs','phase','pressure','circadianPhase','circadianDrive','drive','sleepElapsedMs','recommendation']);
 assert.deepEqual(p.continuity(),{pressure:.8,circadianPhase:0});assert.equal(p.setSleepState,undefined);
 assert.throws(()=>createSleepPhysiology(config,initial),/PHYSIOLOGY_ID/);assert(v2);
});

test('held sleep keeps monotonic phases through ASLEEP and WAKING while only eligible time restores',()=>{
 const a=make(),b=make(),awake=make();for(const p of [a,b]){p.setSleepState!('ENTERING',0);p.setSleepState!('ASLEEP',0);p.setRestorationEligible!(false,0);}
 for(const [at,phase,elapsed,cycle] of [[100,'DEEP',0,0],[300,'REPLAY',0,0],[400,'LIGHT',0,1],[450,'LIGHT',50,1]] as const){
  a.advanceTo(at,observation(a.snapshot().atMs,at));const v=a.snapshot().v2!;
  assert.equal(v.phase,phase);assert.equal(v.phaseElapsedMs,elapsed);assert.equal(v.cycleIndex,cycle);
  assert.equal(v.p16.values[9],0);awake.advanceTo(at,observation(awake.snapshot().atMs,at));
  near(v.awakePressureCostSeconds,awake.snapshot().v2!.awakePressureCostSeconds);
 }
 b.advanceTo(450,observation(0,450));near(a.snapshot().pressure,b.snapshot().pressure);assert(a.snapshot().pressure>.8);
 for(const p of [a,b])p.setSleepState!('WAKING',450);
 a.advanceTo(500,observation(450,500));a.advanceTo(550,observation(500,550));b.advanceTo(550,observation(450,550));
 assert.equal(a.snapshot().v2!.state,'WAKING');assert.equal(a.snapshot().v2!.phase,'DEEP');assert.equal(a.snapshot().v2!.phaseElapsedMs,50);
 assert.equal(a.snapshot().v2!.p16.values[9],0);near(a.snapshot().pressure,b.snapshot().pressure);
 const before=a.snapshot().pressure;for(const p of [a,b])p.setRestorationEligible!(true,550);
 a.advanceTo(650);b.advanceTo(600);b.advanceTo(650);
 near(a.snapshot().pressure,before*Math.exp(-.2));near(a.snapshot().pressure,b.snapshot().pressure);
 assert.equal(a.snapshot().v2!.phase,'DEEP');assert.equal(a.snapshot().v2!.phaseElapsedMs,150);
 assert.equal(a.snapshot().v2!.p16.values[9],.1);
 a.setSleepState!('AWAKE',650);assert.equal(a.snapshot().v2!.lastSleep!.quality,null);
 assert.equal(a.snapshot().v2!.lastSleep!.restorationMs,100);
});


test('nonrestorative pressure cost cannot be waived by ASLEEP or WAKING while S and F are identical',()=>{
 for(const duty of [0,1] as const){
  const awake=make(),entering=make(),held=make();entering.setSleepState!('ENTERING',0);
  held.setSleepState!('ENTERING',0);held.setSleepState!('ASLEEP',0);held.setRestorationEligible!(false,0);
  for(const at of [100,300,400,450,500,550]){
   if(at===500)held.setSleepState!('WAKING',450);
   for(const p of [awake,entering,held])p.advanceTo(at,observation(p.snapshot().atMs,at,duty));
   const a=awake.snapshot(),e=entering.snapshot(),h=held.snapshot();
   near(h.pressure,a.pressure);near(e.pressure,a.pressure);
   near(h.v2!.p16.values[1]!,a.v2!.p16.values[1]!);
   near(h.v2!.awakePressureCostSeconds,a.v2!.awakePressureCostSeconds);
   near(e.v2!.awakePressureCostSeconds,a.v2!.awakePressureCostSeconds);
   assert(a.v2!.awakePressureCostSeconds>0);assert.equal(h.v2!.p16.values[9],0);
   assert.equal(h.v2!.p16.values[6],0);assert.equal(a.v2!.p16.values[6],at/1000);
  }
  assert.equal(held.snapshot().v2!.state,'WAKING');assert.equal(held.snapshot().v2!.phase,'DEEP');
  const cost=held.snapshot().v2!.awakePressureCostSeconds,pressure=held.snapshot().pressure;
  held.setRestorationEligible!(true,550);held.advanceTo(650,observation(550,650,duty));
  assert.equal(held.snapshot().v2!.awakePressureCostSeconds,cost);
  assert(held.snapshot().pressure<pressure);assert.equal(held.snapshot().v2!.p16.values[9],.1);
 }
});
test('nonrestorative cost is split invariant and keeps unknown activity and cold continuity separate',()=>{
 const whole=make(),split=make();
 for(const p of [whole,split]){p.setSleepState!('ENTERING',0);p.setSleepState!('ASLEEP',0);p.setRestorationEligible!(false,0);}
 whole.advanceTo(550);for(const at of [100,250,400,550])split.advanceTo(at);
 near(whole.snapshot().pressure,split.snapshot().pressure);
 near(whole.snapshot().v2!.awakePressureCostSeconds,split.snapshot().v2!.awakePressureCostSeconds);
 assert(whole.snapshot().v2!.awakePressureCostSeconds>0);
 assert.equal(whole.snapshot().v2!.p16.known[1],false);assert.equal(whole.snapshot().v2!.p16.known[4],false);
 assert.equal(whole.snapshot().v2!.p16.values[9],0);
 const saved=whole.continuity(),cold=createSleepPhysiology(config,{...saved,atMs:900000},{...identity,ownerEpoch:'new-owner'});
 assert.equal(cold.snapshot().v2!.awakePressureCostSeconds,whole.snapshot().v2!.awakePressureCostSeconds);
 assert.equal(cold.snapshot().v2!.state,'AWAKE');assert.equal(cold.snapshot().v2!.p16.known[1],false);
 assert.equal(cold.snapshot().v2!.lastSleep,null);
});
