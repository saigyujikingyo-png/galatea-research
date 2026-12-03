import assert from 'node:assert/strict';
import test from 'node:test';
import {createSubjectSleep} from '../src/sleep-autonomy.ts';
import type {SubjectSleepConfig,SubjectSleepPreparation} from '../src/sleep-autonomy.ts';
import type {CognitiveCycleResult,NormalSleepResult,WakeFromSleepResult} from '../src/live-choice-host.ts';
const selected=(option:'REST'|'ACT')=>({kind:'SELECTED',option,cycleId:'synthetic',delivery:null}) as CognitiveCycleResult;
function fixture(options:{pressure?:number;prepare?:()=>SubjectSleepPreparation;onEnter?:()=>void;wakeThrows?:boolean}={}){
 let now=0,mode='AWAKE_IDLE',settled=true,enterCount=0,wakeCount=0,prepareCount=0;
 const config:SubjectSleepConfig={physiology:{wakeTauMs:10000,sleepTauMs:1000,circadianPeriodMs:86400000,circadianAmplitude:0,
  sleepThreshold:.7,wakeThreshold:.1,minimumSleepMs:100,maximumSleepMs:1000,
  v2:{profile:'PHYSIOLOGY_V2',fatigueWorkTauMs:1000,fatigueIdleTauMs:2000,fatigueSleepTauMs:1000,
   criticalPressure:.9,criticalDwellMs:100,reentryDelayMs:500,stages:{lightMs:100,deepMs:200,replayMs:100},recovery:{light:1,deep:2,replay:1}}},
  initial:{pressure:options.pressure??.95,circadianPhase:0,v2:{fatigue:.3,awakeElapsedMs:0,awakePressureCostSeconds:0,lastSleep:null}},
  plans:[{id:'sleep',text:'Go to sleep; stages are managed internally.',stages:{light:true,deep:false,dream:false},finish:'KEEP_CURRENT'}],
  intervalMs:50,opportunityIntervalMs:1000,maximumOpportunities:0,clock:()=>now,bodyMode:()=>mode,
  prepare(){prepareCount++;return options.prepare?.()??{kind:'NO_LEARNING_MATERIAL'};},
  v2:{ownerEpoch:'synthetic-owner',clockDomain:'synthetic-ms',host:{
   enterNormalSleep(){enterCount++;const changed=mode!=='NORMAL_SLEEP';mode='NORMAL_SLEEP';options.onEnter?.();return {kind:'SLEEPING',changed} as NormalSleepResult;},
   wakeFromSleep(){wakeCount++;assert(settled);if(options.wakeThrows)throw new Error('synthetic-lost-wake');mode='AWAKE_IDLE';return {kind:'AWAKE',mode} as WakeFromSleepResult;},
   isPhysicallySettled:()=>settled},observe:({fromMs,toMs})=>({fromMs,toMs,activityDuty:0,light:null})}};
 const owner=createSubjectSleep(config);
 return {owner,at:(value:number)=>{now=value;},hold:(value:boolean)=>{settled=!value;},mode:()=>mode,
  counts:()=>({enterCount,wakeCount,prepareCount})};
}
test('critical pressure enters without any ACT/opportunity; physical hold delays prepare/recovery/phase start until the observed boundary',()=>{
 const f=fixture();f.hold(true);f.at(100);assert.equal(f.owner.tick(),false);
 assert.equal(f.owner.snapshot().v2!.episode!.cause,'PHYSIOLOGICAL_PRESSURE');
 assert.equal(f.owner.snapshot().physiology.v2!.state,'ENTERING');assert.equal(f.mode(),'NORMAL_SLEEP');
 f.at(1100);f.owner.tick();assert.equal(f.owner.snapshot().physiology.sleepElapsedMs,0);
 assert.equal(f.owner.snapshot().physiology.v2!.phase,'AWAKE');assert.equal(f.counts().prepareCount,0);
 const held=f.owner.snapshot().physiology.pressure;assert(held>.95);
 f.hold(false);f.at(1200);f.owner.tick();assert.equal(f.owner.snapshot().physiology.v2!.state,'ASLEEP');
 assert.equal(f.owner.snapshot().physiology.sleepElapsedMs,0);assert.equal(f.owner.snapshot().physiology.v2!.phaseElapsedMs,0);
 assert(f.owner.snapshot().physiology.pressure>=held);assert.equal(f.counts().prepareCount,1);
 assert.equal(f.owner.snapshot().v2!.episode!.learning,'NO_LEARNING_MATERIAL');
 f.at(1500);f.owner.tick();assert.equal(f.owner.snapshot().physiology.v2!.phase,'REPLAY');
 f.at(2200);f.owner.tick();assert.equal(f.mode(),'AWAKE_IDLE');assert.equal(f.owner.snapshot().v2!.episode,null);
 assert.equal(f.owner.snapshot().v2!.lastEpisode!.wakeReason,'PHYSIOLOGICAL');assert.equal(f.owner.snapshot().opportunities,0);
 assert.deepEqual(f.counts(),{enterCount:1,wakeCount:1,prepareCount:1});
});
test('ACT and simultaneous critical ticks share one episode and preparation claim; stale ACT is not replayed',()=>{
 const f=fixture();const item=f.owner.commitments.read()[0]!;
 assert('kind' in f.owner.commitments && typeof f.owner.commitments.kind==='function');
 assert.equal(f.owner.commitments.kind(item),'ENTER_SLEEP');f.owner.commitments.retain(item);
 assert.equal(f.owner.commitments.kind(item),'RETAIN_OTHER');
 f.owner.afterResult(selected('ACT'));assert.equal(f.owner.snapshot().v2!.episode!.cause,'SUBJECT_INTENT');
 f.at(100);f.owner.tick();f.owner.afterResult(selected('ACT'));f.owner.tick();
 assert.deepEqual(f.counts(),{enterCount:1,wakeCount:0,prepareCount:1});
 assert.equal(f.owner.commitments.current(item),false);assert.equal(f.owner.commitments.read().length,0);
});
test('critical entry supersedes a queued but unreturned intent without manufacturing a model result',()=>{
 const f=fixture();f.owner.commitments.retain(f.owner.commitments.read()[0]!);f.at(100);f.owner.tick();
 f.owner.afterResult(selected('ACT'));assert.equal(f.owner.snapshot().v2!.episode!.cause,'PHYSIOLOGICAL_PRESSURE');
 assert.equal(f.counts().enterCount,1);assert.equal(f.counts().prepareCount,1);
});
test('REST below the critical threshold does not enter sleep or claim an unavailable learning owner',()=>{
 const f=fixture({pressure:.5,prepare:()=>({kind:'OWNER_UNAVAILABLE'})});f.owner.afterResult(selected('REST'));f.at(100);f.owner.tick();
 assert.equal(f.counts().enterCount,0);f.owner.commitments.retain(f.owner.commitments.read()[0]!);f.owner.afterResult(selected('ACT'));
 assert.equal(f.owner.snapshot().v2!.episode!.learning,'OWNER_UNAVAILABLE');f.at(1100);f.owner.tick();
 assert.equal(f.mode(),'AWAKE_IDLE');assert.deepEqual(f.counts(),{enterCount:1,wakeCount:1,prepareCount:1});
});
test('external wake and close during entry retain the physical hold and do not prepare any learning job',()=>{
 for(const ending of ['input','close']){
  const f=fixture();f.hold(true);f.at(100);f.owner.tick();
  if(ending==='close')f.owner.close();else f.owner.onInput({outcome:'ADMITTED',code:'OK',salient:'heard'} as never);
  f.at(1000);f.owner.tick();assert.equal(f.counts().wakeCount,0);assert.equal(f.counts().prepareCount,0);
  assert.equal(f.owner.snapshot().physiology.v2!.p16.values[9],0);
  f.hold(false);f.owner.tick();assert.equal(f.counts().wakeCount,1);assert.equal(f.owner.snapshot().v2!.episode,null);
  assert.equal(f.owner.snapshot().physiology.v2!.lastSleep,null);
 }
});
test('snapshot is pure and repeated ticks do not reset physiology or reopen a consumed episode',()=>{
 const f=fixture();const a=f.owner.snapshot();f.at(100);assert.deepEqual(f.owner.snapshot(),a);
 f.owner.tick();const b=f.owner.snapshot();for(let i=0;i<10;i++)assert.deepEqual(f.owner.snapshot(),b);
 f.at(1100);f.owner.tick();const ended=f.owner.snapshot();f.owner.tick();
 assert.deepEqual(f.owner.snapshot(),ended);assert.equal(f.counts().prepareCount,1);
});
test('a synchronous original entry callback cannot prepare a job before the entry boundary returns',()=>{
 let f:ReturnType<typeof fixture>;
 f=fixture({onEnter(){assert.equal(f.owner.tick(),false);assert.equal(f.counts().prepareCount,0);
  assert.equal(f.owner.snapshot().physiology.v2!.state,'ENTERING');}});
 f.at(100);f.owner.tick();assert.equal(f.counts().prepareCount,1);assert.equal(f.counts().enterCount,1);
});
test('lost wake result is retained UNKNOWN and never automatically replays wake or the learning preparation',()=>{
 const f=fixture({wakeThrows:true});f.at(100);f.owner.tick();f.at(1100);f.owner.tick();
 assert.equal(f.owner.snapshot().failed,'SLEEP_WAKE_UNKNOWN');assert.notEqual(f.owner.snapshot().v2!.episode,null);
 const held=f.owner.snapshot().physiology.v2!;f.at(1600);f.owner.tick();
 assert.equal(f.owner.snapshot().physiology.v2!.phase,'REPLAY');assert.equal(f.owner.snapshot().physiology.v2!.phaseElapsedMs,0);
 assert.equal(f.owner.snapshot().physiology.v2!.cycleIndex,3,'UNKNOWN wake does not pause the still-sleeping physiological phase clock');
 assert.equal(f.owner.snapshot().physiology.v2!.p16.values[9],held.p16.values[9]);
 for(let i=0;i<5;i++)f.owner.tick();assert.equal(f.counts().wakeCount,1);assert.equal(f.counts().prepareCount,1);
 f.owner.close();f.owner.tick();assert.equal(f.counts().wakeCount,1);
});
test('entry reentrant continuity and close cannot mark the caller asleep before the original Host returns',()=>{
 let f:ReturnType<typeof fixture>,afterContinuity:string|undefined,afterClose:string|undefined;
 f=fixture({onEnter(){f.owner.continuity();afterContinuity=f.owner.snapshot().physiology.v2!.state;
  f.owner.close();afterClose=f.owner.snapshot().physiology.v2!.state;}});
 f.at(100);f.owner.tick();assert.equal(afterContinuity,'ENTERING');assert.equal(afterClose,'ENTERING');
 assert.equal(f.counts().prepareCount,0);assert.equal(f.owner.commitments.read().length,0);
 assert.equal(f.owner.snapshot().failed,null);
});
