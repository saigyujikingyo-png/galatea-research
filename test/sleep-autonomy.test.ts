import assert from 'node:assert/strict';
import test from 'node:test';
import {createSubjectSleep} from '../src/sleep-autonomy.ts';
import type {NightConsolidation,NightStatus,NightInput,NightAutomaticInput} from '../src/night-consolidation.ts';
import type {CognitiveCycleResult} from '../src/live-choice-host.ts';
const flush=()=>new Promise<void>(r=>setImmediate(r));
const physiology={wakeTauMs:1000,sleepTauMs:1000,circadianPeriodMs:10000,circadianAmplitude:.1,
 sleepThreshold:.7,wakeThreshold:.2,minimumSleepMs:100,maximumSleepMs:2000};
const selected=(option:string)=>({kind:'SELECTED',option,cycleId:'fixture-cycle',delivery:null}) as CognitiveCycleResult;
function fixture(){
 let now=0,mode='AWAKE_IDLE',prepares=0,runs=0,advances=0,cancels=0,finishes=0,held=false;
 let wakePolicy:NightAutomaticInput['wakePolicy'];
 let phase:NonNullable<NightStatus['automatic']>['phase']='DRAIN';
 const night={status:()=>({automatic:{phase},outcome:null,candidate:null}) as NightStatus,
  runAutomatic:async(input:NightAutomaticInput)=>{runs++;wakePolicy=input.wakePolicy;mode='NORMAL_SLEEP';phase='FREEZE';return night.status();},
  advanceAutomatic:async()=>{advances++;if(held||(phase==='WAKE'&&wakePolicy==='OWNER_FINISH'))return night.status();
   phase=phase==='FREEZE'?'LIGHT':phase==='LIGHT'?'DEEP':phase==='DEEP'?'DREAM':phase==='DREAM'?'WAKE':'DONE';
   if(phase==='DONE')mode='AWAKE_IDLE';return night.status();},
  finish:async()=>{assert.equal(phase,'WAKE');finishes++;mode='AWAKE_IDLE';phase='DONE';return {kind:'KEPT_CURRENT'};},
  cancelAndWake:()=>{cancels++;mode='AWAKE_IDLE';phase='DONE';return {kind:'KEPT_CURRENT'};}
 } as unknown as NightConsolidation;
 const config={physiology,initial:{pressure:.1,circadianPhase:0},intervalMs:50,opportunityIntervalMs:500,maximumOpportunities:2,
  plans:[{id:'whole',text:'Sleep: revisit experiences, consolidate and explore, then wake.',stages:{light:true,deep:true,dream:true},finish:'KEEP_CURRENT' as const}],
  clock:()=>now,bodyMode:()=>mode,prepare(){prepares++;return {night,input:{} as NightInput};}};
 const subject=createSubjectSleep(config);
 return {subject,config,at:(x:number)=>{now=x;},hold:(value:boolean)=>{held=value;},counts:()=>({prepares,runs,advances,cancels,finishes}),phase:()=>phase,wakePolicy:()=>wakePolicy};
}
test('physiology offers bounded original opportunities, never selects sleep or treats REST as sleep',()=>{
 const f=fixture();assert.equal(f.subject.tick(),false);f.at(1800);assert.equal(f.subject.tick(),true);
 assert.equal(f.subject.tick(),false);f.subject.afterResult(selected('REST'));assert.equal(f.counts().prepares,0);
 f.at(2400);assert.equal(f.subject.tick(),true);f.at(3000);assert.equal(f.subject.tick(),false);
 assert.equal(f.subject.snapshot().physiology.phase,'AWAKE');
});
test('only a successful original ACT retained plan starts one automatic night and all async phases keep advancing',async()=>{
 const f=fixture(),item=f.subject.commitments.read()[0]!;f.subject.commitments.retain(item);
 f.subject.afterResult({kind:'NOT_STARTED',code:'BUSY'});await flush();assert.equal(f.counts().prepares,0);
 f.subject.commitments.retain(f.subject.commitments.read()[0]!);f.subject.afterResult(selected('ACT'));await flush();
 assert.equal(f.counts().runs,1);assert.equal(f.subject.commitments.read().length,0);
 for(let i=0;i<6;i++){f.subject.tick();await flush();}
 assert.equal(f.wakePolicy(),'OWNER_FINISH');assert.equal(f.phase(),'WAKE');assert.equal(f.counts().finishes,0);
 assert.equal(f.subject.snapshot().physiology.phase,'LIGHT');
 f.at(100);f.subject.tick();await flush();f.subject.tick();
 assert.equal(f.phase(),'DONE');assert.equal(f.counts().runs,1);assert.equal(f.counts().advances,4);
 assert.equal(f.counts().finishes,1);assert.equal(f.counts().cancels,0);
 assert.equal(f.subject.snapshot().physiology.phase,'AWAKE');assert.equal(f.subject.commitments.current(item),false);
 assert.equal(f.subject.commitments.read().length,1);
});

test('physiological wake during an unsettled stage waits and never substitutes cancellation',async()=>{
 const f=fixture();f.hold(true);f.subject.commitments.retain(f.subject.commitments.read()[0]!);
 f.subject.afterResult(selected('ACT'));await flush();f.at(100);f.subject.tick();await flush();
 assert.equal(f.subject.snapshot().physiology.recommendation,'CONSIDER_WAKE');
 assert.equal(f.phase(),'FREEZE');assert.equal(f.counts().cancels,0);assert.equal(f.counts().finishes,0);
 f.hold(false);for(let i=0;i<6;i++){f.subject.tick();await flush();}
 assert.equal(f.phase(),'DONE');assert.equal(f.counts().finishes,1);assert.equal(f.counts().cancels,0);
 assert.equal(f.counts().prepares,1);assert.equal(f.counts().runs,1);
});

test('maximum sleep time requests natural finish without another learning plan',async()=>{
 const f=fixture(),subject=createSubjectSleep({...f.config,
  physiology:{...physiology,sleepTauMs:1e9,circadianAmplitude:0},initial:{pressure:.99,circadianPhase:0}});
 subject.commitments.retain(subject.commitments.read()[0]!);subject.afterResult(selected('ACT'));await flush();
 for(let i=0;i<6;i++){subject.tick();await flush();}
 f.at(1999);subject.tick();await flush();assert.equal(f.phase(),'WAKE');assert.equal(f.counts().finishes,0);
 f.at(2000);subject.tick();await flush();subject.tick();
 assert.equal(f.phase(),'DONE');assert.equal(f.counts().finishes,1);assert.equal(f.counts().cancels,0);
 assert.equal(f.counts().runs,1);assert.equal(subject.snapshot().night,null);
});
test('admitted external input requests original cancellation while duplicate/refused rows do not',async()=>{
 const f=fixture();f.subject.commitments.retain(f.subject.commitments.read()[0]!);f.subject.afterResult(selected('ACT'));await flush();
 f.subject.onInput({outcome:'REFUSED',code:'SYNTHETIC',salient:null});assert.equal(f.counts().cancels,0);
 f.subject.onInput({outcome:'ADMITTED',code:'OK',salient:'heard'} as never);assert.equal(f.counts().cancels,1);
 f.subject.tick();assert.equal(f.subject.snapshot().night,null);
});
test('cold numerical continuity never restores a phase, operation or retained intent',async()=>{
 const f=fixture();f.at(900);f.subject.tick();const state=f.subject.continuity();
 const restored=createSubjectSleep({...f.config,initial:state});assert.equal(restored.snapshot().night,null);
 assert.equal(restored.snapshot().physiology.phase,'AWAKE');assert.equal(restored.snapshot().physiology.pressure,state.pressure);
 assert.equal(f.counts().prepares,0);restored.close();assert.equal(restored.commitments.read().length,0);
});
test('failed preparation closes this autonomous owner instead of silently replaying a consumed selection',async()=>{
 const f=fixture(),subject=createSubjectSleep({...f.config,prepare(){throw new Error('SYNTHETIC_PREPARATION_UNKNOWN');}});
 subject.commitments.retain(subject.commitments.read()[0]!);subject.afterResult(selected('ACT'));await flush();
 assert.equal(subject.snapshot().failed,'SYNTHETIC_PREPARATION_UNKNOWN');assert.equal(subject.commitments.read().length,0);
 f.at(10000);assert.equal(subject.tick(),false);
});

test('closed owner still drains late physical settlement and wakes without creating another night',async()=>{
 const f=fixture();let settled=false,mode='AWAKE_IDLE',cancels=0,phase='FREEZE';
 const night={status:()=>({automatic:{phase}}) as NightStatus,
  runAutomatic:async()=>{mode='NORMAL_SLEEP';return night.status();},
  advanceAutomatic:async()=>night.status(),
  cancelAndWake:()=>{cancels++;if(!settled)return {kind:'WAITING',code:'PHYSICAL_SETTLEMENT_PENDING'};
   phase='DONE';mode='AWAKE_IDLE';return {kind:'KEPT_CURRENT'};}
 } as unknown as NightConsolidation;
 const subject=createSubjectSleep({...f.config,bodyMode:()=>mode,prepare:()=>({night,input:{} as NightInput})});
 subject.commitments.retain(subject.commitments.read()[0]!);subject.afterResult(selected('ACT'));await flush();
 subject.close();assert.equal(mode,'NORMAL_SLEEP');assert.equal(subject.commitments.read().length,0);
 settled=true;subject.tick();subject.tick();
 assert.equal(mode,'AWAKE_IDLE');assert.equal(subject.snapshot().night,null);assert(cancels>=2);
 assert.equal(subject.tick(),false);
});
test('sleep begins at its original owner call boundary, independently of later snapshots',async()=>{
 const f=fixture();f.at(1000);f.subject.commitments.retain(f.subject.commitments.read()[0]!);
 f.subject.afterResult(selected('ACT'));await flush();f.at(2000);f.subject.tick();
 const view=f.subject.snapshot().physiology;
 assert.equal(view.sleepElapsedMs,1000);assert.equal(view.phase,'LIGHT');
 assert(Math.abs(view.pressure-(1-.9*Math.exp(-1))*Math.exp(-1))<1e-12);
});
test('continuity and close checkpoint include elapsed time since the last tick',()=>{
 const f=fixture();let checkpoint:unknown=null;
 const subject=createSubjectSleep({...f.config,checkpoint:(s)=>{checkpoint=s;}});
 f.at(900);const state=subject.continuity();assert(Math.abs(state.pressure-(1-.9*Math.exp(-.9)))<1e-12);
 f.at(1200);subject.close();assert(Math.abs((checkpoint as {pressure:number}).pressure-(1-.9*Math.exp(-1.2)))<1e-12);
});

test('a root READ ACT never turns a failed continuation into a successful retained sleep action',async()=>{
 const f=fixture();f.subject.commitments.retain(f.subject.commitments.read()[0]!);
 f.subject.afterResult({...selected('ACT'),readContinuation:{status:'COMPLETED',result:{kind:'UNKNOWN',cycleId:'child',code:'RAW_FAILURE'}}} as CognitiveCycleResult);
 await flush();assert.equal(f.counts().prepares,0);
});
