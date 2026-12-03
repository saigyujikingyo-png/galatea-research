import {randomUUID} from 'node:crypto';
import {createSleepPhysiology} from './sleep-physiology.ts';
import type {SleepPhysiologyConfig,SleepPhysiologyContinuity,SleepPhase,SleepPhysiologyInterval,SleepPhysiologyView} from './sleep-physiology.ts';
import type {CognitiveCycleConfig,CognitivePendingItem} from './cognitive-cycle-runtime.ts';
import type {CognitiveCycleResult,NormalSleepResult,WakeFromSleepResult} from './live-choice-host.ts';
import type {NightConsolidation,NightAutomaticInput,NightStatus,NightPhysiologicalPhase} from './night-consolidation.ts';
import {processClock} from './passive-time.ts';
import type {IngressResult} from './sensory-ingress.ts';

export type SubjectSleepPlan=Readonly<{id:string;text:string;stages:Readonly<{light:boolean;deep:boolean;dream:boolean}>;
 finish:'KEEP_CURRENT'|'ACTIVATE'}>;
export type SubjectSleepConfig=Readonly<{
 physiology:SleepPhysiologyConfig;initial:SleepPhysiologyContinuity;
 plans:readonly SubjectSleepPlan[];intervalMs:number;opportunityIntervalMs:number;maximumOpportunities:number;
 /** Fresh original Night owner for one retained plan, with already admitted learning inputs. */
 prepare(plan:SubjectSleepPlan,requestId:string):SubjectSleepPreparation;
 bodyMode():string|undefined;
 /** Numerical continuity only. No pending operation, grant or sleep phase is persisted here. */
 checkpoint?(state:SleepPhysiologyContinuity):void;
 clock?:()=>number;
 v2?:SubjectSleepV2Config;
}>;
export type SubjectSleepPreparation=Readonly<{night:NightConsolidation;input:NightAutomaticInput['input']}>
 |Readonly<{kind:'NO_LEARNING_MATERIAL'|'OWNER_UNAVAILABLE'}>;
export type SubjectSleepV2Config=Readonly<{
 ownerEpoch:string;clockDomain:string;
 host:Readonly<{enterNormalSleep():NormalSleepResult;wakeFromSleep():WakeFromSleepResult;
  /** True only for the original current Host's logical, model, embedding AND effector settlement.
   * A NORMAL_SLEEP mode or an HTTP result alone is insufficient. Unknown must return false. */
  isPhysicallySettled():boolean}>;
 observe?(interval:Readonly<{fromMs:number;toMs:number}>):SleepPhysiologyInterval;
}>;
export type SubjectSleepEpisode=Readonly<{id:string;cause:'SUBJECT_INTENT'|'PHYSIOLOGICAL_PRESSURE';enteredAtMs:number;
 learning:'UNPREPARED'|'RUNNING'|'NO_LEARNING_MATERIAL'|'OWNER_UNAVAILABLE'|'FAILED'|'FINISHED';
 wakeReason:'PHYSIOLOGICAL'|'EXTERNAL'|'CLOSE'|'FAILURE'|null}>;
export type SubjectSleepSnapshot=Readonly<{physiology:SleepPhysiologyView;night:NightStatus|null;pending:boolean;
 failed:string|null;checkpointError:string|null;opportunities:number;
 v2?:Readonly<{episode:SubjectSleepEpisode|null;lastEpisode:SubjectSleepEpisode|null}>}>;
/** An awake subject can select a sleep plan through the original ACT commitment path.
 * REST never enters sleep. A physiological recommendation offers an opportunity;
 * it neither selects an action nor creates/refills a model budget. */
export function createSubjectSleep(config:SubjectSleepConfig){
 if(config.physiology.v2!==undefined)return createSubjectSleepV2(config);
 if(config.v2!==undefined)throw new Error('SUBJECT_SLEEP_PROFILE');
 const clock=config.clock??processClock,physiology=createSleepPhysiology(config.physiology,{...config.initial,atMs:clock()});
 const plans=Object.freeze(structuredClone(config.plans).map(p=>Object.freeze({...p,stages:Object.freeze({...p.stages})})));
 const {intervalMs,opportunityIntervalMs,maximumOpportunities}=config;
 const prepare=config.prepare.bind(config),bodyMode=config.bodyMode.bind(config),checkpoint=config.checkpoint?.bind(config);
 if(plans.length<1||plans.length>4||new Set(plans.map(p=>p.id)).size!==plans.length
  ||plans.some(p=>typeof p.id!=='string'||!p.id||typeof p.text!=='string'||!p.text
   ||!['KEEP_CURRENT','ACTIVATE'].includes(p.finish)||![p.stages.light,p.stages.deep,p.stages.dream].every(v=>typeof v==='boolean')
   ||(!p.stages.light&&!p.stages.deep&&!p.stages.dream))
  ||!Number.isSafeInteger(intervalMs)||intervalMs<50||intervalMs>60000
  ||!Number.isSafeInteger(opportunityIntervalMs)||opportunityIntervalMs<intervalMs
  ||!Number.isSafeInteger(maximumOpportunities)||maximumOpportunities<0)throw new Error('SUBJECT_SLEEP_CONFIG');
 let generation=0,closed=false,queued:SubjectSleepPlan|null=null,night:NightConsolidation|null=null;
 let pending=false,failed:string|null=null,checkpointError:string|null=null,opportunities=0,nextOpportunity=0,cancelRequested=false;
  let physiologicalWakeRequested=false,nightFinish:SubjectSleepPlan['finish']='KEEP_CURRENT';
 function saveContinuity(){try{checkpoint?.(physiology.continuity());}catch(e){checkpointError=e instanceof Error?e.message:'CHECKPOINT_FAILED';}}
 const items=():readonly CognitivePendingItem[]=>closed||failed!==null||night!==null||queued!==null?[]:plans.map(p=>Object.freeze({
   id:'sleep-'+generation+'-'+p.id,text:p.text,refs:Object.freeze([])}));
 const commitments:NonNullable<CognitiveCycleConfig['commitments']>=Object.freeze({
  read:items,physiology:()=>physiology.snapshot(),current:item=>items().some(x=>x.id===item.id&&x.text===item.text&&item.refs.length===0),
  retain(item){if(!commitments.current(item))throw new Error('SLEEP_PLAN_STALE');
   queued=plans.find(p=>'sleep-'+generation+'-'+p.id===item.id)!;},
 });
 function update(){
  const now=clock(),view=physiology.advanceTo(now),a=night?.status().automatic;
  const asleep=bodyMode()==='NORMAL_SLEEP';
  const phase:SleepPhase=!asleep?'AWAKE':a?.phase==='DEEP'?'DEEP':a?.phase==='DREAM'?'DREAM':'LIGHT';
  if(view.phase!==phase)physiology.setPhase(phase,now);
  return physiology.snapshot();
 }
 function launch(work:()=>Promise<unknown>){
  if(pending)return;pending=true;
  void Promise.resolve().then(()=>{
   update();const result=work();update();return result;
  }).then(async()=>{
   update();
   // advanceAutomatic may start an existing asynchronous activation before returning.
   // Observe that same promise; this branch never requests a new activation.
   if(night?.status().activation==='PENDING'){await night.finish('ACTIVATE');update();}
  }).catch(e=>{failed=e instanceof Error?e.message:'SLEEP_STAGE_FAILED';}).finally(()=>{pending=false;});
 }
 function requestWake(){
  if(night===null)return;
  update();cancelRequested=true;
  // The original owner consumes cancellation once and waits for physical settlement.
  night.cancelAndWake();update();
 }
 function settle(){
  if(night===null||pending)return;
  const s=night.status(),a=s.automatic;
  if(a?.phase==='DONE'&&bodyMode()!=='NORMAL_SLEEP'){
    night=null;generation++;cancelRequested=false;physiologicalWakeRequested=false;failed=null;saveContinuity();
  }else if(cancelRequested){night.cancelAndWake();update();}
   else if(a?.phase==='WAKE'&&s.outcome!=='FAILED'&&s.outcome!=='CANCELLED'){
    // Work completion is not a wake request. A physiological request is retained while
    // original stages/physical settlement finish; it never cancels or replays them.
    if(physiologicalWakeRequested)launch(()=>night!.finish(nightFinish==='ACTIVATE'&&s.candidate!==null?'ACTIVATE':'KEEP_CURRENT'));
   }
  else if(a!==undefined&&a.phase!=='DONE'&&a.phase!=='BLOCKED')launch(()=>night!.advanceAutomatic());
 }
 return Object.freeze({intervalMs:intervalMs,commitments,
  tick():boolean{
   const view=update();
   // Closing ends new opportunities. The current original owner still needs late
   // settlement progress; neither closure nor timeout means physical completion.
   if(closed){if(night!==null){if(!cancelRequested)requestWake();settle();}return false;}
    if(night!==null){if(view.recommendation==='CONSIDER_WAKE')physiologicalWakeRequested=true;settle();return false;}
   if(queued!==null||failed!==null||view.recommendation!=='CONSIDER_SLEEP'||view.atMs<nextOpportunity
    ||opportunities>=maximumOpportunities)return false;
   opportunities++;nextOpportunity=view.atMs+opportunityIntervalMs;return true;
  },
  afterResult(result:CognitiveCycleResult){
   const plan=queued;queued=null;
   // Original Host has one continuation slot. Its parent READ is itself ACT;
   // only the returned child's success can complete an intent retained there.
   const child=result.thinkContinuation!==undefined
    ? result.thinkContinuation.status==='RETURNED'?result.thinkContinuation.result:undefined
    : result.readContinuation!==undefined
     ? ['COMPLETED','INTERRUPTED'].includes(result.readContinuation.status)?result.readContinuation.result:undefined
     : result;
   if(closed||plan===null||result.kind!=='SELECTED'||child?.kind!=='SELECTED'||child.option!=='ACT')return;
   const requestId='sleep-'+randomUUID();
    try{const selected=prepare(plan,requestId);if('kind' in selected)throw new Error('SLEEP_PREPARATION_'+selected.kind);
     night=selected.night;nightFinish=plan.finish;physiologicalWakeRequested=false;
     launch(()=>selected.night.runAutomatic({requestId,plan:plan.stages,finish:plan.finish,input:selected.input,wakePolicy:'OWNER_FINISH'}));
   }catch(e){failed=e instanceof Error?e.message:'SLEEP_PREPARATION_FAILED';}
  },
  onInput(result:IngressResult){if(result.outcome==='ADMITTED'&&(result.salient==='heard'||result.salient==='arrival'))requestWake();},
  snapshot:():SubjectSleepSnapshot=>Object.freeze({physiology:physiology.snapshot(),night:night?.status()??null,pending,failed,checkpointError,opportunities}),
  continuity:()=>{update();return physiology.continuity();},
  close(){if(closed)return;update();closed=true;queued=null;requestWake();saveContinuity();},
 });
}
export type SubjectSleep=ReturnType<typeof createSubjectSleep>;

/** Opt-in physiological owner. Its state changes are not fabricated cognitive results.
 * One sleep episode can own one existing Night, while physiology has its own phase clock. */
function createSubjectSleepV2(config:SubjectSleepConfig){
 const v=config.v2;if(v===undefined)throw new Error('SUBJECT_SLEEP_V2_OWNER');
 const clock=config.clock??processClock;
 const physiology=createSleepPhysiology(config.physiology,{...config.initial,atMs:clock()},v);
 const candidatePlan=structuredClone(config.plans[0]);
 if(config.plans.length!==1||candidatePlan===undefined||!candidatePlan.id||!candidatePlan.text||!['KEEP_CURRENT','ACTIVATE'].includes(candidatePlan.finish)
  ||![candidatePlan.stages.light,candidatePlan.stages.deep,candidatePlan.stages.dream].every(x=>typeof x==='boolean')
  ||(!candidatePlan.stages.light&&!candidatePlan.stages.deep&&!candidatePlan.stages.dream)
  ||!Number.isSafeInteger(config.intervalMs)||config.intervalMs<50||config.intervalMs>60000
  ||!Number.isSafeInteger(config.opportunityIntervalMs)||config.opportunityIntervalMs<config.intervalMs
  ||!Number.isSafeInteger(config.maximumOpportunities)||config.maximumOpportunities<0)throw new Error('SUBJECT_SLEEP_CONFIG');
 const plan:SubjectSleepPlan=candidatePlan;Object.freeze(plan.stages);Object.freeze(plan);
 const prepare=config.prepare.bind(config),bodyMode=config.bodyMode.bind(config),checkpoint=config.checkpoint?.bind(config);
 const enter=v.host.enterNormalSleep.bind(v.host),wake=v.host.wakeFromSleep.bind(v.host),settled=v.host.isPhysicallySettled.bind(v.host);
 const observe=v.observe?.bind(v);
 let generation=0,closed=false,queued=false,night:NightConsolidation|null=null,pending=false,failed:string|null=null;
 let checkpointError:string|null=null,opportunities=0,nextOpportunity=0,episode:SubjectSleepEpisode|null=null,lastEpisode:SubjectSleepEpisode|null=null;
 let cancelRequested=false,naturalWake=false,preparationClaimed=false,entryBoundary=false,wakeUnknown=false;
 const patchEpisode=(patch:Partial<SubjectSleepEpisode>)=>{if(episode!==null)episode=Object.freeze({...episode,...patch});};
 const save=()=>{try{checkpoint?.(physiology.continuity());}catch(e){checkpointError=e instanceof Error?e.message:'CHECKPOINT_FAILED';}};
 function physicallySettled(){
  try{
   if(wakeUnknown)return false;
   if(settled()!==true)return false;
   const s=night?.status();
   return s===undefined||(!s.localPending&&!s.automatic?.ownerPhysicalPending&&s.training?.physical!=='HELD'
    &&s.code!=='SUBMIT_UNKNOWN'&&s.automatic?.phase!=='BLOCKED');
  }catch{return false;}
 }
 function update(){
  const fromMs=physiology.snapshot().atMs,toMs=clock(),isSettled=physicallySettled();
  // A newly observed hold must not make the preceding unobserved interval restorative.
  // A newly observed settlement only becomes eligible at this boundary, never retroactively.
  if(!isSettled)physiology.setRestorationEligible!(false,fromMs);
  const input=toMs===fromMs?undefined:observe?.(Object.freeze({fromMs,toMs}));
  physiology.advanceTo(toMs,input);
  if(episode!==null&&bodyMode()==='NORMAL_SLEEP'){
   if(physiology.snapshot().v2!.state==='ENTERING'&&isSettled)physiology.setSleepState!('ASLEEP',toMs);
   physiology.setRestorationEligible!(isSettled,toMs);
  }else if(episode!==null&&['AWAKE_IDLE','AWAKE_TALKING'].includes(bodyMode()??'')&&physiology.snapshot().v2!.state!=='AWAKE'){
   physiology.setSleepState!('AWAKE',toMs);
  }
  return physiology.snapshot();
 }
 const items=():readonly CognitivePendingItem[]=>closed||failed!==null||episode!==null||queued?[]:
  [Object.freeze({id:'sleep-'+generation+'-'+plan.id,text:plan.text,refs:Object.freeze([])})];
 const commitments:NonNullable<CognitiveCycleConfig['commitments']>=Object.freeze({
  read:items,physiology:()=>physiology.snapshot(),current:item=>items().some(x=>x.id===item.id&&x.text===item.text&&item.refs.length===0),
  kind:(item:CognitivePendingItem)=>commitments.current(item)?'ENTER_SLEEP' as const:'RETAIN_OTHER' as const,
  retain(item){if(!commitments.current(item))throw new Error('SLEEP_PLAN_STALE');queued=true;},
 });
 function complete(){
  update();physiology.setSleepState!('AWAKE',physiology.snapshot().atMs);
  if(episode!==null){patchEpisode({learning:episode.learning==='RUNNING'?'FINISHED':episode.learning});lastEpisode=episode;}
  episode=null;night=null;pending=false;cancelRequested=false;naturalWake=false;preparationClaimed=false;generation++;save();
 }
 function launch(work:()=>Promise<unknown>){
  if(pending)return;pending=true;
  void Promise.resolve().then(()=>{update();const result=work();update();return result;}).then(async()=>{
   update();if(night?.status().activation==='PENDING'){await night.finish('ACTIVATE');update();}
  }).catch(e=>{failed=e instanceof Error?e.message:'SLEEP_STAGE_FAILED';patchEpisode({learning:'FAILED'});})
   .finally(()=>{pending=false;});
 }
 function requestWake(reason:NonNullable<SubjectSleepEpisode['wakeReason']>){
  if(episode===null)return;
  if(entryBoundary){cancelRequested=true;patchEpisode({wakeReason:episode.wakeReason??reason});return;}
  update();patchEpisode({wakeReason:episode.wakeReason??reason});
  physiology.setSleepState!('WAKING',physiology.snapshot().atMs);
  if(reason==='PHYSIOLOGICAL')naturalWake=true;
  else{cancelRequested=true;if(night!==null){night.cancelAndWake();update();}}
 }
 function begin(cause:SubjectSleepEpisode['cause']){
  if(closed||episode!==null||failed!==null)return;
  update();queued=false;const atMs=physiology.snapshot().atMs;
  episode=Object.freeze({id:'sleep-'+randomUUID(),cause,enteredAtMs:atMs,learning:'UNPREPARED',wakeReason:null});
  physiology.setSleepState!('ENTERING',atMs);
  entryBoundary=true;try{
   const result=enter();
   if(result.kind!=='SLEEPING'){failed='SLEEP_ENTRY_'+result.code;patchEpisode({learning:'FAILED',wakeReason:'FAILURE'});
    if(bodyMode()!=='NORMAL_SLEEP')complete();return;}
   update();
  }catch(e){failed=e instanceof Error?e.message:'SLEEP_ENTRY_UNKNOWN';patchEpisode({learning:'FAILED',wakeReason:'FAILURE'});}
  finally{entryBoundary=false;}
  save();
 }
 function advance(){
  if(episode===null||pending)return;
  if(night!==null){
   const s=night.status(),a=s.automatic;
   if(a?.phase==='DONE'&&bodyMode()!=='NORMAL_SLEEP'){complete();return;}
   if(cancelRequested){night.cancelAndWake();update();return;}
   if(a?.phase==='WAKE'&&s.outcome!=='FAILED'&&s.outcome!=='CANCELLED'){
    if(naturalWake)launch(()=>night!.finish(plan.finish==='ACTIVATE'&&s.candidate!==null?'ACTIVATE':'KEEP_CURRENT'));
   }else if(a!==undefined&&a.phase!=='DONE'&&a.phase!=='BLOCKED')launch(()=>night!.advanceAutomatic(
    naturalWake?'WAKE':physiology.snapshot().v2!.phase as NightPhysiologicalPhase));
   return;
  }
  if(cancelRequested||naturalWake||failed!==null){
   if(wakeUnknown)return;
   if(!physicallySettled())return;
   if(bodyMode()!=='NORMAL_SLEEP'){complete();return;}
   try{const result=wake();update();if(result.kind==='AWAKE')complete();}
   catch{wakeUnknown=true;failed='SLEEP_WAKE_UNKNOWN';}
   return;
  }
  if(physiology.snapshot().v2!.state!=='ASLEEP'||preparationClaimed)return;
  preparationClaimed=true;
  try{
   const selected=prepare(plan,episode.id);
   if('kind' in selected){patchEpisode({learning:selected.kind});save();return;}
   night=selected.night;patchEpisode({learning:'RUNNING'});
   const requestId=episode.id;
   // Same original Host: its existing NORMAL_SLEEP entry is idempotent, no second fence/control.
   launch(()=>selected.night.runAutomatic({requestId,plan:plan.stages,finish:plan.finish,input:selected.input,
    wakePolicy:'OWNER_FINISH',phasePolicy:'PHYSIOLOGY_OWNER'}));
  }catch(e){failed=e instanceof Error?e.message:'SLEEP_PREPARATION_FAILED';patchEpisode({learning:'FAILED'});requestWake('FAILURE');}
 }
 return Object.freeze({intervalMs:config.intervalMs,commitments,
  tick():boolean{
   if(entryBoundary)return false;
   const view=update();
   if(closed){if(episode!==null){if(!cancelRequested)requestWake('CLOSE');advance();}return false;}
   if(episode!==null){if(view.recommendation==='CONSIDER_WAKE'&&!naturalWake&&!cancelRequested)requestWake('PHYSIOLOGICAL');advance();return false;}
   if(failed!==null)return false;
   if(view.v2!.mustSleep){begin('PHYSIOLOGICAL_PRESSURE');advance();return false;}
   if(queued||view.recommendation!=='CONSIDER_SLEEP'||view.atMs<nextOpportunity||opportunities>=config.maximumOpportunities)return false;
   opportunities++;nextOpportunity=view.atMs+config.opportunityIntervalMs;return true;
  },
  afterResult(result:CognitiveCycleResult){
   const retained=queued;queued=false;
   const child=result.thinkContinuation!==undefined?result.thinkContinuation.status==='RETURNED'?result.thinkContinuation.result:undefined
    :result.readContinuation!==undefined?['COMPLETED','INTERRUPTED'].includes(result.readContinuation.status)?result.readContinuation.result:undefined:result;
   if(closed||episode!==null||!retained||result.kind!=='SELECTED'||child?.kind!=='SELECTED'||child.option!=='ACT')return;
   begin('SUBJECT_INTENT');advance();
  },
  onInput(result:IngressResult){if(result.outcome==='ADMITTED'&&(result.salient==='heard'||result.salient==='arrival'))requestWake('EXTERNAL');},
  snapshot:():SubjectSleepSnapshot=>Object.freeze({physiology:physiology.snapshot(),night:night?.status()??null,pending,failed,
   checkpointError,opportunities,v2:Object.freeze({episode,lastEpisode})}),
  continuity:()=>{if(!entryBoundary)update();return physiology.continuity();},
  close(){if(closed)return;if(!entryBoundary)update();closed=true;queued=false;requestWake('CLOSE');save();},
 });
}
