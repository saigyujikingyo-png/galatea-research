import { syntheticTraceReference } from './fixtures/trace-producer.ts';
import assert from 'node:assert/strict';
import test from 'node:test';
import type {TestContext} from 'node:test';
import childProcess from 'node:child_process';
import {syncBuiltinESMExports} from 'node:module';
import {mkdirSync,mkdtempSync,writeFileSync} from 'node:fs';
import {join} from 'node:path';
import {tmpdir} from 'node:os';
import {cp1BodyFixtureConfig} from './fixtures/cp1-body-config.ts';
import {createCp1LocalBindings} from '../src/cp1-local-bindings.ts';
import type {Cp1SleepContext} from '../src/cp1-local-bindings.ts';
import {createPerceptualDriver} from '../src/perceptual-driver.ts';
import {BODY_SUMMARY_UNITS} from '../src/edge-body-summary.ts';
import {DECISION_OPTIONS} from '../src/cognitive-decision-codec.ts';
import type {CognitiveCycleResult} from '../src/live-choice-host.ts';
import type {NightBindings,NightInput} from '../src/night-consolidation.ts';
import type {MemoryTrace,PerceptualMemorySource} from '../src/memory-trace.ts';
import {traceProposalFields,traceTextDigest} from '../src/memory-trace.ts';
import {createMemoryTraceLearning} from '../src/memory-trace-learning.ts';
import type {O3TrainingConsumer} from '../src/o3-training-consumer.ts';
import {fitReplaySalience} from '../src/sleep-replay-core.ts';
const h=(n:number)=>n.toString(16).padStart(64,'0');
const pause=()=>new Promise<void>(r=>setTimeout(r,20));
async function until(fn:()=>boolean){for(let i=0;i<150;i++){if(fn())return;await pause();}assert.fail('BOUNDED_WAIT');}
const features={values:{predictionError:0,novelty:0,explicitImportance:1,affect:0},mask:{predictionError:false,novelty:false,explicitImportance:true,affect:false}};
function prepareFixture(ctx:Cp1SleepContext,deep:boolean,hold=false,holdActivation=false){
 let releaseActivation!:()=>void;const activationSettled=new Promise<void>(r=>{releaseActivation=r;});if(!holdActivation)releaseActivation();
 let release!:()=>void;const physicallySettled=new Promise<void>(r=>{release=r;});if(!hold)release();
 const store=ctx.vault.store,now=Date.now(),refs:ReturnType<typeof store.publishApprovedPerceptualMemories>[]=[];
 for(let i=0;i<2;i++){
  const statement='Synthetic complete memory '+i,record={kind:'percept_record_ref' as const,journalId:'sleep-fixture-memory',bodyId:'synthetic-body',session:'memory',sequence:i+1,historyIndex:i,percept:'heard' as const,readAction:null,
   contentSha256:traceTextDigest(statement),contentUnits:statement.length,receivedAtMs:now-(i===0?5000:1000),observedAtMs:null};
  const source:PerceptualMemorySource={version:1,kind:'perceptual_memory_source', referenceDigest: syntheticTraceReference,record,formationSha256:h(2),extractionRecipeSha256:h(3),topology:[{id:0,op:'assert',targets:[]}],rejected:[],suppressedItemIds:[],approvedItemIds:[0],invalidations:[]};
  const trace:MemoryTrace={version:1,kind:'memory_trace', referenceDigest: syntheticTraceReference,qualification:'MODEL_CLAIMS_NOT_VERIFIED',statement,language:'en',semanticKind:'fact',semantics:{subject:null,relation:'synthetic',value:null,polarity:'positive',modality:'asserted'},validFromDay:'2026-11-01',validToDay:null,
   source:record,formationSha256:h(2),extractionRecipeSha256:h(3),contributors:[{itemId:0,op:'assert',targets:[],spans:[{start:0,end:4,quoteSha256:h(4)}]}]};
  refs.push(store.publishApprovedPerceptualMemories(ctx.run,{source,items:[{itemId:0,proposal:{...traceProposalFields(trace),trace}}]}));
 }
 let artifact:string|null=null,activations=0;
 // Only training/route owner is a fixture. Store registration/activation, native Body
 // handoff, CP1 successor construction and the next driver call are real local code.
 const consumer={prepare:()=>({}),runOnce:()=>({}),consumeResult:async()=>{
  const job=store.beginJob(ctx.run,[refs[0]!.results[0]!.ref],'training'),lease=store.claimLease(ctx.run,job.id);
  artifact=store.registerArtifact(ctx.run,job.id,lease.token,{sha256:h(99),implementation:'synthetic-cp1-sleep-test'}).id;
  return {mode:'OWNER_PORT_FIXTURE',artifactDigest:h(99)};
 },status:()=>({state:'REGISTERED',physical:'SETTLED'}),cancel:()=>{},activate:async()=>{assert(artifact);activations++;await activationSettled;return {run:store.activateArtifact(ctx.run,artifact)};}} as unknown as O3TrainingConsumer;
 const bindings:Omit<NightBindings,'run'|'host'|'trustedHostFactory'>={consumer,materials:createMemoryTraceLearning(store),
  tokenizer:{mode:'OWNER_PORT_FIXTURE',ownerId:'synthetic',async tokenize(){return {tokenIds:[1,2],attentionMask:[1,1],lossMask:[0,1]};}},
  salienceModel:fitReplaySalience([{features,target:1},{features:{...features,values:{...features.values,explicitImportance:0}},target:0}],{steps:8,learningRate:.1,l2:.01}),features:()=>({features,diversityKey:'synthetic'}),
  automatic:{mode:'OWNER_PORT_FIXTURE',freezeCurrent(i){const operationId='fixture-freeze';return {operationId,cancel(){},result:Promise.resolve({operationId,referenceDigest:i.referenceDigest,value:{kind:'PRE_SLEEP_SELF_COPY',referenceDigest:i.referenceDigest,snapshotDigest:h(11),receiptDigest:h(12)}}),settled:physicallySettled.then(()=>({operationId,status:'PHYSICALLY_SETTLED' as const,receiptDigest:h(13)}))};},
   light(i){const operationId='fixture-light';return {operationId,cancel(){},result:Promise.resolve({operationId,referenceDigest:i.reference.referenceDigest,value:{completeDialogues:1,sourceDigest:h(14),publishedRefs:[],receiptDigest:h(15)}}),settled:Promise.resolve({operationId,status:'PHYSICALLY_SETTLED',receiptDigest:h(16)})};}}};
 const input:NightInput={material:{publishedRefs:refs.map(x=>x.results[0]!.ref),policy:{receivedCutoffMs:now-2000,minimumStableMs:0,allowedSemanticKinds:['fact'],maximumRows:32,maximumBytes:262144},parentTrainingRoots:[],protectedHoldoutRoots:[]},
  replay:{recentSince:now-6000,tokenBudget:100,maxSourceRefs:4,oldTokenFraction:0,diversityWeight:0,kl:{direction:'PRE_SLEEP_TO_CANDIDATE',referenceVersionDigest:h(10),temperature:1,coefficient:0}},
  training:{runId:'fixture-night',attemptId:'once',approvedTrainingRoot:tmpdir(),recipe:{modelId:'synthetic',baseDigest:h(10),tokenizerDigest:h(20),templateDigest:h(21),labelsRecipeDigest:h(22),trainingConfigDigest:h(23),mergeRecipeDigest:h(24),servingRecipeDigest:h(25),coveredModules:['synthetic']},evaluationPolicy:{id:'synthetic',gates:[{name:'loss',unit:'synthetic',comparison:'AT_MOST',threshold:1}]},budget:{plannedSteps:1,maximumTrainTokens:100,durationMs:10000,routeTimeoutMs:1000}}};
 return {bindings,input,activations:()=>activations,release,releaseActivation};
}
async function setup(t:TestContext,deep:boolean,hold=false,options:{first?:'THINK'|'READ'|'REST';holdActivation?:boolean;checkpointThrows?:boolean}={}){
 const root=mkdtempSync(join(tmpdir(),'cp1-sleep-')),runDirectory=join(root,'run');mkdirSync(runDirectory);writeFileSync(join(root,'INDEX.md'),'Synthetic CP1/Host/Store/Body; training owner is fixture, no model/media/device.');
 const config=cp1BodyFixtureConfig(root,runDirectory);let calls=0,prepared:ReturnType<typeof prepareFixture>|undefined,context:Cp1SleepContext|undefined;
 const counter=t.mock.method(childProcess,'spawnSync',((_command:unknown,_args:unknown,options:any)=>{const input=JSON.parse(options.input),stdout=JSON.stringify({tokens:input.messages.length,messagesSha256:input.messagesSha256});return {pid:0,output:[null,stdout,''],stdout,stderr:'',status:0,signal:null};}) as typeof childProcess.spawnSync);syncBuiltinESMExports();
 const requests:Array<ReadonlyArray<{role:string;content:string}>>=[];
 const original=globalThis.fetch;globalThis.fetch=async(_url,init)=>{requests.push(JSON.parse(String(init?.body)).messages);const index=calls++,option=index===0?(options.first==='THINK'?'THINK':options.first==='REST'?'REST':'ACT'):((options.first!==undefined&&index===1)||(options.first==='THINK'&&index===2))?'ACT':'SILENT';
 const payloads=option==='THINK'?{THINK:{note:'Synthetic private consideration of sleep.'}}:index===0&&options.first==='READ'?{ACT:{action:'READ',item:'1'}}:option==='ACT'?{ACT:{action:'RETAIN_COMMITMENT',selectedId:'sleep-0-plan'}}:{};
 return new Response(JSON.stringify({choices:[{index:0,finish_reason:'stop',message:{role:'assistant',content:JSON.stringify({version:5,z:Object.fromEntries(DECISION_OPTIONS.map(x=>[x,x===option?4:-4])),payloads})}}]}),{headers:{'content-type':'application/json'}});};
 const sent:unknown[]=[],results:CognitiveCycleResult[]=[];
 // The synthetic owner now waits for actual configured recovery instead of work completion.
 const bindings=createCp1LocalBindings({...config,...(options.first==='THINK'?{thinkContinuation:'once' as const}:{}),sleep:{...(options.checkpointThrows?{checkpoint(){throw new Error('SYNTHETIC_CHECKPOINT');}}:{}),physiology:{wakeTauMs:3600000,sleepTauMs:20,circadianPeriodMs:86400000,circadianAmplitude:0,sleepThreshold:.9,wakeThreshold:.1,minimumSleepMs:50,maximumSleepMs:5000},initial:{pressure:.5,circadianPhase:0},intervalMs:50,opportunityIntervalMs:1000,maximumOpportunities:0,
  plans:[{id:'plan',text:'Review today, consolidate if needed, then wake.',stages:{light:true,deep,dream:false},finish:deep?'ACTIVATE':'KEEP_CURRENT'}],prepare(ctx){context=ctx;prepared=prepareFixture(ctx,deep,hold,options.holdActivation);return prepared;}}},{send:p=>{sent.push(p);return 'handed_over';}});
 const driver=createPerceptualDriver(bindings,{onResult:(_id,r)=>results.push(r)});t.after(async()=>{prepared?.release();prepared?.releaseActivation();await driver.close();globalThis.fetch=original;counter.mock.restore();syncBuiltinESMExports();});
 let seq=0;const source=config.perception.interoception.source;
 assert.equal(driver.receive({iface:'edge-perception/0.3',kind:'link_echo',body_id:'synthetic-body',session:'s',seq:++seq,nonce:driver.probe().nonce,clocks:{'edge-mono':100}}).outcome,'ADMITTED');
 const values=Object.fromEntries(Object.keys(BODY_SUMMARY_UNITS).map(k=>[k,{unknown:'unsupported'}]));values.cpu_load={value:.3,n:30} as never;
 assert.equal(driver.receive({iface:'edge-perception/0.4',kind:'body_summary',body_id:'synthetic-body',session:'s',seq:++seq,clock:'edge-mono',t_start:70,t_end:100,t_reported:100,collector:'edge-intero/0.2; intero-summary/0.2',source,values,unreadable_limits:[]}).outcome,'ADMITTED');
 function hear(){return driver.receive({iface:'edge-perception/0.3',kind:'observed',sense:'mic',body_id:'synthetic-body',session:'s',seq:++seq,artifact:{asr:'synthetic'},label_ns:'synthetic',calib:{asr:null},t_start:100,t_end:100,clock:'edge-mono',clock_unc:0,valid_until:null,stage:'final',segment:seq,content:'Synthetic request',confidence:1,alternatives:[],lang:'en',affect_other:null,events:[],track_id:null,speaker_hyp:null,addressed:{value:'to_her',confidence:1},retain:'text',self_output:false,raw_ref:null});}
 function arrive(){return driver.receive({iface:'edge-perception/0.3',kind:'text_arrival',body_id:'synthetic-body',session:'s',seq:++seq,device:'chat',item:'synthetic-message',sender_label:'Synthetic',t_arrival:100,clock:'edge-mono',size:'short'});}
 function completeRead(){const c=sent.find((p:any)=>p.kind==='read') as any;assert(c);return driver.receive({iface:'edge-perception/0.3',kind:'read_result',body_id:'synthetic-body',session:'s',seq:++seq,action:c.action,nonce:c.nonce,device:c.device,item:c.item,sender_label:'Synthetic',text:'Rest soon.',from:c.from,upto:c.from+10,total:c.from+10,complete:true,read_s:1,interrupted_by:null,t_start:100,t_end:101,clock:'edge-mono'});}
 return {bindings,driver,results,hear,arrive,completeRead,prepared:()=>prepared,context:()=>context,calls:()=>calls,sent,requests};
}
for(const deep of [false,true])test('actual CP1 ACT sleep plan '+(deep?'activates and rebinds the original driver':'completes light sleep and resumes'),async t=>{
 const f=await setup(t,deep),old=f.bindings.host;assert.equal(f.hear().outcome,'ADMITTED');await f.driver.idle();
 assert.equal(f.results[0]!.kind,'SELECTED');assert.equal(f.results[0]!.kind==='SELECTED'&&f.results[0]!.option,'ACT');
 await until(()=>f.bindings.sleep!.snapshot().night===null);
 assert.equal(f.bindings.sleep!.snapshot().failed,null);assert.equal(f.bindings.host.snapshot().bodyMode,'AWAKE_IDLE');
 assert.equal(f.prepared()!.activations(),deep?1:0);
 if(deep){assert.notStrictEqual(f.bindings.host,old);assert.throws(()=>f.context()!.vault.store.validateRun(f.context()!.run));}
 else assert.strictEqual(f.bindings.host,old);
 assert.equal(f.hear().outcome,'ADMITTED');await f.driver.idle();assert.equal(f.results[1]!.kind,'SELECTED');assert.equal(f.calls(),2);
});

test('actual CP1 closing retains original Night settlement and finishes after the late owner receipt',async t=>{
 const f=await setup(t,false,true);assert.equal(f.hear().outcome,'ADMITTED');await f.driver.idle();
 await until(()=>f.bindings.sleep!.snapshot().night?.automatic?.ownerPhysicalPending===true);
 let closed=false;const closing=f.driver.close().then(()=>{closed=true;});await pause();assert.equal(closed,false);
 assert.equal(f.bindings.sleep!.commitments.read().length,0);f.prepared()!.release();await closing;
 assert.equal(closed,true);assert.equal(f.bindings.sleep!.snapshot().night,null);assert.equal(f.calls(),1);
});

for(const first of ['THINK','READ'] as const)test('actual CP1 '+first+' respects original continuation authority before retaining sleep',async t=>{
 const f=await setup(t,false,false,{first});
 if(first==='READ'){assert.equal(f.arrive().outcome,'ADMITTED');await until(()=>f.sent.some((p:any)=>p.kind==='read'));assert.equal(f.completeRead().outcome,'ADMITTED');}
 else assert.equal(f.hear().outcome,'ADMITTED');
 await f.driver.idle();const result=f.results[0]!,child=first==='THINK'?result.thinkContinuation?.result:result.readContinuation?.result;
 assert.equal(child?.kind,'SELECTED');
 if(first==='THINK'){
  // Native previous-note consumption forbids ACT. Keep that original boundary;
  // the next fresh opportunity can retain a plan after the private child ends.
  assert(child?.kind==='SELECTED'&&['REST','SILENT'].includes(child.option));assert.equal(f.prepared(),undefined);
  assert.equal(f.hear().outcome,'ADMITTED');await f.driver.idle();
  assert.equal(f.results[1]!.kind==='SELECTED'&&f.results[1]!.option,'ACT');
 }else assert.equal(child?.kind==='SELECTED'&&child.option,'ACT');
 assert(f.prepared(),'the successful original ACT must start its retained plan');await until(()=>f.bindings.sleep!.snapshot().night===null);
 assert.equal(f.bindings.sleep!.snapshot().failed,null);assert.equal(f.calls(),first==='THINK'?3:2);
});

test('actual CP1 closing settles the already pending activation and its real successor', {timeout:6000},async t=>{
 const f=await setup(t,true,false,{holdActivation:true});assert.equal(f.hear().outcome,'ADMITTED');await f.driver.idle();
 await until(()=>f.prepared()?.activations()===1);const old=f.bindings.host;let closed=false;
 const closing=f.driver.close().then(()=>{closed=true;});await pause();assert.equal(closed,false);
 f.prepared()!.releaseActivation();await until(()=>closed);await closing;
 assert.notStrictEqual(f.bindings.host,old);assert.equal(f.bindings.sleep!.snapshot().night,null);assert.equal(f.prepared()!.activations(),1);assert.equal(f.calls(),1);
});

test('a numerical checkpoint failure is reported without skipping native resource closure',async t=>{
 const f=await setup(t,false,false,{checkpointThrows:true});
 await assert.doesNotReject(f.driver.close());assert.equal((f.bindings.sleep!.snapshot() as any).checkpointError,'SYNTHETIC_CHECKPOINT');
 assert.throws(()=>f.bindings.perception.port.capture());assert.equal(f.calls(),0);
});


test('actual CP1 carries original sleep physiology in the same available-action request',async t=>{
 const f=await setup(t,false);assert.equal(f.hear().outcome,'ADMITTED');await f.driver.idle();
 assert.equal(f.requests.length,1);
 const instruction=f.requests[0]!.find(m=>m.role==='system')?.content;assert(instruction);
 assert.match(instruction,/REST does not enter sleep/);
 assert.match(instruction,/ACT with action RETAIN_COMMITMENT and selectedId equal to the id of an available sleep plan in pending/);
 assert.match(instruction,/Choose whether to sleep, not a sleep stage/);
 const action=f.requests[0]!.map(m=>{try{return JSON.parse(m.content);}catch{return null;}})
  .find(x=>x?.purpose==='available-internal-actions');
 assert(action);assert.equal(action.pending[0].id,'sleep-0-plan');
 assert.equal(action.sleep?.semantics,'ENGINEERED_TWO_PROCESS_SLEEP_DRIVE');
 assert.equal(action.sleep.phase,'AWAKE');assert.equal(action.sleep.recommendation,'NONE');
 assert(action.sleep.pressure>=.5&&action.sleep.pressure<.501);
 assert.equal(action.sleep.drive,action.sleep.pressure);assert.equal(action.sleep.sleepElapsedMs,0);
 assert.equal(typeof action.sleep.atMs,'number');assert.equal(f.results[0]?.kind,'SELECTED');
 await until(()=>f.bindings.sleep!.snapshot().night===null);
 assert.equal(f.bindings.sleep!.snapshot().failed,null);assert.equal(f.calls(),1);
});


test('actual CP1 REST leaves an available sleep plan unretained and stays awake',async t=>{
 const f=await setup(t,false,false,{first:'REST'});assert.equal(f.hear().outcome,'ADMITTED');await f.driver.idle();
 const result=f.results[0];assert.equal(result?.kind,'SELECTED');assert(result?.kind==='SELECTED');assert.equal(result.option,'REST');
 assert.equal(f.prepared(),undefined);assert.equal(f.bindings.sleep!.snapshot().night,null);
 assert.equal(f.bindings.sleep!.snapshot().physiology.phase,'AWAKE');assert.equal(f.bindings.host.snapshot().bodyMode,'AWAKE_IDLE');
 assert.equal(f.bindings.sleep!.commitments.read()[0]?.id,'sleep-0-plan');assert.equal(f.calls(),1);
});
