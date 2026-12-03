import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { mkdtempSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import test from 'node:test';
import type { TestContext } from 'node:test';
import { createCoreActivityObservation } from '../src/core-activity-observation.ts';
import { createManualLiveChoiceClock } from '../src/passive-time.ts';
import { createPerceptualCycle, bindNativePerceptualAffectContinuous } from '../src/perceptual-cycle.ts';
import { liveNetworkN2TensorLayout, loadLiveNetworkN2, startLiveNetworkN2, readLiveNetworkN2 } from '../src/affect-live-network-n2.ts';
import type { LiveNetworkN2Event } from '../src/affect-live-network-n2.ts';
import { NATIVE_N2_SOURCE_VERSION, nativeEventForN2 } from '../src/affect-feature-input.ts';
import { createCognitiveCycleRuntime, captureCognitiveCycleConfig } from '../src/cognitive-cycle-runtime.ts';
import type { CognitiveCycleConfig, CognitiveDecisionTrace, CognitiveNativeSources } from '../src/cognitive-cycle-runtime.ts';
import { actionValueV2TensorLayout, loadActionValueV2 } from '../src/cognitive-action-value-v2.ts';
import { createSubjectSelfModelCore } from '../src/subject-self-model-core.ts';
import { DECISION_OPTIONS } from '../src/cognitive-decision-codec.ts';
import { MODEL_ONLY_DECISION_POLICY } from '../src/cognitive-decision-policy.ts';
import type { DecisionMask } from '../src/cognitive-decision-policy.ts';
const digest = (b: Uint8Array) => createHash('sha256').update(b).digest('hex');
const modulation = { explorationTemperature:.5, proactiveThreshold:.5, restBias:.5, verbosity:.5, riskAversion:.5 };
function backbone(task = false) {
 const shape = {hidden:1,projection:1,layers:1 as const,gainMode:'fixed' as const,physiologyProfile:'P16-v1' as const,...(task?{taskFeedbackProfile:'observed-task-v1' as const}:{})};
 const rows=liveNetworkN2TensorLayout(shape),bytes=Buffer.alloc(rows.reduce((n,r)=>n+r.length,0)*4);
 const put=(name:string,i:number,value:number)=>bytes.writeFloatLE(value,4*(rows.find(r=>r.name===name)!.offset+i));
 for(const row of rows) if(row.name.endsWith('.tauMs')) put(row.name,0,60000);
 put('groups.P16.weight',0,2);put('layers.0.weight_ih',2,1);
 const sha=digest(bytes);
 return loadLiveNetworkN2({format:'affect-live-n2',...shape,weightsSha256:sha,measurementProfile:'source-sample-v1',
  physiologyMaxAgeMs:30000,sourceVersions:{native19:NATIVE_N2_SOURCE_VERSION,B12:'synthetic-b',D6:'synthetic-d',
   E64:'disabled',P16:'core-physiology/1',...(task?{T15:'core-task-feedback/1'}:{})},e64Binding:null},bytes,sha);
}
function sample(seq:number,atMs:number,pressure=.8) {
 return {sourceVersion:'core-physiology/1' as const,ownerEpoch:'synthetic-physiology',clockDomain:'synthetic-ms',
 configDigest:'1'.repeat(64),sampleSeq:seq,atMs,values:[pressure,.2,0,1,0,0,atMs/1000,0,0,0,0,0,1,0,0,0],
 known:[true,true,true,true,true,false,true,true,true,true,false,false,true,true,true,true]};
}
function cycle(t:TestContext, task = false) {
 const clock=createManualLiveChoiceClock(0);
 const owner=createPerceptualCycle({instanceDirectory:mkdtempSync(join(tmpdir(),'physiology-continuous-')),
 journalId:'synthetic-physiology',body:{body_id:'synthetic-body',label:'Synthetic'},observationVersion:'V2',
 affectNetwork:'n2',physiology:true,...(task?{taskFeedback:true as const}:{}),clock:clock.sample,monotonic:clock.sample,send:()=> 'handed_over'});
 t.after(()=>owner.close()); return {owner,clock};
}
test('observed activity integrates intervals and never infers energy or an unobserved physical tail',()=>{
 const a=createCoreActivityObservation(0);a.align(0);a.begin(10);a.end(30);
 assert.equal(a.read(0,40,false),.5);assert.equal(a.read(40,50,true),null);
 a.begin(60);a.begin(65);a.end(70);assert.equal(a.read(50,80,false),null);
 assert.equal(a.read(80,90,false),0);
 a.begin(95);a.end(100);a.markUnknown();assert.equal(a.read(90,110,false),null,'late Raw settlement before next cut stays unknown');
 assert.equal(a.read(110,120,true),null);assert.equal(a.read(120,130,false),null,'interval starting held stays unknown');
 assert.equal(a.read(130,140,false),0);assert.throws(()=>a.read(90,80,false),/CLOCK/);
});
test('continuous native owner consumes more than the old queue limit without an N request; captures stay frozen',t=>{
 const {owner,clock}=cycle(t),w=backbone();let state=startLiveNetworkN2(w,0),count=0;
 const binding=bindNativePerceptualAffectContinuous(owner.port,{physiologyProfile:'P16-v1',measurementProfile:'source-sample-v1',
 consume(input){assert.equal(input.overflow,false);const events=(input.n2Events??[]).map(e=>'arrivalMs' in e?e:nativeEventForN2(e));
 count+=events.length;state=readLiveNetworkN2(w,state,input.asOfMs,events).session;},
 capture(at){state=readLiveNetworkN2(w,state,at,[]).session;return state;}});assert(binding);
 for(let i=0;i<300;i++){clock.advanceTo(i);assert.equal(owner.observePhysiology!(sample(i,i*1000)),'APPLIED');}
 assert.equal(count,300);assert.equal(state.fallback,null);assert(state.hidden[0]![0]!>0);
 const first=owner.port.capture(),frozen=binding.read(first);assert(frozen);const before=JSON.stringify(frozen.session);
 clock.advanceTo(301);owner.observePhysiology!(sample(300,301000,.1));
 assert.equal(JSON.stringify(binding.read(first)!.session),before);assert.notDeepEqual(binding.read(owner.port.capture())!.session,frozen.session);
 assert.equal(owner.observePhysiology!(sample(300,301000,.1)),'DUPLICATE');assert.equal(count,301);
 assert.throws(()=>owner.observePhysiology!(sample(300,301000,.2)));
 binding.close();
 assert.equal(bindNativePerceptualAffectContinuous(owner.port,{physiologyProfile:'P16-v1',consume(){},capture(){return null;}})!==null,true);
});
function runtimeFixture(t:TestContext, task = false) {
 let goal: import('../src/cognitive-action-value.ts').ActionValueGoal|null=null;
 const f=cycle(t,task),w=backbone(task),rows=actionValueV2TensorLayout(1,1),bytes=Buffer.alloc(rows.reduce((n,r)=>n+r.length,0)*4);
 const put=(name:string,i:number,value:number)=>bytes.writeFloatLE(value,4*(rows.find(r=>r.name===name)!.offset+i));
 put('hidden.weight',15,2);put('out.weight',1,2); // One-hot ENTER_SLEEP, not action text or id.
 const sha=digest(bytes),q=loadActionValueV2({format:'cognitive-action-value-v2',hidden:1,bottleneck:1,goalSchema:'task-goal4-v1',
 candidateProfile:'act-kind-v1',taskTarget:{kind:'same-goal-monte-carlo',halfLifeMs:60000,targetScale:1},
 physiologyTarget:{kind:'continuous-physiology-v1',halfLifeMs:1200000,horizonMs:2400000,targetScale:2},
 supportedTaskOptions:[],supportedPhysiologyOptions:DECISION_OPTIONS,
 backbone:{format:w.format,physiologyProfile:'P16-v1',manifestSha256:'2'.repeat(64),weightsSha256:w.sha256},weightsSha256:sha},bytes,sha);
 const self=createSubjectSelfModelCore({identity:{coreId:'synthetic-self',primaryLanguage:'en',facts:[],
 scopeIdentity:{tenantId:'synthetic',subjectId:'synthetic',personaId:'synthetic',relationshipId:'synthetic'}}});
 const item={id:'opaque-1',text:'Synthetic available action',refs:[]};let kind:'ENTER_SLEEP'|'RETAIN_OTHER'='ENTER_SLEEP';
 const c:CognitiveCycleConfig={context:{strategy:'structured',maxInputTokens:8192,maxMessageBytes:65536,tokenizerId:'synthetic',countMessages:()=>1},
 self:()=>self.context({kind:'identity'}),perception:f.owner.port,diagnostics:{maxBytes:65536,version:'V2'},
 decision:{parameters:{...MODEL_ONLY_DECISION_POLICY,selection:'top'},seed:1,read:()=>({modulation,initiative:false}),
 affect:{mode:'network-n2',weights:w,usePredictedModulation:false}},actionValueV2:{weights:q,goal:()=>goal},
 commitments:{read:()=>[item],current:v=>v.id===item.id,retain(){},kind:()=>kind}};
 const runtime=createCognitiveCycleRuntime(captureCognitiveCycleConfig(c));t.after(()=>runtime.dispose());
 f.owner.observePhysiology!(sample(0,0));
 const sources:CognitiveNativeSources={run:{id:'synthetic-run',generation:1,consentRevision:1,runtimeEpoch:1,artifactId:null},asOf:0,
 refs:[],dependencyRefs:[],memories:[],current:()=>true,timeCurrent:()=>true,complete(){throw new Error('NO_RECALL');}};
 const prepare=()=>{const view=f.owner.port.capture();return{view,p:runtime.prepare({requestId:'synthetic',sources,
 protocolMessages:[{role:'system',content:'Synthetic'}],currentInput:null,think:null,body:null,readMail:false,callsRemaining:1,perception:view})};};
 const choose=(prepared:ReturnType<typeof prepare>,act=true,allowed=true)=>{
 const text=JSON.stringify({version:5,z:Object.fromEntries(DECISION_OPTIONS.map(o=>[o,o==='ACT'||o==='REST'?0:-4])),
 payloads:act?{ACT:{action:'RETAIN_COMMITMENT',selectedId:item.id}}:{}});
 const observed:{decision:CognitiveDecisionTrace|null}={decision:null};
 runtime.choose(text,prepared.p,Object.fromEntries(DECISION_OPTIONS.map(o=>[o,o!=='ACT'||allowed])) as DecisionMask,false,observed,prepared.view);
 return observed.decision!;
 };
 return{...f,prepare,choose,setGoal:(value:typeof goal)=>{goal=value;},setKind:(v:typeof kind)=>{kind=v;},runtime};
}
test('null task still has physiological value; actual payload and original owner subtype determine legal candidates',t=>{
 const f=runtimeFixture(t),p=f.prepare(),trace=f.choose(p);
 assert.equal(trace.actionValueV2!.source,'learned-candidate-value');assert.equal(trace.actionValueV2!.values!.task,null);
 assert(trace.actionValueV2!.values!.physiology.ACT>.9);assert.equal(trace.actionValueV2!.candidates.find(x=>x.option==='ACT')!.act,'ENTER_SLEEP');
 assert(!f.choose(p,false).actionValueV2!.candidates.some(x=>x.option==='ACT'));
 assert(!f.choose(p,true,false).actionValueV2!.candidates.some(x=>x.option==='ACT'));
 f.setKind('RETAIN_OTHER');assert.equal(f.choose(f.prepare()).actionValueV2!.values!.physiology.ACT,0);
 assert(trace.selection.biases.ACT<=.25);
});

test('trusted task completion may end value without losing retryable goals or original feedback identity',t=>{
 const f=runtimeFixture(t,true),goal={id:'synthetic-task',revision:1,values:[1,1,.5,.5] as const};
 const feedback=(id:string,status:'achieved'|'not-achieved'|'unknown')=>({schema:'task-feedback-v1',kind:'task_result',
 sourceRef:{sourceId:'synthetic-task',observationId:id},goal,status,cause:null});
 f.owner.observeTaskFeedback!({schema:'task-feedback-v1',kind:'goal_set',sourceRef:{sourceId:'synthetic-task',observationId:'initial'},goal,previousGoal:null});
 f.setGoal(goal);const before=f.prepare();assert.equal(before.p.current(),true);
 f.owner.observeTaskFeedback!(feedback('unknown','unknown'));assert.doesNotThrow(()=>f.prepare());
 f.setGoal(null);assert.throws(()=>f.prepare(),/COGNITIVE_CYCLE_UNAVAILABLE/);f.setGoal(goal);
 f.owner.observeTaskFeedback!(feedback('done','achieved'));f.setGoal(null);
 const after=f.prepare();assert.equal(f.choose(after).actionValueV2!.goal,null);assert.equal(before.p.current(),false);
 assert.equal(f.owner.observeTaskFeedback!(feedback('done','achieved')).outcome,'DUPLICATE');
 f.owner.observeTaskFeedback!(feedback('late-unknown','unknown'));assert.doesNotThrow(()=>f.prepare());
 f.setGoal(goal);assert.doesNotThrow(()=>f.prepare(),'an observed result does not force trusted task termination');
 const next={...goal,revision:2};f.owner.observeTaskFeedback!({schema:'task-feedback-v1',kind:'goal_set',
 sourceRef:{sourceId:'synthetic-task',observationId:'new'},goal:next,previousGoal:{id:goal.id,revision:1}});
 f.setGoal(null);assert.throws(()=>f.prepare(),/COGNITIVE_CYCLE_UNAVAILABLE/,'old revision cannot end a new task');
 f.setGoal(next);assert.doesNotThrow(()=>f.prepare());
 f.owner.observeTaskFeedback!({...feedback('failed','not-achieved'),goal:next});
 assert.doesNotThrow(()=>f.prepare(),'failed attempt may be retried under the same current goal');
 f.setGoal(null);assert.doesNotThrow(()=>f.prepare(),'trusted owner may instead end at an observed deadline');
});
