import assert from 'node:assert/strict';
import { mkdirSync, mkdtempSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import test from 'node:test';
import type { TestContext } from 'node:test';
import { generateKeySet } from '../src/anchored-codec.ts';
import { AnchoredVault } from '../src/anchored-vault.ts';
import { createAnchoredLiveChoiceWorker, createAnchoredPublishedMemoryLiveDeliveryHost } from '../src/anchored-published-memory-live-choice-host.ts';
import { createChatHttpService } from '../src/chat-http-service.ts';
import { DECISION_OPTIONS } from '../src/cognitive-decision-codec.ts';
import type { DecisionOption } from '../src/cognitive-decision-codec.ts';
import { MODEL_ONLY_DECISION_POLICY } from '../src/cognitive-decision-policy.ts';
import { COGNITIVE_DECISION_V5, COGNITIVE_DECISION_V5_RESPONSE_FORMAT } from '../src/cognitive-effector-decision.ts';
import { COGNITIVE_DECISION_V6, compactDecisionResponseFormat } from '../src/cognitive-compact-decision.ts';
import { bindCognitiveCycleHttpBudget, captureCognitiveCycleConfig } from '../src/cognitive-cycle-runtime.ts';
import type { CognitiveCycleConfig } from '../src/cognitive-cycle-runtime.ts';
import { EDGE_IFACE } from '../src/edge-percept-contract.ts';
import type { EffectorCommand } from '../src/edge-percept-contract.ts';
import { createLinuxMemoryAdmission } from '../src/linux-memory-admission.ts';
import { LocalSqliteAuthority } from '../src/local-sqlite-authority.ts';
import { createManualLiveChoiceClock } from '../src/passive-time.ts';
import { createPerceptualCycle, readNativePerceptualCommit } from '../src/perceptual-cycle.ts';
import type { RawTextPort } from '../src/raw-text-http.ts';
import { createSubjectSelfModelCore } from '../src/subject-self-model-core.ts';
import { visualCrop } from '../src/visual-glance-contract.ts';
import type { VisualCommand } from '../src/visual-glance-contract.ts';

const BODY='compact-body', SESSION='compact-session', CLOCK='compact-clock';
const identity={tenantId:'compact-tenant',subjectId:'compact-subject',personaId:'compact-persona',relationshipId:'compact-relationship'};
const modulation={explorationTemperature:.5,proactiveThreshold:.5,restBias:.5,verbosity:.5,riskAversion:.5};
const slots=()=>({goal:null,adoptedConclusion:null,openQuestion:null,nextStep:null});
const reply=(version:5|6,option:DecisionOption,payloads:unknown={})=>JSON.stringify({version,
  z:version===6?DECISION_OPTIONS.map(o=>o===option?4:-4):Object.fromEntries(DECISION_OPTIONS.map(o=>[o,o===option?4:-4])),payloads});
async function settled(predicate:()=>boolean){const end=performance.now()+5000;while(!predicate()){
  assert(performance.now()<end);await new Promise<void>(resolve=>setImmediate(resolve));}}

function fixture(t:TestContext,options:{compact?:boolean;visual?:boolean;continuation?:boolean;stable?:boolean;expire?:boolean;revoke?:boolean}={}){
  const directory=mkdtempSync(join(tmpdir(),'compact-host-'));t.diagnostic('RETAINED_SYNTHETIC_ROOT: '+directory);
  const cleanup:Array<()=>void>=[];t.after(()=>{for(const f of cleanup.reverse())f();});
  const wall=createManualLiveChoiceClock(100000),mono=createManualLiveChoiceClock(1000),edge=createManualLiveChoiceClock(100);
  const sent:EffectorCommand[]=[],calls:Parameters<RawTextPort['generate']>[0][]=[],counted:string[]=[],replies:string[]=[];
  mkdirSync(join(directory,'perception'));
  const owner=createPerceptualCycle({instanceDirectory:join(directory,'perception'),journalId:'compact-journal',
    body:{body_id:BODY,label:'Synthetic body'},clock:edge.read,monotonic:edge.read,observationVersion:'V2',
    ...(options.visual?{eyes:{clock:CLOCK,motion_threshold:{value:.1,source:'synthetic'}},
      visualGlance:{version:'visual-glance/2' as const,reflex:'REPORT_ONLY' as const}}:{}),
    send(command){sent.push(command);return 'handed_over';}});cleanup.push(()=>owner.close());
  assert.equal(owner.receive({iface:EDGE_IFACE,kind:'link_echo',body_id:BODY,session:SESSION,seq:1,
    nonce:owner.probe().nonce,clocks:{[CLOCK]:100}}).outcome,'ADMITTED');
  if(options.visual)assert.equal(owner.receive({iface:'edge-perception/0.4',kind:'sensory_status',sense:'camera',body_id:BODY,
    session:SESSION,seq:2,state:'open',frame_ready:true,action:null,nonce:null,why:null,t:100,clock:CLOCK}).outcome,'ADMITTED');
  const authority=LocalSqliteAuthority.create({directory:join(directory,'authority'),authorityId:'compact-authority',custodyDomain:'synthetic-custody'});
  cleanup.push(()=>authority.close());
  const vault=AnchoredVault.create({directory:join(directory,'vault'),vaultId:'compact-vault',identity:'synthetic',storageDomain:'synthetic-store',
    authority,keys:generateKeySet()},4,{clock:{wall:wall.read,monotonic:mono.read}});cleanup.push(()=>vault.close());
  const scope=vault.store.ensureScope(identity),run=vault.store.beginRun(vault.store.scope(scope.id));
  const memory=createLinuxMemoryAdmission({minimumAvailableBytes:1024,maxSampleAgeMs:1000},
    {platform:'linux',clock:mono.read,readMeminfo:()=> 'MemTotal: 8388608 kB\nMemAvailable: 4194304 kB\n'});cleanup.push(()=>memory.close());
  const raw:RawTextPort={generate(request){calls.push(request);assert.equal(request.validateBeforeSend(),true);assert(replies.length);
    return Promise.resolve(replies.shift()!);}};
  const worker=createAnchoredLiveChoiceWorker({vault,raw,memory,limits:{total:4,hourly:4,daily:4},clock:mono.read});
  const service=createChatHttpService({publicOrigin:'https://compact.synthetic.invalid',sender:{id:'sender',displayName:'Synthetic'},
    channel:{id:'channel',displayName:'Synthetic'},clock:{wall:wall.read,monotonic:mono.read}});cleanup.push(()=>service.owner.close());
  const self=createSubjectSelfModelCore({identity:{coreId:'compact-self',scopeIdentity:identity,primaryLanguage:'en',facts:[]}});
  const config:CognitiveCycleConfig={context:{strategy:'structured',maxInputTokens:8192,maxMessageBytes:32768,
    tokenizerId:'synthetic-count',countMessages:messages=>{counted.push(JSON.stringify(messages));return messages.length;},
    ...(options.stable?{promptLayout:'stable-prefix' as const}:{})},
    self:()=>{if(options.expire)edge.advanceTo(106);
      if(options.revoke)assert.equal(owner.receive({iface:EDGE_IFACE,kind:'link_echo',body_id:BODY,session:'replacement-session',seq:1,
        nonce:owner.probe().nonce,clocks:{[CLOCK]:100}}).outcome,'ADMITTED');
      return self.context({kind:'identity'});},perception:owner.port,
    ...(options.compact===false?{}:{decisionWire:'compact-v6'}),
    ...(options.visual?{visualGlance:true}:{}),
    ...(options.visual||options.stable?{situated:{version:'situated-v1',channels:{voice:true,text:true},declared:[]}}:{}),
    ...(options.continuation?{thinkContinuation:'once'}:{}),
    diagnostics:{version:'V2',maxBytes:131072},decision:{parameters:{...MODEL_ONLY_DECISION_POLICY,selection:'top'},seed:11,
      read:()=>({modulation,initiative:false})}};
  const host=createAnchoredPublishedMemoryLiveDeliveryHost({worker,run,identity,service,
    route:{lease:'compact-route',senderId:'sender',channelId:'channel',decide:true,takeInput:true,express:true},
    contextGrant:{purpose:'PUBLISHED_MEMORY_FOR_EXPLICIT_LIVE_CHOICE',refs:[],read:true,choiceUse:true,disclosure:'BOUND_ROUTE'},
    timeoutMs:5000,clock:mono.read,cognitiveCycle:config});cleanup.push(()=>host.close());
  return{host,owner,sent,calls,counted,replies,config,
    async call(id:string){const result=await host.considerCognitive({requestId:id,selection:host.select(slots())});
      await settled(()=>!host.snapshot().actualPending);return result;}};
}

test('opt-in native Host counts the V6 prompt and submits one original SAY; default stays V5',async t=>{
  for(const compact of [false,true])await t.test(String(compact),async st=>{
    const f=fixture(st,{compact}),version=compact?6:5;f.replies.push(reply(version,'SPEAK',{SPEAK:{mode:'SAY',say:'Synthetic answer.'}}));
    const result=await f.call('one');assert.equal(result.kind,'SELECTED');assert.equal(result.kind==='SELECTED'&&result.option,'SPEAK');
    assert.equal(f.calls.length,1);assert.equal(f.sent.length,1);assert.equal(f.sent[0]!.kind,'say');
    assert.deepEqual(f.calls[0]!.responseFormat,compact?compactDecisionResponseFormat(false):COGNITIVE_DECISION_V5_RESPONSE_FORMAT);
    assert.equal(f.calls[0]!.messages[0]!.content,compact?COGNITIVE_DECISION_V6:COGNITIVE_DECISION_V5);
    assert(f.counted.includes(JSON.stringify(f.calls[0]!.messages)));assert(readNativePerceptualCommit(f.owner.port,'one'));
  });
});

test('native Host does not dispatch a mixed-version response',async t=>{
  for(const compact of [false,true])await t.test(String(compact),async st=>{
    const f=fixture(st,{compact});f.replies.push(reply(compact?5:6,'SPEAK',{SPEAK:{mode:'SAY',say:'Rejected.'}}));
    const result=await f.call('mixed');assert.notEqual(result.kind,'SELECTED');assert.equal(f.sent.length,0);assert.equal(f.calls.length,1);
  });
});

test('V6 visual ACT goes through original native LOOK dispatch',async t=>{
  const f=fixture(t,{visual:true});f.replies.push(reply(6,'ACT',{ACT:{action:'LOOK',gaze:{x:.5,y:.5,zoom:2}}}));
  const result=await f.call('look');assert.equal(result.kind,'SELECTED');assert.equal(f.sent.length,1);assert.equal(f.sent[0]!.kind,'look');
  assert.deepEqual(f.calls[0]!.responseFormat,compactDecisionResponseFormat(true));
});

test('V6 uses the original once-only THINK continuation with the same wire on both calls',async t=>{
  const f=fixture(t,{continuation:true});f.replies.push(reply(6,'THINK',{THINK:{note:'Synthetic private note.'}}),reply(6,'SILENT'));
  await f.call('think');assert.equal(f.calls.length,2);assert.equal(f.sent.length,0);
  for(const call of f.calls){assert.deepEqual(call.responseFormat,compactDecisionResponseFormat(false));
    assert.equal(call.messages[0]!.content,COGNITIVE_DECISION_V6);assert(f.counted.includes(JSON.stringify(call.messages)));}
});

test('compact option is captured before callbacks and byte budget uses actual schema',t=>{
  const f=fixture(t),config=f.config;
  assert.equal(captureCognitiveCycleConfig(config).decisionWire,'compact-v6');
  const {perception,...without}=config;assert(perception);assert.throws(()=>captureCognitiveCycleConfig(without));
  assert.throws(()=>captureCognitiveCycleConfig({...config,decisionWire:'unexpected'} as unknown as CognitiveCycleConfig));
  const http={endpoint:'http://127.0.0.1:1/v1/chat/completions',model:'synthetic',protocol:'openai-chat-completions' as const,maxTokens:128,maxRequestBytes:131072};
  const compact=bindCognitiveCycleHttpBudget(config,http);
  const {decisionWire,...old}=config;assert(decisionWire);
  const original=bindCognitiveCycleHttpBudget(old,http);
  assert.equal(compact.context.maxMessageBytes-original.context.maxMessageBytes,
    Buffer.byteLength(JSON.stringify(COGNITIVE_DECISION_V5_RESPONSE_FORMAT))-Buffer.byteLength(JSON.stringify(compactDecisionResponseFormat(false))));
});

function stableEnvelope(messages:Parameters<RawTextPort['generate']>[0]['messages']) {
  assert.equal(messages[1]!.role,'system');assert.equal(messages[2]!.role,'user');
  assert.ok(typeof messages[1]!.content==='string');assert.match(messages[1]!.content,/How to read what you perceive/);
  assert.ok(typeof messages[2]!.content==='string');assert.equal(JSON.parse(messages[2]!.content).purpose,'bounded-cognitive-cycle-context');
  assert.equal(messages[3]!.role,'user');assert.ok(typeof messages[3]!.content==='string');
  assert(Object.hasOwn(JSON.parse(messages[3]!.content),'now'));
  const tail=messages.at(-1)!;assert.equal(tail.role,'system');assert.ok(typeof tail.content==='string');
  assert.match(tail.content,/Right now:/);
}

test('stable native SAY keeps both original wires and the counted envelope, after config mutation',async t=>{
  for(const compact of [false,true])await t.test(String(compact),async st=>{
    const f=fixture(st,{compact,stable:true});Object.assign(f.config.context,{promptLayout:'invalid-after-capture'});
    f.replies.push(reply(compact?6:5,'SPEAK',{SPEAK:{mode:'SAY',say:'Stable synthetic answer.'}}));
    const result=await f.call('stable-say');assert.equal(result.kind,'SELECTED');assert.equal(f.sent[0]?.kind,'say');
    const request=f.calls[0]!;stableEnvelope(request.messages);
    assert.equal(request.messages[0]!.content,compact?COGNITIVE_DECISION_V6:COGNITIVE_DECISION_V5);
    assert.deepEqual(request.responseFormat,compact?compactDecisionResponseFormat(false):COGNITIVE_DECISION_V5_RESPONSE_FORMAT);
    assert(f.counted.includes(JSON.stringify(request.messages)));
  });
});

test('stable native LOOK still dispatches the original visual ACT',async t=>{
  const f=fixture(t,{visual:true,stable:true});f.replies.push(reply(6,'ACT',{ACT:{action:'LOOK',gaze:{x:.5,y:.5,zoom:2}}}));
  const result=await f.call('stable-look');assert.equal(result.kind,'SELECTED');
  assert.equal(f.sent.length,1);assert.equal(f.sent[0]!.kind,'look');stableEnvelope(f.calls[0]!.messages);
  assert.deepEqual(f.calls[0]!.responseFormat,compactDecisionResponseFormat(true));
});

test('stable THINK continuation retains one protocol/legend prefix while the private note and now update',async t=>{
  const f=fixture(t,{continuation:true,stable:true});f.replies.push(reply(6,'THINK',{THINK:{note:'One stable private note.'}}),reply(6,'SILENT'));
  await f.call('stable-think');assert.equal(f.calls.length,2);assert.equal(f.sent.length,0);
  for(const call of f.calls){stableEnvelope(call.messages);assert(f.counted.includes(JSON.stringify(call.messages)));}
  assert.deepEqual(f.calls[0]!.messages.slice(0,2),f.calls[1]!.messages.slice(0,2));
  const first=f.calls[0]!.messages[2]!.content,next=f.calls[1]!.messages[2]!.content;
  assert.ok(typeof first==='string'&&typeof next==='string');assert.equal(JSON.parse(first).think,null);
  assert.equal(JSON.parse(next).think.text,'One stable private note.');
  assert.notEqual(f.calls[0]!.messages.at(-1)!.content,f.calls[1]!.messages.at(-1)!.content);
});

test('stable config capture and HTTP binding preserve only the trusted layout and reject caller split metadata',t=>{
  const f=fixture(t,{stable:true}),http={endpoint:'http://127.0.0.1:1/v1/chat/completions',model:'synthetic',protocol:'openai-chat-completions' as const,maxTokens:128};
  assert.equal(captureCognitiveCycleConfig(f.config).context.promptLayout,'stable-prefix');
  assert.equal(bindCognitiveCycleHttpBudget(f.config,http).context.promptLayout,'stable-prefix');
  for(const fields of [{promptLayout:'other'},{protocolPrefixLength:1}])
    assert.throws(()=>captureCognitiveCycleConfig({...f.config,context:{...f.config.context,...fields}} as unknown as CognitiveCycleConfig));
  let reads=0;const context={...f.config.context};Object.defineProperty(context,'promptLayout',{enumerable:true,get(){reads++;return 'stable-prefix';}});
  assert.throws(()=>captureCognitiveCycleConfig({...f.config,context}));assert.equal(reads,0);
});

for(const cause of ['expiry','revoke'] as const) test(`stable layout cannot refresh a captured pair after ${cause} in the original self callback`,async t=>{
  const f=fixture(t,{visual:true,stable:true,...(cause==='expiry'?{expire:true}:{revoke:true})});
  const dispatch=f.owner.port.commit({requestId:'prior-look',snapshot:f.owner.port.capture(),
    action:{kind:'visual',action:{action:'LOOK'}},selectedOption:'ACT',validateBeforeSend:()=>true});
  assert.equal(dispatch.commands[0]?.kind,'LOOK');
  const command=f.sent[0] as VisualCommand,crop=visualCrop(640,480,command.gaze);
  const jpeg=(w:number,h:number)=>'data:image/jpeg;base64,'+Buffer.from([255,216,255,226,0,2,255,192,0,11,8,h>>8,h&255,w>>8,w&255,1,1,17,0,
    255,218,0,8,1,1,0,0,63,0,63,255,217]).toString('base64');
  assert.equal(f.owner.receive({iface:'visual-glance/2',kind:'look_result',body_id:BODY,session:SESSION,seq:3,action:command.action,
    nonce:command.nonce,status:'seen',why:null,t:100,clock:CLOCK,gaze:command.gaze,
    frame:{source:'synthetic',sourceEpoch:'stable-expiry',sampleSeq:1,t:100,clock:CLOCK,width:640,height:480},crop,
    features:{sourceVersion:'edge-visual-features/1',sourceEpoch:'stable-expiry',sampleSeq:1,values:[.8,0,.2,0,.5,.3,.1,-.5,.5,0,0,crop.width*crop.height/(640*480)],
      known:[true,false,true,false,true,true,true,true,true,true,true,true]},lightReference:null,
    images:[{type:'image_url',image_url:{url:jpeg(384,216)}},{type:'image_url',image_url:{url:jpeg(448,448)}}]}).outcome,'ADMITTED');
  f.replies.push(reply(6,'SILENT'));const result=await f.call('expired-stable');
  assert.notEqual(result.kind,'SELECTED');assert.equal(f.calls.length,0);assert.equal(f.counted.length,0);
  assert.equal(f.sent.length,1,'only the original prior LOOK, no expired-call dispatch');
});
