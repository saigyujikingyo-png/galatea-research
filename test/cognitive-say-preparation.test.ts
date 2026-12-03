import assert from 'node:assert/strict';
import { mkdirSync, mkdtempSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import test from 'node:test';
import type { TestContext } from 'node:test';
import { generateKeySet } from '../src/anchored-codec.ts';
import { AnchoredVault } from '../src/anchored-vault.ts';
import { createAnchoredLiveChoiceWorker, createAnchoredPublishedMemoryLiveDeliveryHost } from '../src/anchored-published-memory-live-choice-host.ts';
import { createChatHttpService } from '../src/chat-http-service.ts';
import { DECISION_OPTIONS } from '../src/cognitive-decision-codec.ts';
import { MODEL_ONLY_DECISION_POLICY } from '../src/cognitive-decision-policy.ts';
import type { CognitiveCycleConfig } from '../src/cognitive-cycle-runtime.ts';
import { EDGE_IFACE } from '../src/edge-percept-contract.ts';
import type { EffectorCommand, SayCommand, SpeechPreparationMessage, PlaybackRecord } from '../src/edge-percept-contract.ts';
import { createLinuxMemoryAdmission } from '../src/linux-memory-admission.ts';
import { LocalSqliteAuthority } from '../src/local-sqlite-authority.ts';
import { createManualLiveChoiceClock } from '../src/passive-time.ts';
import { createPerceptualCycle, readNativePerceptualCommit } from '../src/perceptual-cycle.ts';
import { createRawTextHttpPortWithDiagnostics } from '../src/raw-text-http.ts';
import { createSubjectSelfModelCore } from '../src/subject-self-model-core.ts';

const BODY='first-body',SESSION='first-session',CLOCK='first-clock';
const identity={tenantId:'first-tenant',subjectId:'first-subject',personaId:'first-persona',relationshipId:'first-relationship'};
const slots=()=>({goal:null,adoptedConclusion:null,openQuestion:null,nextStep:null});
const head=(payloads:unknown={SPEAK:{mode:'SAY',say:'First clause.'}},z:readonly number[]=DECISION_OPTIONS.map(o=>o==='SPEAK'?4:-4))=>JSON.stringify({version:6,z,payloads});
const prefix=(raw=head())=>' {"stream_version":1,"head":'+raw;
const candidate=(text=' Tail clause.',option='SPEAK')=>JSON.stringify({option,text});
const tick=()=>new Promise<void>(resolve=>setImmediate(resolve));
async function until(predicate:()=>boolean){const end=performance.now()+4000;while(!predicate()){
  assert(performance.now()<end,'synthetic condition did not occur');await tick();}}
const http={endpoint:'http://127.0.0.1:1/v1/chat/completions',model:'synthetic-first',protocol:'openai-chat-completions' as const,maxTokens:256};

function fixture(t:TestContext,options:{enabled?:boolean;voice?:boolean;cancel?:()=>Promise<void>;prepare?:(packet:SpeechPreparationMessage)=>void}={}) {
  const directory=mkdtempSync(join(tmpdir(),'cognitive-say-preparation-'));t.diagnostic('RETAINED_SYNTHETIC_ROOT: '+directory);
  const cleanup:Array<()=>void>=[];t.after(()=>{for(const f of cleanup.reverse())f();});
  const wall=createManualLiveChoiceClock(100000),mono=createManualLiveChoiceClock(1000),edge=createManualLiveChoiceClock(100);
  const sent:EffectorCommand[]=[],packets:SpeechPreparationMessage[]=[],playbacks:PlaybackRecord[]=[],bodies:string[]=[],counted:string[]=[];let seq=1,reads=0;
  mkdirSync(join(directory,'perception'));
  const owner=createPerceptualCycle({instanceDirectory:join(directory,'perception'),journalId:'first-journal',
    body:{body_id:BODY,label:'Synthetic body'},clock:edge.read,monotonic:edge.read,observationVersion:'V2',
    send(c){sent.push(c);return 'handed_over';},...(options.enabled===false?{}:{speechPreparation:true as const}),
    sendSpeechPreparation(packet){packets.push(packet);options.prepare?.(packet);return 'handed_over';}});cleanup.push(()=>owner.close());
  assert.equal(owner.receive({iface:EDGE_IFACE,kind:'link_echo',body_id:BODY,session:SESSION,seq,
    nonce:owner.probe().nonce,clocks:{[CLOCK]:100}}).outcome,'ADMITTED');
  const authority=LocalSqliteAuthority.create({directory:join(directory,'authority'),authorityId:'first-authority',custodyDomain:'synthetic-custody'});
  cleanup.push(()=>authority.close());
  const vault=AnchoredVault.create({directory:join(directory,'vault'),vaultId:'first-vault',identity:'synthetic',storageDomain:'synthetic-store',
    authority,keys:generateKeySet()},4,{clock:{wall:wall.read,monotonic:mono.read}});cleanup.push(()=>vault.close());
  const scope=vault.store.ensureScope(identity),run=vault.store.beginRun(vault.store.scope(scope.id));
  const memory=createLinuxMemoryAdmission({minimumAvailableBytes:1024,maxSampleAgeMs:1000},
    {platform:'linux',clock:mono.read,readMeminfo:()=> 'MemTotal: 8388608 kB\nMemAvailable: 4194304 kB\n'});cleanup.push(()=>memory.close());
  let writer!:ReadableStreamDefaultController<Uint8Array>;
  const responseBody=new ReadableStream<Uint8Array>({start(c){writer=c;},...(options.cancel?{cancel:options.cancel}:{})});
  const raw=createRawTextHttpPortWithDiagnostics(http,{fetch:async(_url,init)=>{
    bodies.push(String(init?.body));return new Response(responseBody,{headers:{'content-type':'text/event-stream'}});}});
  const worker=createAnchoredLiveChoiceWorker({vault,raw:raw.port,memory,limits:{total:4,hourly:4,daily:4},clock:mono.read});
  const service=createChatHttpService({publicOrigin:'https://first.synthetic.invalid',sender:{id:'sender',displayName:'Synthetic'},
    channel:{id:'channel',displayName:'Synthetic'},clock:{wall:wall.read,monotonic:mono.read}});cleanup.push(()=>service.owner.close());
  const self=createSubjectSelfModelCore({identity:{coreId:'first-self',scopeIdentity:identity,primaryLanguage:'en',facts:[]}});
  const config:CognitiveCycleConfig={context:{strategy:'structured',maxInputTokens:8192,maxMessageBytes:32768,
    tokenizerId:'synthetic-count',countMessages:messages=>{counted.push(JSON.stringify(messages));return messages.length;}},
    self:()=>self.context({kind:'identity'}),perception:owner.port,decisionWire:'first-clause-v1',
    ...(options.voice===false?{situated:{version:'situated-v1' as const,channels:{voice:false,text:true},declared:[]}}:{}),
    diagnostics:{version:'V2',maxBytes:131072},decision:{parameters:{...MODEL_ONLY_DECISION_POLICY,selection:'top'},seed:11,
      read:()=>{reads++;return {modulation:{explorationTemperature:.5,proactiveThreshold:.5,restBias:.5,
        verbosity:.5,riskAversion:.5},initiative:false};}}};
  const host=createAnchoredPublishedMemoryLiveDeliveryHost({worker,run,identity,service,
    route:{lease:'first-route',senderId:'sender',channelId:'channel',decide:true,takeInput:true,express:true},
    contextGrant:{purpose:'PUBLISHED_MEMORY_FOR_EXPLICIT_LIVE_CHOICE',refs:[],read:true,choiceUse:true,disclosure:'BOUND_ROUTE'},
    timeoutMs:5000,clock:mono.read,cognitiveCycle:config});cleanup.push(()=>host.close());
  const bytes=(text:string)=>writer.enqueue(Buffer.from(text));
  const delta=(content:string|null,finish:string|null=null)=>bytes('data: '+JSON.stringify({id:'synthetic-stream',object:'chat.completion.chunk',
    model:'synthetic-first',choices:[{index:0,delta:{content},finish_reason:finish}]})+'\n\n');
  const end=()=>{delta(null,'stop');bytes('data: [DONE]\n\n');writer.close();};
  const played=(command:SayCommand,complete=true)=>{const record:PlaybackRecord={iface:EDGE_IFACE,kind:'playback',body_id:BODY,session:command.session,
    seq:++seq,action:command.action,nonce:command.nonce,played_units:complete?[...command.text].length:0,
    total_units:[...command.text].length,complete,interrupted_by:complete?null:'stopped',t_start:100,t_end:100,clock:CLOCK};
    playbacks.push(record);return owner.receive(record);};
  return {host,owner,sent,packets,playbacks,directory,bodies,counted,config,raw,delta,end,bytes,played,mono,edge,get reads(){return reads;},
    call(id='one'){return host.considerCognitive({requestId:id,selection:host.select(slots())});}};
}


// Production Host, decoder, native perception/journal and SSE transport with synthetic HTTP bytes.
// No actual model, network listener, Speaker or audio device is involved.
test('complete selected tail prepares before receipt and EOF, then actual append claims the exact future identity',async t=>{
  const f=fixture(t),p=f.call();await until(()=>f.bodies.length===1);f.delta(prefix());await until(()=>f.sent.length===1);
  const headCommand=f.sent[0]!;assert.equal(headCommand.kind,'say');const cut=readNativePerceptualCommit(f.owner.port,'one'),reads=f.reads;
  const tail=candidate();f.delta(',"tails":['+tail.slice(0,-1));await tick();assert.equal(f.packets.length,0,'partial frame is not a candidate');
  f.delta(tail.at(-1)!);await until(()=>f.packets.length===1);
  const preparation=f.packets[0]!;assert.equal(preparation.kind,'prepare_say');assert.equal(f.sent.length,1);
  assert.equal(preparation.text,' Tail clause.');assert.equal(preparation.parent_action,headCommand.action);assert.equal(preparation.parent_nonce,headCommand.nonce);
  assert(preparation.ttl_ms>0&&preparation.ttl_ms<=5000);assert.equal(f.host.snapshot().actualPending,true);
  assert.equal(f.played(headCommand).outcome,'ADMITTED');await until(()=>f.sent.length===2);
  const actual=f.sent[1]!;assert.equal(actual.kind,'say');assert.equal(actual.action,preparation.next_action);assert.equal(actual.nonce,preparation.next_nonce);
  assert.equal(f.packets.length,1,'normal completion and append cleanup do not drop the committed SAY');
  assert.deepEqual(readNativePerceptualCommit(f.owner.port,'one'),cut);assert.equal(f.reads,reads);assert.equal(f.bodies.length,1);
  f.delta(']}');f.end();assert.equal((await p).kind,'SELECTED');assert.equal(f.packets.length,1);await until(()=>!f.host.snapshot().actualPending);
  assert.equal(f.playbacks.length,1);const wire=join(f.directory,'wire.json');
  const wireJson=JSON.stringify({head:headCommand,prepare:preparation,playback:f.playbacks[0],tail:actual});
  writeFileSync(wire,wireJson+'\n',{flag:'wx'});
  t.diagnostic('SYNTHETIC_CORE_PREPARATION_WIRE: '+wire);
  t.diagnostic('SYNTHETIC_SPEECH_WIRE: '+wireJson);
});

test('default off retains the original stream and unselected complete tail is never prepared',async t=>{
  for(const variant of ['off','unselected'] as const)await t.test(variant,async st=>{
    const f=fixture(st,{enabled:variant!=='off'}),p=f.call();await until(()=>f.bodies.length===1);
    f.delta(prefix(head({SPEAK:{mode:'SAY',say:'First clause.'},ASK:{mode:'SAY',say:'Other branch.',purpose:'clarify_input'}})));await until(()=>f.sent.length===1);
    const command=f.sent[0]!;assert.equal(command.kind,'say');
    f.delta(',"tails":['+candidate(' Tail clause.',variant==='off'?'SPEAK':'ASK')+']}');
    assert.equal(f.played(command).outcome,'ADMITTED');f.end();assert.equal((await p).kind,'SELECTED');
    assert.equal(f.packets.length,0);assert.equal(f.sent.length,variant==='off'?2:1);assert.equal(f.bodies.length,1);
  });
});

test('interrupted playback and Host pause drop an already prepared tail without another output',async t=>{
  for(const action of ['interrupt','pause'] as const)await t.test(action,async st=>{
    const f=fixture(st),p=f.call();await until(()=>f.bodies.length===1);f.delta(prefix());await until(()=>f.sent.length===1);
    f.delta(',"tails":['+candidate()+']}');await until(()=>f.packets.length===1);
    const command=f.sent[0]!;assert.equal(command.kind,'say');
    if(action==='interrupt'){f.played(command,false);f.end();}else f.host.pause();
    await p;await until(()=>!f.host.snapshot().actualPending);
    assert.deepEqual(f.packets.map(v=>v.kind),['prepare_say','drop_prepared_say']);assert.equal(f.sent.length,1);assert.equal(f.bodies.length,1);
  });
});

test('late malformed SSE drops an uncommitted preparation but never a committed tail',async t=>{
  for(const committed of [false,true])await t.test(String(committed),async st=>{
    const f=fixture(st),p=f.call();await until(()=>f.bodies.length===1);f.delta(prefix());await until(()=>f.sent.length===1);
    f.delta(',"tails":['+candidate());await until(()=>f.packets.length===1);const command=f.sent[0]!;assert.equal(command.kind,'say');
    if(committed){f.played(command);await until(()=>f.sent.length===2);}
    f.bytes('data: {bad}\n\n');assert.equal((await p).kind,'UNKNOWN');await until(()=>!f.host.snapshot().actualPending);
    if(!committed)f.played(command);
    assert.deepEqual(f.packets.map(v=>v.kind),committed?['prepare_say']:['prepare_say','drop_prepared_say']);
    assert.equal(f.sent.length,committed?2:1);
  });
});

test('original Host deadline expires the prepared candidate without renewing it from playback receipt',async t=>{
  const f=fixture(t),deadline=f.mono.read()+5000,p=f.call();await until(()=>f.bodies.length===1);f.delta(prefix());await until(()=>f.sent.length===1);
  f.delta(',"tails":['+candidate()+']}');await until(()=>f.packets.length===1);f.end();
  await until(()=>f.raw.snapshot()?.settled===true&&!f.host.snapshot().actualPending);
  const command=f.sent[0]!;assert.equal(command.kind,'say');f.mono.advanceTo(deadline);f.played(command);assert.equal((await p).kind,'UNKNOWN');
  assert.deepEqual(f.packets.map(v=>v.kind),['prepare_say','drop_prepared_say']);assert.equal(f.sent.length,1);
});

test('optional preparation transport failure cannot replace the original append or increase model calls',async t=>{
  const f=fixture(t,{prepare:()=>{throw new Error('SYNTHETIC_PREPARE_TRANSPORT_UNKNOWN');}}),p=f.call();
  await until(()=>f.bodies.length===1);f.delta(prefix());await until(()=>f.sent.length===1);f.delta(',"tails":['+candidate()+']}');
  await until(()=>f.packets.length===1);const command=f.sent[0]!;assert.equal(command.kind,'say');f.played(command);f.end();
  assert.equal((await p).kind,'SELECTED');assert.equal(f.sent.length,2);assert.equal(f.bodies.length,1);
  assert.equal(f.sent[1]!.action,f.packets[0]!.next_action);assert.equal(f.packets.length,1);
});
