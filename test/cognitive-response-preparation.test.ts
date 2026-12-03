import assert from 'node:assert/strict';
import { mkdtempSync, mkdirSync } from 'node:fs';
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
import type { DecisionV5 } from '../src/cognitive-effector-decision.ts';
import { captureCognitiveCycleConfig } from '../src/cognitive-cycle-runtime.ts';
import type { CognitiveCycleConfig, CognitiveResponsePreparationPort } from '../src/cognitive-cycle-runtime.ts';
import { EDGE_IFACE } from '../src/edge-percept-contract.ts';
import { createLinuxMemoryAdmission } from '../src/linux-memory-admission.ts';
import { createManualLiveChoiceClock } from '../src/live-choice-host.ts';
import { LocalSqliteAuthority } from '../src/local-sqlite-authority.ts';
import { createPerceptualCycle } from '../src/perceptual-cycle.ts';
import { createSubjectSelfModelCore } from '../src/subject-self-model-core.ts';
import { createRawTextHttpPortWithDiagnostics } from '../src/raw-text-http.ts';
import { processClock } from '../src/passive-time.ts';
import { emptySlots, until, WHO } from './fixtures/text-instance-launcher-child.ts';

const modulation={ explorationTemperature:.5,proactiveThreshold:.5,restBias:.5,verbosity:.5,riskAversion:.5 };
const value=(option:DecisionOption,payloads:DecisionV5['payloads']={})=>JSON.stringify({version:5,
  z:Object.fromEntries(DECISION_OPTIONS.map(o=>[o,o===option?4:-4])),payloads});
function fixture(t:TestContext,enabled=true){
  const root=mkdtempSync(join(tmpdir(),'cognitive-response-preparation-'));t.diagnostic('RETAINED_SYNTHETIC_ROOT: '+root);
  const wall=createManualLiveChoiceClock(100_000),mono=createManualLiveChoiceClock(1000),edgeTime=createManualLiveChoiceClock(1000);
  const authority=LocalSqliteAuthority.create({directory:join(root,'authority'),authorityId:'preparation-authority',custodyDomain:'preparation-custody'});
  const vault=AnchoredVault.create({directory:join(root,'vault'),vaultId:'preparation-vault',identity:'preparation-instance',
    storageDomain:'preparation-storage',authority,keys:generateKeySet()},16,{clock:{wall:wall.read,monotonic:mono.read}});
  const store=vault.store,scope=store.ensureScope(WHO),run=store.beginRun(store.scope(scope.id));
  const commands:unknown[]=[];mkdirSync(join(root,'journal'));
  const perception=createPerceptualCycle({instanceDirectory:join(root,'journal'),journalId:'preparation-journal',
    body:{body_id:'preparation-body',label:'synthetic body'},clock:edgeTime.read,monotonic:edgeTime.read,
    send:command=>{commands.push(command);return 'handed_over';}});
  assert.equal(perception.receive({iface:EDGE_IFACE,body_id:'preparation-body',session:'preparation-session',seq:1,
    kind:'link_echo',nonce:perception.probe().nonce,clocks:{'edge-mono':100}}).outcome,'ADMITTED');
  const memory=createLinuxMemoryAdmission({minimumAvailableBytes:1024,maxSampleAgeMs:1000},
    {platform:'linux',clock:mono.read,readMeminfo:()=> 'MemTotal: 8388608 kB\nMemAvailable: 4194304 kB\n'});
  const sent:string[]=[],counted:string[]=[],selections:Parameters<CognitiveResponsePreparationPort['select']>[0][]=[];
  const answers:string[]=[];
  let onSelect:((input:Parameters<CognitiveResponsePreparationPort['select']>[0])=>void)|null=null;
  const raw=createRawTextHttpPortWithDiagnostics({endpoint:'http://127.0.0.1:1/v1/chat/completions',model:'synthetic/native',
    protocol:'openai-chat-completions',maxTokens:256,requestRecipe:{kind:'nemotron-3.5-vllm-text-v1',thinking:'off',temperature:1,topP:.95}},
    {fetch:async(_url,init)=>{sent.push(String(init?.body));assert(answers.length);return new Response(JSON.stringify({choices:[{
      index:0,finish_reason:'stop',message:{role:'assistant',content:answers.shift()!}}]}),{headers:{'content-type':'application/json'}});}}).port;
  const worker=createAnchoredLiveChoiceWorker({vault,raw,memory,limits:{total:16,hourly:16,daily:16},clock:mono.read});
  const service=createChatHttpService({publicOrigin:'https://preparation.synthetic.invalid',sender:{id:'synthetic-sender',displayName:'Synthetic'},
    channel:{id:'synthetic-channel',displayName:'Synthetic'},clock:{wall:wall.read,monotonic:mono.read}});
  const self=createSubjectSelfModelCore({identity:{coreId:'synthetic-preparation',scopeIdentity:WHO,primaryLanguage:'en',facts:[]}});
  const preparation:CognitiveResponsePreparationPort={select(input){selections.push(input);onSelect?.(input);return {
    version:1,targetKey:'synthetic/bound-effective-native',tokens:[1,2,3,4,5],vocabularySize:100,expiresAtProcessMs:processClock()+10000};}};
  const cognitive:CognitiveCycleConfig={context:{strategy:'structured',maxInputTokens:8192,maxMessageBytes:32768,
    tokenizerId:'synthetic-complete-messages',countMessages(messages){counted.push(JSON.stringify(messages));return Math.ceil(JSON.stringify(messages).length/4);}},
    self:()=>self.context({kind:'identity'}),perception:perception.port,selfContext:true,
    ...(enabled?{responsePreparation:preparation}:{}),
    decision:{parameters:{...MODEL_ONLY_DECISION_POLICY,selection:'top'},seed:11,read:()=>({modulation,initiative:false})}};
  const host=createAnchoredPublishedMemoryLiveDeliveryHost({worker,run,identity:WHO,service,
    route:{lease:'preparation-route',senderId:'synthetic-sender',channelId:'synthetic-channel',decide:true,takeInput:true,express:true},
    contextGrant:{purpose:'PUBLISHED_MEMORY_FOR_EXPLICIT_LIVE_CHOICE',refs:[],read:true,choiceUse:true,disclosure:'BOUND_ROUTE'},
    timeoutMs:5000,clock:mono.read,cognitiveCycle:cognitive});
  const selection=host.select(emptySlots());let requests=0;
  async function ask(option:DecisionOption='SILENT',payloads:DecisionV5['payloads']={}){
    answers.push(value(option,payloads));const result=await host.considerCognitive({requestId:'preparation-request-'+ ++requests,selection});
    await until(()=>!host.snapshot().actualPending);return result;
  }
  t.after(()=>{host.close();perception.close();service.owner.close();memory.close();vault.close();authority.close();});
  return {host,vault,cognitive,ask,mono,sent,counted,selections,commands,setOnSelect(fn:typeof onSelect){onSelect=fn;}};
}

test('actual AnchoredHost/count/native Raw off/on keeps identical final messages and one counted call',async t=>{
  const off=fixture(t,false),on=fixture(t,true);
  assert.equal(off.sent.length,0);assert.equal(on.selections.length,0);assert.equal(on.vault.reserved,0);
  assert.equal((await off.ask()).kind,'SELECTED');assert.equal((await on.ask()).kind,'SELECTED');
  assert.equal(off.sent.length,1);assert.equal(on.sent.length,1);assert.equal(on.selections.length,1);
  assert.equal(off.vault.reserved,1);assert.equal(on.vault.reserved,1);
  const a=JSON.parse(off.sent[0]!),b=JSON.parse(on.sent[0]!);
  assert.equal(JSON.stringify(a.messages),JSON.stringify(b.messages));assert.deepEqual(a.response_format,b.response_format);
  assert.equal(a.vllm_xargs,undefined);assert.deepEqual(b.vllm_xargs.response_preparation_tokens,[1,2,3,4,5]);
  assert(on.counted.includes(JSON.stringify(b.messages)));assert(off.counted.includes(JSON.stringify(a.messages)));
  assert.deepEqual(on.counted,off.counted);
  const selected=on.selections[0]!;assert.equal(JSON.stringify(selected.target.messages),JSON.stringify(b.messages));
  assert(selected.selfContext);assert.equal(selected.selfContext.native.asOfSeconds,1000);assert(selected.perceptionDigest);
  assert.deepEqual(selected.selfContext,on.host.readSelfContext!());assert.equal(on.commands.length,0);
});

test('proposal selection uses the same native THINK cut without early consume, refresh or repeat',async t=>{
  const f=fixture(t);await f.ask();await f.ask('THINK',{THINK:{note:'SYNTHETIC_PRIVATE_ONCE'}});
  assert.equal(f.selections.at(-1)!.selfContext?.intention,null);
  await f.ask();const chosen=f.selections.at(-1)!;assert(chosen.selfContext?.intention);
  assert.equal(JSON.stringify(chosen.target.messages).split('SYNTHETIC_PRIVATE_ONCE').length-1,1);
  assert(!JSON.stringify(chosen.selfContext).includes('SYNTHETIC_PRIVATE_ONCE'));
  const until=chosen.selfContext.intention.validUntilHostMs;await f.ask();
  assert.equal(f.selections.at(-1)!.selfContext?.intention,null);
  assert.equal(JSON.stringify(f.selections.at(-1)!.target.messages).includes('SYNTHETIC_PRIVATE_ONCE'),false);
  assert.equal(chosen.selfContext.intention.validUntilHostMs,until);assert.equal(f.sent.length,4);assert.equal(f.vault.reserved,4);
  assert.equal(f.commands.length,0);
});

test('selector reentry is guarded and a pause refuses the original request before any post',async t=>{
  const f=fixture(t);await f.ask();const before=f.sent.length;
  f.setOnSelect(()=>{assert.equal(f.host.readSelfContext!(),null);f.host.pause();});
  assert.notEqual((await f.ask()).kind,'SELECTED');assert.equal(f.sent.length,before);
  assert.equal(f.commands.length,0);assert.equal(f.selections.length,2);assert.equal(f.vault.reserved,1);
});

test('expired native private note cannot be revived by preparation or another raw request',async t=>{
  const f=fixture(t);await f.ask();await f.ask('THINK',{THINK:{note:'SYNTHETIC_EXPIRED_NOTE'}});
  const before=f.sent.length,selected=f.selections.length;f.mono.advanceTo(61001);
  assert.notEqual((await f.ask()).kind,'SELECTED');assert.equal(f.sent.length,before);assert.equal(f.selections.length,selected);
  assert.equal(f.vault.reserved,2);
});

test('trusted setup copies the optional selector and rejects getters/async functions without touching them',t=>{
  const f=fixture(t);let touched=0;
  const accessor=Object.defineProperty({},'select',{enumerable:true,get(){touched++;throw Error('private');}});
  assert.throws(()=>captureCognitiveCycleConfig({...f.cognitive,responsePreparation:accessor as never}),/COGNITIVE_CYCLE_UNAVAILABLE/u);
  assert.throws(()=>captureCognitiveCycleConfig({...f.cognitive,responsePreparation:{select:async()=>null} as never}),/COGNITIVE_CYCLE_UNAVAILABLE/u);
  assert.equal(touched,0);assert.equal(f.sent.length,0);assert.equal(f.vault.reserved,0);
});
