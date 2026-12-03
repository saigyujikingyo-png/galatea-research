import assert from 'node:assert/strict';
import { mkdirSync, mkdtempSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import test from 'node:test';
import { processClock } from '../src/passive-time.ts';
import { generateKeySet } from '../src/anchored-codec.ts';
import { AnchoredVault } from '../src/anchored-vault.ts';
import { createAnchoredLiveChoiceWorker, createAnchoredPublishedMemoryLiveDeliveryHost } from '../src/anchored-published-memory-live-choice-host.ts';
import { createAuditoryPreparation } from '../src/auditory-preparation.ts';
import type { AuditoryPreparationConfig } from '../src/auditory-preparation.ts';
import { createChatHttpService } from '../src/chat-http-service.ts';
import { DECISION_OPTIONS } from '../src/cognitive-decision-codec.ts';
import { MODEL_ONLY_DECISION_POLICY } from '../src/cognitive-decision-policy.ts';
import type { CognitiveCycleConfig } from '../src/cognitive-cycle-runtime.ts';
import { firstClauseProtocol, firstClauseResponseFormat } from '../src/cognitive-first-clause.ts';
import { EDGE_IFACE } from '../src/edge-percept-contract.ts';
import type { EffectorCommand, HeardRecord } from '../src/edge-percept-contract.ts';
import { createLinuxMemoryAdmission } from '../src/linux-memory-admission.ts';
import { LocalSqliteAuthority } from '../src/local-sqlite-authority.ts';
import { createManualLiveChoiceClock } from '../src/passive-time.ts';
import { createPerceptualCycle, readNativePerceptualCommit } from '../src/perceptual-cycle.ts';
import { createPerceptualDriver } from '../src/perceptual-driver.ts';
import type { PerceptualDriverObservation } from '../src/perceptual-driver.ts';
import { createRawTextHttpPortWithDiagnostics } from '../src/raw-text-http.ts';
import { createSubjectSelfModelCore } from '../src/subject-self-model-core.ts';

const BODY='auditory-host-body', SESSION='auditory-host-session', CLOCK='edge-mono';
const identity={tenantId:'auditory-tenant',subjectId:'auditory-subject',personaId:'auditory-persona',relationshipId:'auditory-relationship'};
const tokens=[11,12,13,14,15,16,17,18];
const tick=()=>new Promise<void>(resolve=>setImmediate(resolve));
async function until(predicate:()=>boolean) {
  const end=performance.now()+4000;
  while(!predicate()){assert(performance.now()<end,'synthetic condition did not occur');await tick();}
}

// Actual original driver -> manager -> AnchoredHost -> native raw HTTP -> first-clause
// chain. Fetch responses and playback alone are synthetic; no prebuilt target request.
test('state-conditioned one-branch allocation reaches the original native Host without changing its final perception or target recipe',async t=>{
  const directory=mkdtempSync(join(tmpdir(),'cognitive-auditory-preparation-'));
  t.diagnostic('RETAINED_SYNTHETIC_ROOT: '+directory);
  const cleanup:Array<()=>void|Promise<void>>=[];
  t.after(async()=>{for(const close of cleanup.reverse())await close();});
  const wall=createManualLiveChoiceClock(100000),mono=createManualLiveChoiceClock(1000);
  const sent:EffectorCommand[]=[],counted:string[]=[],drafts:Record<string,unknown>[]=[],targets:string[]=[];
  const observations:PerceptualDriverObservation[]=[];
  mkdirSync(join(directory,'perception'));
  // Native process clock is intentional: the manager rejects fabricated/custom TTL domains.
  const perception=createPerceptualCycle({instanceDirectory:join(directory,'perception'),journalId:'auditory-host-journal',
    body:{body_id:BODY,label:'Synthetic body'},observationVersion:'V2',send(command){sent.push(command);return 'handed_over';}});
  cleanup.push(()=>perception.close());
  const authority=LocalSqliteAuthority.create({directory:join(directory,'authority'),authorityId:'auditory-host-authority',custodyDomain:'synthetic-custody'});
  cleanup.push(()=>authority.close());
  const vault=AnchoredVault.create({directory:join(directory,'vault'),vaultId:'auditory-host-vault',identity:'synthetic',
    storageDomain:'synthetic-store',authority,keys:generateKeySet()},4,{clock:{wall:wall.read,monotonic:mono.read}});
  cleanup.push(()=>vault.close());
  const scope=vault.store.ensureScope(identity),run=vault.store.beginRun(vault.store.scope(scope.id));
  const memory=createLinuxMemoryAdmission({minimumAvailableBytes:1024,maxSampleAgeMs:1000},
    {platform:'linux',clock:mono.read,readMeminfo:()=> 'MemTotal: 8388608 kB\nMemAvailable: 4194304 kB\n'});
  cleanup.push(()=>memory.close());
  const cfg:AuditoryPreparationConfig={endpoint:'http://127.0.0.1:1/v1/chat/completions',model:'synthetic-auditory-first',
    targetKey:'synthetic-model-template-sampling-grammar',vocabularySize:256,maxTokens:256,
    requestRecipe:{kind:'nemotron-3.5-vllm-text-v1',thinking:'off',temperature:1,topP:.95},visual:false,
    maxDraftTokens:16,budgetMs:16,computePrice:0,branchTree:{mode:'state',totalDraftTokens:16},
    branches:[{intent:'greeting',anticipatedInput:'hello friend',estimatedSavedMs:100,estimatedPreparationMs:1},
      {intent:'question',anticipatedInput:'what is this',estimatedSavedMs:100,estimatedPreparationMs:1}],
    examples:[{intent:'greeting',text:'hello friend'},{intent:'greeting',text:'hello hello friend'},
      {intent:'question',text:'what is this question'},{intent:'question',text:'question what'}]};
  let writer!:ReadableStreamDefaultController<Uint8Array>;
  const response=new ReadableStream<Uint8Array>({start(controller){writer=controller;}});
  const fetcher:typeof globalThis.fetch=async(_url,init)=>{
    assert.equal(String(_url),cfg.endpoint);const body=JSON.parse(String(init?.body));
    if(body.return_token_ids===true){
      drafts.push(body);
      const hypothesis=JSON.parse(body.messages[1].content).provisional_hypothesis;
      const draftTokens=hypothesis.intent==='greeting'?tokens:tokens.map(n=>n+40);
      return new Response('data: '+JSON.stringify({choices:[{index:0,delta:{content:'SYNTHETIC_PRIVATE_DRAFT'},
        token_ids:draftTokens,finish_reason:'length'}]})+'\n\ndata: [DONE]\n\n',
        {headers:{'content-type':'text/event-stream'}});
    }
    targets.push(String(init?.body));assert.equal(targets.length,1,'one original target request only');
    return new Response(response,{headers:{'content-type':'text/event-stream'}});
  };
  t.mock.method(globalThis,'fetch',fetcher);
  const raw=createRawTextHttpPortWithDiagnostics({endpoint:cfg.endpoint,model:cfg.model,protocol:'openai-chat-completions',
    maxTokens:cfg.maxTokens,requestRecipe:cfg.requestRecipe},{fetch:fetcher});
  const worker=createAnchoredLiveChoiceWorker({vault,raw:raw.port,memory,limits:{total:4,hourly:4,daily:4},clock:mono.read});
  const service=createChatHttpService({publicOrigin:'https://auditory.synthetic.invalid',sender:{id:'sender',displayName:'Synthetic'},
    channel:{id:'channel',displayName:'Synthetic'},clock:{wall:wall.read,monotonic:mono.read}});
  cleanup.push(()=>service.owner.close());
  const self=createSubjectSelfModelCore({identity:{coreId:'auditory-host-self',scopeIdentity:identity,primaryLanguage:'en',facts:[]}});
  let foreground=false;
  let stateReads=0;
  const preparation=createAuditoryPreparation(cfg,{port:perception.port,busy:()=>foreground,readState:()=>{
    stateReads++;return {sleepPressure:1,activityFatigue:1,sleeping:false,asOfMs:processClock(),attention:null,arousal:null};
  }});
  cleanup.push(()=>preparation.close());
  const cognitive:CognitiveCycleConfig={context:{strategy:'structured',promptLayout:'stable-prefix',maxInputTokens:8192,
    maxMessageBytes:32768,tokenizerId:'synthetic-exact-envelope',countMessages(messages){counted.push(JSON.stringify(messages));return messages.length;}},
    self:()=>self.context({kind:'identity'}),perception:perception.port,selfContext:true,decisionWire:'first-clause-v1',
    responsePreparation:{select:preparation.select},diagnostics:{version:'V2',maxBytes:131072},
    decision:{parameters:{...MODEL_ONLY_DECISION_POLICY,selection:'top'},seed:11,
      read:()=>({modulation:{explorationTemperature:.5,proactiveThreshold:.5,restBias:.5,verbosity:.5,riskAversion:.5},initiative:false})}};
  const host=createAnchoredPublishedMemoryLiveDeliveryHost({worker,run,identity,service,
    route:{lease:'auditory-host-route',senderId:'sender',channelId:'channel',decide:true,takeInput:true,express:true},
    contextGrant:{purpose:'PUBLISHED_MEMORY_FOR_EXPLICIT_LIVE_CHOICE',refs:[],read:true,choiceUse:true,disclosure:'BOUND_ROUTE'},
    timeoutMs:5000,clock:mono.read,cognitiveCycle:cognitive});
  cleanup.push(()=>host.close());
  const driver=createPerceptualDriver({perception,host,select:()=>host.select({goal:null,adoptedConclusion:null,openQuestion:null,nextStep:null}),
    close:()=>host.close(),auditoryPreparation:preparation,observationVersion:'V2',observe(event){
      observations.push(event);if(event.phase==='BEFORE_SELECT')foreground=true;
      if(event.phase==='HOST_RETURN'||event.phase==='DRIVER_ERROR')foreground=false;
    }});
  cleanup.push(()=>driver.close());
  assert.equal(driver.receive({iface:EDGE_IFACE,kind:'link_echo',body_id:BODY,session:SESSION,seq:1,
    nonce:driver.probe().nonce,clocks:{[CLOCK]:100}}).outcome,'ADMITTED');
  driver.advisory({iface:'auditory-provisional/1',kind:'provisional',body_id:BODY,session:SESSION,job_id:1,
    speech_on:99,t_audio_end:100,t_observed:100,clock:CLOCK,source:'sensevoice',text:'hello',lang:'en',addressed:'unknown',ttl_ms:8000});
  await until(()=>drafts.length===1);await tick();await tick();
  assert.equal(targets.length,0);assert.equal(sent.length,0);assert.equal(vault.reserved,0);assert.equal(counted.length,0);
  assert.equal(observations.length,0);assert.equal(stateReads,1);
  assert.equal(preparation.allocation()!.allocations.length,1);assert.equal(preparation.allocation()!.draftTokens,16);
  for(const draft of drafts){assert.equal(draft.max_tokens,16);assert.equal(draft.temperature,0);assert.equal(draft.vllm_xargs,undefined);}
  assert(!perception.port.capture().text.includes('SYNTHETIC_PRIVATE_DRAFT'));
  // End preparation without discarding a completed hint or bypassing ordinary final ingress.
  driver.advisory({iface:'auditory-provisional/1',kind:'boundary',body_id:BODY,session:SESSION,job_id:1,
    speech_on:99,t_observed:100,clock:CLOCK,reason:'finalized',final_addressed:'to_her'});
  assert.equal(targets.length,0);assert.equal(sent.length,0);
  const heard:HeardRecord={iface:EDGE_IFACE,kind:'observed',sense:'mic',body_id:BODY,session:SESSION,seq:2,
    artifact:{asr:'synthetic'},label_ns:'synthetic',calib:{asr:'synthetic'},t_start:99,t_end:100,clock:CLOCK,clock_unc:0,
    valid_until:null,stage:'final',segment:0,content:'hello friend',confidence:.9,alternatives:[],lang:'en',affect_other:null,
    events:[],track_id:null,speaker_hyp:null,addressed:{value:'to_her',confidence:.9},retain:'text',self_output:false,raw_ref:null};
  const admitted=driver.receive(heard);assert.equal(admitted.outcome,'ADMITTED');assert.equal(admitted.salient,'heard');
  await until(()=>targets.length===1||observations.some(event=>event.phase==='DRIVER_ERROR'));
  assert.equal(observations.some(event=>event.phase==='DRIVER_ERROR'),false);assert.equal(targets.length,1);assert.equal(sent.length,0);
  const wire=JSON.parse(targets[0]!);
  assert.equal(wire.stream,true);assert.equal(wire.max_tokens,cfg.maxTokens);
  assert.deepEqual(wire.response_format,JSON.parse(JSON.stringify(firstClauseResponseFormat(false))));
  assert.equal(wire.messages[0].content,firstClauseProtocol(false));
  // Reproduce the actual previous defect: protocol and native perception are not adjacent.
  assert.equal(wire.messages[1].role,'system');
  assert.equal(JSON.parse(wire.messages[2].content).purpose,'bounded-cognitive-cycle-context');
  const messages=wire.messages as Array<{role:string;content:string}>;
  const observed=messages.find(message=>message.role==='user'&&message.content.includes('"new_observation"'));
  assert(observed);assert(JSON.parse(observed.content).now.heard.some((row:{heard:string})=>row.heard==='hello friend'));
  assert(messages.some(message=>message.content.includes('"purpose":"native-self-context"')));
  assert(!JSON.stringify(messages).includes('SYNTHETIC_PRIVATE_DRAFT'));
  assert(counted.includes(JSON.stringify(wire.messages)),'the original counter sees the complete final request messages');
  assert.deepEqual(wire.vllm_xargs,{response_preparation_version:1,response_preparation_tokens:tokens,response_preparation_target_key:cfg.targetKey});
  assert.equal(vault.reserved,1);assert.equal(drafts.length,1);assert(host.readSelfContext!());
  const delta=(content:string|null,finish:string|null=null)=>writer.enqueue(Buffer.from('data: '+JSON.stringify({id:'synthetic-auditory-stream',
    object:'chat.completion.chunk',model:cfg.model,choices:[{index:0,delta:{content},finish_reason:finish}]})+'\n\n'));
  delta('{"stream_version":1,"head":'+JSON.stringify({version:6,z:DECISION_OPTIONS.map(option=>option==='SPEAK'?4:-4),
    payloads:{SPEAK:{mode:'SAY',say:'Hello from the final target.'}}}));
  await until(()=>sent.length===1);const command=sent[0]!;assert.equal(command.kind,'say');
  assert.equal(command.text,'Hello from the final target.');assert.equal(host.snapshot().actualPending,true);
  const begun=observations.find(event=>event.phase==='BEFORE_CONSIDER');assert(begun);assert(typeof begun.requestId==='string');
  assert(readNativePerceptualCommit(perception.port,begun.requestId));
  assert.equal(driver.receive({iface:EDGE_IFACE,kind:'playback',body_id:BODY,session:SESSION,seq:3,
    action:command.action,nonce:command.nonce,played_units:[...command.text].length,total_units:[...command.text].length,
    complete:true,interrupted_by:null,t_start:100,t_end:100,clock:CLOCK}).outcome,'ADMITTED');
  delta(',"tails":[]}');delta(null,'stop');writer.enqueue(Buffer.from('data: [DONE]\n\n'));writer.close();
  await driver.idle();await until(()=>!host.snapshot().actualPending);
  const returned=observations.filter(event=>event.phase==='HOST_RETURN');assert.equal(returned.length,1);
  const result=returned[0]!;assert.equal(result.phase,'HOST_RETURN');assert.equal(result.result.kind,'SELECTED');
  assert.equal(result.result.option,'SPEAK');assert.equal(targets.length,1);assert.equal(drafts.length,1);assert.equal(sent.length,1);
  assert.equal(raw.snapshot()?.settled,true);assert.equal(vault.reserved,1);
  assert.notEqual(driver.receive(heard).outcome,'ADMITTED');await driver.idle();
  assert.equal(targets.length,1);assert.equal(drafts.length,1);assert.equal(sent.length,1);
});
