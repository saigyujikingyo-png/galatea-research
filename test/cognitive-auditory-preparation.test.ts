import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { mkdirSync, mkdtempSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import test from 'node:test';
import type { TestContext } from 'node:test';
import { createSleepPhysiology } from '../src/sleep-physiology.ts';
import type { FirstReplyPreparationMessage } from '../src/first-reply-preparation.ts';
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
import { createManualLiveChoiceClock, processClock } from '../src/passive-time.ts';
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
type FloorCase = 'willing-reversed' | 'defer-answered' | 'silent-thinking' | 'thinking-unmarked-tail' | 'corrected-thinking' | 'changed-final' | 'busy' | 'willing-without-voice' | 'stance-send-failed' | 'voice-send-failed' | 'state-changed' | 'scope-revised' | 'early-direct' | 'early-holding' | 'early-silent' | 'early-correction' | 'early-open-stream' | 'early-unready' | 'anticipated-willing' | 'early-duplicate' | 'early-newer';
async function runAuditoryHost(t: TestContext, scenario?: FloorCase) {
  const early = scenario?.startsWith('early-')===true;
  const floor = scenario !== undefined, hints: FirstReplyPreparationMessage[] = [];
  const sourceText = floor ? 'Tell me about the violet sundial 🕰️.' : 'hello friend';
  const finalText = scenario === 'changed-final' ? 'Tell me about the stained glass.'
    : scenario === 'anticipated-willing' ? sourceText+' 原字扩展🧪' : sourceText;
  function frame(option: 'SPEAK' | 'THINK' | 'SILENT', payloads: unknown, tails: unknown[] = []) {
    return JSON.stringify({stream_version:1,head:{version:6,z:DECISION_OPTIONS.map(o=>o===option?4:-4),payloads},tails});
  }
  const thinking = { mode:'SAY', say:'I want to turn that over.', floor_function:'thinking' };
  const answer = { mode:'SAY', say:'The marks track the sun.', floor_function:'answer' };
  const earlyHead=scenario==='early-silent'?frame('SILENT',{}):frame('SPEAK',{SPEAK:scenario==='early-holding'?thinking:answer},
    scenario==='early-holding'?[{option:'SPEAK',text:' The marks track the sun.',floor_function:'answer'}]:[]);
  let laterRelease!:()=>void, earlyRelease!:()=>void;
  const laterGate=new Promise<void>(done=>{laterRelease=done;}),earlyGate=new Promise<void>(done=>{earlyRelease=done;});
  t.after(()=>{laterRelease();earlyRelease();});
  const initial = scenario === 'willing-without-voice' || scenario === 'anticipated-willing' ? frame('SPEAK',{}) : scenario === 'scope-revised' ? frame('SILENT',{}) : scenario === 'defer-answered' ? frame('THINK', {THINK:{note:'Consider the direction of light.'},SPEAK:answer})
    : scenario === 'silent-thinking' ? frame('SILENT',{SPEAK:answer}) : frame('SPEAK',{SPEAK:thinking});
  const directory=mkdtempSync(join(tmpdir(),'cognitive-auditory-preparation-'));
  t.diagnostic('RETAINED_SYNTHETIC_ROOT: '+directory);
  const cleanup:Array<()=>void|Promise<void>>=[];
  t.after(async()=>{for(const close of cleanup.reverse())await close();});
  const wall=createManualLiveChoiceClock(100000),mono=createManualLiveChoiceClock(1000);
  const sent:EffectorCommand[]=[],counted:string[]=[],drafts:Record<string,unknown>[]=[],targets:string[]=[];
  const observations:PerceptualDriverObservation[]=[];
  mkdirSync(join(directory,'perception'));
  // Native process clock is intentional: the manager rejects fabricated/custom TTL domains.
  let nativePreparation: ReturnType<typeof createAuditoryPreparation> | undefined;
  const perception=createPerceptualCycle({instanceDirectory:join(directory,'perception'),journalId:'auditory-host-journal',
    body:{body_id:BODY,label:'Synthetic body'},...(floor && {functionalFloor:true as const,
      bindFirstReply:(id: string,c: Extract<EffectorCommand,{kind:'say'}>)=>nativePreparation?.bindFirstReply?.(id,c),
      finishListeningScope:(id: string)=>nativePreparation?.finishListeningScope?.(id)}),observationVersion:'V2',send(command){sent.push(command);return 'handed_over';}});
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
    maxDraftTokens:16,budgetMs:16,computePrice:0,...(early && {conditionalFirstReply:true as const}),...(floor && {firstReply:true as const,functionalFloor:true as const}),
    branches:[{intent:'greeting',anticipatedInput:scenario==='anticipated-willing'?finalText:'hello friend',estimatedSavedMs:100,estimatedPreparationMs:1,...(floor && {firstReply:'auditory-only' as const})},
      {intent:'question',anticipatedInput:'what is this',estimatedSavedMs:100,estimatedPreparationMs:1}],
    examples:[{intent:'greeting',text:'hello friend'},{intent:'greeting',text:'hello hello friend'},
      {intent:'question',text:'what is this question'},{intent:'question',text:'question what'}]};
  let writer!:ReadableStreamDefaultController<Uint8Array>;
  const response=new ReadableStream<Uint8Array>({start(controller){writer=controller;}});
  const fetcher:typeof globalThis.fetch=async(_url,init)=>{
    assert.equal(String(_url),cfg.endpoint);const body=JSON.parse(String(init?.body));
    if(body.return_token_ids===true){
      drafts.push(body);
      const view=JSON.parse(body.messages.at(-1).content), hypothesis=view.provisional_hypothesis;
      const ownOpenDraft=floor && !hypothesis;
      if (ownOpenDraft) {
        assert.equal(view.now.hearing.heard_so_far,sourceText);
        assert.equal(JSON.parse(body.messages[2].content).sleep.pressure,.25);
      }
      const draftTokens=ownOpenDraft || hypothesis.intent==='greeting'?tokens:tokens.map(n=>n+40);
      return new Response('data: '+JSON.stringify({choices:[{index:0,delta:{content:floor ? initial : 'SYNTHETIC_PRIVATE_DRAFT'},
        token_ids:draftTokens,finish_reason:'length'}]})+'\n\ndata: [DONE]\n\n',
        {headers:{'content-type':'text/event-stream'}});
    }
    targets.push(String(init?.body));
    if (early) {
      const isEarly=(body.messages as Array<{content:string}>).some(m=>m.content.includes('"conditional_hearing"'));
      if (isEarly) {
        assert.equal(targets.length,1);assert((body.messages as Array<{content:string}>).some(m=>m.content.includes(sourceText)));
        if (scenario==='early-unready') await earlyGate;
        if (scenario==='early-open-stream') return new Response(response,{headers:{'content-type':'text/event-stream'}});
      } else await laterGate;
      const content=isEarly?earlyHead:frame('SPEAK',{SPEAK:{mode:'SAY',say:'I heard the correction.',floor_function:'answer'}});
      return new Response('data: '+JSON.stringify({choices:[{index:0,delta:{content},finish_reason:'stop'}]})+'\n\ndata: [DONE]\n\n',
        {headers:{'content-type':'text/event-stream'}});
    }
    if (floor && targets.length===2 && scenario==='corrected-thinking') {
      return new Response('data: '+JSON.stringify({choices:[{index:0,delta:{content:frame('SILENT',{})},finish_reason:'stop'}]})+'\n\ndata: [DONE]\n\n',
        {headers:{'content-type':'text/event-stream'}});
    }
    assert.equal(targets.length,1,'one original target per admitted opportunity');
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
  const physiology = createSleepPhysiology({wakeTauMs:3600000,sleepTauMs:1000,circadianPeriodMs:86400000,circadianAmplitude:0,
    sleepThreshold:.7,wakeThreshold:.1,minimumSleepMs:100,maximumSleepMs:1000},{atMs:processClock(),pressure:.25,circadianPhase:0});
  let foreground=false;
  const preparation=nativePreparation=createAuditoryPreparation(cfg,{port:perception.port,busy:()=>foreground || scenario==='busy',
    ...(floor && {stateSource:{read:physiology.snapshot,wake:()=>({sinceMs:0,generation:1,current:()=>true}),situated:false},
      sendFirstReply:(message: FirstReplyPreparationMessage)=>{hints.push(message);
        return (scenario==='voice-send-failed' && message.kind==='prepare_first_reply') || (scenario==='stance-send-failed' && message.kind==='first_reply_stance')
          ? 'not_sent' as const : 'handed_over' as const;}})});
  cleanup.push(()=>preparation.close());
  const cognitive:CognitiveCycleConfig={context:{strategy:'structured',promptLayout:'stable-prefix',maxInputTokens:8192,
    maxMessageBytes:32768,tokenizerId:'synthetic-exact-envelope',countMessages(messages){counted.push(JSON.stringify(messages));return messages.length;}},
    self:()=>self.context({kind:'identity'}),perception:perception.port,selfContext:true,decisionWire:'first-clause-v1',
    responsePreparation:{select:preparation.select,...(preparation.readListeningStance && {readListeningStance:preparation.readListeningStance})},
    ...(floor && {commitments:{read:()=>[],current:()=>false,retain:()=>{},physiology:physiology.snapshot}}),diagnostics:{version:'V2',maxBytes:131072},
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
    speech_on:99,t_audio_end:100,t_observed:100,clock:CLOCK,source:'sensevoice',text:floor ? sourceText : 'hello',lang:'en',addressed:'unknown',ttl_ms:8000});
  if (early) {
    await until(()=>targets.length===1||observations.some(o=>o.phase==='HOST_RETURN'||o.phase==='DRIVER_ERROR'));
    assert.equal(targets.length,1);assert.equal(drafts.length,0,'one original formal call replaces the speculative draft');
    if (scenario==='early-open-stream') writer.enqueue(Buffer.from('data: '+JSON.stringify({choices:[{index:0,delta:{content:earlyHead.slice(0,earlyHead.indexOf(',"tails"'))},finish_reason:null}]})+'\n\n'));
    if (scenario!=='early-unready') await until(()=>hints.some(h=>h.kind==='first_reply_stance'));
    assert.equal(sent.length,0,'the original seven-way choice has no public action before confirmed hearing');
    const rec:HeardRecord={iface:EDGE_IFACE,kind:'observed',sense:'mic',body_id:BODY,session:SESSION,seq:2,
      artifact:{asr:'synthetic'},label_ns:'synthetic',calib:{asr:'synthetic'},t_start:99,t_end:100,clock:CLOCK,clock_unc:0,
      valid_until:null,stage:'final',segment:0,content:scenario==='early-correction'?'I meant the gates.':sourceText,confidence:.9,
      alternatives:[],lang:'en',affect_other:null,events:[],track_id:null,speaker_hyp:null,addressed:{value:'to_her',confidence:.9},
      retain:'text',self_output:false,raw_ref:null};
    const started=performance.now(); const admitted=driver.receive(rec);assert.equal(admitted.salient,'heard');
    if (scenario==='early-duplicate') assert.equal(driver.receive(rec).outcome,'DUPLICATE');
    if (scenario==='early-newer') assert.equal(driver.receive({...rec,seq:3,segment:1,t_start:100,t_end:100,content:'The amber marker instead.'}).salient,'heard');
    if (scenario==='early-unready') earlyRelease();
    const fallback=scenario==='early-unready'||scenario==='early-correction'||scenario==='early-newer';
    if (fallback) await until(()=>targets.length===2);
    const positive=!fallback&&scenario!=='early-silent';
    if (positive) {
      await until(()=>sent.length>0);const first=sent[0]!;assert.equal(first.kind,'say');
      assert.equal(first.text,scenario==='early-holding'?thinking.say:answer.say);
      assert.equal(first.floor_function,scenario==='early-holding'?'thinking':'answer');
      const bound=hints.find(h=>h.kind==='bind_first_reply');assert(bound);assert.equal(bound.action,first.action);assert.equal(bound.nonce,first.nonce);
      if (scenario==='early-holding') {
        assert.equal(driver.receive({iface:EDGE_IFACE,kind:'playback',body_id:BODY,session:SESSION,seq:3,action:first.action,nonce:first.nonce,
          played_units:[...first.text].length,total_units:[...first.text].length,complete:true,interrupted_by:null,t_start:100,t_end:100,clock:CLOCK}).outcome,'ADMITTED');
        await until(()=>sent.length===2);const tail=sent[1]!;assert.equal(tail.kind,'say');assert.equal(tail.floor_function,'answer');
        assert.deepEqual(tail.floor_parent,{action:first.action,nonce:first.nonce});
      }
    }
    await new Promise<void>(done=>setTimeout(done,1050));assert(performance.now()-started>=1000);
    assert.equal(targets.length,fallback?2:1);if(!positive)assert.equal(sent.length,0);
    laterRelease();
    if (scenario==='early-open-stream') {
      writer.enqueue(Buffer.from('data: '+JSON.stringify({choices:[{index:0,delta:{content:',"tails":[]}'},finish_reason:'stop'}]})+'\n\ndata: [DONE]\n\n'));writer.close();
    }
    await driver.idle();await until(()=>!host.snapshot().actualPending);
    if(fallback) {const first=sent[0]!;assert.equal(first.kind,'say');assert.equal(first.text,'I heard the correction.');}
    else {
      const returned=observations.find(o=>o.phase==='HOST_RETURN');assert(returned?.phase==='HOST_RETURN');assert.equal(returned.result.kind,'SELECTED');
      assert.equal(returned.result.option,scenario==='early-silent'?'SILENT':'SPEAK');
      assert.deepEqual(returned.opportunity?.triggers.map(x=>x.ref.seq),[2]);assert.equal(vault.reserved,1);
    }
    return;
  }
  if (scenario!=='busy') await until(()=>drafts.length===2);await tick();await tick();
  assert.equal(targets.length,0);assert.equal(sent.length,0);assert.equal(vault.reserved,0);assert.equal(counted.length,0);
  assert.equal(observations.length,0);
  for(const draft of drafts){assert.equal(draft.max_tokens,16);assert.equal(draft.temperature,0);assert.equal(draft.vllm_xargs,undefined);}
  assert(!perception.port.capture().text.includes('SYNTHETIC_PRIVATE_DRAFT'));
  // End preparation without discarding a completed hint or bypassing ordinary final ingress.
  driver.advisory({iface:'auditory-provisional/1',kind:'boundary',body_id:BODY,session:SESSION,job_id:1,
    speech_on:99,t_observed:100,clock:CLOCK,reason:'finalized',final_addressed:'to_her'});
  assert.equal(targets.length,0);assert.equal(sent.length,0);
  if (scenario==='scope-revised') driver.advisory({iface:'auditory-provisional/1',kind:'boundary',body_id:BODY,session:SESSION,job_id:2,
    speech_on:99,t_observed:100,clock:CLOCK,reason:'resume'});
  if (scenario==='state-changed') physiology.setPhase('LIGHT',processClock());
  const heard:HeardRecord={iface:EDGE_IFACE,kind:'observed',sense:'mic',body_id:BODY,session:SESSION,seq:2,
    artifact:{asr:'synthetic'},label_ns:'synthetic',calib:{asr:'synthetic'},t_start:99,t_end:100,clock:CLOCK,clock_unc:0,
    valid_until:null,stage:'final',segment:0,content:finalText,confidence:.9,alternatives:[],lang:'en',affect_other:null,
    events:[],track_id:null,speaker_hyp:null,addressed:{value:'to_her',confidence:.9},retain:'text',self_output:false,raw_ref:null};
  const admitted=driver.receive(heard);assert.equal(admitted.outcome,'ADMITTED');assert.equal(admitted.salient,'heard');
  await until(()=>targets.length===1||observations.some(event=>event.phase==='DRIVER_ERROR'));
  assert.equal(observations.some(event=>event.phase==='DRIVER_ERROR'),false);assert.equal(targets.length,1);assert.equal(sent.length,0);
  const wire=JSON.parse(targets[0]!);
  if (floor) {
    const stance = hints.find(h=>h.kind==='first_reply_stance'), prepared=hints.find(h=>h.kind==='prepare_first_reply');
    if (scenario==='busy') { assert.equal(drafts.length,0);assert.equal(hints.length,0); }
    else {
      assert(stance);const predicted=scenario==='defer-answered'?'defer':scenario==='silent-thinking'||scenario==='scope-revised'?'silent':'willing';
      assert.equal(stance.stance,predicted);assert.equal(stance.job_id,1);assert.match(stance.proposal,/^[a-f0-9]{32}$/);
      assert.equal('text' in stance,false);assert.equal('action' in stance,false);
      const voiced=predicted==='willing' && scenario!=='willing-without-voice' && scenario!=='anticipated-willing';
      assert.equal(stance.floor_function,voiced?'thinking':undefined);
      assert.equal(stance.expected_heard_sha256,scenario==='anticipated-willing'?createHash('sha256').update(finalText,'utf8').digest('hex'):undefined);
      if (voiced && scenario!=='stance-send-failed') assert.equal(prepared?.proposal,stance.proposal);else assert.equal(prepared,undefined);
      if (scenario==='changed-final'||scenario==='scope-revised'||scenario==='state-changed') assert(hints.some(h=>h.kind==='drop_first_reply'&&h.proposal===stance.proposal));
    }
    const actions=wire.messages.map((m:{content:string})=>{try{return JSON.parse(m.content);}catch{return null;}}).find((m:{purpose?:string}|null)=>m?.purpose==='available-internal-actions');
    const expectedStance=scenario==='busy'||scenario==='changed-final'||scenario==='state-changed'||scenario==='scope-revised'?undefined:stance?.stance;
    assert.equal(actions.listening_stance,expectedStance);assert(counted.includes(JSON.stringify(wire.messages)));
    assert(!JSON.stringify(wire.messages).includes('Consider the direction of light.'));
    const silent = !['defer-answered','silent-thinking','thinking-unmarked-tail','corrected-thinking','voice-send-failed','stance-send-failed'].includes(scenario);
    const direct = scenario==='defer-answered';
    const text=' The marks track the sun.';
    const tails=silent||direct?[]:[{option:'SPEAK',text,...(scenario==='thinking-unmarked-tail'?{}:{floor_function:'answer'})}];
    const actual=frame(silent?'SILENT':'SPEAK',silent?{}:{SPEAK:direct?answer:thinking},tails);
    const push=(content:string|null,finish:string|null=null)=>writer.enqueue(Buffer.from('data: '+JSON.stringify({choices:[{index:0,delta:{content},finish_reason:finish}]})+'\n\n'));
    push(actual);push(null,'stop');writer.enqueue(Buffer.from('data: [DONE]\n\n'));writer.close();
    if (!silent) {
      await until(()=>sent.length===1);const first=sent[0]!;assert.equal(first.kind,'say');
      assert.equal(first.floor_function,direct?'answer':'thinking');assert.equal(first.floor_parent,undefined);
      if (!direct) {
        let seq=3;
        if (scenario==='corrected-thinking') {
          const newer=driver.receive({...heard,seq:seq++,t_start:100,t_end:100,segment:1,content:'Use the other sundial.'});
          assert.equal(newer.outcome,'ADMITTED');assert.equal(newer.salient,'heard');
        }
        assert.equal(driver.receive({iface:EDGE_IFACE,kind:'playback',body_id:BODY,session:SESSION,seq,
          action:first.action,nonce:first.nonce,played_units:[...first.text].length,total_units:[...first.text].length,
          complete:true,interrupted_by:null,t_start:100,t_end:100,clock:CLOCK}).outcome,'ADMITTED');
      }
    }
    await driver.idle();await until(()=>!host.snapshot().actualPending);
    const outcomes=observations.filter(o=>o.phase==='HOST_RETURN');
    assert.equal(outcomes[0]?.result.observation?.selectedOption,silent?'SILENT':'SPEAK');
    assert.equal(targets.length,scenario==='corrected-thinking'?2:1);
    const appended=!silent&&!direct&&scenario!=='corrected-thinking';
    assert.equal(sent.length,silent?0:appended?2:1);
    if (stance && !['thinking-unmarked-tail','corrected-thinking'].includes(scenario)) {
      assert.equal(hints.filter(h=>h.kind==='drop_first_reply'&&h.proposal===stance.proposal).length,1);
      assert(!hints.some(h=>h.kind==='bind_first_reply'));
    }
    if (scenario==='thinking-unmarked-tail'||scenario==='corrected-thinking') {
      const bound=hints.find(h=>h.kind==='bind_first_reply');assert(bound);const first=sent[0]!;
      assert.equal(bound.action,first.action);assert.equal(bound.nonce,first.nonce);assert.equal(bound.proposal,stance!.proposal);
    }
    if (appended) {
      const first=sent[0]!,tail=sent[1]!;assert.equal(tail.kind,'say');assert.equal(tail.text,text);
      assert.deepEqual(tail.floor_parent,{action:first.action,nonce:first.nonce});
      assert.equal(tail.floor_function,scenario==='thinking-unmarked-tail'?undefined:'answer');
    }
    return;
  }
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
  assert.equal(vault.reserved,1);assert.equal(drafts.length,2);assert(host.readSelfContext!());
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
  assert.equal(result.result.option,'SPEAK');assert.equal(targets.length,1);assert.equal(drafts.length,2);assert.equal(sent.length,1);
  assert.equal(raw.snapshot()?.settled,true);assert.equal(vault.reserved,1);
  assert.notEqual(driver.receive(heard).outcome,'ADMITTED');await driver.idle();
  assert.equal(targets.length,1);assert.equal(drafts.length,2);assert.equal(sent.length,1);
}

test('admitted final alone consumes a completed auditory draft in the same stable-prefix self-context first-clause Host request', t=>runAuditoryHost(t));
for (const scenario of ['willing-reversed','defer-answered','silent-thinking','thinking-unmarked-tail','corrected-thinking','changed-final','busy','willing-without-voice','stance-send-failed','voice-send-failed','state-changed','scope-revised','early-direct','early-holding','early-silent','early-correction','early-open-stream','early-unready','anticipated-willing','early-duplicate','early-newer'] as const)
  test('functional floor in the original auditory driver and first-clause Host: '+scenario,t=>runAuditoryHost(t,scenario));
