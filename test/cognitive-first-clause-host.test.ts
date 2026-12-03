import assert from 'node:assert/strict';
import { mkdirSync, mkdtempSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import test from 'node:test';
import type { TestContext } from 'node:test';
import { generateKeySet } from '../src/anchored-codec.ts';
import { AnchoredVault } from '../src/anchored-vault.ts';
import { createAnchoredLiveChoiceReceiptContext, createAnchoredLiveChoiceWorker, createAnchoredPublishedMemoryLiveDeliveryHost } from '../src/anchored-published-memory-live-choice-host.ts';
import { createChatHttpService } from '../src/chat-http-service.ts';
import { DECISION_OPTIONS } from '../src/cognitive-decision-codec.ts';
import { MODEL_ONLY_DECISION_POLICY, FIXED_DECISION_POLICY } from '../src/cognitive-decision-policy.ts';
import { bindCognitiveCycleHttpBudget, captureCognitiveCycleConfig } from '../src/cognitive-cycle-runtime.ts';
import type { LatentSpeechSource } from '../src/latent-speech.ts';
import type { CognitiveCycleConfig } from '../src/cognitive-cycle-runtime.ts';
import { firstClauseProtocol, firstClauseResponseFormat } from '../src/cognitive-first-clause.ts';
import { projectCp1Timing } from '../src/cp1-local-bindings.ts';
import { compactDecisionResponseFormat } from '../src/cognitive-compact-decision.ts';
import { EDGE_IFACE } from '../src/edge-percept-contract.ts';
import type { EffectorCommand, HeardRecord, SayCommand, PlaybackRecord } from '../src/edge-percept-contract.ts';
import type { CognitiveCycleResult } from '../src/live-choice-host.ts';
import { createPerceptualDriver } from '../src/perceptual-driver.ts';
import type { PerceptualDriverObservation } from '../src/perceptual-driver.ts';
import { createLinuxMemoryAdmission } from '../src/linux-memory-admission.ts';
import { LocalSqliteAuthority } from '../src/local-sqlite-authority.ts';
import { createManualLiveChoiceClock, processClock } from '../src/passive-time.ts';
import { createPerceptualCycle, readNativePerceptualCommit } from '../src/perceptual-cycle.ts';
import { createRawTextHttpPortWithDiagnostics, serializeRawTextRequest } from '../src/raw-text-http.ts';
import { bindConditionalFirstClause, createConditionalFirstClause } from '../src/conditional-first-clause.ts';
import { createThalamicSpeech } from '../src/thalamic-speech.ts';
import { createThalamusReceiver, decodeThalamus, encodeThalamus } from '../src/thalamus-bus.ts';
import { createSleepPhysiology } from '../src/sleep-physiology.ts';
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

const sceneDetector = { classSet: 'synthetic/1', modelSha256: 'a'.repeat(64), preprocessSha256: 'b'.repeat(64) };

function fixture(t:TestContext,options:{latentSpeech?:LatentSpeechSource;functionalFloor?:boolean;selection?:'top'|'sample';biased?:boolean;voice?:boolean;scene?:boolean;visual?:boolean;think?:boolean;whole?:boolean;holdFirst?:Promise<void>;
  timeoutMs?:number;cancel?:()=>Promise<void>;sendOutcome?:'handed_over'|'not_sent'|'unknown';onTransport?:(c:EffectorCommand)=>void}={}) {
  const directory=mkdtempSync(join(tmpdir(),'first-clause-host-'));t.diagnostic('RETAINED_SYNTHETIC_ROOT: '+directory);
  const cleanup:Array<()=>void>=[];t.after(()=>{for(const f of cleanup.reverse())f();});
  const wall=createManualLiveChoiceClock(100000),mono=createManualLiveChoiceClock(1000),edge=createManualLiveChoiceClock(100);
  const sent:EffectorCommand[]=[],bodies:string[]=[],counted:string[]=[];let seq=1,reads=0;
  mkdirSync(join(directory,'perception'), { mode: 0o700 });
  const owner=createPerceptualCycle({instanceDirectory:join(directory,'perception'),journalId:'first-journal',
    body:{body_id:BODY,label:'Synthetic body'},clock:edge.read,monotonic:edge.read,observationVersion:'V2',
    ...(options.functionalFloor && {functionalFloor:true as const}),
    ...(options.visual ? { policy: { unknownAddressee: 'keep_text' as const },
      eyes: { clock: CLOCK, motion_threshold: { value: .15, source: 'synthetic' } },
      visualGlance: { version: 'visual-glance/2' as const, reflex: 'REPORT_ONLY' as const } } : {}),
    ...(options.scene ? { eyes: { clock: CLOCK, motion_threshold: { value: .15, source: 'synthetic' } },
      visualScene: { version: 'visual-scene/1' as const, maxAgeMs: 5000, detector: { ...sceneDetector, classLabels: ['cup'] } } } : {}),
    send(c){sent.push(c);options.onTransport?.(c);if(options.sendOutcome==='unknown')throw Error('synthetic missing acknowledgement');
      return options.sendOutcome??'handed_over';}});cleanup.push(()=>owner.close());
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
  const raw=createRawTextHttpPortWithDiagnostics(http,{fetch:async(_url,init)=>{
    const responseBody=new ReadableStream<Uint8Array>({start(c){writer=c;},...(options.cancel?{cancel:options.cancel}:{})});
    bodies.push(String(init?.body));
    if (bodies.length === 1 && options.holdFirst) await options.holdFirst;
    return new Response(responseBody,{headers:{'content-type':options.whole ? 'application/json' : 'text/event-stream'}});}});
  const worker=createAnchoredLiveChoiceWorker({vault,raw:raw.port,memory,limits:{total:4,hourly:4,daily:4},clock:mono.read});
  const service=createChatHttpService({publicOrigin:'https://first.synthetic.invalid',sender:{id:'sender',displayName:'Synthetic'},
    channel:{id:'channel',displayName:'Synthetic'},clock:{wall:wall.read,monotonic:mono.read}});cleanup.push(()=>service.owner.close());
  const self=createSubjectSelfModelCore({identity:{coreId:'first-self',scopeIdentity:identity,primaryLanguage:'en',facts:[]}});
  const physiology = options.functionalFloor ? createSleepPhysiology({
    wakeTauMs:3600000,sleepTauMs:1000,circadianPeriodMs:86400000,circadianAmplitude:0,
    sleepThreshold:.7,wakeThreshold:.1,minimumSleepMs:100,maximumSleepMs:1000,
  },{atMs:processClock(),pressure:.25,circadianPhase:0}) : null;
  const config:CognitiveCycleConfig={context:{strategy:'structured',maxInputTokens:8192,maxMessageBytes:32768,
    tokenizerId:'synthetic-count',countMessages:messages=>{counted.push(JSON.stringify(messages));return messages.length;}},
    self:()=>self.context({kind:'identity'}),perception:owner.port,decisionWire:options.latentSpeech ? 'latent-speech-v1' : options.whole ? 'compact-v6' : 'first-clause-v1',
    ...(options.latentSpeech ? {latentSpeech:options.latentSpeech} : {}),
    ...(physiology && {
      commitments:{read:()=>[],current:()=>false,retain:()=>{},physiology:physiology.snapshot},
      responsePreparation:{select:()=>null,readListeningStance:()=>null},
    }),
    ...(options.think ? { thinkContinuation: 'once' as const } : {}),
    ...(options.voice===false?{situated:{version:'situated-v1' as const,channels:{voice:false,text:true},declared:[]}}:{}),
    diagnostics:{version:'V2',maxBytes:131072},decision:{parameters:{...(options.biased?FIXED_DECISION_POLICY:MODEL_ONLY_DECISION_POLICY),selection:options.selection ?? 'top'},seed:11,
      read:()=>{reads++;return {modulation:{explorationTemperature:.5,proactiveThreshold:.5,restBias:options.biased?1:.5,
        verbosity:.5,riskAversion:.5},initiative:false};}}};
  const host=createAnchoredPublishedMemoryLiveDeliveryHost({worker,run,identity,service,
    route:{lease:'first-route',senderId:'sender',channelId:'channel',decide:true,takeInput:true,express:true},
    contextGrant:{purpose:'PUBLISHED_MEMORY_FOR_EXPLICIT_LIVE_CHOICE',refs:[],read:true,choiceUse:true,disclosure:'BOUND_ROUTE'},
    timeoutMs:options.timeoutMs??5000,clock:mono.read,cognitiveCycle:config});cleanup.push(()=>host.close());
  const bytes=(text:string)=>writer.enqueue(Buffer.from(text));
  const delta=(content:string|null,finish:string|null=null)=>bytes('data: '+JSON.stringify({id:'synthetic-stream',object:'chat.completion.chunk',
    model:'synthetic-first',choices:[{index:0,delta:{content},finish_reason:finish}]})+'\n\n');
  const end=()=>{delta(null,'stop');bytes('data: [DONE]\n\n');writer.close();};
  const playback=(command:SayCommand,complete=true):PlaybackRecord=>({iface:EDGE_IFACE,kind:'playback',body_id:BODY,session:command.session,
    seq:++seq,action:command.action,nonce:command.nonce,played_units:complete?[...command.text].length:0,
    total_units:[...command.text].length,complete,interrupted_by:complete?null:'stopped',t_start:100,t_end:100,clock:CLOCK});
  const played=(command:SayCommand,complete=true)=>owner.receive(playback(command,complete));
  const whole = (content: string) => {
    bytes(JSON.stringify({ model: 'synthetic-first', choices: [{ index: 0, finish_reason: 'stop', message: { role: 'assistant', content } }] }));
    writer.close();
  };
  function hearCorrection() {
    const record:HeardRecord = {iface:EDGE_IFACE,kind:'observed',sense:'mic',body_id:BODY,session:SESSION,seq:++seq,
      artifact:{asr:'synthetic'},label_ns:'synthetic',calib:{asr:null},t_start:99,t_end:100,clock:CLOCK,clock_unc:0,
      valid_until:null,stage:'final',segment:seq,content:'我改口了。',confidence:.95,alternatives:[],lang:'zh',
      affect_other:null,events:[],track_id:null,speaker_hyp:null,addressed:{value:'to_her',confidence:.95},
      retain:'text',self_output:false,raw_ref:null};
    const admitted=owner.receive(record);assert.equal(admitted.outcome,'ADMITTED');return admitted;
  }
  return {host,owner,sent,bodies,counted,config,raw,delta,end,bytes,played,playback,hearCorrection,mono,edge,whole,get reads(){return reads;},
    call(id='one'){return host.considerCognitive({requestId:id,selection:host.select(slots())});}};
}


test('numeric decisions go through the original host and SAY settlement while the lexical producer is still running', async t => {
  let release!: () => void;
  const held = new Promise<void>(resolve=>{ release=resolve; });
  const heard = '陆琪订了107张。';
  const f = fixture(t, {latentSpeech:{async generate(req, emit) {
    assert.equal(req.validateBeforeSend(),true);
    assert(req.messages.some(m=>typeof m.content==='string' && m.content.includes('Speak conversationally')));
    assert(!req.messages.some(m=>typeof m.content==='string' && m.content.includes('Return one outer JSON')));
    emit({kind:'readout', values:[3,-2,-2,.2,.4,0,0,2,-2,-2]});
    emit({kind:'clause',text:heard});
    await held;
    return heard;
  }}});
  const job=f.call('latent-native');
  try {
    await Promise.race([until(()=>f.sent.some(s=>s.kind==='say')), job.then(result=>{ throw new Error('terminated before SAY: '+JSON.stringify(result)); })]);
    const command=f.sent.find(s=>s.kind==='say')!;
    assert.equal(command.text,heard);
    assert.equal(f.bodies.length,0);
    f.played(command,false);
  } finally { release(); }
  await job;
  assert.equal(f.sent.filter(s=>s.kind==='say').length,1);
});

test('a numerical wait or silence leaves the floor with the speaker', async t => {
  for (const stance of [1,2]) {
    const f=fixture(t,{latentSpeech:{async generate(req,emit) {
      req.validateBeforeSend();
      const z=[-2,-2,-2,0,0,0,0,1,0,0];z[stance]=3;
      emit({kind:'readout',values:z});
      return '';
    }}});
    const r=await f.call('latent-quiet-'+stance);
    assert.equal(f.sent.filter(s=>s.kind==='say').length,0);
    assert.equal(f.bodies.length,0);
    assert.notEqual(r.kind,'REFUSED');
  }
});

test('latent waiting cannot select physiological rest under biased or sampled choice', async t => {
  for (const selection of ['top','sample'] as const) {
    const f = fixture(t,{selection,biased:true,latentSpeech:{async generate(request,emit) {
      assert.equal(request.validateBeforeSend(),true);
      emit({kind:'readout',values:[-8,-6,-7,0,0,0,0,1,0,0]});
      return '';
    }}});
    const result = await f.call('quiet-' + selection);
    assert.equal(result.kind,'SELECTED');
    assert.equal(result.option,'SILENT');
    assert.equal(f.sent.length,0);
  }
});

test('latent first-clause function comes from the source and the spoken tail keeps its original parent', async t => {
  for (const mode of ['unmarked','completed','interrupted']) {
    const marked = mode !== 'unmarked';
    let release!: () => void;
    const hold = new Promise<void>(resolve=>{ release=resolve; });
    const f = fixture(t,{functionalFloor:true,latentSpeech:{async generate(request,emit) {
      assert.equal(request.validateBeforeSend(),true);
      emit({kind:'readout',values:[4,-3,-3,0,0,0,0,1,-1,-1]});
      emit({kind:'clause',text:'让我想想。',...(marked && {floorFunction:'thinking' as const})});
      if (marked) emit({kind:'tail',text:'答案是七。',floorFunction:'answer'});
      await hold;
      return marked ? '让我想想。答案是七。' : '让我想想。';
    }}});
    const job = f.call('function-' + mode);
    try {
      await until(()=>f.sent.some(c=>c.kind==='say'));
      const first = f.sent.find(c=>c.kind==='say')!;
      assert.equal(first.floor_function,marked ? 'thinking' : undefined);
      if (mode === 'interrupted') f.hearCorrection();
      f.played(first);
      if (mode === 'completed') {
        await until(()=>f.sent.filter(c=>c.kind==='say').length===2);
        const second=f.sent.filter(c=>c.kind==='say')[1]!;
        assert.equal(second.floor_function,'answer');
        assert.deepEqual(second.floor_parent,{action:first.action,nonce:first.nonce});
        f.played(second);
      }
    } finally { release(); await job; }
    assert.equal(f.sent.filter(c=>c.kind==='say').length,mode === 'completed' ? 2 : 1);
  }
});


function firstSayProjection(source:LatentSpeechSource,failTransport=false) {
  const packets:Uint8Array[]=[];
  const turn={turn:45n,revision:3n};
  const rx=createThalamusReceiver('edge',9n,{execution_ref:1},()=>100);
  const bridge=createThalamicSpeech({edge:rx,coreDomain:12n,adapter:1,executionSource:{body_id:BODY,session:SESSION},
    turnFor:()=>turn,projections:[],sendVector(bytes){packets.push(bytes);if(failTransport)throw Error('synthetic vector loss');}});
  return {packets,turn,rx,bridge,source:bridge.bind(source)};
}

function checkProjectedReceipt(p:ReturnType<typeof firstSayProjection>,rec:PlaybackRecord) {
  p.rx.receive(encodeThalamus({channel:'execution_ref',seq:BigInt(rec.seq)+1n,...p.turn,clock_domain:9n,adapter:1,
    status:'fresh',edge_elapsed_ms:0,values:new Float32Array([rec.played_units,rec.total_units,Number(rec.complete),0])}));
  assert.equal(p.bridge.acknowledge({...rec,nonce:'0'.repeat(32)}),null);
  assert.equal(p.bridge.acknowledge(rec)?.action,rec.action);
  assert.equal(p.bridge.acknowledge(rec),null);
}

for (const outcome of ['handed_over','not_sent','unknown','lost-vector'] as const)
  test('native first SAY observes the original dispatched command: '+outcome,async t=>{
    const text='Same native words.';
    const p=firstSayProjection({async generate(input,emit){
      assert.equal(input.validateBeforeSend(),true);
      emit({kind:'readout',values:[4,-2,-2,.3,0,0,0,2,0,0]});
      emit({kind:'clause',text});
      return text;
    }},outcome==='lost-vector');
    const f=fixture(t,{latentSpeech:p.source,sendOutcome:outcome==='lost-vector'?'handed_over':outcome});
    const result=await f.call('source-'+outcome);
    const cmd=f.sent[0];assert(cmd?.kind==='say');assert.equal(cmd.text,text);
    assert.equal(f.sent.length,1);
    assert.equal(p.packets.length,outcome==='handed_over'||outcome==='lost-vector'?1:0);
    if(outcome==='handed_over'){
      const packet=decodeThalamus(p.packets[0]!);
      assert.deepEqual([packet.turn,packet.revision],[p.turn.turn,p.turn.revision]);
      const record=f.playback(cmd);assert.equal(f.owner.receive(record).outcome,'ADMITTED');
      checkProjectedReceipt(p,record);
    }
    if(outcome==='lost-vector')assert.equal(result.kind,'SELECTED');
  });

for (const mode of ['confirmed','cancelled','revised','withdrawn','superseded'] as const)
  test('held latent SAY after producer settlement follows the original HEARD: '+mode,async t=>{
    const first='Same native words.',tail=' More.';let settled=false,selected=false,producerCalls=0;
    const p=firstSayProjection({async generate(input,emit){
      assert.equal(input.validateBeforeSend(),true);
      emit({kind:'readout',values:[4,-2,-2,.3,0,0,0,2,0,0]});
      producerCalls++;
      emit({kind:'clause',text:first,floorFunction:'thinking'});
      if(mode==='confirmed')emit({kind:'tail',text:tail,floorFunction:'answer'});
      return first+(mode==='confirmed'?tail:'');
    }});
    // Use the original producer's settlement as a barrier before the HEARD event.
    const observed:LatentSpeechSource={generate(input,report){
      const original=p.source.generate(input,report);
      void original.then(()=>{settled=true;},()=>{settled=true;});return original;
    }};
    const f=fixture(t,{latentSpeech:observed,functionalFloor:true});
    const requestId='held-'+mode, selection=f.host.select(slots());
    const turn=createConditionalFirstClause({preview:'我改口了。',expected:'我改口了。',current:()=>true,
      selected(id,speech){assert.equal(id,requestId);assert.equal(speech?.voice.text,first);selected=true;},
      final:()=>f.owner.port.capture()});
    assert(bindConditionalFirstClause(selection,requestId,turn));
    const run=f.host.considerCognitive({requestId,selection});
    try{
      await until(()=>settled&&selected);
      await tick();
      assert.equal(f.sent.length,0);assert.equal(p.packets.length,0);
      if(mode==='confirmed'){
        assert.throws(()=>f.host.select(slots()),{code:'BUSY'});
        const second=await f.host.considerCognitive({requestId:'another-while-waiting',selection});
        assert(second.kind==='NOT_STARTED' && second.code==='BUSY');
        assert.equal(producerCalls,1);
      }
      if(mode==='cancelled')turn.cancel();
      else {
        if(mode==='revised')p.turn.revision++;
        if(mode==='withdrawn')p.bridge.withdraw(p.turn);
        if(mode==='superseded'){
          await p.bridge.bind({async generate(){return '';}}).generate({requestId:'other',messages:[],
            signal:new AbortController().signal,validateBeforeSend:()=>true},()=>{});
        }
        assert(turn.accept(f.hearCorrection()));
      }
      if(mode!=='cancelled'){
        await until(()=>f.sent.some(c=>c.kind==='say'));
        const cmd=f.sent[0];assert(cmd?.kind==='say');assert.equal(cmd.text,first);
        assert.equal(p.packets.length,mode==='confirmed'?1:0);
        const record=f.playback(cmd);assert.equal(f.owner.receive(record).outcome,'ADMITTED');
        if(mode==='confirmed'){
          checkProjectedReceipt(p,record);
          await until(()=>f.sent.length===2);const second=f.sent[1];assert(second?.kind==='say');
          assert.equal(second.text,tail);assert.deepEqual(second.floor_parent,{action:cmd.action,nonce:cmd.nonce});
          f.played(second);assert.equal(p.packets.length,1);
        }
      }
    }finally{if(!turn.published())turn.cancel();await run;}
    if(mode==='cancelled'){
      assert.equal(f.sent.length,0);
      const independent=f.owner.port.commit({requestId:'independent-same-text',snapshot:f.owner.port.capture(),
        action:{kind:'output',option:'SPEAK',utterance:{mode:'SAY',say:first}},firstClause:true,validateBeforeSend:()=>true});
      assert.equal(independent.commands[0]?.state,'HANDED_OVER');assert.equal(p.packets.length,0);
    }
  });


for (const order of ['vector-after-handover','vector-before-playback','playback-then-vector','not-sent-with-receipt','unknown-with-receipt'] as const)
  test('one native playback submitted within send reconciles once: '+order,async t=>{
    const text='Already on the device.';
    const p=firstSayProjection({async generate(input,emit){
      assert.equal(input.validateBeforeSend(),true);
      emit({kind:'readout',values:[4,-2,-2,.3,0,0,0,2,0,0]});
      emit({kind:'clause',text});return text;
    }});
    let onTransport: (c:EffectorCommand)=>void=()=>{};
    const outcome=order==='unknown-with-receipt'?'unknown':order==='not-sent-with-receipt'?'not_sent':'handed_over';
    const f=fixture(t,{latentSpeech:p.source,sendOutcome:outcome,onTransport:c=>onTransport(c)});
    const inputs:PlaybackRecord[]=[];
    const early:unknown[]=[];
    let intentsDuringSend=-1,admission='',vectors=0;
    const deliverVector=(rec:PlaybackRecord)=>{
      vectors++;
      assert(p.rx.receive(encodeThalamus({channel:'execution_ref',seq:BigInt(rec.seq)+1n,...p.turn,clock_domain:9n,
        adapter:1,status:'fresh',edge_elapsed_ms:0,values:new Float32Array([rec.played_units,rec.total_units,Number(rec.complete),0])})));
    };
    onTransport=c=>{
      if(c.kind!=='say')return;
      const playback=f.playback(c,order==='vector-before-playback');
      const rec=playback.complete?playback:{...playback,played_units:3};inputs.push(rec);
      if(order==='vector-before-playback'){
        deliverVector(rec);early.push(p.bridge.reconcileExecution(rec.seq));
      }
      admission=f.owner.receive(rec).outcome;
      if(admission==='ADMITTED')early.push(p.bridge.acknowledge(rec));
      if(order!=='vector-after-handover'&&order!=='vector-before-playback'){
        deliverVector(rec);early.push(p.bridge.reconcileExecution(rec.seq));
      }
      intentsDuringSend=p.packets.length;
    };
    await f.call('in-send-'+order);
    assert.equal(inputs.length,1);assert.equal(admission,'ADMITTED');
    assert.equal(intentsDuringSend,0);assert.equal(early.length,order==='vector-after-handover'?1:2);
    assert(early.every(value=>value===null));
    const original=inputs[0]!;
    if(order==='vector-after-handover')deliverVector(original);
    assert.equal(vectors,1);assert.equal(f.sent.length,1);
    const timing=readNativePerceptualCommit(f.owner.port,'in-send-'+order);
    assert.equal(timing?.firstSayHandover?.actionId,outcome==='handed_over'?original.action:undefined);
    const match=p.bridge.reconcileExecution(original.seq);
    if(outcome==='handed_over'){
      assert.equal(p.packets.length,1);
      assert.equal(match?.action,original.action);assert.equal(match?.playedUnits,original.played_units);
      assert.equal(match?.complete,original.complete);assert.equal(match?.source.seq,original.seq);
    }else{
      assert.equal(p.packets.length,0);assert.equal(match,null);
    }
    assert.equal(p.bridge.reconcileExecution(original.seq),null);
  });

function collision(t: TestContext, options: { holdFirst?: Promise<void>; timeoutMs?: number; think?: boolean; whole?: boolean; driverV2?: boolean } = {}) {
  const f = fixture(t, { ...options, visual: true });
  const observations: PerceptualDriverObservation[] = [], results: CognitiveCycleResult[] = [];
  const receipt = options.whole ? createAnchoredLiveChoiceReceiptContext(f.host) : undefined;
  if (receipt) t.after(() => receipt.close());
  const receipts: Array<ReturnType<NonNullable<typeof receipt>['read']>> = [];
  const driver = createPerceptualDriver({ perception: f.owner, host: f.host, select: () => f.host.select(slots()),
    close: () => f.host.close(), ...(options.driverV2 === false ? {} : { observationVersion: 'V2' as const }),
    observe: event => observations.push(event) }, { onResult: (_id, result) => {
      results.push(result);
      if (receipt && result.kind === 'REFUSED') receipts.push(receipt.read());
    } });
  t.after(() => driver.close());
  let seq = 10;
  const receive = (record: Record<string, unknown>) => driver.receive({ iface: EDGE_IFACE, body_id: BODY, session: SESSION, seq: ++seq, ...record });
  assert.equal(receive({ iface: 'edge-perception/0.4', kind: 'sensory_status', sense: 'camera', state: 'open',
    frame_ready: true, action: null, nonce: null, why: null, t: 100, clock: CLOCK }).outcome, 'ADMITTED');
  const visual = () => receive({ iface: 'visual-glance/2', kind: 'visual_attention', cause: 'motion', strength: .8,
    point: { x: .8, y: .25 }, selfCaused: false, cameraMotion: false, frame: {
      source: 'synthetic', sourceEpoch: 'motion', sampleSeq: 1, t: 100, clock: CLOCK, width: 640, height: 480 } });
  const heard = (word: string, addressee: 'to_her' | 'unknown' = 'to_her', patch: Partial<HeardRecord> = {}) => receive({ kind: 'observed', sense: 'mic',
    artifact: { asr: 'synthetic' }, label_ns: 'synthetic', calib: { asr: 'synthetic' }, t_start: 99, t_end: 100,
    clock: CLOCK, clock_unc: 0, valid_until: 102, stage: 'final', segment: seq + 1, content: word,
    confidence: .95, alternatives: [], lang: 'en', affect_other: null, events: [], track_id: null, speaker_hyp: null,
    addressed: { value: addressee, confidence: .95 }, retain: 'text', self_output: false, raw_ref: null, ...patch });
  const finish = (option: 'SPEAK' | 'SILENT' | 'THINK', payloads: unknown = {}) => {
    const raw = head(payloads, DECISION_OPTIONS.map(o => o === option ? 4 : -4));
    if (options.whole) f.whole(raw);
    else { f.delta(prefix(raw) + ',"tails":[]}'); f.end(); }
  };
  return { ...f, driver, visual, heard, finish, observations, results, receipts };
}

for (const scenario of ['unpublished SAY', 'complete BOTH', 'autonomous SILENT', 'mixed root', 'unknown addressee', 'THINK child'] as const) {
  test(`the native visual opportunity and hearing preserve ${scenario}`, async t => {
    const child = scenario === 'THINK child';
    const f = collision(t, { think: child, driverV2: scenario !== 'unpublished SAY' });
    assert.equal(f.visual().salient, 'visual');
    if (scenario === 'mixed root') assert.equal(f.heard('Mixed original.').salient, 'heard');
    await until(() => f.bodies.length === 1);
    if (child) {
      f.finish('THINK', { THINK: { note: 'A private visual impression.' } });
      await until(() => f.bodies.length === 2);
    }
    const first = f.heard('First new hearing.', scenario === 'unknown addressee' ? 'unknown' : 'to_her');
    assert.equal(first.salient, 'heard');
    if (scenario !== 'unknown addressee') assert.equal(f.heard('Second new hearing.').salient, 'heard');
    const count = child ? 2 : 1;
    const silent = scenario === 'autonomous SILENT', both = scenario === 'complete BOTH';
    const payload = both ? { mode: 'BOTH', say: 'Old spoken.', write: 'Old written.' } : { mode: 'SAY', say: 'Old spoken.' };
    const selected = silent ? 'SILENT' : 'SPEAK';
    f.delta(prefix(head(silent ? {} : { SPEAK: payload }, DECISION_OPTIONS.map(o => o === selected ? 4 : -4))));
    await tick();
    assert.equal(f.bodies.length, count);
    assert(f.host.snapshot().actualPending);
    f.delta(',"tails":[]}'); f.end();
    await until(() => f.bodies.length === count + 1);
    const allowPublic = scenario === 'mixed root' || scenario === 'unknown addressee';
    assert.deepEqual(f.sent.map(c => c.kind), allowPublic ? ['say'] : []);
    const old = child ? f.results[0]?.thinkContinuation?.result : f.results[0];
    if (silent || allowPublic) assert.equal(old?.kind === 'SELECTED' && old.option, selected);
    else assert.equal(old?.kind === 'REFUSED' && old.code, 'SUPERSEDED_BY_HEARING');
    assert(f.bodies.at(-1)!.includes('First new hearing.'));
    if (scenario !== 'unknown addressee') assert(f.bodies.at(-1)!.includes('Second new hearing.'));
    f.finish('SILENT'); await f.driver.idle();
    assert.equal(f.bodies.length, count + 1);
    assert.equal(f.results[1]?.kind === 'SELECTED' && f.results[1].option, 'SILENT');
  });
}


test('a complete nonstreaming reply yields its public choice and records the original no-output receipt', async t => {
  const f = collision(t, { whole: true });
  assert.equal(f.visual().salient, 'visual');
  await until(() => f.bodies.length === 1);
  assert.equal(JSON.parse(f.bodies[0]!).stream, false);
  assert.equal(f.heard('Current hearing.').salient, 'heard');
  f.finish('SPEAK', { SPEAK: { mode: 'SAY', say: 'Old spoken.' } });
  await until(() => f.bodies.length === 2);
  assert.deepEqual(f.sent, []);
  assert.equal(f.results[0]?.kind === 'REFUSED' && f.results[0].code, 'SUPERSEDED_BY_HEARING');
  const receipt = f.receipts[0];
  assert(receipt?.kind === 'AVAILABLE');
  const entry = receipt.entries.at(-1);
  assert.equal(entry?.refusalCode, 'SUPERSEDED_BY_HEARING');
  assert.equal(entry?.durableState, 'completed_no_output');
  assert.equal(entry?.physicalSettlement, 'NOT_EXPOSED');
  f.finish('SILENT'); await f.driver.idle();
});

for (const directed of [false, true]) {
  test(`an admitted ${directed ? 'directed' : 'backchannel'} partial leaves the final hearing as the only new opportunity`, async t => {
    const f = collision(t);
    assert.equal(f.visual().salient, 'visual'); await until(() => f.bodies.length === 1);
    const partial = f.heard('Provisional words.', 'to_her', { stage: 'partial',
      turn: { event: 'continuing', backchannel: !directed, endProbability: .1 } });
    assert.equal(partial.outcome, 'ADMITTED'); assert.equal(partial.salient, null);
    f.finish('SPEAK', { SPEAK: { mode: 'SAY', say: 'Old spoken.' } }); await f.driver.idle();
    assert.equal(f.bodies.length, 1); assert.equal(f.sent.length, directed ? 0 : 1);
    const final = f.heard('Finished speaking.');
    await until(() => f.bodies.length === 2);
    const requests = f.observations.filter(o => o.phase === 'BEFORE_CONSIDER');
    assert.deepEqual(requests[1]!.opportunity?.triggers, [final.trigger]);
    assert(f.bodies[1]!.includes('Finished speaking.'));
    f.finish('SILENT'); await f.driver.idle();
    assert.equal(f.results.length, 2);
  });
}

for (const beforeTimeout of [true, false]) {
  test(`a single directed hearing ${beforeTimeout ? 'before' : 'after'} local timeout resumes on the original permit release`, async t => {
    let release!: () => void;
    const holdFirst = new Promise<void>(resolve => { release = resolve; });
    const f = collision(t, { holdFirst, timeoutMs: 350 });
    try {
      assert.equal(f.visual().salient, 'visual'); await until(() => f.bodies.length === 1);
      const before = beforeTimeout ? f.heard('Parked original.') : null;
      await until(() => f.results.some(r => r.kind === 'UNKNOWN' && r.code === 'TIMEOUT'));
      const first = before ?? f.heard('Parked original.');
      await f.driver.idle();
      assert(f.host.snapshot().actualPending);
      assert(f.results.some(r => r.kind === 'NOT_STARTED' && r.code === 'BUSY'));
      assert.equal(f.bodies.length, 1); assert.equal(f.sent.length, 0);
      release(); await until(() => f.bodies.length === 2);
      const attempts = f.observations.filter(e => e.phase === 'BEFORE_CONSIDER');
      assert.equal(attempts.length, 2); assert.notEqual(attempts[0]!.requestId, attempts[1]!.requestId);
      assert.deepEqual(attempts[1]!.opportunity?.triggers, [first.trigger]);
      assert(f.bodies[1]!.includes('Parked original.'));
      f.finish('SILENT'); await f.driver.idle(); await tick(); assert.equal(f.bodies.length, 2);
    } finally { release(); }
  });
}

for (const condition of ['no hearing', 'driver closed', 'two parked hearings'] as const) {
  test(`the original permit release schedules one hearing opportunity only when eligible: ${condition}`, async t => {
    let release!: () => void;
    const f = collision(t, { holdFirst: new Promise<void>(done => { release = done; }), timeoutMs: 350 });
    try {
      assert.equal(f.visual().salient, 'visual'); await until(() => f.bodies.length === 1);
      await until(() => f.results.some(r => r.kind === 'UNKNOWN' && r.code === 'TIMEOUT'));
      const first = condition === 'no hearing' ? null : f.heard('First parked.');
      await f.driver.idle();
      const second = condition === 'two parked hearings' ? f.heard('Second parked.') : null;
      await f.driver.idle(); assert(f.host.snapshot().actualPending); assert.equal(f.bodies.length, 1);
      if (condition === 'driver closed') await f.driver.close();
      release();
      if (condition === 'two parked hearings') {
        await until(() => f.bodies.length === 2);
        const admitted = f.observations.filter(o => o.phase === 'BEFORE_CONSIDER');
        assert.equal(admitted.length, 2);
        assert.deepEqual(admitted[1]!.opportunity?.triggers, [first!.trigger, second!.trigger]);
        assert(f.bodies[1]!.includes('First parked.') && f.bodies[1]!.includes('Second parked.'));
        f.finish('SILENT');
      }
      await until(() => !f.host.snapshot().actualPending);
      await f.driver.idle(); await tick();
      assert.equal(f.bodies.length, condition === 'two parked hearings' ? 2 : 1);
    } finally { release(); }
  });
}

for (const seenCup of [false, true]) {
  test(`visual input alone permits quiet or a short spoken observation (cup visible: ${seenCup})`, async t => {
    const f = fixture(t, { scene: true });
    const receive = (record: Record<string, unknown>, seq: number) =>
      f.owner.receive({ body_id: BODY, session: SESSION, seq, ...record }).outcome;
    assert.equal(receive({ iface: 'edge-perception/0.4', kind: 'sensory_status', sense: 'camera',
      state: 'open', frame_ready: true, action: null, nonce: null, why: null, t: 100, clock: CLOCK }, 2), 'ADMITTED');
    assert.equal(receive({ iface: 'visual-scene/1', kind: 'scene_snapshot', status: 'observed', why: null, t: 100, clock: CLOCK,
      frame: { source: 'synthetic', sourceEpoch: 'scene', sampleSeq: 1, t: 100, clock: CLOCK, width: 640, height: 480 },
      lightReference: null, features: { sourceVersion: 'edge-visual-features/1', sourceEpoch: 'scene', sampleSeq: 1,
        values: [.8,0,0,0,0,0,0,0,0,0,0,0], known: [true,false,false,false,false,false,false,false,false,false,false,false] },
      objects: { binding: sceneDetector, truncated: false,
        items: seenCup ? [{ trackId: null, classIndex: 0, score: .9, box: {x:.1,y:.1,width:.2,height:.2} }] : [] } }, 3), 'ADMITTED');

    const choice = f.call();
    await until(() => f.bodies.length === 1);
    const { messages } = JSON.parse(f.bodies[0]!) as { messages: { role: string; content: string }[] };
    assert.match(messages[0]!.content, /short fragment can stand alone/);
    assert.match(messages[0]!.content, /quiet pause can pass in SILENT/);
    assert.match(messages[0]!.content, /prefer 2–6 characters/);
    const scene = messages.some(m => m.role === 'user' && m.content.includes('"category_estimate":"cup"'));
    assert.equal(scene, seenCup);

    // The controlled model receives the real scene. It may speak without a prior heard event.
    const option = scene ? 'SPEAK' : 'SILENT';
    const phrase = '左边，杯子。';
    const scores = DECISION_OPTIONS.map(o => o === option ? 4 : -4);
    f.delta(prefix(head(scene ? { SPEAK: { mode: 'SAY', say: phrase } } : {}, scores)) + ',"tails":[]}');
    f.end();
    const result = await choice;
    assert.equal(result.kind === 'SELECTED' && result.option, option);
    assert.deepEqual(f.sent.map(command => command.kind === 'say' ? command.text : command.kind),
      scene ? [phrase] : []);
    if (!scene) {
      const stream = result.observation?.diagnostic?.timing?.firstClause;
      assert(stream && stream.firstSseContentAtMs !== null && stream.responseEofAtMs !== null);
      assert.equal(stream.selectedSpokenClauseAtMs, null);
      assert.equal(stream.firstSayHandover, null);
    }
  });
}

test('one actual HTTP stream dispatches complete first clause and receipt-bound tail before EOF',async t=>{
  const f=fixture(t),p=f.call();await until(()=>f.bodies.length===1);f.delta(prefix());await until(()=>f.sent.length===1);
  assert.equal(f.host.snapshot().actualPending,true);const headCommand=f.sent[0]!;assert.equal(headCommand.kind,'say');
  const cut=readNativePerceptualCommit(f.owner.port,'one'),reads=f.reads;
  f.delta(',"tails":['+candidate());await tick();assert.equal(f.sent.length,1);
  assert.equal(f.played(headCommand).outcome,'ADMITTED');await until(()=>f.sent.length===2);
  assert.equal(f.host.snapshot().actualPending,true);assert.deepEqual(readNativePerceptualCommit(f.owner.port,'one'),cut);
  const last=f.sent[1]!;assert.equal(last.kind,'say');assert.equal(last.text,' Tail clause.');
  f.delta(']}');f.end();const result=await p;assert.equal(result.kind==='SELECTED'&&result.option,'SPEAK');
  assert.equal(result.kind==='SELECTED'&&result.perception?.commands.length,2);assert.equal(f.reads,reads);assert.equal(f.bodies.length,1);
  const wire=JSON.parse(f.bodies[0]!);assert.equal(wire.stream,true);assert.equal(wire.max_tokens,256);
  assert.equal(wire.messages[0].content,firstClauseProtocol());
  assert.deepEqual(wire.response_format,JSON.parse(JSON.stringify(firstClauseResponseFormat())));
  assert(f.counted.includes(JSON.stringify(wire.messages)));await until(()=>!f.host.snapshot().actualPending);
  const duplicate=await f.call();assert.equal(duplicate.kind,'NOT_STARTED');assert.equal(f.bodies.length,1);
});

test('streamed speech timing follows a split head, the original selected say and the natural stream end', async t => {
  const f = fixture(t), beforeCall = processClock(), p = f.call('split-speech');
  await until(() => f.bodies.length === 1);
  f.delta('');
  await tick();
  const beforeContent = processClock();
  f.delta('{"stream_version":1,');
  await tick();
  assert.equal(f.sent.length, 0);
  const beforeHead = processClock();
  const phrase = '不是李小龙，是张三丰。温度是零下十二点五摄氏度。';
  f.delta('"head":' + head({ SPEAK: { mode: 'SAY', say: phrase } }));
  await until(() => f.sent.length === 1);
  const first = f.sent[0]!;
  assert.equal(first.kind, 'say');
  assert.equal(first.text, phrase);
  const afterHandover = processClock();
  f.delta(',"tails":[' + candidate());
  f.played(first);
  await until(() => f.sent.length === 2);
  const beforeEnd = processClock();
  f.delta(']}');
  f.end();
  const result = await p;
  assert.equal(result.kind, 'SELECTED');
  const diag = result.observation?.diagnostic;
  assert.equal(diag?.opportunity?.request, 'split-speech');
  const stream = diag?.timing?.firstClause;
  assert(stream);
  const { rawCallAtMs, postInvokedAtMs, firstSseContentAtMs, selectedSpokenClauseAtMs,
    firstSayHandover, sseDoneAtMs, responseEofAtMs } = stream;
  assert(rawCallAtMs !== null && postInvokedAtMs !== null && firstSseContentAtMs !== null
    && selectedSpokenClauseAtMs !== null && firstSayHandover !== null && sseDoneAtMs !== null && responseEofAtMs !== null);
  assert(beforeCall <= rawCallAtMs && rawCallAtMs <= postInvokedAtMs && postInvokedAtMs <= beforeContent);
  assert(beforeContent <= firstSseContentAtMs && firstSseContentAtMs <= beforeHead);
  assert(beforeHead <= selectedSpokenClauseAtMs && selectedSpokenClauseAtMs <= firstSayHandover.atMs);
  assert(firstSayHandover.atMs <= afterHandover && afterHandover <= beforeEnd);
  assert(beforeEnd <= sseDoneAtMs && sseDoneAtMs <= responseEofAtMs && responseEofAtMs <= diag.timing!.returnedAtMs);
  assert.equal(firstSayHandover.actionId, first.action);
  const measurement = projectCp1Timing(undefined, result).root;
  assert.deepEqual(measurement?.firstClauseFromRawCallMs, {
    post: postInvokedAtMs - rawCallAtMs, firstSseContent: firstSseContentAtMs - rawCallAtMs,
    selectedSpokenClause: selectedSpokenClauseAtMs - rawCallAtMs, firstSayHandover: firstSayHandover.atMs - rawCallAtMs,
    sseDone: sseDoneAtMs - rawCallAtMs, responseEof: responseEofAtMs - rawCallAtMs,
  });
  assert(!JSON.stringify(measurement).includes(phrase));
  assert(!JSON.stringify(measurement).includes('Tail clause.'));
});

for (const option of ['SPEAK', 'SILENT'] as const) {
  test(`a fresh ${option} choice excludes a previous send with the same request id`, async t => {
    const f = fixture(t), requestId = 'reused-action', snapshot = f.owner.port.capture();
    const original = f.owner.port.commit({ requestId, snapshot, firstClause: true, selectedOption: 'SPEAK',
      action: { kind: 'output', option: 'SPEAK', utterance: { mode: 'SAY', say: 'Earlier.' } }, validateBeforeSend: () => true });
    assert.equal(original.commands[0]?.state, 'HANDED_OVER');
    const earlier = readNativePerceptualCommit(f.owner.port, requestId, snapshot);
    assert(earlier?.firstSayHandover);
    const p = f.call(requestId);
    await until(() => f.bodies.length === 1);
    const scores = DECISION_OPTIONS.map(o => o === option ? 4 : -4);
    f.delta(prefix(head(option === 'SPEAK' ? { SPEAK: { mode: 'SAY', say: 'Later.' } } : {}, scores)) + ',"tails":[]}');
    f.end();
    const result = await p;
    assert.equal(result.kind === 'SELECTED' && result.option, option);
    assert.equal(f.sent.length, 1);
    const diag = result.observation?.diagnostic, stream = diag?.timing?.firstClause;
    assert(stream && stream.rawCallAtMs !== null && stream.firstSseContentAtMs !== null);
    assert.equal(stream.selectedSpokenClauseAtMs !== null, option === 'SPEAK');
    assert.equal(stream.firstSayHandover, null);
    assert.equal(diag?.opportunity?.cycle, null);
    assert.deepEqual(readNativePerceptualCommit(f.owner.port, requestId), earlier);
  });
}

test('character-framed first clause and long tail still use the same request and actual first playback',async t=>{
  const f=fixture(t),p=f.call(),first='First.',rest=' '+'x'.repeat(799);await until(()=>f.bodies.length===1);
  for(const char of prefix(head({SPEAK:{mode:'SAY',say:first}})))f.delta(char);
  await until(()=>f.sent.length===1);const command=f.sent[0]!;assert.equal(command.kind,'say');assert.equal(command.text,first);
  const cut=readNativePerceptualCommit(f.owner.port,'one'),reads=f.reads;
  for(const char of ',"tails":['+candidate(rest))f.delta(char);
  await tick();assert.equal(f.sent.length,1);assert.equal(f.host.snapshot().actualPending,true);
  assert.equal(f.played(command).outcome,'ADMITTED');await until(()=>f.sent.length===2);
  const last=f.sent[1]!;assert.equal(last.kind,'say');assert.equal(last.text,rest);assert.equal(Buffer.byteLength(command.text+last.text),806);
  assert.equal(f.host.snapshot().actualPending,true);assert.deepEqual(readNativePerceptualCommit(f.owner.port,'one'),cut);
  f.delta(']}');f.end();const result=await p;assert.equal(result.kind==='SELECTED'&&result.option,'SPEAK');
  assert.equal(f.bodies.length,1);assert.equal(f.reads,reads);assert.equal(JSON.parse(f.bodies[0]!).max_tokens,256);
  await until(()=>!f.host.snapshot().actualPending);
});

test('partial head never chooses and original affect bias still outweighs a slightly higher model score',async t=>{
  const f=fixture(t,{biased:true}),p=f.call();await until(()=>f.bodies.length===1);
  const raw=head(undefined,[-4,-4,.1,-4,-4,0,-4]),text=prefix(raw);
  f.delta(text.slice(0,-1));await tick();assert.equal(f.sent.length,0);assert.equal(readNativePerceptualCommit(f.owner.port,'one'),null);
  f.delta(text.at(-1)!+',"tails":[]}');f.end();const result=await p;
  assert.equal(result.kind==='SELECTED'&&result.option,'REST');assert.equal(f.sent.length,0);assert.equal(f.bodies.length,1);
});

test('voice-unavailable mask and unselected candidate tails never bypass the original selected branch',async t=>{
  const f=fixture(t,{voice:false}),p=f.call();await until(()=>f.bodies.length===1);
  f.delta(prefix() + ',"tails":['+candidate()+']}');f.end();const result=await p;
  assert.notEqual(result.kind==='SELECTED'&&result.option,'SPEAK');assert.equal(f.sent.length,0);
});

test('BOTH remains whole and does not dispatch while the original HTTP response is pending',async t=>{
  const f=fixture(t),p=f.call();await until(()=>f.bodies.length===1);
  f.delta(prefix(head({SPEAK:{mode:'BOTH',say:'Whole spoken.',write:'Whole written.'}})));await tick();assert.equal(f.sent.length,0);
  f.delta(',"tails":[]}');await tick();assert.equal(f.sent.length,0);f.end();const result=await p;
  assert.equal(result.kind,'SELECTED');assert.deepEqual(f.sent.map(x=>x.kind),['say','write']);
  const timing = result.observation?.diagnostic?.timing?.firstClause;
  assert(timing && timing.selectedSpokenClauseAtMs !== null && timing.responseEofAtMs !== null && timing.firstSayHandover);
  assert(timing.selectedSpokenClauseAtMs <= timing.responseEofAtMs && timing.responseEofAtMs <= timing.firstSayHandover.atMs);
  assert.equal(timing.firstSayHandover.actionId, f.sent[0]!.action);
});

test('late malformed frame preserves a committed prefix and its actual report',async t=>{
  const f=fixture(t),p=f.call();await until(()=>f.bodies.length===1);f.delta(prefix());await until(()=>f.sent.length===1);
  const command=f.sent[0]!;assert.equal(command.kind,'say');f.played(command);
  f.delta(',"tails":[],"head":'+head()+'}');const result=await p;
  assert.equal(result.kind,'UNKNOWN');assert.equal(f.sent.length,1);assert(readNativePerceptualCommit(f.owner.port,'one'));
  assert(f.owner.port.capture().text.includes('First clause.'));await until(()=>!f.host.snapshot().actualPending);
  const stream = result.observation?.diagnostic?.timing?.firstClause;
  assert(stream && stream.firstSseContentAtMs !== null && stream.selectedSpokenClauseAtMs !== null);
  assert.equal(stream.firstSayHandover?.actionId, command.action);
  assert.equal(stream.sseDoneAtMs, null);
  assert.equal(stream.responseEofAtMs, null);
});

test('known parser failure blocks pending tail while original HTTP cancellation remains physically pending',async t=>{
  let release!:()=>void;const cleanup=new Promise<void>(r=>{release=r;});const f=fixture(t,{cancel:()=>cleanup});
  const p=f.call();await until(()=>f.bodies.length===1);f.delta(prefix());await until(()=>f.sent.length===1);
  f.delta(',"tails":['+candidate());await tick();f.bytes('data: {bad}\n\n');await until(()=>f.raw.snapshot()?.cancelState==='PENDING');
  const command=f.sent[0]!;assert.equal(command.kind,'say');f.played(command);await tick();assert.equal(f.sent.length,1);
  assert.equal(f.host.snapshot().actualPending,true);release();assert.equal((await p).kind,'UNKNOWN');
  await until(()=>!f.host.snapshot().actualPending);assert.equal(f.sent.length,1);
});

test('a valid tail already committed before a later bad frame remains committed',async t=>{
  const f=fixture(t),p=f.call();await until(()=>f.bodies.length===1);f.delta(prefix());await until(()=>f.sent.length===1);
  const command=f.sent[0]!;assert.equal(command.kind,'say');f.played(command);
  f.delta(',"tails":['+candidate());await until(()=>f.sent.length===2);
  f.delta(','+candidate(' Changed.')+']}');assert.equal((await p).kind,'UNKNOWN');assert.equal(f.sent.length,2);
});

test('interrupted first playback and pause stop tail without claiming completed speech',async t=>{
  for(const action of ['interrupt','pause'] as const)await t.test(action,async st=>{
    const f=fixture(st),p=f.call();await until(()=>f.bodies.length===1);f.delta(prefix());await until(()=>f.sent.length===1);
    f.delta(',"tails":['+candidate()+']}');const c=f.sent[0]!;assert.equal(c.kind,'say');
    if(action==='interrupt'){f.played(c,false);f.end();}else f.host.pause();
    await p;await until(()=>!f.host.snapshot().actualPending);assert.equal(f.sent.length,1);
  });
});

test('the original absolute cycle deadline also bounds a complete tail waiting for playback',async t=>{
  const f=fixture(t),deadline=f.mono.read()+5000,p=f.call();await until(()=>f.bodies.length===1);
  f.delta(prefix());await until(()=>f.sent.length===1);
  const command=f.sent[0]!;assert.equal(command.kind,'say');const cut=readNativePerceptualCommit(f.owner.port,'one');assert(cut);
  f.delta(',"tails":['+candidate()+']}');f.end();
  await until(()=>f.raw.snapshot()?.settled===true&&!f.host.snapshot().actualPending);
  assert.equal(f.raw.snapshot()?.outcome,'ACCEPTED');assert.equal(f.host.snapshot().logicalPending,true);assert.equal(f.sent.length,1);
  // Keep the fixture's original 5 s bound; expire its original clock after HTTP completion, before playback completes.
  f.mono.advanceTo(deadline);assert.equal(f.played(command).outcome,'ADMITTED');const result=await p;
  assert.equal(result.kind,'UNKNOWN');assert.equal(f.sent.length,1);assert.deepEqual(readNativePerceptualCommit(f.owner.port,'one'),cut);
  await until(()=>!f.host.snapshot().actualPending);
});

test('first-clause byte allowance includes its exact schema and SSE request overhead',t=>{
  const f=fixture(t),bound=bindCognitiveCycleHttpBudget(f.config,{...http,maxRequestBytes:131072});
  assert.equal(captureCognitiveCycleConfig(bound).decisionWire,'first-clause-v1');
  const messages=[{role:'user' as const,content:'Synthetic byte allowance.'}],messageBytes=Buffer.byteLength(JSON.stringify(messages));
  const stream=serializeRawTextRequest({model:http.model,maxTokens:http.maxTokens,messages,stream:'first-clause-v1',responseFormat:firstClauseResponseFormat()});
  assert.equal(bound.context.maxMessageBytes,131072-(Buffer.byteLength(stream)-messageBytes));
  const compact=bindCognitiveCycleHttpBudget({...f.config,decisionWire:'compact-v6'},{...http,maxRequestBytes:131072});
  const legacy=serializeRawTextRequest({model:http.model,maxTokens:http.maxTokens,messages,responseFormat:compactDecisionResponseFormat(false)});
  assert.equal(compact.context.maxMessageBytes,131072-(Buffer.byteLength(legacy)-messageBytes));
});
