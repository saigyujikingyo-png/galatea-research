import test from 'node:test';
import { processClock } from '../src/passive-time.ts';
import type { BranchTreeState } from '../research/response-preparation/state-conditioned-allocation.ts';
import assert from 'node:assert/strict';
import { mkdtempSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import type { TestContext } from 'node:test';
import { createAuditoryPreparation, captureAuditoryPreparationConfig } from '../src/auditory-preparation.ts';
import type { AuditoryPreparationConfig } from '../src/auditory-preparation.ts';
import { createPerceptualCycle, readNativePerceptualClockBounds } from '../src/perceptual-cycle.ts';
import { createManualLiveChoiceClock } from '../src/passive-time.ts';
import { firstClauseProtocol, firstClauseResponseFormat } from '../src/cognitive-first-clause.ts';
import { EDGE_IFACE } from '../src/edge-percept-contract.ts';
import type { HeardRecord } from '../src/edge-percept-contract.ts';
import type { RawTextMessage, RawTextPreparationTarget } from '../src/raw-text-http.ts';
import { composeCycleContext } from '../src/cognitive-cycle-context.ts';

const BODY = 'synthetic-auditory-body', SESSION = 'synthetic-auditory-session';
function config(): AuditoryPreparationConfig {
  return { endpoint: 'http://127.0.0.1:1/v1/chat/completions', model: 'synthetic-m',
    targetKey: 'synthetic-bound-model-template-grammar', vocabularySize: 256,
    maxTokens: 512, requestRecipe: { kind: 'nemotron-3.5-vllm-text-v1', thinking: 'off', temperature: 1, topP: .95 },
    visual: false, maxDraftTokens: 16, budgetMs: 16, computePrice: 0,
    branches: [
      { intent: 'greeting', anticipatedInput: 'hello friend', estimatedSavedMs: 100, estimatedPreparationMs: 1 },
      { intent: 'question', anticipatedInput: 'what is this', estimatedSavedMs: 100, estimatedPreparationMs: 1 },
    ],
    examples: [
      { intent: 'greeting', text: 'hello friend' }, { intent: 'greeting', text: 'hello hello friend' },
      { intent: 'question', text: 'what is this question' }, { intent: 'question', text: 'question what' },
    ] };
}
function provisional(patch: Record<string, unknown> = {}) {
  return { iface: 'auditory-provisional/1', kind: 'provisional', body_id: BODY, session: SESSION,
    job_id: 1, speech_on: 99, t_audio_end: 100, t_observed: 100, clock: 'edge-mono',
    source: 'sensevoice', text: 'hello', lang: 'en', addressed: 'unknown', ttl_ms: 8000, ...patch };
}
function heard(patch: Partial<HeardRecord> = {}): HeardRecord {
  return { iface: EDGE_IFACE, kind: 'observed', sense: 'mic', body_id: BODY, session: SESSION, seq: 2,
    artifact: { asr: 'synthetic' }, label_ns: 'synthetic', calib: { asr: 'synthetic' },
    t_start: 99, t_end: 100, clock: 'edge-mono', clock_unc: 0, valid_until: null, stage: 'final', segment: 0,
    content: 'hello friend', confidence: .9, alternatives: [], lang: 'en', affect_other: null,
    events: [], track_id: null, speaker_hyp: null, addressed: { value: 'to_her', confidence: .9 },
    retain: 'text', self_output: false, raw_ref: null, ...patch };
}
function response(tokens: readonly number[] = [11, 12, 13, 14, 15, 16, 17, 18]) {
  return new Response('data: ' + JSON.stringify({ choices: [{ index: 0, delta: { content: 'private candidate' },
    token_ids: tokens, finish_reason: 'length' }] }) +
    '\n\ndata: [DONE]\n\n', { headers: { 'content-type': 'text/event-stream' } });
}
const settle = async () => { await new Promise<void>(resolve => setImmediate(resolve)); await new Promise<void>(resolve => setImmediate(resolve)); };
function fixture(t: TestContext, customClock = false, handle?: (signal: AbortSignal | null) => Promise<Response>,
  settings: { patch?: Partial<AuditoryPreparationConfig>; readState?: () => BranchTreeState | null } = {}) {
  const directory = mkdtempSync(join(tmpdir(), 'auditory-preparation-'));
  t.diagnostic('RETAINED_SYNTHETIC_ROOT: ' + directory);
  const manual = createManualLiveChoiceClock(1000);
  const perception = createPerceptualCycle({ instanceDirectory: directory, journalId: 'synthetic-auditory-journal',
    body: { body_id: BODY, label: 'synthetic' }, ...(customClock ? { monotonic: manual.read } : {}),
    send: () => 'not_sent' });
  const connect = (session = SESSION) => {
    const probe = perception.probe();
    const r = { iface: EDGE_IFACE, kind: 'link_echo', body_id: BODY, session, seq: session === SESSION ? 1 : 3,
      nonce: probe.nonce, clocks: { 'edge-mono': 100 } };
    assert.equal(perception.receive(r).outcome, 'ADMITTED');
  };
  connect();
  const requests: Record<string, unknown>[] = [], signals: (AbortSignal | null)[] = [];
  t.mock.method(globalThis, 'fetch', async (_url: unknown, init?: RequestInit) => {
    requests.push(JSON.parse(String(init?.body))); signals.push(init?.signal ?? null);
    return handle ? handle(init?.signal ?? null) : response();
  });
  let busy = false;
  const cfg = { ...config(), ...settings.patch }, owner = createAuditoryPreparation(cfg,
    { port: perception.port, busy: () => busy, ...(settings.readState === undefined ? {} : { readState: settings.readState }) });
  t.after(() => { owner.close(); perception.close(); });
  function admit(record = heard()) {
    const result = perception.receive(record); owner.afterReceive(result, record); return result;
  }
  function input(requestId = 'foreground-1', patch: Partial<RawTextPreparationTarget> = {}) {
    const snapshot = perception.port.capture();
    return { target: { requestId, model: cfg.model, maxTokens: cfg.maxTokens,
      requestRecipe: cfg.requestRecipe, responseFormat: firstClauseResponseFormat(false), stream: 'first-clause-v1' as const,
      messages: [{ role: 'system' as const, content: firstClauseProtocol(false) },
        { role: 'user' as const, content: snapshot.text }], ...patch },
      perceptionDigest: snapshot.digest, perceptionText: snapshot.text, selfContext: null };
  }
  return { perception, owner, requests, signals, connect, admit, input, setBusy: (value: boolean) => { busy = value; } };
}


const unknownState=():BranchTreeState=>({sleepPressure:null,activityFatigue:null,sleeping:null,asOfMs:null});
const fresh=(patch:Partial<BranchTreeState>={}):BranchTreeState=>({
  sleepPressure:0,activityFatigue:0,sleeping:false,asOfMs:processClock(),...patch});
const on={branchTree:{mode:'state' as const,totalDraftTokens:16}};
const one=async()=>response([11]);

test('new configuration captures exact forecast segments and rejects a different full hypothesis',()=>{
  const c=config(), captured=captureAuditoryPreparationConfig({...c,...on,
    branches:c.branches.map(b=>({...b,segments:[b.anticipatedInput]}))})!;
  assert(Object.isFrozen(captured.branchTree));assert(Object.isFrozen(captured.branches[0]!.segments));
  assert.throws(()=>captureAuditoryPreparationConfig({...c,branchTree:{mode:'state',totalDraftTokens:33}}));
  assert.throws(()=>captureAuditoryPreparationConfig({...c,branches:c.branches.map(b=>({...b,segments:['different']}))}));
});
test('off path never samples state and preserves original two maximum-length requests',async t=>{
  let reads=0;
  const f=fixture(t,false,one,{readState:()=>{reads++;throw new Error('off must not read');}});
  f.owner.advisory(provisional());await settle();
  assert.equal(reads,0);assert.equal(f.requests.length,2);assert.equal(f.owner.allocation(),null);
  assert(f.requests.every(r=>r.max_tokens===16));
});
test('native manager consumes one fresh engineering-state snapshot and actual allocated token limits',async t=>{
  let reads=0;
  const f=fixture(t,false,one,{patch:on,readState:()=>{reads++;return fresh({activityFatigue:1,sleepPressure:1});}});
  f.owner.advisory(provisional({text:'unknownword'}));await settle();
  const p=f.owner.allocation()!;assert(p);assert.equal(reads,1);assert.equal(p.allocations.length,1);
  assert.equal(p.draftTokens,16);assert.equal(f.requests.length,1);assert.equal(f.requests[0]!.max_tokens,16);
  assert(p.stateFields.includes('activityFatigue'));assert(!p.stateFields.includes('arousal'));
  f.owner.advisory(provisional({job_id:2}));assert.equal(reads,1);
});
test('unknown, stale, future, invalid and failed state reads all use the same uncertainty allocation',async t=>{
  const providers:Array<()=>BranchTreeState|null>=[
    ()=>null,unknownState,()=>fresh({asOfMs:processClock()-9000}),
    ()=>fresh({asOfMs:processClock()+10000}),()=>fresh({activityFatigue:NaN}),
    ()=>{throw new Error('source unavailable');},
  ];
  let expected:unknown;
  for(const readState of providers){
    const f=fixture(t,false,one,{patch:on,readState});
    f.owner.advisory(provisional({text:'unknownword'}));await settle();
    const p=f.owner.allocation()!;assert(p);assert.deepEqual(p.stateFields,[]);
    const signature=p.allocations.map(a=>[a.intent,a.hypothesisPrefix,a.maxDraftTokens]);
    if(expected===undefined)expected=signature;else assert.deepEqual(signature,expected);
    assert.equal(f.requests.reduce((sum,r)=>sum+Number(r.max_tokens),0),16);
    f.owner.close();f.perception.close();
  }
});
test('multi-segment uncertain hypotheses really shorten the proposer input without changing the final input',async t=>{
  const c=config();
  const branches=c.branches.map(b=>({...b,segments:b.intent==='greeting'?['hello',' friend']:['what',' is',' this']}));
  const f=fixture(t,false,one,{patch:{...on,branches},readState:unknownState});
  f.owner.advisory(provisional({text:'unknownword'}));await settle();
  assert.equal(f.requests.length,2);
  for(const r of f.requests){
    const h=JSON.parse((r.messages as Array<{content:string}>)[1]!.content).provisional_hypothesis;
    assert(['hello','what'].includes(h.possible_continuation));
  }
  f.admit();f.owner.interrupt('foreground-1');
  const input=f.input(),original=JSON.stringify(input.target);
  assert(f.owner.select(input));assert.equal(JSON.stringify(input.target),original);
});
test('mutable state cannot change a plan after its first asynchronous model request',async t=>{
  const sample={...fresh()};let reads=0;
  const f=fixture(t,false,one,{patch:on,readState:()=>{reads++;return sample;}});
  f.owner.advisory(provisional({text:'unknownword'}));
  sample.activityFatigue=1;sample.sleepPressure=1;
  await settle();assert.equal(reads,1);assert.equal(f.requests.length,2);
  assert.equal(f.owner.allocation()!.draftTokens,16);
});
test('sleep and foreground busy issue no model request',async t=>{
  const f=fixture(t,false,one,{patch:on,readState:()=>fresh({sleeping:true})});
  f.owner.advisory(provisional());await settle();assert.equal(f.requests.length,0);
  const b=fixture(t,false,one,{patch:on,readState:()=>{throw new Error('busy must not read');}});
  b.setBusy(true);b.owner.advisory(provisional());await settle();assert.equal(b.requests.length,0);
});
test('wrong one-branch forecast produces no hint for a corrected final; ordinary final remains available',async t=>{
  const f=fixture(t,false,one,{patch:on,readState:()=>fresh({activityFatigue:1})});
  f.owner.advisory(provisional({text:'hello friend'}));await settle();assert.equal(f.requests.length,1);
  assert.equal(JSON.parse((f.requests[0]!.messages as Array<{content:string}>)[1]!.content).provisional_hypothesis.intent,'greeting');
  assert.equal(f.admit(heard({content:'what is this question'})).outcome,'ADMITTED');
  f.owner.interrupt('foreground-1');const input=f.input(),before=JSON.stringify(input.target);
  assert.equal(f.owner.select(input),null);assert.equal(JSON.stringify(input.target),before);
  assert.equal(f.requests.length,1);
});
test('rejected final clears policy and proposal without leaving a late consumable hint',async t=>{
  const f=fixture(t,false,one,{patch:on,readState:()=>fresh()});
  f.owner.advisory(provisional({text:'unknownword'}));await settle();
  f.owner.advisory({iface:'auditory-provisional/1',kind:'boundary',body_id:BODY,session:SESSION,
    job_id:1,speech_on:99,t_observed:100,clock:'edge-mono',reason:'finalized',final_addressed:'other'});
  assert.equal(f.owner.allocation(),null);
  f.admit();f.owner.interrupt('foreground-1');assert.equal(f.owner.select(f.input()),null);
});
test('server exceeding a selected token allocation cannot install that proposal',async t=>{
  const f=fixture(t,false,async()=>response(Array.from({length:16},(_,i)=>i)),{patch:on,readState:unknownState});
  f.owner.advisory(provisional({text:'unknownword'}));await settle();
  assert.equal(f.requests.length,2);assert.equal(f.requests.reduce((s,r)=>s+Number(r.max_tokens),0),16);
  f.admit();f.owner.interrupt('foreground-1');assert.equal(f.owner.select(f.input()),null);
});

test('state callback close or original-link replacement cannot start or retain a new episode',async t=>{
  for(const action of ['close','rebind'] as const){
    let mutate=()=>{};
    const f=fixture(t,false,one,{patch:on,readState:()=>{mutate();return fresh();}});
    mutate=action==='close'?()=>f.owner.close():()=>f.connect('replacement-session');
    f.owner.advisory(provisional());await settle();
    assert.equal(f.requests.length,0);assert.equal(f.owner.allocation(),null);
    f.owner.close();f.perception.close();
  }
});
test('a newer speech advisory inside the state callback is not overwritten by the old allocation',async t=>{
  let reads=0,replace=()=>{};
  const f=fixture(t,false,one,{patch:on,readState:()=>{
    reads++;if(reads===1)replace();return fresh({activityFatigue:1});
  }});
  replace=()=>f.owner.advisory(provisional({speech_on:99.5,job_id:2,text:'what is this question'}));
  f.owner.advisory(provisional({text:'hello friend'}));await settle();
  assert.equal(reads,2);assert.equal(f.requests.length,1);
  const h=JSON.parse((f.requests[0]!.messages as Array<{content:string}>)[1]!.content).provisional_hypothesis;
  assert.equal(h.intent,'question');
});

const listening = { expectedFinalMs: 1500, foregroundReserveMs: 20, maxCorrectionFraction: .4 } as const;
test('an ASR correction changes the next native draft and the original final request remains intact', async t => {
  let release!: () => void, requests = 0;
  const first = new Promise<void>(resolve => { release = resolve; });
  const cfg = config();
  const f = fixture(t, false, async () => { if (++requests === 1) await first; return response([17]); }, { patch: {
    listeningAhead: listening, branches: [...cfg.branches, { intent: 'farewell', anticipatedInput: 'goodbye now',
      estimatedPreparationMs: 1, estimatedSavedMs: 100 }],
    examples: [...cfg.examples, { intent: 'farewell', text: 'goodbye now farewell' }, { intent: 'farewell', text: 'bye goodbye' }],
  } });
  f.owner.advisory(provisional({ text: 'hello friend' }));
  assert.equal(f.requests.length, 1);
  f.owner.advisory(provisional({ job_id: 2, text: 'goodbye now farewell' }));
  f.owner.advisory(provisional({ job_id: 1, text: 'what is this' }));
  release(); await settle();
  assert.equal(f.requests.length, 2);
  const view = JSON.parse((f.requests[1]!.messages as Array<{content:string}>)[1]!.content);
  assert.equal(view.now.hearing.heard_so_far, 'goodbye now farewell');
  assert.equal(view.provisional_hypothesis.intent, 'farewell');
  assert.equal(f.admit(heard({ content: 'goodbye now farewell' })).outcome, 'ADMITTED');
  f.owner.interrupt('foreground-1');
  const final = f.input(), original = JSON.stringify(final.target);
  assert.deepEqual(f.owner.select(final)?.tokens, [17]);
  assert.equal(JSON.stringify(final.target), original);
  assert.equal(f.requests.length, 2);
});

test('a reserved foreground window suppresses draft requests and still admits the final hearing', async t => {
  const f = fixture(t, false, one, { patch: { listeningAhead: { ...listening, foregroundReserveMs: 1500 } } });
  f.owner.advisory(provisional()); await settle();
  assert.equal(f.requests.length, 0);
  assert.equal(f.admit().outcome, 'ADMITTED');
  f.owner.interrupt('foreground-1'); assert.equal(f.owner.select(f.input()), null);
});

test('a corrected native hypothesis cancels its predecessor, waits for settlement and consumes just two slots', async t => {
  let release!: () => void, calls = 0;
  const gate = new Promise<void>(resolve => { release = resolve; });
  const f = fixture(t, false, async () => { if (++calls === 1) await gate; return response([19]); }, { patch: {
    listeningAhead: { ...listening, switchDrainMs: 5, labelledCues: Array.from({length: 32}, (_, n) =>
      ({ stage: n % 2 ? 'first' : 'revision', cue: n % 4 < 2 ? 'question' : 'greeting',
        finalIntent: n % 4 < 2 ? 'question' : 'greeting' })) },
  } });
  f.owner.advisory(provisional({text:'hello friend'})); assert.equal(f.requests.length,1);
  f.owner.advisory(provisional({job_id:2, text:'what is this question'}));
  assert.equal(f.signals[0]!.aborted, true); assert.equal(f.requests.length,1);
  f.owner.advisory(provisional({job_id:2, text:'hello friend'}));
  release(); await settle();
  assert.equal(f.requests.length,2);
  const next = JSON.parse((f.requests[1]!.messages as Array<{content:string}>)[1]!.content);
  assert.equal(next.provisional_hypothesis.intent,'question');
  assert.equal(f.admit(heard({content:'what is this question'})).outcome,'ADMITTED');
  f.owner.interrupt('foreground-1'); assert.deepEqual(f.owner.select(f.input())?.tokens,[19]);
});

test('the final never waits for a cancelled model that is still settling', async t => {
  let release!:()=>void;
  const gate = new Promise<void>(resolve=>{release=resolve;});
  const f=fixture(t,false,async()=>{await gate;return response([9]);},{patch:{listeningAhead:{...listening,switchDrainMs:5}}});
  f.owner.advisory(provisional({text:'hello friend'}));
  f.owner.advisory(provisional({job_id:2,text:'what is this question'}));
  assert.equal(f.signals[0]!.aborted,true);
  assert.equal(f.admit(heard({content:'what is this question'})).outcome,'ADMITTED');
  f.owner.interrupt('foreground-1');
  assert.equal(f.owner.select(f.input()),null);
  release(); await settle(); assert.equal(f.requests.length,1);
});
