import test from 'node:test';
import assert from 'node:assert/strict';
import { createServer } from 'node:http';
import type { AddressInfo } from 'node:net';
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
import type { FirstReplyPreparationMessage } from '../src/first-reply-preparation.ts';
import { readDirectedHearing } from '../src/sensory-ingress.ts';
import type { HeardRecord, SayCommand } from '../src/edge-percept-contract.ts';
import type { RawTextMessage, RawTextPreparationTarget } from '../src/raw-text-http.ts';
import { composeCycleContext } from '../src/cognitive-cycle-context.ts';

const nativeFetch = globalThis.fetch;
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
  reply?: { endpoint?: string; anticipatedInput?: string; mark?: 'one' | 'two' | 'none'; failSend?: boolean; onActualSay?(value: SayCommand): void; onMessage?(message: FirstReplyPreparationMessage): void }) {
  const directory = mkdtempSync(join(tmpdir(), 'auditory-preparation-'));
  t.diagnostic('RETAINED_SYNTHETIC_ROOT: ' + directory);
  const manual = createManualLiveChoiceClock(1000);
  let bind: ((requestId: string, command: SayCommand) => void) | undefined;
  const perception = createPerceptualCycle({ instanceDirectory: directory, journalId: 'synthetic-auditory-journal',
    body: { body_id: BODY, label: 'synthetic' }, ...(customClock ? { monotonic: manual.read } : {}),
    ...(reply?.onActualSay ? { bindFirstReply: (id: string, command: SayCommand) => { bind?.(id, command); } } : {}),
    send(command) {
      if (command.kind !== 'say' || !reply?.onActualSay) return 'not_sent';
      reply.onActualSay(command); return 'handed_over';
    } });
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
    return reply?.endpoint ? nativeFetch(reply.endpoint, init).catch(error => { t.diagnostic(String(error?.cause?.code ?? error)); throw error; }) : handle ? handle(init?.signal ?? null) : response();
  });
  let busy = false;
  const base = config();
  const cfg: AuditoryPreparationConfig = reply ? { ...base, firstReply: true, endpoint: reply.endpoint ?? base.endpoint,
    branches: base.branches.map((branch, i) => reply.mark !== 'none' && (i === 0 || reply.mark === 'two')
      ? { ...branch, ...(i === 0 && reply.anticipatedInput !== undefined ? { anticipatedInput: reply.anticipatedInput } : {}),
        firstReply: 'auditory-only' as const } : branch) } : base;
  const hints: FirstReplyPreparationMessage[] = [];
  const owner = createAuditoryPreparation(cfg, { port: perception.port, busy: () => busy,
    ...(reply ? { sendFirstReply(message: FirstReplyPreparationMessage) { hints.push(message); reply.onMessage?.(message); return reply.failSend ? 'not_sent' : 'handed_over'; } } : {}) });
  bind = owner.bindFirstReply;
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
  return { perception, owner, requests, signals, hints, connect, admit, input, setBusy: (value: boolean) => { busy = value; } };
}


function stableMessages(protocolMessages: readonly RawTextMessage[], pastText: string) {
  const result = composeCycleContext({
    identity: { english: 'Synthetic subject for auditory integration.', citations: [] }, currentInput: null,
    history: [{ id: 'old-turn', complete: false, citations: [], utterances: [{
      id: 'old-input', speaker: 'other', text: pastText, delivery: 'INPUT_TAKEN', speech: 'NOT_REQUESTED',
    }] }], think: null, memory: [], openItems: [], body: null,
  }, { strategy: 'structured', maxInputTokens: 100000, maxMessageBytes: 32768,
    tokenizerId: 'UNIT_COST_DOUBLE_NOT_MODEL_TOKENS', protocolMessages,
    promptLayout: 'stable-prefix', protocolPrefixLength: 1,
    countMessages: messages => Math.max(1, Math.ceil(Buffer.byteLength(JSON.stringify(messages), 'utf8') / 4)),
  });
  if (result.status !== 'available') assert.fail(result.reason);
  return result.messages;
}

test('config remains explicit off, own-data captured and frozen before callbacks', () => {
  assert.equal(captureAuditoryPreparationConfig(undefined), undefined);
  const source = config(), captured = captureAuditoryPreparationConfig(source)!;
  assert.ok(Object.isFrozen(captured)); assert.ok(Object.isFrozen(captured.branches));
  assert.ok(Object.isFrozen(captured.requestRecipe));
  let reads = 0;
  assert.throws(() => captureAuditoryPreparationConfig({ ...source, get endpoint() { reads++; return source.endpoint; } }));
  assert.equal(reads, 0);
  assert.throws(() => captureAuditoryPreparationConfig({ ...source, maxDraftTokens: 65 }));
  assert.throws(() => captureAuditoryPreparationConfig({ ...source, branches: [source.branches[0]!] }));
  assert.throws(() => captureAuditoryPreparationConfig({ ...source, endpoint: 'http://name:secret@localhost/' }));
});

test('native LinkEcho + provisional model preparation + admitted final transfers only at original request', async t => {
  const f = fixture(t);
  assert.equal(f.requests.length, 0);
  const original = readNativePerceptualClockBounds(f.perception.port, SESSION, 'edge-mono', 100)!;
  f.owner.advisory(provisional()); await settle();
  assert.equal(f.requests.length, 2);
  for (const request of f.requests) {
    assert.equal(request.temperature, 0); assert.equal(request.max_tokens, 16);
    assert.equal(request.return_token_ids, true);
    const body = JSON.stringify(request);
    assert.ok(body.includes('heard_so_far')); assert.ok(body.includes('unknown'));
    assert.equal(body.includes('selfContext'), false);
    assert.equal(request.vllm_xargs, undefined);
  }
  assert.equal(f.admit().salient, 'heard');
  assert.equal(f.owner.select(f.input()), null); // ordinary final alone is not a target binding
  f.owner.interrupt('foreground-1');
  assert.equal(f.owner.select(f.input('wrong-request')), null);
  const selected = f.owner.select(f.input());
  assert.ok(selected); assert.deepEqual(selected.tokens, [11, 12, 13, 14, 15, 16, 17, 18]);
  assert.ok(selected.expiresAtProcessMs <= original.lo * 1000 + 8000);
  assert.equal(f.owner.select(f.input()), null);
  assert.equal(f.requests.length, 2); // select never issues another target request
});

test('same speech duplicates and later pause jobs do not refill two attempts or renew the deadline', async t => {
  const f = fixture(t); f.owner.advisory(provisional()); await settle();
  f.owner.advisory(provisional()); f.owner.advisory(provisional({ job_id: 2 })); await settle();
  assert.equal(f.requests.length, 2);
  f.admit(); f.owner.interrupt('foreground-1'); const selected = f.owner.select(f.input()); assert.ok(selected);
  f.owner.advisory(provisional({ job_id: 3 })); await settle(); assert.equal(f.requests.length, 2);
});

test('resume and finalized stop work but keep a completed original hint for matching final heard', async t => {
  const f = fixture(t); f.owner.advisory(provisional()); await settle();
  const boundary = { iface: 'auditory-provisional/1', kind: 'boundary', body_id: BODY, session: SESSION,
    job_id: 1, speech_on: 99, t_observed: 100, clock: 'edge-mono', reason: 'resume' };
  f.owner.advisory(boundary);
  f.owner.advisory({ ...boundary, reason: 'finalized', final_addressed: 'to_her' });
  f.owner.interrupt('foreground-1'); assert.equal(f.owner.select(f.input()), null);
  f.admit(); f.owner.interrupt('foreground-1');
  assert.ok(f.owner.select(f.input()));
  assert.equal(f.requests.length, 2);
});

test('foreground cancels in-flight preparation and late completion cannot reenter the turn', async t => {
  let release!: (value: Response) => void;
  const f = fixture(t, false, () => new Promise<Response>(resolve => { release = resolve; }));
  f.owner.advisory(provisional()); assert.equal(f.requests.length, 1);
  f.admit(); f.owner.interrupt('foreground-1');
  assert.equal(f.signals[0]!.aborted, true); assert.equal(f.owner.select(f.input()), null);
  release(response()); await settle();
  assert.equal(f.owner.select(f.input()), null); assert.equal(f.requests.length, 1);
});

test('unknown addressee, self echo and refused final never promote a provisional hint', async t => {
  const patches: Partial<HeardRecord>[] = [
    { addressed: { value: 'unknown', confidence: .1 } },
    { self_output: true }, { retain: 'event_only', content: null },
    { clock: 'unbound-clock' },
  ];
  for (const patch of patches) {
    const f = fixture(t); f.owner.advisory(provisional()); await settle();
    f.admit(heard(patch)); f.owner.interrupt('foreground-1'); assert.equal(f.owner.select(f.input()), null);
    f.owner.close(); f.perception.close();
  }
});

test('changed target model, effort, grammar or stream drops a candidate without touching final messages', async t => {
  const cfg = config();
  for (const patch of [
    { model: 'other' }, { maxTokens: 511 },
    { requestRecipe: { ...cfg.requestRecipe, thinking: 'medium' as const } },
    { responseFormat: { ...firstClauseResponseFormat(), json_schema: { ...firstClauseResponseFormat().json_schema, name: 'other' } } },
    { stream: 'different' as never },
  ]) {
    const f = fixture(t); f.owner.advisory(provisional()); await settle(); f.admit(); f.owner.interrupt('foreground-1');
    const input = f.input('foreground-1', patch), before = JSON.stringify(input.target.messages);
    assert.equal(f.owner.select(input), null); assert.equal(JSON.stringify(input.target.messages), before);
    assert.equal(f.owner.select(f.input()), null); assert.equal(f.requests.length, 2);
    f.owner.close(); f.perception.close();
  }
});

test('earlier-only same text cannot prove the present final input and self context is not read', async t => {
  const f = fixture(t); f.owner.advisory(provisional()); await settle(); f.admit(); f.owner.interrupt('foreground-1');
  const input = f.input();
  Object.defineProperty(input, 'selfContext', { get() { throw new Error('must not read private self'); } });
  input.target.messages = [{ role: 'system', content: firstClauseProtocol() },
    { role: 'user', content: JSON.stringify({ now: {}, earlier: [{ heard: 'hello friend' }] }) }];
  assert.equal(f.owner.select(input), null); assert.equal(f.requests.length, 2);
});

test('expired source, unbound/non-process clock, busy foreground and unsupported advisory do not start a model', async t => {
  const f = fixture(t);
  f.owner.advisory(provisional({ speech_on: 89, t_audio_end: 90, t_observed: 90 }));
  f.owner.advisory(provisional({ session: 'unknown' }));
  f.setBusy(true); f.owner.advisory(provisional()); f.setBusy(false);
  f.owner.advisory(provisional({ ttl_ms: 16000 })); await settle(); assert.equal(f.requests.length, 0);
  const virtual = fixture(t, true);
  assert.equal(readNativePerceptualClockBounds(virtual.perception.port, SESSION, 'edge-mono', 100), null);
  virtual.owner.advisory(provisional()); await settle(); assert.equal(virtual.requests.length, 0);
});

test('closed boundary, session rotation and owner close clear original hints', async t => {
  for (const how of ['boundary', 'session', 'owner'] as const) {
    const f = fixture(t); f.owner.advisory(provisional()); await settle(); f.admit();
    if (how === 'boundary') f.owner.advisory({ iface: 'auditory-provisional/1', kind: 'boundary', body_id: BODY,
      session: SESSION, job_id: 1, speech_on: 99, t_observed: 100, clock: 'edge-mono', reason: 'closed' });
    else if (how === 'session') f.connect('new-session');
    else f.owner.close();
    f.owner.interrupt('foreground-1'); assert.equal(f.owner.select(f.input()), null);
    assert.equal(f.requests.length, 2); f.owner.close(); f.perception.close();
  }
});

test('an unrelated admitted observation does not clear the prepared final hint', async t => {
  const f = fixture(t); f.owner.advisory(provisional()); await settle();
  f.owner.afterReceive({ outcome: 'ADMITTED', code: null, salient: null },
    { iface: EDGE_IFACE, kind: 'link_echo', body_id: BODY, session: SESSION, seq: 99,
      nonce: f.perception.probe().nonce, clocks: { 'edge-mono': 100 } });
  f.admit(); f.owner.interrupt('foreground-1'); assert.ok(f.owner.select(f.input()));
});

test('a corrected final intention selects the alternate prepared branch without exposing the wrong guess', async t => {
  let calls = 0;
  const candidates = [[11, 12, 13, 14, 15, 16], [31, 32, 33, 34, 35, 36]];
  const f = fixture(t, false, async () => response(candidates[calls++]!));
  f.owner.advisory(provisional()); await settle();
  assert.equal(f.requests.length, 2);
  const questionIndex = f.requests.findIndex(r =>
    (r.messages as { role: string; content: string }[]).some(message =>
      message.role === 'user' && JSON.parse(message.content).provisional_hypothesis?.intent === 'question'));
  assert.notEqual(questionIndex, -1);
  assert.equal(f.admit(heard({ content: 'what is this question' })).salient, 'heard');
  f.owner.interrupt('foreground-1');
  const input = f.input(), before = JSON.stringify(input.target.messages);
  const selected = f.owner.select(input);
  assert.ok(selected); assert.deepEqual(selected.tokens, candidates[questionIndex]);
  assert.equal(JSON.stringify(input.target.messages), before);
  assert.equal(f.requests.length, 2);
});

test('the original expiry releases completed RAM proposals without waiting for another input event', async t => {
  t.mock.timers.enable({ apis: ['setTimeout'] });
  const f = fixture(t); f.owner.advisory(provisional()); await settle();
  assert.equal(f.requests.length, 2);
  t.mock.timers.tick(8001);
  f.admit(); f.owner.interrupt('foreground-1');
  assert.equal(f.owner.select(f.input()), null);
  assert.equal(f.requests.length, 2);
});

test('finalized other, unknown or missing classification clears even a later pause job in the same speech', async t => {
  for (const classification of [{ final_addressed: 'other' }, { final_addressed: 'unknown' }, {}]) {
    const f = fixture(t); f.owner.advisory(provisional()); await settle();
    f.owner.advisory({ iface: 'auditory-provisional/1', kind: 'boundary', body_id: BODY, session: SESSION,
      job_id: 2, speech_on: 99, t_observed: 100, clock: 'edge-mono', reason: 'finalized', ...classification });
    f.admit(); f.owner.interrupt('foreground-1');
    assert.equal(f.owner.select(f.input()), null); assert.equal(f.requests.length, 2);
    f.owner.close(); f.perception.close();
  }
});

test('the actual stable-prefix compiler keeps native perception selectable beyond inserted context', async t => {
  const f = fixture(t); f.owner.advisory(provisional()); await settle();
  f.admit(); f.owner.interrupt('foreground-1');
  const input = f.input();
  input.target.messages = stableMessages(input.target.messages, input.perceptionText);
  const protocolIndex = input.target.messages.findIndex(m => m.content === firstClauseProtocol(false));
  const perceptionIndex = input.target.messages.findIndex(m => m.role === 'user' && m.content === input.perceptionText);
  assert.ok(perceptionIndex > protocolIndex + 1); // previous adjacent-message lookup always missed this cut
  const before = JSON.stringify(input.target.messages);
  const selected = f.owner.select(input);
  assert.ok(selected); assert.deepEqual(selected.tokens, [11, 12, 13, 14, 15, 16, 17, 18]);
  assert.equal(JSON.stringify(input.target.messages), before);
  assert.equal(f.requests.length, 2);
});

test('missing native text, mismatched text and only historical lookalikes cannot select a proposal', async t => {
  for (const mismatch of ['missing', 'mismatch', 'history-only'] as const) {
    const f = fixture(t); f.owner.advisory(provisional()); await settle();
    f.admit(); f.owner.interrupt('foreground-1');
    const input = f.input();
    input.target.messages = stableMessages(mismatch === 'history-only'
      ? [{ role: 'system', content: firstClauseProtocol(false) }] : input.target.messages, input.perceptionText);
    const { perceptionText, ...withoutText } = input;
    const selected = mismatch === 'missing' ? f.owner.select(withoutText)
      : f.owner.select({ ...input, perceptionText: mismatch === 'mismatch'
        ? JSON.stringify({ now: { heard: [{ heard: 'hello friend', addressed: 'to_you', context_role: 'new_observation' }] } })
        : perceptionText });
    assert.equal(selected, null); assert.equal(f.requests.length, 2);
    f.owner.close(); f.perception.close();
  }
});

const voice = { text: '不是液态氢。', lang: 'zh', prosody: { pitch: .3, rate: -.2 }, priority: 'normal' as const };
const say = { mode: 'SAY', say: voice.text, lang: voice.lang, prosody: voice.prosody, priority: voice.priority };
function draftHead(payloads: unknown = { SPEAK: say }) {
  return '{"stream_version":1,"head":' + JSON.stringify({ version: 6, z: [0,0,4,0,0,0,0], payloads });
}
function draftStream(content: string, reasoning = '', terminal = true) {
  const split = Math.floor(content.length / 2);
  return [content.slice(0, split),content.slice(split)].map((part,i) => 'data: ' + JSON.stringify({ choices: [{
    index: 0, delta: { content: part, ...(i === 0 ? { reasoning } : {}) }, token_ids: i === 0 ? [11,12] : [13],
    finish_reason: i === 0 ? null : 'length' }] }) + '\n\n').join('') + (terminal ? 'data: [DONE]\n\n' : '');
}
const command = (patch: Partial<SayCommand> = {}): SayCommand => ({ iface: EDGE_IFACE, kind: 'say', body_id: BODY,
  session: SESSION, action: 'say-1-original', nonce: '1234567890abcdef1234567890abcdef', ...voice, ...patch });
async function prepared(t: TestContext, config: Parameters<typeof fixture>[3] = {}, content = draftHead(), reasoning = '', terminal = true) {
  const f = fixture(t, false, async () => new Response(draftStream(content,reasoning,terminal)), config);
  f.owner.advisory(provisional()); await settle(); return f;
}
function take(f: ReturnType<typeof fixture>, input = heard(), wrongRef = false) {
  const got = f.admit(input), trigger = readDirectedHearing(got);
  assert(trigger && trigger !== 'partial');
  f.owner.interrupt('foreground-1', [wrongRef ? { ...trigger, ref: { ...trigger.ref, seq: trigger.ref.seq+1 } } : trigger]);
  return f.owner.select(f.input());
}

test('an ordinary completed loopback draft prepares one exact first voice and binds only the original formal SAY', async t => {
  const posts: unknown[] = [];
  let release!: () => void;
  const gate = new Promise<void>(done => { release=done; });
  const server = createServer(async (req,res) => {
    const chunks: Buffer[] = [];for await (const chunk of req) chunks.push(Buffer.from(chunk));
    posts.push(JSON.parse(Buffer.concat(chunks).toString()));
    res.writeHead(200,{'content-type':'text/event-stream'});
    res.write(draftStream(draftHead()).replace('data: [DONE]\n\n',''));
    await gate;res.end('data: [DONE]\n\n');
  });
  await new Promise<void>(done=>server.listen(0,'127.0.0.1',done));
  t.after(async()=>{release(); server.closeAllConnections(); await new Promise<void>(done=>server.close(()=>done()));});
  const endpoint='http://127.0.0.1:'+String((server.address() as AddressInfo).port)+'/v1/chat/completions';
  const f=fixture(t,false,undefined,{endpoint}); f.owner.advisory(provisional());
  const until=async(check:()=>boolean)=>{const end=performance.now()+2500;while(!check()){assert(performance.now()<end);await new Promise(done=>setTimeout(done,5));}};
  await until(()=>posts.length===1);await settle();assert.equal(f.hints.length,0);
  release();await until(()=>f.hints.length===1 && posts.length===2);await settle();
  const prep=f.hints[0];assert(prep?.kind==='prepare_first_reply');
  assert.match(prep.proposal,/^[a-f0-9]{32}$/u);
  assert.deepEqual(prep,{iface:'first-reply-preparation/1',kind:'prepare_first_reply',body_id:BODY,session:SESSION,
    job_id:1,speech_on:99,t_observed:100,proposal:prep.proposal,...voice,
    expected_heard_sha256:'27b829a2c88b5139f844377f88222d08f9906e198e70ecc26feb3451153ba1c9'});
  assert(take(f));f.owner.bindFirstReply!('foreground-1',command({prosody:{rate:-.2,pitch:.3}}));
  f.owner.bindFirstReply!('foreground-1',command());f.owner.close();
  assert.deepEqual(f.hints.map(m=>m.kind),['prepare_first_reply','bind_first_reply']);
  const bound=f.hints[1];assert(bound?.kind==='bind_first_reply');assert.equal(bound.proposal,prep.proposal);
  assert.equal(bound.action,command().action);assert.equal(bound.nonce,command().nonce);assert.equal(posts.length,2);
});

for (const [name,text,reason,terminal,mark] of [
  ['reasoning only','',draftHead(),true,'one'],['incomplete head',draftHead().slice(0,-1),'',true,'one'],
  ['two possible voices',draftHead({SPEAK:say,ASK:{...say,purpose:'clarify_input'}}),'',true,'one'],
  ['missing DONE',draftHead(),'',false,'one'],['unmarked context',draftHead(),'',true,'none'],
  ['two unrestricted branches',draftHead(),'',true,'two'],
] as const) test('first reply abstains for '+name,async t=>{
  const f=await prepared(t,{mark},text,reason,terminal);assert.equal(f.requests.length,2);assert.deepEqual(f.hints,[]);
});

for(const mismatch of ['ref','final text','wrong request','text','lang','prosody','priority','replay','new advisory','link','close'] as const) {
  test('first reply discards '+mismatch+' and cannot bind an old proposal',async t=>{
    const f=await prepared(t);assert.equal(f.hints[0]?.kind,'prepare_first_reply');
    if(mismatch==='new advisory')f.owner.advisory(provisional({job_id:2,t_observed:100.001}));
    if(mismatch==='close')f.owner.close();
    if(mismatch==='link')f.connect('new-session');
    if(!['link','close'].includes(mismatch)){
      const h=heard(mismatch==='final text'?{content:'hello friend again'}:{});
      const chosen=take(f,h,mismatch==='ref');
      if(mismatch==='ref')assert.deepEqual(chosen?.tokens,[11,12,13]);
      if(mismatch==='replay')f.admit(h);
      const patch:Partial<SayCommand>=mismatch==='text'?{text:'不同。'}:mismatch==='lang'?{lang:'en'}:
        mismatch==='prosody'?{prosody:{rate:-.2}}:mismatch==='priority'?{priority:'urgent'}:{};
      f.owner.bindFirstReply!(mismatch==='wrong request'?'other-request':'foreground-1',command(patch));
    }
    f.owner.bindFirstReply!('foreground-1',command());
    assert.deepEqual(f.hints.map(m=>m.kind),['prepare_first_reply','drop_first_reply']);
  });
}

test('an already prepared reply expires at the original advisory clock and cannot recur', async t=>{
  const f=fixture(t,false, async()=>new Response(draftStream(draftHead())),{});
  const observation=provisional({speech_on:92.4,t_audio_end:92.45,t_observed:92.5});
  f.owner.advisory(observation);await settle();assert.equal(f.hints[0]?.kind,'prepare_first_reply');
  const end=performance.now()+2000;
  while(f.hints.length<2){assert(performance.now()<end);await new Promise(done=>setTimeout(done,10));}
  f.owner.advisory(observation);f.owner.bindFirstReply!('foreground-1',command());await settle();
  assert.deepEqual(f.hints.map(m=>m.kind),['prepare_first_reply','drop_first_reply']);
});

test('an edge preparation refusal or an absent foreground token selection cannot bind a first reply',async t=>{
  const f=await prepared(t,{failSend:true});assert(take(f));f.owner.bindFirstReply!('foreground-1',command());
  assert.deepEqual(f.hints.map(m=>m.kind),['prepare_first_reply','drop_first_reply']);
  const g=await prepared(t);const report=g.admit(), trigger=readDirectedHearing(report);assert(trigger && trigger!=='partial');
  g.owner.interrupt('foreground-1',[trigger]);g.owner.bindFirstReply!('foreground-1',command());assert.deepEqual(g.owner.select(g.input())?.tokens,[11,12,13]);
  assert.deepEqual(g.hints.map(m=>m.kind),['prepare_first_reply','drop_first_reply']);
});

test('a synchronous discard can start a new advisory without the old final overwriting it', async t => {
  let f: ReturnType<typeof fixture>, switched = false;
  f = fixture(t, false, async () => new Response(draftStream(draftHead())), {
    onMessage(message) {
      if (message.kind !== 'drop_first_reply' || switched) return;
      switched = true;
      f.owner.advisory(provisional({ job_id: 2, speech_on: 99.5 }));
    },
  });
  f.owner.advisory(provisional());
  await settle();
  assert.equal(f.hints[0]?.kind, 'prepare_first_reply');
  assert.equal(f.admit(heard({ content: 'different original words' })).outcome, 'ADMITTED');
  await settle();
  assert.equal(f.hints[2]?.kind, 'prepare_first_reply');
  assert(take(f, heard({ seq: 3, segment: 1, t_start: 99.5 })));
  f.owner.bindFirstReply!('foreground-1', command());
  assert.deepEqual(f.hints.map(message => message.kind),
    ['prepare_first_reply', 'drop_first_reply', 'prepare_first_reply', 'bind_first_reply']);
  assert.notEqual(f.hints[0]!.proposal, f.hints[2]!.proposal);
  assert.equal(f.hints[2]!.proposal, f.hints[3]!.proposal);
});

for (const profile of ['missing', 'mixed', 'wrong', 'repeat'] as const) {
  test('the original foreground token proposal survives an unowned first voice: ' + profile, async t => {
    for (const firstReply of [false, true]) {
      const f = fixture(t, false, async () => new Response(draftStream(draftHead())), firstReply ? {} : undefined);
      f.owner.advisory(provisional());
      await settle();
      const incoming = f.admit(), actual = readDirectedHearing(incoming);
      assert(actual && actual !== 'partial');
      const different = { ...actual, ref: { ...actual.ref, seq: actual.ref.seq + 1 } };
      const triggers = profile === 'missing' ? undefined : profile === 'mixed'
        ? [actual, { kind: 'visual' as const, ref: different.ref }] : profile === 'wrong' ? [different] : [actual];
      f.owner.interrupt('foreground-1', triggers);
      if (profile === 'repeat') {
        f.owner.interrupt('unrelated-2', [actual]);
        assert.equal(f.owner.select(f.input('unrelated-2')), null);
      }
      const result = f.owner.select(f.input());
      t.diagnostic(JSON.stringify({ profile, firstReply, tokens: result?.tokens ?? null, posts: f.requests.length }));
      assert.deepEqual(result?.tokens, [11, 12, 13]);
      f.owner.bindFirstReply?.('foreground-1', command());
      assert.deepEqual(f.hints.map(hint => hint.kind), firstReply ? ['prepare_first_reply', 'drop_first_reply'] : []);
      assert.equal(f.owner.select(f.input()), null);
      assert.equal(f.requests.length, 2);
    }
  });
}

test('speech hint withdrawal preserves ordinary failures for a late, duplicate, or unauthorised final', async t => {
  for (const reason of ['late', 'duplicate', 'other'] as const) {
    const f = await prepared(t);
    const record = reason === 'late' ? heard({ t_end: 99.1, valid_until: 99.2 }) : reason === 'other'
      ? heard({ addressed: { value: 'other', confidence: 1 }, retain: 'event_only', content: null, confidence: null }) : heard();
    const admitted = f.admit(record);
    if (reason === 'duplicate') assert.equal(f.admit(record).outcome, 'DUPLICATE');
    else assert.equal(admitted.salient, null);
    f.owner.interrupt('foreground-1', undefined);
    assert.equal(f.owner.select(f.input()), null);
    f.owner.bindFirstReply!('foreground-1', command());
    assert.deepEqual(f.hints.map(message => message.kind), ['prepare_first_reply', 'drop_first_reply']);
    assert.equal(f.requests.length, 2);
  }
});

const extensionPreview = 'hello 氢🧪';
const extensionPrediction = 'hello 氢🧪，温度 −253℃，祝 Zoe\u0301 安好。';
// Fixed SHA-256 calculated independently over the prediction's 54 UTF-8 bytes.
const extensionHash = '0cc7f906078f9b56ec785a3d0fb48929015faeea84fe9daf998db4b56434677d';

async function previewDraft(t: TestContext, preview: string, prediction: string) {
  const f = fixture(t, false, async () => new Response(draftStream(draftHead())), { anticipatedInput: prediction });
  f.owner.advisory(provisional({ text: preview }));
  await settle();
  assert.equal(f.requests.length, 2);
  const projected = f.requests.flatMap(request => (request.messages as { role: string; content: string }[])
    .filter(message => message.role === 'user').map(message => JSON.parse(message.content)));
  assert(projected.some(message => message.now.hearing.heard_so_far === preview
    && message.provisional_hypothesis.possible_continuation === prediction));
  return f;
}

test('identical heard preview preserves the existing prepare bytes and keys', async t => {
  const f = await previewDraft(t, 'hello friend', 'hello friend');
  const prepare = f.hints[0];
  assert(prepare?.kind === 'prepare_first_reply');
  const previousWire = { iface:'first-reply-preparation/1', kind:'prepare_first_reply', body_id:BODY, session:SESSION,
    job_id:1, speech_on:99, t_observed:100, proposal:prepare.proposal, text:voice.text, lang:'zh',
    prosody:{rate:-.2,pitch:.3}, priority:'normal' };
  assert.equal(JSON.stringify(prepare), JSON.stringify(previousWire));
  assert(take(f));
  f.owner.bindFirstReply!('foreground-1', command());
  assert.equal(f.hints[1]?.kind, 'bind_first_reply');
  assert(!Object.hasOwn(f.hints[1]!, 'expected_heard_sha256'));
});

for (const terminal of ['exact', 'other unicode spelling', 'wrong reference', 'changed voice'] as const) {
  test('a literal heard extension exposes only its UTF-8 hash with ' + terminal, async t => {
    const f = await previewDraft(t, extensionPreview, extensionPrediction);
    const prepare = f.hints[0];
    assert(prepare?.kind === 'prepare_first_reply');
    assert.equal(prepare.expected_heard_sha256, extensionHash);
    assert(!JSON.stringify(prepare).includes(extensionPrediction));
    const finalText = terminal === 'other unicode spelling' ? extensionPrediction.normalize('NFC') : extensionPrediction;
    assert.deepEqual(take(f, heard({content:finalText}), terminal === 'wrong reference')?.tokens, [11,12,13]);
    const original = command(terminal === 'changed voice' ? {priority:'urgent'} : {});
    f.owner.bindFirstReply!('foreground-1', original);
    const result = f.hints[1];
    assert(result && result.kind !== 'prepare_first_reply'); assert.equal(result.proposal, prepare.proposal);
    assert.equal(result.kind, terminal === 'exact' ? 'bind_first_reply' : 'drop_first_reply');
    assert(!Object.hasOwn(result, 'expected_heard_sha256'));
    if (result.kind === 'bind_first_reply') { assert.equal(result.action, original.action); assert.equal(result.nonce, original.nonce); }
    f.owner.bindFirstReply!('foreground-1', original);
    assert.equal(f.hints.length, 2);
  });
}

for (const [label,preview,prediction] of [
  ['shorter','hello friend already','hello friend'], ['case','Hello','hello friend'],
  ['spelling','helo','hello friend'], ['punctuation','hello!','hello friend'],
  ['spaces','hello  ','hello friend'], ['Unicode normalization','hello café','hello cafe\u0301 加水'],
  ['meaning','hello 水素','hello 氢原子'],
] as const) {
  test('a nonliteral heard extension suppresses voice and preserves the original tokens for ' + label, async t => {
    const f = await previewDraft(t, preview, prediction);
    assert.deepEqual(f.hints, []);
    assert.deepEqual(take(f, heard({content:prediction}))?.tokens, [11,12,13]);
    f.owner.bindFirstReply!('foreground-1', command());
    assert.equal(f.hints.length, 0);
  });
}

for (const option of ['SPEAK', 'ASK'] as const) {
  test('the original ' + option + ' first-clause effect binds its own action and nonce after an exact extension', async t => {
    const opened = '{"stream_version":1,"head":' + JSON.stringify({ version:6,
      z:option === 'ASK' ? [0,0,0,4,0,0,0] : [0,0,4,0,0,0,0],
      payloads:{[option]:option === 'ASK' ? {...say,purpose:'clarify_input'} : say} });
    const actual: SayCommand[] = [];
    const f = fixture(t, false, async () => new Response(draftStream(opened)), {
      anticipatedInput: extensionPrediction, onActualSay: command => actual.push(command),
    });
    f.owner.advisory(provisional({text: extensionPreview}));
    await settle();
    const prepared = f.hints[0]; assert(prepared?.kind === 'prepare_first_reply');
    assert.equal(prepared.expected_heard_sha256, extensionHash);
    assert(take(f, heard({content:extensionPrediction})));
    assert.equal(actual.length, 0);
    const result = f.perception.port.commit({ requestId:'foreground-1', snapshot:f.perception.port.capture(),
      firstClause:true, selectedOption:option, action:{kind:'output',option,utterance:{...say,mode:'SAY'}},
      validateBeforeSend:() => true });
    assert.equal(actual.length, 1); assert.equal(result.commands[0]?.state, 'HANDED_OVER');
    const sent = actual[0]!, bound = f.hints[1];
    assert(bound?.kind === 'bind_first_reply');
    assert.equal(bound.proposal, prepared.proposal); assert.equal(bound.action, sent.action); assert.equal(bound.nonce, sent.nonce);
    assert.equal(sent.text, voice.text); assert.equal(sent.lang, voice.lang);
    assert.deepEqual(sent.prosody, voice.prosody); assert.equal(sent.priority, voice.priority);
    assert(!Object.hasOwn(bound,'expected_heard_sha256'));
  });
}
