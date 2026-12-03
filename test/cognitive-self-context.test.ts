import assert from 'node:assert/strict';
import { EventEmitter } from 'node:events';
import { mkdirSync, mkdtempSync, readFileSync, readdirSync } from 'node:fs';
import { syncBuiltinESMExports } from 'node:module';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import test from 'node:test';
import type { TestContext } from 'node:test';
import workerThreads from 'node:worker_threads';
import type { WorkerOptions } from 'node:worker_threads';
import { generateKeySet } from '../src/anchored-codec.ts';
import { AnchoredVault } from '../src/anchored-vault.ts';
import { createAnchoredLiveChoiceWorker, createAnchoredPublishedMemoryLiveDeliveryHost } from '../src/anchored-published-memory-live-choice-host.ts';
import { createChatHttpService } from '../src/chat-http-service.ts';
import { DECISION_OPTIONS } from '../src/cognitive-decision-codec.ts';
import type { DecisionOption } from '../src/cognitive-decision-codec.ts';
import { MODEL_ONLY_DECISION_POLICY } from '../src/cognitive-decision-policy.ts';
import type { DecisionV5 } from '../src/cognitive-effector-decision.ts';
import { captureCognitiveCycleConfig } from '../src/cognitive-cycle-runtime.ts';
import { createCp1LocalBindings } from '../src/cp1-local-bindings.ts';
import { EDGE_IFACE } from '../src/edge-percept-contract.ts';
import type { EffectorCommand, ReadCommand, SayCommand, WriteCommand } from '../src/edge-percept-contract.ts';
import { createLinuxMemoryAdmission } from '../src/linux-memory-admission.ts';
import { createManualLiveChoiceClock } from '../src/live-choice-host.ts';
import { LocalSqliteAuthority } from '../src/local-sqlite-authority.ts';
import { createPerceptualCycle, readNativePerceptualSelf } from '../src/perceptual-cycle.ts';
import { PerceptualJournal } from '../src/perceptual-journal.ts';
import { createSubjectSelfModelCore } from '../src/subject-self-model-core.ts';
import type { RawTextMessage } from '../src/raw-text-http.ts';
import type { CognitiveSelfSummary } from '../src/cognitive-self-projection.ts';
import { cp1BodyFixtureConfig } from './fixtures/cp1-body-config.ts';
import { publish } from './retrieval-fixtures.ts';
import { emptySlots, scriptedRaw, until, WHO } from './fixtures/text-instance-launcher-child.ts';

const modulation = { explorationTemperature: .5, proactiveThreshold: .5, restBias: .5, verbosity: .5, riskAversion: .5 };
const value = (option: DecisionOption, payloads: DecisionV5['payloads'] = {}): string => JSON.stringify({ version: 5,
  z: Object.fromEntries(DECISION_OPTIONS.map(o => [o, o === option ? 4 : -4])), payloads });
type View = { native: CognitiveSelfSummary['native']; intention: CognitiveSelfSummary['intention'];
  semantics: string; working: { asOfMs: number; expiresAtMs: number | null; selectedBy: string;
    slots: Record<string, { statement: { text: string; truncated: boolean }; ref: unknown; validTo: number | null } | null> } | null };
function projection(messages: readonly RawTextMessage[]): View | null {
  for (const message of messages) {
    assert.equal(typeof message.content, 'string');
    if (typeof message.content !== 'string') assert.fail('text fixture');
    for (const line of message.content.split('\n')) {
      if (line.startsWith('{"purpose":"native-self-context"')) return JSON.parse(line) as View;
    }
  }
  return null;
}
function fixture(t: TestContext, options: { enabled?: true; memory?: boolean; disclosure?: 'NONE' | 'BOUND_ROUTE'; promptLayout?: 'stable-prefix' | undefined } = {}) {
  const root = mkdtempSync(join(tmpdir(), 'cognitive-self-'));
  t.diagnostic('RETAINED_SYNTHETIC_ROOT: ' + root);
  t.mock.method(globalThis, 'fetch', () => { throw new Error('NO_NETWORK'); });
  const wall = createManualLiveChoiceClock(100_000), mono = createManualLiveChoiceClock(1000), edgeTime = createManualLiveChoiceClock(1000);
  const authority = LocalSqliteAuthority.create({ directory: join(root, 'authority'), authorityId: 'self-authority', custodyDomain: 'self-custody' });
  const vault = AnchoredVault.create({ directory: join(root, 'vault'), vaultId: 'self-vault', identity: 'self-instance',
    storageDomain: 'self-storage', authority, keys: generateKeySet() }, 16, { clock: { wall: wall.read, monotonic: mono.read } });
  const store = vault.store, scope = store.ensureScope(WHO), run = store.beginRun(store.scope(scope.id));
  const fact = options.memory ? publish(store, store.scope(scope.id), [store.acceptEvent(store.scope(scope.id), {
    source: 'synthetic-self', eventKey: 'published', evidence: { speakerId: WHO.subjectId, speakerRole: 'subject',
      mode: 'self_report', selectedText: 'synthetic basis', occurredAt: null } })], {
    kind: 'claim', basis: 'self_report', statement: 'PWS_SYNTHETIC_PRIVATE_BODY', validFrom: null, validTo: 105_000 }) : null;
  const refs = fact === null ? [] : [fact];
  const commands: EffectorCommand[] = [];
  mkdirSync(join(root, 'journal'));
  let send: ((command: EffectorCommand) => 'handed_over' | 'not_sent') | null = null;
  const edgeOptions = { instanceDirectory: join(root, 'journal'), journalId: 'self-journal',
    body: { body_id: 'self-body', label: 'synthetic body' }, clock: edgeTime.read, monotonic: edgeTime.read,
    send: (command: EffectorCommand) => { commands.push(command); return send === null ? 'handed_over' as const : send(command); } };
  const perception = createPerceptualCycle(edgeOptions);
  let seq = 0;
  const ref = () => ({ iface: EDGE_IFACE, body_id: 'self-body', session: 'self-session', seq: ++seq });
  assert.equal(perception.receive({ ...ref(), kind: 'link_echo', nonce: perception.probe().nonce,
    clocks: { 'edge-mono': 100 } }).outcome, 'ADMITTED');
  const memory = createLinuxMemoryAdmission({ minimumAvailableBytes: 1024, maxSampleAgeMs: 1000 },
    { platform: 'linux', clock: mono.read, readMeminfo: () => 'MemTotal: 8388608 kB\nMemAvailable: 4194304 kB\n' });
  const script = scriptedRaw(), counted: string[] = [];
  const worker = createAnchoredLiveChoiceWorker({ vault, raw: script.raw, memory,
    limits: { total: 16, hourly: 16, daily: 16 }, clock: mono.read });
  const service = createChatHttpService({ publicOrigin: 'https://self.synthetic.invalid',
    sender: { id: 'synthetic-sender', displayName: 'Synthetic' }, channel: { id: 'synthetic-channel', displayName: 'Synthetic' },
    clock: { wall: wall.read, monotonic: mono.read } });
  const self = createSubjectSelfModelCore({ identity: { coreId: 'synthetic-self', scopeIdentity: WHO, primaryLanguage: 'en', facts: [] } });
  const cognitiveCycle = { context: { strategy: 'structured' as const, maxInputTokens: 8192, maxMessageBytes: 32768,
    ...(options.promptLayout === undefined ? {} : { promptLayout: options.promptLayout }),
    tokenizerId: 'synthetic-complete-messages', countMessages: (messages: readonly RawTextMessage[]) => {
      counted.push(JSON.stringify(messages)); return Math.ceil(JSON.stringify(messages).length / 4); } },
    self: () => self.context({ kind: 'identity' }), perception: perception.port,
    ...(options.enabled === undefined ? {} : { selfContext: options.enabled }),
    decision: { parameters: { ...MODEL_ONLY_DECISION_POLICY, selection: 'top' as const }, seed: 11,
      read: () => ({ modulation, initiative: false }) } };
  const host = createAnchoredPublishedMemoryLiveDeliveryHost({ worker, run, identity: WHO, service,
    route: { lease: 'self-route', senderId: 'synthetic-sender', channelId: 'synthetic-channel', decide: true, takeInput: true, express: true },
    contextGrant: { purpose: 'PUBLISHED_MEMORY_FOR_EXPLICIT_LIVE_CHOICE', refs, read: true, choiceUse: true,
      disclosure: options.disclosure ?? 'BOUND_ROUTE' }, timeoutMs: 5000, clock: mono.read, cognitiveCycle });
  const selection = host.select({ ...emptySlots(), goal: fact, adoptedConclusion: fact, nextStep: fact });
  let requests = 0;
  async function ask(option: DecisionOption = 'SILENT', payloads: DecisionV5['payloads'] = {}) {
    const requestId = 'self-request-' + ++requests;
    script.answer(value(option, payloads));
    const result = await host.considerCognitive({ requestId, selection });
    await until(() => !host.snapshot().actualPending);
    return result;
  }
  const messages = () => JSON.parse(script.calls.at(-1)!.messages) as RawTextMessage[];
  const say = (command: SayCommand, wrong = false) => perception.receive({ ...ref(), kind: 'playback',
    action: command.action, nonce: wrong ? 'wrong-nonce' : command.nonce, played_units: [...command.text].length,
    total_units: [...command.text].length, complete: true, interrupted_by: null, t_start: 100, t_end: 101, clock: 'edge-mono' });
  const write = (command: WriteCommand) => perception.receive({ ...ref(), kind: 'write_receipt', action: command.action,
    nonce: command.nonce, state: 'sent', delivery: 'UNKNOWN', why: null, typing_s: 1, t: 101, clock: 'edge-mono' });
  t.after(() => { host.close(); perception.close(); service.owner.close(); memory.close(); vault.close(); authority.close(); });
  return { root, host, perception, edgeOptions, commands, script, counted, wall, mono, edgeTime, cognitiveCycle,
    ask, messages, say, write, ref, selection, fact, store, scope, setSend(fn: typeof send) { send = fn; } };
}

for (const promptLayout of [undefined, 'stable-prefix'] as const)
test('default stays absent; same cut is fully counted and redacted: ' + (promptLayout ?? 'original-layout'), async t => {
  const old = fixture(t, { promptLayout }), enabled = fixture(t, { enabled: true, promptLayout });
  assert.equal((await old.ask()).kind, 'SELECTED'); assert.equal((await enabled.ask()).kind, 'SELECTED');
  assert.equal(old.host.readSelfContext, undefined); assert.equal(projection(old.messages()), null);
  const view = projection(enabled.messages()); assert(view); assert.deepEqual(view.native.activities, []);
  assert.equal(view.intention, null); assert.equal(view.native.lastOutcome, null);
  const withoutSelf = enabled.messages().filter(m => typeof m.content !== 'string' || !m.content.includes('"purpose":"native-self-context"'));
  assert.deepEqual(withoutSelf, old.messages(), 'all original default prompt bytes retained');
  assert(enabled.counted.includes(enabled.script.calls.at(-1)!.messages), 'the complete sent envelope was counted, in addition to component diagnostics');
  const summary = enabled.host.readSelfContext!(); assert(summary); assert(Object.isFrozen(summary));
  assert.deepEqual(summary.native, view.native);
  enabled.host.pause(); assert.equal(enabled.host.readSelfContext!(), null);
});

test('real BOTH dispatch retains two activities; wrong/duplicate/late reports cannot fabricate completion', async t => {
  const f = fixture(t, { enabled: true }); await f.ask();
  assert.equal((await f.ask('SPEAK', { SPEAK: { mode: 'BOTH', say: 'Synthetic voice', write: 'Synthetic text' } })).kind, 'SELECTED');
  const say = f.commands.find((c): c is SayCommand => c.kind === 'say'), write = f.commands.find((c): c is WriteCommand => c.kind === 'write');
  assert(say && write); await f.ask();
  let view = projection(f.messages()); assert(view);
  assert.deepEqual(view.native.activities.map(a => a.kind).sort(), ['say', 'write']);
  assert.equal(view.native.lastOutcome, null);
  f.edgeTime.advanceTo(1001); assert.notEqual(f.say(say, true).outcome, 'ADMITTED');
  await f.ask(); view = projection(f.messages()); assert(view); assert.equal(view.native.lastOutcome, null);
  assert.equal(f.say(say).outcome, 'ADMITTED'); await f.ask(); view = projection(f.messages()); assert(view);
  assert.deepEqual(view.native.activities.map(a => a.kind), ['write']);
  assert.equal(view.native.lastOutcome?.state, 'reported_complete'); const oldTime = view.native.lastOutcome?.observedSeconds;
  assert.notEqual(f.say(say).outcome, 'ADMITTED'); await f.ask();
  assert.equal(projection(f.messages())!.native.lastOutcome?.observedSeconds, oldTime);
  assert.equal(f.write(write).outcome, 'ADMITTED'); await f.ask();
  view = projection(f.messages()); assert.equal(view?.native.lastOutcome?.state, 'sent'); assert.equal(view?.native.lastOutcome?.delivery, 'UNKNOWN');
});

test('send uncertainty stays unresolved, then the original late receipt settles; cold open never resends', async t => {
  const f = fixture(t, { enabled: true }); await f.ask(); f.setSend(() => { throw new Error('synthetic send unknown'); });
  await f.ask('SPEAK', { SPEAK: { mode: 'SAY', say: 'Uncertain synthetic' } }); f.setSend(null); await f.ask();
  assert.equal(projection(f.messages())!.native.activities[0]?.state, 'unknown');
  assert.equal(projection(f.messages())!.native.lastOutcome, null);
  const command = f.commands.find((c): c is SayCommand => c.kind === 'say'); assert(command);
  const oldSnapshot = f.perception.port.capture();
  f.edgeTime.advanceTo(1001); assert.equal(f.say(command).outcome, 'ADMITTED');
  assert.equal(readNativePerceptualSelf(f.perception.port, oldSnapshot)?.activities[0]?.state, 'unknown', 'same snapshot cannot become the newer receipt');
  await f.ask(); assert.equal(projection(f.messages())!.native.lastOutcome?.state, 'reported_complete');
  await f.ask('SPEAK', { SPEAK: { mode: 'SAY', say: 'Open at shutdown' } });
  f.perception.close(); const count = f.commands.length, reopened = createPerceptualCycle(f.edgeOptions);
  try { const native = readNativePerceptualSelf(reopened.port, reopened.port.capture()); assert(native);
    assert.equal(native.activities.at(-1)?.state, 'unknown'); assert.equal(f.commands.length, count); }
  finally { reopened.close(); }
});

test('zero playback native receipt is reported incomplete in the next counted Host request', async t => {
  const f = fixture(t, { enabled: true }); await f.ask();
  assert.equal((await f.ask('SPEAK', { SPEAK: { mode: 'SAY', say: 'Synthetic unplayed words' } })).kind, 'SELECTED');
  const command = f.commands.find((c): c is SayCommand => c.kind === 'say'); assert(command);
  f.edgeTime.advanceTo(1001);
  assert.equal(f.perception.receive({ ...f.ref(), kind: 'playback', action: command.action, nonce: command.nonce,
    played_units: 0, total_units: [...command.text].length, complete: false, interrupted_by: 'stopped',
    t_start: 100, t_end: 101, clock: 'edge-mono' }).outcome, 'ADMITTED');
  assert.equal((await f.ask()).kind, 'SELECTED');
  const native = projection(f.messages())!.native;
  assert.equal(native.lastOutcome?.kind, 'said'); assert.equal(native.lastOutcome?.state, 'reported_incomplete');
  assert.deepEqual(native.activities, []);
  assert(f.counted.includes(f.script.calls.at(-1)!.messages));
  assert.deepEqual(f.host.readSelfContext!()?.native, native);
});

test('zero read native receipt settles UNKNOWN as incomplete, without claiming partial reading', async t => {
  const f = fixture(t, { enabled: true }); await f.ask();
  assert.equal(f.perception.receive({ ...f.ref(), kind: 'text_arrival', device: 'chat', item: 'zero-read-item',
    sender_label: 'Reader', t_arrival: 100, clock: 'edge-mono', size: 'short' }).outcome, 'ADMITTED');
  const snapshot = f.perception.port.capture(); assert.equal(snapshot.readableItems.length, 1);
  f.setSend(() => { throw new Error('SYNTHETIC_READ_SEND_UNKNOWN'); });
  const dispatched = f.perception.port.commit({ requestId: 'zero-read-native', snapshot,
    action: { kind: 'read', item: snapshot.readableItems[0]! }, validateBeforeSend: () => true });
  f.setSend(null);
  const command = f.commands.find((c): c is ReadCommand => c.kind === 'read'); assert(command);
  assert.equal(dispatched.commands[0]?.state, 'UNKNOWN');
  await f.ask(); assert.equal(projection(f.messages())!.native.activities[0]?.state, 'unknown');
  assert.equal(projection(f.messages())!.native.lastOutcome, null);
  f.edgeTime.advanceTo(1001);
  assert.equal(f.perception.receive({ ...f.ref(), kind: 'read_result', action: command.action, nonce: command.nonce,
    device: command.device, item: command.item, sender_label: 'Reader', text: null, from: command.from,
    upto: command.from, total: 3, complete: false, read_s: 0, interrupted_by: 'stopped',
    t_start: 100, t_end: 101, clock: 'edge-mono' }).outcome, 'ADMITTED');
  assert.equal(await f.perception.port.waitRead(dispatched.readActionId!, new AbortController().signal), 'INTERRUPTED');
  assert.equal((await f.ask()).kind, 'SELECTED');
  const native = projection(f.messages())!.native;
  assert.equal(native.lastOutcome?.kind, 'read'); assert.equal(native.lastOutcome?.state, 'reported_incomplete');
  assert.deepEqual(native.activities, []);
  assert(f.counted.includes(f.script.calls.at(-1)!.messages));
  assert.deepEqual(f.host.readSelfContext!()?.native, native);
});

test('selected THINK appears once through its original input with tentative role, original expiry and private redaction', async t => {
  const f = fixture(t, { enabled: true }); await f.ask();
  assert.equal((await f.ask('THINK', { THINK: { note: 'SYNTHETIC_THINK_ONLY_ONCE' } })).kind, 'SELECTED');
  await f.ask(); const view = projection(f.messages()); assert(view?.intention);
  assert.equal(view.intention.use, 'BOUND_ROUTE_EXPRESSION');
  assert.equal(f.script.calls.at(-1)!.messages.split('SYNTHETIC_THINK_ONLY_ONCE').length - 1, 1);
  const summary = f.host.readSelfContext!(); assert(summary);
  assert(!JSON.stringify(summary).includes('SYNTHETIC_THINK_ONLY_ONCE'));
  const untilMs = view.intention.validUntilHostMs;
  await f.ask(); assert.equal(projection(f.messages())?.intention, null);
  f.mono.advanceTo(untilMs); assert.equal(summary.intention?.validUntilHostMs, untilMs, 'reads do not refresh the original deadline');
});

test('expired THINK is refused without resurrection; private THINK does not become public expression', async t => {
  const f = fixture(t, { enabled: true, memory: true, disclosure: 'NONE' }); await f.ask();
  assert.equal((await f.ask('THINK', { THINK: { note: 'PRIVATE_SYNTHETIC_NOTE' } })).kind, 'SELECTED');
  await f.ask('SPEAK', { SPEAK: { mode: 'SAY', say: 'Must not leave' } });
  const view = projection(f.messages()); assert(view?.intention); assert.equal(view.intention.use, 'PRIVATE');
  assert.equal(f.commands.length, 0);
  assert.equal(JSON.stringify(f.host.readSelfContext!()).includes('PRIVATE_SYNTHETIC_NOTE'), false);
  f.mono.advanceTo(view.intention.validUntilHostMs); assert.equal(f.host.readSelfContext!(), null);
  const expired = fixture(t, { enabled: true }); await expired.ask(); await expired.ask('THINK', { THINK: { note: 'EXPIRED_NOTE' } });
  expired.mono.advanceTo(61_001); const before = expired.script.calls.length;
  assert.notEqual((await expired.ask()).kind, 'SELECTED'); assert.equal(expired.script.calls.length, before);
});

test('host-selected PWS keeps its role/ref/window and is not adoption; revoked/expired views cannot be re-read', async t => {
  const f = fixture(t, { enabled: true, memory: true }); await f.ask();
  const view = projection(f.messages()); assert(view?.working); assert(f.fact);
  assert.equal(view.working.selectedBy, 'host'); assert.match(view.semantics, /not adopted by you/);
  assert.deepEqual(view.working.slots.goal?.ref, f.fact); assert.deepEqual(view.working.slots.adoptedConclusion?.ref, f.fact);
  assert.equal(view.working.slots.goal?.statement.text, 'PWS_SYNTHETIC_PRIVATE_BODY');
  assert.equal(view.working.slots.goal?.validTo, 105_000); assert.equal(view.working.expiresAtMs, 105_000);
  const summary = f.host.readSelfContext!(); assert(summary); assert(!JSON.stringify(summary).includes('PWS_SYNTHETIC_PRIVATE_BODY'));
  assert(!JSON.stringify(summary).includes(f.fact.id)); assert.deepEqual(summary.working?.roles, ['goal', 'adoptedConclusion', 'nextStep']);
  f.store.revoke(f.store.scope(f.scope.id), f.fact); assert.equal(f.host.readSelfContext!(), null);
  const count = f.script.calls.length; assert.notEqual((await f.ask()).kind, 'SELECTED'); assert.equal(f.script.calls.length, count);
  const expired = fixture(t, { enabled: true, memory: true }); await expired.ask(); expired.wall.advanceTo(105_000);
  assert.equal(expired.host.readSelfContext!(), null);
});

test('failed currentness and synchronous output reentry cannot publish a new completed fact', async t => {
  const f = fixture(t, { enabled: true }); await f.ask();
  f.setSend(command => {
    assert.equal(command.kind, 'say');
    const inCallback = readNativePerceptualSelf(f.perception.port, f.perception.port.capture());
    assert.equal(inCallback?.lastOutcome, null); f.host.pause(); return 'handed_over';
  });
  const result = await f.ask('SPEAK', { SPEAK: { mode: 'SAY', say: 'No asserted completion' } });
  assert.notEqual(result.kind, 'SELECTED'); assert.equal(f.host.readSelfContext!(), null);
  assert.equal(readNativePerceptualSelf(f.perception.port, f.perception.port.capture())?.lastOutcome, null);
});

test('closed setup rejects invalid selfContext without evaluating accessors', t => {
  const f = fixture(t); let reads = 0;
  const config = { ...f.cognitiveCycle };
  Object.defineProperty(config, 'selfContext', { enumerable: true, get() { reads++; return true; } });
  assert.throws(() => captureCognitiveCycleConfig(config)); assert.equal(reads, 0);
  // @ts-expect-error Deliberately invalid construction data must be rejected at runtime.
  assert.throws(() => captureCognitiveCycleConfig({ ...f.cognitiveCycle, selfContext: false }));
  const { perception: _perception, ...withoutPort } = f.cognitiveCycle;
  assert.throws(() => captureCognitiveCycleConfig({ ...withoutPort, selfContext: true }));
});

test('original journal transaction failure publishes no action or completion', async t => {
  const f = fixture(t, { enabled: true }); await f.ask();
  const transaction = t.mock.method(PerceptualJournal.prototype, 'transaction', () => { throw new Error('SYNTHETIC_COMMIT_FAILURE'); });
  const result = await f.ask('SPEAK', { SPEAK: { mode: 'SAY', say: 'Must not be dispatched' } });
  assert.notEqual(result.kind, 'SELECTED'); assert(transaction.mock.callCount() > 0);
  assert.equal(f.commands.length, 0); assert.equal(f.host.readSelfContext!(), null);
});

test('actual CP1 opt-in reaches original Host and count worker; default remains absent', async t => {
  const root = mkdtempSync(join(tmpdir(), 'self-cp1-')), runDirectory = join(root, 'run'); mkdirSync(runDirectory);
  const { body: _body, ...base } = cp1BodyFixtureConfig(root, runDirectory);
  const counted: string[] = [], sent: string[] = [];
  class Counter extends EventEmitter {
    control: Int32Array;
    constructor(options: WorkerOptions) { super(); this.control = new Int32Array(options.workerData.control); }
    ref() { return this; } unref() { return this; }
    postMessage(message: { kind: string; id?: number; encoded?: string }) {
      if (message.kind === 'close') { queueMicrotask(() => this.emit('exit', 0)); return; }
      assert.equal(message.kind, 'count'); assert.equal(typeof message.encoded, 'string'); counted.push(message.encoded!);
      Atomics.store(this.control, 1, 100); Atomics.store(this.control, 2, message.id!); Atomics.store(this.control, 0, 1); Atomics.notify(this.control, 0);
    }
  }
  const mock = t.mock.method(workerThreads, 'Worker', function (_filename: string | URL, options: WorkerOptions) { return new Counter(options); });
  syncBuiltinESMExports(); t.after(() => { mock.mock.restore(); syncBuiltinESMExports(); });
  const oldFetch = globalThis.fetch; t.after(() => { globalThis.fetch = oldFetch; });
  globalThis.fetch = async (_url, init) => {
    const rawBody = init?.body; assert.ok(typeof rawBody === 'string');
    const body = JSON.parse(rawBody); sent.push(JSON.stringify(body.messages));
    return new Response(JSON.stringify({ choices: [{ index: 0, finish_reason: 'stop', message: { role: 'assistant', content: value('SILENT') } }] }),
      { headers: { 'content-type': 'application/json' } });
  };
  const config = { ...base, selfContext: true as const, callBudget: 'unlimited' as const,
    vault: { ...base.vault, maxCalls: 32 }, limits: { total: null, hourly: null, daily: null },
    perception: { journalId: base.perception.journalId, body: base.perception.body } };
  const binding = createCp1LocalBindings(config, { send: () => 'not_sent' }); t.after(() => binding.close());
  const echo = binding.perception.probe();
  assert.equal(binding.perception.receive({ iface: EDGE_IFACE, kind: 'link_echo', body_id: 'synthetic-body', session: 'self-session', seq: 1,
    nonce: echo.nonce, clocks: { 'edge-mono': 100 } }).outcome, 'ADMITTED');
  const result = await binding.host.considerCognitive({ requestId: 'cp1-self', selection: binding.select() });
  assert.equal(result.kind, 'SELECTED', JSON.stringify(result)); assert.equal(sent.length, 1); assert(projection(JSON.parse(sent[0]!)));
  assert(counted.includes(sent[0]!)); assert(binding.host.readSelfContext!());
  const starts = readdirSync(runDirectory).filter(name => name.endsWith('.ndjson')).flatMap(name =>
    readFileSync(join(runDirectory, name), 'utf8').trim().split('\n').map(line => JSON.parse(line))).filter(row => row.phase === 'START');
  assert.equal(starts.length, 1); assert.equal(starts[0].selfContext, 'cognitive-self/1');
});
