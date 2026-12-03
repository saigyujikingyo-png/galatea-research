import assert from 'node:assert/strict';
import { mkdirSync, mkdtempSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import test from 'node:test';
import type { TestContext } from 'node:test';
import { generateKeySet } from '../src/anchored-codec.ts';
import { createChatHttpService } from '../src/chat-http-service.ts';
import { createLinuxMemoryAdmission } from '../src/linux-memory-admission.ts';
import { LocalSqliteAuthority } from '../src/local-sqlite-authority.ts';
import { AnchoredVault } from '../src/anchored-vault.ts';
import { createAnchoredLiveChoiceWorker, createAnchoredPublishedMemoryLiveDeliveryHost } from '../src/anchored-published-memory-live-choice-host.ts';
import { DECISION_OPTIONS } from '../src/cognitive-decision-codec.ts';
import { MODEL_ONLY_DECISION_POLICY } from '../src/cognitive-decision-policy.ts';
import { EDGE_IFACE } from '../src/edge-percept-contract.ts';
import type { EffectorCommand } from '../src/edge-percept-contract.ts';
import { createManualLiveChoiceClock } from '../src/passive-time.ts';
import { createPerceptualCycle } from '../src/perceptual-cycle.ts';
import { createRawTextHttpPortWithDiagnostics } from '../src/raw-text-http.ts';
import { createSubjectSelfModelCore } from '../src/subject-self-model-core.ts';
import { deferred, emptySlots, MAX_CALLS, WHO } from './fixtures/anchored-live-choice-durable-child.ts';
import { waitForNativeBudgetFixture } from './fixtures/native-budget-view-independent.ts';

type Target = 'ready' | 'taken' | 'unknown' | 'malformed' | 'reserve';
type Fault = { target: Target; afterWrite?: boolean; pauseFirst?: boolean; atNativePrepare?: boolean };
const requestId = 'synthetic-first-clause';
const say = 'Synthetic first clause.';
const delta = (content: string) => 'data: ' + JSON.stringify({ choices: [
  { index: 0, delta: { content }, finish_reason: null },
] }) + '\n\n';

function fixture(t: TestContext, fault: Fault) {
  const root = mkdtempSync(join(tmpdir(), 'first-clause-durable-'));
  const sent: EffectorCommand[] = [], writes: string[] = [];
  let posts = 0, cancelStarted = false, injected = false, writingTarget = false;
  const release = deferred<void>();
  mkdirSync(join(root, 'perception'), { mode: 0o700 });
  const edge = createManualLiveChoiceClock(100), mono = createManualLiveChoiceClock(1000), wall = createManualLiveChoiceClock(100000);
  const perception = createPerceptualCycle({ instanceDirectory: join(root, 'perception'), journalId: 'first-clause-fault',
    body: { body_id: 'synthetic-body', label: 'Synthetic' }, clock: edge.read, monotonic: edge.read,
    send(command) { sent.push(command); return 'handed_over'; } });
  const authority = LocalSqliteAuthority.create({ directory: join(root, 'authority'), authorityId: 'synthetic-authority', custodyDomain: 'synthetic-custody' });
  const clock = { wall: wall.read, monotonic: mono.read };
  const vault = AnchoredVault.create({ directory: join(root, 'vault'), vaultId: 'synthetic-vault', identity: 'synthetic',
    storageDomain: 'synthetic-storage', authority, keys: generateKeySet() }, MAX_CALLS, { clock, fault(point) {
      if (writingTarget && point === 'prepared') { injected = true; throw new Error('synthetic failure after native prepare'); }
    } });
  const scope = vault.store.ensureScope(WHO), run = vault.store.beginRun(vault.store.scope(scope.id));
  const memory = createLinuxMemoryAdmission({ minimumAvailableBytes: 1024, maxSampleAgeMs: 1000 },
    { platform: 'linux', clock: mono.read, readMeminfo: () => 'MemTotal: 8388608 kB\nMemAvailable: 4194304 kB\n' });
  const service = createChatHttpService({ publicOrigin: 'https://first.synthetic.invalid', sender: { id: 'sender', displayName: 'Synthetic' },
    channel: { id: 'channel', displayName: 'Synthetic' }, clock });
  assert.equal(perception.receive({ iface: EDGE_IFACE, kind: 'link_echo', body_id: 'synthetic-body', session: 'synthetic-session',
    seq: 1, nonce: perception.probe().nonce, clocks: { edge: 100 } }).outcome, 'ADMITTED');
  const head = { version: 6, z: DECISION_OPTIONS.map(option => option === 'SPEAK' ? 4 : -4), payloads: { SPEAK: { mode: 'SAY', say } } };
  const raw = createRawTextHttpPortWithDiagnostics({ endpoint: 'http://127.0.0.1:1/v1/chat/completions',
    protocol: 'openai-chat-completions', model: 'synthetic-first', maxTokens: 256 }, { fetch: async () => {
      posts++;
      return new Response(new ReadableStream<Uint8Array>({
        start(controller) {
          controller.enqueue(Buffer.from(delta('{"stream_version":1,"head":' + JSON.stringify(head))));
          if (fault.target === 'malformed') controller.enqueue(Buffer.from('data: invalid synthetic JSON\n\n'));
        },
        cancel() { cancelStarted = true; return release.promise; },
      }), { headers: { 'content-type': 'text/event-stream' } });
    } });
  const terminal = AnchoredVault.prototype.terminal;
  t.mock.method(AnchoredVault.prototype, 'terminal', function(this: AnchoredVault, ...args: Parameters<typeof terminal>) {
    const [id, state] = args;
    assert.equal(id, requestId);
    writes.push(state);
    if (state !== fault.target || injected) return terminal.apply(this, args);
    if (fault.atNativePrepare) {
      writingTarget = true;
      try { return terminal.apply(this, args); } finally { writingTarget = false; }
    }
    injected = true;
    if (fault.afterWrite) terminal.apply(this, args);
    if (fault.pauseFirst) host.pause();
    throw new Error('synthetic durable write failure');
  });
  if (fault.target === 'reserve') t.mock.method(AnchoredVault.prototype, 'reserve', () => {
    injected = true; throw new Error('synthetic reserve rejection');
  });
  const worker = createAnchoredLiveChoiceWorker({ vault, raw: raw.port, memory,
    limits: { total: MAX_CALLS, hourly: MAX_CALLS, daily: MAX_CALLS }, clock: mono.read });
  const self = createSubjectSelfModelCore({ identity: { coreId: 'synthetic-self', scopeIdentity: WHO, primaryLanguage: 'en', facts: [] } });
  const host = createAnchoredPublishedMemoryLiveDeliveryHost({ worker, run, identity: WHO, service, clock: mono.read,
    route: { lease: 'synthetic-route', senderId: 'sender', channelId: 'channel', decide: true, takeInput: true, express: true },
    contextGrant: { purpose: 'PUBLISHED_MEMORY_FOR_EXPLICIT_LIVE_CHOICE', refs: [], read: true, choiceUse: true, disclosure: 'BOUND_ROUTE' }, timeoutMs: 5000,
    cognitiveCycle: { context: { strategy: 'structured', maxInputTokens: 8192, maxMessageBytes: 32768,
      tokenizerId: 'synthetic-counter', countMessages: messages => messages.length },
      self: () => self.context({ kind: 'identity' }), perception: perception.port, decisionWire: 'first-clause-v1',
      decision: { parameters: { ...MODEL_ONLY_DECISION_POLICY, selection: 'top' }, seed: 1,
        read: () => ({ initiative: false, modulation: { explorationTemperature: .5, proactiveThreshold: .5, restBias: .5,
          verbosity: .5, riskAversion: .5 } }) } } });
  t.after(() => { host.close(); service.owner.close(); perception.close(); memory.close(); vault.close(); authority.close(); });
  return { vault, host, sent, writes, release, get posts() { return posts; }, get cancelStarted() { return cancelStarted; },
    get injected() { return injected; }, call: () => host.considerCognitive({ requestId, selection: host.select(emptySlots()) }) };
}

for (const [name, fault, expected, commands, receipt, writes] of [
  ['ready throws before the durable write', { target: 'ready' }, 'DURABLE_WRITE_FAILED', 0, 'unknown', ['ready', 'unknown']],
  ['taken throws after its durable write', { target: 'taken', afterWrite: true }, 'DURABLE_WRITE_FAILED', 0, 'unknown', ['ready', 'taken', 'unknown']],
  ['terminal unknown throws before writing after a handed-over SAY', { target: 'unknown' }, 'DURABLE_WRITE_FAILED', 1, 'taken', ['ready', 'taken', 'unknown']],
  ['terminal unknown writes and then throws after a handed-over SAY', { target: 'unknown', afterWrite: true }, 'DURABLE_WRITE_FAILED', 1, 'unknown', ['ready', 'taken', 'unknown']],
  ['an earlier pause keeps its original reason', { target: 'unknown', pauseFirst: true }, 'PAUSED', 1, 'taken', ['ready', 'taken', 'unknown']],
  ['a malformed later frame keeps its raw failure', { target: 'malformed' }, 'RAW_FAILURE', 1, 'unknown', ['ready', 'taken', 'unknown']],
  ['a declined original reservation keeps its raw failure', { target: 'reserve' }, 'RAW_FAILURE', 0, 'unknown', ['unknown']],
] as const) {
  test('streamed first clause when ' + name, async t => {
    const f = fixture(t, fault);
    const pending = f.call();
    if (fault.target !== 'reserve') {
      try {
        await waitForNativeBudgetFixture(() => f.cancelStarted);
        assert.equal(f.host.snapshot().actualPending, true);
        assert.equal(f.sent.length, commands);
      } finally { f.release.resolve(); }
    }
    const result = await pending;
    assert.equal(result.kind, 'UNKNOWN');
    assert.equal(result.code, expected);
    await waitForNativeBudgetFixture(() => !f.host.snapshot().actualPending);
    assert.equal(f.injected, fault.target !== 'malformed');
    assert.deepEqual(f.writes, writes);
    assert.equal(f.vault.requestReceipt(requestId)?.state, receipt);
    assert.equal(f.host.snapshot().callsConsumed, Number(fault.target !== 'reserve'));
    if (f.host.snapshot().state === 'PAUSED') f.host.resume();
    assert.equal((await f.call()).kind, 'NOT_STARTED');
    assert.equal(f.posts, Number(fault.target !== 'reserve'));
    assert.deepEqual(f.sent.map(cmd => cmd.kind), Array<string>(commands).fill('say'));
    assert.deepEqual(f.writes, writes);
  });
}

test('a native prepared terminal write after SAY remains unresolved without repeating the handoff', async t => {
  const f = fixture(t, { target: 'unknown', atNativePrepare: true });
  const pending = f.call();
  try {
    await waitForNativeBudgetFixture(() => f.cancelStarted);
    assert.equal(f.host.snapshot().actualPending, true);
  } finally { f.release.resolve(); }
  const result = await pending;
  assert.equal(result.kind, 'UNKNOWN');
  assert.equal(result.code, 'DURABLE_WRITE_FAILED');
  assert(f.injected);
  assert.throws(() => f.vault.requestReceipt(requestId), { code: 'ANCHOR_UNAVAILABLE' });
  assert.throws(() => f.host.select(emptySlots()), { code: 'SELECTION_REFUSED' });
  assert.deepEqual(f.writes, ['ready', 'taken', 'unknown']);
  assert.deepEqual(f.sent.map(cmd => cmd.kind), ['say']);
  assert.equal(f.host.snapshot().callsConsumed, 1);
  assert.equal(f.posts, 1);
});
