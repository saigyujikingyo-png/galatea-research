import assert from 'node:assert/strict';
import { randomUUID } from 'node:crypto';
import { mkdtempSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { test } from 'node:test';
import type { TestContext } from 'node:test';
import { AnchoredVault } from '../src/anchored-vault.ts';
import { generateKeySet } from '../src/anchored-codec.ts';
import { LocalSqliteAuthority } from '../src/local-sqlite-authority.ts';
import { MemoryStore } from '../src/store.ts';
import type { ChatHttpService } from '../src/chat-http-service.ts';
import type { LiveBinding, LiveInputVolatile, LiveOfferResult, LivePort, LiveReadCurrent } from '../src/chat-live-transport.ts';
import { InteractionResources, RequestBudget } from '../src/interaction.ts';
import { createLinuxMemoryAdmission } from '../src/linux-memory-admission.ts';
import { createPublishedMemoryLiveChoiceHost, PublishedMemoryLiveChoiceHostError } from '../src/published-memory-live-choice-host.ts';
import type { PublishedMemoryLiveChoiceConfig } from '../src/published-memory-live-choice-host.ts';
import type { WorkingStateSlots } from '../src/private-working-state.ts';
import { createPrivateWorkingStateForRun } from '../src/private-working-state.ts';
import type { RawTextPort } from '../src/raw-text-http.ts';
import { claim, publish } from './retrieval-fixtures.ts';

function textContent(value: unknown): string {
  assert.ok(typeof value === 'string', 'Expected text-only fixture content');
  return value;
}

// Actual isolated anchored storage with synthetic identities and data. This fake live port
// tests host callback boundaries; the separate independent suite tests the real service.
const who = { tenantId: 'synthetic-memory-choice', subjectId: 'subject', personaId: 'synthetic', relationshipId: 'test' };
const slots = (patch: Partial<WorkingStateSlots> = {}): WorkingStateSlots => ({
  goal: null, adoptedConclusion: null, openQuestion: null, nextStep: null, ...patch,
});
const choice = (value: string, text?: string) => JSON.stringify({ version: 1, choice: value, ...(text === undefined ? {} : { text }) });
const tick = () => new Promise<void>(resolve => setImmediate(resolve));
const errorCode = (expected: string) => (error: unknown) => error instanceof PublishedMemoryLiveChoiceHostError
  && error.code === expected && error.message === expected;
type RawInput = Parameters<RawTextPort['generate']>[0];

test('run validation keeps its predicates without ticking existing endogenous control', t => {
  let mutateCalls = 0, write!: (expected: string | null, next: string) => void;
  const store = new MemoryStore(':memory:', { schemaVersion: 2, bindEndogenousWriter: writer => { write = writer; },
    endogenousMutation: encoded => { mutateCalls++; return encoded + '.'; } });
  t.after(() => store.close());
  const scope = store.ensureScope(who), run = store.beginRun(scope);
  write(null, 'synthetic-control');
  const before = store.snapshot(), count = mutateCalls, control = store.endogenousControl();
  store.validateRun(run);
  assert.equal(mutateCalls, count); assert.equal(store.endogenousControl(), control); assert.deepEqual(store.snapshot(), before);
  assert.throws(() => store.validateRun({ ...run, runtimeEpoch: run.runtimeEpoch + 1 }), /STALE_RUN/);
  assert.throws(() => store.validateRun({ ...run, artifactId: 'missing' }), /ARTIFACT_NOT_FOUND/);
  assert.equal(mutateCalls, count);
});

test('run-bound PWS rejects an artifact ancestor expiring at its final asOf while selected memory is still valid', t => {
  let wall = 100_000, armed = false, reads = 0;
  const store = new MemoryStore(':memory:', { clock: { wall: () => {
    if (armed && ++reads === 2) wall = 100_010;
    return wall;
  }, monotonic: () => 0 } });
  t.after(() => store.close());
  const scope = store.setLearningConsent(store.ensureScope(who), true);
  const root = store.acceptEvent(scope, { source: 'synthetic', eventKey: 'artifact-clock', evidence: {
    speakerId: who.subjectId, speakerRole: 'subject', mode: 'self_report', selectedText: 'SYNTHETIC_ARTIFACT_ROOT', occurredAt: null } });
  const short = publish(store, scope, [root], { kind: 'status', statement: 'SYNTHETIC_SHORT_ARTIFACT_SOURCE',
    basis: 'self_report', validFrom: null, validTo: 100_010 });
  const long = publish(store, scope, [root], { ...claim, statement: 'SYNTHETIC_LONG_SELECTED_SOURCE' });
  const job = store.beginJob(scope, [short], 'training'), lease = store.claimLease(scope, job.id);
  const artifact = store.registerArtifact(scope, job.id, lease.token, { sha256: 'a'.repeat(64), implementation: 'synthetic-only' });
  const run = store.activateArtifact(scope, artifact.id);
  const owner = createPrivateWorkingStateForRun({ store, run, identity: who, validateCurrent: () => true });
  t.after(() => owner.close());
  const selected = owner.select(slots({ goal: long }));
  assert.equal(owner.read(selected).slots.goal?.memory.id, long.id);
  const snapshot = store.snapshot();
  wall = 100_009; armed = true;
  assert.throws(() => owner.read(selected), /STALE_SOURCE/);
  assert.equal(reads, 2, 'both source closures use each snapshot\'s single asOf');
  armed = false;
  assert.deepEqual(store.snapshot(), snapshot, 'no read checkpoint or training occurred');
  assert.throws(() => owner.select(slots()), /WORKING_STATE_FENCED/);
});

function fixture(t: TestContext, options: { disclosure?: 'NONE' | 'BOUND_ROUTE'; statement?: string; takeInput?: boolean } = {}) {
  const directory = mkdtempSync(join(tmpdir(), 'galatea-memory-choice-author-'));
  const authority = LocalSqliteAuthority.create({ directory: join(directory, 'authority'), authorityId: 'synthetic', custodyDomain: 'authority' });
  let wall = 100_000, mono = 100, clockHook: (() => void) | undefined;
  const vault = AnchoredVault.create({ directory: join(directory, 'vault'), vaultId: 'synthetic', identity: 'synthetic',
    storageDomain: 'vault', authority, keys: generateKeySet() }, 16, { clock: { wall: () => wall, monotonic: () => mono } });
  const store = vault.store, scope = store.ensureScope(who);
  const root = store.acceptEvent(scope, { source: 'synthetic', eventKey: 'source', evidence: { speakerId: who.subjectId,
    speakerRole: 'subject', mode: 'self_report', selectedText: 'ANCESTOR_BODY_SYNTHETIC', occurredAt: null } });
  const ref = publish(store, scope, [root], { ...claim, statement: options.statement ?? 'SELECTED_BODY_SYNTHETIC' });
  const outsider = publish(store, scope, [root], { ...claim, statement: 'UNSELECTED_BODY_SYNTHETIC' });
  const run = store.beginRun(scope);
  let binding: LiveBinding, read!: LiveReadCurrent, closed = false, takeCalls = 0, offerCalls = 0, fetches = 0;
  let answer = choice('ENTER'), rawHook: ((input: RawInput) => unknown) | undefined;
  const inputs: LiveInputVolatile[] = [], requests: RawInput[] = [];
  const sender = { id: 'sender', displayName: 'Synthetic sender' }, channel = { id: 'channel', displayName: 'Synthetic channel' };
  const port: LivePort = Object.freeze({
    binding: () => binding,
    takeInput: () => { takeCalls++; if (read(binding, 'TAKE_INPUT').kind !== 'current') throw Error('DENIED'); return inputs.shift() ?? null; },
    offerPublicText: (): LiveOfferResult => {
      offerCalls++;
      if (closed) return { kind: 'NOT_SENT', code: 'CLOSED' };
      if (read(binding, 'OUTPUT').kind !== 'current') return { kind: 'NOT_SENT', code: 'UNAVAILABLE' };
      return { kind: 'UNKNOWN', serverEpoch: binding.serverEpoch, roomEpoch: binding.roomEpoch, operationId: randomUUID() };
    },
    receipt: () => null, fence: () => {}, close: () => { closed = true; },
  });
  const service: ChatHttpService = { handler: () => {}, owner: {
    issuePairingCode: () => ({ code: 'synthetic', validForMs: 1 }), revokeSessions: () => {},
    close: () => { throw Error('SHARED_SERVICE_MUST_NOT_CLOSE'); },
    bindLive: input => {
      binding = Object.freeze({ run: input.run, routeLease: input.routeLease, serverEpoch: randomUUID(), roomEpoch: randomUUID(),
        senderId: sender.id, channelId: channel.id });
      read = input.readCurrent; return port;
    },
  } };
  const raw: RawTextPort = { generate: input => {
    requests.push(input);
    if (rawHook) return rawHook(input) as Promise<string>;
    if (input.validateBeforeSend() !== true) return Promise.reject(Error('DENIED'));
    fetches++; return Promise.resolve(answer);
  } };
  const resources = new InteractionResources(new RequestBudget({ total: 100, hourly: 100, daily: 100 }, () => mono));
  const memory = createLinuxMemoryAdmission({ minimumAvailableBytes: 1024, maxSampleAgeMs: 1000 }, {
    platform: 'linux', clock: () => mono, readMeminfo: () => 'MemTotal: 100000 kB\nMemAvailable: 100000 kB\n',
  });
  const config: PublishedMemoryLiveChoiceConfig = { vault, run, identity: who, service,
    route: { lease: 'synthetic-lease', senderId: sender.id, channelId: channel.id, decide: true,
      takeInput: options.takeInput ?? true, express: true },
    contextGrant: { purpose: 'PUBLISHED_MEMORY_FOR_EXPLICIT_LIVE_CHOICE', refs: [ref], read: true, choiceUse: true,
      ...(options.disclosure === undefined ? {} : { disclosure: options.disclosure }) },
    raw, resources, memory, timeoutMs: 1000, clock: () => { clockHook?.(); return mono; },
  };
  const host = createPublishedMemoryLiveChoiceHost(config);
  t.after(() => { host.close(); memory.close(); vault.close(); authority.close(); });
  return { host, config, store, scope, root, ref, outsider, resources, requests, port,
    get takeCalls() { return takeCalls; }, get offerCalls() { return offerCalls; }, get fetches() { return fetches; },
    get closed() { return closed; }, inputs,
    answer: (value: string, text?: string) => { answer = choice(value, text); },
    rawHook: (hook: (input: RawInput) => unknown) => { rawHook = hook; },
    clockHook: (hook: () => void) => { clockHook = hook; },
    advance: (ms: number) => { wall += ms; mono += ms; },
    receive: () => {
      assert.equal(read(binding, 'INPUT').kind, 'current');
      inputs.push(Object.freeze({ kind: 'LIVE_INPUT_VOLATILE', serverEpoch: binding.serverEpoch, roomEpoch: binding.roomEpoch,
        clientMessageId: randomUUID(), messageId: randomUUID(), text: 'SYNTHETIC_INCOMING', sender, channel, acceptedAt: wall }));
    },
  };
}

test('published records are separate quoted host-selected data; incoming mail alone does no work', async t => {
  const f = fixture(t), selected = f.host.select(slots({ goal: f.ref }));
  f.receive(); await tick(); assert.equal(f.requests.length, 0);
  assert.equal((await f.host.consider(selected)).kind, 'DECIDED');
  const messages = f.requests[0]!.messages;
  const data = messages.filter(m => m.role === 'user').map(m => JSON.parse(textContent(m.content)));
  const memory = data.find(m => m.purpose === 'published-working-memory-for-live-choice');
  assert.deepEqual(memory, { version: 1, purpose: 'published-working-memory-for-live-choice', selectedBy: 'host', slots: {
    goal: { ref: f.ref, kind: claim.kind, basis: claim.basis, statement: 'SELECTED_BODY_SYNTHETIC', validFrom: null, validTo: null },
    adoptedConclusion: null, openQuestion: null, nextStep: null,
  } });
  assert.doesNotMatch(JSON.stringify(messages), /ANCESTOR_BODY_SYNTHETIC|UNSELECTED_BODY_SYNTHETIC|consentRevision|contextGrant/);
  assert.doesNotMatch(messages.filter(m => m.role === 'system').map(m => textContent(m.content)).join(''), /SELECTED_BODY_SYNTHETIC/);
  assert.equal(data.find(m => m.purpose === 'live-participation-choice').input, null);
  assert.equal(f.takeCalls, 0);
  assert.doesNotMatch(JSON.stringify(f.host.snapshot()), /SELECTED_BODY_SYNTHETIC|SYNTHETIC_INCOMING/);
});

test('grant rejects an unlisted exact ref and closed-shape getters without invoking them', t => {
  const f = fixture(t);
  assert.throws(() => f.host.select(slots({ goal: f.outsider })), errorCode('SELECTION_REFUSED'));
  let reads = 0;
  const malformed = Object.defineProperty(slots(), 'goal', { enumerable: true, get() { reads++; return f.ref; } });
  assert.throws(() => f.host.select(malformed), errorCode('SELECTION_REFUSED'));
  assert.equal(reads, 0); assert.equal(f.requests.length, 0);
});

test('invalid or retired selection refuses before taking queued input', async t => {
  const f = fixture(t), original = f.host.select(slots({ goal: f.ref }));
  await f.host.consider(original); f.receive(); f.answer('SILENT');
  const current = f.host.select(slots());
  assert.deepEqual(await f.host.consider(original), { kind: 'NOT_STARTED', code: 'AUTHORITY_DENIED' });
  assert.equal(f.takeCalls, 0); assert.equal(f.inputs.length, 1);
  assert.equal((await f.host.consider(current)).kind, 'DECIDED'); assert.equal(f.takeCalls, 1);
});

test('takeInput false still permits an explicit no-input choice without attempting to consume mail', async t => {
  const f = fixture(t, { takeInput: false }), selected = f.host.select(slots({ goal: f.ref }));
  await f.host.consider(selected); f.receive(); f.answer('SILENT');
  const result = await f.host.consider(selected);
  assert.equal(result.kind, 'DECIDED');
  if (result.kind === 'DECIDED') assert.equal(result.choice, 'SILENT');
  assert.equal(f.takeCalls, 0); assert.equal(f.inputs.length, 1);
  const live = f.requests[1]!.messages.filter(message => message.role === 'user')
    .map(message => JSON.parse(textContent(message.content))).find(value => value.purpose === 'live-participation-choice');
  assert.equal(live.input, null); assert.equal(f.host.snapshot().lastCycle?.inputTaken, false);
});

for (const disclosure of ['NONE', 'BOUND_ROUTE'] as const) test(`nonempty context public expression: ${disclosure}`, async t => {
  const f = fixture(t, { disclosure }), selected = f.host.select(slots({ goal: f.ref }));
  await f.host.consider(selected); f.answer('PUBLIC_TEXT', 'SYNTHETIC_EXPRESSION');
  const result = await f.host.consider(selected);
  assert.equal(result.kind, 'DECIDED');
  if (result.kind !== 'DECIDED') return;
  assert.equal(result.choice, 'PUBLIC_TEXT');
  if (disclosure === 'NONE') assert.deepEqual(result.delivery, { kind: 'NOT_SENT', code: 'UNAVAILABLE' });
  else assert.equal(result.delivery?.kind, 'UNKNOWN');
  assert.equal(f.closed, false);
});

test('memory payload overflow is refused before taking an input, without truncation', async t => {
  const f = fixture(t, { statement: '汉'.repeat(4096) });
  await f.host.consider(f.host.select(slots())); f.receive(); f.answer('SILENT');
  const selected = f.host.select(slots({ goal: f.ref, adoptedConclusion: f.ref, openQuestion: f.ref, nextStep: f.ref }));
  assert.deepEqual(await f.host.consider(selected), { kind: 'NOT_STARTED', code: 'AUTHORITY_DENIED' });
  assert.equal(f.takeCalls, 0); assert.equal(f.requests.length, 1); assert.equal(f.inputs.length, 1);
});

test('source revocation across an await prevents the original result and replacement selection cannot rescue it', async t => {
  const f = fixture(t), selected = f.host.select(slots({ goal: f.ref }));
  let resolve!: (value: string) => void;
  f.rawHook(input => { assert.equal(input.validateBeforeSend(), true); return new Promise<string>(yes => { resolve = yes; }); });
  const pending = f.host.consider(selected);
  assert.throws(() => f.host.select(slots()), errorCode('BUSY'));
  assert.deepEqual(await f.host.consider({ version: 1 }), { kind: 'NOT_STARTED', code: 'BUSY' });
  f.store.revoke(f.scope, f.root);
  resolve(choice('ENTER'));
  const result = await pending; assert.equal(result.kind, 'UNKNOWN');
  assert.equal(f.host.snapshot().state, 'CLOSED'); assert.equal(f.resources.budget.usage.total, 1);
});

test('pause invalidates the old handle; resume permits only a fresh explicit selection', async t => {
  const f = fixture(t), selected = f.host.select(slots({ goal: f.ref }));
  f.host.pause(); assert.throws(() => f.host.select(slots()), errorCode('PAUSED'));
  assert.deepEqual(await f.host.consider(selected), { kind: 'NOT_STARTED', code: 'PAUSED' });
  f.host.resume(); assert.deepEqual(await f.host.consider(selected), { kind: 'NOT_STARTED', code: 'AUTHORITY_DENIED' });
  assert.equal((await f.host.consider(f.host.select(slots()))).kind, 'DECIDED');
  f.host.close(); assert.throws(() => f.host.select(slots()), errorCode('CLOSED'));
  assert.equal(f.store.scope(f.scope.id).id, f.scope.id, 'borrowed store stays open');
});

test('revoke from the final clock callback cannot pass the original send gate', async t => {
  const f = fixture(t), selected = f.host.select(slots({ goal: f.ref }));
  let sent = 0;
  f.rawHook(input => {
    let once = false;
    f.clockHook(() => { if (!once) { once = true; f.store.revoke(f.scope, f.root); } });
    if (input.validateBeforeSend()) sent++;
    return Promise.resolve(choice('ENTER'));
  });
  assert.equal((await f.host.consider(selected)).kind, 'UNKNOWN'); assert.equal(sent, 0);
});

test('unsupported raw return is not wrapped into a valid settlement witness', async t => {
  const f = fixture(t), selected = f.host.select(slots({ goal: f.ref }));
  let thenReads = 0;
  f.rawHook(input => {
    assert.equal(input.validateBeforeSend(), true);
    return { get then() { thenReads++; return () => {}; } };
  });
  assert.equal((await f.host.consider(selected)).kind, 'UNKNOWN');
  assert.equal(thenReads, 0); assert.equal(f.host.snapshot().actualPending, true);
  assert.throws(() => f.host.select(slots()), errorCode('BUSY'));
  assert.deepEqual(await f.host.consider(selected), { kind: 'NOT_STARTED', code: 'BUSY' });
});

test('construction rejects malformed closed records and wrong run/identity/route without leaking details', t => {
  const f = fixture(t);
  for (const patch of [
    { identity: { ...who, subjectId: 'PRIVATE_BAD_IDENTITY' } },
    { run: { ...f.config.run, runtimeEpoch: f.config.run.runtimeEpoch + 1 } },
    { route: { ...f.config.route, senderId: 'PRIVATE_BAD_ROUTE' } },
    { contextGrant: { ...f.config.contextGrant, refs: [f.ref, f.ref] } },
    { contextGrant: { ...f.config.contextGrant, choiceUse: Promise.resolve(true) } },
    { unknownField: true },
  ]) assert.throws(() => createPublishedMemoryLiveChoiceHost({ ...f.config, ...patch } as PublishedMemoryLiveChoiceConfig), errorCode('INVALID_CONFIG'));
  let reads = 0;
  const input = Object.defineProperty({ ...f.config }, 'identity', { enumerable: true, get() { reads++; throw Error('PRIVATE_GETTER'); } });
  assert.throws(() => createPublishedMemoryLiveChoiceHost(input), errorCode('INVALID_CONFIG')); assert.equal(reads, 0);
});
