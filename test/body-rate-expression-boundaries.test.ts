import assert from 'node:assert/strict';
import { readdirSync } from 'node:fs';
import { Server } from 'node:net';
import { test } from 'node:test';
import type { TestContext } from 'node:test';
import { generateKeySet } from '../src/anchored-codec.ts';
import { AnchoredVault } from '../src/anchored-vault.ts';
import { BodyStateOwner } from '../src/body-state.ts';
import type { BodyChannel, BodyMissingReason } from '../src/body-state.ts';
import type { BodyChoiceContextConfig } from '../src/body-choice-context.ts';
import { RATE_CHOICE_INSTRUCTION, RATE_CHOICE_PROTOCOL } from '../src/cognitive-rate-choice.ts';
import { LocalSqliteAuthority } from '../src/local-sqlite-authority.ts';
import { createManualLiveChoiceClock } from '../src/passive-time.ts';
import { SpeechError, canonicalSpeech, speechEffectKey, speechHash } from '../src/speech-contract.ts';
import type { OutputLease, SpeechPlan, SpeechProfile } from '../src/speech-contract.ts';
import { approveTextInstanceMemory } from '../src/text-instance-memory-flow.ts';
import { launchTextInstance, TextInstanceError } from '../src/text-instance-launcher.ts';
import type { CommittedPublicExpression, TextInstance, TextInstanceCommittedSpeechConfig, TextInstanceConfig } from '../src/text-instance-launcher.ts';
import { admission, configFor, decision, emptySlots, freePort, provision, scriptedRaw, tempRoot, until } from './fixtures/text-instance-launcher-child.ts';
import { login, receive, tlsClient } from './fixtures/text-instance-inbox-wiring.ts';
import { FakeAuthority, FakeBackend, FakeGate, profile } from './fixtures/speech-synthetic.ts';

// Independently authored against the frozen Body rate integration contract and original main.
// Requires the combined production candidate. Source only: execution and typecheck NOT_RUN.
// Native encrypted custody, Body and loopback TLS; synthetic answers, speech ports and inputs.
// Every root is new, outside OneDrive; success and failure evidence are deliberately retained.
type RateRequest = Parameters<NonNullable<TextInstance['committedSpeech']>['considerSevenWithBodyRate']>[0];
type RatePolicy = NonNullable<TextInstanceCommittedSpeechConfig['bodyRate']>;
const channel: BodyChannel = Object.freeze({ id: 'temperature', unit: 'degC', calibrationVersion: 'synthetic-rate-v1',
  low: 0, high: 100, fastTauMs: 10, slowTauMs: 20, maxAgeMs: 100 });
const fullProfile = (rate: number): SpeechProfile => ({ ...profile, rate });
const policy = () => ({ profiles: [fullProfile(8), fullProfile(-4), fullProfile(2), fullProfile(0)],
  bands: [{ upTo: 50, maxRate: 8 }, { upTo: 100, maxRate: 2 }] });
const rateWire = (option = 'SPEAK', desiredRate = 8, text = 'Synthetic bounded rate expression.') =>
  JSON.stringify({ version: 3, option, ...(['SPEAK', 'ASK'].includes(option) ? { text, desiredRate } : {}) });
const oldWire = (option: string, text?: string) => JSON.stringify({ version: 1, option, ...(text === undefined ? {} : { text }) });
const speechCode = (code: string) => (error: unknown) => error instanceof SpeechError && error.code === code;

function bodyFixture(value = 80) {
  let samples = 0, hook: (() => void) | undefined, sequence = 0;
  const time = createManualLiveChoiceClock(10, () => { samples++; hook?.(); });
  const owner = new BodyStateOwner({ deviceId: 'synthetic-rate-device', clockDomain: 'body-monotonic', clock: time.read, channels: [channel] });
  const source = { sourceId: 'synthetic-rate-source', bootId: 'synthetic-rate-boot' }, publisher = owner.bindSource(source);
  const publish = (reading: number | BodyMissingReason, at = time.read() + 1) => {
    time.advanceTo(at);
    return publisher.ingest({ ...source, sequence: ++sequence, observedAtMs: at,
      readings: [typeof reading === 'number' ? { channelId: channel.id, kind: 'value', value: reading }
        : { channelId: channel.id, kind: 'unknown', reason: reading }] });
  };
  publish(value, 10);
  const snapshot = owner.snapshot();
  const config: BodyChoiceContextConfig = { purpose: 'BODY_OBSERVATION_FOR_EXPLICIT_CHOICE', owner, channel, clock: time.sample,
    expected: { ownerEpoch: snapshot.ownerEpoch, deviceId: snapshot.deviceId, clockDomain: snapshot.clockDomain,
      sourceId: source.sourceId, bootId: source.bootId, sourceEpoch: snapshot.source!.epoch } };
  return { owner, source, time, publish, config, samples: () => samples, onSample(next?: () => void) { hook = next; } };
}

function speechConfig(ratePolicy: RatePolicy | null = policy()) {
  const authority = new FakeAuthority(), backend = new FakeBackend(), gate = new FakeGate();
  backend.capabilities = { ...backend.capabilities, profiles: [-4, 0, 2, 8].map(fullProfile) };
  const plans: SpeechPlan[] = [], released: OutputLease[] = [];
  let acquisitions = 0, speechNow = 1_000_000;
  const acquire = authority.output.acquire, release = authority.output.release, check = gate.check.bind(gate);
  authority.output.acquire = input => { acquisitions++; return acquire(input); };
  authority.output.release = (lease, evidence) => { released.push(lease); return release(lease, evidence); };
  gate.check = (plan?: SpeechPlan) => { if (plan) plans.push(plan); return check(); };
  const config: TextInstanceCommittedSpeechConfig = { mode: 'synthetic-test',
    ports: { backend, gate, authority, sink: { forward() {} }, controllerBindingId: 'synthetic-body-rate', now: () => speechNow },
    fixed: { effectNamespaceId: 'synthetic-body-rate-expression', hostId: 'synthetic-rate-host', hostGeneration: 0,
      permissionId: 'synthetic-rate-permission', permissionEpoch: 0, contextRevision: 0, profile,
      dispatchWithinMs: 20_000, maxUtteranceMs: 5000 }, ...(ratePolicy === null ? {} : { bodyRate: ratePolicy }) };
  return { config, authority, backend, gate, plans, released, acquisitions: () => acquisitions,
    advanceSpeechTo(at: number) { assert(at >= speechNow); speechNow = at; } };
}

async function fixture(t: TestContext, options: { bodyValue?: number; ratePolicy?: RatePolicy | null; empty?: boolean;
  connected?: boolean; disclosure?: 'NONE' | 'BOUND_ROUTE'; participating?: boolean;
  customize?: (speech: ReturnType<typeof speechConfig>, body: ReturnType<typeof bodyFixture>) => void;
  afterLaunchCall?: () => void } = {}) {
  const root = tempRoot(), keys = generateKeySet(), raw = scriptedRaw(), memory = admission();
  const body = bodyFixture(options.bodyValue), speech = speechConfig(options.ratePolicy);
  const instances: TextInstance[] = [];
  t.diagnostic('RETAINED_SYNTHETIC_ROOT=' + root);
  t.after(async () => { body.onSample(); for (const instance of instances) await instance.close(); body.owner.close(); memory.close(); });
  provision(root);
  const seed = await launchTextInstance(configFor({ root, keys, raw: raw.raw, memory, port: await freePort(), mode: 'create', scopeId: null }));
  instances.push(seed);
  const nativeId = 'synthetic-rate-reference', exactText = 'Synthetic original source for bounded speech.';
  const sourceRef = seed.admitSelected({ nativeId, exactText });
  const publication = approveTextInstanceMemory(seed, { nativeId, sourceRef, exactText }, { query: exactText, limit: 4 });
  assert.equal(publication.kind, 'PUBLISHED_REFERENCE');
  if (publication.kind !== 'PUBLISHED_REFERENCE') throw new Error('REFERENCE_REQUIRED');
  const ref = publication.memoryRef, scopeId = seed.descriptor.scopeId;
  await seed.close();
  options.customize?.(speech, body);
  const port = await freePort(), base = configFor({ root, keys, raw: raw.raw, memory, port, mode: 'open', scopeId,
    refs: options.empty ? [] : [ref], disclosure: options.disclosure ?? 'BOUND_ROUTE' });
  const launching = launchTextInstance({ ...base, bodyChoice: body.config, committedSpeech: speech.config });
  options.afterLaunchCall?.();
  const instance = await launching; instances.push(instance);
  assert(instance.committedSpeech); const facade = instance.committedSpeech;
  const request = (requestId: string) => ({ requestId, selection: instance.select({ ...emptySlots(), goal: options.empty ? null : ref }) });
  const idle = () => until(() => !instance.snapshot().live.actualPending);
  if (options.participating !== false) {
    raw.answer(decision('ENTER'));
    assert.equal((await instance.consider(request('enter'))).kind, 'DECIDED'); await idle();
  }
  const client = tlsClient(t, port), session = await login(client, () => instance.issuePairingCode());
  const stream = options.connected === false ? null : await client.events(session);
  const ready = stream ? await stream.next('READY') : null;
  async function capture(id = 'rate-expression', desiredRate = 8, option = 'SPEAK', text = 'Synthetic bounded rate expression.') {
    raw.answer(rateWire(option, desiredRate, text));
    const result = await facade.considerSevenWithBodyRate(request(id)); await idle(); return result;
  }
  return { root, raw, body, speech, instance, facade, ref, request, idle, capture, client, session, stream, ready,
    revoke() { instance.revokeSource({ nativeId, sourceRef }); } };
}
type Fixture = Awaited<ReturnType<typeof fixture>>;
function noSpeech(f: Fixture) {
  assert.equal(f.speech.acquisitions(), 0); assert.equal(f.speech.authority.claimCalls, 0); assert.equal(f.speech.backend.workers.length, 0);
}
async function noPublicText(f: Fixture) {
  assert(f.stream); f.stream.expectEnd(); await f.instance.close(); await until(() => f.stream!.ended());
  assert.deepEqual(f.stream.frames.filter(frame => frame.kind === 'PUBLIC_TEXT'), []);
}
async function dispatched(f: Fixture) {
  await until(() => f.speech.backend.workers.some(worker => worker.dispatches.length > 0));
  return f.speech.backend.workers.at(-1)!;
}
function bodyInput(f: Fixture) {
  const messages = JSON.parse(f.raw.calls.at(-1)!.messages) as Array<{ role: string; content: string }>;
  const users = messages.filter(message => message.role === 'user').map(message => JSON.parse(message.content) as Record<string, unknown>);
  const observations = users.filter(value => value.purpose === 'body-observation-for-explicit-choice');
  assert.equal(observations.length, 1);
  return { messages, users, observation: observations[0]! };
}

test('closed Body rate configuration is rejected before listener, storage, clocks or speech callbacks', async t => {
  const root = tempRoot(), keys = generateKeySet(), raw = scriptedRaw(), memory = admission(), body = bodyFixture();
  t.after(() => { body.owner.close(); memory.close(); });
  t.diagnostic('RETAINED_SYNTHETIC_ROOT=' + root);
  const base = configFor({ root, keys, raw: raw.raw, memory, port: await freePort(), mode: 'create', scopeId: null });
  let listeners = 0, storage = 0, accessors = 0, ports = 0;
  t.mock.method(Server.prototype, 'listen', () => { listeners++; throw new Error('LISTENER_MUST_NOT_BE_ENTERED'); });
  t.mock.method(LocalSqliteAuthority, 'open', () => { storage++; throw new Error('STORAGE_MUST_NOT_BE_ENTERED'); });
  const getter = () => { accessors++; throw new Error('GETTER_MUST_NOT_RUN'); };
  const trap = { get: getter, getPrototypeOf: getter, ownKeys: getter };
  const sparse = [fullProfile(0), fullProfile(2)]; delete sparse[0];
  const accessorList = [fullProfile(0)]; Object.defineProperty(accessorList, '0', { enumerable: true, get: getter });
  const invalid: unknown[] = [undefined, null, {}, { ...policy(), extra: true }, { ...policy(), [Symbol('extra')]: true },
    Object.defineProperty(policy(), 'profiles', { enumerable: false }), new Proxy(policy(), trap),
    Object.defineProperty({ bands: policy().bands }, 'profiles', { enumerable: true, get: getter }),
    { profiles: [], bands: policy().bands }, { profiles: Array.from({ length: 22 }, (_, i) => fullProfile(i - 10)), bands: policy().bands },
    { profiles: [fullProfile(0), fullProfile(-0)], bands: policy().bands },
    ...[-11, 11, 0.5, NaN].map(rate => ({ profiles: [fullProfile(rate)], bands: policy().bands })),
    { profiles: [fullProfile(3)], bands: policy().bands },
    { profiles: [{ ...profile, voiceTokenId: 'unapproved-voice' }], bands: policy().bands },
    { profiles: [{ ...profile, deviceTokenId: 'different-device' }], bands: policy().bands },
    { profiles: [{ ...profile, extra: true }], bands: policy().bands },
    { profiles: sparse, bands: policy().bands }, { profiles: accessorList, bands: policy().bands },
    { profiles: new Proxy([fullProfile(0)], trap), bands: policy().bands },
    { profiles: [fullProfile(0)], bands: [] },
    { profiles: [fullProfile(0)], bands: Array.from({ length: 17 }, (_, i) => ({ upTo: i * 10, maxRate: 0 })) },
    ...[
      [{ upTo: 100, maxRate: 2 }, { upTo: 100, maxRate: 2 }],
      [{ upTo: 100, maxRate: 2 }, { upTo: 50, maxRate: 2 }],
      [{ upTo: 99, maxRate: 2 }], [{ upTo: Infinity, maxRate: 2 }],
      [{ upTo: 100, maxRate: 11 }], [{ upTo: 100, maxRate: 0.5 }], [{ upTo: 100, maxRate: 2, extra: true }],
      [Object.defineProperty({ upTo: 100 }, 'maxRate', { enumerable: true, get: getter })],
    ].map(bands => ({ profiles: [fullProfile(0)], bands })),
  ];
  for (const declaration of invalid) {
    const speech = speechConfig();
    Object.assign(speech.config, { ports: { ...speech.config.ports, now: () => { ports++; return 0; } }, bodyRate: declaration });
    await assert.rejects(launchTextInstance({ ...base, bodyChoice: body.config, committedSpeech: speech.config }),
      (error: unknown) => error instanceof TextInstanceError && error.code === 'INVALID_CONFIG' && error.scopeId === null);
    assert.equal(speech.acquisitions(), 0); assert.equal(speech.authority.claimCalls, 0); assert.equal(speech.backend.workers.length, 0);
  }
  const speech = speechConfig();
  const voice = { version: 'HostVoiceCollection/0.1', identity: { tenantId: base.scope.identity.tenantId,
    subjectId: base.scope.identity.subjectId, personaId: base.scope.identity.personaId }, generation: 1, entries: [], current: { state: 'UNSELECTED' } };
  for (const candidate of [
    { ...base, committedSpeech: speech.config },
    { ...base, bodyChoice: body.config, committedSpeech: speech.config, hostVoiceCollection: voice },
  ]) await assert.rejects(launchTextInstance(candidate as TextInstanceConfig),
    (error: unknown) => error instanceof TextInstanceError && error.code === 'INVALID_CONFIG');
  assert.deepEqual({ listeners, storage, accessors, ports, samples: body.samples(), raw: raw.calls.length },
    { listeners: 0, storage: 0, accessors: 0, ports: 0, samples: 0, raw: 0 });
  assert.deepEqual(readdirSync(root), []);
});

test('disabled facade exists and old calls with configured Body rate still never sample Body', async t => {
  const disabled = await fixture(t, { ratePolicy: null }); disabled.body.owner.close();
  assert.deepEqual(await disabled.facade.considerSevenWithBodyRate(disabled.request('disabled')),
    { nativeResult: { kind: 'NOT_STARTED', code: 'UNAVAILABLE' }, expression: null });
  assert.equal(disabled.body.samples(), 0); assert.equal(disabled.raw.calls.length, 1); noSpeech(disabled);
  const f = await fixture(t); f.body.owner.close();
  f.raw.answer(oldWire('SILENT'));
  assert.equal((await f.instance.considerSeven(f.request('legacy-silent'))).kind, 'SELECTED'); await f.idle();
  f.raw.answer(JSON.stringify({ version: 2, option: 'SILENT' }));
  assert.equal((await f.instance.considerSevenWithPrivateNote({ ...f.request('legacy-private'), maxNoteBytes: 128 })).kind, 'SELECTED');
  await f.idle();
  f.raw.answer(oldWire('SPEAK', 'Synthetic original fixed profile.'));
  const result = await f.facade.considerSevenWithExpression(f.request('legacy-expression')); await f.idle();
  assert(result.expression); assert.equal(f.body.samples(), 0);
  const operation = f.facade.submitCommittedSpeech(result.expression), worker = await dispatched(f);
  worker.complete(); assert.equal((await operation.result).outcome, 'backend_completed_reported');
  assert(f.speech.plans.length > 0); assert(f.speech.plans.every(plan => canonicalSpeech(plan.profile) === canonicalSpeech(profile)));
  assert(f.raw.calls.every(call => !call.messages.includes('body-observation-for-explicit-choice') && !call.messages.includes('cognitive-seven-rate')));
});

test('new requests are exact data records and nonparticipating entry has no Body or claim work', async t => {
  const away = await fixture(t, { participating: false });
  assert.deepEqual(await away.facade.considerSevenWithBodyRate(away.request('away')),
    { nativeResult: { kind: 'NOT_STARTED', code: 'NOT_PARTICIPATING' }, expression: null });
  assert.equal(away.raw.calls.length, 0); assert.equal(away.body.samples(), 0);
  const f = await fixture(t); let touched = 0;
  const request = f.request('invalid');
  const getter = () => { touched++; throw new Error('REQUEST_GETTER_FORBIDDEN'); };
  const variants: unknown[] = [{ requestId: 'missing-selection' }, { selection: request.selection },
    { ...request, [Symbol('extra')]: true }, Object.defineProperty({ ...request }, 'selection', { enumerable: false }),
    new Proxy(request, { get: getter, getPrototypeOf: getter, ownKeys: getter }),
    Object.defineProperty({ requestId: 'invalid-accessor' }, 'selection', { enumerable: true, get: getter }),
    ...['inbox', 'receiptContext', 'privateNote', 'previousNote', 'recall', 'desiredRate', 'profile'].map(key =>
      ({ ...request, requestId: 'invalid-' + key, [key]: undefined }))];
  for (const variant of variants) assert.deepEqual(await f.facade.considerSevenWithBodyRate(variant as RateRequest),
    { nativeResult: { kind: 'NOT_STARTED', code: 'INVALID_REQUEST' }, expression: null });
  for (const id of ['invalid', 'invalid-accessor', 'missing-selection',
    ...['inbox', 'receiptContext', 'privateNote', 'previousNote', 'recall', 'desiredRate', 'profile'].map(key => 'invalid-' + key)])
    assert.deepEqual(f.instance.reconcileReceipt(id), { kind: 'UNCHANGED', receipt: null });
  assert.equal(touched, 0); assert.equal(f.body.samples(), 0); assert.equal(f.raw.calls.length, 1); noSpeech(f);
});

for (const option of ['SPEAK', 'ASK']) test(`${option} survives normal cycle discard with one original envelope, retained text and sealed plan`, async t => {
  const f = await fixture(t), text = 'Synthetic exact whole utterance: ' + option;
  await receive(f.client, f.session, 'SYNTHETIC_LIVE_INPUT_MUST_STAY_QUEUED', 'live', f.ready!);
  const result = await f.capture('rate-positive', 8, option, text);
  assert.equal(result.nativeResult.kind, 'SELECTED'); assert(result.expression); noSpeech(f);
  assert(Object.isFrozen(result) && Object.isFrozen(result.nativeResult) && Object.isFrozen(result.expression));
  assert.deepEqual(Reflect.ownKeys(result.expression), []);
  assert.equal(f.instance.snapshot().live.actualPending, false);
  assert.equal(f.instance.snapshot().live.logicalPending, false);
  assert.equal(f.instance.snapshot().live.lastCycle?.inputTaken, false);
  const input = bodyInput(f);
  assert(input.messages.some(message => message.role === 'system' && message.content === RATE_CHOICE_INSTRUCTION));
  assert.equal(RATE_CHOICE_PROTOCOL, 'COGNITIVE_SEVEN_RATE_V3');
  assert.deepEqual(input.users.filter(value => value.purpose === 'cognitive-seven-rate'),
    [{ version: 3, purpose: 'cognitive-seven-rate', cycleId: 'rate-positive', mode: 'PARTICIPATING', input: null }]);
  assert.equal(input.observation.raw, 80); assert.equal(input.observation.sequence, 1); assert.equal(input.observation.expiresAtMs, 110);
  assert(!f.raw.calls.at(-1)!.messages.includes('SYNTHETIC_LIVE_INPUT_MUST_STAY_QUEUED'));
  const frame = await f.stream!.next('PUBLIC_TEXT'); assert.equal(frame.text, text);
  assert.deepEqual(f.instance.reconcileReceipt('rate-positive'), { kind: 'UNCHANGED',
    receipt: { state: 'taken', reserved: true, deliveryId: frame.operationId } });
  const operation = f.facade.submitCommittedSpeech(result.expression), worker = await dispatched(f);
  assert.deepEqual(worker.dispatches, [text]); assert.equal(f.speech.acquisitions(), 1); assert.equal(f.speech.authority.claimCalls, 1);
  const selected = f.speech.plans[0]!; assert(selected);
  assert.deepEqual(selected.profile, fullProfile(2)); assert.deepEqual(selected.sourceRefs, [f.ref]);
  assert.equal(selected.speechIntentId, 'rate-positive'); assert.equal(selected.sessionId, f.ready!.roomEpoch); assert.equal(selected.turnId, frame.operationId);
  assert.equal(selected.dispatchDeadlineMonotonicMs, 1_020_000, 'speech and Body clocks have independent origins');
  assert.equal(selected.expression.sha256, speechHash(text));
  assert.equal(worker.token.effectKey, speechEffectKey(selected)); assert.equal(worker.token.fingerprint, speechHash(canonicalSpeech(selected)));
  assert.notEqual(worker.token.fingerprint, speechHash(canonicalSpeech({ ...selected, profile })));
  worker.complete(); assert.equal((await operation.result).outcome, 'backend_completed_reported');
  await until(() => f.speech.authority.releases === 1);
  assert.equal(f.raw.calls.length, 2); assert.throws(() => f.facade.submitCommittedSpeech(result.expression!), speechCode('INVALID_OR_CONSUMED_EXPRESSION'));
});

test('policy and capability copies are frozen before the first asynchronous startup boundary', async t => {
  const declared = policy(); let speech!: ReturnType<typeof speechConfig>;
  const f = await fixture(t, { ratePolicy: declared, customize(value) { speech = value; }, afterLaunchCall() {
    Object.assign(declared.profiles[0]!, { rate: -4, deviceTokenId: 'late-device' });
    declared.bands[1]!.maxRate = -10;
    speech.backend.capabilities = { ...speech.backend.capabilities, profiles: [fullProfile(-4)] };
  } });
  const captured = await f.capture(); assert(captured.expression);
  declared.profiles.splice(0, declared.profiles.length, fullProfile(8)); declared.bands[1]!.maxRate = 8;
  const operation = f.facade.submitCommittedSpeech(captured.expression), worker = await dispatched(f);
  assert(f.speech.plans.length > 0); assert(f.speech.plans.every(plan => canonicalSpeech(plan.profile) === canonicalSpeech(fullProfile(2))));
  worker.complete(); assert.equal((await operation.result).outcome, 'backend_completed_reported');
});

test('projection can use a newer sample while the model receives only the original frozen Body observation', async t => {
  const f = await fixture(t), held = f.raw.hold(rateWire());
  const pending = f.facade.considerSevenWithBodyRate(f.request('later-projection'));
  try {
    await until(() => f.raw.calls.length === 2); assert.equal(f.raw.gates[1], true);
    f.body.publish(30, 20); held.release();
    const captured = await pending; await f.idle(); assert(captured.expression);
    const input = bodyInput(f).observation;
    assert.equal(input.raw, 80); assert.equal(input.sequence, 1); assert.equal(input.expiresAtMs, 110);
    assert.equal(f.body.owner.snapshot().sequence, 2);
    const operation = f.facade.submitCommittedSpeech(captured.expression), worker = await dispatched(f);
    assert.deepEqual(f.speech.plans[0]!.profile, fullProfile(8));
    worker.complete(); assert.equal((await operation.result).outcome, 'backend_completed_reported');
    assert.equal(f.raw.calls.length, 2);
  } finally { if (f.raw.gates[1] === true) held.release(); }
});

for (const boundary of ['submit', 'ready'] as const) test(`new valid samples do not renew the original 110 ms Body deadline at ${boundary}`, async t => {
  const f = await fixture(t, { customize(s) { s.backend.autoReady = false; } });
  const captured = await f.capture(); assert(captured.expression);
  f.body.publish(80, 109);
  if (boundary === 'submit') {
    f.body.time.advanceTo(110);
    assert.equal(f.body.owner.snapshot().channels[0]!.validity, 'VALID_AT_AS_OF');
    assert.equal(f.body.owner.snapshot().channels[0]!.expiresAtMs, 209);
    assert.throws(() => f.facade.submitCommittedSpeech(captured.expression!), speechCode('NATIVE_EXPRESSION_STALE')); noSpeech(f);
  } else {
    const operation = f.facade.submitCommittedSpeech(captured.expression);
    await until(() => f.speech.backend.workers.length === 1);
    const worker = f.speech.backend.workers[0]!;
    f.body.time.advanceTo(110); worker.makeReady();
    assert.equal((await operation.result).outcome, 'cancelled_before_dispatch');
    await until(() => f.speech.authority.releases === 1);
    assert.equal(worker.dispatches.length, 0); assert.equal(worker.stops, 1);
    assert.equal(f.speech.released[0], worker.token.lease);
  }
  assert.throws(() => f.facade.submitCommittedSpeech(captured.expression!), speechCode('INVALID_OR_CONSUMED_EXPRESSION'));
});

test('a higher later ceiling keeps the original rate, while a lower one cannot replace the sealed profile or refund its slot', async t => {
  const higher = await fixture(t), first = await higher.capture(); assert(first.expression);
  higher.body.publish(30);
  const operation = higher.facade.submitCommittedSpeech(first.expression), worker = await dispatched(higher);
  assert.deepEqual(higher.speech.plans[0]!.profile, fullProfile(2)); worker.complete(); await operation.result;
  const lower = await fixture(t, { bodyValue: 30 }), second = await lower.capture(); assert(second.expression);
  lower.body.publish(80);
  assert.throws(() => lower.facade.submitCommittedSpeech(second.expression!), speechCode('NATIVE_EXPRESSION_STALE'));
  lower.body.publish(30);
  assert.throws(() => lower.facade.submitCommittedSpeech(second.expression!), speechCode('INVALID_OR_CONSUMED_EXPRESSION'));
  noSpeech(lower); assert.equal(lower.raw.calls.length, 2);
});

for (const reason of ['no-profile', 'out-of-range'] as const) test(`${reason} completes one durable no-output receipt without a fallback profile or public text`, async t => {
  const f = await fixture(t, { bodyValue: reason === 'out-of-range' ? 101 : 80 });
  const result = await f.capture('rate-unavailable', reason === 'no-profile' ? -5 : 8);
  assert.deepEqual(result, { nativeResult: { kind: 'REFUSED', cycleId: 'rate-unavailable', option: 'SPEAK', code: 'BODY_RATE_UNAVAILABLE' }, expression: null });
  assert.deepEqual(f.instance.reconcileReceipt('rate-unavailable'), { kind: 'UNCHANGED',
    receipt: { state: 'completed_no_output', reserved: true, deliveryId: null } });
  assert.equal(f.raw.calls.length, 2); noSpeech(f); await noPublicText(f);
});

for (const fault of ['before-write', 'lost-return', 'late-currentness'] as const) test(`no-profile ${fault} preserves UNKNOWN and the actual durable completion`, async t => {
  const original = AnchoredVault.prototype.completeNoOutput;
  let calls = 0, completed = 0, invalidate = () => {};
  t.mock.method(AnchoredVault.prototype, 'completeNoOutput', function(this: AnchoredVault, id: string) {
    if (id !== 'rate-fault') return original.call(this, id);
    calls++;
    if (fault === 'before-write') throw new Error('SYNTHETIC_COMPLETE_FAILED');
    original.call(this, id); completed++;
    if (fault === 'lost-return') throw new Error('SYNTHETIC_COMPLETE_RETURN_LOST');
    invalidate();
  });
  const f = await fixture(t); invalidate = () => f.body.owner.close();
  const result = await f.capture('rate-fault', -5);
  assert.deepEqual(result, { nativeResult: { kind: 'UNKNOWN', cycleId: 'rate-fault',
    code: fault === 'late-currentness' ? 'CURRENTNESS' : 'DURABLE_WRITE_FAILED' }, expression: null });
  assert.equal(calls, 1); assert.equal(completed, fault === 'before-write' ? 0 : 1);
  assert.deepEqual(f.instance.reconcileReceipt('rate-fault'), { kind: 'UNCHANGED',
    receipt: { state: fault === 'before-write' ? 'unknown' : 'completed_no_output', reserved: true, deliveryId: null } });
  noSpeech(f); await noPublicText(f);
});

test('REST/SILENT complete quietly; THINK/RECALL/ACT have no executor, and invalid syntax remains INVALID_DECISION', async t => {
  const f = await fixture(t);
  for (const option of ['REST', 'SILENT', 'THINK', 'RECALL', 'ACT']) {
    const result = await f.capture('nonpublic-' + option, 8, option);
    assert.deepEqual(result, { nativeResult: ['REST', 'SILENT'].includes(option)
      ? { kind: 'SELECTED', cycleId: 'nonpublic-' + option, option, delivery: null }
      : { kind: 'REFUSED', cycleId: 'nonpublic-' + option, option, code: 'NO_BOUND_ACTION' }, expression: null });
    assert.deepEqual(f.instance.reconcileReceipt('nonpublic-' + option), { kind: 'UNCHANGED',
      receipt: { state: 'completed_no_output', reserved: true, deliveryId: null } });
  }
  f.raw.answer('{"version":3,"option":"SPEAK","text":"Synthetic missing rate."}');
  assert.deepEqual(await f.facade.considerSevenWithBodyRate(f.request('bad-wire')),
    { nativeResult: { kind: 'UNKNOWN', cycleId: 'bad-wire', code: 'INVALID_DECISION' }, expression: null });
  await f.idle(); noSpeech(f); await noPublicText(f);
});

test('old consumed IDs are classified before any new Body or selection access', async t => {
  const f = await fixture(t); await f.capture('consumed-rate', 8, 'SILENT');
  const samples = f.body.samples(); f.body.owner.close(); let touched = 0;
  const trap = () => { touched++; throw new Error('OLD_SELECTION_MUST_NOT_BE_READ'); };
  const selection = new Proxy({}, { get: trap, getPrototypeOf: trap, ownKeys: trap });
  for (const requestId of ['enter', 'consumed-rate']) assert.deepEqual(
    await f.facade.considerSevenWithBodyRate({ requestId, selection } as RateRequest),
    { nativeResult: { kind: 'NOT_STARTED', code: 'INTERACTION_TERMINATED' }, expression: null });
  assert.equal(touched, 0); assert.equal(f.body.samples(), samples); assert.equal(f.raw.calls.length, 2); noSpeech(f);
});

for (const missing of ['reference', 'connection', 'disclosure'] as const) test(`missing ${missing} cannot issue a rate expression from provisional projection`, async t => {
  const f = await fixture(t, { empty: missing === 'reference', connected: missing !== 'connection',
    disclosure: missing === 'disclosure' ? 'NONE' : 'BOUND_ROUTE' });
  const result = await f.capture(); assert.equal(result.expression, null); noSpeech(f);
  if (missing === 'reference') {
    assert.equal(result.nativeResult.kind, 'SELECTED');
    assert.equal((await f.stream!.next('PUBLIC_TEXT')).text, 'Synthetic bounded rate expression.');
  } else if (missing === 'connection') {
    assert.equal(result.nativeResult.kind, 'SELECTED');
    if (result.nativeResult.kind === 'SELECTED') assert.equal(result.nativeResult.delivery?.kind, 'NOT_SENT');
  } else await noPublicText(f);
});

test('native retained text remains factual when the issuance receipt callback lowers the allowed rate', async t => {
  const original = AnchoredVault.prototype.requestReceipt;
  let hits = 0, invalidate = () => {};
  t.mock.method(AnchoredVault.prototype, 'requestReceipt', function(this: AnchoredVault, id: string) {
    const result = original.call(this, id);
    if (id === 'retained-rate' && result?.state === 'taken' && hits === 0) { hits++; invalidate(); }
    return result;
  });
  const f = await fixture(t, { bodyValue: 30 }); invalidate = () => { f.body.publish(80); };
  const result = await f.capture('retained-rate');
  assert.equal(hits, 1); assert.equal(result.expression, null); noSpeech(f);
  const frame = await f.stream!.next('PUBLIC_TEXT'); assert.equal(frame.text, 'Synthetic bounded rate expression.');
  assert.deepEqual(f.instance.reconcileReceipt('retained-rate'), { kind: 'UNCHANGED',
    receipt: { state: 'taken', reserved: true, deliveryId: frame.operationId } });
  f.body.publish(30);
  assert.throws(() => f.facade.submitCommittedSpeech({ profile: fullProfile(8) } as unknown as CommittedPublicExpression),
    speechCode('INVALID_OR_CONSUMED_EXPRESSION'));
  assert.equal(f.raw.calls.length, 2); noSpeech(f);
});

test('a lower ceiling after the native taken write prevents retention without undoing the consumed attempt', async t => {
  const original = AnchoredVault.prototype.terminal;
  let hits = 0, invalidate = () => {};
  t.mock.method(AnchoredVault.prototype, 'terminal', function(this: AnchoredVault, ...args: Parameters<AnchoredVault['terminal']>) {
    const result = original.apply(this, args);
    if (args[0] === 'before-retain' && args[1] === 'taken') { hits++; invalidate(); }
    return result;
  });
  const f = await fixture(t, { bodyValue: 30 }); invalidate = () => { f.body.publish(80); };
  const result = await f.capture('before-retain'); assert.equal(hits, 1); assert.equal(result.expression, null);
  // Preserve the original native OUTPUT classification; the observable effect and receipt are checked below.
  const receipt = f.instance.reconcileReceipt('before-retain');
  assert.equal(receipt.kind, 'UNCHANGED');
  if (receipt.kind === 'UNCHANGED') { assert.equal(receipt.receipt?.state, 'unknown'); assert.equal(receipt.receipt?.reserved, true); }
  noSpeech(f); await noPublicText(f);
});

test('same JSON and foreign handles cannot sign a profile; any new consider retires the previous unconsumed slot', async t => {
  const a = await fixture(t), b = await fixture(t), first = await a.capture(), foreign = await b.capture();
  assert(first.expression && foreign.expression);
  for (const value of [{}, JSON.parse(JSON.stringify(first.expression)), { profile: fullProfile(2) }, foreign.expression])
    assert.throws(() => a.facade.submitCommittedSpeech(value as CommittedPublicExpression), speechCode('INVALID_OR_CONSUMED_EXPRESSION'));
  const invalid = { ...a.request('retire-slot'), desiredRate: 2 } as RateRequest;
  assert.deepEqual(await a.facade.considerSevenWithBodyRate(invalid),
    { nativeResult: { kind: 'NOT_STARTED', code: 'INVALID_REQUEST' }, expression: null });
  assert.throws(() => a.facade.submitCommittedSpeech(first.expression!), speechCode('INVALID_OR_CONSUMED_EXPRESSION'));
  noSpeech(a); noSpeech(b); assert.equal(a.raw.calls.length, 2);
});

for (const boundary of ['unknown-reading', 'source-epoch', 'owner-close', 'pws-revoke', 'pause-resume'] as const)
  test(`${boundary} invalidates an issued proof despite unchanged public handle data`, async t => {
    const f = await fixture(t), result = await f.capture(); assert(result.expression);
    if (boundary === 'unknown-reading') f.body.publish('sensor-error');
    else if (boundary === 'source-epoch') f.body.owner.bindSource(f.body.source);
    else if (boundary === 'owner-close') f.body.owner.close();
    else if (boundary === 'pws-revoke') f.revoke();
    else { f.instance.pause(); f.instance.resume(); }
    assert.throws(() => f.facade.submitCommittedSpeech(result.expression!),
      speechCode(boundary === 'pause-resume' || boundary === 'pws-revoke' ? 'INVALID_OR_CONSUMED_EXPRESSION' : 'NATIVE_EXPRESSION_STALE'));
    if (boundary === 'unknown-reading') f.body.publish(80);
    assert.throws(() => f.facade.submitCommittedSpeech(result.expression!), speechCode('INVALID_OR_CONSUMED_EXPRESSION'));
    noSpeech(f); assert.equal(f.raw.calls.length, 2);
  });

test('the speech clock callback cannot replace a sealed rate between native currentness and prepare/acquire', async t => {
  let armed = false, hits = 0;
  const f = await fixture(t, { bodyValue: 30, customize(s, body) {
    Object.assign(s.config, { ports: { ...s.config.ports, now: () => {
      if (armed) { armed = false; hits++; body.publish(80); }
      return 1_000_000;
    } } });
  } });
  const result = await f.capture(); assert(result.expression); armed = true;
  assert.throws(() => f.facade.submitCommittedSpeech(result.expression!), speechCode('NATIVE_EXPRESSION_STALE'));
  assert.equal(hits, 1); noSpeech(f);
  assert.throws(() => f.facade.submitCommittedSpeech(result.expression!), speechCode('INVALID_OR_CONSUMED_EXPRESSION'));
});

test('Body currentness callback reentry consumes the original slot and cannot open a new rate cycle', async t => {
  const f = await fixture(t), result = await f.capture(); assert(result.expression);
  let hits = 0, error: unknown, nested: Promise<void> | undefined;
  const next = f.request('reentrant-rate');
  f.body.onSample(() => {
    if (hits) return;
    hits++;
    nested = f.facade.considerSevenWithBodyRate(next).then(() => {}, value => { error = value; });
  });
  assert.throws(() => f.facade.submitCommittedSpeech(result.expression!), speechCode('NATIVE_EXPRESSION_STALE'));
  await nested; f.body.onSample();
  assert.equal(hits, 1); assert(speechCode('REENTRANT_SPEECH_BRIDGE')(error));
  assert.equal(f.raw.calls.length, 2); noSpeech(f);
  assert.throws(() => f.facade.submitCommittedSpeech(result.expression!), speechCode('INVALID_OR_CONSUMED_EXPRESSION'));
});

for (const boundary of ['acquire', 'claim'] as const) test(`a late ${boundary} returns its actual resource for cleanup after the original Body proof expires`, async t => {
  let finish!: () => void, returned: OutputLease | null = null, claims = 0;
  const barrier = new Promise<void>(resolve => { finish = resolve; });
  const f = await fixture(t, { customize(s) {
    const acquire = s.authority.output.acquire;
    s.authority.output.acquire = async input => {
      returned = await acquire(input);
      if (boundary === 'acquire') await barrier;
      return returned;
    };
    if (boundary === 'claim') s.authority.claimHook = async () => { claims++; await barrier; return { status: 'claimed' }; };
  } });
  const captured = await f.capture(); assert(captured.expression);
  const operation = f.facade.submitCommittedSpeech(captured.expression);
  try {
    await until(() => returned !== null && (boundary === 'acquire' || claims === 1));
    f.body.publish(80, 109); f.body.time.advanceTo(110); finish();
    assert.equal((await operation.result).outcome, 'cancelled_before_dispatch');
    await until(() => f.speech.authority.releases === 1);
    assert.deepEqual(f.speech.released, [returned]); assert.equal(f.speech.authority.leases.size, 0);
    assert.equal(f.speech.acquisitions(), 1); assert.equal(f.speech.authority.claimCalls, boundary === 'claim' ? 1 : 0);
    assert.equal(f.speech.backend.workers.length, 0); assert.equal(f.raw.calls.length, 2);
    assert.throws(() => f.facade.submitCommittedSpeech(captured.expression!), speechCode('INVALID_OR_CONSUMED_EXPRESSION'));
  } finally { finish(); }
});

for (const boundary of ['backend-start', 'ready-getter', 'gate-before-dispatch', 'lease-before-dispatch'] as const)
  test(`${boundary} cannot dispatch a newly disallowed rate and cannot lose the owned worker`, async t => {
    let armed = false, hits = 0;
    const f = await fixture(t, { bodyValue: 30, customize(s, body) {
      const drop = () => { if (armed) { armed = false; hits++; body.publish(80); } };
      s.backend.autoReady = false;
      s.backend.startHook = worker => {
        if (boundary === 'backend-start') drop();
        if (boundary === 'ready-getter') {
          const ready = worker.ready;
          Object.defineProperty(worker, 'ready', { get() { drop(); return ready; } });
        }
      };
      if (boundary === 'gate-before-dispatch') s.gate.hook = drop;
      if (boundary === 'lease-before-dispatch') {
        const current = s.authority.output.isCurrent;
        s.authority.output.isCurrent = lease => { const result = current(lease); drop(); return result; };
      }
    } });
    const captured = await f.capture(); assert(captured.expression);
    armed = boundary === 'backend-start' || boundary === 'ready-getter';
    const operation = f.facade.submitCommittedSpeech(captured.expression);
    await until(() => f.speech.backend.workers.length === 1);
    const worker = f.speech.backend.workers[0]!;
    if (boundary === 'gate-before-dispatch' || boundary === 'lease-before-dispatch') armed = true;
    worker.makeReady();
    assert.equal((await operation.result).outcome, 'cancelled_before_dispatch');
    await until(() => f.speech.authority.releases === 1);
    assert.equal(hits, 1); assert.equal(worker.dispatches.length, 0); assert.equal(worker.stops, 1);
    assert.equal(f.speech.released[0], worker.token.lease); assert.equal(f.speech.authority.leases.size, 0);
    assert.equal(f.speech.authority.claimCalls, 1); assert.equal(f.speech.acquisitions(), 1);
  });

test('speech dispatch expiry is an independent AND even while the original Body capture is current', async t => {
  const f = await fixture(t, { customize(s) { s.backend.autoReady = false; } });
  const captured = await f.capture(); assert(captured.expression);
  const operation = f.facade.submitCommittedSpeech(captured.expression);
  await until(() => f.speech.backend.workers.length === 1);
  f.speech.advanceSpeechTo(1_020_000); f.speech.backend.workers[0]!.makeReady();
  assert.equal((await operation.result).outcome, 'cancelled_before_dispatch');
  assert.equal(f.body.time.read(), 10); assert.equal(f.body.owner.snapshot().channels[0]!.validity, 'VALID_AT_AS_OF');
  assert.equal(f.speech.backend.workers[0]!.dispatches.length, 0);
  await until(() => f.speech.authority.releases === 1);
});

test('all pending callbackful proofs finish before any pure tail; later recovery cannot revive the earlier proof', async t => {
  const original = AnchoredVault.prototype.requestReceipt;
  let armed = false, dropped = 0, recovered = 0, drop = () => {}, recover = () => {};
  t.mock.method(AnchoredVault.prototype, 'requestReceipt', function(this: AnchoredVault, id: string) {
    const result = original.call(this, id);
    if (armed && id === 'pending-second' && result?.state === 'taken') { armed = false; dropped++; drop(); }
    return result;
  });
  const f = await fixture(t, { bodyValue: 30, customize(s) {
    s.backend.autoReady = false;
    Object.assign(s.config, { ports: { ...s.config.ports, now: () => {
      // The original clock still serves cleanup. Recovery here occurs only AFTER checkAll's
      // first pass. Interleaving current()/timeCurrent() per item would miss the lower ceiling.
      if (dropped && !recovered) { recovered++; recover(); }
      return 1_000_000;
    } } });
  } });
  drop = () => { f.body.publish(80); }; recover = () => { f.body.publish(30); };
  const first = await f.capture('pending-first', 8); assert(first.expression);
  const active = f.facade.submitCommittedSpeech(first.expression);
  await until(() => f.speech.backend.workers.length === 1);
  const worker = f.speech.backend.workers[0]!;
  const second = await f.capture('pending-second', 2); assert(second.expression);
  const queued = f.facade.submitCommittedSpeech(second.expression);
  assert.equal(queued.snapshot().phase, 'queued'); assert.equal(worker.dispatches.length, 0);
  armed = true; worker.makeReady();
  await until(() => active.snapshot().outcome !== null || worker.dispatches.length > 0);
  // Settle a concrete regression witness as well; no leaked synthetic worker masks a failure.
  if (worker.dispatches.length) worker.complete();
  assert.equal((await active.result).outcome, 'cancelled_before_dispatch');
  assert.equal((await queued.result).outcome, 'cancelled_before_dispatch');
  await until(() => f.speech.authority.releases === 1);
  assert.equal(dropped, 1); assert.equal(recovered, 1); assert.equal(f.body.owner.snapshot().channels[0]!.raw, 30);
  assert.equal(worker.dispatches.length, 0); assert.equal(f.speech.backend.workers.length, 1);
  assert.equal(f.speech.acquisitions(), 1); assert.equal(f.speech.authority.claimCalls, 1); assert.equal(f.raw.calls.length, 3);
});

test('CLAIM_UNKNOWN consumes the expression once without inventing an available fallback or another effect', async t => {
  const f = await fixture(t), result = await f.capture(); assert(result.expression);
  f.speech.authority.claimHook = async () => ({ status: 'unknown' });
  const operation = f.facade.submitCommittedSpeech(result.expression), terminal = await operation.result;
  assert.equal(terminal.outcome, 'failed_before_dispatch'); assert.equal(terminal.code, 'CLAIM_UNKNOWN');
  await until(() => f.speech.authority.releases === 1);
  assert.throws(() => f.facade.submitCommittedSpeech(result.expression!), speechCode('INVALID_OR_CONSUMED_EXPRESSION'));
  assert.equal(f.speech.authority.claimCalls, 1); assert.equal(f.speech.acquisitions(), 1); assert.equal(f.speech.backend.workers.length, 0);
  assert.equal(f.raw.calls.length, 2);
});

test('an ignored-abort raw hold remains UNKNOWN and physically busy; its consumed ID never replays', async t => {
  const f = await fixture(t), request = f.request('raw-held');
  // Capture the selection while idle: f.request() calls select(), which itself rejects a physical hold.
  const whileHeld = { requestId: 'new-while-held', selection: request.selection };
  const held = f.raw.hold(rateWire()), pending = f.facade.considerSevenWithBodyRate(request);
  try {
    await until(() => f.raw.calls.length === 2); assert.equal(f.raw.gates[1], true); f.instance.pause();
    const result = await pending; assert.equal(result.nativeResult.kind, 'UNKNOWN'); assert.equal(result.expression, null);
    f.instance.resume(); assert.equal(f.instance.snapshot().live.actualPending, true);
    const heldSamples = f.body.samples();
    assert.deepEqual(await f.facade.considerSevenWithBodyRate(whileHeld),
      { nativeResult: { kind: 'NOT_STARTED', code: 'BUSY' }, expression: null });
    assert.equal(f.instance.snapshot().live.actualPending, true);
    assert.equal(f.body.samples(), heldSamples); assert.equal(f.raw.calls.length, 2);
    held.release(); await f.idle(); const count = f.body.samples();
    assert.equal(f.instance.snapshot().live.actualPending, false);
    assert.equal(f.instance.snapshot().live.state, 'AWAY');
    assert.deepEqual(f.instance.reconcileReceipt('raw-held'), { kind: 'UNCHANGED',
      receipt: { state: 'unknown', reserved: true, deliveryId: null } });
    let selectionReads = 0;
    const trap = () => { selectionReads++; throw new Error('HELD_SELECTION_MUST_NOT_BE_READ'); };
    const oldRequest = { requestId: 'raw-held', selection: new Proxy({}, { get: trap, getPrototypeOf: trap, ownKeys: trap }) } as RateRequest;
    assert.deepEqual(await f.facade.considerSevenWithBodyRate(oldRequest),
      { nativeResult: { kind: 'NOT_STARTED', code: 'NOT_PARTICIPATING' }, expression: null });
    assert.equal(selectionReads, 0); assert.equal(f.body.samples(), count); assert.equal(f.raw.calls.length, 2);

    // resume() restores AWAY. Only this fresh ordinary ENTER accounts for the third raw call.
    f.raw.answer(decision('ENTER'));
    assert.deepEqual(await f.instance.consider(f.request('after-hold-enter')),
      { kind: 'DECIDED', cycleId: 'after-hold-enter', choice: 'ENTER', delivery: null });
    await f.idle(); assert.equal(f.instance.snapshot().live.state, 'PARTICIPATING');
    assert.equal(f.raw.calls.length, 3); assert.equal(f.raw.gates[2], true); assert.equal(f.body.samples(), count);
    const enterMessages = JSON.parse(f.raw.calls[2]!.messages) as Array<{ role: string; content: string }>;
    assert.deepEqual(JSON.parse(enterMessages.find(message => message.role === 'user')!.content),
      { version: 1, purpose: 'live-participation-choice', cycleId: 'after-hold-enter', mode: 'AWAY', input: null });
    assert.deepEqual(await f.facade.considerSevenWithBodyRate(oldRequest),
      { nativeResult: { kind: 'NOT_STARTED', code: 'INTERACTION_TERMINATED' }, expression: null });
    assert.deepEqual(f.instance.reconcileReceipt('raw-held'), { kind: 'UNCHANGED',
      receipt: { state: 'unknown', reserved: true, deliveryId: null } });
    assert.equal(selectionReads, 0); assert.equal(f.body.samples(), count); assert.equal(f.raw.calls.length, 3);
    noSpeech(f); await noPublicText(f);
  } finally { if (f.raw.gates[1] === true) held.release(); }
});

test('post-dispatch UNKNOWN preserves the original physical lease hold and no rate recovery replays speech', async t => {
  const f = await fixture(t), captured = await f.capture(); assert(captured.expression);
  const operation = f.facade.submitCommittedSpeech(captured.expression), worker = await dispatched(f);
  worker.stopSettles = false;
  worker.exit({ workerExited: false, protocolFault: true });
  assert.equal((await operation.result).outcome, 'unknown_after_dispatch');
  assert.equal(f.speech.authority.releases, 0); assert.equal(f.speech.authority.leases.size, 1);
  assert.equal([...f.speech.authority.leases.values()][0]!.blocked, true);
  f.body.publish(30);
  assert.throws(() => f.facade.submitCommittedSpeech(captured.expression!), speechCode('INVALID_OR_CONSUMED_EXPRESSION'));
  await f.instance.close();
  assert.equal(f.speech.authority.releases, 0); assert.equal(f.speech.authority.claimCalls, 1);
  assert.equal(f.speech.acquisitions(), 1); assert.equal(f.speech.backend.workers.length, 1); assert.equal(worker.dispatches.length, 1);
});
