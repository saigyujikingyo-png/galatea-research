import assert from 'node:assert/strict';
import { test } from 'node:test';
import type { TestContext } from 'node:test';
import { generateKeySet } from '../src/anchored-codec.ts';
import { BodyStateOwner } from '../src/body-state.ts';
import type { BodyChannel } from '../src/body-state.ts';
import type { BodyChoiceContextConfig } from '../src/body-choice-context.ts';
import { createManualLiveChoiceClock } from '../src/passive-time.ts';
import { approveTextInstanceMemory } from '../src/text-instance-memory-flow.ts';
import { launchTextInstance } from '../src/text-instance-launcher.ts';
import type { TextInstance, TextInstanceCommittedSpeechConfig } from '../src/text-instance-launcher.ts';
import { canonicalSpeech, SpeechError, speechHash } from '../src/speech-contract.ts';
import type { SpeechPlan, SpeechProfile } from '../src/speech-contract.ts';
import { MemoryStore } from '../src/store.ts';
import { admission, configFor, decision, emptySlots, freePort, provision, scriptedRaw, tempRoot, until } from './fixtures/text-instance-launcher-child.ts';
import { login, tlsClient } from './fixtures/text-instance-inbox-wiring.ts';
import { FakeAuthority, FakeBackend, FakeGate, profile } from './fixtures/speech-synthetic.ts';

// Written for manual execution after the separately authored V3 codec is integrated.
// Native anchored retention and TLS; synthetic text, Body readings, speech authority and backend.
// No claim of model preference quality, physical playback or device acceptance.
async function rateFixture(t: TestContext, noProfile = false) {
  const root = tempRoot();
  t.diagnostic('BODY_RATE_SYNTHETIC_EVIDENCE_RETAINED=' + root);
  provision(root);
  const memory = admission(), keys = generateKeySet(), raw = scriptedRaw(), instances: TextInstance[] = [];
  t.after(async () => { for (const instance of instances) await instance.close(); memory.close(); });
  const seed = await launchTextInstance(configFor({ root, keys, raw: raw.raw, memory,
    port: await freePort(), mode: 'create', scopeId: null }));
  instances.push(seed);
  const nativeId = 'body-rate-source', exactText = 'Synthetic published evidence for the native rate choice.';
  const sourceRef = seed.admitSelected({ nativeId, exactText });
  const publication = approveTextInstanceMemory(seed, { nativeId, sourceRef, exactText }, { query: exactText, limit: 4 });
  assert.equal(publication.kind, 'PUBLISHED_REFERENCE');
  if (publication.kind !== 'PUBLISHED_REFERENCE') throw new Error('PUBLISHED_REFERENCE_REQUIRED');
  const ref = publication.memoryRef, scopeId = seed.descriptor.scopeId;
  await seed.close();

  let bodyReads = 0, sequence = 0, speechClockReads = 0, bodyHook: (() => void) | undefined;
  const time = createManualLiveChoiceClock(10, () => { bodyReads++; bodyHook?.(); });
  const channel: BodyChannel = Object.freeze({ id: 'synthetic-temperature', unit: 'degC', calibrationVersion: 'rate-v1',
    low: 0, high: 100, fastTauMs: 10, slowTauMs: 20, maxAgeMs: 100 });
  const owner = new BodyStateOwner({ deviceId: 'synthetic-device', clockDomain: 'body-rate-monotonic',
    clock: time.read, channels: [channel] });
  t.after(() => owner.close());
  const source = { sourceId: 'synthetic-temperature-source', bootId: 'synthetic-boot' }, publisher = owner.bindSource(source);
  const publish = (value: number) => publisher.ingest({ ...source, sequence: ++sequence, observedAtMs: time.read(),
    readings: [{ channelId: channel.id, kind: 'value', value }] });
  publish(80);
  const snapshot = owner.snapshot();
  const bodyChoice: BodyChoiceContextConfig = { purpose: 'BODY_OBSERVATION_FOR_EXPLICIT_CHOICE', owner, channel, clock: time.sample,
    expected: { ownerEpoch: snapshot.ownerEpoch, deviceId: snapshot.deviceId, clockDomain: snapshot.clockDomain,
      sourceId: source.sourceId, bootId: source.bootId, sourceEpoch: snapshot.source!.epoch } };
  const approved: SpeechProfile[] = [profile, Object.freeze({ ...profile, rate: 1 }), Object.freeze({ ...profile, rate: 4 })];
  const authority = new FakeAuthority(), backend = new FakeBackend(), gate = new FakeGate(), plans: SpeechPlan[] = [];
  backend.capabilities = Object.freeze({ ...backend.capabilities, profiles: Object.freeze(approved) });
  const originalStart = backend.start.bind(backend);
  backend.start = (plan, token, receive) => { plans.push(plan); return originalStart(plan, token, receive); };
  const committedSpeech: TextInstanceCommittedSpeechConfig = { mode: 'synthetic-test',
    ports: { backend, authority, gate, sink: { forward() {} }, controllerBindingId: 'synthetic-body-rate-controller',
      now: () => { speechClockReads++; return performance.now(); } },
    fixed: { effectNamespaceId: 'synthetic-body-rate-once', hostId: 'synthetic-host', hostGeneration: 0,
      permissionId: 'synthetic-voice-permission', permissionEpoch: 0, contextRevision: 0,
      profile, dispatchWithinMs: 20_000, maxUtteranceMs: 5000 },
    bodyRate: { profiles: approved, bands: noProfile ? [{ upTo: 100, maxRate: -1 }]
      : [{ upTo: 50, maxRate: 4 }, { upTo: 100, maxRate: 1 }] } };
  const port = await freePort();
  const instance = await launchTextInstance({ ...configFor({ root, keys, raw: raw.raw, memory, port,
    mode: 'open', scopeId, refs: [ref], disclosure: 'BOUND_ROUTE' }), bodyChoice, committedSpeech });
  instances.push(instance);
  assert(instance.committedSpeech);
  const speech = instance.committedSpeech;
  // The original receipt context must observe a fresh host, before ENTER or any selection/cycle.
  const receiptContext = noProfile ? instance.openReceiptContext() : null;
  t.after(() => receiptContext?.close());
  const request = (requestId: string) => ({ requestId, selection: instance.select({ ...emptySlots(), goal: ref }) });
  raw.answer(decision('ENTER'));
  assert.equal((await instance.consider(request('enter'))).kind, 'DECIDED');
  await until(() => !instance.snapshot().live.actualPending);
  assert.equal(bodyReads, 0, 'configuration and the old entry do not sample Body');
  if (receiptContext) {
    const entered = receiptContext.read();
    assert.equal(entered.kind, 'AVAILABLE');
    if (entered.kind !== 'AVAILABLE') throw new Error('ENTER_RECEIPT_CONTEXT_REQUIRED');
    assert.equal(entered.entries.length, 1); assert.equal(entered.entries[0]!.ordinal, 1);
    assert.equal(entered.entries[0]!.choice, 'ENTER'); assert.equal(entered.evicted, 0);
  }
  const client = tlsClient(t, port), session = await login(client, () => instance.issuePairingCode());
  const stream = await client.events(session), ready = await stream.next('READY');
  return { instance, speech, request, raw, stream, ready, time, publish, authority, backend, plans, approved,
    scopeId, ref, receiptContext, samples: () => bodyReads, speechSamples: () => speechClockReads,
    onBodySample(hook: (() => void) | undefined) { bodyHook = hook; } };
}

test('Body V3 retained expression survives normal cycle discard and uses its sealed rate once', async t => {
  const { instance, speech, request, raw, stream, ready, time, publish, authority, backend, plans, approved,
    scopeId, ref, samples } = await rateFixture(t);
  const text = 'Synthetic body-bounded expression.';
  raw.answer(JSON.stringify({ version: 3, option: 'SPEAK', text, desiredRate: 4 }));
  const result = await speech.considerSevenWithBodyRate(request('rate-choice'));
  // This await observes the real returned result after Host finally/discard/current=null.
  await until(() => !instance.snapshot().live.actualPending);
  assert.equal(result.nativeResult.kind, 'SELECTED');
  assert(result.expression, 'only actual retained text may mint the original opaque handle');
  assert.deepEqual(Reflect.ownKeys(result.expression), []);
  const frame = await stream.next('PUBLIC_TEXT');
  assert.equal(frame.text, text);
  assert.deepEqual(instance.reconcileReceipt('rate-choice'), { kind: 'UNCHANGED',
    receipt: { state: 'taken', reserved: true, deliveryId: frame.operationId } });
  assert.equal(authority.claimCalls, 0); assert.equal(backend.workers.length, 0);
  assert.equal(raw.calls.length, 2); assert(samples() > 0);
  const messages = JSON.parse(raw.calls[1]!.messages) as Array<{ role: string; content: string }>;
  const objects = messages.filter(m => m.role === 'user').map(m => JSON.parse(m.content) as Record<string, unknown>);
  const envelope = objects.find(value => value.purpose === 'cognitive-seven-rate');
  assert.deepEqual(envelope, { version: 3, purpose: 'cognitive-seven-rate', cycleId: 'rate-choice', mode: 'PARTICIPATING', input: null });
  const observations = objects.filter(value => value.purpose === 'body-observation-for-explicit-choice');
  assert.equal(observations.length, 1);
  assert.equal(observations[0]!.raw, 80); assert.equal(observations[0]!.expiresAtMs, 110);

  // A newer, cooler sample allows rate 4, but must not replace the previously chosen rate 1.
  time.advanceTo(20); publish(20);
  const operation = speech.submitCommittedSpeech(result.expression);
  await until(() => backend.workers.some(worker => worker.dispatches.length !== 0));
  const worker = backend.workers[0]!;
  assert.deepEqual(worker.dispatches, [text]); assert.equal(plans.length, 1);
  const plan = plans[0]!;
  assert.equal(canonicalSpeech(plan.profile), canonicalSpeech(approved[1]));
  assert.equal(plan.speechIntentId, 'rate-choice'); assert.equal(plan.turnId, frame.operationId);
  assert.equal(plan.sessionId, ready.roomEpoch); assert.equal(plan.binding.scopeId, scopeId);
  assert.deepEqual(plan.sourceRefs, [ref]); assert.equal(plan.expression.sha256, speechHash(text));
  assert.equal(authority.claimCalls, 1); assert.equal(raw.calls.length, 2);
  worker.complete();
  assert.equal((await operation.result).outcome, 'backend_completed_reported');
  await until(() => authority.releases === 1);
  assert.throws(() => speech.submitCommittedSpeech(result.expression!),
    (error: unknown) => error instanceof SpeechError && error.code === 'INVALID_OR_CONSUMED_EXPRESSION');
  assert.equal(plans.length, 1);
});

test('Body V3 no-profile result remains readable through the original durable receipt context', async t => {
  const f = await rateFixture(t, true);
  f.raw.answer(JSON.stringify({ version: 3, option: 'SPEAK', text: 'Synthetic refused rate expression.', desiredRate: 4 }));
  const result = await f.speech.considerSevenWithBodyRate(f.request('rate-unavailable'));
  await until(() => !f.instance.snapshot().live.actualPending);
  assert.deepEqual(result, { nativeResult: { kind: 'REFUSED', cycleId: 'rate-unavailable', option: 'SPEAK',
    code: 'BODY_RATE_UNAVAILABLE' }, expression: null });
  assert.deepEqual(f.instance.reconcileReceipt('rate-unavailable'), { kind: 'UNCHANGED',
    receipt: { state: 'completed_no_output', reserved: true, deliveryId: null } });
  const view = f.receiptContext!.read();
  assert.equal(view.kind, 'AVAILABLE');
  if (view.kind !== 'AVAILABLE') throw new Error('NATIVE_RECEIPT_CONTEXT_REQUIRED');
  const entry = view.entries.at(-1)!;
  // The native anchored context retains exactly one entry; ENTER is evicted, not replayed.
  assert.equal(view.entries.length, 1); assert.equal(entry.ordinal, 2);
  assert.equal(view.scanned, 1); assert.equal(view.omitted, 0); assert.equal(view.evicted, 1);
  assert.equal(entry.mode, 'PARTICIPATING'); assert.equal(entry.input, 'NOT_TAKEN');
  assert.equal(entry.selection, 'REFUSED'); assert.equal(entry.option, 'SPEAK');
  assert.equal(entry.refusalCode, 'BODY_RATE_UNAVAILABLE'); assert.equal(entry.unknownCode, null);
  assert.equal(entry.offer, 'NOT_APPLICABLE'); assert.equal(entry.durableState, 'completed_no_output');
  assert.equal(entry.reserved, true); assert.equal(entry.physicalSettlement, 'NOT_EXPOSED');
  assert.equal(f.raw.calls.length, 2); assert.equal(f.plans.length, 0);
  assert.equal(f.authority.claimCalls, 0); assert.equal(f.backend.workers.length, 0);
});

test('an issued expression rereads its native source after the ordinary Body callback revokes it', async t => {
  const originalRead = MemoryStore.prototype.retrievalSnapshotForRun;
  const originalRevoke = MemoryStore.prototype.revoke;
  let actualStore: MemoryStore | undefined;
  t.mock.method(MemoryStore.prototype, 'retrievalSnapshotForRun', function(this: MemoryStore,
    ...args: Parameters<MemoryStore['retrievalSnapshotForRun']>) {
    const result = originalRead.apply(this, args); actualStore = this; return result;
  });
  const f = await rateFixture(t);
  f.raw.answer(JSON.stringify({ version: 3, option: 'SPEAK', text: 'Synthetic source-currentness boundary.', desiredRate: 4 }));
  const result = await f.speech.considerSevenWithBodyRate(f.request('rate-source-revoke'));
  await until(() => !f.instance.snapshot().live.actualPending);
  assert(result.expression); assert(actualStore);
  const store = actualStore, epoch = store.scope(f.scopeId), beforeSpeechClock = f.speechSamples();
  let revoked = false;
  f.onBodySample(() => {
    if (revoked) return;
    // Real native mutation, without the launcher's own close/fence wrapper masking the stale proof.
    originalRevoke.call(store, epoch, f.ref); revoked = true;
  });
  assert.throws(() => f.speech.submitCommittedSpeech(result.expression!),
    (error: unknown) => error instanceof SpeechError && error.code === 'NATIVE_EXPRESSION_STALE');
  f.onBodySample(undefined);
  assert.equal(revoked, true); assert(store.scope(f.scopeId).runtimeEpoch > epoch.runtimeEpoch);
  // Refusal must finish in this very native check, before the following speech-clock callback.
  // A later source reread cannot retroactively fix a returned success.
  assert.equal(f.speechSamples(), beforeSpeechClock);
  assert.equal(f.plans.length, 0); assert.equal(f.authority.claimCalls, 0); assert.equal(f.backend.workers.length, 0);
  assert.throws(() => f.speech.submitCommittedSpeech(result.expression!),
    (error: unknown) => error instanceof SpeechError && error.code === 'INVALID_OR_CONSUMED_EXPRESSION');
});
