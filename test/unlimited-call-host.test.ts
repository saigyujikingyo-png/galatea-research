import assert from 'node:assert/strict';
import test from 'node:test';
import { mkdtempSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { generateKeySet } from '../src/anchored-codec.ts';
import { AnchoredVault } from '../src/anchored-vault.ts';
import { LocalSqliteAuthority } from '../src/local-sqlite-authority.ts';
import { createAnchoredLiveChoiceWorker, createAnchoredPublishedMemoryLiveDeliveryHost } from '../src/anchored-published-memory-live-choice-host.ts';
import { createNativeCognitiveSelf } from '../src/native-cognitive-self.ts';
import { createManualLiveChoiceClock } from '../src/passive-time.ts';
import { MODEL_ONLY_DECISION_POLICY } from '../src/cognitive-decision-policy.ts';
import { DECISION_OPTIONS } from '../src/cognitive-decision-codec.ts';
import type { TestContext } from 'node:test';
import { InteractionResources, RequestBudget } from '../src/interaction.ts';
import { createChatHttpService } from '../src/chat-http-service.ts';
import { createLiveChoiceHost } from '../src/live-choice-host.ts';
import { readNativeBudgetView, isCurrentNativeBudgetView } from '../src/native-budget-view.ts';
import { chooseCognitiveEffort } from '../src/cognitive-effort-core.ts';
import type { CognitiveEffortModel } from '../src/cognitive-effort-core.ts';
import { admission, decision, scriptedRaw, until } from './fixtures/text-instance-launcher-child.ts';

const unlimited = Object.freeze({ total: null, hourly: null, daily: null });
const none = { scope: 'native-4' as const, supportScore: null, margin: null, disagreement: null,
  coverage: null, sourceFreshness: null, hasEligibleHit: false };
// Hand-declared numerical fixture, no fitting or real-model claim.
const response = (v: number) => ({ coefficients: [v, ...Array<number>(16).fill(0)], scale: 1 });
const effort: CognitiveEffortModel = { version: 'cognitive-effort-paired-v1',
  confidence: { schema: 'memory-confidence-query-v1', scope: 'native-4', centers: [0,0,0,0,0],
    coefficients: null, trainingFamilies: [], labeledRows: 0, unknownLabels: 0 },
  loss: { unsupported: 1, abstain: .25 }, trainingFamilies: [],
  arms: [{ arm: { id: 'synthetic-one-call', action: 'recheck', effort: 'low', maxTokens: 64, maxCalls: 1 },
    gain: response(.2), costs: { calls: response(1), tokens: response(1), latencyMs: response(1) },
    pairs: 1, identifiedPairs: 1, costCounts: { calls: 1, tokens: 1, latencyMs: 1 } }] };
const prices = { calls: 0, tokens: 0, latencyMs: 0 };
function hostFixture(t: TestContext, initialTotal = 0, reserve: () => void = () => {}) {
  let at = 0, allowed = true;
  const budget = new RequestBudget(unlimited, () => at, { initialTotal, reserve });
  const resources = new InteractionResources(budget), raw = scriptedRaw(), memory = admission();
  const service = createChatHttpService({ publicOrigin: 'https://synthetic-unlimited.invalid',
    sender: { id: 'synthetic', displayName: 'Synthetic sender' }, channel: { id: 'synthetic', displayName: 'Synthetic channel' } });
  const host = createLiveChoiceHost({ service, resources, memory, raw: raw.raw, timeoutMs: 5000,
    run: { id: 'synthetic-unlimited-run', generation: 0, consentRevision: 0, runtimeEpoch: 0, artifactId: null },
    routeLease: 'synthetic-unlimited-route', readCurrent: binding => allowed
      ? { kind: 'current', binding } : { kind: 'denied', reason: 'TEMPORARILY_UNAVAILABLE' } });
  t.after(async () => { host.close(); await until(() => !host.snapshot().actualPending); service.owner.close(); memory.close(); });
  return { budget, resources, raw, host, at: (value: number) => { at = value; }, deny: () => { allowed = false; } };
}

test('explicit all-null counts exceed both old caps while bounded observations keep their original bytes', () => {
  let writes = 0;
  const b = new RequestBudget(unlimited, () => 100, { initialTotal: 0, reserve: () => { writes++; } });
  for (let i = 0; i < 129; i++) b.reserve('synthetic-' + i);
  const calls = b.observe().calls;
  assert.equal(calls.mode, 'UNLIMITED');
  assert.deepEqual(calls.total, { limit: null, used: 129, remaining: null });
  assert.deepEqual([calls.hour.used, calls.day.used, writes], [129, 129, 129]);
  const finite = new RequestBudget({ total: 2, hourly: 1, daily: 2 }, () => 100);
  assert.deepEqual(finite.observe().calls, { total: { limit: 2, used: 0, remaining: 2 },
    hour: { limit: 1, used: 0, remaining: 1, windowMs: 3600000, nextExpiryAtMs: null },
    day: { limit: 2, used: 0, remaining: 2, windowMs: 86400000, nextExpiryAtMs: null } });
  finite.reserve(); assert.throws(() => finite.reserve(), /REQUEST_BUDGET_EXHAUSTED/);
});

test('cold huge lifetime spend never expands old timestamps or invents known zero window history', () => {
  let at = 100;
  const b = new RequestBudget(unlimited, () => at, { initialTotal: 2 ** 40, reserve() {} });
  let calls = b.observe().calls;
  assert.equal(calls.mode, 'UNLIMITED'); assert.ok(calls.mode === 'UNLIMITED');
  assert.equal(calls.total.used, 2 ** 40);
  assert.deepEqual([calls.hour.used, calls.day.used, calls.hour.observedUsed, calls.day.observedUsed], [null, null, 0, 0]);
  assert.equal(calls.hour.nextExpiryAtMs, 3600100);
  b.reserve(); calls = b.observe().calls; assert.ok(calls.mode === 'UNLIMITED');
  assert.deepEqual([calls.total.used, calls.hour.used, calls.hour.observedUsed], [2 ** 40 + 1, null, 1]);
  assert.equal(b.usage.hour, null);
  at += 3600000; calls = b.observe().calls; assert.ok(calls.mode === 'UNLIMITED');
  assert.deepEqual([calls.hour.used, calls.day.used, calls.day.observedUsed], [0, null, 1]);
  at = 86400100; calls = b.observe().calls; assert.ok(calls.mode === 'UNLIMITED');
  assert.deepEqual([calls.hour.used, calls.day.used, calls.total.used], [0, 0, 2 ** 40 + 1]);
});

test('mixed, missing and finite sentinel values never opt into unlimited', () => {
  for (const limits of [{ total: null, hourly: 1, daily: 1 }, { total: 1, hourly: null, daily: null },
    { total: null, hourly: null }, { total: Infinity, hourly: Infinity, daily: Infinity }])
    assert.throws(() => Reflect.construct(RequestBudget, [limits]), /INVALID_REQUEST_BUDGET/);
  assert.throws(() => new RequestBudget(unlimited, () => 0, { initialTotal: -1, reserve() {} }), /INVALID_REQUEST_BUDGET/);
});

test('effort distinguishes explicit unlimited from unknown without removing token caps or real costs', () => {
  const budget = { callsRemaining: null, perCallTokenCap: 64, outputTokenQuota: { status: 'not-tracked' as const } };
  assert.equal(chooseCognitiveEffort(effort, none, budget, prices).alternatives[0]!.status, 'BUDGET_UNKNOWN');
  const explicit = { ...budget, callQuota: 'UNLIMITED' as const };
  assert.equal(chooseCognitiveEffort(effort, none, explicit, prices).selectedArmId, 'synthetic-one-call');
  assert.equal(chooseCognitiveEffort(effort, none, { ...explicit, perCallTokenCap: 63 }, prices).alternatives[0]!.status, 'CAP_EXCEEDED');
  assert.equal(chooseCognitiveEffort(effort, none, { ...explicit, outputTokenQuota: { status: 'unknown' } }, prices).alternatives[0]!.status, 'BUDGET_UNKNOWN');
  assert.equal(chooseCognitiveEffort(effort, none, explicit, { ...prices, calls: 1 }).selectedArmId, null);
  assert.throws(() => chooseCognitiveEffort(effort, none, { ...explicit, callsRemaining: 1 }, prices), /BUDGET/);
});

test('actual Host executes over 120 original reservations and native view still fences old observations', async t => {
  const f = hostFixture(t, 2 ** 32), source = f.host.openBudgetView(), before = readNativeBudgetView(source);
  assert.ok(before.kind === 'OBSERVED'); assert.equal(before.observation.calls.mode, 'UNLIMITED');
  for (let i = 0; i < 122; i++) {
    f.raw.answer(decision(i === 0 ? 'ENTER' : 'SILENT'));
    assert.equal((await f.host.consider()).kind, 'DECIDED');
    await until(() => !f.host.snapshot().actualPending);
  }
  assert.equal(f.raw.gates.length, 122); assert.ok(f.raw.gates.every(Boolean));
  assert.equal(f.host.snapshot().callsConsumed, 2 ** 32 + 122);
  assert.equal(isCurrentNativeBudgetView(source, before.observation), false);
  const after = readNativeBudgetView(source); assert.ok(after.kind === 'OBSERVED');
  assert.equal(after.observation.calls.total.remaining, null);
  f.deny(); assert.equal((await f.host.consider()).kind, 'NOT_STARTED'); assert.equal(f.raw.calls.length, 122);
});

test('unlimited cancellation never releases an unsettled native raw permit', async t => {
  const f = hostFixture(t), held = f.raw.hold(decision('ENTER')), pending = f.host.consider();
  await until(() => f.raw.calls.length === 1);
  f.host.pause(); assert.equal((await pending).kind, 'UNKNOWN'); f.host.resume();
  assert.deepEqual(await f.host.consider(), { kind: 'NOT_STARTED', code: 'BUSY' });
  assert.equal(f.budget.usage.total, 1);
  held.release(); await until(() => !f.host.snapshot().actualPending);
});

for (const committed of [false, true]) test('unlimited durable uncertainty stays unavailable: committed=' + committed, t => {
  let writes = 0;
  const f = hostFixture(t, 50, () => { if (committed) writes++; throw new Error('SYNTHETIC_UNCERTAIN'); });
  const source = f.host.openBudgetView();
  assert.throws(() => f.budget.reserve('uncertain'), /SYNTHETIC_UNCERTAIN/);
  assert.deepEqual(readNativeBudgetView(source), { kind: 'UNAVAILABLE', reason: 'RESERVATION_UNCERTAIN' });
  assert.equal(f.budget.usage.total, 50); assert.equal(writes, committed ? 1 : 0);
});


function nativeFixture(t: TestContext) {
  const directory = mkdtempSync(join(tmpdir(), 'unlimited-native-host-'));
  t.diagnostic('RETAINED_SYNTHETIC_ROOT: ' + directory);
  const authority = LocalSqliteAuthority.create({ directory: join(directory, 'authority'),
    authorityId: 'synthetic-unlimited', custodyDomain: 'synthetic-authority' });
  const config = { directory: join(directory, 'vault'), vaultId: 'synthetic-unlimited',
    identity: 'synthetic-instance', storageDomain: 'synthetic-payload', authority, keys: generateKeySet() };
  const wall = createManualLiveChoiceClock(100000), mono = createManualLiveChoiceClock(100);
  const options = { clock: { wall: wall.sample, monotonic: mono.sample } };
  let vault = AnchoredVault.create(config, 1, options);
  const raw = scriptedRaw(), memory = admission();
  t.after(() => { memory.close(); vault.close(); authority.close(); });
  const worker = () => createAnchoredLiveChoiceWorker({ vault, raw: raw.raw, memory, limits: unlimited, clock: () => 100 });
  return { raw, memory, worker, mono, get vault() { return vault; },
    reopen() { vault.close(); vault = AnchoredVault.open({ ...config, callBudget: 'unlimited' }, 1, options); } };
}

test('all-null worker cannot convert a finite Vault or accept a shadowed callLimit getter', t => {
  const f = nativeFixture(t); let reads = 0;
  Object.defineProperty(f.vault, 'callLimit', { get() { reads++; return null; } });
  assert.throws(f.worker, /INVALID_CONFIG/);
  assert.equal(reads, 0); assert.equal(f.vault.reserved, 0); assert.equal(f.raw.calls.length, 0);
  assert.equal(Reflect.apply(Object.getOwnPropertyDescriptor(AnchoredVault.prototype, 'callLimit')!.get!, f.vault, []), 1);
});

test('actual converted Vault and cognitive Host carry unlimited into effort and cold reopen without resetting use', async t => {
  const f = nativeFixture(t); f.reopen();
  const identity = { tenantId: 'synthetic-unlimited', subjectId: 'subject', personaId: 'synthetic', relationshipId: 'test' };
  const scope = f.vault.store.ensureScope(identity);
  const mounts: Array<ReturnType<typeof createAnchoredPublishedMemoryLiveDeliveryHost>> = [];
  const services: ReturnType<typeof createChatHttpService>[] = [];
  t.after(() => { for (const h of mounts) h.close(); for (const service of services) service.owner.close(); });
  const mount = () => {
    const service = createChatHttpService({ publicOrigin: 'https://synthetic-unlimited.invalid',
      sender: { id: 'sender', displayName: 'Synthetic sender' }, channel: { id: 'channel', displayName: 'Synthetic channel' } });
    services.push(service);
    const run = f.vault.store.beginRun(f.vault.store.scope(scope.id));
    const host = createAnchoredPublishedMemoryLiveDeliveryHost({ worker: f.worker(), run, identity, service,
      route: { lease: 'synthetic-unlimited-route', senderId: 'sender', channelId: 'channel', decide: true, takeInput: false, express: true },
      contextGrant: { purpose: 'PUBLISHED_MEMORY_FOR_EXPLICIT_LIVE_CHOICE', refs: [], read: true, choiceUse: true },
      timeoutMs: 5000, clock: f.mono.sample,
      cognitiveCycle: { selfFactory(input) { const self = createNativeCognitiveSelf({ ...input, choices: [] });
          return { self: self.self, dependencyRefs: self.self().sourceRefs }; },
        context: { strategy: 'structured', maxInputTokens: 8192, maxMessageBytes: 65536,
          tokenizerId: 'synthetic-counter-not-model-tokens', countMessages: () => 1 },
        decision: { parameters: { ...MODEL_ONLY_DECISION_POLICY, selection: 'top' }, seed: 7,
          read: () => ({ initiative: false, modulation: { explorationTemperature: .5, proactiveThreshold: .5, restBias: .5, verbosity: .5, riskAversion: .5 } }) },
        metacognition: { model: effort, perCallTokenCap: 64, costWeights: prices } } });
    mounts.push(host); return host;
  };
  const slots = { goal: null, adoptedConclusion: null, openQuestion: null, nextStep: null };
  const host = mount();
  f.raw.answer(decision('ENTER'));
  assert.equal((await host.consider({ requestId: 'native-enter', selection: host.select(slots) })).kind, 'DECIDED');
  await until(() => !host.snapshot().actualPending);
  f.raw.answer(JSON.stringify({ version: 4, z: Object.fromEntries(DECISION_OPTIONS.map(o => [o, o === 'SILENT' ? 4 : -4])), payloads: {} }));
  const actual = await host.considerCognitive({ requestId: 'native-cognitive', selection: host.select(slots) });
  await until(() => !host.snapshot().actualPending);
  assert.equal(actual.kind, 'SELECTED', JSON.stringify(actual)); assert.equal('option' in actual && actual.option, 'SILENT');
  assert.equal(actual.observation?.effortProposal?.alternatives[0]?.status, 'ELIGIBLE');
  assert.equal(actual.observation?.effortProposal?.selectedArmId, 'synthetic-one-call');
  assert.equal(f.vault.reserved, 2); assert.deepEqual(f.raw.gates, [true, true]);
  assert.deepEqual(f.vault.requestReceipt('native-cognitive'), { state: 'completed_no_output', reserved: true, deliveryId: null });
  host.close(); f.reopen();
  const reopened = mount(), view = readNativeBudgetView(reopened.openBudgetView());
  assert.ok(view.kind === 'OBSERVED'); assert.equal(view.observation.calls.mode, 'UNLIMITED');
  assert.deepEqual(view.observation.calls.total, { limit: null, used: 2, remaining: null });
  assert.equal(view.observation.calls.hour.used, null); assert.equal(view.observation.calls.day.used, null);
  assert.equal(reopened.snapshot().callsConsumed, 2); assert.equal(f.raw.calls.length, 2);
  const duplicate = await reopened.consider({ requestId: 'native-cognitive', selection: reopened.select(slots) });
  assert.equal(duplicate.kind, 'NOT_STARTED'); assert.equal(f.vault.reserved, 2); assert.equal(f.raw.calls.length, 2);
});
