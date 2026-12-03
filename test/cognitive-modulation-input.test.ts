import assert from 'node:assert/strict';
import test from 'node:test';
import { BodyStateOwner } from '../src/body-state.ts';
import { evaluateCognitiveModulation, COGNITIVE_MODULATION_VERSION } from '../src/cognitive-modulation.ts';
import type {
  CognitiveModulationInput,
  ModulationBodyBinding,
  ModulationSnapshotFreshness,
} from '../src/cognitive-modulation.ts';
import { readCognitiveModulationBodyInput } from '../src/cognitive-modulation-input.ts';

const channel = { id: 'synthetic-load', unit: 'fixture-units', calibrationVersion: 'fixture-v1',
  low: 0, high: 100, fastTauMs: 10, slowTauMs: 20, maxAgeMs: 100 };
const binding: ModulationBodyBinding = { role: 'rest-pressure', normalizedUsage: 'mean-fast-slow', channel };
const freshness: ModulationSnapshotFreshness = {
  snapshotClock: { kind: 'monotonic', domain: 'synthetic-other-clock', nowMs: 10 },
  observedAtMs: 10, validUntilMs: 1000,
};
const background: CognitiveModulationInput['background'] = {
  status: 'available', freshness,
  snapshot: { kind: 'engineered-background-prior', bindingId: 'synthetic-background', generation: 1,
    atMonotonicMs: 10, paused: false, ablation: 'none',
    latent: { affiliativeTone: 0, activation: 0.2, uncertainty: 0.1, fatigue: 0.1, affiliation: 0.1, withdrawal: 0.25 },
    targets: { affiliation: 0.13, withdrawal: 0.21 }, targetValidUntil: null,
    context: { quiet: true, available: false }, sourceRefs: [],
    attentionPrior: { social: 0.2, novelty: 0.2, disengagement: 0.2 }, ledgerSize: 0, nextWakeAt: null },
};
const budget: CognitiveModulationInput['budget'] = {
  status: 'available', freshness, capacity: { calls: 8, tokens: 64 },
  snapshot: { callsRemainingWindow: 8, tokensRemainingWindow: 64, windowResetsAt: 1000, lifetimeCalls: 0 },
};

function fixture() {
  let now = 10, clockCalls = 0;
  const owner = new BodyStateOwner({ deviceId: 'synthetic-device', clockDomain: 'synthetic-body-clock',
    clock: () => { clockCalls++; return now; }, channels: [channel] });
  const source = { sourceId: 'synthetic-source', bootId: 'synthetic-boot' };
  const publisher = owner.bindSource(source);
  publisher.ingest({ ...source, sequence: 1, observedAtMs: now,
    readings: [{ channelId: channel.id, kind: 'value', value: 80 }] });
  const read = () => readCognitiveModulationBodyInput(owner, binding,
    { kind: 'monotonic', domain: 'synthetic-body-clock', nowMs: now }, 1000);
  return { owner, source, publisher, read, setNow: (value: number) => { now = value; }, clockCalls: () => clockCalls };
}

function evaluate(body: CognitiveModulationInput['body']) {
  return evaluateCognitiveModulation({ body, background, budget });
}

function unavailable(body: CognitiveModulationInput['body'], reason: string) {
  assert.deepEqual(evaluate(body), { version: COGNITIVE_MODULATION_VERSION, status: 'unavailable', source: 'body', reason });
}

test('same-label, same-time source rebind cannot reuse an unexpired historical body snapshot', () => {
  const bodyFixture = fixture(), cached = bodyFixture.read();
  assert.ok(cached?.status === 'available');
  const oldResult = evaluate(cached);
  assert.ok(oldResult.status === 'available');
  const publisher = bodyFixture.owner.bindSource(bodyFixture.source);
  assert.notEqual(bodyFixture.owner.snapshot().source?.epoch, cached.snapshot.source?.epoch);
  assert.deepEqual(evaluate(cached), oldResult);
  unavailable(bodyFixture.read(), 'no-sample');

  publisher.ingest({ ...bodyFixture.source, sequence: 1, observedAtMs: 10,
    readings: [{ channelId: channel.id, kind: 'value', value: 0 }] });
  const current = bodyFixture.read();
  assert.ok(current?.status === 'available');
  assert.equal(current.snapshot.source?.epoch, bodyFixture.owner.snapshot().source?.epoch);
  const result = evaluate(current);
  assert.ok(result.status === 'available');
  assert.ok(result.modulation.restBias < oldResult.modulation.restBias);
  assert.deepEqual(evaluate(cached), oldResult);
});

test('latest UNKNOWN and close are read even while an older snapshot still passes the evaluator', () => {
  const bodyFixture = fixture(), cached = bodyFixture.read();
  assert.ok(cached?.status === 'available');
  bodyFixture.setNow(11);
  bodyFixture.publisher.ingest({ ...bodyFixture.source, sequence: 2, observedAtMs: 11,
    readings: [{ channelId: channel.id, kind: 'unknown', reason: 'permission-denied' }] });
  const historicalAtNow = { ...cached, freshness: { ...cached.freshness,
    snapshotClock: { ...cached.freshness.snapshotClock, nowMs: 11 } } };
  assert.equal(evaluate(historicalAtNow).status, 'available');
  unavailable(bodyFixture.read(), 'permission-denied');
  bodyFixture.owner.close();
  assert.equal(evaluate(historicalAtNow).status, 'available');
  unavailable(bodyFixture.read(), 'closed');
});

test('a source read neither polls the owner clock nor advances or renews its stored sample', () => {
  const bodyFixture = fixture(), snapshot = bodyFixture.owner.snapshot(), clockCalls = bodyFixture.clockCalls();
  bodyFixture.setNow(109);
  const input = bodyFixture.read();
  assert.ok(input?.status === 'available');
  assert.deepEqual(input.snapshot, snapshot);
  assert.equal(input.freshness.observedAtMs, 10);
  assert.equal(input.freshness.snapshotClock.nowMs, 109);
  assert.equal(evaluate(input).status, 'available');
  bodyFixture.setNow(110);
  unavailable(bodyFixture.read(), 'expired');
  assert.deepEqual(bodyFixture.owner.snapshot(), snapshot);
  assert.equal(bodyFixture.clockCalls(), clockCalls);
  assert.ok(Object.isFrozen(input));
  assert.ok(Object.isFrozen(input.freshness));
});

test('missing or non-native owners cannot supply a cached snapshot or execute a replacement reader', () => {
  const bodyFixture = fixture(), snapshot = bodyFixture.owner.snapshot();
  const clock = { kind: 'monotonic' as const, domain: 'synthetic-body-clock', nowMs: 10 };
  const read = (owner: BodyStateOwner | null | undefined) => readCognitiveModulationBodyInput(owner, binding, clock, 1000);
  for (const owner of [null, undefined]) {
    assert.deepEqual(read(owner), { status: 'unavailable', reason: 'missing' });
  }
  let invoked = 0;
  const trap = () => { invoked++; throw new Error('synthetic unexpected invocation'); };
  const forged = { snapshot() { invoked++; return snapshot; } };
  const proxy = new Proxy(bodyFixture.owner, { get: trap, getPrototypeOf: trap, getOwnPropertyDescriptor: trap });
  const revoked = Proxy.revocable(bodyFixture.owner, {});
  revoked.revoke();
  for (const owner of [forged, proxy, revoked.proxy]) {
    assert.deepEqual(read(owner as BodyStateOwner), { status: 'unavailable', reason: 'unknown' });
  }
  Object.defineProperty(bodyFixture.owner, 'snapshot', { get: trap });
  assert.equal(evaluate(read(bodyFixture.owner)).status, 'available');
  assert.equal(invoked, 0);
});

test('the new body read does not turn an absent token budget into a numerical balance', () => {
  const bodyFixture = fixture();
  assert.deepEqual(evaluateCognitiveModulation({ body: bodyFixture.read(), background, budget: null }), {
    version: COGNITIVE_MODULATION_VERSION, status: 'unavailable', source: 'budget', reason: 'missing',
  });
});
