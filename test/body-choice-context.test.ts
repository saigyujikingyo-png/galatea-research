import assert from 'node:assert/strict';
import test from 'node:test';
import { BodyStateOwner } from '../src/body-state.ts';
import type { BodyChannel, BodyMissingReason } from '../src/body-state.ts';
import { BODY_CHOICE_CONTEXT_MAX_BYTES, createBodyChoiceContext } from '../src/body-choice-context.ts';
import type { BodyChoiceCapture, BodyChoiceContextConfig, BodyChoiceUnavailableReason } from '../src/body-choice-context.ts';

// Synthetic RAM fixtures only. These tests are supplied for the user's manual run.
const channel: BodyChannel = Object.freeze({ id: 'test-temperature', unit: 'degC', calibrationVersion: 'fixture-v1',
  low: 0, high: 100, fastTauMs: 10, slowTauMs: 20, maxAgeMs: 100 });
function fixture() {
  let now = 10, ownerClocks = 0, helperClocks = 0, hook: (() => void) | undefined;
  const owner = new BodyStateOwner({ deviceId: 'synthetic-device', clockDomain: 'synthetic-monotonic',
    clock: () => { ownerClocks++; return now; }, channels: [channel] });
  const identity = { sourceId: 'synthetic-source', bootId: 'synthetic-boot' };
  const publisher = owner.bindSource(identity);
  let sequence = 0;
  function publish(value: number | BodyMissingReason) {
    publisher.ingest({ ...identity, sequence: ++sequence, observedAtMs: now, readings: [typeof value === 'number'
      ? { channelId: channel.id, kind: 'value', value } : { channelId: channel.id, kind: 'unknown', reason: value }] });
  }
  publish(80);
  const snapshot = owner.snapshot(), source = snapshot.source!;
  const config: BodyChoiceContextConfig = { purpose: 'BODY_OBSERVATION_FOR_EXPLICIT_CHOICE', owner,
    expected: { ownerEpoch: snapshot.ownerEpoch, deviceId: snapshot.deviceId, clockDomain: snapshot.clockDomain,
      sourceId: source.sourceId, bootId: source.bootId, sourceEpoch: source.epoch }, channel: { ...channel },
    clock: () => { helperClocks++; hook?.(); return now; } };
  return { owner, publisher, identity, config, publish, setNow(value: number) { now = value; },
    setHook(value: (() => void) | undefined) { hook = value; },
    counts: () => ({ ownerClocks, helperClocks }), make: () => createBodyChoiceContext(config) };
}
function available(capture: BodyChoiceCapture): Extract<BodyChoiceCapture, { status: 'available' }> {
  assert.equal(capture.status, 'available', capture.status === 'unavailable' ? capture.reason : undefined);
  return capture;
}
function unavailable(capture: BodyChoiceCapture, reason: BodyChoiceUnavailableReason) {
  assert.deepEqual(capture, { status: 'unavailable', reason });
}

test('construction reads no clock; capture preserves original units, ages and historical semantics', () => {
  const f = fixture(), before = f.owner.snapshot(), counts = f.counts(), source = f.make();
  assert.deepEqual(f.counts(), counts);
  f.setNow(20);
  const capture = available(source.capture());
  assert.deepEqual(f.counts(), { ownerClocks: counts.ownerClocks, helperClocks: counts.helperClocks + 1 });
  assert.deepEqual(f.owner.snapshot(), before);
  assert.equal(capture.observation.asOfMonotonicMs, 10);
  assert.equal(capture.observation.capturedAtMonotonicMs, 20);
  assert.equal(capture.observation.expiresAtMs, 110);
  assert.equal(capture.observation.channel.unit, 'degC');
  assert.equal(capture.observation.raw, 80);
  assert.equal(capture.observation.fast, 80);
  assert.equal(capture.observation.slow, 80);
  assert.equal(capture.observation.historical, true);
  assert.equal(capture.observation.semantics, 'AS_OF_ONLY_NOT_CURRENT_PERMISSION');
  assert.deepEqual(JSON.parse(capture.payload), capture.observation);
  assert.ok(Buffer.byteLength(capture.payload) <= BODY_CHOICE_CONTEXT_MAX_BYTES);
  for (const value of [source, capture, capture.observation, capture.observation.binding, capture.observation.channel]) assert.ok(Object.isFrozen(value));
  assert.equal(capture.current(), true);
  assert.deepEqual(f.counts(), { ownerClocks: counts.ownerClocks, helperClocks: counts.helperClocks + 2 });
});

test('valid later samples and filter advancement do not replace the original payload or expiry', () => {
  const f = fixture(), source = f.make(), capture = available(source.capture()), original = capture.payload;
  f.setNow(30); f.publish(20);
  f.setNow(40); f.owner.advance();
  assert.equal(capture.current(), true);
  assert.equal(capture.payload, original);
  assert.equal(capture.observation.sequence, 1);
  assert.equal(capture.observation.raw, 80);
  assert.equal(capture.observation.capturedAtMonotonicMs, 10);
  const fresh = available(source.capture());
  assert.equal(fresh.observation.sequence, 2);
  assert.equal(fresh.observation.asOfMonotonicMs, 40);
  assert.equal(fresh.observation.raw, 20);
  assert.equal(fresh.observation.expiresAtMs, 130);
  f.setNow(109); assert.equal(capture.current(), true);
  f.setNow(110); assert.equal(capture.current(), false);
  assert.equal(fresh.current(), true);
  assert.equal(capture.payload, original);
});

test('an idle passive snapshot cannot make a sample live beyond its original TTL', () => {
  const f = fixture(), source = f.make(), capture = available(source.capture());
  f.setNow(110);
  assert.equal(f.owner.snapshot().asOfMonotonicMs, 10);
  assert.equal(f.owner.snapshot().channels[0]!.validity, 'VALID_AT_AS_OF');
  assert.equal(capture.current(), false);
  unavailable(source.capture(), 'expired');
});

test('an UNKNOWN observed by current permanently rejects that capture; a fresh capture can see recovery', () => {
  const f = fixture(), source = f.make(), capture = available(source.capture());
  f.setNow(20); f.publish('permission-denied');
  assert.equal(capture.current(), false);
  unavailable(source.capture(), 'unknown-reading');
  f.setNow(30); f.publish(50);
  assert.equal(capture.current(), false);
  assert.equal(available(source.capture()).current(), true);
});

test('the passive reader makes no continuous-health claim about an unobserved UNKNOWN interval', () => {
  const f = fixture(), source = f.make(), capture = available(source.capture());
  f.setNow(20); f.publish('sensor-error');
  f.setNow(30); f.publish(50);
  assert.equal(capture.current(), true);
  assert.equal(capture.observation.raw, 80);
});

test('a source failure seen by another capture attempt invalidates older captures, while fresh recovery is explicit', () => {
  const f = fixture(), source = f.make(), old = available(source.capture());
  f.setNow(20); f.publish('sensor-error');
  unavailable(source.capture(), 'unknown-reading');
  f.setNow(30); f.publish(50);
  assert.equal(old.current(), false);
  assert.equal(available(source.capture()).current(), true);
});

test('unbound, unsampled and future observations cannot become context', () => {
  const f = fixture();
  const unbound = new BodyStateOwner({ deviceId: 'synthetic-device', clockDomain: 'synthetic-monotonic',
    clock: () => 10, channels: [channel] });
  unavailable(createBodyChoiceContext({ ...f.config, owner: unbound,
    expected: { ...f.config.expected, ownerEpoch: unbound.snapshot().ownerEpoch } }).capture(), 'unbound');
  f.owner.bindSource(f.identity);
  unavailable(createBodyChoiceContext({ ...f.config,
    expected: { ...f.config.expected, sourceEpoch: f.owner.snapshot().source!.epoch } }).capture(), 'no-sample');
  const other = fixture();
  unavailable(createBodyChoiceContext({ ...other.config, clock: () => 9 }).capture(), 'future');
});

test('same-label source rebind and close invalidate original captures', () => {
  const f = fixture(), source = f.make(), capture = available(source.capture());
  const publisher = f.owner.bindSource(f.identity);
  publisher.ingest({ ...f.identity, sequence: 1, observedAtMs: 10,
    readings: [{ channelId: channel.id, kind: 'value', value: 80 }] });
  assert.equal(capture.current(), false);
  unavailable(source.capture(), 'binding-mismatch');
  const other = fixture(), otherSource = other.make(), otherCapture = available(otherSource.capture());
  other.owner.close();
  assert.equal(otherCapture.current(), false);
  unavailable(otherSource.capture(), 'closed');
});

test('the clock callback cannot close or replace the source after the final native owner read', () => {
  for (const change of ['close', 'rebind'] as const) {
    const f = fixture(), source = f.make(), capture = available(source.capture());
    f.setHook(() => { if (change === 'close') f.owner.close(); else f.owner.bindSource(f.identity); });
    assert.equal(capture.current(), false);
  }
});

test('clock rollback fences the source even after the clock recovers', () => {
  const f = fixture(), source = f.make(), capture = available(source.capture());
  f.setNow(20); assert.equal(capture.current(), true);
  f.setNow(19); assert.equal(capture.current(), false);
  f.setNow(30); unavailable(source.capture(), 'clock-rollback');
});

test('invalid or throwing clocks fence the source without reading or advancing Body', () => {
  for (const value of [NaN, Infinity, -1, Number.MAX_SAFE_INTEGER + 1]) {
    const f = fixture(), before = f.owner.snapshot(), source = f.make();
    f.setNow(value); unavailable(source.capture(), 'clock-invalid');
    f.setNow(10); unavailable(source.capture(), 'clock-invalid');
    assert.deepEqual(f.owner.snapshot(), before);
  }
  const f = fixture(), source = f.make();
  f.setHook(() => { throw new Error('synthetic clock failure'); });
  unavailable(source.capture(), 'clock-invalid');
});

test('a swallowed clock reentry cannot restore a successful outer current check', () => {
  const f = fixture(), source = f.make(), capture = available(source.capture());
  const before = f.counts();
  f.setHook(() => { assert.equal(capture.current(), false); });
  assert.equal(capture.current(), false);
  assert.equal(f.counts().helperClocks, before.helperClocks + 1);
  f.setHook(undefined); unavailable(source.capture(), 'reentrant');
});

test('native owner clock fault is rejected even with a healthy helper clock', () => {
  const f = fixture(), source = f.make(), capture = available(source.capture());
  f.setNow(9); assert.throws(() => f.owner.advance());
  f.setNow(10); assert.equal(capture.current(), false);
  unavailable(source.capture(), 'clock-fault');
});

test('bindings and complete channel calibration must match the original owner', () => {
  for (const key of ['ownerEpoch', 'deviceId', 'sourceId', 'bootId', 'sourceEpoch', 'clockDomain'] as const) {
    const f = fixture();
    unavailable(createBodyChoiceContext({ ...f.config, expected: { ...f.config.expected, [key]: 'other' } }).capture(), 'binding-mismatch');
  }
  const changes = [{ id: 'other' }, { unit: 'other' }, { calibrationVersion: 'other' }, { low: -1 },
    { high: 101 }, { fastTauMs: 11 }, { slowTauMs: 21 }, { maxAgeMs: 101 }];
  for (const change of changes) {
    const f = fixture();
    unavailable(createBodyChoiceContext({ ...f.config, channel: { ...channel, ...change } }).capture(), 'channel-mismatch');
  }
});

test('configuration is copied through descriptors without invoking accessors', () => {
  const f = fixture(), source = f.make();
  Object.assign(f.config.expected, { sourceEpoch: 'changed' });
  Object.assign(f.config.channel, { maxAgeMs: 1000 });
  Object.assign(f.config, { clock: () => NaN });
  assert.equal(available(source.capture()).observation.expiresAtMs, 110);
  let touched = 0;
  const invalid = { ...fixture().config };
  Object.defineProperty(invalid, 'expected', { enumerable: true, get() { touched++; throw new Error('not data'); } });
  assert.throws(() => createBodyChoiceContext(invalid), /INVALID_BODY_CHOICE_CONTEXT_CONFIG/);
  assert.equal(touched, 0);
});

test('only a native direct owner can provide a snapshot; wrappers and forged prototypes provide no capture', () => {
  const f = fixture();
  assert.throws(() => createBodyChoiceContext({ ...f.config, owner: new Proxy(f.owner, {}) }), /INVALID_BODY_CHOICE_CONTEXT_CONFIG/);
  assert.throws(() => createBodyChoiceContext({ ...f.config, owner: { snapshot: () => f.owner.snapshot() } as BodyStateOwner }), /INVALID_BODY_CHOICE_CONTEXT_CONFIG/);
  const fake = Object.create(BodyStateOwner.prototype) as BodyStateOwner;
  unavailable(createBodyChoiceContext({ ...f.config, owner: fake }).capture(), 'owner-unavailable');
  Object.defineProperty(f.owner, 'snapshot', { value() { throw new Error('caller method must not run'); } });
  assert.equal(available(f.make().capture()).observation.raw, 80);
});

test('out-of-range numbers retain original units and flags rather than becoming feelings or clipped raw values', () => {
  const f = fixture(), source = f.make();
  f.setNow(20); f.publish(120);
  const capture = available(source.capture());
  assert.equal(capture.observation.raw, 120);
  assert.equal(capture.observation.outOfRange, true);
  assert.equal(capture.observation.channel.unit, 'degC');
  assert.equal(capture.current(), true);
  assert.equal('modulation' in capture.observation, false);
});
