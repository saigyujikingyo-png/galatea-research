import assert from 'node:assert/strict';
import test from 'node:test';
import { BodyStateOwner } from '../src/body-state.ts';
import type { BodyChannel, BodySnapshot } from '../src/body-state.ts';
import type { BodyChoiceBinding } from '../src/body-choice-context.ts';
import { projectBodyLoadDrive } from '../src/body-load-input.ts';
import type { BodyLoadInputChannel, BodyLoadInputResult } from '../src/body-load-input.ts';
import { advanceBodyLoad } from '../src/body-load-dynamics.ts';

function fixture() {
  let now = 1000, clockReads = 0;
  const heat: BodyChannel = { id: 'heat', unit: 'degC', calibrationVersion: 'synthetic-v1', low: 20, high: 100,
    fastTauMs: 100, slowTauMs: 1000, maxAgeMs: 10_000 };
  const free: BodyChannel = { id: 'free', unit: 'percent', calibrationVersion: 'synthetic-v1', low: 0, high: 100,
    fastTauMs: 100, slowTauMs: 1000, maxAgeMs: 5000 };
  const owner = new BodyStateOwner({ deviceId: 'synthetic-device', clockDomain: 'synthetic-mono', channels: [heat, free],
    clock: () => { clockReads++; return now; } });
  const publisher = owner.bindSource({ sourceId: 'synthetic-source', bootId: 'synthetic-boot' });
  publisher.ingest({ sourceId: 'synthetic-source', bootId: 'synthetic-boot', sequence: 1, observedAtMs: now,
    readings: [{ channelId: 'heat', kind: 'value', value: 80 }, { channelId: 'free', kind: 'value', value: 20 }] });
  const snapshot = owner.snapshot(), source = snapshot.source!;
  const binding: BodyChoiceBinding = { ownerEpoch: snapshot.ownerEpoch, deviceId: snapshot.deviceId,
    sourceId: source.sourceId, bootId: source.bootId, sourceEpoch: source.epoch, clockDomain: snapshot.clockDomain };
  const inputs: readonly BodyLoadInputChannel[] = [{ channel: heat, direction: 'increasing' }, { channel: free, direction: 'decreasing' }];
  return { owner, publisher, snapshot, binding, inputs, set: (t: number) => { now = t; }, reads: () => clockReads };
}
function available(result: BodyLoadInputResult) {
  if (result.status !== 'available') assert.fail(JSON.stringify(result)); return result;
}
function unavailable(result: BodyLoadInputResult, reason: string) {
  assert.equal(result.status, 'unavailable'); if (result.status !== 'unavailable') throw Error('expected refusal');
  assert.equal(result.reason, reason); assert.equal(result.drive, null);
}

test('two differently calibrated raw gauges project in seconds with explicit directions and earliest original expiry', () => {
  const f = fixture(); f.set(1100); f.owner.advance(); const reads = f.reads();
  const result = available(projectBodyLoadDrive(f.owner.snapshot(), f.binding, f.inputs));
  assert.equal(result.semantics, 'DECLARED_AS_OF_INPUT_NOT_CURRENT_AUTHORITY');
  assert.equal(result.drive.fromSeconds, 1.1); assert.equal(result.drive.expiresAtSeconds, 6);
  assert.deepEqual(result.drive.channels, [{ id: 'free', load: 0.8 }, { id: 'heat', load: 0.75 }]);
  assert.equal(result.channels[0]!.observedAtSeconds, 1); assert.equal(result.channels[0]!.receivedAtSeconds, 1);
  assert.equal(result.channels[1]!.expiresAtSeconds, 11); assert.equal(f.reads(), reads, 'projection never reads a clock');
  assert.equal('current' in result, false); assert.equal('reserve' in result, false, 'no latent initial state inference');
  assert.deepEqual(result, available(projectBodyLoadDrive(f.owner.snapshot(), f.binding, [...f.inputs].reverse())));
  assert(Object.isFrozen(result.drive.channels[0])); assert(Object.isFrozen(result.channels[0])); assert(Object.isFrozen(result.binding));
  f.owner.close();
});

test('projected forcing drives the numerical kernel only from its as-of boundary, without retroactive load', () => {
  const f = fixture(); f.set(1100); f.owner.advance(); const input = available(projectBodyLoadDrive(f.owner.snapshot(), f.binding, f.inputs));
  const pool = { formationPerSecond: 0.2, recoveryPerSecond: 0.1, recoveryCost: 0.4 };
  const profile = { refillPerSecond: 0.05, channels: input.drive.channels.map(c => ({ id: c.id, workCostPerSecond: 0.1, fast: pool, slow: { ...pool, formationPerSecond: 0.02, recoveryPerSecond: 0.01 } })) };
  const state = { atSeconds: 1.1, reserve: 0.8, channels: input.drive.channels.map(c => ({ id: c.id, fast: 0, slow: 0 })) };
  const numerics = { absoluteTolerance: 1e-6, maxStepSeconds: 1 };
  const result = advanceBodyLoad(profile, state, input.drive, 2, numerics);
  if (result.status !== 'advanced') assert.fail(JSON.stringify(result));
  assert.ok(result.state.reserve < 0.8); assert.ok(result.state.channels.every(c => c.fast > 0 && c.slow > 0));
  const gap = advanceBodyLoad(profile, { ...state, atSeconds: 1 }, input.drive, 2, numerics);
  assert.equal(gap.status === 'unavailable' && gap.reason, 'drive-gap');
  const expiry = advanceBodyLoad(profile, state, input.drive, 6, numerics);
  assert.equal(expiry.status === 'unavailable' && expiry.reason, 'drive-expired');
  f.owner.close();
});

test('raw forcing is not a double-filtered fast/slow estimate; clipping preserves out-of-range diagnostics', () => {
  const f = fixture(); f.set(1001);
  f.publisher.ingest({ sourceId: 'synthetic-source', bootId: 'synthetic-boot', sequence: 2, observedAtMs: 1001,
    readings: [{ channelId: 'heat', kind: 'value', value: 200 }, { channelId: 'free', kind: 'value', value: -1 }] });
  const s = f.owner.snapshot(); assert.equal(s.channels[0]!.fast, 80);
  const result = available(projectBodyLoadDrive(s, f.binding, f.inputs));
  assert.deepEqual(result.drive.channels.map(c => c.load), [1, 1]);
  assert.ok(result.channels.every(c => c.outOfRange)); assert.equal(result.sequence, 2);
  f.owner.close();
});

test('required UNKNOWN never becomes rest, and a missing required channel never changes weights', () => {
  const f = fixture();
  unavailable(projectBodyLoadDrive({ ...f.snapshot, channels: [f.snapshot.channels[0]!] }, f.binding, f.inputs), 'channel-mismatch');
  f.set(1100); f.publisher.ingest({ sourceId: 'synthetic-source', bootId: 'synthetic-boot', sequence: 2, observedAtMs: 1100,
    readings: [{ channelId: 'heat', kind: 'value', value: 80 }, { channelId: 'free', kind: 'unknown', reason: 'sensor-error' }] });
  unavailable(projectBodyLoadDrive(f.owner.snapshot(), f.binding, f.inputs), 'unknown-reading');
  f.owner.close();
});

test('expired, closed and rebound data cannot be relabeled; old copies remain declared historical data', () => {
  const f = fixture(); f.set(6000); f.owner.advance();
  unavailable(projectBodyLoadDrive(f.owner.snapshot(), f.binding, f.inputs), 'expired');
  f.owner.bindSource({ sourceId: 'synthetic-source', bootId: 'new-boot' });
  unavailable(projectBodyLoadDrive(f.owner.snapshot(), f.binding, f.inputs), 'binding-mismatch');
  f.owner.close(); unavailable(projectBodyLoadDrive(f.owner.snapshot(), f.binding, f.inputs), 'owner-unavailable');
  const old = available(projectBodyLoadDrive(f.snapshot, f.binding, f.inputs));
  assert.equal(old.semantics, 'DECLARED_AS_OF_INPUT_NOT_CURRENT_AUTHORITY');
  assert.equal(old.drive.expiresAtSeconds, 6, 'no live permission or TTL renewal is asserted for copied snapshots');
});

test('a single temperature channel cannot identify another required channel or reserve', () => {
  const f = fixture(), temperatureOnly = { ...f.snapshot, channels: [f.snapshot.channels[0]!] };
  unavailable(projectBodyLoadDrive(temperatureOnly, f.binding, f.inputs), 'channel-mismatch');
  const declaredOneChannel = available(projectBodyLoadDrive(temperatureOnly, f.binding, [f.inputs[0]!]));
  assert.deepEqual(declaredOneChannel.drive.channels, [{ id: 'heat', load: 0.75 }]);
  assert.equal('reserve' in declaredOneChannel, false); assert.equal('energyJoules' in declaredOneChannel, false);
  f.owner.close();
});

test('exact calibration, source identity, timestamps, cardinality and closed descriptors are checked', () => {
  const f = fixture();
  for (const key of ['unit', 'calibrationVersion', 'low', 'high', 'fastTauMs', 'slowTauMs', 'maxAgeMs'] as const) {
    const original = f.inputs[0]!, value = original.channel[key];
    const changed = { ...original, channel: { ...original.channel, [key]: typeof value === 'string' ? value + '-wrong' : value + 1 } };
    unavailable(projectBodyLoadDrive(f.snapshot, f.binding, [changed, f.inputs[1]!]), 'channel-mismatch');
  }
  for (const key of Object.keys(f.binding) as Array<keyof BodyChoiceBinding>)
    unavailable(projectBodyLoadDrive(f.snapshot, { ...f.binding, [key]: 'wrong' }, f.inputs), 'binding-mismatch');
  const corrupt = structuredClone(f.snapshot) as unknown as { channels: Array<{ expiresAtMs: number }> };
  corrupt.channels[0]!.expiresAtMs++;
  unavailable(projectBodyLoadDrive(corrupt as unknown as BodySnapshot, f.binding, f.inputs), 'invalid-input');
  unavailable(projectBodyLoadDrive(f.snapshot, f.binding, [f.inputs[0]!, f.inputs[0]!]), 'invalid-input');
  unavailable(projectBodyLoadDrive(f.snapshot, f.binding, Array(17).fill(f.inputs[0]!)), 'invalid-input');
  unavailable(projectBodyLoadDrive({ ...f.snapshot, channels: [...f.snapshot.channels, f.snapshot.channels[0]!] }, f.binding, f.inputs), 'channel-mismatch');
  const getter = Object.defineProperty({ ...f.snapshot }, 'asOfMonotonicMs', { get: () => assert.fail('getter ran') });
  unavailable(projectBodyLoadDrive(getter, f.binding, f.inputs), 'invalid-input');
  const proxy = new Proxy(f.snapshot, { ownKeys: () => assert.fail('proxy trap ran') });
  unavailable(projectBodyLoadDrive(proxy, f.binding, f.inputs), 'invalid-input');
  f.owner.close();
});
