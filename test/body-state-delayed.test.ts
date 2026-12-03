import assert from 'node:assert/strict';
import test from 'node:test';
import { BodyStateOwner } from '../src/body-state.ts';
import type { BodyFrame, BodyChannel } from '../src/body-state.ts';

const channel: BodyChannel = { id: 'cpu_load', unit: 'fraction', calibrationVersion: 'synthetic/1', low: 0, high: 1,
  fastTauMs: 10, slowTauMs: 100, maxAgeMs: 1000 };
function fixture() {
  let now = 0, calls = 0;
  const owner = new BodyStateOwner({ deviceId: 'synthetic-edge', clockDomain: 'synthetic-core-ms',
    clock: () => { calls++; return now; }, channels: [channel] });
  const publisher = owner.bindSource({ sourceId: 'edge-intero', bootId: 'synthetic-boot' });
  return { owner, publisher, set: (n: number) => { now = n; }, calls: () => calls };
}
const frame = (sequence: number, observedAtMs: number, value: number): BodyFrame => ({
  sourceId: 'edge-intero', bootId: 'synthetic-boot', sequence, observedAtMs,
  readings: [{ channelId: channel.id, kind: 'value', value }] });
const near = (a: number | null, b: number) => assert.ok(a !== null && Math.abs(a - b) < 1e-12, `${a} != ${b}`);

test('delayed measurement keeps its original time but installs only at arrival, never in the past', () => {
  const f = fixture(); f.publisher.ingest(frame(1, 0, 0));
  f.set(20); f.owner.advance(); const before = f.owner.snapshot();
  f.set(30);
  assert.throws(() => f.publisher.ingest(frame(2, 10, 1)), /BODY_SAMPLE_LATE/);
  assert.deepEqual(f.owner.snapshot(), before);
  assert.equal(f.publisher.ingestDelayed(frame(2, 10, 1)), 'accepted');
  const a = f.owner.snapshot().channels[0]!;
  assert.equal(a.raw, 1); assert.equal(a.fast, 0); assert.equal(a.slow, 0);
  assert.equal(a.observedAtMs, 10); assert.equal(a.receivedAtMs, 30); assert.equal(a.expiresAtMs, 1010);
  f.set(40); f.owner.advance(); const b = f.owner.snapshot().channels[0]!;
  near(b.fast, 1 - Math.exp(-1)); near(b.slow, 1 - Math.exp(-.1));
});

test('late arrival cannot renew an already expired measurement', () => {
  const f = fixture(); f.set(1200); f.owner.advance();
  f.set(1300); assert.equal(f.publisher.ingestDelayed(frame(1, 100, .5)), 'accepted');
  const s = f.owner.snapshot().channels[0]!;
  assert.equal(s.validity, 'UNKNOWN'); assert.equal(s.reason, 'expired'); assert.equal(s.raw, null);
  assert.equal(s.observedAtMs, 100); assert.equal(s.receivedAtMs, 1300); assert.equal(s.expiresAtMs, 1100);
});

test('delayed duplicates do not read the clock or refresh age; conflicts and older measurements reject', () => {
  const f = fixture(); f.set(20); f.publisher.ingestDelayed(frame(1, 10, .5));
  const before = f.owner.snapshot(), calls = f.calls(); f.set(500);
  assert.equal(f.publisher.ingestDelayed(frame(1, 10, .5)), 'duplicate');
  assert.equal(f.calls(), calls); assert.deepEqual(f.owner.snapshot(), before);
  assert.throws(() => f.publisher.ingestDelayed(frame(1, 10, .7)), /BODY_SEQUENCE_CONFLICT/);
  assert.throws(() => f.publisher.ingestDelayed(frame(2, 9, .7)), /BODY_OBSERVATION_ORDER/);
  assert.throws(() => f.publisher.ingestDelayed(frame(2, 501, .7)), /BODY_SAMPLE_FUTURE/);
  assert.deepEqual(f.owner.snapshot(), before);
});

test('delayed unknown stays unknown, true zero stays measured, and rebinding fences the old publisher', () => {
  const f = fixture(); f.set(20);
  const missing: BodyFrame = { ...frame(1, 10, 0), readings: [{ channelId: channel.id, kind: 'unknown', reason: 'unsupported' }] };
  f.publisher.ingestDelayed(missing); assert.equal(f.owner.snapshot().channels[0]!.reason, 'unsupported');
  f.set(30); f.publisher.ingestDelayed(frame(2, 25, 0));
  assert.equal(f.owner.snapshot().channels[0]!.validity, 'VALID_AT_AS_OF');
  assert.equal(f.owner.snapshot().channels[0]!.raw, 0);
  f.owner.bindSource({ sourceId: 'edge-intero', bootId: 'new-boot' });
  assert.throws(() => f.publisher.ingestDelayed(frame(3, 26, 1)), /BODY_SOURCE_FENCED/);
});
