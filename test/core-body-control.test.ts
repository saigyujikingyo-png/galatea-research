import assert from 'node:assert/strict';
import test from 'node:test';
import { BodyStateOwner } from '../src/body-state.ts';
import type { BodyChannel, BodyMissingReason } from '../src/body-state.ts';
import { createBodyChoiceContext } from '../src/body-choice-context.ts';
import type { BodyChoiceBinding, BodyChoiceCapture } from '../src/body-choice-context.ts';
import { bodyControlEdgeDeadline, CORE_BODY_CONTROL_LIMITS, createCoreBodyControl } from '../src/core-body-control.ts';
import type { BodyControl, CoreBodyControlAdvance, CoreBodyControlConfig, CoreBodyControlGuard,
  CoreBodyControlRequest, CoreBodyPort } from '../src/core-body-control.ts';

// Portable, synthetic RAM fixtures only. Execution belongs to Root's external,
// indexed test directory with TEMP/TMP/TMPDIR bound; no device or model is used.
function fixture(options: { startMs?: number; maxAgeMs?: number; count?: number } = {}) {
  let now = options.startMs ?? 0, sequence = 0;
  const channels: BodyChannel[] = Array.from({ length: options.count ?? 1 }, (_, i) => ({ id: `load-${i}`,
    unit: 'percent', calibrationVersion: 'synthetic-v1', low: 0, high: 100, fastTauMs: 100,
    slowTauMs: 1000, maxAgeMs: options.maxAgeMs ?? 5000 }));
  const owner = new BodyStateOwner({ deviceId: 'synthetic-device', clockDomain: 'synthetic-monotonic', channels, clock: () => now });
  const identity = { sourceId: 'synthetic-source', bootId: 'synthetic-boot' };
  const publisher = owner.bindSource(identity);
  function publish(value: number | BodyMissingReason, observedAtMs = now, nextSequence = sequence + 1) {
    sequence = nextSequence;
    publisher.ingest({ ...identity, sequence, observedAtMs, readings: channels.map(c => typeof value === 'number'
      ? { channelId: c.id, kind: 'value' as const, value }
      : { channelId: c.id, kind: 'unknown' as const, reason: value }) });
  }
  publish(100);
  const snapshot = owner.snapshot(), originalSource = snapshot.source!;
  const binding: BodyChoiceBinding = { ownerEpoch: snapshot.ownerEpoch, deviceId: snapshot.deviceId, clockDomain: snapshot.clockDomain,
    sourceId: originalSource.sourceId, bootId: originalSource.bootId, sourceEpoch: originalSource.epoch };
  const capture = createBodyChoiceContext({ purpose: 'BODY_OBSERVATION_FOR_EXPLICIT_CHOICE', owner, expected: binding,
    channel: channels[0]!, clock: () => now });
  const config: CoreBodyControlConfig = { owner, expected: binding, inputs: channels.map(channel => ({ channel, direction: 'increasing' })),
    profile: { refillPerSecond: 0.2, channels: channels.map(c => ({ id: c.id, workCostPerSecond: 0.8,
      fast: { formationPerSecond: 0.6, recoveryPerSecond: 0.4, recoveryCost: 0 },
      slow: { formationPerSecond: 0.06, recoveryPerSecond: 0.04, recoveryCost: 0 } })) },
    initialState: { atSeconds: now / 1000, reserve: 0.9, channels: channels.map(c => ({ id: c.id, fast: 0, slow: 0 })) },
    numerics: { absoluteTolerance: 1e-7, maxStepSeconds: 1 } };
  const control = createCoreBodyControl(config);
  const packets: BodyControl[] = [];
  let sends = 0;
  const port: CoreBodyPort = { captureBody: capture.capture, send(packet, validate) {
    sends++; if (!validate()) return 'not_sent'; packets.push(packet); return 'handed_over';
  } };
  const guard: CoreBodyControlGuard = { clock: () => now, current: () => true };
  const request = (overrides: Partial<CoreBodyControlRequest> = {}): CoreBodyControlRequest => ({ requestId: 'synthetic-request',
    linkSession: 'synthetic-link', generation: 1, sequence: 1, mode: 'AWAKE_IDLE', expiresAtMs: now + 500, ...overrides });
  return { owner, publisher, identity, channels, binding, config, control, capture, packets, port, guard, request, publish,
    set: (t: number) => { now = t; }, now: () => now, sends: () => sends };
}
function advanced(result: CoreBodyControlAdvance) {
  if (result.status !== 'advanced') assert.fail(JSON.stringify(result)); return result;
}
function rejected(result: CoreBodyControlAdvance, reason: string) {
  assert.deepEqual(result, { status: 'unavailable', reason, state: null });
}
function captured(result: BodyChoiceCapture) {
  if (result.status !== 'available') assert.fail(JSON.stringify(result)); return result;
}
const near = (actual: number, expected: number, tolerance = 5e-4) => assert.ok(Math.abs(actual - expected) < tolerance, `${actual} != ${expected}`);

test('real held load depletes reserve and separates fast/slow; observed low load recovers and enters the same packet', () => {
  const f = fixture();
  const initial = advanced(f.control.advanceHeld({ fromMs: 0, toMs: 0 }));
  assert.equal(initial.state.reserve, 0.9, 'explicit reserve is not inferred from the 100-percent gauge');
  f.set(1000); f.owner.advance();
  const loaded = advanced(f.control.advanceHeld({ fromMs: 0, toMs: 1000 }));
  // Independent closed form for e'=0.2*(1-e)-0.8*e (recovery cost is zero).
  near(loaded.state.reserve, 0.2 + 0.7 * Math.exp(-1));
  const load = loaded.state.channels[0]!;
  assert.ok(load.fast > 4 * load.slow && load.slow > 0);
  assert.equal(f.control.send(f.request({ mode: 'AWAKE_TALKING' }), f.port, f.guard).status, 'handed_over');
  assert.deepEqual(f.packets[0]!.values.drive, [{ channel: 'reserve', value: loaded.state.reserve },
    { channel: 'fast:load-0', value: load.fast }, { channel: 'slow:load-0', value: load.slow }]);
  f.publish(0);
  advanced(f.control.advanceHeld({ fromMs: 1000, toMs: 1000 }));
  f.set(3000); f.owner.advance();
  const recovered = advanced(f.control.advanceHeld({ fromMs: 1000, toMs: 3000 }));
  assert.ok(recovered.state.reserve > loaded.state.reserve);
  near(recovered.state.reserve, 1 - (1 - loaded.state.reserve) * Math.exp(-0.2 * 2));
  assert.ok(recovered.state.channels[0]!.fast < load.fast);
  assert.ok(recovered.state.channels[0]!.slow < load.slow);
  assert.equal(f.control.send(f.request({ sequence: 2, mode: 'NORMAL_SLEEP' }), f.port, f.guard).status, 'handed_over');
  const packet = f.packets[1]!;
  assert.equal(packet.mode, 'NORMAL_SLEEP');
  assert.deepEqual(packet.values, { gain: null, gate: null, teaching: null, drive: [
    { channel: 'reserve', value: recovered.state.reserve },
    { channel: 'fast:load-0', value: recovered.state.channels[0]!.fast },
    { channel: 'slow:load-0', value: recovered.state.channels[0]!.slow }] });
  assert.equal(recovered.state.atSeconds, 3, 'kernel time remains seconds');
  assert.ok(Object.isFrozen(packet) && Object.isFrozen(packet.values.drive![0]));
});

test('continuous replacement keeps integrated state past the first source expiry without renewing either sample', () => {
  const f = fixture({ maxAgeMs: 1000 }); advanced(f.control.advanceHeld({ fromMs: 0, toMs: 0 }));
  f.set(800); f.publish(0);
  const boundary = advanced(f.control.advanceHeld({ fromMs: 0, toMs: 800 }));
  assert.ok(boundary.state.reserve < 0.9);
  assert.equal(boundary.sourceObservedAtMs, 800); assert.equal(boundary.sourceExpiresAtMs, 1800);
  f.set(1500); f.owner.advance();
  const recovered = advanced(f.control.advanceHeld({ fromMs: 800, toMs: 1500 }));
  assert.ok(recovered.state.reserve > boundary.state.reserve && recovered.state.reserve < 0.9);
  const result = f.control.send(f.request(), f.port, f.guard);
  assert.equal(result.status, 'handed_over'); assert.equal(result.packet!.sourceExpiresAtMs, 1800);
  assert.equal(result.packet!.expiresAtMs, 1800); assert.equal(result.packet!.remainingTtlMs, 300);
  f.set(1800);
  rejected(f.control.advanceHeld({ fromMs: 1500, toMs: 1800 }), 'drive-expired');
});

test('delayed sample switches at native asOf and preserves the earlier observed time and original expiry', () => {
  const f = fixture({ maxAgeMs: 1000 }); advanced(f.control.advanceHeld({ fromMs: 0, toMs: 0 }));
  f.set(120); f.publish(0, 100); f.set(200);
  const result = advanced(f.control.advanceHeld({ fromMs: 0, toMs: 200 }));
  const boundaryReserve = 0.2 + 0.7 * Math.exp(-0.12);
  near(result.state.reserve, 1 - (1 - boundaryReserve) * Math.exp(-0.2 * 0.08));
  assert.equal(result.sourceObservedAtMs, 100); assert.equal(result.sourceExpiresAtMs, 1100);
  assert.equal(f.control.send(f.request(), f.port, f.guard).packet!.sourceObservedAtMs, 100);
});

test('missing and UNKNOWN never become zero load or implicit NORMAL_SLEEP rest; recovery needs an explicit new initial state', () => {
  for (const missing of ['missing', 'sensor-error'] as const) {
    const f = fixture(); const initial = advanced(f.control.advanceHeld({ fromMs: 0, toMs: 0 }));
    f.set(100); f.publish(missing);
    rejected(f.control.advanceHeld({ fromMs: 0, toMs: 100 }), 'unknown-reading');
    assert.equal(f.control.send(f.request({ mode: 'NORMAL_SLEEP' }), f.port, f.guard).status, 'not_sent');
    f.set(200); f.publish(0);
    rejected(f.control.advanceHeld({ fromMs: 0, toMs: 200 }), 'unknown-reading');
    assert.equal(f.sends(), 0);
    const fresh = createCoreBodyControl({ ...f.config, initialState: { ...initial.state, atSeconds: 0.2, reserve: 0.35 } });
    assert.equal(advanced(fresh.advanceHeld({ fromMs: 200, toMs: 200 })).state.reserve, 0.35);
  }
  const f = fixture(); const missingOwner = createCoreBodyControl({ ...f.config, owner: undefined as unknown as BodyStateOwner });
  rejected(missingOwner.advanceHeld({ fromMs: 0, toMs: 0 }), 'owner-unavailable');
});

test('NORMAL_SLEEP is Host metadata and does not change state; explicit disconnect invalidates every mode', () => {
  const f = fixture(); const initial = advanced(f.control.advanceHeld({ fromMs: 0, toMs: 0 }));
  assert.equal(f.control.send(f.request({ mode: 'AWAKE_IDLE' }), f.port, f.guard).status, 'handed_over');
  assert.equal(f.control.send(f.request({ mode: 'NORMAL_SLEEP', sequence: 2 }), f.port, f.guard).status, 'handed_over');
  assert.deepEqual(f.packets[0]!.values, f.packets[1]!.values);
  assert.equal(initial.state.reserve, f.packets[1]!.values.drive![0]!.value);
  f.control.disconnect(); f.set(100); f.publish(0);
  rejected(f.control.advanceHeld({ fromMs: 0, toMs: 100 }), 'disconnected');
  for (const mode of ['AWAKE_TALKING', 'AWAKE_IDLE', 'NORMAL_SLEEP'] as const)
    assert.equal(f.control.send(f.request({ mode }), f.port, f.guard).reason, 'disconnected');
});

test('uncovered time, skipped UNKNOWN frames and late replacement cannot be integrated retroactively', () => {
  const gap = fixture(); advanced(gap.control.advanceHeld({ fromMs: 0, toMs: 0 }));
  gap.set(200); rejected(gap.control.advanceHeld({ fromMs: 100, toMs: 200 }), 'drive-gap');
  rejected(gap.control.advanceHeld({ fromMs: 0, toMs: 200 }), 'drive-gap');
  const missed = fixture(); advanced(missed.control.advanceHeld({ fromMs: 0, toMs: 0 }));
  const historical = captured(missed.capture.capture());
  missed.set(100); missed.publish('sensor-error'); missed.set(200); missed.publish(0);
  assert.equal(historical.current(), true, 'the original passive guard cannot establish continuous health');
  rejected(missed.control.advanceHeld({ fromMs: 0, toMs: 200 }), 'sequence-gap');
  const late = fixture({ maxAgeMs: 1000 }); advanced(late.control.advanceHeld({ fromMs: 0, toMs: 0 }));
  late.set(1000); late.publish(0);
  rejected(late.control.advanceHeld({ fromMs: 0, toMs: 1000 }), 'drive-expired');
  const endpoint = fixture(); endpoint.set(200); endpoint.owner.advance();
  rejected(endpoint.control.advanceHeld({ fromMs: 0, toMs: 200 }), 'initial-hold-required');
});

test('source rebinding and closure cannot carry the previous body state into a new epoch', () => {
  const f = fixture(); advanced(f.control.advanceHeld({ fromMs: 0, toMs: 0 }));
  f.owner.bindSource(f.identity);
  rejected(f.control.advanceHeld({ fromMs: 0, toMs: 0 }), 'binding-mismatch');
  const closed = fixture(); advanced(closed.control.advanceHeld({ fromMs: 0, toMs: 0 }));
  closed.owner.close(); rejected(closed.control.advanceHeld({ fromMs: 0, toMs: 0 }), 'owner-unavailable');
});

test('original ms TTL survives late capture and the edge charges the whole local round trip', () => {
  const f = fixture({ startMs: 100, maxAgeMs: 900 }); advanced(f.control.advanceHeld({ fromMs: 100, toMs: 100 }));
  f.set(900); f.owner.advance(); advanced(f.control.advanceHeld({ fromMs: 100, toMs: 900 }));
  const result = f.control.send(f.request({ expiresAtMs: 1400 }), f.port, f.guard), packet = result.packet!;
  assert.equal(result.status, 'handed_over');
  assert.equal(packet.sourceObservedAtMs, 100); assert.equal(packet.sourceExpiresAtMs, 1000);
  assert.equal(packet.issuedAtMs, 900); assert.equal(packet.expiresAtMs, 1000); assert.equal(packet.remainingTtlMs, 100);
  assert.equal(bodyControlEdgeDeadline(packet.remainingTtlMs, 6000, 6090), 6100);
  assert.equal(bodyControlEdgeDeadline(packet.remainingTtlMs, 6000, 6100), null);
  assert.equal(bodyControlEdgeDeadline(packet.remainingTtlMs, 6000, 5999), null);
  f.set(1000); assert.equal(f.control.send(f.request(), f.port, f.guard).status, 'not_sent');
  assert.equal(f.sends(), 1);
});

test('request expiry and the 2000 ms ceiling may shorten but never renew source expiry', () => {
  const f = fixture({ maxAgeMs: 10_000 }); advanced(f.control.advanceHeld({ fromMs: 0, toMs: 0 }));
  assert.equal(f.control.send(f.request({ expiresAtMs: 9000 }), f.port, f.guard).packet!.expiresAtMs, 2000);
  assert.equal(f.control.send(f.request({ expiresAtMs: 30 }), f.port, f.guard).packet!.expiresAtMs, 30);
  assert.equal(f.control.send(f.request({ expiresAtMs: 0 }), f.port, f.guard).status, 'not_sent');
  assert.equal(bodyControlEdgeDeadline(2001, 0, 1), null);
});

test('historical BodyChoice captures keep original authority and expiry while newer holds remain separately valid', () => {
  const f = fixture({ maxAgeMs: 1000 }); advanced(f.control.advanceHeld({ fromMs: 0, toMs: 0 }));
  const old = captured(f.capture.capture());
  f.set(800); f.publish(0); advanced(f.control.advanceHeld({ fromMs: 0, toMs: 800 }));
  const historicalPort: CoreBodyPort = { ...f.port, captureBody: () => old };
  const first = f.control.send(f.request({ sequence: 17 }), historicalPort, f.guard);
  assert.equal(first.status, 'handed_over'); assert.equal(first.packet!.sequence, 17, 'Host control sequence is not Body sample sequence');
  assert.equal(old.observation.sequence, 1); assert.equal(first.packet!.sourceExpiresAtMs, 1000);
  f.set(1000); advanced(f.control.advanceHeld({ fromMs: 800, toMs: 1000 }));
  assert.equal(f.control.send(f.request(), historicalPort, f.guard).status, 'not_sent');
  assert.equal(f.control.send(f.request(), f.port, f.guard).status, 'handed_over', 'old capture expiry does not expire the fresh held source');
  const other = fixture(); advanced(other.control.advanceHeld({ fromMs: 0, toMs: 0 }));
  assert.equal(other.control.send(other.request(), { ...other.port, captureBody: f.capture.capture }, other.guard).reason, 'capture-mismatch');
});

test('final guard refuses expiry, Host revocation, body closure and disconnection immediately before handoff', () => {
  for (const invalidate of ['expiry', 'host', 'closed', 'disconnected'] as const) {
    const f = fixture({ maxAgeMs: 1000 }); advanced(f.control.advanceHeld({ fromMs: 0, toMs: 0 }));
    let permitted = true, handed = false;
    const port: CoreBodyPort = { captureBody: f.capture.capture, send(_packet, validate) {
      if (invalidate === 'expiry') f.set(500);
      if (invalidate === 'host') permitted = false;
      if (invalidate === 'closed') f.owner.close();
      if (invalidate === 'disconnected') f.control.disconnect();
      handed = validate(); return handed ? 'handed_over' : 'not_sent';
    } };
    const result = f.control.send(f.request(), port, { ...f.guard, current: () => permitted });
    assert.equal(result.status, 'not_sent', invalidate); assert.equal(handed, false);
  }
});

test('final Host current callback cannot cross the exclusive deadline after an earlier clock read', () => {
  for (const beyondMs of [0, 1]) {
    const f = fixture({ maxAgeMs: 1000 }); advanced(f.control.advanceHeld({ fromMs: 0, toMs: 0 }));
    let currentChecks = 0;
    const guard: CoreBodyControlGuard = { ...f.guard, current() {
      currentChecks++; if (currentChecks === 2) f.set(500 + beyondMs); return true;
    } };
    const result = f.control.send(f.request(), f.port, guard);
    assert.equal(currentChecks, 2, 'only the final transport-boundary guard crosses the deadline');
    assert.equal(result.packet!.expiresAtMs, 500);
    assert.equal(result.status, 'not_sent'); assert.equal(result.reason, 'expired');
    assert.equal(f.sends(), 1); assert.equal(f.packets.length, 0);
  }
});

test('an unadvanced newer source is not silently integrated by send; the Host can advance its explicit interval first', () => {
  const f = fixture(); advanced(f.control.advanceHeld({ fromMs: 0, toMs: 0 }));
  const old = captured(f.capture.capture());
  f.set(100); f.publish(0);
  assert.equal(f.control.send(f.request(), { ...f.port, captureBody: () => old }, f.guard).reason, 'unadvanced-source');
  assert.equal(f.control.send(f.request(), f.port, f.guard).reason, 'capture-mismatch');
  assert.equal(f.sends(), 0);
  advanced(f.control.advanceHeld({ fromMs: 0, toMs: 100 }));
  assert.equal(f.control.send(f.request(), f.port, f.guard).status, 'handed_over');
});

test('UNKNOWN handoff is preserved, existing Host once guard prevents replay, and a missing final validation is not a handover claim', () => {
  const f = fixture(); advanced(f.control.advanceHeld({ fromMs: 0, toMs: 0 }));
  let consumed = false, calls = 0, lateCheck: (() => boolean) | undefined;
  const port: CoreBodyPort = { captureBody: f.capture.capture, send(_packet, validate) {
    calls++; lateCheck = validate; assert.equal(validate(), true); consumed = true; throw new Error('synthetic ambiguous transport');
  } };
  const guard = { ...f.guard, current: () => !consumed };
  assert.equal(f.control.send(f.request(), port, guard).status, 'unknown');
  assert.equal(lateCheck!(), false, 'validation cannot be reused after the synchronous port returns');
  assert.equal(f.control.send(f.request(), port, guard).status, 'not_sent'); assert.equal(calls, 1);
  const result = f.control.send(f.request(), { ...f.port, send: () => 'handed_over' }, f.guard);
  assert.equal(result.status, 'unknown'); assert.equal(result.reason, 'unvalidated-handover');
  const invalidAfterCheck = f.control.send(f.request(), { ...f.port, send(_packet, validate) {
    assert.equal(validate(), true); f.control.disconnect(); assert.equal(validate(), false); return 'handed_over';
  } }, f.guard);
  assert.equal(invalidAfterCheck.status, 'unknown', 'a later rejected guard cannot inherit an earlier true check');
});

test('the fixed dimensionless profile stays within sixteen total slots and preserves fractional native times', () => {
  const f = fixture({ count: 7, startMs: 100.1 });
  advanced(f.control.advanceHeld({ fromMs: 100.1, toMs: 100.1 }));
  f.set(101.3); const result = advanced(f.control.advanceHeld({ fromMs: 100.1, toMs: 101.3 }));
  assert.equal(result.sourceObservedAtMs, 100.1); assert.equal(result.sourceExpiresAtMs, 5100.1);
  const packet = f.control.send(f.request(), f.port, f.guard).packet!;
  assert.equal(packet.sourceObservedAtMs, 100.1); assert.equal(f.control.controlProfile.length, 15);
  assert.equal(packet.values.drive!.length, f.control.controlProfile.length);
  assert.ok(f.control.controlProfile.every(c => c.unit === 'dimensionless' && c.low === 0 && c.high === 1));
  assert.ok(Object.values(packet.values).reduce((sum, group) => sum + (group?.length ?? 0), 0) <= CORE_BODY_CONTROL_LIMITS.slots);
  assert.throws(() => fixture({ count: 8 }), /INVALID_CORE_BODY_CONTROL_CONFIG/);
});


test('explicit first-sample initialization preserves declared state without integrating the unseen startup interval', () => {
  const f = fixture();
  const control = createCoreBodyControl({ ...f.config, startAtFirstSample: true });
  f.set(1000); f.publish(100);
  const first = advanced(control.advanceHeld({ fromMs: 1000, toMs: 1000 }));
  assert.deepEqual(first.state, { ...f.config.initialState, atSeconds: 1 });
  f.set(1500);
  const evolved = advanced(control.advanceHeld({ fromMs: 1000, toMs: 1500 }));
  assert.ok(evolved.state.reserve < first.state.reserve);
  assert.equal(control.advanceHeld({ fromMs: 1600, toMs: 1700 }).status, 'unavailable');
  assert.equal(control.advanceHeld({ fromMs: 1500, toMs: 1700 }).status, 'unavailable');
  const original = createCoreBodyControl(f.config);
  assert.equal(original.advanceHeld({ fromMs: 1000, toMs: 1000 }).status, 'unavailable');
});
