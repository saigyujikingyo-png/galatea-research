import assert from 'node:assert/strict';
import { test } from 'node:test';
import type { TestContext } from 'node:test';
import { BodyStateOwner } from '../src/body-state.ts';
import { projectSpeechRate } from '../src/speech-rate-projection.ts';
import type { SpeechRateProjection, SpeechRateProjectionRequest } from '../src/speech-rate-projection.ts';
import { SpeechController } from '../src/speech-controller.ts';
import { canonicalSpeech } from '../src/speech-contract.ts';
import type { CurrentSpeechGate, SpeechPlan, TechnicalSpeechReceipt } from '../src/speech-contract.ts';
import { FakeAuthority, FakeBackend, capabilities, plan, profile, text, tick } from './fixtures/speech-synthetic.ts';

function setup(t: TestContext, value = 35) {
  let now = 10, reads = 0, hook: (() => void) | undefined;
  const channel = { id: 'load', unit: 'fixture-units', calibrationVersion: 'fixture-v1',
    low: 0, high: 100, fastTauMs: 10, slowTauMs: 100, maxAgeMs: 100 };
  const owner = new BodyStateOwner({ deviceId: 'synthetic-device', clockDomain: 'synthetic-monotonic',
    clock: () => { reads++; hook?.(); return now; }, channels: [channel] });
  const publisher = owner.bindSource({ sourceId: 'synthetic-source', bootId: 'synthetic-boot' });
  publisher.ingest({ sourceId: 'synthetic-source', bootId: 'synthetic-boot', sequence: 1,
    observedAtMs: now, readings: [{ channelId: 'load', kind: 'value', value }] });
  const snapshot = owner.snapshot(), source = snapshot.source!;
  const request: SpeechRateProjectionRequest = {
    desiredRate: 2, profiles: [2, -10, 10, 0, -2].map(rate => ({ ...profile, rate })),
    policy: { channel: { id: channel.id, unit: channel.unit, calibrationVersion: channel.calibrationVersion,
      low: channel.low, high: channel.high },
    bands: [{ upTo: 40, maxRate: 10 }, { upTo: 80, maxRate: 0 }, { upTo: 100, maxRate: -2 }] },
    expected: { ownerEpoch: snapshot.ownerEpoch, deviceId: snapshot.deviceId, clockDomain: snapshot.clockDomain,
      sourceId: source.sourceId, bootId: source.bootId, sourceEpoch: source.epoch }, nowMs: now,
  };
  t.after(() => { hook = undefined; owner.close(); });
  return { owner, publisher, request, get now() { return now; }, get reads() { return reads; },
    setNow(value: number) { now = value; }, setHook(value?: () => void) { hook = value; } };
}
function available(value: SpeechRateProjection) {
  assert.equal(value.status, 'available');
  if (value.status !== 'available') throw new Error('Expected available');
  return value;
}
function reason(value: SpeechRateProjection, expected: string) {
  assert.equal(value.status, 'unavailable');
  if (value.status !== 'unavailable') throw new Error('Expected unavailable');
  assert.equal(value.reason, expected);
  assert.equal(value.semantics, 'AS_OF_EXPRESSION_ONLY_NOT_PERMISSION');
  assert.ok(Object.isFrozen(value));
}
const cast = (value: unknown) => value as SpeechRateProjectionRequest;

test('active slow/fast choices and explicit passive ceilings select advertised native levels', t => {
  const f = setup(t);
  for (const [desiredRate, expected] of [[-10, -10], [-3, -10], [-2, -2], [1, 0], [10, 10]]) {
    const result = available(projectSpeechRate(f.owner, { ...f.request, desiredRate: desiredRate! }));
    assert.equal(result.profile.rate, expected);
    assert.equal(result.ceilingRate, 10);
  }
  f.setNow(20);
  f.publisher.ingest({ sourceId: 'synthetic-source', bootId: 'synthetic-boot', sequence: 2,
    observedAtMs: 20, readings: [{ channelId: 'load', kind: 'value', value: 90 }] });
  const result = available(projectSpeechRate(f.owner, { ...f.request, nowMs: 20, desiredRate: 10 }));
  assert.equal(result.profile.rate, -2);
  assert.equal(result.ceilingRate, -2);
  assert.equal(result.provenance.raw, 90, 'policy uses raw gauge, not filtered/normalized pressure');
  assert.equal(result.provenance.sequence, 2);
  assert.equal(result.provenance.expiresAtMs, 120);
});

test('band thresholds are inclusive and raw units may be negative', t => {
  const f = setup(t, 40);
  assert.equal(available(projectSpeechRate(f.owner, f.request)).ceilingRate, 10);
  const owner = new BodyStateOwner({ deviceId: 'negative-device', clockDomain: 'synthetic-monotonic', clock: () => 10,
    channels: [{ id: 'signed', unit: 'fixture-signed', calibrationVersion: 'signed-v1', low: -100, high: 0,
      fastTauMs: 1, slowTauMs: 10, maxAgeMs: 100 }] });
  t.after(() => owner.close());
  const pub = owner.bindSource({ sourceId: 'source', bootId: 'boot' });
  pub.ingest({ sourceId: 'source', bootId: 'boot', sequence: 1, observedAtMs: 10,
    readings: [{ channelId: 'signed', kind: 'value', value: -20 }] });
  const s = owner.snapshot();
  const input = { ...f.request, expected: { ownerEpoch: s.ownerEpoch, deviceId: s.deviceId,
    clockDomain: s.clockDomain, sourceId: s.source!.sourceId, bootId: s.source!.bootId, sourceEpoch: s.source!.epoch },
  policy: { channel: { id: 'signed', unit: 'fixture-signed', calibrationVersion: 'signed-v1', low: -100, high: 0 },
    bands: [{ upTo: -20, maxRate: -2 }, { upTo: 0, maxRate: -10 }] } };
  assert.equal(available(projectSpeechRate(owner, input)).profile.rate, -2);
});

test('no matching level is unavailable, never a zero/default profile', t => {
  const f = setup(t, 90);
  reason(projectSpeechRate(f.owner, { ...f.request, profiles: [{ ...profile, rate: 0 }] }), 'no-profile');
  reason(projectSpeechRate(f.owner, { ...f.request, desiredRate: -10,
    profiles: [{ ...profile, rate: -2 }] }), 'no-profile');
});

test('projection is immutable and neither polls nor advances the native body', t => {
  const f = setup(t), before = f.owner.snapshot(), reads = f.reads;
  let overridden = 0;
  Object.defineProperty(f.owner, 'snapshot', { get() { overridden++; throw new Error('not native'); } });
  const result = available(projectSpeechRate(f.owner, f.request));
  assert.equal(overridden, 0);
  assert.equal(f.reads, reads);
  assert.deepEqual(BodyStateOwner.prototype.snapshot.call(f.owner), before);
  assert.equal(result.provenance.asOfMonotonicMs, 10);
  assert.equal(result.provenance.observedAtMs, 10);
  assert.equal(result.provenance.receivedAtMs, 10);
  assert.equal(result.provenance.expiresAtMs, 110);
  for (const value of [result, result.profile, result.provenance, result.provenance.binding,
    result.provenance.channel, result.provenance.band]) assert.ok(Object.isFrozen(value));
  assert.throws(() => { (result.profile as { rate: number }).rate = 9; }, TypeError);
  const inputProfile = f.request.profiles.find(p => p.rate === 2)!;
  (inputProfile as { rate: number }).rate = 7;
  (f.request.policy.channel as { unit: string }).unit = 'changed';
  (f.request.expected as { sourceEpoch: string }).sourceEpoch = 'changed';
  assert.equal(result.profile.rate, 2);
  assert.equal(result.provenance.channel.unit, 'fixture-units');
  assert.equal(result.provenance.binding.sourceEpoch, before.source!.epoch);
});

test('original expiry remains binding without advance or renewed sample age', t => {
  const f = setup(t);
  available(projectSpeechRate(f.owner, { ...f.request, nowMs: 109 }));
  for (const nowMs of [110, 120]) reason(projectSpeechRate(f.owner, { ...f.request, nowMs }), 'expired');
  assert.equal(f.owner.snapshot().channels[0]!.validity, 'VALID_AT_AS_OF', 'historical status is not currentness');
  reason(projectSpeechRate(f.owner, { ...f.request, nowMs: 9 }), 'future');
  f.setNow(110); f.owner.advance();
  reason(projectSpeechRate(f.owner, { ...f.request, nowMs: 110 }), 'expired');
});

test('unknown, missing source, close, clock fault and out-of-range values remain explicit', t => {
  const f = setup(t);
  reason(projectSpeechRate(null, f.request), 'owner-missing');
  reason(projectSpeechRate(undefined, f.request), 'owner-missing');
  reason(projectSpeechRate({} as BodyStateOwner, f.request), 'owner-unavailable');
  reason(projectSpeechRate(new Proxy(f.owner, {}) as BodyStateOwner, f.request), 'owner-unavailable');
  for (const raw of [-1, 101]) {
    const sample = setup(t, raw);
    reason(projectSpeechRate(sample.owner, sample.request), 'out-of-range');
  }
  f.setNow(20);
  f.publisher.ingest({ sourceId: 'synthetic-source', bootId: 'synthetic-boot', sequence: 2, observedAtMs: 20,
    readings: [{ channelId: 'load', kind: 'unknown', reason: 'sensor-error' }] });
  reason(projectSpeechRate(f.owner, { ...f.request, nowMs: 20 }), 'unknown-reading');
  f.owner.close(); reason(projectSpeechRate(f.owner, f.request), 'closed');
  const fault = setup(t); fault.setNow(9); assert.throws(() => fault.owner.advance(), /BODY_CLOCK/);
  reason(projectSpeechRate(fault.owner, fault.request), 'clock-fault');
  const unbound = new BodyStateOwner({ deviceId: 'new', clockDomain: 'clock', clock: () => 0,
    channels: [{ id: 'x', unit: 'u', calibrationVersion: 'v', low: 0, high: 1, fastTauMs: 1, slowTauMs: 1, maxAgeMs: 1 }] });
  t.after(() => unbound.close());
  reason(projectSpeechRate(unbound, f.request), 'unbound');
});

test('same-label rebinding and replacement owners cannot reuse the original binding', t => {
  const f = setup(t), old = available(projectSpeechRate(f.owner, f.request));
  const pub = f.owner.bindSource({ sourceId: 'synthetic-source', bootId: 'synthetic-boot' });
  reason(projectSpeechRate(f.owner, f.request), 'binding-mismatch');
  const rebound = f.owner.snapshot(), updated = { ...f.request, expected: { ...f.request.expected,
    sourceEpoch: rebound.source!.epoch } };
  reason(projectSpeechRate(f.owner, updated), 'no-sample');
  pub.ingest({ sourceId: 'synthetic-source', bootId: 'synthetic-boot', sequence: 1, observedAtMs: 10,
    readings: [{ channelId: 'load', kind: 'value', value: 90 }] });
  assert.equal(available(projectSpeechRate(f.owner, updated)).profile.rate, -2);
  assert.equal(old.profile.rate, 2, 'returned advice remains historical');
  reason(projectSpeechRate(setup(t).owner, f.request), 'binding-mismatch');
  for (const key of ['ownerEpoch', 'deviceId', 'clockDomain', 'sourceId', 'bootId', 'sourceEpoch'] as const) {
    reason(projectSpeechRate(f.owner, { ...updated, expected: { ...updated.expected, [key]: 'other' } }), 'binding-mismatch');
  }
});

test('channel name, units, calibration and range are exact explicit bindings', t => {
  const f = setup(t);
  for (const change of [{ id: 'other' }, { unit: 'other' }, { calibrationVersion: 'other' }, { low: -1 }, { high: 99 }]) {
    reason(projectSpeechRate(f.owner, { ...f.request, policy: { ...f.request.policy,
      channel: { ...f.request.policy.channel, ...change } } }), 'channel-mismatch');
  }
});

test('closed bounded request rejects invalid levels, profiles, bands and clocks before owner read', t => {
  const f = setup(t), r = f.request;
  const defects: unknown[] = [
    null, { ...r, extra: true }, { ...r, desiredRate: 1.5 }, { ...r, desiredRate: 11 },
    { ...r, nowMs: NaN }, { ...r, nowMs: Infinity }, { ...r, nowMs: -1 }, { ...r, nowMs: Number.MAX_SAFE_INTEGER + 1 },
    { ...r, profiles: [] }, { ...r, profiles: Array(22).fill(profile) },
    { ...r, profiles: [profile, profile] }, { ...r, profiles: [profile, { ...profile, rate: 1, voiceRevision: 1 }] },
    { ...r, profiles: [{ ...profile, rate: 0.5 }] }, { ...r, profiles: [{ ...profile, hidden: 'no' }] },
    { ...r, profiles: [{ ...profile, style: 'excited' }] },
    { ...r, policy: { ...r.policy, bands: [] } },
    { ...r, policy: { ...r.policy, bands: Array(17).fill({ upTo: 100, maxRate: 0 }) } },
    { ...r, policy: { ...r.policy, bands: [{ upTo: 100, maxRate: 0 }, { upTo: 99, maxRate: 1 }] } },
    { ...r, policy: { ...r.policy, bands: [{ upTo: 100, maxRate: 0 }, { upTo: 100, maxRate: 1 }] } },
    { ...r, policy: { ...r.policy, bands: [{ upTo: 99, maxRate: 0 }] } },
    { ...r, policy: { ...r.policy, bands: [{ upTo: Infinity, maxRate: 0 }] } },
    { ...r, policy: { ...r.policy, bands: [{ upTo: 100, maxRate: -11 }] } },
    { ...r, policy: { ...r.policy, channel: { ...r.policy.channel, high: 0 } } },
    { ...r, expected: { ...r.expected, clockDomain: '' } },
    { ...r, expected: { ...r.expected, extra: 'no' } },
  ];
  f.setHook(() => {
    for (const defect of defects) reason(projectSpeechRate(f.owner, cast(defect)), 'invalid-request');
    reason(projectSpeechRate(f.owner, r), 'owner-unavailable',);
  });
  f.owner.advance(); // Native snapshot would be BODY_ACCESS_BUSY; bad request must win first.
  f.setHook();
});

test('accessors, proxies, hidden fields and sparse arrays execute no payload code', t => {
  const f = setup(t), r = f.request;
  let calls = 0;
  const getter = { get() { calls++; throw new Error('hostile'); }, enumerable: true };
  const top = { ...r }; Object.defineProperty(top, 'desiredRate', getter);
  const p = { ...profile }; Object.defineProperty(p, 'rate', getter);
  const band = { upTo: 100, maxRate: 0 }; Object.defineProperty(band, 'upTo', getter);
  const array = [profile]; Object.defineProperty(array, '0', getter);
  const hidden = { ...r }; Object.defineProperty(hidden, 'hidden', { value: 'no' });
  const trap = { ownKeys() { calls++; throw new Error('proxy'); }, getPrototypeOf() { calls++; throw new Error('proxy'); } };
  const defects = [top, hidden, { ...r, [Symbol('extra')]: 1 }, new Proxy(r, trap),
    { ...r, profiles: [p] }, { ...r, profiles: array }, { ...r, profiles: new Proxy([profile], trap) },
    { ...r, profiles: new Array(1) }, { ...r, policy: { ...r.policy, bands: [band] } },
    { ...r, policy: new Proxy(r.policy, trap) }, { ...r, expected: new Proxy(r.expected, trap) },
    { ...r, policy: { ...r.policy, channel: new Proxy(r.policy.channel, trap) } }];
  for (const defect of defects) reason(projectSpeechRate(f.owner, cast(defect)), 'invalid-request');
  reason(projectSpeechRate(new Proxy(f.owner, trap), r), 'owner-unavailable');
  assert.equal(calls, 0);
});

function speechFixture(t: TestContext, f: ReturnType<typeof setup>) {
  const backend = new FakeBackend(), authority = new FakeAuthority(), receipts: TechnicalSpeechReceipt[] = [];
  backend.capabilities = { ...capabilities, profiles: f.request.profiles };
  const callbacks = new Set<() => void>();
  const gate: CurrentSpeechGate = {
    check(currentPlan: SpeechPlan) {
      const advice = projectSpeechRate(f.owner, { ...f.request, nowMs: f.now });
      return advice.status === 'available' && canonicalSpeech(advice.profile) === canonicalSpeech(currentPlan.profile);
    },
    subscribeInvalidation(callback) { callbacks.add(callback); return () => { callbacks.delete(callback); }; },
  };
  const controller = new SpeechController({ backend, gate, authority, sink: { forward(receipt) { receipts.push(receipt); } },
    controllerBindingId: 'binding', mode: 'synthetic-test', now: () => f.now });
  t.after(async () => { await controller.close(); });
  return { backend, authority, receipts, controller };
}

test('native Body projection enters original prepare/submit and stop/settlement without rewriting the effect', async t => {
  const f = setup(t), speech = speechFixture(t, f);
  const advice = available(projectSpeechRate(f.owner, f.request));
  const prepared = speech.controller.prepare(plan('rate-projection', { profile: advice.profile, dispatchDeadlineMonotonicMs: 2000 }), text);
  const op = speech.controller.submit(prepared, text);
  await tick();
  assert.equal(speech.backend.workers.length, 1);
  assert.deepEqual(speech.backend.workers[0]!.dispatches, [text]);
  assert.equal(speech.authority.claimCalls, 1);
  assert.throws(() => speech.controller.submit({ ...prepared, profile: { ...advice.profile, rate: 0 } }, text), /EFFECT_CONFLICT/);
  const stopped = await speech.controller.stopDetailed();
  assert.equal(stopped.requestAccepted, true);
  assert.equal(stopped.engineStoppedReported, true);
  assert.equal(stopped.workerExited, true);
  assert.equal(stopped.deviceSilenceObserved, false);
  assert.equal((await op.result).outcome, 'stopped_reported');
  await tick();
  assert.equal(speech.authority.leases.size, 0);
  assert.equal(speech.controller.submit(prepared, text), op);
  assert.equal(speech.backend.workers.length, 1);
  assert.equal(speech.receipts.length, 0, 'stop fences forwarding; original receipt remains local');
  assert.equal(op.snapshot().forwarding, 'stale');
  assert.equal(op.snapshot().receipts[0]!.deviceEvidence, 'not_observed');
});

test('a queued plan cannot apply an expired or rebound projection at the actual dispatch gate', async t => {
  for (const defect of ['expiry', 'rebind'] as const) {
    const f = setup(t), speech = speechFixture(t, f), advice = available(projectSpeechRate(f.owner, f.request));
    const a = speech.controller.submit(plan('active-' + defect, { profile: advice.profile, dispatchDeadlineMonotonicMs: 2000 }), text);
    const b = speech.controller.submit(plan('queued-' + defect, { profile: advice.profile, dispatchDeadlineMonotonicMs: 2000 }), text);
    await tick();
    assert.equal(speech.backend.workers.length, 1);
    const originalRelease = speech.authority.output.release;
    let releaseEntered!: () => void, allowRelease!: () => void;
    const entered = new Promise<void>(resolve => { releaseEntered = resolve; });
    const held = new Promise<void>(resolve => { allowRelease = resolve; });
    speech.authority.output.release = async (lease, evidence) => {
      releaseEntered();
      await held;
      await originalRelease(lease, evidence);
    };
    try {
      speech.backend.workers[0]!.complete();
      assert.equal((await a.result).outcome, 'backend_completed_reported');
      await entered;
      assert.equal(b.snapshot().phase, 'queued', 'active completed normally; release is the only remaining barrier');
      assert.equal(speech.authority.leases.size, 1);
      if (defect === 'expiry') f.setNow(110);
      else f.owner.bindSource({ sourceId: 'synthetic-source', bootId: 'synthetic-boot' });
      allowRelease();
      const cancelled = await b.result;
      assert.equal(cancelled.outcome, 'cancelled_before_dispatch');
      assert.equal(cancelled.code, 'STALE_BEFORE_LEASE', 'must reach the dequeued operation native gate');
      assert.equal(a.snapshot().outcome, 'backend_completed_reported');
      assert.equal(speech.backend.workers[0]!.stops, 0, 'no active-item fence cancels the queue');
      assert.equal(speech.backend.workers.length, 1);
      assert.equal(speech.authority.claimCalls, 1);
      assert.equal(speech.authority.leases.size, 0);
    } finally {
      allowRelease();
      await speech.controller.close();
    }
  }
});
