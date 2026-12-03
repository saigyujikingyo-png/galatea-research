import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { mkdtempSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { test } from 'node:test';
import type { TestContext } from 'node:test';
import { generateKeySet } from '../src/anchored-codec.ts';
import { AnchoredVault } from '../src/anchored-vault.ts';
import { createAffectFeatureShadow } from '../src/affect-feature-shadow.ts';
import type { AffectFeatureShadow, AffectFeatureShadowConfig, AffectShadowSnapshot } from '../src/affect-feature-shadow.ts';
import { projectAffectModulation } from '../src/affect-modulation-shadow.ts';
import { loadAffectWeights } from '../src/affect-network.ts';
import { BodyStateOwner } from '../src/body-state.ts';
import type { BodyMissingReason } from '../src/body-state.ts';
import type { SourceRef } from '../src/contracts.ts';
import { LocalSqliteAuthority } from '../src/local-sqlite-authority.ts';
import { createManualLiveChoiceClock, systemWall } from '../src/passive-time.ts';
import { claim, publish } from './retrieval-fixtures.ts';

// Independent native-boundary cases against the frozen Body/affect signature.
// Synthetic native owners and encrypted custody only; Root owns execution under
// external TEMP/TMP/TMPDIR. Every generated root is retained, including failures.
const identity = { tenantId: 'synthetic-native-affect-body', subjectId: 'synthetic-subject',
  personaId: 'synthetic-persona', relationshipId: 'synthetic-relationship' };
const clockDomain = 'synthetic-affect-body-monotonic';
const channel = { id: 'synthetic-load', unit: 'fixture-units', calibrationVersion: 'synthetic-v1',
  low: 10, high: 110, fastTauMs: 10, slowTauMs: 100, maxAgeMs: 1000 };
const code = (expected: string) => (error: unknown) =>
  typeof error === 'object' && error !== null && Reflect.get(error, 'code') === expected;
const near = (actual: number, expected: number) => assert(Math.abs(actual - expected) <= 1e-12,
  `synthetic numeric mismatch: ${actual} versus ${expected}`);

function weights(variant = 0) {
  const hidden = 8, tensor = (length: number, scale: number) =>
    Array.from({ length }, (_, i) => ((i + variant * 3) % 7 + 1) / scale);
  const floats = [...tensor(3 * hidden * 48, 256), ...tensor(3 * hidden * hidden, 128),
    ...tensor(3 * hidden, 64), ...tensor(3 * hidden, 128),
    ...Array.from({ length: hidden }, (_, i) => 1000 + i * 125), ...tensor(16 * hidden, 16), ...tensor(16, 64)];
  const bytes = new Uint8Array(floats.length * 4), data = new DataView(bytes.buffer);
  floats.forEach((value, i) => data.setFloat32(i * 4, value, true));
  const expectedSha256 = createHash('sha256').update(bytes).digest('hex');
  return { expectedSha256, weights: loadAffectWeights({ format: 'affect-leaky-gru-v1',
    featureSchema: 'affect-feature16-v1', hiddenSize: hidden, weightsSha256: expectedSha256 }, bytes, expectedSha256) };
}

function fixture(t: TestContext, options: { initial?: number; maxAgeMs?: number } = {}) {
  assert(!tmpdir().toLowerCase().includes('onedrive'));
  if (process.platform === 'win32') assert(!/^c:/iu.test(tmpdir()), 'Root must bind the external test directory');
  const root = mkdtempSync(join(tmpdir(), 'affect-native-body-boundaries-'));
  let clockHook: (() => void) | undefined, wallHook: (() => void) | undefined, clockCalls = 0, sequence = 0;
  const time = createManualLiveChoiceClock(100, () => { clockCalls++; clockHook?.(); });
  const wall = createManualLiveChoiceClock(1_000_000, () => wallHook?.());
  const selectedChannel = { ...channel, maxAgeMs: options.maxAgeMs ?? channel.maxAgeMs };
  // The same original registered function is deliberately used by all three owners.
  const bodyOwner = new BodyStateOwner({ deviceId: 'synthetic-device', clockDomain, clock: time.sample, channels: [selectedChannel] });
  const nativeSource = { sourceId: 'synthetic-source', bootId: 'synthetic-boot' };
  const publisher = bodyOwner.bindSource(nativeSource);
  const sample = (value: number | BodyMissingReason, at = time.read()) => {
    time.advanceTo(at);
    return publisher.ingest({ ...nativeSource, sequence: ++sequence, observedAtMs: at,
      readings: [typeof value === 'number' ? { channelId: selectedChannel.id, kind: 'value', value }
        : { channelId: selectedChannel.id, kind: 'unknown', reason: value }] });
  };
  sample(options.initial ?? 50);
  const nativeSnapshot = () => BodyStateOwner.prototype.snapshot.call(bodyOwner);
  const binding = nativeSnapshot();
  const authority = LocalSqliteAuthority.create({ directory: join(root, 'authority'),
    authorityId: 'synthetic-body-affect-authority', custodyDomain: 'synthetic-body-affect-custody' });
  const vault = AnchoredVault.create({ directory: join(root, 'vault'), vaultId: 'synthetic-body-affect-vault',
    identity: 'synthetic-body-affect', storageDomain: 'synthetic-body-affect-storage', authority, keys: generateKeySet() },
  8, { clock: { wall: wall.sample, monotonic: time.read } });
  const store = vault.store, scope = store.ensureScope(identity), run = store.beginRun(scope), loaded = weights();
  const roots = ['first', 'second'].map(eventKey => {
    const ref = store.acceptEvent(scope, { source: 'synthetic-body-affect', eventKey,
      evidence: { speakerId: identity.subjectId, speakerRole: 'subject', mode: 'self_report',
        selectedText: 'SYNTHETIC_PRIVATE_BODY_GRANT_' + eventKey, occurredAt: wall.read() } });
    return { id: ref.id, revision: ref.revision };
  });
  const memory = (sources: SourceRef[], label: string, validTo: number | null = null) =>
    publish(store, scope, sources, { ...claim, statement: 'SYNTHETIC_PRIVATE_BODY_MEMORY_' + label, validTo });
  const refs = roots.map((ref, i) => memory([ref], String(i)));
  const bodyConfig = () => ({ purpose: 'BODY_OBSERVATION_FOR_PRIVATE_AFFECT' as const, owner: bodyOwner,
    expected: { ownerEpoch: binding.ownerEpoch, deviceId: binding.deviceId, clockDomain: binding.clockDomain,
      sourceId: nativeSource.sourceId, bootId: nativeSource.bootId, sourceEpoch: binding.source!.epoch },
    channel: { ...selectedChannel }, clock: time.sample });
  const config = () => ({ vault, run, identity: { ...identity }, refs: refs.map(ref => ({ ...ref })), ...loaded,
    clock: time.sample, clockDomain, maxFeatureAgeMs: 10_000, body: bodyConfig() });
  const hosts: AffectFeatureShadow[] = [], extraOwners: BodyStateOwner[] = [];
  const own = (host: AffectFeatureShadow) => { hosts.push(host); return host; };
  const create = (overrides: Partial<AffectFeatureShadowConfig> = {}) => own(createAffectFeatureShadow({ ...config(), ...overrides }));
  t.after(() => {
    clockHook = undefined; wallHook = undefined;
    try { for (const host of hosts) host.close(); }
    finally {
      try { bodyOwner.close(); for (const owner of extraOwners) owner.close(); }
      finally { try { vault.close(); } finally { authority.close(); t.diagnostic('AFFECT_BODY_ROOT_RETAINED=' + root); } }
    }
  });
  return { time, wall, bodyOwner, nativeSource, selectedChannel, nativeSnapshot, sample, store, scope, run, vault,
    roots, refs, memory, bodyConfig, config, create, own, loaded,
    track(owner: BodyStateOwner) { extraOwners.push(owner); return owner; },
    clockCalls: () => clockCalls, onClock(hook?: () => void) { clockHook = hook; }, onWall(hook?: () => void) { wallHook = hook; } };
}

function memoryEvent(ref: SourceRef, observedAtWallMs: number) {
  const values = Array<number>(16).fill(0), mask = Array<boolean>(16).fill(false); values[7] = 0.25; mask[7] = true;
  return { schema: 'affect-feature16-v1' as const, channel: 'context' as const, origin: 'external' as const,
    private: true, refs: [{ ...ref }], observedAtWallMs, values, mask };
}
function bodyCleared(snapshot: AffectShadowSnapshot, consumed: number | null) {
  assert.equal(snapshot.status, 'unavailable'); assert.equal(snapshot.body, null);
  assert.equal(snapshot.bodyContributionsExpireAtMonotonicMs, null);
  assert.equal(snapshot.consumedBodySequence, consumed);
  assert.deepEqual(snapshot.values, Array<number>(16).fill(0));
  assert.deepEqual(snapshot.mask, Array<boolean>(16).fill(false));
  assert(snapshot.provenance.every(value => value === null));
  assert.deepEqual(snapshot.contributions, []); assert.equal(snapshot.predictions, null);
}
function fenced(host: AffectFeatureShadow, consumed: number | null, reason: string) {
  for (const snapshot of [host.readPrivate(), host.reset(), host.resume(), host.replaceWeights(weights(1)), host.tick()]) {
    bodyCleared(snapshot, consumed); assert.equal(snapshot.reason, reason);
  }
  assert.equal(host.ingestBody().status, 'unavailable');
}

test('explicit native ingestion uses normalized filtered fast/slow, with separate provenance and monotonic ages', t => {
  const f = fixture(t, { initial: 10 }); f.sample(110, 110); f.time.advanceTo(120); f.bodyOwner.advance();
  const host = f.create(), before = host.readPrivate();
  assert.equal(before.body, null); assert.equal(before.consumedBodySequence, null);
  assert.deepEqual(before.mask.slice(0, 2), [false, false]); assert.equal(before.stateGeneration, 0);
  const result = host.ingestBody(); assert.equal(result.status, 'accepted');
  const snapshot = result.snapshot, body = snapshot.body!;
  assert.equal(snapshot.status, 'available'); assert.deepEqual(snapshot.mask.slice(0, 2), [true, true]);
  near(snapshot.values[0]!, 1 - Math.exp(-1)); near(snapshot.values[1]!, 1 - Math.exp(-0.1));
  assert.notEqual(snapshot.values[0], 1, 'raw normalized reading is not the fast filter');
  assert.deepEqual(body.normalized, { fast: snapshot.values[0], slow: snapshot.values[1] });
  assert.equal(body.origin, 'native-body'); assert.equal(body.visibility, 'PRIVATE_SHADOW_ONLY');
  assert.equal(body.semantics, 'AS_OF_ONLY_NOT_CURRENT_PERMISSION'); assert.equal(body.sequence, 2);
  assert.equal(body.observedAtMs, 110); assert.equal(body.asOfMonotonicMs, 120); assert.equal(body.expiresAtMs, 1110);
  assert.deepEqual(snapshot.agesMs.slice(0, 2), [10, 10]); assert.equal(snapshot.observedWallMs, 1_000_000);
  assert.deepEqual(snapshot.provenance.slice(0, 2), [null, null]); assert.deepEqual(snapshot.contributions, []);
  assert.equal(Object.hasOwn(body, 'refs'), false); assert.equal(Object.hasOwn(body, 'rootEventRefs'), false);
  assert.equal(snapshot.consumedRootsAndChannels, 0); assert.equal(snapshot.consumedBodySequence, 2);
  assert.equal(snapshot.bodyContributionsExpireAtMonotonicMs, 1110);
  f.time.advanceTo(130); host.tick();
  assert.equal(f.nativeSnapshot().asOfMonotonicMs, 120, 'shadow reads must not advance the native Body owner');
});

test('absent Body is a callback-free unavailable result and leaves ordinary source ingestion usable', t => {
  const f = fixture(t), { body: _unused, ...config } = f.config(), host = f.own(createAffectFeatureShadow(config));
  const samples = f.clockCalls(), absent = host.ingestBody();
  assert.equal(absent.status, 'unavailable'); assert.equal(absent.snapshot.reason, 'body-unbound');
  bodyCleared(absent.snapshot, null); assert.equal(absent.snapshot.stateGeneration, 0); assert.equal(f.clockCalls(), samples);
  const accepted = host.ingest(memoryEvent(f.refs[0]!, f.wall.read())); assert.equal(accepted.status, 'accepted');
  const calls = f.clockCalls(), again = host.ingestBody();
  assert.equal(again.status, 'unavailable'); assert.equal(again.snapshot.reason, 'body-unbound');
  assert.equal(again.snapshot.predictions, null); assert.equal(f.clockCalls(), calls);
  const retained = host.readPrivate(); assert.equal(retained.status, 'available');
  assert.deepEqual(retained.predictions, accepted.snapshot.predictions); assert.equal(retained.stateGeneration, 0);
  assert.equal(retained.consumedRootsAndChannels, 1); assert.equal(retained.consumedBodySequence, null);
});

test('same sequence only decays, even after native advancement; clear operations preserve its consumption', t => {
  const f = fixture(t, { initial: 10 }); f.sample(110, 110); f.time.advanceTo(120); f.bodyOwner.advance();
  const host = f.create(), control = f.create(), first = host.ingestBody();
  assert.equal(first.status, 'accepted'); assert.equal(control.ingestBody().status, 'accepted');
  f.time.advanceTo(130); f.bodyOwner.advance();
  assert.notEqual(f.nativeSnapshot().channels[0]!.normalized!.fast, first.snapshot.values[0]);
  const duplicate = host.ingestBody(), tick = control.tick();
  assert.equal(duplicate.status, 'duplicate'); assert.deepEqual(duplicate.snapshot.predictions, tick.predictions);
  assert.deepEqual(duplicate.snapshot.body, first.snapshot.body); assert.equal(duplicate.snapshot.consumedBodySequence, 2);
  assert.equal(duplicate.snapshot.bodyContributionsExpireAtMonotonicMs, 1110);
  const paused = host.pause(); bodyCleared(paused, 2); assert.equal(paused.stateGeneration, 1);
  assert.equal(host.resume().stateGeneration, 1); assert.equal(host.ingestBody().status, 'duplicate');
  const reset = host.reset(); bodyCleared(reset, 2); assert.equal(reset.stateGeneration, 2);
  assert.equal(host.ingestBody().status, 'duplicate');
  const replacement = host.replaceWeights(weights(1)); bodyCleared(replacement, 2); assert.equal(replacement.stateGeneration, 3);
  assert.equal(host.ingestBody().status, 'duplicate');
  f.sample(50, 140);
  const notIngested = host.tick(); assert.equal(notIngested.body, null); assert.equal(notIngested.consumedBodySequence, 2);
  const fresh = host.ingestBody(); assert.equal(fresh.status, 'accepted'); assert.equal(fresh.snapshot.consumedBodySequence, 3);
  assert.equal(fresh.snapshot.stateGeneration, 3);
});

test('a newer Body sequence cannot renew the oldest accepted latent contribution', t => {
  const f = fixture(t, { maxAgeMs: 100 }), host = f.create();
  assert.equal(host.ingestBody().status, 'accepted'); f.sample(90, 150);
  const newer = host.ingestBody(); assert.equal(newer.status, 'accepted');
  assert.equal(newer.snapshot.body!.expiresAtMs, 250); assert.equal(newer.snapshot.bodyContributionsExpireAtMonotonicMs, 200);
  f.time.advanceTo(200);
  assert.equal(f.nativeSnapshot().channels[0]!.validity, 'VALID_AT_AS_OF', 'native snapshot alone is historical');
  const expired = host.tick(); bodyCleared(expired, 2); assert.equal(expired.reason, 'body-expired');
  assert(expired.stateGeneration > newer.snapshot.stateGeneration); fenced(host, 2, 'body-expired');
});

test('a newer native sample during Store callbacks cannot replace the originally captured Body input', t => {
  const f = fixture(t), host = f.create();
  f.onWall(() => { f.onWall(); f.sample(110, 110); f.time.advanceTo(120); f.bodyOwner.advance(); });
  const accepted = host.ingestBody(); assert.equal(accepted.status, 'accepted');
  assert.equal(accepted.snapshot.body!.sequence, 1); assert.equal(accepted.snapshot.consumedBodySequence, 1);
  near(accepted.snapshot.values[0]!, 0.4); near(accepted.snapshot.values[1]!, 0.4);
  assert.equal(accepted.snapshot.body!.observedAtMs, 100); assert.equal(accepted.snapshot.body!.expiresAtMs, 1100);
  const actual = f.nativeSnapshot(); assert.equal(actual.sequence, 2);
  assert.notEqual(actual.channels[0]!.normalized!.fast, accepted.snapshot.values[0]);
  const next = host.ingestBody(); assert.equal(next.status, 'accepted'); assert.equal(next.snapshot.body!.sequence, 2);
  near(next.snapshot.values[0]!, actual.channels[0]!.normalized!.fast);
  near(next.snapshot.values[1]!, actual.channels[0]!.normalized!.slow);
});

test('an original Body capture expiring during Store callbacks cannot cross the return boundary', t => {
  const f = fixture(t, { maxAgeMs: 100 }), host = f.create();
  f.onWall(() => { f.onWall(); f.time.advanceTo(200); });
  const expired = host.ingestBody(); assert.equal(expired.status, 'unavailable');
  bodyCleared(expired.snapshot, expired.snapshot.consumedBodySequence); assert.equal(expired.snapshot.reason, 'body-expired');
  fenced(host, expired.snapshot.consumedBodySequence, 'body-expired');
});

test('clock reentry cannot return an available Body state or a stale generation', t => {
  const f = fixture(t), host = f.create(); assert.equal(host.ingestBody().status, 'accepted');
  const nested: ReturnType<AffectFeatureShadow['ingestBody']>[] = [];
  f.onClock(() => { f.onClock(); nested.push(host.ingestBody()); });
  const projection = projectAffectModulation(host);
  assert.equal(nested.length, 1); assert.equal(nested[0]!.status, 'unavailable'); assert.equal(projection.status, 'unavailable');
  const snapshot = host.readPrivate(); bodyCleared(snapshot, 1); assert(snapshot.stateGeneration > 0);
  fenced(host, 1, snapshot.reason!);
});

for (const change of ['unknown', 'closed', 'same-label-rebind', 'clock-fault'] as const)
  test(`an accepted native Body binding stays fenced after ${change}`, t => {
    const f = fixture(t), host = f.create(); assert.equal(host.ingestBody().status, 'accepted');
    if (change === 'unknown') f.sample('permission-denied', 110);
    else if (change === 'closed') f.bodyOwner.close();
    else if (change === 'same-label-rebind') f.bodyOwner.bindSource(f.nativeSource);
    else {
      f.onClock(() => { throw new Error('SYNTHETIC_BODY_CLOCK_FAULT'); });
      assert.throws(() => f.bodyOwner.advance()); f.onClock();
      assert.equal(f.nativeSnapshot().status, 'CLOCK_FAULT');
    }
    const snapshot = host.readPrivate(); bodyCleared(snapshot, 1);
    assert.equal(snapshot.reason, 'body-unavailable'); fenced(host, 1, 'body-unavailable');
  });

test('healthy Body never bypasses the complete independent memory grant or its ancestor deadline', t => {
  const revoked = fixture(t), revokedHost = revoked.create();
  assert.equal(revokedHost.ingestBody().status, 'accepted');
  revoked.store.revoke(revoked.scope, revoked.roots[1]!);
  assert.equal(revoked.nativeSnapshot().status, 'ACTIVE'); fenced(revokedHost, 1, 'source-unavailable');
  const expired = fixture(t), deadline = expired.wall.read() + 100;
  const parent = expired.memory([expired.roots[1]!], 'short-parent', deadline);
  const child = expired.memory([parent], 'long-child', deadline + 1000);
  const host = expired.create({ refs: [expired.refs[0]!, child] }); assert.equal(host.ingestBody().status, 'accepted');
  expired.wall.advanceTo(deadline); // Body/host monotonic clock has not moved.
  assert.equal(expired.time.read(), 100); assert.equal(expired.nativeSnapshot().channels[0]!.validity, 'VALID_AT_AS_OF');
  fenced(host, 1, 'source-unavailable');
});

test('Body rebinding during a native Store callback invalidates the capture without granting memory identity', t => {
  const f = fixture(t), host = f.create(); assert.equal(host.ingestBody().status, 'accepted');
  f.onWall(() => { f.onWall(); f.bodyOwner.bindSource(f.nativeSource); });
  const result = host.ingest(memoryEvent(f.refs[0]!, f.wall.read()));
  assert.equal(result.status, 'unavailable'); bodyCleared(result.snapshot, 1);
  assert.equal(result.snapshot.reason, 'body-unavailable'); fenced(host, 1, 'body-unavailable');
});

test('native identity cannot be supplied by a fake receiver, identical labels, or overridden snapshot methods', t => {
  const f = fixture(t), config = f.config(); let callbacks = 0;
  const fake = { snapshot() { callbacks++; return f.nativeSnapshot(); } };
  const other = f.track(new BodyStateOwner({ deviceId: 'synthetic-device', clockDomain, clock: f.time.sample, channels: [f.selectedChannel] }));
  other.bindSource(f.nativeSource).ingest({ ...f.nativeSource, sequence: 1, observedAtMs: 100,
    readings: [{ channelId: f.selectedChannel.id, kind: 'value', value: 50 }] });
  const invalid: unknown[] = [
    { ...config.body, owner: fake }, { ...config.body, owner: new Proxy(f.bodyOwner, {}) },
    { ...config.body, owner: Object.create(BodyStateOwner.prototype) }, { ...config.body, owner: other },
    { ...config.body, expected: { ...config.body.expected, sourceEpoch: 'synthetic-wrong-epoch' } },
    { ...config.body, channel: { ...config.body.channel, calibrationVersion: 'synthetic-wrong-calibration' } },
  ];
  for (const body of invalid) assert.throws(() => Reflect.apply(createAffectFeatureShadow, undefined, [{ ...config, body }]));
  assert.equal(callbacks, 0);
  Object.defineProperty(f.bodyOwner, 'snapshot', { get() { callbacks++; throw new Error('SHADOW_METHOD_MUST_NOT_RUN'); } });
  const host = f.own(createAffectFeatureShadow(config)); assert.equal(host.ingestBody().status, 'accepted');
  assert.equal(callbacks, 0); near(host.readPrivate().values[0]!, 0.4);
});

test('same-domain admission requires the exact registered clock function, not matching numeric times', t => {
  const f = fixture(t), config = f.config(), other = createManualLiveChoiceClock(100);
  let calls = 0; const wrapper = () => { calls++; return f.time.read(); };
  const invalid = [
    { ...config, body: { ...config.body, clock: f.time.read } },
    { ...config, body: { ...config.body, clock: other.read } },
    { ...config, body: { ...config.body, expected: { ...config.body.expected, clockDomain: 'other-domain' } } },
    { ...config, clock: wrapper, body: { ...config.body, clock: wrapper } },
    { ...config, clock: systemWall, body: { ...config.body, clock: systemWall } },
  ];
  for (const candidate of invalid) assert.throws(() => createAffectFeatureShadow(candidate));
  assert.equal(calls, 0); assert.equal(f.create().ingestBody().status, 'accepted');
});

test('Body declarations are captured before callbacks and ingestBody never reads an argument', t => {
  const f = fixture(t), config = f.config(); let getters = 0;
  const get = () => { getters++; throw new Error('BODY_INPUT_ACCESSOR_MUST_NOT_RUN'); };
  const invalid: unknown[] = [Object.defineProperty({ ...config.body }, 'expected', { enumerable: true, get }),
    { ...config.body, channel: Object.defineProperty({ ...config.body.channel }, 'low', { enumerable: true, get }) },
    new Proxy(config.body, { get, ownKeys: get, getPrototypeOf: get })];
  const before = f.clockCalls();
  for (const body of invalid) assert.throws(() => Reflect.apply(createAffectFeatureShadow, undefined, [{ ...config, body }]));
  assert.equal(getters, 0); assert.equal(f.clockCalls(), before);
  f.onClock(() => { f.onClock(); config.body.expected.sourceEpoch = 'mutated-epoch'; config.body.channel.low = -100; });
  const host = f.own(createAffectFeatureShadow(config));
  const hostile = new Proxy({}, { get, ownKeys: get, getPrototypeOf: get }), calls = f.clockCalls();
  assert.throws(() => Reflect.apply(host.ingestBody, host, [hostile]), code('AFFECT_BODY_INVALID'));
  assert.equal(getters, 0); assert.equal(f.clockCalls(), calls);
  const result = host.ingestBody(); assert.equal(result.status, 'accepted');
  near(result.snapshot.values[0]!, 0.4); assert.equal(result.snapshot.body!.binding.sourceEpoch, f.nativeSnapshot().source!.epoch);
});

test('available projection carries the current generation; events, ticks and active resume do not clear it', t => {
  const f = fixture(t), host = f.create(); assert.equal(host.ingestBody().snapshot.stateGeneration, 0);
  assert.equal(host.ingest(memoryEvent(f.refs[0]!, f.wall.read())).snapshot.stateGeneration, 0);
  assert.equal(host.tick().stateGeneration, 0); assert.equal(host.resume().stateGeneration, 0);
  const first = projectAffectModulation(host); assert.equal(first.status, 'available');
  if (first.status !== 'available' || first.selected !== 'affect') assert.fail('native affect projection required');
  assert.equal(first.stateGeneration, 0);
  const reset = host.reset(); bodyCleared(reset, 1); assert.equal(reset.stateGeneration, 1);
  f.sample(90, 110); assert.equal(host.ingestBody().snapshot.stateGeneration, 1);
  const current = projectAffectModulation(host); assert.equal(current.status, 'available');
  if (current.status !== 'available' || current.selected !== 'affect') assert.fail('fresh private projection required');
  assert.equal(current.stateGeneration, 1); assert.equal(current.stateGeneration, host.readPrivate().stateGeneration);
  assert.equal(current.visibility, 'PRIVATE_SHADOW_ONLY');
  assert.equal(projectAffectModulation({ ...host }).status, 'unavailable');
  assert.equal(first.stateGeneration, 0, 'historical result must not be rewritten');
  host.close(); const closed = host.readPrivate(); bodyCleared(closed, 2); assert.equal(closed.stateGeneration, 2);
});
