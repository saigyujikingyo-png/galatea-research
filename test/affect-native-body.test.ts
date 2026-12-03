import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { mkdtempSync, realpathSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { isAbsolute, join, relative, sep } from 'node:path';
import { test } from 'node:test';
import type { TestContext } from 'node:test';
import { fileURLToPath } from 'node:url';
import { AnchoredVault } from '../src/anchored-vault.ts';
import { generateKeySet } from '../src/anchored-codec.ts';
import { LocalSqliteAuthority } from '../src/local-sqlite-authority.ts';
import { createManualLiveChoiceClock, systemWall } from '../src/passive-time.ts';
import { BodyStateOwner } from '../src/body-state.ts';
import type { BodyChannel, BodyMissingReason } from '../src/body-state.ts';
import { createAffectBodySource } from '../src/affect-body-source.ts';
import type { AffectBodyConfig } from '../src/affect-body-source.ts';
import { createAffectNetwork, loadAffectWeights } from '../src/affect-network.ts';
import { createAffectFeatureShadow, readAffectFeatureShadow } from '../src/affect-feature-shadow.ts';
import type { AffectFeatureShadow, AffectFeatureShadowConfig, AffectShadowSnapshot } from '../src/affect-feature-shadow.ts';
import { projectAffectModulation } from '../src/affect-modulation-shadow.ts';
import type { AffectFeatureEvent } from '../src/affect-feature-contract.ts';
import type { SourceRef } from '../src/contracts.ts';
import { CoreError } from '../src/validation.ts';

// Native owners, publishers, clocks, vaults, grants and the real network; all data/weights synthetic-untrained.
// Root's runner supplies TEMP/TMP/TMPDIR outside source/OneDrive. No fixture or failed run is removed.
const WHO = { tenantId: 'synthetic-affect-body', subjectId: 'subject', personaId: 'persona', relationshipId: 'private' };
const DOMAIN = 'synthetic-native-body-monotonic';
function syntheticWeights(bias = 0.05) {
  const h = 8, bytes = Buffer.alloc((3 * h * h + 167 * h + 16) * 4);
  let offset = 0;
  for (const [count, value] of [[3 * h * 48, 0.02], [3 * h * h, 0.03], [3 * h, 0.01],
    [3 * h, 0.02], [h, 1000], [16 * h, 0.1], [16, bias]]) {
    for (let i = 0; i < count!; i++, offset += 4) bytes.writeFloatLE(value!, offset);
  }
  assert.equal(offset, bytes.byteLength);
  const expectedSha256 = createHash('sha256').update(bytes).digest('hex');
  const weights = loadAffectWeights({ format: 'affect-leaky-gru-v1', featureSchema: 'affect-feature16-v1', hiddenSize: h,
    weightsSha256: expectedSha256 }, bytes, expectedSha256);
  return { weights, expectedSha256 };
}
function fixture(t: TestContext, bodyTtl = 1000) {
  const parent = realpathSync(tmpdir()), sourceTree = realpathSync(fileURLToPath(new URL('../', import.meta.url)));
  const local = relative(sourceTree, parent);
  assert(local === '..' || local.startsWith('..' + sep) || isAbsolute(local), 'TEMP_MUST_BE_OUTSIDE_SOURCE');
  assert(!parent.split(/[/\\]/u).some(part => /^onedrive(?:\s|$)/iu.test(part)));
  const root = mkdtempSync(join(parent, 'affect-native-body-'));
  writeFileSync(join(root, 'INDEX.md'), 'Synthetic native Body/vault fixtures; retained. No live sensor, private input or trained model.\n');
  t.diagnostic('AFFECT_NATIVE_BODY_TEMP_RETAINED: ' + root);
  let monoHook: (() => void) | undefined, wallHook: (() => void) | undefined, monoCalls = 0, wallCalls = 0;
  const mono = createManualLiveChoiceClock(1000, () => { monoCalls++; const fn = monoHook; monoHook = undefined; fn?.(); });
  const wall = createManualLiveChoiceClock(100_000, () => { wallCalls++; const fn = wallHook; wallHook = undefined; fn?.(); });
  const channel: BodyChannel = Object.freeze({ id: 'approved-fixture-channel', unit: 'fixture-unit', calibrationVersion: 'synthetic-v1',
    low: 0, high: 100, fastTauMs: 10, slowTauMs: 100, maxAgeMs: bodyTtl });
  const owner = new BodyStateOwner({ deviceId: 'synthetic-device', clockDomain: DOMAIN, clock: mono.sample, channels: [channel] });
  const binding = { sourceId: 'synthetic-source', bootId: 'synthetic-boot' }, publisher = owner.bindSource(binding);
  let sequence = 0;
  const publishBody = (value: number | BodyMissingReason) => publisher.ingest({ ...binding, sequence: ++sequence,
    observedAtMs: mono.read(), readings: [typeof value === 'number' ? { channelId: channel.id, kind: 'value', value }
      : { channelId: channel.id, kind: 'unknown', reason: value }] });
  publishBody(80);
  const initial = owner.snapshot(); assert(initial.source);
  const bodyConfig: AffectBodyConfig = { purpose: 'BODY_OBSERVATION_FOR_PRIVATE_AFFECT', owner, channel, clock: mono.sample,
    expected: { ownerEpoch: initial.ownerEpoch, deviceId: initial.deviceId, clockDomain: initial.clockDomain,
      sourceId: initial.source.sourceId, bootId: initial.source.bootId, sourceEpoch: initial.source.epoch } };
  const keys = generateKeySet(), authority = LocalSqliteAuthority.create({ directory: join(root, 'authority'), authorityId: 'synthetic', custodyDomain: 'synthetic-native-body-custody' });
  const vault = AnchoredVault.create({ directory: join(root, 'vault'), vaultId: 'synthetic', identity: 'synthetic', storageDomain: 'synthetic-native-body-storage',
    authority, keys, schemaVersion: 2 }, 4, { clock: { wall: wall.sample, monotonic: mono.read } });
  const store = vault.store, scope = store.ensureScope(WHO), hosts: AffectFeatureShadow[] = [], model = syntheticWeights();
  const publish = (name: string, validTo: number | null = null, parentRef?: SourceRef) => {
    const event = parentRef ?? store.acceptEvent(scope, { source: 'synthetic', eventKey: name,
      evidence: { speakerId: WHO.subjectId, speakerRole: 'subject', mode: 'self_report', selectedText: 'SYNTHETIC_SECRET_' + name, occurredAt: null } });
    const job = store.beginJob(scope, [event]), lease = store.claimLease(scope, job.id, 1000);
    store.propose(scope, job.id, lease.token, { kind: 'claim', basis: 'self_report', statement: 'SYNTHETIC_SECRET_' + name, validFrom: null, validTo });
    return { event: { id: event.id, revision: event.revision }, ref: { id: store.publish(scope, job.id, lease.token).id, revision: 1 } };
  };
  const config = (refs: readonly SourceRef[], extra: Partial<AffectFeatureShadowConfig> = {}): AffectFeatureShadowConfig =>
    ({ vault, run: store.beginRun(scope), identity: WHO, refs, ...model, clockDomain: DOMAIN, clock: mono.sample,
      maxFeatureAgeMs: 10_000, body: bodyConfig, ...extra });
  const mount = (refs: readonly SourceRef[], extra: Partial<AffectFeatureShadowConfig> = {}) => {
    const host = createAffectFeatureShadow(config(refs, extra)); hosts.push(host); return host;
  };
  t.after(() => { monoHook = undefined; wallHook = undefined; for (const host of hosts) host.close();
    owner.close(); vault.close(); authority.close(); keys.storageDEK.fill(0); keys.ingressKey.fill(0); });
  return { mono, wall, channel, owner, publisher, binding, publishBody, bodyConfig, store, scope, vault, publish, config, mount, model,
    onMono(fn: () => void) { monoHook = fn; }, onWall(fn: () => void) { wallHook = fn; },
    advance(ms: number) { mono.advanceTo(mono.read() + ms); wall.advanceTo(wall.read() + ms); },
    counts: () => ({ mono: monoCalls, wall: wallCalls }) };
}
function event(ref: SourceRef, observedAtWallMs = 100_000, channel: 'context' | 'memory' = 'context'): AffectFeatureEvent {
  const values = Array<number>(16).fill(0), mask = Array<boolean>(16).fill(false), slot = channel === 'context' ? 8 : 4;
  values[slot] = 0.75; mask[slot] = true;
  return { schema: 'affect-feature16-v1', channel, origin: 'external', private: true, refs: [ref], observedAtWallMs, values, mask };
}
const affectError = (error: unknown) => error instanceof CoreError && error.code.startsWith('AFFECT_');
function cleared(snapshot: AffectShadowSnapshot) {
  assert.equal(snapshot.status, 'unavailable'); assert.equal(snapshot.predictions, null);
  assert(snapshot.mask.every(value => !value)); assert(snapshot.values.every(value => value === 0));
  assert.equal(snapshot.body, null); assert.equal(snapshot.bodyContributionsExpireAtMonotonicMs, null);
  assert(snapshot.provenance.every(value => value === null)); assert.deepEqual(snapshot.contributions, []);
}

test('default source host stays masked and unconfigured Body ingestion has no callback or state effect', t => {
  const f = fixture(t), a = f.publish('default'), { body: _body, ...config } = f.config([a.ref]);
  const host = createAffectFeatureShadow(config); t.after(() => host.close());
  const first = host.ingest(event(a.ref)); assert.equal(first.status, 'accepted');
  const counts = f.counts(), absent = host.ingestBody();
  assert.equal(absent.status, 'unavailable'); assert.equal(absent.snapshot.reason, 'body-unbound');
  assert.equal(absent.snapshot.predictions, null); assert.deepEqual(f.counts(), counts);
  const after = host.readPrivate(); assert.deepEqual(after.predictions, first.snapshot.predictions);
  assert.equal(after.mask[0], false); assert.equal(after.mask[1], false); assert.equal(after.body, null);
  assert.equal(after.stateGeneration, 0); assert.equal(after.consumedBodySequence, null);
});

test('native normalized Body capture and mixed source/tick events match the real recurrent network', t => {
  const f = fixture(t), a = f.publish('a'), b = f.publish('b'), host = f.mount([a.ref, b.ref]);
  const direct = createAffectNetwork(f.model.weights); t.after(() => direct.close());
  const values = Array<number>(16).fill(0), mask = Array<boolean>(16).fill(false), ages = Array<number>(16).fill(0);
  const check = (snapshot: AffectShadowSnapshot, elapsedMs: number, isEvent: boolean) => {
    const expected = direct.step({ values, mask, agesMs: ages, elapsedMs, event: isEvent });
    assert.equal(expected.status, 'available'); if (expected.status !== 'available') throw new Error('native network unavailable');
    assert.deepEqual(snapshot.predictions, expected.predictions); assert.equal(snapshot.visibility, 'PRIVATE_SHADOW_ONLY');
  };
  values[8] = 0.75; mask[8] = true; check(host.ingest(event(a.ref)).snapshot, 0, true);
  f.advance(20); ages[8] = 20; values[0] = 0.8; values[1] = 0.8; mask[0] = mask[1] = true; ages[0] = ages[1] = 20;
  const body = host.ingestBody(); assert.equal(body.status, 'accepted'); check(body.snapshot, 20, true);
  assert.equal(body.snapshot.body!.observedAtMs, 1000); assert.equal(body.snapshot.body!.capturedAtMonotonicMs, 1020);
  assert.equal(body.snapshot.body!.expiresAtMs, 2000); assert.deepEqual(body.snapshot.provenance.slice(0, 2), [null, null]);
  assert.equal(body.snapshot.consumedRootsAndChannels, 1); assert.equal(body.snapshot.consumedBodySequence, 1);
  assert.equal(body.snapshot.bodyContributionsExpireAtMonotonicMs, 2000);
  assert(Object.isFrozen(body.snapshot.body) && Object.isFrozen(body.snapshot.body!.binding) && Object.isFrozen(body.snapshot.body!.normalized));
  f.advance(30); ages[0] = ages[1] = ages[8] = 50; check(host.tick(), 30, false);
  f.advance(25); ages[0] = ages[1] = ages[8] = 75; values[4] = 0.75; mask[4] = true;
  check(host.ingest(event(b.ref, f.wall.read(), 'memory')).snapshot, 25, true);
  assert(!JSON.stringify(host.readPrivate()).includes('SYNTHETIC_SECRET'));
  const projection = projectAffectModulation(host); assert.equal(projection.selected, 'affect');
  assert.equal(projection.visibility, 'PRIVATE_SHADOW_ONLY'); assert.equal(Object.hasOwn(host, 'public'), false);
  assert.equal(readAffectFeatureShadow({ ...host }), null); assert.equal(projectAffectModulation({ ...host }).selected, 'none');
});

test('pure configuration copies all binding/channel fields before callbacks and ignores owner method overrides', t => {
  const f = fixture(t), a = f.publish('copy'), mutable = { ...f.bodyConfig, expected: { ...f.bodyConfig.expected }, channel: { ...f.channel } };
  let overridden = 0;
  Object.defineProperty(f.owner, 'snapshot', { value: () => { overridden++; throw new Error('caller snapshot'); } });
  Object.defineProperty(f.owner, 'advance', { value: () => { overridden++; throw new Error('implicit advance'); } });
  const counts = f.counts(), source = createAffectBodySource(mutable, f.mono.sample, DOMAIN);
  assert.deepEqual(f.counts(), counts); assert.equal(overridden, 0); // Construction neither samples nor reads.
  f.onMono(() => { mutable.expected.bootId = 'wrong'; mutable.channel.low = -100; });
  const host = f.mount([a.ref], { body: mutable }), capture = host.ingestBody();
  assert.equal(capture.status, 'accepted'); assert.equal(capture.snapshot.body!.binding.bootId, 'synthetic-boot');
  assert.equal(capture.snapshot.body!.channel.low, 0); assert.deepEqual(capture.snapshot.values.slice(0, 2), [0.8, 0.8]);
  assert.equal(source.peek().status, 'available'); assert.equal(overridden, 0);
});

test('fake owners, captures, accessors, wrong identities/channels and clocks cannot inject Body features', t => {
  const f = fixture(t), a = f.publish('hostile'), config = f.config([a.ref]); let callbacks = 0;
  const trap = () => { callbacks++; throw new Error('caller data'); };
  const fakeConfigs: unknown[] = [
    { fast: 0.2, slow: 0.4 }, { ...f.bodyConfig, purpose: 'BODY_OBSERVATION_FOR_EXPLICIT_CHOICE' },
    { ...f.bodyConfig, owner: { snapshot: trap } }, { ...f.bodyConfig, owner: Object.create(BodyStateOwner.prototype) },
    { ...f.bodyConfig, owner: new Proxy(f.owner, { get: trap, getPrototypeOf: trap }) },
    { ...f.bodyConfig, current: trap }, Object.defineProperty({ ...f.bodyConfig }, 'channel', { get: trap }),
    { ...f.bodyConfig, channel: Object.defineProperty({ ...f.channel }, 'low', { get: trap }) },
    { ...f.bodyConfig, clock: () => f.mono.read() }, { ...f.bodyConfig, clock: systemWall },
    { ...f.bodyConfig, clock: createManualLiveChoiceClock(1000).read },
  ];
  for (const key of ['ownerEpoch', 'deviceId', 'sourceId', 'bootId', 'sourceEpoch', 'clockDomain'] as const)
    fakeConfigs.push({ ...f.bodyConfig, expected: { ...f.bodyConfig.expected, [key]: 'different' } });
  for (const key of ['id', 'unit', 'calibrationVersion'] as const)
    fakeConfigs.push({ ...f.bodyConfig, channel: { ...f.channel, [key]: 'different' } });
  for (const key of ['low', 'high', 'fastTauMs', 'slowTauMs', 'maxAgeMs'] as const)
    fakeConfigs.push({ ...f.bodyConfig, channel: { ...f.channel, [key]: f.channel[key] + 1 } });
  for (const body of fakeConfigs) assert.throws(() => Reflect.apply(createAffectFeatureShadow, undefined, [{ ...config, body }]), affectError);
  const host = f.mount([a.ref]);
  for (const input of [f.owner.snapshot(), { values: [0.2, 0.4] }, { current: trap }, undefined])
    assert.throws(() => Reflect.apply(host.ingestBody, host, [input]), affectError);
  const forged = event(a.ref), values = [...forged.values], mask = [...forged.mask]; values[0] = 0.5; mask[0] = true;
  assert.throws(() => host.ingest({ ...forged, values, mask }), affectError);
  assert.equal(callbacks, 0); assert.equal(host.readPrivate().consumedBodySequence, null);
  assert.equal(host.ingestBody().status, 'accepted');
});

test('same sequence never reapplies a GRU even after native filter advance, reset, pause or weights rollback', t => {
  const f = fixture(t), a = f.publish('duplicate'), host = f.mount([a.ref]), reference = f.mount([a.ref]);
  assert.equal(host.ingestBody().status, 'accepted'); reference.ingestBody();
  f.advance(10); f.publishBody(20); // Native new sample; filters initially preserve the previous 80.
  assert.equal(host.ingestBody().status, 'accepted'); reference.ingestBody();
  const original = host.readPrivate().body!;
  f.advance(10); f.owner.advance(); // Same sequence but two different native filtered values now.
  const current = f.owner.snapshot().channels[0]!.normalized!;
  assert.notEqual(current.fast, original.normalized.fast); assert.notEqual(current.fast, current.slow);
  const duplicate = host.ingestBody(); assert.equal(duplicate.status, 'duplicate');
  assert.equal(duplicate.snapshot.body, original); assert.deepEqual(duplicate.snapshot.predictions, reference.tick().predictions);
  assert.equal(duplicate.snapshot.consumedBodySequence, 2); assert.equal(duplicate.snapshot.consumedRootsAndChannels, 0);
  assert.equal(duplicate.snapshot.bodyContributionsExpireAtMonotonicMs, 2000);
  const generation = duplicate.snapshot.stateGeneration;
  host.reset(); assert.equal(host.ingestBody().status, 'duplicate');
  host.pause(); host.resume(); assert.equal(host.ingestBody().status, 'duplicate');
  host.replaceWeights(syntheticWeights(-0.1)); host.replaceWeights(f.model);
  const after = host.ingestBody(); assert.equal(after.status, 'duplicate'); assert.equal(after.snapshot.consumedBodySequence, 2);
  assert.equal(after.snapshot.body, null); assert.equal(after.snapshot.mask[0], false); assert.equal(after.snapshot.stateGeneration, generation + 4);
  f.advance(1); f.publishBody(30); assert.equal(host.ingestBody().status, 'accepted');
});

test('original Body expiry is an independent AND: newer samples cannot renew earlier latent contributions', t => {
  const f = fixture(t, 100), a = f.publish('expiry'), host = f.mount([a.ref]);
  host.ingest(event(a.ref)); host.ingestBody();
  f.advance(50); f.publishBody(20); assert.equal(host.ingestBody().status, 'accepted');
  assert.equal(host.readPrivate().body!.expiresAtMs, 1150);
  assert.equal(host.readPrivate().bodyContributionsExpireAtMonotonicMs, 1100);
  f.advance(49); assert.equal(host.readPrivate().status, 'available');
  f.advance(1); const stopped = host.readPrivate(); cleared(stopped); assert.equal(stopped.reason, 'body-expired');
  assert.equal(stopped.consumedBodySequence, 2); assert.equal(stopped.consumedRootsAndChannels, 1);
  assert.equal(host.reset().reason, 'body-expired'); assert.equal(host.replaceWeights(f.model).reason, 'body-expired');
  assert.equal(host.ingestBody().status, 'unavailable'); assert.equal(projectAffectModulation(host).selected, 'none');
});

test('post-GRU passive check refuses time that reaches the exact original Body deadline during arithmetic', t => {
  const f = fixture(t, 100), a = f.publish('during-math'), host = f.mount([a.ref]), nativeTanh = Math.tanh;
  let moved = false;
  t.mock.method(Math, 'tanh', (value: number) => { if (!moved) { moved = true; f.mono.advanceTo(1100); } return nativeTanh(value); });
  try {
    const result = host.ingestBody(); cleared(result.snapshot); assert.equal(result.status, 'unavailable');
    assert.equal(result.snapshot.reason, 'body-expired'); assert.equal(result.snapshot.consumedBodySequence, 1);
    assert.equal(result.snapshot.stateGeneration, 1);
  } finally { t.mock.restoreAll(); }
  assert.equal(moved, true); assert.equal(host.reset().reason, 'body-expired');
});

test('Store callbacks cannot replace a captured Body sample or extend its original TTL', t => {
  const f = fixture(t, 100), a = f.publish('callback-new-sample'), host = f.mount([a.ref]);
  f.onWall(() => { f.mono.advanceTo(1050); f.publishBody(20); f.mono.advanceTo(1060); f.owner.advance(); });
  const first = host.ingestBody(); assert.equal(first.status, 'accepted');
  assert.equal(first.snapshot.body!.sequence, 1); assert.equal(first.snapshot.body!.expiresAtMs, 1100);
  assert.equal(first.snapshot.body!.capturedAtMonotonicMs, 1000); assert.deepEqual(first.snapshot.values.slice(0, 2), [0.8, 0.8]);
  const next = host.ingestBody(); assert.equal(next.status, 'accepted'); assert.equal(next.snapshot.body!.sequence, 2);
  assert.equal(next.snapshot.body!.expiresAtMs, 1150); assert.equal(next.snapshot.bodyContributionsExpireAtMonotonicMs, 1100);
  assert.notEqual(next.snapshot.values[0], next.snapshot.values[1]);
  f.mono.advanceTo(1100); cleared(host.readPrivate());
});

test('ordinary Body callback precedes native authorization and passive tail never calls the observer again', t => {
  const f = fixture(t), a = f.publish('order'), host = f.mount([a.ref]);
  let ordinary = false, wallObserved = false;
  const counts = f.counts();
  f.onMono(() => { ordinary = true; }); f.onWall(() => { assert.equal(ordinary, true); wallObserved = true; });
  assert.equal(host.ingestBody().status, 'accepted'); assert.equal(wallObserved, true);
  assert.equal(f.counts().mono - counts.mono, 1, 'pre/post native checks must never resample the callbackful clock');
  const before = host.readPrivate().stateGeneration;
  f.onMono(() => { f.store.revoke(f.scope, a.event); });
  const invalid = host.ingestBody(); cleared(invalid.snapshot); assert.equal(invalid.snapshot.reason, 'source-unavailable');
  assert(invalid.snapshot.stateGeneration > before); assert.equal(invalid.snapshot.consumedBodySequence, 1);
});

test('observed UNKNOWN, close, rebind, new boot and native owner clock fault clear all mixed latent permanently', t => {
  for (const mutation of ['unknown', 'close', 'rebind', 'boot', 'clock-fault'] as const) {
    const f = fixture(t), a = f.publish(mutation), host = f.mount([a.ref]);
    host.ingest(event(a.ref)); host.ingestBody(); f.advance(10);
    if (mutation === 'unknown') f.publishBody('permission-denied');
    else if (mutation === 'close') f.owner.close();
    else if (mutation === 'clock-fault') {
      f.onMono(() => { throw new Error('synthetic owner clock failure'); });
      assert.throws(() => f.owner.advance(), (error: unknown) => error instanceof CoreError && error.code === 'BODY_CLOCK');
    } else f.owner.bindSource({ ...f.binding, ...(mutation === 'boot' ? { bootId: 'new-boot' } : {}) });
    const stopped = host.readPrivate(); cleared(stopped); assert.equal(stopped.reason, 'body-unavailable');
    assert.equal(stopped.consumedRootsAndChannels, 1); assert.equal(stopped.consumedBodySequence, 1);
    assert.equal(stopped.stateGeneration, 1); assert.equal(host.reset().reason, 'body-unavailable');
    assert.equal(host.resume().reason, 'body-unavailable'); assert.equal(host.replaceWeights(f.model).reason, 'body-unavailable');
    if (mutation === 'unknown') {
      f.advance(1); f.publishBody(60); assert.equal(host.ingestBody().status, 'unavailable');
      assert.equal(f.mount([a.ref]).ingestBody().status, 'accepted', 'only a newly authorized host can observe recovery');
    }
  }
});

test('Store callback withdrawal/rebinding of a still-captured Body is caught by the native passive tail', t => {
  for (const change of ['unknown', 'rebind', 'expiry'] as const) {
    const f = fixture(t, 100), a = f.publish(change), host = f.mount([a.ref]); host.ingest(event(a.ref));
    f.onWall(() => {
      if (change === 'unknown') { f.mono.advanceTo(1010); f.publishBody('sensor-error'); }
      else if (change === 'rebind') f.owner.bindSource(f.binding);
      else { f.mono.advanceTo(1100); f.publishBody(30); } // Current new reading survives; original capture expired.
    });
    const result = host.ingestBody(); assert.equal(result.status, 'unavailable'); cleared(result.snapshot);
    assert.equal(result.snapshot.reason, change === 'expiry' ? 'body-expired' : 'body-unavailable');
    assert.equal(result.snapshot.consumedBodySequence, null); assert.equal(result.snapshot.consumedRootsAndChannels, 1);
  }
});

test('actual publisher rejects old/conflicting sequences; it cannot make the host consume a fabricated event', t => {
  const f = fixture(t), a = f.publish('sequence'), host = f.mount([a.ref]); host.ingestBody();
  f.advance(10); f.publishBody(20); assert.equal(host.ingestBody().status, 'accepted');
  for (const [sequence, observedAtMs, code] of [[1, 1000, 'BODY_SEQUENCE_OLD'], [2, 1010, 'BODY_SEQUENCE_CONFLICT']] as const) {
    assert.throws(() => f.publisher.ingest({ ...f.binding, sequence, observedAtMs,
      readings: [{ channelId: f.channel.id, kind: 'value', value: 99 }] }), (error: unknown) => error instanceof CoreError && error.code === code);
  }
  const unchanged = host.ingestBody(); assert.equal(unchanged.status, 'duplicate');
  assert.equal(unchanged.snapshot.consumedBodySequence, 2); assert.equal(unchanged.snapshot.stateGeneration, 0);
});

test('Body monotonic age/expiry and source wall age/window remain independent', t => {
  const f = fixture(t, 100), a = f.publish('two-times'), host = f.mount([a.ref]);
  host.ingest(event(a.ref)); host.ingestBody();
  f.wall.advanceTo(100_050); f.mono.advanceTo(1007);
  const read = host.readPrivate(); assert.equal(read.status, 'available');
  assert.deepEqual([read.agesMs[0], read.agesMs[1], read.agesMs[8]], [7, 7, 50]); assert.equal(read.body!.observedAtMs, 1000);
  f.wall.advanceTo(100_200); assert.equal(host.readPrivate().status, 'available', 'wall time cannot expire Body');
  f.mono.advanceTo(1100); assert.equal(host.readPrivate().reason, 'body-expired');
});

test('original memory grant/run and unused ancestor closure remain required when Body is valid', t => {
  for (const mutation of ['ancestor-expiry', 'revoke', 'consent-roundtrip'] as const) {
    const f = fixture(t), a = f.publish('used'), ancestor = f.publish('ancestor', 100_050), child = f.publish('child', null, ancestor.ref);
    const host = f.mount([a.ref, child.ref]); assert.equal(host.ingestBody().status, 'accepted');
    assert.equal(host.readPrivate().consumedRootsAndChannels, 0, 'Body must never create or consume memory evidence');
    if (mutation === 'ancestor-expiry') f.wall.advanceTo(100_050);
    else if (mutation === 'revoke') f.store.revoke(f.scope, ancestor.event);
    else { const consent = f.store.setLearningConsent(f.scope, true); f.store.setLearningConsent(consent, false); }
    const result = host.ingestBody(); cleared(result.snapshot); assert.equal(result.status, 'unavailable');
    assert.equal(result.snapshot.reason, 'source-unavailable'); assert.equal(result.snapshot.consumedBodySequence, 1);
    assert.equal(host.reset().reason, 'source-unavailable'); assert.equal(host.resume().reason, 'source-unavailable');
  }
  const f = fixture(t), a = f.publish('invalid-grant'), base = f.config([a.ref]);
  assert.throws(() => createAffectFeatureShadow({ ...base, refs: [{ ...a.ref, revision: 999 }] }), affectError);
});

test('callback reentry fences the original attempt before it can consume the next native Body sample', t => {
  const f = fixture(t), a = f.publish('reentrant'), host = f.mount([a.ref]); host.ingestBody();
  f.advance(10); f.publishBody(20);
  f.onMono(() => { assert.equal(host.tick().reason, 'reentry'); });
  const result = host.ingestBody(); cleared(result.snapshot); assert.equal(result.snapshot.reason, 'reentry');
  assert.equal(result.snapshot.consumedBodySequence, 1); assert.equal(result.snapshot.stateGeneration, 1);
  assert.equal(host.ingestBody().status, 'unavailable');
});

test('stateGeneration survives unobserved reset/reingest and weights replacement in the original single-read projection', t => {
  const f = fixture(t), a = f.publish('generation'), host = f.mount([a.ref]); host.ingestBody();
  const projected = () => {
    const result = projectAffectModulation(host); assert.equal(result.status, 'available'); assert.equal(result.selected, 'affect');
    if (result.status !== 'available' || result.selected !== 'affect') throw new Error('expected native affect projection');
    return result;
  };
  const before = projected(); assert.equal(before.stateGeneration, 0);
  host.tick(); host.resume(); assert.equal(projected().stateGeneration, 0);
  host.reset(); f.advance(10); f.publishBody(30); host.ingestBody(); // No consumer projection between these operations.
  const reset = projected(); assert.equal(reset.stateGeneration, 1); assert.equal(reset.modelDigest, before.modelDigest);
  host.replaceWeights(syntheticWeights(-0.2)); f.advance(10); f.publishBody(40); host.ingestBody();
  const replaced = projected(); assert.equal(replaced.stateGeneration, 2); assert.notEqual(replaced.modelDigest, reset.modelDigest);
  const counts = f.counts(); assert.equal(projected().stateGeneration, 2); assert.equal(f.counts().mono - counts.mono, 1);
  host.pause(); host.resume(); f.advance(10); f.publishBody(50); host.ingestBody();
  assert.equal(projected().stateGeneration, 3); host.close();
  const closed = host.readPrivate(); cleared(closed); assert.equal(closed.stateGeneration, 4);
  assert.equal(host.reset().stateGeneration, 4); assert.equal(projectAffectModulation(host).selected, 'none');
});
