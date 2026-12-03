import assert from 'node:assert/strict';
import test from 'node:test';
import type { TestContext } from 'node:test';
import { createHash } from 'node:crypto';
import { mkdtempSync, realpathSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { isAbsolute, join, relative, sep } from 'node:path';
import { fileURLToPath } from 'node:url';
import { AnchoredVault } from '../src/anchored-vault.ts';
import { generateKeySet } from '../src/anchored-codec.ts';
import { LocalSqliteAuthority } from '../src/local-sqlite-authority.ts';
import { createManualLiveChoiceClock } from '../src/passive-time.ts';
import { createAffectNetwork, loadAffectWeights } from '../src/affect-network.ts';
import { createAffectFeatureShadow, readAffectFeatureShadow, captureAffectFeatureShadowCurrent } from '../src/affect-feature-shadow.ts';
import type { AffectFeatureShadow, AffectFeatureShadowConfig } from '../src/affect-feature-shadow.ts';
import { AFFECT_FEATURE_SCHEMA } from '../src/affect-feature-contract.ts';
import type { AffectChannel, AffectFeatureEvent } from '../src/affect-feature-contract.ts';
import { CoreError } from '../src/validation.ts';
import type { SourceRef } from '../src/contracts.ts';

const WHO = { tenantId: 'synthetic-affect', subjectId: 'subject', personaId: 'persona', relationshipId: 'private' };
function weights(bias = 0.03) {
  const h = 8, parts = [[3 * h * 48, 0.015], [3 * h * h, 0.01], [3 * h, 0.001], [3 * h, 0.002],
    [h, 20_000], [16 * h, 0.025], [16, bias]] as const;
  const bytes = Buffer.alloc((3 * h * h + 167 * h + 16) * 4);
  let offset = 0;
  for (const [count, value] of parts) for (let n = 0; n < count; n++, offset += 4) bytes.writeFloatLE(value, offset);
  assert.equal(offset, bytes.byteLength);
  const expectedSha256 = createHash('sha256').update(bytes).digest('hex');
  const opaque = loadAffectWeights({ format: 'affect-leaky-gru-v1', featureSchema: AFFECT_FEATURE_SCHEMA,
    hiddenSize: h, weightsSha256: expectedSha256 }, bytes, expectedSha256);
  return { weights: opaque, expectedSha256 };
}
function fixture(t: TestContext, maxFeatureAgeMs = 20_000) {
  const parent = realpathSync(tmpdir()), source = realpathSync(fileURLToPath(new URL('../', import.meta.url)));
  assert(!parent.split(/[/\\]/u).some(part => /^onedrive(?:\s|$)/iu.test(part)));
  const local = relative(source, parent);
  assert(local === '..' || local.startsWith('..' + sep) || isAbsolute(local), 'TEMP_MUST_BE_OUTSIDE_SOURCE');
  const root = mkdtempSync(join(parent, 'affect-feature-native-')); t.diagnostic('AFFECT_NATIVE_TEMP_RETAINED: ' + root);
  let hook: (() => void) | undefined, wallCalls = 0;
  const wall = createManualLiveChoiceClock(100_000, () => { wallCalls++; const fn = hook; hook = undefined; fn?.(); });
  const mono = createManualLiveChoiceClock(1_000), keys = generateKeySet();
  const authority = LocalSqliteAuthority.create({ directory: join(root, 'authority'), authorityId: 'synthetic', custodyDomain: 'synthetic-custody' });
  const vault = AnchoredVault.create({ directory: join(root, 'vault'), vaultId: 'synthetic', identity: 'synthetic',
    storageDomain: 'synthetic-storage', authority, keys, schemaVersion: 2 }, 4,
  { clock: { wall: wall.sample, monotonic: mono.read } });
  const store = vault.store, scope = store.ensureScope(WHO), hosts: AffectFeatureShadow[] = [];
  const publish = (name: string, assistant = false, validTo: number | null = null, parentRef?: SourceRef) => {
    const event = parentRef ?? store.acceptEvent(scope, { source: 'synthetic-affect', eventKey: name,
      evidence: { speakerId: assistant ? 'assistant' : WHO.subjectId, speakerRole: assistant ? 'assistant' : 'subject',
        mode: assistant ? 'observation' : 'self_report', selectedText: 'SYNTHETIC_SECRET_BODY_' + name, occurredAt: null } });
    const job = store.beginJob(scope, [event]), lease = store.claimLease(scope, job.id, 1_000);
    store.propose(scope, job.id, lease.token, { kind: 'claim', basis: assistant ? 'observation' : 'self_report',
      statement: 'SYNTHETIC_SECRET_STATEMENT_' + name, validFrom: null, validTo });
    const receipt = store.publish(scope, job.id, lease.token);
    return { event: { id: event.id, revision: event.revision }, ref: { id: receipt.id, revision: 1 } };
  };
  const model = weights();
  const mount = (refs: readonly SourceRef[], extra: Partial<AffectFeatureShadowConfig> = {}) => {
    const host = createAffectFeatureShadow({ vault, run: store.beginRun(scope), identity: WHO, refs,
      ...model, clock: mono.sample, clockDomain: 'synthetic-monotonic', maxFeatureAgeMs, ...extra });
    hosts.push(host); return host;
  };
  t.after(() => { for (const host of hosts) host.close(); vault.close(); authority.close(); keys.storageDEK.fill(0); keys.ingressKey.fill(0); });
  return { wall, mono, store, scope, vault, publish, mount, model, onWall(fn: () => void) { hook = fn; }, get wallCalls() { return wallCalls; } };
}
function event(ref: SourceRef, channel: AffectChannel = 'context', observedAtWallMs = 100_000): AffectFeatureEvent {
  const values = Array<number>(16).fill(0), mask = Array<boolean>(16).fill(false);
  const slot = { interaction: 2, memory: 5, context: 8, reasoning: 11, cache: 14 }[channel];
  values[slot] = slot === 5 || slot === 11 ? -0.8 : 0.8; mask[slot] = true;
  const self = channel === 'reasoning' || channel === 'cache';
  return { schema: AFFECT_FEATURE_SCHEMA, channel, origin: self ? 'self-generated' : 'external', private: self,
    refs: [{ ...ref }], observedAtWallMs, values, mask };
}
const invalid = (error: unknown) => error instanceof CoreError && error.code === 'AFFECT_FEATURE_INVALID';
const readIdentity = (state: ReturnType<AffectFeatureShadow['readPrivate']>) => ({
  modelDigest: state.modelDigest, stateGeneration: state.stateGeneration, asOfMonotonicMs: state.asOfMonotonicMs });

test('captured AFFECT current checks preserve the original network interval and passive reads invoke no clock observer', t => {
  const f = fixture(t), a = f.publish('captured-current'), host = f.mount([a.ref]);
  const accepted = host.ingest(event(a.ref)), expected = readIdentity(accepted.snapshot);
  const capture = captureAffectFeatureShadowCurrent(host, expected); assert(capture);
  for (const elapsed of [100, 300, 600]) {
    f.wall.advanceTo(100_000 + elapsed); f.mono.advanceTo(1000 + elapsed);
    const before = f.wallCalls;
    assert.equal(capture.timeCurrent(), true); assert.equal(f.wallCalls, before);
    assert.equal(capture.current(), true); assert(f.wallCalls > before, 'ordinary current retains original Store callbacks');
    assert(captureAffectFeatureShadowCurrent(host, expected), 'current must not advance lastAdvance');
  }
  const reference = createAffectNetwork(f.model.weights); t.after(() => reference.close());
  const first = event(a.ref), ages = Array<number>(16).fill(0); ages[8] = 600;
  reference.step({ values: first.values, mask: first.mask, agesMs: Array<number>(16).fill(0), elapsedMs: 0, event: true });
  const prediction = reference.step({ values: first.values, mask: first.mask, agesMs: ages, elapsedMs: 600, event: false });
  assert.equal(prediction.status, 'available');
  assert.deepEqual(host.readPrivate().predictions, prediction.status === 'available' ? prediction.predictions : null);
  assert.equal(capture.timeCurrent(), true, 'a same-origin pure tick neither changes captured numbers nor renews their TTL');
});

test('captured AFFECT identity rejects fake hosts, traps and changed roots or generations', t => {
  const f = fixture(t), a = f.publish('first'), b = f.publish('second');
  for (const change of ['ingest', 'reset', 'pause', 'weights', 'close'] as const) {
    const host = f.mount([a.ref, b.ref]), state = host.ingest(event(a.ref)).snapshot, expected = readIdentity(state);
    const capture = captureAffectFeatureShadowCurrent(host, expected); assert(capture);
    assert.equal(captureAffectFeatureShadowCurrent({ readPrivate: host.readPrivate }, expected), null);
    assert.equal(captureAffectFeatureShadowCurrent(host, { ...expected, asOfMonotonicMs: 999 }), null);
    let traps = 0;
    assert.equal(captureAffectFeatureShadowCurrent(host, { ...expected, get stateGeneration() { traps++; return 0; } }), null);
    assert.equal(traps, 0);
    if (change === 'ingest') host.ingest(event(b.ref, 'context'));
    else if (change === 'weights') host.replaceWeights(weights(.07));
    else host[change]();
    assert.equal(capture.current(), false); assert.equal(capture.timeCurrent(), false);
  }
});

test('captured AFFECT keeps earliest retained expiry and original withdrawal or reentry failure', t => {
  const f = fixture(t, 1000), a = f.publish('earliest'), b = f.publish('newer'), host = f.mount([a.ref, b.ref]);
  host.ingest(event(a.ref)); f.wall.advanceTo(100_500); f.mono.advanceTo(1500);
  const state = host.ingest(event(b.ref, 'context', 100_500)).snapshot;
  const capture = captureAffectFeatureShadowCurrent(host, readIdentity(state)); assert(capture);
  f.wall.advanceTo(101_000); f.mono.advanceTo(2000);
  assert.equal(capture.timeCurrent(), false); assert.equal(host.readPrivate().reason, 'feature-expired');
  const g = fixture(t), original = g.publish('withdrawn'), withdrawn = g.mount([original.ref]);
  const revoked = captureAffectFeatureShadowCurrent(withdrawn, readIdentity(withdrawn.ingest(event(original.ref)).snapshot)); assert(revoked);
  g.store.revoke(g.scope, original.event); assert.equal(revoked.current(), false); assert.equal(revoked.timeCurrent(), false);
  const h = fixture(t), source = h.publish('reentered'), reentered = h.mount([source.ref]);
  const busy = captureAffectFeatureShadowCurrent(reentered, readIdentity(reentered.ingest(event(source.ref)).snapshot)); assert(busy);
  h.onWall(() => reentered.reset()); assert.equal(busy.current(), false); assert.equal(busy.timeCurrent(), false);
});

test('native source identity, private masking and exact event/read/tick elapsed agree with one native network', t => {
  const f = fixture(t), a = f.publish('a'), b = f.publish('b'), host = f.mount([a.ref, b.ref]);
  const expected = createAffectNetwork(f.model.weights); t.after(() => expected.close());
  const first = event(a.ref), accepted = host.ingest(first);
  assert.equal(accepted.status, 'accepted'); assert.equal(accepted.snapshot.visibility, 'PRIVATE_SHADOW_ONLY');
  assert.equal(accepted.snapshot.mask[0], false); assert.equal(accepted.snapshot.mask[1], false);
  assert.equal(accepted.snapshot.missingReasons[0], 'native-body-unbound');
  assert(!JSON.stringify(accepted).includes('SYNTHETIC_SECRET'));
  const direct = (frame: Parameters<typeof expected.step>[0]) => {
    const result = expected.step(frame); assert.equal(result.status, 'available');
    if (result.status !== 'available') throw new Error('UNEXPECTED_NATIVE_NETWORK_FAILURE');
    return result.predictions;
  };
  assert.deepEqual(accepted.snapshot.predictions, direct({ values: first.values, mask: first.mask,
    agesMs: Array<number>(16).fill(0), elapsedMs: 0, event: true }));
  f.wall.advanceTo(100_250); f.mono.advanceTo(1_250);
  const ages = Array<number>(16).fill(0); ages[8] = 250;
  assert.deepEqual(host.readPrivate().predictions, direct({ values: first.values, mask: first.mask, agesMs: ages, elapsedMs: 250, event: false }));
  f.wall.advanceTo(100_500); f.mono.advanceTo(1_500); ages[8] = 500;
  assert.deepEqual(host.tick().predictions, direct({ values: first.values, mask: first.mask, agesMs: ages, elapsedMs: 250, event: false }));
  const second = event(b.ref, 'memory', 100_500), combinedValues = [...first.values], combinedMask = [...first.mask];
  combinedValues[5] = second.values[5]!; combinedMask[5] = true;
  assert.deepEqual(host.ingest(second).snapshot.predictions, direct({ values: combinedValues, mask: combinedMask,
    agesMs: ages, elapsedMs: 0, event: true }));
  assert.equal(readAffectFeatureShadow({ readPrivate: host.readPrivate }), null);
  assert.equal(Object.hasOwn(host, 'display'), false); assert.equal(Object.hasOwn(host, 'public'), false);
});

test('native clock mutation cannot redirect copied caller feature values, refs, or wall time', t => {
  const f = fixture(t), a = f.publish('original'), b = f.publish('replacement'), host = f.mount([a.ref, b.ref]);
  const original = event(a.ref), mutable = { ...original, values: [...original.values], mask: [...original.mask], refs: [{ ...a.ref }] };
  f.onWall(() => { mutable.values[8] = 0.1; mutable.refs[0] = b.ref; mutable.observedAtWallMs = 0; });
  const result = host.ingest(mutable); assert.equal(result.status, 'accepted');
  assert.equal(result.snapshot.values[8], 0.8); assert.deepEqual(result.snapshot.provenance[8]!.refs, [a.ref]);
  assert.equal(result.snapshot.provenance[8]!.observedAtWallMs, 100_000);
  let hooks = 0; const calls = f.wallCalls;
  assert.throws(() => host.ingest({ ...original, get values() { hooks++; return []; } }), invalid);
  assert.equal(hooks, 0); assert.equal(f.wallCalls, calls);
});

test('repeated active resume leaks the same total time as one tick and does not skip or repeat the next event interval', t => {
  const f = fixture(t), a = f.publish('resume-a'), b = f.publish('resume-b');
  const resumed = f.mount([a.ref, b.ref]), ticked = f.mount([a.ref, b.ref]);
  const initial = resumed.ingest(event(a.ref));
  assert.equal(initial.status, 'accepted'); assert.equal(ticked.ingest(event(a.ref)).status, 'accepted');
  const near = (actual: readonly number[] | null, expected: readonly number[] | null) => {
    assert(actual !== null && expected !== null); assert.equal(actual.length, 16); assert.equal(expected.length, 16);
    for (let slot = 0; slot < 16; slot++) assert(Math.abs(actual[slot]! - expected[slot]!) < 1e-7, `prediction slot ${slot}`);
  };
  for (const elapsed of [100, 250, 500]) {
    f.wall.advanceTo(100_000 + elapsed); f.mono.advanceTo(1_000 + elapsed);
    assert.equal(resumed.resume().status, 'available');
  }
  const expected = ticked.tick(), actual = resumed.readPrivate();
  near(actual.predictions, expected.predictions);
  assert(initial.snapshot.predictions !== null && expected.predictions !== null);
  assert(expected.predictions.some((value, slot) => Math.abs(value - initial.snapshot.predictions![slot]!) > 1e-7),
    'nonzero native fixture must distinguish leaked state from the state frozen at ingestion');
  near(resumed.resume().predictions, expected.predictions); // Same timestamp adds neither time nor a GRU event.
  assert.equal(actual.consumedRootsAndChannels, 1); assert.equal(actual.contributions.length, 1);
  f.wall.advanceTo(100_800); f.mono.advanceTo(1_800);
  const next = event(b.ref, 'context', 100_800), resumedNext = resumed.ingest(next), tickedNext = ticked.ingest(next);
  assert.equal(resumedNext.status, 'accepted'); assert.equal(tickedNext.status, 'accepted');
  near(resumedNext.snapshot.predictions, tickedNext.snapshot.predictions);
  assert.equal(resumedNext.snapshot.asOfMonotonicMs, 1_800);
  assert.equal(resumedNext.snapshot.consumedRootsAndChannels, 2);
});

test('paused resume keeps cleared latent state and consumed roots while a fresh event starts from the reset state', t => {
  const f = fixture(t), a = f.publish('pause-a'), b = f.publish('pause-b'), host = f.mount([a.ref, b.ref]);
  assert.equal(host.ingest(event(a.ref)).status, 'accepted');
  const paused = host.pause(); assert.equal(paused.reason, 'paused'); assert.equal(paused.predictions, null);
  f.wall.advanceTo(100_500); f.mono.advanceTo(1_500);
  const resumed = host.resume(); assert.equal(resumed.reason, 'no-features'); assert.equal(resumed.predictions, null);
  assert(resumed.mask.every(known => !known)); assert.equal(resumed.consumedRootsAndChannels, 1);
  assert.equal(resumed.asOfMonotonicMs, 1_500); assert.equal(host.ingest(event(a.ref)).status, 'duplicate');
  const fresh = f.mount([a.ref, b.ref]), next = event(b.ref, 'context', 100_500);
  const original = host.ingest(next), reference = fresh.ingest(next);
  assert.equal(original.status, 'accepted'); assert.equal(reference.status, 'accepted');
  assert.deepEqual(original.snapshot.predictions, reference.snapshot.predictions);
  assert.equal(original.snapshot.consumedRootsAndChannels, 2);
  assert.equal(reference.snapshot.consumedRootsAndChannels, 1);
});

test('same root through another memory, reset, pause and weight rollback never becomes a new channel event', t => {
  const f = fixture(t), a = f.publish('original'), derived = f.publish('derived', false, null, a.ref);
  const host = f.mount([a.ref, derived.ref]), original = event(a.ref);
  assert.equal(host.ingest(original).status, 'accepted');
  assert.equal(host.ingest(event(derived.ref)).status, 'duplicate');
  host.reset(); assert.equal(host.ingest(original).status, 'duplicate');
  host.pause(); host.resume(); assert.equal(host.ingest(original).status, 'duplicate');
  const replacement = weights(-0.2); host.replaceWeights(replacement); host.replaceWeights(f.model);
  assert.equal(host.ingest(original).status, 'duplicate');
  assert.equal(host.readPrivate().consumedRootsAndChannels, 1);
  assert.equal(host.ingest(event(a.ref, 'memory')).status, 'accepted');
  assert.equal(host.readPrivate().consumedRootsAndChannels, 2);
  assert.throws(() => host.replaceWeights({ ...replacement, expectedSha256: f.model.expectedSha256 }), invalid);
  assert.equal(host.readPrivate().modelDigest, f.model.expectedSha256);
});

test('self-generated data remain private and attenuated; assistant roots cannot acquire external authority', t => {
  const f = fixture(t), external = f.publish('self-report'), self = f.publish('assistant', true), host = f.mount([external.ref, self.ref]);
  assert.throws(() => host.ingest(event(self.ref)), invalid);
  const generated = host.ingest(event(self.ref, 'reasoning'));
  assert.equal(generated.status, 'accepted'); assert(Math.abs(generated.snapshot.values[11]! + 0.08) < 1e-12);
  assert.equal(generated.snapshot.provenance[11]!.private, true); assert.equal(generated.snapshot.provenance[11]!.gain, 0.1);
  assert.equal(generated.snapshot.attribution, 'NOT_ESTIMATED');
  assert.throws(() => host.ingest({ ...event(self.ref, 'reasoning'), origin: 'external' }), invalid);
  assert.equal(host.ingest(event(external.ref)).status, 'accepted');
});

test('overwriting one slot with a new root cannot renew an older hidden-state contribution', t => {
  const f = fixture(t, 200), a = f.publish('older'), b = f.publish('newer'), host = f.mount([a.ref, b.ref]);
  host.ingest(event(a.ref)); f.wall.advanceTo(100_100); f.mono.advanceTo(1_100);
  host.ingest(event(b.ref, 'context', 100_100));
  assert.equal(host.readPrivate().contributions.length, 2);
  f.wall.advanceTo(100_200); f.mono.advanceTo(1_200);
  const expired = host.tick(); assert.equal(expired.status, 'unavailable'); assert.equal(expired.reason, 'feature-expired');
  assert.equal(expired.predictions, null); assert(expired.mask.every(value => value === false));
  assert.equal(expired.contributions.length, 0); assert.equal(expired.consumedRootsAndChannels, 2);
  assert.equal(host.reset().reason, 'feature-expired'); assert.equal(host.replaceWeights(weights()).reason, 'feature-expired');
});

test('unconsumed grant ancestor expiry and native withdrawal fence the whole owner permanently', t => {
  for (const reason of ['expiry', 'withdrawal'] as const) {
    const f = fixture(t), a = f.publish('used-' + reason), ancestor = f.publish('ancestor-' + reason, false, 100_500);
    const child = f.publish('child-' + reason, false, null, ancestor.ref), host = f.mount([a.ref, child.ref]);
    host.ingest(event(a.ref));
    if (reason === 'expiry') f.wall.advanceTo(100_500); else f.store.revoke(f.scope, ancestor.event);
    const stopped = host.readPrivate(); assert.equal(stopped.reason, 'source-unavailable'); assert.equal(stopped.predictions, null);
    assert.equal(host.reset().reason, 'source-unavailable'); assert.equal(host.resume().reason, 'source-unavailable');
    assert.equal(host.replaceWeights(weights()).reason, 'source-unavailable'); assert.equal(stopped.consumedRootsAndChannels, 1);
  }
});

test('clock callback reentry fences the outer attempt without consuming or applying its event', t => {
  const f = fixture(t), a = f.publish('reentry'), host = f.mount([a.ref]);
  f.onWall(() => { assert.equal(host.tick().reason, 'reentry'); });
  const result = host.ingest(event(a.ref)); assert.equal(result.status, 'unavailable');
  assert.equal(result.snapshot.reason, 'reentry'); assert.equal(result.snapshot.consumedRootsAndChannels, 0);
  assert.equal(host.reset().reason, 'reentry');
});
