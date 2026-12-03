import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { mkdtempSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { test } from 'node:test';
import type { TestContext } from 'node:test';
import { generateKeySet } from '../src/anchored-codec.ts';
import { AnchoredVault } from '../src/anchored-vault.ts';
import type { AffectChannel, AffectFeatureEvent } from '../src/affect-feature-contract.ts';
import { createAffectFeatureShadow, readAffectFeatureShadow } from '../src/affect-feature-shadow.ts';
import type { AffectFeatureShadow, AffectShadowSnapshot } from '../src/affect-feature-shadow.ts';
import { projectAffectModulation } from '../src/affect-modulation-shadow.ts';
import { loadAffectWeights } from '../src/affect-network.ts';
import type { CognitiveModulationInput } from '../src/cognitive-modulation.ts';
import type { Evidence, SourceRef } from '../src/contracts.ts';
import { LocalSqliteAuthority } from '../src/local-sqlite-authority.ts';
import { createManualLiveChoiceClock } from '../src/passive-time.ts';
import { claim, publish } from './retrieval-fixtures.ts';

// Independent host-boundary tests against the frozen feature/native-authority contract.
// The runner supplies an isolated TEMP/TMP/TMPDIR outside the source tree. All newly
// generated encrypted fixtures are retained. No network, real weights, data or training.
const identity = { tenantId: 'synthetic-affect', subjectId: 'synthetic-subject',
  personaId: 'synthetic-persona', relationshipId: 'synthetic-relationship' };
const schema = 'affect-feature16-v1' as const;
const code = (expected: string) => (error: unknown) =>
  typeof error === 'object' && error !== null && Reflect.get(error, 'code') === expected;
type MutableEvent = { schema: typeof schema; channel: AffectChannel; origin: 'external' | 'self-generated';
  private: boolean; refs: SourceRef[]; observedAtWallMs: number; values: number[]; mask: boolean[] };

/** A small nonzero fixture in the seven-tensor wire format, independent of the
 * production encoder. It exposes replay/leakage without claiming trained semantics. */
function syntheticWeights(variant = 0) {
  const hidden = 8;
  const tensor = (length: number, scale: number) =>
    Array.from({ length }, (_, index) => ((index + 3 * variant) % 7 + 1) / scale);
  const floats = [
    ...tensor(3 * hidden * 48, 256), ...tensor(3 * hidden * hidden, 128),
    ...tensor(3 * hidden, 64), ...tensor(3 * hidden, 128),
    ...Array.from({ length: hidden }, (_, index) => 1000 + index * 125),
    ...tensor(16 * hidden, 16), ...tensor(16, 64),
  ];
  const bytes = new Uint8Array(floats.length * 4), view = new DataView(bytes.buffer);
  floats.forEach((value, index) => view.setFloat32(index * 4, value, true));
  const expectedSha256 = createHash('sha256').update(bytes).digest('hex');
  const weights = loadAffectWeights({ format: 'affect-leaky-gru-v1', featureSchema: schema,
    hiddenSize: hidden, weightsSha256: expectedSha256 }, bytes, expectedSha256);
  return { weights, expectedSha256 };
}

function nativeAnchoredVault(t: TestContext) {
  assert(!tmpdir().toLowerCase().includes('onedrive'), 'Root must bind the external test directory first');
  const root = mkdtempSync(join(tmpdir(), 'affect-host-boundaries-'));
  let onSample: (() => void) | undefined, samples = 0;
  const monotonic = createManualLiveChoiceClock(10_000, () => { samples++; onSample?.(); });
  const wall = createManualLiveChoiceClock(1_000_000);
  const authority = LocalSqliteAuthority.create({ directory: join(root, 'authority'),
    authorityId: 'synthetic-affect-authority', custodyDomain: 'synthetic-affect-custody' });
  const vault = AnchoredVault.create({ directory: join(root, 'vault'), vaultId: 'synthetic-affect-vault',
    identity: 'synthetic-affect', storageDomain: 'synthetic-affect-storage', authority, keys: generateKeySet() },
  16, { clock: { wall: wall.read, monotonic: monotonic.read } });
  const store = vault.store, scope = store.ensureScope(identity), run = store.beginRun(scope);
  const owners: AffectFeatureShadow[] = [];
  t.after(() => {
    onSample = undefined;
    try { for (const owner of owners) owner.close(); }
    finally { try { vault.close(); } finally { authority.close(); t.diagnostic('AFFECT_SYNTHETIC_ROOT_RETAINED=' + root); } }
  });
  const source = (eventKey: string, patch: Partial<Evidence> = {}): SourceRef => {
    const accepted = store.acceptEvent(scope, { source: 'synthetic-affect', eventKey, evidence: {
      speakerId: identity.subjectId, speakerRole: 'subject', mode: 'self_report',
      selectedText: 'SYNTHETIC_PRIVATE_SOURCE_' + eventKey, occurredAt: wall.read(), ...patch } });
    return { id: accepted.id, revision: accepted.revision };
  };
  const memory = (refs: SourceRef[], label: string, validTo: number | null = null, inference = false): SourceRef =>
    publish(store, scope, refs, { ...claim, statement: 'SYNTHETIC_PRIVATE_DERIVED_' + label, validTo,
      ...(inference ? { kind: 'belief', basis: 'inference' } as const : {}) });
  const grant = (refs: SourceRef[], maxFeatureAgeMs = 10_000) => ({ vault, run: { ...run }, identity: { ...identity },
    refs: refs.map(ref => ({ ...ref })), ...syntheticWeights(), clock: monotonic.sample,
    clockDomain: 'synthetic-affect-monotonic', maxFeatureAgeMs });
  const own = (owner: AffectFeatureShadow) => { owners.push(owner); return owner; };
  const create = (refs: SourceRef[], maxFeatureAgeMs?: number) => own(createAffectFeatureShadow(grant(refs, maxFeatureAgeMs)));
  const advance = (elapsed: number) => {
    monotonic.advanceTo(monotonic.read() + elapsed); wall.advanceTo(wall.read() + elapsed);
  };
  return { vault, store, scope, run, wall, monotonic, source, memory, grant, own, create, advance,
    sampleCount: () => samples, onSample(callback?: () => void) { onSample = callback; } };
}

function event(ref: SourceRef, observedAtWallMs: number, channel: AffectChannel = 'context',
  entries: ReadonlyArray<readonly [number, number]> = [[8, 0.75], [9, 0.25]]): MutableEvent {
  const values = Array<number>(16).fill(0), mask = Array<boolean>(16).fill(false);
  for (const [index, value] of entries) { values[index] = value; mask[index] = true; }
  return { schema, channel, origin: channel === 'reasoning' || channel === 'cache' ? 'self-generated' : 'external',
    private: true, refs: [{ ...ref }], observedAtWallMs, values, mask };
}

function cleared(snapshot: AffectShadowSnapshot) {
  assert.equal(snapshot.status, 'unavailable');
  assert.deepEqual(snapshot.values, Array<number>(16).fill(0));
  assert.deepEqual(snapshot.mask, Array<boolean>(16).fill(false));
  assert(snapshot.provenance.every(value => value === null));
  assert.deepEqual(snapshot.contributions, []);
  assert.equal(snapshot.predictions, null);
  assert.equal(snapshot.evidence, 'none');
}

function permanentlyUnavailable(owner: AffectFeatureShadow, consumed: number) {
  const reason = owner.readPrivate().reason;
  for (const snapshot of [owner.reset(), owner.resume(), owner.replaceWeights(syntheticWeights(1)), owner.tick()]) {
    cleared(snapshot); assert.equal(snapshot.reason, reason); assert.equal(snapshot.consumedRootsAndChannels, consumed);
  }
}

test('native root plus channel is consumed across derived refs, pause, reset and weight replacement', t => {
  const f = nativeAnchoredVault(t), root = f.source('one-root');
  const first = f.memory([root], 'first'), sibling = f.memory([root], 'sibling');
  const owner = f.create([first, sibling]), observed = f.wall.read();
  const accepted = owner.ingest(event(first, observed));
  assert.equal(accepted.status, 'accepted'); assert.equal(accepted.snapshot.consumedRootsAndChannels, 1);
  assert.deepEqual(accepted.snapshot.provenance[8]!.rootEventRefs, [root]);
  f.advance(200);
  const duplicate = owner.ingest(event(sibling, f.wall.read()));
  assert.equal(duplicate.status, 'duplicate');
  assert.equal(duplicate.snapshot.provenance[8]!.observedAtWallMs, observed);
  assert.equal(duplicate.snapshot.agesMs[8], 200);
  assert.equal(duplicate.snapshot.consumedRootsAndChannels, 1);
  cleared(owner.pause()); owner.resume();
  assert.equal(owner.ingest(event(sibling, f.wall.read())).status, 'duplicate');
  cleared(owner.reset());
  assert.equal(owner.ingest(event(first, f.wall.read())).status, 'duplicate');
  const next = syntheticWeights(1), replaced = owner.replaceWeights(next);
  cleared(replaced); assert.equal(replaced.modelDigest, next.expectedSha256);
  assert.equal(owner.ingest(event(sibling, f.wall.read())).status, 'duplicate');
  const anotherChannel = owner.ingest(event(sibling, f.wall.read(), 'memory', [[4, 0.5]]));
  assert.equal(anotherChannel.status, 'accepted'); assert.equal(anotherChannel.snapshot.consumedRootsAndChannels, 2);
});

test('a duplicate with a fresh timestamp cannot renew the original feature lifetime', t => {
  const f = nativeAnchoredVault(t), root = f.source('expiry-root');
  const first = f.memory([root], 'expiry-first'), sibling = f.memory([root], 'expiry-sibling');
  const owner = f.create([first, sibling], 1000), observed = f.wall.read();
  assert.equal(owner.ingest(event(first, observed)).status, 'accepted');
  f.advance(999);
  const duplicate = owner.ingest(event(sibling, f.wall.read()));
  assert.equal(duplicate.status, 'duplicate');
  assert.equal(duplicate.snapshot.provenance[8]!.expiresAtWallMs, observed + 1000);
  f.advance(1);
  const expired = owner.tick(); cleared(expired); assert.equal(expired.reason, 'feature-expired');
  permanentlyUnavailable(owner, 1);
});

test('a later root overwriting the same slots cannot renew the earlier recurrent contribution', t => {
  const f = nativeAnchoredVault(t);
  const first = f.memory([f.source('early-root')], 'early'), later = f.memory([f.source('later-root')], 'later');
  const owner = f.create([first, later], 1000);
  assert.equal(owner.ingest(event(first, f.wall.read())).status, 'accepted');
  f.advance(500);
  const replacement = owner.ingest(event(later, f.wall.read(), 'context', [[8, 0.125]]));
  assert.equal(replacement.status, 'accepted'); assert.equal(replacement.snapshot.values[8], 0.125);
  assert.equal(replacement.snapshot.agesMs[8], 0);
  f.advance(500);
  const expired = owner.tick(); cleared(expired); assert.equal(expired.reason, 'feature-expired');
  permanentlyUnavailable(owner, 2);
});

test('the whole fixed native grant inherits an unused selected memory ancestor deadline', t => {
  const f = nativeAnchoredVault(t), root = f.source('short-parent-root');
  const deadline = f.wall.read() + 1000;
  const parent = f.memory([root], 'short-parent', deadline);
  const child = f.memory([parent], 'long-child', deadline + 9000);
  const unrelated = f.memory([f.source('other-root')], 'other-long-memory', deadline + 9000);
  assert.equal(f.store.receiptSourceWindow(f.run, [child, unrelated]).expiresAt, deadline);
  const owner = f.create([child, unrelated]);
  assert.equal(owner.ingest(event(unrelated, f.wall.read())).status, 'accepted');
  f.advance(999); assert.equal(owner.tick().status, 'available');
  f.advance(1);
  const expired = owner.readPrivate(); cleared(expired); assert.equal(expired.reason, 'source-unavailable');
  permanentlyUnavailable(owner, 1);
});

for (const mutation of ['ancestor-revocation', 'consent-roundtrip', 'closed-vault'] as const)
  test(`original native run and source closure remain fenced after ${mutation}`, t => {
    const f = nativeAnchoredVault(t), root = f.source('revocation-root');
    const parent = f.memory([root], 'parent'), child = f.memory([parent], 'child');
    const owner = f.create([child]);
    assert.equal(owner.ingest(event(child, f.wall.read())).status, 'accepted');
    if (mutation === 'ancestor-revocation') f.store.revoke(f.scope, root);
    else if (mutation === 'consent-roundtrip') {
      const allowed = f.store.setLearningConsent(f.scope, true);
      f.store.setLearningConsent(allowed, false);
      assert.notEqual(f.store.beginRun(f.store.scope(f.scope.id)).runtimeEpoch, f.run.runtimeEpoch);
    } else f.vault.close();
    cleared(owner.readPrivate());
    permanentlyUnavailable(owner, 1);
    assert.equal(owner.ingest(event(child, f.wall.read())).status, 'unavailable');
  });

test('self-generated engineering declarations cannot masquerade as external subject outcomes', t => {
  const f = nativeAnchoredVault(t);
  const generated = f.source('generated', { speakerId: 'synthetic-assistant', speakerRole: 'assistant', mode: 'inference' });
  const generatedRef = f.memory([generated], 'generated', f.wall.read() + 10_000, true);
  const externalRef = f.memory([f.source('subject-report')], 'external');
  const owner = f.create([generatedRef, externalRef]);
  assert.throws(() => owner.ingest(event(generatedRef, f.wall.read(), 'context', [[7, 1]])), code('AFFECT_FEATURE_INVALID'));
  const reasoning = event(generatedRef, f.wall.read(), 'reasoning', [[11, -1], [12, 0.8], [13, 0.5]]);
  for (const invalid of [{ ...reasoning, origin: 'external' }, { ...reasoning, private: false },
    { ...event(externalRef, f.wall.read()), origin: 'self-generated' }])
    assert.throws(() => Reflect.apply(owner.ingest, owner, [invalid]), code('AFFECT_FEATURE_INVALID'));
  const result = owner.ingest(reasoning); assert.equal(result.status, 'accepted');
  assert.equal(result.snapshot.provenance[11]!.gain, 0.1);
  assert.equal(result.snapshot.values[11], -0.1);
  assert(Math.abs(result.snapshot.values[12]! - 0.08) < 1e-12);
  assert.equal(result.snapshot.provenance[11]!.private, true);
  const external = owner.ingest(event(externalRef, f.wall.read(), 'memory', [[4, 0.5], [5, -0.75], [6, 1]]));
  assert.equal(external.status, 'accepted'); assert.equal(external.snapshot.values[5], -0.75);
  assert.equal(external.snapshot.provenance[5]!.gain, 1);
});

test('constructor captures the original complete grant, run, identity and model before clock callbacks', t => {
  const f = nativeAnchoredVault(t);
  const original = f.memory([f.source('original')], 'original'), other = f.memory([f.source('other')], 'other');
  const config = f.grant([original]), originalDigest = config.expectedSha256;
  f.onSample(() => {
    f.onSample(); config.refs[0] = { ...other }; config.run.runtimeEpoch += 100;
    config.identity.subjectId = 'synthetic-wrong-subject'; Object.assign(config, syntheticWeights(1));
  });
  const owner = f.own(createAffectFeatureShadow(config));
  assert.equal(owner.readPrivate().modelDigest, originalDigest);
  assert.throws(() => owner.ingest(event(other, f.wall.read())), code('AFFECT_FEATURE_INVALID'));
  assert.equal(owner.ingest(event(original, f.wall.read())).status, 'accepted');
});

test('ingest copies every nested caller value before an authorized clock can mutate the input', t => {
  const f = nativeAnchoredVault(t);
  const original = f.memory([f.source('captured')], 'captured'), other = f.memory([f.source('mutated')], 'mutated');
  const owner = f.create([original, other]), input = event(original, f.wall.read()), observed = input.observedAtWallMs;
  f.onSample(() => {
    f.onSample(); input.refs[0]!.id = other.id; input.values[8] = 0.01; input.mask[8] = false;
    input.observedAtWallMs++; input.channel = 'cache'; input.origin = 'self-generated'; input.private = false;
  });
  const result = owner.ingest(input); assert.equal(result.status, 'accepted');
  assert.equal(result.snapshot.values[8], 0.75); assert.equal(result.snapshot.mask[8], true);
  const provenance = result.snapshot.provenance[8]!;
  assert.deepEqual(provenance.refs, [original]); assert.equal(provenance.channel, 'context');
  assert.equal(provenance.origin, 'external'); assert.equal(provenance.private, true);
  assert.equal(provenance.observedAtWallMs, observed);
  assert.equal(owner.ingest(event(other, f.wall.read())).status, 'accepted');
});

test('accessors, proxies and non-passive clocks are refused before executing caller code', t => {
  const f = nativeAnchoredVault(t), ref = f.memory([f.source('descriptors')], 'descriptors');
  let executed = 0;
  const getter = () => { executed++; throw new Error('CALLER_CODE_MUST_NOT_RUN'); };
  const config = f.grant([ref]);
  assert.throws(() => createAffectFeatureShadow({ ...config, clock: getter }));
  assert.throws(() => Reflect.apply(createAffectFeatureShadow, undefined,
    [Object.defineProperty({ ...config }, 'refs', { enumerable: true, get: getter })]));
  const owner = f.create([ref]), input = event(ref, f.wall.read()), before = f.sampleCount();
  const accessorVector = [...input.values]; Object.defineProperty(accessorVector, '2', { enumerable: true, get: getter });
  const accessorRef = Object.defineProperty({ ...ref }, 'id', { enumerable: true, get: getter });
  const invalid: unknown[] = [
    Object.defineProperty({ ...input }, 'values', { enumerable: true, get: getter }),
    { ...input, values: accessorVector }, { ...input, refs: [accessorRef] },
    new Proxy(input, { get: getter, ownKeys: getter, getPrototypeOf: getter }),
    { ...input, extra: true },
  ];
  for (const candidate of invalid) assert.throws(() => Reflect.apply(owner.ingest, owner, [candidate]));
  assert.equal(executed, 0); assert.equal(f.sampleCount(), before);
  assert.equal(owner.ingest(input).status, 'accepted', 'rejected declarations must not consume the native root');
});

test('the source-only host has no Body input path or training-artifact authority', t => {
  const f = nativeAnchoredVault(t), ref = f.memory([f.source('source-only')], 'source-only');
  const config = f.grant([ref]), before = f.sampleCount();
  let reads = 0;
  const fakeBody = { snapshot() { reads++; return { fast: 1, slow: 1 }; } };
  for (const invalid of [{ ...config, body: fakeBody }, { ...config, privateSnapshot: { status: 'available' } },
    { ...config, run: { ...config.run, artifactId: 'synthetic-artifact' } }])
    assert.throws(() => Reflect.apply(createAffectFeatureShadow, undefined, [invalid]));
  assert.equal(reads, 0); assert.equal(f.sampleCount(), before);
  const owner = f.create([ref]);
  assert.throws(() => owner.ingest(event(ref, f.wall.read(), 'context', [[0, 1], [8, 0.5]])), code('AFFECT_FEATURE_INVALID'));
  const accepted = owner.ingest(event(ref, f.wall.read())); assert.equal(accepted.status, 'accepted');
  assert.deepEqual(accepted.snapshot.values.slice(0, 2), [0, 0]);
  assert.deepEqual(accepted.snapshot.mask.slice(0, 2), [false, false]);
  assert.deepEqual(accepted.snapshot.missingReasons.slice(0, 2), ['native-body-unbound', 'native-body-unbound']);
});

test('a clock callback failure clears existing state and cannot be reset into a fresh owner', t => {
  const f = nativeAnchoredVault(t), ref = f.memory([f.source('clock-fault')], 'clock-fault'), owner = f.create([ref]);
  assert.equal(owner.ingest(event(ref, f.wall.read())).status, 'accepted');
  f.onSample(() => { throw new Error('SYNTHETIC_CLOCK_FAULT'); });
  cleared(owner.tick()); f.onSample(); permanentlyUnavailable(owner, 1);
});

test('private observations and cloned host methods do not confer a public projection or native identity', t => {
  const f = nativeAnchoredVault(t), ref = f.memory([f.source('private')], 'private'), owner = f.create([ref]);
  const input: AffectFeatureEvent = { ...event(ref, f.wall.read()), private: false };
  assert.equal(owner.ingest(input).status, 'accepted');
  const snapshot = owner.readPrivate();
  assert.equal(snapshot.visibility, 'PRIVATE_SHADOW_ONLY');
  assert.equal(snapshot.stateSemantics, 'LEARNED_PREDICTOR_NOT_EMOTION_SEMANTICS');
  assert.equal(snapshot.attribution, 'NOT_ESTIMATED');
  assert.deepEqual(Object.keys(owner).sort(), ['close', 'ingest', 'ingestBody', 'pause', 'readPrivate', 'replaceWeights', 'reset', 'resume', 'tick']);
  assert.equal(readAffectFeatureShadow({ ...owner }), null);
  assert.equal(readAffectFeatureShadow(snapshot), null);
  let callbacks = 0;
  assert.equal(readAffectFeatureShadow({ readPrivate() { callbacks++; return snapshot; } }), null);
  assert.equal(readAffectFeatureShadow(new Proxy(owner, { get() { callbacks++; return undefined; } })), null);
  assert.equal(callbacks, 0);
  assert.equal(readAffectFeatureShadow(owner)!.status, 'available');
  owner.close(); cleared(readAffectFeatureShadow(owner)!);
});

test('private modulation revalidates the original host and refuses a cached available snapshot after revocation', t => {
  const f = nativeAnchoredVault(t), root = f.source('projection-root'), ref = f.memory([root], 'projection');
  const owner = f.create([ref]), missing: CognitiveModulationInput = { body: null, background: null, budget: null };
  const before = projectAffectModulation(owner, missing);
  assert.equal(before.status, 'unavailable'); assert.equal(before.selected, 'none');
  if (before.status !== 'unavailable') assert.fail('missing sources cannot authorize a legacy fallback');
  assert.equal(before.legacy!.status, 'unavailable');
  assert.equal(owner.ingest(event(ref, f.wall.read())).status, 'accepted');
  const snapshot = owner.readPrivate(), projected = projectAffectModulation(owner, missing);
  assert.equal(projected.status, 'available'); assert.equal(projected.selected, 'affect');
  assert.equal(projected.visibility, 'PRIVATE_SHADOW_ONLY');
  assert.equal(projected.semantics, 'ENGINEERED_MAPPING_NOT_LEARNED_EMOTION_SEMANTICS');
  if (projected.status !== 'available' || projected.selected !== 'affect') assert.fail('native source-bound host required');
  for (const key of ['explorationTemperature', 'proactiveThreshold', 'restBias', 'verbosity', 'riskAversion'] as const)
    assert(projected.modulation[key] >= 0 && projected.modulation[key] <= 1);
  f.store.revoke(f.scope, root);
  for (const stale of [snapshot, { ...owner }, { readPrivate: () => snapshot }]) {
    const refused = projectAffectModulation(stale, missing);
    assert.equal(refused.status, 'unavailable'); assert.equal(refused.selected, 'none');
    if (refused.status !== 'unavailable') assert.fail('a copied observation cannot become a native host');
    assert.equal(refused.reason, 'invalid-host');
  }
  const current = projectAffectModulation(owner, missing);
  assert.equal(current.status, 'unavailable'); assert.equal(current.selected, 'none');
  cleared(owner.readPrivate());
});

test('declared legacy fallback is copied before native callbacks and missing sources stay unavailable', t => {
  const f = nativeAnchoredVault(t), ref = f.memory([f.source('fallback')], 'fallback'), owner = f.create([ref]);
  const fallback: { -readonly [K in keyof CognitiveModulationInput]: CognitiveModulationInput[K] } = {
    body: null, background: null, budget: null,
  };
  f.onSample(() => { f.onSample(); fallback.body = { status: 'unavailable', reason: 'disabled' }; });
  const result = projectAffectModulation(owner, fallback);
  assert.equal(result.status, 'unavailable'); assert.equal(result.selected, 'none');
  if (result.status !== 'unavailable') assert.fail('missing body cannot yield fallback modulation');
  assert.equal(result.reason, 'missing', 'clock mutation must not swap the captured fallback');
  assert.deepEqual(fallback.body, { status: 'unavailable', reason: 'disabled' });
  let getters = 0;
  const hostile = Object.defineProperty({ ...fallback }, 'body', { enumerable: true, get() { getters++; return null; } });
  const samples = f.sampleCount(), invalid = projectAffectModulation(owner, hostile);
  assert.equal(invalid.status, 'unavailable'); assert.equal(invalid.selected, 'none');
  if (invalid.status !== 'unavailable') assert.fail('accessor fallback must be refused');
  assert.equal(invalid.reason, 'invalid-fallback'); assert.equal(getters, 0); assert.equal(f.sampleCount(), samples);
});

test('splitting elapsed time into ticks neither replays an event nor decays the next event twice', t => {
  const f = nativeAnchoredVault(t);
  const first = f.memory([f.source('first-event')], 'first-event'), second = f.memory([f.source('second-event')], 'second-event');
  const ticking = f.create([first, second]), direct = f.create([first, second]);
  const initial = ticking.ingest(event(first, f.wall.read()));
  assert.equal(initial.status, 'accepted'); assert.equal(direct.ingest(event(first, f.wall.read())).status, 'accepted');
  assert.deepEqual(ticking.tick().predictions, initial.snapshot.predictions, 'zero-time tick must not reapply the event');
  f.advance(400); const leaked = ticking.tick();
  assert.notDeepEqual(leaked.predictions, initial.snapshot.predictions, 'fixture must expose actual recurrent leakage');
  f.advance(500); ticking.tick(); f.advance(100);
  const later = event(second, f.wall.read(), 'context', [[7, 0.5], [8, 0.75]]);
  const split = ticking.ingest(later), whole = direct.ingest(later);
  assert.equal(split.status, 'accepted'); assert.equal(whole.status, 'accepted');
  assert.equal(split.snapshot.asOfMonotonicMs, whole.snapshot.asOfMonotonicMs);
  assert.deepEqual(split.snapshot.agesMs, whole.snapshot.agesMs);
  const a = split.snapshot.predictions!, b = whole.snapshot.predictions!;
  assert.equal(a.length, 16); assert.equal(b.length, 16);
  for (let index = 0; index < 16; index++)
    assert(Math.abs(a[index]! - b[index]!) <= 2e-6, `tick segmentation changed prediction ${index}`);
  assert.equal(split.snapshot.consumedRootsAndChannels, 2);
});
