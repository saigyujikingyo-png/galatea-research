import assert from 'node:assert/strict';
import { test } from 'node:test';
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
import { loadAffectWeights } from '../src/affect-network.ts';
import { createAffectFeatureShadow } from '../src/affect-feature-shadow.ts';
import type { AffectFeatureShadow } from '../src/affect-feature-shadow.ts';
import { projectAffectModulation } from '../src/affect-modulation-shadow.ts';
import { AFFECT_FEATURE_SCHEMA } from '../src/affect-feature-contract.ts';
import { AFFECT_OUTPUT_SLEW_POLICY, createAffectOutputSmoother } from '../src/affect-output-smoother.ts';
import type { AffectOutputSmoother, AffectOutputSmootherResult } from '../src/affect-output-smoother.ts';
import type { SourceRef } from '../src/contracts.ts';

// Native source/clock/opaque-weight fixtures only. No fake numeric snapshot or projector injection.
const WHO = { tenantId: 'synthetic-output', subjectId: 'subject', personaId: 'persona', relationshipId: 'private' };
function weights(mode: 'high' | 'low' | 'event' = 'high') {
  const h = 8, bytes = Buffer.alloc((3 * h * h + 167 * h + 16) * 4);
  const inputBias = 3 * h * 48 + 3 * h * h, tau = inputBias + 6 * h, output = tau + h;
  for (let i = 0; i < h; i++) bytes.writeFloatLE(3_600_000, (tau + i) * 4);
  if (mode === 'event') {
    bytes.writeFloatLE(8, ((2 * h) * 48 + 8) * 4); // Candidate neuron zero observes context.novelty in this synthetic fixture.
    bytes.writeFloatLE(-12, (inputBias + h) * 4); // Very small update gate, with nonzero history retained.
    for (let i = 0; i < 16; i++) bytes.writeFloatLE(8, (output + i * h) * 4);
  } else {
    // A constant readout isolates limiter scheduling from changes in the network's target.
    for (let i = 0; i < 16; i++) bytes.writeFloatLE(mode === 'high' ? 12 : -12, (output + 16 * h + i) * 4);
  }
  const expectedSha256 = createHash('sha256').update(bytes).digest('hex');
  return { expectedSha256, weights: loadAffectWeights({ format: 'affect-leaky-gru-v1',
    featureSchema: AFFECT_FEATURE_SCHEMA, hiddenSize: h, weightsSha256: expectedSha256 }, bytes, expectedSha256) };
}

function fixture(t: TestContext, mode: 'high' | 'low' | 'event' = 'high', maxFeatureAgeMs = 300_000) {
  const parent = realpathSync(tmpdir()), source = realpathSync(fileURLToPath(new URL('../', import.meta.url)));
  assert(!parent.split(/[/\\]/u).some(part => /^onedrive(?:\s|$)/iu.test(part)));
  const location = relative(source, parent);
  assert(location === '..' || location.startsWith('..' + sep) || isAbsolute(location), 'TEMP_MUST_BE_OUTSIDE_SOURCE');
  const directory = mkdtempSync(join(parent, 'affect-output-native-'));
  t.diagnostic('AFFECT_OUTPUT_TEMP_RETAINED: ' + directory);
  let monoHook: (() => void) | undefined, monoCalls = 0;
  const mono = createManualLiveChoiceClock(1_000, () => { monoCalls++; const hook = monoHook; monoHook = undefined; hook?.(); });
  const wall = createManualLiveChoiceClock(100_000), keys = generateKeySet();
  const authority = LocalSqliteAuthority.create({ directory: join(directory, 'authority'), authorityId: 'synthetic',
    custodyDomain: 'synthetic-output-custody' });
  const vault = AnchoredVault.create({ directory: join(directory, 'vault'), vaultId: 'synthetic', identity: 'synthetic',
    storageDomain: 'synthetic-output-storage', authority, keys }, 4, { clock: { wall: wall.sample, monotonic: mono.read } });
  const store = vault.store, scope = store.ensureScope(WHO);
  const published = ['a', 'b', 'c', 'd'].map(name => {
    const root = store.acceptEvent(scope, { source: 'synthetic-output', eventKey: name, evidence: {
      speakerId: WHO.subjectId, speakerRole: 'subject', mode: 'self_report', selectedText: 'SYNTHETIC_PRIVATE_' + name, occurredAt: null } });
    const job = store.beginJob(scope, [root]), lease = store.claimLease(scope, job.id, 1_000);
    store.propose(scope, job.id, lease.token, { kind: 'claim', basis: 'self_report', statement: 'SYNTHETIC_PRIVATE_' + name,
      validFrom: null, validTo: null });
    return { event: { id: root.id, revision: root.revision }, ref: { id: store.publish(scope, job.id, lease.token).id, revision: 1 } };
  });
  const model = weights(mode);
  const host = createAffectFeatureShadow({ vault, run: store.beginRun(scope), identity: WHO,
    refs: published.map(item => item.ref), ...model, clock: mono.sample, clockDomain: 'synthetic-output-clock', maxFeatureAgeMs });
  const smoothers: AffectOutputSmoother[] = [];
  const smooth = () => { const smoother = createAffectOutputSmoother(host); smoothers.push(smoother); return smoother; };
  const ingest = (index: number, value = 0.8) => {
    const values = Array<number>(16).fill(0), mask = Array<boolean>(16).fill(false);
    values[8] = value; mask[8] = true;
    return host.ingest({ schema: AFFECT_FEATURE_SCHEMA, channel: 'context', origin: 'external', private: false,
      refs: [published[index]!.ref], observedAtWallMs: wall.read(), values, mask });
  };
  const advanceTo = (elapsedMs: number) => { wall.advanceTo(100_000 + elapsedMs); mono.advanceTo(1_000 + elapsedMs); };
  t.after(() => { for (const smoother of smoothers) smoother.close(); host.close(); vault.close(); authority.close();
    keys.storageDEK.fill(0); keys.ingressKey.fill(0); });
  return { host, model, store, scope, published, ingest, smooth, advanceTo,
    onMono(hook: () => void) { monoHook = hook; }, get monoCalls() { return monoCalls; } };
}

function available(result: AffectOutputSmootherResult) {
  assert.equal(result.status, 'available');
  if (result.status !== 'available') throw new Error('EXPECTED_AVAILABLE_SMOOTHER');
  return result;
}
function raw(host: AffectFeatureShadow) {
  const result = projectAffectModulation(host);
  assert.equal(result.status, 'available');
  if (result.status !== 'available' || result.selected !== 'affect') throw new Error('EXPECTED_NATIVE_AFFECT');
  return result;
}
function seven(result: { modulation: { explorationTemperature: number; proactiveThreshold: number; restBias: number;
  verbosity: number; riskAversion: number }; motives: { affiliation: number; withdrawal: number } }) {
  const m = result.modulation;
  return [m.explorationTemperature, m.proactiveThreshold, m.restBias, m.verbosity, m.riskAversion,
    result.motives.affiliation, result.motives.withdrawal];
}
function near(actual: readonly number[], expected: readonly number[], tolerance = 1e-12) {
  assert.equal(actual.length, expected.length);
  actual.forEach((value, i) => assert(Math.abs(value - expected[i]!) <= tolerance, `coordinate ${i}: ${value} versus ${expected[i]}`));
}
function neutral(result: AffectOutputSmootherResult) {
  const value = available(result);
  assert.equal(value.phase, 'neutral'); near(seven(value), Array<number>(7).fill(0.5)); return value;
}
function unavailable(result: AffectOutputSmootherResult, reason: string) {
  assert.equal(result.status, 'unavailable');
  if (result.status !== 'unavailable') throw new Error('EXPECTED_UNAVAILABLE_SMOOTHER');
  assert.equal(result.reason, reason); assert.equal(result.modulation, null); assert.equal(result.motives, null);
  assert.equal(Object.hasOwn(result, 'target'), false); assert.equal(Object.hasOwn(result, 'provenance'), false);
}

test('explicit reads start at the engineering center and bound all seven coordinates without overshoot', t => {
  const f = fixture(t); assert.equal(f.ingest(0).status, 'accepted');
  const calls = f.monoCalls, smoother = f.smooth(); assert.equal(f.monoCalls, calls, 'construction must not sample');
  const first = neutral(smoother.read()), target = raw(f.host);
  assert.equal(first.visibility, 'PRIVATE_SHADOW_ONLY');
  assert.equal(first.semantics, 'ENGINEERED_SLEW_NOT_EXPRESSION_PERMISSION');
  assert.equal(first.policy, 'affect-output-slew-v2');
  assert.equal(AFFECT_OUTPUT_SLEW_POLICY.maxChangePerSecond, 0.1);
  assert.equal(AFFECT_OUTPUT_SLEW_POLICY.maxChangePerRead, 0.2);
  assert.equal(first.asOfMonotonicMs, 1_000);
  assert.deepEqual(first.modulation, AFFECT_OUTPUT_SLEW_POLICY.neutral.modulation);
  assert.deepEqual(first.motives, AFFECT_OUTPUT_SLEW_POLICY.neutral.motives);
  assert(Object.isFrozen(first) && Object.isFrozen(first.modulation) && Object.isFrozen(first.motives));
  assert.equal(Object.hasOwn(first.modulation, 'provenance'), false);
  assert(!JSON.stringify(first).includes('SYNTHETIC_PRIVATE'));
  f.advanceTo(100);
  near(seven(available(smoother.read())), [0.49, 0.51, 0.51, 0.49, 0.51, 0.51, 0.51]);
  f.advanceTo(500);
  near(seven(available(smoother.read())), [0.45, 0.55, 0.55, 0.45, 0.55, 0.55, 0.55]);
  f.advanceTo(2_000);
  const moved = available(smoother.read());
  near([moved.modulation.restBias], [0.7]);
  assert.equal(moved.modulation.verbosity, target.modulation.verbosity, 'shorter distances stop at the target');
  f.advanceTo(12_000);
  const capped = available(smoother.read()); near([capped.modulation.restBias], [0.9]);
  seven(capped).forEach((value, i) => assert(Math.abs(value - seven(moved)[i]!) <= 0.2));
  near(seven(available(smoother.read())), seven(capped), 0);
  f.advanceTo(22_000);
  near(seven(available(smoother.read())), seven(target));
  near(seven(available(smoother.read())), seven(target), 0);
});

test('a fixed target agrees across interval partitions when the per-read cap never binds', t => {
  const f = fixture(t); f.ingest(0);
  const once = f.smooth(), divided = f.smooth(); neutral(once.read()); neutral(divided.read());
  for (const elapsed of [100, 350, 1_000]) { f.advanceTo(elapsed); divided.read(); }
  near(seven(available(once.read())), seven(available(divided.read())));
});

test('the per-read cap deliberately makes a fixed target depend on the long-versus-split read schedule', t => {
  const f = fixture(t); f.ingest(0);
  const once = f.smooth(), divided = f.smooth(); neutral(once.read()); neutral(divided.read());
  for (const elapsed of [1_000, 2_000, 3_000, 4_000]) { f.advanceTo(elapsed); divided.read(); }
  const oneInterval = available(once.read()), fourIntervals = available(divided.read());
  near([oneInterval.modulation.restBias], [0.7]);
  near([fourIntervals.modulation.restBias], [0.9]);
  assert(fourIntervals.modulation.restBias > oneInterval.modulation.restBias);
  near(seven(available(once.read())), seven(oneInterval), 0);
  near(seven(available(divided.read())), seven(fourIntervals), 0);
});

for (const direction of ['high', 'low'] as const) {
  test(`long gaps cap each ${direction} target update at 0.2 without clamping the eventual endpoint`, t => {
    const f = fixture(t, direction); f.ingest(0); const smoother = f.smooth();
    let previous = neutral(smoother.read()); const target = raw(f.host);
    assert(Math.abs(target.modulation.restBias - 0.5) > 0.2, 'time-only v1 could exceed the new per-read bound');
    for (const elapsed of [7_600, 15_200, 22_800]) {
      f.advanceTo(elapsed); const current = available(smoother.read());
      seven(current).forEach((value, i) => assert(Math.abs(value - seven(previous)[i]!) <= 0.2));
      if (elapsed === 7_600) near([current.modulation.restBias], [direction === 'high' ? 0.7 : 0.3]);
      near(seven(available(smoother.read())), seven(current), 0);
      previous = current;
    }
    near(seven(previous), seven(target));
    assert(direction === 'high' ? previous.modulation.restBias > 0.99 : previous.modulation.restBias < 0.01,
      'v2 limits adjacent steps; it does not hide near-endpoint targets');
  });
}

test('a new target never acts over the prior interval and same-time observations do not move output', t => {
  const f = fixture(t, 'event'); assert.equal(f.ingest(0, 0).status, 'accepted');
  const smoother = f.smooth(); neutral(smoother.read());
  assert.equal(raw(f.host).modulation.restBias, 0.5);
  f.advanceTo(4_000); assert.equal(f.ingest(1, 1).status, 'accepted');
  assert(raw(f.host).modulation.restBias > 0.99);
  const changed = available(smoother.read());
  assert.equal(changed.modulation.restBias, 0.5, 'four preceding seconds belonged to the old 0.5 target');
  f.advanceTo(5_000);
  const towardHigh = available(smoother.read()); near([towardHigh.modulation.restBias], [0.6]);
  assert.equal(f.ingest(2, 0).status, 'accepted');
  const lowerTarget = raw(f.host).modulation.restBias;
  assert(lowerTarget >= 0.5 && lowerTarget < 0.501);
  near(seven(available(smoother.read())), seven(towardHigh), 0);
  f.advanceTo(6_000);
  near([available(smoother.read()).modulation.restBias], [lowerTarget]);
});

test('asymmetric long and short gaps obey both caps after a causal target reversal', t => {
  const f = fixture(t, 'event'); f.ingest(0, 0); const smoother = f.smooth(); neutral(smoother.read());
  f.advanceTo(2_000); f.ingest(1, 1);
  assert.equal(available(smoother.read()).modulation.restBias, 0.5, 'a newly observed high target cannot spend old time');
  let previous = available(smoother.read());
  const check = (elapsed: number, expectedRest: number) => {
    f.advanceTo(elapsed); const current = available(smoother.read());
    const limit = Math.min(0.2, (current.asOfMonotonicMs - previous.asOfMonotonicMs) / 1000 * 0.1);
    seven(current).forEach((value, i) => assert(Math.abs(value - seven(previous)[i]!) <= limit));
    near([current.modulation.restBias], [expectedRest]); previous = current;
  };
  check(12_000, 0.7); check(22_000, 0.9);
  f.ingest(2, 0);
  near(seven(available(smoother.read())), seven(previous), 0);
  check(32_000, 0.7); check(32_100, 0.69); check(33_100, 0.59);
  const heldTarget = raw(f.host).modulation.restBias;
  check(43_100, heldTarget);
});

test('explicit smoother reset clears held target without changing the host or replaying elapsed time', t => {
  const f = fixture(t); f.ingest(0);
  const smoother = f.smooth(); const first = neutral(smoother.read());
  f.advanceTo(1_000); near([available(smoother.read()).modulation.restBias], [0.6]);
  f.advanceTo(10_000); const calls = f.monoCalls;
  smoother.reset(); assert.equal(f.monoCalls, calls, 'local reset must not sample or mutate the host');
  const reset = neutral(smoother.read()); assert.equal(reset.stateGeneration, first.stateGeneration);
  assert.equal(f.host.readPrivate().consumedRootsAndChannels, 1);
  f.advanceTo(11_000); near([available(smoother.read()).modulation.restBias], [0.6]);
});

for (const operation of ['reset', 'pause-resume'] as const) {
  test(`an unseen native ${operation} followed by fresh data resets smoothing despite identical weights`, t => {
    const f = fixture(t); f.ingest(0); const smoother = f.smooth(), first = neutral(smoother.read());
    f.advanceTo(2_000); near([available(smoother.read()).modulation.restBias], [0.7]);
    if (operation === 'reset') f.host.reset(); else { f.host.pause(); f.host.resume(); }
    assert.equal(f.ingest(1).status, 'accepted');
    const resumed = neutral(smoother.read());
    assert.equal(resumed.modelDigest, first.modelDigest); assert(resumed.stateGeneration > first.stateGeneration);
    assert.equal(f.host.readPrivate().consumedRootsAndChannels, 2);
  });
}

test('unseen weight replacement and rollback cannot restore previously smoothed history', t => {
  const f = fixture(t); f.ingest(0); const smoother = f.smooth(), first = neutral(smoother.read());
  f.advanceTo(2_000); near([available(smoother.read()).modulation.restBias], [0.7]);
  f.host.replaceWeights(weights('low')); f.ingest(1);
  f.host.replaceWeights(f.model); f.ingest(2);
  const restored = neutral(smoother.read());
  assert.equal(restored.modelDigest, first.modelDigest); assert(restored.stateGeneration > first.stateGeneration);
  f.advanceTo(3_000); near([available(smoother.read()).modulation.restBias], [0.6]);
});

test('observed unavailability removes every cached output and the next valid source starts neutral', t => {
  const f = fixture(t); f.ingest(0); const smoother = f.smooth(); neutral(smoother.read());
  f.advanceTo(2_000); near([available(smoother.read()).modulation.restBias], [0.7]);
  f.host.pause(); unavailable(smoother.read(), 'paused');
  f.advanceTo(12_000); f.host.resume(); unavailable(smoother.read(), 'no-features');
  f.ingest(1); neutral(smoother.read());
  f.advanceTo(13_000); near([available(smoother.read()).modulation.restBias], [0.6]);
});

test('full-grant withdrawal stays unavailable after local reset and leaks no cached smoothed values', t => {
  const f = fixture(t); f.ingest(0); const smoother = f.smooth(); neutral(smoother.read());
  f.advanceTo(2_000); available(smoother.read());
  f.store.revoke(f.scope, f.published[3]!.event as SourceRef);
  unavailable(smoother.read(), 'source-unavailable');
  smoother.reset(); unavailable(smoother.read(), 'source-unavailable');
});

test('feature expiry is preserved instead of continuing toward a stale cached target', t => {
  const f = fixture(t, 'high', 1_000); f.ingest(0); const smoother = f.smooth(); neutral(smoother.read());
  f.advanceTo(500); available(smoother.read()); f.advanceTo(1_000);
  unavailable(smoother.read(), 'feature-expired');
  smoother.reset(); unavailable(smoother.read(), 'feature-expired');
});

for (const operation of ['read', 'reset', 'close'] as const) {
  test(`native clock callback ${operation} cannot let the outer read restore an available result`, t => {
    const f = fixture(t); f.ingest(0); const smoother = f.smooth(); neutral(smoother.read());
    f.advanceTo(1_000);
    f.onMono(() => { smoother[operation](); });
    const reason = operation === 'close' ? 'closed' : 'reentry';
    unavailable(smoother.read(), reason);
    smoother.reset(); unavailable(smoother.read(), reason);
    assert.equal(f.host.readPrivate().status, 'available', 'closing this consumer must not close its original host');
  });
}

test('only original native hosts can supply values; fake readers and proxies are never invoked', () => {
  let calls = 0;
  const fake = { get readPrivate() { calls++; throw new Error('fake getter executed'); } };
  const proxy = new Proxy({}, { get() { calls++; throw new Error('fake proxy executed'); },
    getPrototypeOf() { calls++; throw new Error('fake prototype trap executed'); } });
  for (const input of [fake, proxy, null]) {
    const smoother = createAffectOutputSmoother(input as unknown as AffectFeatureShadow);
    unavailable(smoother.read(), 'invalid-host');
    smoother.reset(); unavailable(smoother.read(), 'invalid-host'); smoother.close();
  }
  assert.equal(calls, 0);
});
