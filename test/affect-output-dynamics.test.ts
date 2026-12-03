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
import { createAffectFeatureShadow } from '../src/affect-feature-shadow.ts';
import type { AffectFeatureShadow } from '../src/affect-feature-shadow.ts';
import { createAffectNetwork, loadAffectWeights } from '../src/affect-network.ts';
import { projectAffectModulation } from '../src/affect-modulation-shadow.ts';
import { createAffectOutputSmoother } from '../src/affect-output-smoother.ts';
import type { AffectOutputSmoother } from '../src/affect-output-smoother.ts';
import { advanceAffectOutput, AFFECT_OUTPUT_CENTER, AFFECT_OUTPUT_SLEW_POLICY, mapAffectOutputTarget } from '../src/affect-output-dynamics.ts';
import type { AffectOutputTarget } from '../src/affect-output-dynamics.ts';
import { parseAffectStressInput } from '../scripts/affect-stress-check.ts';

const seven = (target: AffectOutputTarget): readonly number[] => {
  const m = target.modulation;
  return [m.explorationTemperature, m.proactiveThreshold, m.restBias, m.verbosity, m.riskAversion,
    target.motives.affiliation, target.motives.withdrawal];
};
function near(actual: readonly number[], expected: readonly number[]): void {
  assert.equal(actual.length, expected.length);
  actual.forEach((value, index) => assert(Math.abs(value - expected[index]!) <= 1e-14,
    `coordinate ${index}: ${value} versus ${expected[index]}`));
}
/** Independent fixed references for the pre-extraction C mask-v2 / N cap-v2 numeric behavior. */
function referenceMap(p: readonly number[], mask: readonly boolean[]): readonly number[] {
  const included = [9, 13, 15];
  if (mask[1]) included.unshift(1);
  if (mask[0]) included.unshift(0);
  const pressure = included.reduce((sum, i) => sum + p[i]!, 0) / included.length;
  const valence = (p[5]! + p[11]!) / 2, engagement = p[2]! - p[3]!;
  return [0.5 + p[8]! / 4 - pressure / 4 - p[12]! / 4,
    0.5 + pressure / 4 + p[12]! / 4 - engagement / 8, pressure,
    0.5 - pressure / 4 + valence / 8, 0.5 + p[12]! / 4 + pressure / 4,
    0.5 + engagement / 4 + valence / 4, 0.5 + pressure / 4 - engagement / 4]
    .map(value => Math.max(0, Math.min(1, value)));
}
function referenceAdvance(previous: readonly number[], held: readonly number[], elapsed: number): readonly number[] {
  const allowance = Math.min(elapsed / 1000 * 0.1, 0.2);
  return previous.map((value, index) => {
    const delta = held[index]! - value;
    if (Math.abs(delta) <= allowance) return held[index]!;
    const candidate = value + Math.sign(delta) * allowance;
    return Math.abs(candidate - value) <= allowance ? candidate
      : value + Math.sign(delta) * Math.max(0, allowance - Number.EPSILON);
  });
}
function model() {
  const hiddenSize = 8, count = 3 * hiddenSize * hiddenSize + 167 * hiddenSize + 16;
  const bytes = Buffer.alloc(count * 4);
  for (let i = 0; i < count; i++) bytes.writeFloatLE(((i % 11) - 5) * 0.013, i * 4);
  const tau = 3 * hiddenSize * 48 + 3 * hiddenSize * hiddenSize + 6 * hiddenSize;
  for (let i = 0; i < hiddenSize; i++) bytes.writeFloatLE(12_000 + 1_000 * i, (tau + i) * 4);
  // Unobserved Body heads differ materially from the other learned priors.
  bytes.writeFloatLE(5, (count - 16) * 4); bytes.writeFloatLE(-4, (count - 15) * 4);
  const expectedSha256 = createHash('sha256').update(bytes).digest('hex');
  return { expectedSha256, weights: loadAffectWeights({ format: 'affect-leaky-gru-v1', featureSchema: 'affect-feature16-v1',
    hiddenSize, weightsSha256: expectedSha256 }, bytes, expectedSha256) };
}

test('shared mapping retains the exact C mask-v2 mean and excludes unmeasured Body heads', () => {
  const p = Array<number>(16).fill(0), mask = Array<boolean>(16).fill(false);
  p[0] = 1; p[1] = 0.8; p[2] = 0.8; p[3] = 0.2; p[5] = -0.4; p[8] = 0.6;
  p[9] = 0.2; p[11] = 0.2; p[12] = 0.3; p[13] = 0.4; p[15] = 0.6;
  const withoutBody = seven(mapAffectOutputTarget(p, mask));
  near(withoutBody, [0.475, 0.6, 0.4, 0.3875, 0.675, 0.625, 0.45]);
  const changed = [...p]; changed[0] = 0; changed[1] = 1;
  assert.deepEqual(seven(mapAffectOutputTarget(changed, mask)), withoutBody);
  mask[0] = true;
  near(seven(mapAffectOutputTarget(p, mask)), referenceMap(p, mask));
  assert.equal(mapAffectOutputTarget(p, mask).modulation.restBias, 0.55);
  mask[1] = true;
  near(seven(mapAffectOutputTarget(p, mask)), referenceMap(p, mask));
  assert.equal(mapAffectOutputTarget(p, mask).modulation.restBias, 0.6);
});

test('shared slew uses elapsed time, the previous target and the exact per-read cap without endpoint padding', () => {
  const high = Array<number>(7).fill(1), low = Array<number>(7).fill(0);
  near(advanceAffectOutput(AFFECT_OUTPUT_CENTER, high, 100), Array<number>(7).fill(0.51));
  assert.deepEqual(advanceAffectOutput(AFFECT_OUTPUT_CENTER, high, 0), AFFECT_OUTPUT_CENTER);
  let values = AFFECT_OUTPUT_CENTER;
  for (const elapsed of [100, 1_000, 20_000, 3_600_000, 100]) {
    const before = values;
    values = advanceAffectOutput(values, high, elapsed);
    assert.deepEqual(values, referenceAdvance(before, high, elapsed));
    assert(values.every((value, index) => Math.abs(value - before[index]!) <= 0.2));
  }
  assert.deepEqual(values, high, 'a legitimate endpoint is not moved inward to satisfy the scorer');
  const oldTargetStep = advanceAffectOutput(AFFECT_OUTPUT_CENTER, high, 5_000);
  assert(oldTargetStep.every(value => value > 0.5));
  assert(advanceAffectOutput(AFFECT_OUTPUT_CENTER, low, 5_000).every(value => value < 0.5));
  assert.equal(AFFECT_OUTPUT_SLEW_POLICY.version, 'affect-output-slew-v2');
});

test('numeric helpers reject malformed or accessor-backed vectors without reading getters', () => {
  const values = Array<number>(16).fill(0.5), mask = Array<boolean>(16).fill(false);
  let calls = 0;
  Object.defineProperty(values, '0', { enumerable: true, get() { calls++; return 0.5; } });
  assert.throws(() => mapAffectOutputTarget(values, mask)); assert.equal(calls, 0);
  assert.throws(() => mapAffectOutputTarget(Array<number>(16).fill(NaN), mask));
  assert.throws(() => advanceAffectOutput([0.5], AFFECT_OUTPUT_CENTER, 1));
  for (const elapsed of [-1, NaN, Infinity])
    assert.throws(() => advanceAffectOutput(AFFECT_OUTPUT_CENTER, AFFECT_OUTPUT_CENTER, elapsed));
  const target = mapAffectOutputTarget(Array<number>(16).fill(0.5), mask);
  assert(Object.isFrozen(target) && Object.isFrozen(target.modulation) && Object.isFrozen(target.motives));
});

test('CLI adapter strips analysis labels and preserves native network event/tick, masks and ages', () => {
  const values = Array<number>(16).fill(0), mask = Array<boolean>(16).fill(false);
  values[2] = 0.8; mask[2] = true;
  const base = { trajectoryId: 'D-fixture', values, mask };
  const first = { ...base, step: 0, kind: 'event', tMs: 100_000, ageMs: Array<number>(16).fill(7) };
  const second = { ...base, step: 1, kind: 'tick', tMs: 100_500, ageMs: Array<number>(16).fill(507) };
  const encode = (segment: unknown) => Buffer.from([first, second].map(row => JSON.stringify({ ...row, segment })).join('\n') + '\n');
  const rows = parseAffectStressInput(encode('silence'));
  assert.deepEqual(parseAffectStressInput(encode({ different: ['burst', 'selfflood'], modelInstruction: 'not system input' })), rows);
  assert.deepEqual(rows.map(row => Object.keys(row.frame).sort()),
    [['agesMs', 'event', 'mask', 'values'], ['agesMs', 'event', 'mask', 'values']]);
  assert.deepEqual(rows[1]!.frame.agesMs, second.ageMs);
  assert.equal(rows[0]!.frame.event, true); assert.equal(rows[1]!.frame.event, false);
  assert(!JSON.stringify(rows).includes('segment'));
  const weights = model().weights, actual = createAffectNetwork(weights), reference = createAffectNetwork(weights);
  try {
    const a0 = actual.step({ ...rows[0]!.frame, elapsedMs: 0 });
    const b0 = reference.step({ values, mask, agesMs: first.ageMs, elapsedMs: 0, event: true });
    assert.deepEqual(a0, b0);
    const a1 = actual.step({ ...rows[1]!.frame, elapsedMs: rows[1]!.tMs - rows[0]!.tMs });
    const b1 = reference.step({ values, mask, agesMs: second.ageMs, elapsedMs: 500, event: false });
    assert.deepEqual(a1, b1);
    actual.reset(); assert.deepEqual(actual.step({ ...rows[0]!.frame, elapsedMs: 0 }), a0);
  } finally { actual.close(); reference.close(); }
});

function nativeFixture(t: TestContext) {
  const parent = realpathSync(tmpdir()), source = realpathSync(fileURLToPath(new URL('../', import.meta.url)));
  const location = relative(source, parent);
  assert(location === '..' || location.startsWith('..' + sep) || isAbsolute(location));
  assert(!parent.toLowerCase().includes('onedrive'));
  assert(process.platform !== 'win32' || !/^c:/iu.test(parent));
  const root = mkdtempSync(join(parent, 'affect-output-dynamics-')); t.diagnostic('AFFECT_DYNAMICS_TEMP_RETAINED: ' + root);
  const keys = generateKeySet(), mono = createManualLiveChoiceClock(1_000), wall = createManualLiveChoiceClock(100_000);
  let authority: LocalSqliteAuthority | null = null, vault: AnchoredVault | null = null;
  let host: AffectFeatureShadow | null = null, smoother: AffectOutputSmoother | null = null;
  t.after(() => { smoother?.close(); host?.close(); vault?.close(); authority?.close(); keys.storageDEK.fill(0); keys.ingressKey.fill(0); });
  authority = LocalSqliteAuthority.create({ directory: join(root, 'authority'), authorityId: 'synthetic', custodyDomain: 'dynamics-custody' });
  vault = AnchoredVault.create({ directory: join(root, 'vault'), vaultId: 'synthetic', identity: 'synthetic',
    storageDomain: 'dynamics-storage', authority, keys }, 4, { clock: { wall: wall.sample, monotonic: mono.read } });
  const identity = { tenantId: 'dynamics', subjectId: 'subject', personaId: 'persona', relationshipId: 'private' };
  const store = vault.store, scope = store.ensureScope(identity);
  const refs = ['first', 'second', 'third'].map(eventKey => {
    const event = store.acceptEvent(scope, { source: 'synthetic', eventKey, evidence: { speakerId: identity.subjectId,
      speakerRole: 'subject', mode: 'self_report', selectedText: 'Original synthetic dynamics fixture ' + eventKey, occurredAt: null } });
    const job = store.beginJob(scope, [event]), lease = store.claimLease(scope, job.id, 1_000);
    store.propose(scope, job.id, lease.token, { kind: 'claim', basis: 'self_report', statement: 'Synthetic published dynamics ' + eventKey,
      validFrom: null, validTo: null });
    return { id: store.publish(scope, job.id, lease.token).id, revision: 1 };
  });
  host = createAffectFeatureShadow({ vault, run: store.beginRun(scope), identity, refs, ...model(),
    clock: mono.sample, clockDomain: 'dynamics-clock', maxFeatureAgeMs: 300_000 });
  smoother = createAffectOutputSmoother(host);
  const nativeHost = host, nativeSmoother = smoother;
  return { host: nativeHost, smoother: nativeSmoother,
    advance(elapsed: number) { mono.advanceTo(1_000 + elapsed); wall.advanceTo(100_000 + elapsed); },
    ingest(index: number, value: number) {
      const values = Array<number>(16).fill(0), mask = Array<boolean>(16).fill(false); values[8] = value; mask[8] = true;
      assert.equal(nativeHost.ingest({ schema: 'affect-feature16-v1', channel: 'context', origin: 'external', private: false,
        refs: [refs[index]!], observedAtWallMs: wall.read(), values, mask }).status, 'accepted');
    },
  };
}

test('original native projector/smoother match the pre-extraction formulas across events, ticks and a fresh generation', t => {
  const f = nativeFixture(t); f.ingest(0, 0.9);
  const snapshot = f.host.readPrivate(); assert(snapshot.predictions);
  assert.equal(snapshot.mask[0], false); assert.equal(snapshot.mask[1], false);
  let held = referenceMap(snapshot.predictions, snapshot.mask), previous = AFFECT_OUTPUT_CENTER, previousAt = 0;
  const first = f.smoother.read(); assert.equal(first.status, 'available');
  if (first.status !== 'available') throw new Error('EXPECTED_NATIVE_OUTPUT');
  assert.equal(first.phase, 'neutral'); assert.deepEqual(seven(first), AFFECT_OUTPUT_CENTER);
  for (const elapsed of [100, 1_000, 6_000, 6_100, 80_000]) {
    f.advance(elapsed);
    if (elapsed === 6_000) f.ingest(1, 0.1);
    const state = f.host.readPrivate(); assert(state.predictions);
    const native = projectAffectModulation(f.host);
    assert(native.status === 'available' && native.selected === 'affect');
    const target = referenceMap(state.predictions, state.mask);
    near(seven(native), target); near(seven(mapAffectOutputTarget(state.predictions, state.mask)), target);
    const expected = referenceAdvance(previous, held, elapsed - previousAt), actual = f.smoother.read();
    assert.equal(actual.status, 'available');
    if (actual.status !== 'available') throw new Error('EXPECTED_NATIVE_OUTPUT');
    assert.equal(actual.phase, 'slewed'); assert.equal(actual.stateGeneration, state.stateGeneration);
    near(seven(actual), expected);
    previous = expected; held = target; previousAt = elapsed;
  }
  f.host.reset(); f.ingest(2, 0.4);
  const fresh = f.smoother.read(); assert.equal(fresh.status, 'available');
  if (fresh.status !== 'available') throw new Error('EXPECTED_NATIVE_OUTPUT');
  assert.equal(fresh.phase, 'neutral'); assert.deepEqual(seven(fresh), AFFECT_OUTPUT_CENTER);
  assert(fresh.stateGeneration > first.stateGeneration);
});
