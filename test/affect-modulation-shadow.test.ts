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
import { BodyStateOwner } from '../src/body-state.ts';
import type { AffectBodyConfig } from '../src/affect-body-source.ts';
import { loadAffectWeights } from '../src/affect-network.ts';
import { createAffectFeatureShadow } from '../src/affect-feature-shadow.ts';
import { AFFECT_FEATURE_SCHEMA } from '../src/affect-feature-contract.ts';
import { projectAffectModulation } from '../src/affect-modulation-shadow.ts';
import { evaluateCognitiveModulation } from '../src/cognitive-modulation.ts';
import type { CognitiveModulationInput } from '../src/cognitive-modulation.ts';

function fallback(): CognitiveModulationInput {
  const freshness = (domain: string) => ({ snapshotClock: { kind: 'monotonic' as const, domain, nowMs: 100 }, observedAtMs: 90, validUntilMs: 150 });
  const channel = { id: 'synthetic-channel', unit: 'synthetic-units', calibrationVersion: 'v1', low: 0, high: 100,
    fastTauMs: 10, slowTauMs: 20, maxAgeMs: 60 };
  return {
    body: { status: 'available', freshness: freshness('body-domain'), binding: { role: 'rest-pressure', normalizedUsage: 'mean-fast-slow', channel },
      snapshot: { prototype: 'B0_STATE_PROTOTYPE', semantics: 'AS_OF_ONLY_NOT_CURRENT_PERMISSION', ownerEpoch: 'owner',
        deviceId: 'device', clockDomain: 'body-domain', status: 'ACTIVE', asOfMonotonicMs: 90,
        source: { sourceId: 'source', bootId: 'boot', epoch: 'epoch' }, sequence: 1,
        channels: [{ channel, validity: 'VALID_AT_AS_OF', reason: null, raw: 50, fast: 25, slow: 75,
          observedAtMs: 80, receivedAtMs: 85, expiresAtMs: 140, normalized: { raw: 0.5, fast: 0.25, slow: 0.75 }, outOfRange: false }] } },
    background: { status: 'available', freshness: freshness('background-domain'), snapshot: {
      kind: 'engineered-background-prior', bindingId: 'synthetic-background', generation: 1, atMonotonicMs: 90, paused: false, ablation: 'none',
      latent: { affiliativeTone: 0, activation: 0.2, uncertainty: 0.1, fatigue: 0.1, affiliation: 0.1, withdrawal: 0.25 },
      targets: { affiliation: 0.1, withdrawal: 0.2 }, targetValidUntil: null,
      context: { quiet: true, available: false }, sourceRefs: [], attentionPrior: { social: 0.2, novelty: 0.2, disengagement: 0.2 },
      ledgerSize: 0, nextWakeAt: null } },
    budget: { status: 'available', freshness: freshness('budget-domain'), snapshot: {
      callsRemainingWindow: 6, tokensRemainingWindow: 32, windowResetsAt: 140, lifetimeCalls: 2 }, capacity: { calls: 8, tokens: 64 } },
  };
}
function fixture(t: TestContext, options: Readonly<{ bodyBias?: readonly [number, number]; withBody?: boolean }> = {}) {
  const parent = realpathSync(tmpdir()), source = realpathSync(fileURLToPath(new URL('../', import.meta.url)));
  assert(!parent.split(/[/\\]/u).some(part => /^onedrive(?:\s|$)/iu.test(part)));
  const relativePath = relative(source, parent);
  assert(relativePath === '..' || relativePath.startsWith('..' + sep) || isAbsolute(relativePath));
  const root = mkdtempSync(join(parent, 'affect-modulation-native-')); t.diagnostic('AFFECT_MODULATION_TEMP_RETAINED: ' + root);
  let wallCalls = 0;
  const wall = createManualLiveChoiceClock(100_000, () => { wallCalls++; }), mono = createManualLiveChoiceClock(1_000);
  const authority = LocalSqliteAuthority.create({ directory: join(root, 'authority'), authorityId: 'synthetic', custodyDomain: 'synthetic-custody' });
  const keys = generateKeySet(), vault = AnchoredVault.create({ directory: join(root, 'vault'), vaultId: 'synthetic', identity: 'synthetic',
    storageDomain: 'synthetic-storage', authority, keys }, 2, { clock: { wall: wall.sample, monotonic: mono.read } });
  const identity = { tenantId: 'synthetic', subjectId: 'subject', personaId: 'persona', relationshipId: 'private' };
  const store = vault.store, scope = store.ensureScope(identity);
  const rootEvent = store.acceptEvent(scope, { source: 'synthetic', eventKey: 'native-subject', evidence: {
    speakerId: identity.subjectId, speakerRole: 'subject', mode: 'self_report', selectedText: 'SYNTHETIC_PRIVATE_BODY', occurredAt: null } });
  const job = store.beginJob(scope, [rootEvent]), lease = store.claimLease(scope, job.id, 1_000);
  store.propose(scope, job.id, lease.token, { kind: 'claim', basis: 'self_report', statement: 'SYNTHETIC_PRIVATE_STATEMENT', validFrom: null, validTo: null });
  const ref = { id: store.publish(scope, job.id, lease.token).id, revision: 1 };
  const h = 8, bytes = Buffer.alloc((3 * h * h + 167 * h + 16) * 4);
  for (let offset = 0; offset < bytes.byteLength; offset += 4) bytes.writeFloatLE(0.01, offset);
  const tauOffset = (3 * h * 48 + 3 * h * h + 6 * h) * 4;
  for (let n = 0; n < h; n++) bytes.writeFloatLE(20_000, tauOffset + n * 4);
  // Change only the two Body output biases; recurrent weights and all non-Body output heads stay identical.
  if (options.bodyBias) for (let n = 0; n < 2; n++) bytes.writeFloatLE(options.bodyBias[n]!, bytes.byteLength - 16 * 4 + n * 4);
  const expectedSha256 = createHash('sha256').update(bytes).digest('hex');
  const weights = loadAffectWeights({ format: 'affect-leaky-gru-v1', featureSchema: AFFECT_FEATURE_SCHEMA,
    hiddenSize: h, weightsSha256: expectedSha256 }, bytes, expectedSha256);
  const channel = { id: 'synthetic-pressure', unit: 'synthetic-units', calibrationVersion: 'v1', low: 0, high: 100,
    fastTauMs: 10, slowTauMs: 100, maxAgeMs: 1_000 };
  const owner = options.withBody ? new BodyStateOwner({ deviceId: 'synthetic-device', clockDomain: 'synthetic-monotonic',
    clock: mono.sample, channels: [channel] }) : null;
  let body: AffectBodyConfig | undefined;
  if (owner) {
    const source = { sourceId: 'synthetic-source', bootId: 'synthetic-boot' }, publisher = owner.bindSource(source);
    publisher.ingest({ ...source, sequence: 1, observedAtMs: mono.read(),
      readings: [{ channelId: channel.id, kind: 'value', value: 80 }] });
    const initial = owner.snapshot(); assert(initial.source);
    body = { purpose: 'BODY_OBSERVATION_FOR_PRIVATE_AFFECT', owner, channel, clock: mono.sample,
      expected: { ownerEpoch: initial.ownerEpoch, deviceId: initial.deviceId, clockDomain: initial.clockDomain,
        sourceId: initial.source.sourceId, bootId: initial.source.bootId, sourceEpoch: initial.source.epoch } };
  }
  const host = createAffectFeatureShadow({ vault, run: store.beginRun(scope), identity, refs: [ref], weights,
    expectedSha256, clock: mono.sample, clockDomain: 'synthetic-monotonic', ...(body ? { body } : {}) });
  t.after(() => { host.close(); owner?.close(); vault.close(); authority.close(); keys.storageDEK.fill(0); keys.ingressKey.fill(0); });
  return { host, ref, get wallCalls() { return wallCalls; } };
}
function ingestContext(f: ReturnType<typeof fixture>) {
  const values = Array<number>(16).fill(0), mask = Array<boolean>(16).fill(false);
  values[8] = 0.8; mask[8] = true;
  const result = f.host.ingest({ schema: AFFECT_FEATURE_SCHEMA, channel: 'context', origin: 'external', private: false,
    refs: [f.ref], observedAtWallMs: 100_000, values, mask });
  assert.equal(result.status, 'accepted');
  return result.snapshot;
}

test('all-masked learned prior cannot pretend to be available evidence; legacy fallback stays exact and private', t => {
  const f = fixture(t), input = fallback(), expected = evaluateCognitiveModulation(input);
  assert.equal(expected.status, 'available');
  const noEvidence = projectAffectModulation(f.host); assert.equal(noEvidence.status, 'unavailable');
  const result = projectAffectModulation(f.host, input);
  assert.equal(result.status, 'available'); assert.equal(result.selected, 'legacy');
  if (result.status !== 'available' || result.selected !== 'legacy' || expected.status !== 'available') throw new Error('EXPECTED_LEGACY');
  assert.deepEqual(result.modulation, expected.modulation); assert.equal(result.motives, null);
  assert.equal(result.validation, 'DECLARED_AS_OF_ONLY'); assert.equal(result.visibility, 'PRIVATE_SHADOW_ONLY');
  const unavailable = projectAffectModulation(f.host, { ...input, budget: null });
  assert.equal(unavailable.status, 'unavailable');
  if (unavailable.status !== 'unavailable') throw new Error('EXPECTED_UNAVAILABLE');
  assert.deepEqual(unavailable.legacy, evaluateCognitiveModulation({ ...input, budget: null }));
});

test('one native affect path yields bounded private engineering projection without summing legacy contribution rows', t => {
  const f = fixture(t), values = Array<number>(16).fill(0), mask = Array<boolean>(16).fill(false);
  values[8] = 0.8; mask[8] = true;
  f.host.ingest({ schema: AFFECT_FEATURE_SCHEMA, channel: 'context', origin: 'external', private: false,
    refs: [f.ref], observedAtWallMs: 100_000, values, mask });
  const result = projectAffectModulation(f.host, fallback());
  assert.equal(result.status, 'available'); assert.equal(result.selected, 'affect');
  if (result.status !== 'available' || result.selected !== 'affect') throw new Error('EXPECTED_AFFECT');
  const { provenance, ...numeric } = result.modulation;
  assert(Object.values(numeric).every(value => value >= 0 && value <= 1));
  assert(Object.values(result.motives).every(value => value >= 0 && value <= 1));
  assert.equal(provenance.length, 5); assert(provenance.every(row => row.source === 'background'));
  assert.equal(result.attribution, 'NOT_ESTIMATED'); assert.equal(result.visibility, 'PRIVATE_SHADOW_ONLY');
  assert.equal(result.semantics, 'ENGINEERED_MAPPING_NOT_LEARNED_EMOTION_SEMANTICS');
  assert(!JSON.stringify(result).includes('SYNTHETIC_PRIVATE'));
  assert.equal(projectAffectModulation(f.host.readPrivate(), fallback()).status, 'unavailable');
});

for (const [slot, bodyBias] of [[0, [-4, 0.01]], [1, [0.01, 4]]] as const) {
  test(`masked Body slot ${slot} cannot change pressure outputs while non-Body predictions remain included`, t => {
    const a = fixture(t), b = fixture(t, { bodyBias });
    const beforeA = ingestContext(a), beforeB = ingestContext(b);
    assert(beforeA.predictions); assert(beforeB.predictions);
    assert.deepEqual(beforeA.mask, beforeB.mask);
    assert.equal(beforeA.mask[0], false); assert.equal(beforeA.mask[1], false);
    assert.notEqual(beforeA.predictions[slot], beforeB.predictions[slot]);
    assert.deepEqual(beforeA.predictions.slice(2), beforeB.predictions.slice(2));
    // These non-Body terms are also masked, but this narrow mapping deliberately still uses their predictions.
    assert([9, 13, 15].every(index => !beforeA.mask[index]));
    const resultA = projectAffectModulation(a.host), resultB = projectAffectModulation(b.host);
    if (resultA.status !== 'available' || resultA.selected !== 'affect'
      || resultB.status !== 'available' || resultB.selected !== 'affect') throw new Error('EXPECTED_AFFECT');
    assert.notEqual(resultA.modelDigest, resultB.modelDigest);
    assert.deepEqual(resultA.modulation, resultB.modulation); // Includes all five aggregate provenance rows.
    assert.deepEqual(resultA.motives, resultB.motives);
    const p = beforeA.predictions;
    assert.equal(resultA.modulation.restBias, (p[9]! + p[13]! + p[15]!) / 3);
    assert.equal(resultA.stateGeneration, beforeA.stateGeneration); assert.equal(resultB.stateGeneration, beforeB.stateGeneration);
    assert.equal(beforeA.consumedRootsAndChannels, 1); assert.equal(beforeA.consumedBodySequence, null);
    assert.deepEqual(a.host.readPrivate(), beforeA); assert.deepEqual(b.host.readPrivate(), beforeB);
  });
}

test('observed native Body predictions participate in the five-term pressure mean without consuming more evidence', t => {
  const a = fixture(t, { withBody: true }), b = fixture(t, { withBody: true, bodyBias: [4, 3] });
  ingestContext(a); ingestContext(b);
  const acceptedA = a.host.ingestBody(), acceptedB = b.host.ingestBody();
  assert.equal(acceptedA.status, 'accepted'); assert.equal(acceptedB.status, 'accepted');
  const beforeA = acceptedA.snapshot, beforeB = acceptedB.snapshot;
  assert(beforeA.predictions); assert(beforeB.predictions);
  assert.deepEqual(beforeA.mask, beforeB.mask);
  assert.equal(beforeA.mask[0], true); assert.equal(beforeA.mask[1], true);
  assert.notEqual(beforeA.predictions[0], beforeB.predictions[0]);
  assert.notEqual(beforeA.predictions[1], beforeB.predictions[1]);
  assert.deepEqual(beforeA.predictions.slice(2), beforeB.predictions.slice(2));
  const resultA = projectAffectModulation(a.host), resultB = projectAffectModulation(b.host);
  if (resultA.status !== 'available' || resultA.selected !== 'affect'
    || resultB.status !== 'available' || resultB.selected !== 'affect') throw new Error('EXPECTED_AFFECT');
  const p = beforeA.predictions, q = beforeB.predictions;
  assert.equal(resultA.modulation.restBias, (p[0]! + p[1]! + p[9]! + p[13]! + p[15]!) / 5);
  assert.equal(resultB.modulation.restBias, (q[0]! + q[1]! + q[9]! + q[13]! + q[15]!) / 5);
  for (const parameter of ['explorationTemperature', 'proactiveThreshold', 'restBias', 'verbosity', 'riskAversion'] as const) {
    assert.notEqual(resultA.modulation[parameter], resultB.modulation[parameter]);
  }
  assert.notEqual(resultA.motives.withdrawal, resultB.motives.withdrawal);
  assert.equal(resultA.motives.affiliation, resultB.motives.affiliation);
  assert.equal(resultA.stateGeneration, beforeA.stateGeneration); assert.equal(resultB.stateGeneration, beforeB.stateGeneration);
  assert.equal(beforeA.consumedRootsAndChannels, 1); assert.equal(beforeA.consumedBodySequence, 1);
  assert.deepEqual(a.host.readPrivate(), beforeA); assert.deepEqual(b.host.readPrivate(), beforeB);
});

test('fallback getter/proxy rejection happens before native clocks and no fake host reader is invoked', t => {
  const f = fixture(t); let hooks = 0;
  const input = fallback(), before = f.wallCalls;
  const result = projectAffectModulation(f.host, { ...input, get body() { hooks++; return input.body; } });
  assert.equal(result.status, 'unavailable'); assert.equal(hooks, 0); assert.equal(f.wallCalls, before);
  const fake = { readPrivate() { hooks++; return f.host.readPrivate(); } };
  assert.equal(projectAffectModulation(fake, input).status, 'unavailable'); assert.equal(hooks, 0);
});
