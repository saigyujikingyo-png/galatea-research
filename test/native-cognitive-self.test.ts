import assert from 'node:assert/strict';
import { mkdtempSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { test } from 'node:test';
import type { TestContext } from 'node:test';
import { AnchoredVault } from '../src/anchored-vault.ts';
import { generateKeySet } from '../src/anchored-codec.ts';
import { LocalSqliteAuthority } from '../src/local-sqlite-authority.ts';
import { createManualLiveChoiceClock } from '../src/passive-time.ts';
import { HttpInferenceAdapter } from '../src/http-inference.ts';
import { createSilentSpeechTestBackend } from '../src/windows-sapi-speech.ts';
import { MODEL_ONLY_DECISION_POLICY } from '../src/cognitive-decision-policy.ts';
import { createCognitiveCycleRuntime } from '../src/cognitive-cycle-runtime.ts';
import type { CognitiveCycleConfig, CognitiveNativeSources } from '../src/cognitive-cycle-runtime.ts';
import { createNativeCognitiveSelf } from '../src/native-cognitive-self.ts';
import type { NativeChoiceInput, NativeCognitiveSelfConfig, NativeSelfBeliefInput } from '../src/native-cognitive-self.ts';
import { SceneAuthorityService } from '../src/scene-authority.ts';
import type { SceneCatalog, SceneClaim, ScenePacket } from '../src/scene.ts';
import type { SelfBeliefResult } from '../src/self-belief-update.ts';
import type { ActionReceipt } from '../src/cognitive-loop-contracts.ts';
import type { Proposal, RunTicket, ScopeIdentity, SourceRef } from '../src/contracts.ts';
import type { SpeechProfile } from '../src/speech-contract.ts';
import { publish } from './retrieval-fixtures.ts';

// Development mechanics only: synthetic original-type owner declarations and receipts.
// Model, Spark, real executor receipt production and formal CTX quality: NOT_RUN.
const WHO: ScopeIdentity = { tenantId: 'synthetic-native-self', subjectId: 'synthetic-subject',
  personaId: 'synthetic-persona', relationshipId: 'synthetic-relationship' };
const profile: SpeechProfile = { cognitiveBundleId: 'synthetic-bundle', voiceBackendId: 'synthetic-speech',
  backendVersion: 'synthetic-v1', voiceProfileId: 'synthetic-profile', voiceTokenId: 'synthetic-token',
  voiceRevision: 1, locale: 'en', rate: 0, volume: 20, style: 'neutral',
  deviceTokenId: 'synthetic-device', transportProfileId: 'whole-utterance' };
const refKey = (ref: SourceRef) => JSON.stringify([ref.id, ref.revision]);
const receipt = (state: ActionReceipt['state'] = 'unknown'): ActionReceipt => ({
  receiptId: 'synthetic-receipt', intentId: 'synthetic-intent', state, at: 100_000,
  evidence: { synthetic: true, quality: 'NOT_RUN' },
});

function fixture(t: TestContext) {
  const root = mkdtempSync(join(tmpdir(), 'native-cognitive-self-'));
  assert(!root.toLowerCase().includes('onedrive'));
  writeFileSync(join(root, 'INDEX.md'), '# Native Self synthetic fixture\nRetained; no real model, network, or device execution.\n', { flag: 'wx' });
  t.diagnostic('RETAINED_SYNTHETIC_ROOT: ' + root);
  const wall = createManualLiveChoiceClock(100_000), mono = createManualLiveChoiceClock(1000);
  const authority = LocalSqliteAuthority.create({ directory: join(root, 'authority'),
    authorityId: 'synthetic-self-authority', custodyDomain: 'synthetic-self-custody' });
  const vault = AnchoredVault.create({ directory: join(root, 'vault'), vaultId: 'synthetic-self-vault',
    identity: 'synthetic-self-instance', storageDomain: 'synthetic-self-storage', authority, keys: generateKeySet() },
  4, { clock: { wall: wall.read, monotonic: mono.read } });
  // Retain every generated directory as evidence; no recursive deletion or old fixture reuse.
  t.after(() => { vault.close(); authority.close(); });
  const store = vault.store, scope = store.ensureScope(WHO), run = store.beginRun(scope);
  let sequence = 0, fetches = 0, launches = 0;
  const inference = new HttpInferenceAdapter({ transport: 'local_http', endpoint: 'http://127.0.0.1:1/synthetic',
    model: 'synthetic-model', protocol: 'companion-json-v1' }, {
    fetch: async () => { fetches++; throw new Error('NO_NETWORK_IN_NATIVE_SELF_TEST'); },
  });
  const speech = createSilentSpeechTestBackend(profile, () => {
    launches++; throw new Error('NO_SPEECH_EXECUTION_IN_NATIVE_SELF_TEST');
  });
  t.after(() => { assert.equal(fetches, 0); assert.equal(launches, 0); });
  function memory(statement: string, kind: Proposal['kind'] = 'claim',
    basis: 'self_report' | 'observation' = 'self_report', validTo: number | null = null, parents?: SourceRef[]) {
    const current = store.scope(scope.id);
    const sources = parents ?? [store.acceptEvent(current, { source: 'synthetic-native-self', eventKey: String(++sequence),
      evidence: { speakerId: basis === 'self_report' ? WHO.subjectId : 'synthetic-owner',
        speakerRole: basis === 'self_report' ? 'subject' : 'sensor', mode: basis,
        selectedText: statement, occurredAt: wall.read() } })];
    return publish(store, current, sources, { kind, basis, statement, validFrom: null, validTo });
  }
  function config(choices: readonly NativeChoiceInput[] = [], patch: Partial<NativeCognitiveSelfConfig> = {}): NativeCognitiveSelfConfig {
    return { vault, run, identity: WHO, choices, ...patch };
  }
  return { root, wall, mono, authority, vault, store, scope, run, inference, speech, memory, config };
}
type Fixture = ReturnType<typeof fixture>;

function sources(f: Fixture, refs: SourceRef[], run: RunTicket = f.run): CognitiveNativeSources {
  // Same existing Host rule, not an expanded allowlist: <=4 granted roots,
  // each selected MemoryRecord's own ref plus its ORIGINAL direct sourceRefs.
  assert(refs.length <= 4);
  const snapshot = f.store.retrievalSnapshotForRun(run, refs);
  const dependencyRefs = [...new Map(snapshot.selected.flatMap(({ memory }) => [
    { id: memory.id, revision: memory.revision }, ...memory.sourceRefs,
  ]).map(ref => [refKey(ref), { id: ref.id, revision: ref.revision }])).values()];
  const window = f.store.receiptSourceWindow(run, refs);
  const timeCurrent = () => f.wall.read() >= window.asOf
    && (window.expiresAt === null || f.wall.read() < window.expiresAt);
  return { run, asOf: snapshot.asOf, refs, dependencyRefs, memories: snapshot.selected.map(item => item.memory),
    timeCurrent, current() {
      try { f.store.retrievalSnapshotForRun(run, refs); return timeCurrent(); } catch { return false; }
    }, complete() { throw new Error('RECALL_NOT_USED_BY_PREPARE'); } };
}
function runtime(self: CognitiveCycleConfig['self']) {
  return createCognitiveCycleRuntime({ self,
    context: { strategy: 'structured', maxInputTokens: 8192, maxMessageBytes: 32768,
      tokenizerId: 'synthetic-message-counter-only', countMessages: messages => messages.length },
    decision: { parameters: MODEL_ONLY_DECISION_POLICY, seed: 7, read: () => ({ initiative: false,
      modulation: { explorationTemperature: .5, proactiveThreshold: .5, restBias: .5, verbosity: .5, riskAversion: .5 } }) },
  });
}
function prepare(consumer: ReturnType<typeof runtime>, nativeSources: CognitiveNativeSources) {
  return consumer.prepare({ requestId: 'synthetic-native-self-cycle', sources: nativeSources,
    protocolMessages: [{ role: 'system', content: 'Synthetic native Self consumer mechanics.' }],
    currentInput: null, think: null, body: null, readMail: false, callsRemaining: 1 });
}
const chosenName = (memoryRef: SourceRef, value = 'Rowan'): NativeChoiceInput => ({
  attribute: 'name', choice: { state: 'chosen', value, chosenAt: 100_000, ref: memoryRef }, memoryRef,
});

const empiricalAttribute = { namespace: 'synthetic', id: 'empirical-property', revision: 1 };
const empiricalA = { kind: 'text', text: 'A' } as const, empiricalB = { kind: 'text', text: 'B' } as const;
const halfLife = 1000;
function beliefScene(f: Fixture, memoryRef: SourceRef, value: SceneClaim['value'],
  options: { origin?: SceneClaim['origin']; expiresAt?: number } = {}) {
  const scope = f.store.scope(f.scope.id), epoch = { id: scope.id, generation: scope.generation, consentRevision: scope.consentRevision };
  const roots = f.store.sceneSourceSnapshot(epoch, [memoryRef]).roots;
  const kind = roots[0]!.mode === 'observation' ? 'observation' as const : 'report' as const;
  const catalog: SceneCatalog = { version: 2, concepts: [{ ref: empiricalAttribute, kind: 'attribute',
    definition: 'Synthetic empirical property; no identity certification.', labels: [{ language: 'en', text: 'Empirical property' }], status: 'active' }],
  mappingProfiles: [], prototypes: [], declaredSources: roots.map(root => ({ ref: { ...root.ref }, scopeRef: scope.id,
    epoch: { generation: scope.generation, consentRevision: scope.consentRevision }, kind })) };
  const sourceRefs = roots.map(root => ({ ...root.ref }));
  const packet: ScenePacket = { version: 2, ref: { id: 'synthetic-self-packet', revision: 1 }, scopeRef: scope.id,
    epoch: { generation: scope.generation, consentRevision: scope.consentRevision }, occurredAt: f.wall.read(), recordedAt: f.wall.read(),
    applicability: { from: null, to: options.expiresAt ?? null }, sourceRefs, tracks: [],
    objects: [{ id: 'self', typeClaim: { id: 'type', revision: 1 }, trackRef: null, identityClaim: null,
      attributeClaims: [{ id: 'value', revision: 1 }] }],
    claims: [{ id: 'type', revision: 1, kind: 'classification', subject: 'self', predicate: null,
      value: { kind: 'unknown', reason: 'not_observed' }, origin: kind, verification: 'not_verified', sourceRefs, occurredAt: null },
    { id: 'value', revision: 1, kind: 'attribute', subject: 'self', predicate: empiricalAttribute, value,
      origin: options.origin ?? kind, verification: 'not_verified', sourceRefs, occurredAt: f.wall.read() }],
    relations: [], anchors: [], geometry: { kind: 'unknown' }, residuals: [] };
  const service = new SceneAuthorityService(f.store);
  const binding = service.bind({ epoch, publishedRefs: [memoryRef], catalogJson: JSON.stringify(catalog) });
  service.stage(binding, JSON.stringify(packet));
  return { service, binding, packet, roots };
}
function beliefConfig(memoryRefs: SourceRef[], scenes: NativeSelfBeliefInput['scenes']): NativeSelfBeliefInput {
  return { memoryRefs, scenes, selfObjectId: 'self', attributeRef: empiricalAttribute,
    domain: [empiricalA, empiricalB], halfLifeMs: halfLife };
}
function empirical(card: string): SelfBeliefResult {
  const line = card.split('\n').find(line => line.startsWith('SelfBelief: '));
  assert(line, 'computed support must be present in the original factCard/consumer messages');
  return JSON.parse(line.slice('SelfBelief: '.length)) as SelfBeliefResult;
}
function consumedBelief(prepared: ReturnType<typeof prepare>): SelfBeliefResult {
  for (const message of prepared.messages) {
    assert.ok(typeof message.content === 'string');
    if (!message.content.startsWith('{')) continue;
    const context = JSON.parse(message.content) as { purpose?: string; identity?: { english: string } };
    if (context.purpose === 'bounded-cognitive-cycle-context') return empirical(context.identity!.english);
  }
  throw new Error('Original context envelope missing');
}

test('original Store/Scene/Self/prepare consumes changed numerical belief after 4H while current keeps a frozen digest', t => {
  const f = fixture(t), a1 = f.memory('Synthetic evidence A1.'), a2 = f.memory('Synthetic evidence A2.');
  const initialScenes = [beliefScene(f, a1, empiricalA), beliefScene(f, a2, empiricalA)];
  const first = createNativeCognitiveSelf(f.config([], { selfBelief: beliefConfig([a1, a2], initialScenes) }));
  const before = first.self(), beforeBelief = empirical(before.factCard);
  assert.equal(beforeBelief.candidates[0]!.probability, 5 / 6);
  const preparedBefore = prepare(runtime(first.self), sources(f, [a1, a2]));
  assert.deepEqual(consumedBelief(preparedBefore), beforeBelief);
  f.wall.advanceTo(104_000);
  for (let i = 0; i < 100; i++) assert.deepEqual(first.self(), before);
  assert.equal(preparedBefore.current(), true, 'guards do not recompute decay or change selfDigest');
  const b1 = f.memory('Synthetic counterevidence B1.'), b2 = f.memory('Synthetic counterevidence B2.');
  const refs = [a1, a2, b1, b2], run = f.store.beginRun(f.store.scope(f.scope.id));
  const scenes = refs.map((ref, i) => beliefScene(f, ref, i < 2 ? empiricalA : empiricalB));
  const second = createNativeCognitiveSelf(f.config([], { run, selfBelief: beliefConfig(refs, scenes) }));
  const after = second.self(), afterBelief = empirical(after.factCard);
  assert.equal(after.continuity.coreId, before.continuity.coreId);
  assert.equal(afterBelief.asOf, 104_000); assert.equal(afterBelief.candidates[0]!.support, .125);
  assert.equal(afterBelief.candidates[1]!.probability, .8); assert.equal(afterBelief.status, 'SUPPORTED');
  assert(Math.abs(afterBelief.conflict! - 64 / 289) < 1e-14);
  assert.equal(afterBelief.groups.length, 4); assert(afterBelief.sourceRefs.some(ref => refKey(ref) === refKey(a1)));
  const originalSources = sources(f, refs, run), preparedAfter = prepare(runtime(second.self), originalSources);
  assert.deepEqual(consumedBelief(preparedAfter), afterBelief);
  assert.match(after.factCard, /derived\/uncalibrated/); assert.equal(preparedAfter.current(), true);
  assert.deepEqual(after.sourceRefs.map(refKey).sort(), originalSources.dependencyRefs.map(refKey).sort());
  assert.throws(() => prepare(runtime(second.self), { ...originalSources, dependencyRefs: [a1, a2, b1, b2] }), /COGNITIVE_CYCLE_UNAVAILABLE/);
  // Rebinding to a smaller CURRENT source set recomputes, rather than retaining the previous posterior.
  const reduced = createNativeCognitiveSelf(f.config([], { run,
    selfBelief: beliefConfig([b1, b2], scenes.slice(2)) })).self();
  const reducedBelief = empirical(reduced.factCard);
  assert.equal(reducedBelief.candidates[0]!.support, 0); assert.equal(reducedBelief.candidates[1]!.probability, 5 / 6);
  assert.equal(reducedBelief.conflict, 0); assert.equal(reduced.continuity.coreId, before.continuity.coreId);
  t.diagnostic('SELF_BELIEF_CONSUMER_RECEIPT ' + JSON.stringify({
    before: { asOf: beforeBelief.asOf, pA: beforeBelief.candidates[0]!.probability },
    after: { asOf: afterBelief.asOf, pB: afterBelief.candidates[1]!.probability, mass: afterBelief.effectiveMass, conflict: afterBelief.conflict },
    sameCoreId: true, selected: refs.length, grants: originalSources.dependencyRefs.length,
    originalPrepareConsumedNumbers: true, repeatedReads: 100, realModel: 'NOT_RUN', independentAcceptance: 'NOT_RUN',
  }));
});

test('empirical support does not overwrite chosen, declined or undecided identity choices', t => {
  const f = fixture(t), name = f.memory('Synthetic name choice.'), pronoun = f.memory('Synthetic pronoun choice.'),
    gender = f.memory('Synthetic undecided choice.'), evidence = f.memory('Synthetic observation.', 'claim', 'observation');
  const choices: NativeChoiceInput[] = [chosenName(name),
    { attribute: 'pronoun', memoryRef: pronoun, choice: { state: 'declined', declaredAt: 100_000, ref: pronoun } },
    { attribute: 'gender', memoryRef: gender, choice: { state: 'undecided' } }];
  const baseline = createNativeCognitiveSelf(f.config(choices)).self();
  const supported = createNativeCognitiveSelf(f.config(choices, {
    selfBelief: beliefConfig([evidence], [beliefScene(f, evidence, empiricalB)]),
  })).self();
  assert.deepEqual(supported.selectedFacts, baseline.selectedFacts);
  assert.equal(empirical(supported.factCard).candidates[1]!.support, 1);
});

test('derived summaries sharing one original root stay one family and cannot refresh its event time', t => {
  const f = fixture(t), original = f.memory('Synthetic original report.');
  const rootRef = f.store.retrievalSnapshotForRun(f.run, [original]).selected[0]!.rootEventRefs[0]!;
  f.wall.advanceTo(104_000);
  const summary1 = f.memory('Newly recorded summary one.', 'claim', 'self_report', null, [rootRef]);
  const summary2 = f.memory('Newly recorded summary two.', 'claim', 'self_report', null, [rootRef]);
  const scenes = [beliefScene(f, summary1, empiricalA), beliefScene(f, summary2, empiricalB)];
  const adapter = createNativeCognitiveSelf(f.config([], { selfBelief: beliefConfig([summary1, summary2], scenes) }));
  const result = empirical(adapter.self().factCard);
  assert.equal(result.groups.length, 1); assert.equal(result.effectiveMass, 1 / 16);
  assert.deepEqual(result.candidates.map(c => c.support), [1 / 32, 1 / 32]); assert.equal(result.conflict, 1);
  assert.equal(result.groups[0]!.eventAt, 100_000);
});

test('claim source subset keeps its own age when a summary also cites unrelated fresh roots', async t => {
  for (const count of [1, 2]) await t.test(`${count} independent summary families`, child => {
    const f = fixture(child);
    const originals = Array.from({ length: count }, (_, i) => f.memory('Synthetic old attribute report ' + i));
    const oldRoots = f.store.retrievalSnapshotForRun(f.run, originals).selected.map(item => item.rootEventRefs[0]!);
    f.wall.advanceTo(104_000);
    const summaries = oldRoots.map((oldRoot, i) => {
      const fresh = f.memory('Synthetic unrelated fresh observation ' + i);
      const freshRoot = f.store.retrievalSnapshotForRun(f.run, [fresh]).selected[0]!.rootEventRefs[0]!;
      return f.memory('Synthetic summary of old attribute and unrelated fresh event.', 'claim', 'self_report', null, [oldRoot, freshRoot]);
    });
    const scenes = summaries.map((memory, i) => {
      const scene = beliefScene(f, memory, empiricalA);
      scene.packet.ref.revision++;
      scene.packet.claims[1]!.sourceRefs = [{ ...oldRoots[i]! }];
      scene.service.stage(scene.binding, JSON.stringify(scene.packet));
      return scene;
    });
    const adapter = createNativeCognitiveSelf(f.config([], { selfBelief: beliefConfig(summaries, scenes) }));
    const result = consumedBelief(prepare(runtime(adapter.self), sources(f, summaries)));
    child.diagnostic('SELF_BELIEF_CLAIM_SOURCE_AGE ' + JSON.stringify({ count, asOf: result.asOf,
      mass: result.effectiveMass, pA: result.candidates[0]!.probability, status: result.status,
      expectedMass: count / 16, expectedPA: count === 1 ? 9 / 17 : 5 / 9,
      originalPrepareConsumedNumbers: true }));
    assert.equal(result.effectiveMass, count / 16, 'an unrelated root in the memory closure must not refresh claim age');
    assert.equal(result.candidates[0]!.probability, count === 1 ? 9 / 17 : 5 / 9);
    assert.equal(result.status, 'TENTATIVE');
    assert.equal(result.groups.length, count);
    assert(result.groups.every(group => group.eventAt === 100_000 && group.weight === 1 / 16));
  });
});

test('unknown, inferred and quoted scene claims do not fabricate empirical self support', async t => {
  for (const mode of ['unknown', 'inferred', 'quotation', 'third-party'] as const) await t.test(mode, child => {
    const f = fixture(child);
    const event = f.store.acceptEvent(f.scope, { source: 'synthetic-self', eventKey: mode,
      evidence: { speakerId: mode === 'third-party' ? 'synthetic-speaker' : WHO.subjectId,
        speakerRole: mode === 'third-party' ? 'third_party' : 'subject',
        mode: mode === 'quotation' || mode === 'third-party' ? 'quotation' : 'self_report', selectedText: 'Synthetic only.', occurredAt: 100_000 } });
    const memory = publish(f.store, f.scope, [event], { kind: 'episode', basis: mode === 'quotation' || mode === 'third-party'
      ? 'quotation' : 'self_report', statement: 'Synthetic derived report.', validFrom: null, validTo: null });
    const scene = beliefScene(f, memory, mode === 'unknown' ? { kind: 'unknown', reason: 'withheld' } : empiricalA,
      { origin: mode === 'inferred' ? 'inference' : 'report' });
    const result = empirical(createNativeCognitiveSelf(f.config([], { selfBelief: beliefConfig([memory], [scene]) })).self().factCard);
    assert.equal(result.status, 'UNKNOWN'); assert.equal(result.effectiveMass, 0); assert.equal(result.conflict, null);
  });
});

test('original retraction, revision and consent changes invalidate a frozen empirical consumer', async t => {
  for (const change of ['revoke', 'revise', 'consent'] as const) await t.test(change, child => {
    const f = fixture(child), memory = f.memory('Synthetic empirical source.'), scene = beliefScene(f, memory, empiricalA);
    const adapter = createNativeCognitiveSelf(f.config([], { selfBelief: beliefConfig([memory], [scene]) }));
    const prepared = prepare(runtime(adapter.self), sources(f, [memory])); assert.equal(prepared.current(), true);
    if (change === 'revoke') f.store.revoke(f.scope, { ...scene.roots[0]!.ref });
    else if (change === 'revise') f.store.reviseEvent(f.scope, { ...scene.roots[0]!.ref }, {
      speakerId: WHO.subjectId, speakerRole: 'subject', mode: 'self_report', selectedText: 'Synthetic corrected source.', occurredAt: 100_000 });
    else f.store.setLearningConsent(f.scope, true);
    assert.throws(prepared.current, /STALE_RUN|STALE_SOURCE|STALE_CONSENT/); assert.throws(adapter.self, /NATIVE_SELF_UNAVAILABLE/);
  });
});

test('Scene revision and half-open Scene expiry refuse the old empirical projection', async t => {
  for (const change of ['revision', 'expiry'] as const) await t.test(change, child => {
    const f = fixture(child), memory = f.memory('Synthetic bound empirical source.');
    const scene = beliefScene(f, memory, empiricalA, { expiresAt: 100_010 });
    const adapter = createNativeCognitiveSelf(f.config([], { selfBelief: beliefConfig([memory], [scene]) }));
    const prepared = prepare(runtime(adapter.self), sources(f, [memory])); assert.equal(prepared.current(), true);
    if (change === 'revision') {
      scene.packet.ref.revision++; scene.packet.claims[1]!.value = empiricalB;
      scene.service.stage(scene.binding, JSON.stringify(scene.packet));
    } else { f.wall.advanceTo(100_009); assert.equal(prepared.current(), true); f.wall.advanceTo(100_010); }
    assert.throws(prepared.current, /NATIVE_SELF_EVIDENCE_CHANGED|SCENE_PACKET_NOT_CURRENT/);
    assert.throws(adapter.self, /NATIVE_SELF_UNAVAILABLE/);
  });
});

test('last owner getter revalidates Scene pause and revision before returning cached empirical support', async t => {
  for (const change of ['pause', 'revision'] as const) await t.test(change, child => {
    const f = fixture(child), memory = f.memory('Synthetic owner callback empirical source.');
    const scene = beliefScene(f, memory, empiricalA);
    let armed = false, reads = 0, mutations = 0;
    const owner = { get capabilities() {
      if (armed && ++reads === 2) {
        armed = false; mutations++;
        if (change === 'pause') scene.service.pause(scene.binding);
        else {
          scene.packet.ref.revision++; scene.packet.claims[1]!.value = empiricalB;
          scene.service.stage(scene.binding, JSON.stringify(scene.packet));
        }
      }
      return f.inference.capabilities;
    } };
    const adapter = createNativeCognitiveSelf(f.config([], { inference: { owner, memoryRef: null },
      selfBelief: beliefConfig([memory], [scene]) }));
    const before = adapter.self(), prepared = prepare(runtime(adapter.self), sources(f, [memory]));
    assert.deepEqual(consumedBelief(prepared), empirical(before.factCard));
    assert.equal(prepared.current(), true);
    const scopeBefore = f.store.scope(f.scope.id);
    armed = true;
    let returned: boolean | undefined, thrown: unknown;
    try { returned = prepared.current(); } catch (error) { thrown = error; }
    assert.equal(reads, 2); assert.equal(mutations, 1);
    assert.deepEqual(f.store.scope(f.scope.id), scopeBefore, 'Scene-local mutation does not advance Store authority');
    child.diagnostic('SELF_BELIEF_LAST_OWNER_GATE ' + JSON.stringify({ change, reads, mutations,
      storeAuthorityUnchanged: true, returned: returned ?? null, error: thrown instanceof Error ? thrown.message : null }));
    assert.equal(returned, undefined, 'current() must not return cached empirical support after the final getter changes Scene');
    assert(thrown instanceof Error);
    assert.match(thrown.message, change === 'pause' ? /SCENE_PAUSED/ : /NATIVE_SELF_EVIDENCE_CHANGED/);
    assert.throws(adapter.self, /NATIVE_SELF_UNAVAILABLE/, 'failed Scene recheck permanently invalidates the adapter');
  });
});

test('explicit self/property and original four-ref/source boundaries cannot be replaced or expanded', t => {
  const f = fixture(t), memories = Array.from({ length: 5 }, (_, i) => f.memory('Synthetic source ' + i));
  const scene = beliefScene(f, memories[0]!, empiricalA), base = beliefConfig([memories[0]!], [scene]);
  for (const patch of [{ selfObjectId: 'another-object' }, { attributeRef: { ...empiricalAttribute, revision: 2 } }]) {
    const adapter = createNativeCognitiveSelf(f.config([], { selfBelief: { ...base, ...patch } }));
    assert.throws(adapter.self, /NATIVE_SELF_BELIEF_BINDING/);
  }
  assert.throws(() => createNativeCognitiveSelf(f.config([], { selfBelief: { ...base, memoryRefs: memories } })), /NATIVE_SELF_BELIEF_BINDING/);
  const wrongSource = createNativeCognitiveSelf(f.config([], { selfBelief: { ...base, memoryRefs: [memories[1]!] } }));
  assert.throws(wrongSource.self, /NATIVE_SELF_BELIEF_SOURCE/);
  const fake = { read: () => scene.service.read(scene.binding) } as unknown as SceneAuthorityService;
  const fakeAdapter = createNativeCognitiveSelf(f.config([], { selfBelief: { ...base, scenes: [{ service: fake, binding: scene.binding }] } }));
  assert.throws(fakeAdapter.self, TypeError, 'a fabricated CURRENT_STORE_SOURCE_BOUND label is not an original service');
});

test('four original roots feed native Self into prepare/compose; dependency omissions refuse the cycle', t => {
  const f = fixture(t);
  const name = f.memory('A synthetic explicit choice record.'), inference = f.memory('Synthetic inference owner observation.', 'status', 'observation', 100_100);
  const speech = f.memory('Synthetic speech owner observation.', 'status', 'observation', 100_100);
  const episode = f.memory('Synthetic action outcome is not inferred from this prose.', 'episode', 'observation');
  const adapter = createNativeCognitiveSelf(f.config([chosenName(name)], {
    inference: { owner: f.inference, memoryRef: inference }, speech: { owner: f.speech, memoryRef: speech },
    experiences: [{ target: 'synthetic-action', memoryRef: episode, receipt: receipt('unknown') }],
  }));
  const before = adapter.self(), nativeSources = sources(f, [name, inference, speech, episode]);
  assert.equal(before.continuity.status, 'same-subject');
  assert.deepEqual(before.continuity.scopeIdentity, WHO);
  assert(before.selectedFacts.some(fact => fact.target === 'name' && fact.value === 'Rowan'));
  assert(before.selectedFacts.some(fact => fact.target === 'inference.text' && fact.status === 'available'));
  assert(before.selectedFacts.some(fact => fact.target === 'inference.audio' && fact.status === 'unavailable'));
  assert(before.selectedFacts.some(fact => fact.target === 'speech.output' && fact.value === 'synthetic'));
  assert(before.selectedFacts.some(fact => fact.target === 'synthetic-action' && fact.status === 'unknown'
    && fact.support === 'original-receipt' && fact.receipt?.receiptId === 'synthetic-receipt'));
  assert(before.unknowns.some(unknown => unknown.target === 'biological-anatomy' && unknown.code === 'no-supported-evidence'));
  assert(before.unknowns.some(unknown => unknown.code === 'not-inferred-from-telemetry'));
  assert(!before.selectedFacts.some(fact => fact.category === 'body'));
  assert.deepEqual(before.sourceRefs.map(refKey).sort(), nativeSources.dependencyRefs.map(refKey).sort());
  const consumer = runtime(adapter.self), prepared = prepare(consumer, nativeSources);
  const messages = JSON.stringify(prepared.messages);
  assert(messages.includes('Rowan')); assert(messages.includes('synthetic-receipt'));
  assert(messages.includes('biological-anatomy')); assert(messages.includes('unknown'));
  assert.equal(prepared.current(), true);
  f.wall.advanceTo(100_007);
  assert.deepEqual(adapter.self(), before, 'wall tick does not advance projection asOf/revision');
  assert.equal(prepared.current(), true, 'native selfDigest remains stable');
  // A detached answer must not poison the native cache.
  const detached = adapter.self(); (detached.selectedFacts as unknown[]).length = 0;
  assert.deepEqual(adapter.self(), before);
  const omitted = nativeSources.dependencyRefs.find(ref => !nativeSources.refs.some(root => refKey(root) === refKey(ref)))!;
  assert(omitted);
  assert.throws(() => prepare(consumer, { ...nativeSources,
    dependencyRefs: nativeSources.dependencyRefs.filter(ref => refKey(ref) !== refKey(omitted)) }), /COGNITIVE_CYCLE_UNAVAILABLE/);
});

test('explicit chosen, declined and undecided choices retain their original claim support', t => {
  const f = fixture(t), name = f.memory('Prose mentions a different name from the explicit typed choice association.');
  const pronoun = f.memory('Synthetic explicit declined pronoun choice.'), gender = f.memory('Synthetic recorded undecided gender choice.');
  const adapter = createNativeCognitiveSelf(f.config([chosenName(name),
    { attribute: 'pronoun', memoryRef: pronoun, choice: { state: 'declined', declaredAt: 100_000, ref: pronoun } },
    { attribute: 'gender', memoryRef: gender, choice: { state: 'undecided' } },
  ]));
  const facts = adapter.self().selectedFacts;
  assert.equal(facts.find(fact => fact.target === 'name')?.value, 'Rowan');
  assert.equal(facts.find(fact => fact.target === 'pronoun')?.status, 'declined');
  assert.equal(facts.find(fact => fact.target === 'gender')?.status, 'undecided');
  assert(facts.filter(fact => ['name', 'pronoun', 'gender'].includes(fact.target)).every(fact => fact.sourceRefs.length === 2));
});

test('choice source association cannot substitute another record or an observation for a self report', t => {
  const f = fixture(t), first = f.memory('First synthetic self report.'), second = f.memory('Second synthetic self report.');
  assert.throws(() => createNativeCognitiveSelf(f.config([{ ...chosenName(first), memoryRef: second }])), /NATIVE_SELF_CHOICE_REF/);
  const observation = f.memory('A synthetic observer suggested a name.', 'claim', 'observation');
  const adapter = createNativeCognitiveSelf(f.config([chosenName(observation)]));
  assert.throws(adapter.self, /NATIVE_SELF_CHOICE_BASIS/);
  assert.throws(() => createNativeCognitiveSelf(f.config([chosenName(first),
    { attribute: 'gender', memoryRef: first, choice: { state: 'undecided' } }])), /NATIVE_SELF_RECORD_REUSED/);
});


test('missing records stay unknown; missing receipt and typed UNKNOWN retain distinct original episode support', t => {
  const f = fixture(t), unrecorded = f.memory('This prose says completed, but no receipt exists.', 'episode', 'observation');
  const unknown = f.memory('Synthetic uncertain execution.', 'episode', 'observation');
  const adapter = createNativeCognitiveSelf(f.config([
    { attribute: 'gender', choice: { state: 'undecided' }, memoryRef: null },
  ], {
    inference: { owner: f.inference, memoryRef: null }, speech: { owner: f.speech, memoryRef: null },
    experiences: [
      { target: 'no-record', receipt: receipt('completed'), memoryRef: null },
      { target: 'no-receipt', receipt: null, memoryRef: unrecorded },
      { target: 'unknown-receipt', receipt: receipt('unknown'), memoryRef: unknown },
    ],
  }));
  const self = adapter.self();
  for (const target of ['gender', 'inference', 'speech.output', 'no-record'])
    assert(self.unknowns.some(reason => reason.target === target && reason.code === 'no-supported-evidence'
      && reason.sourceRefs.length === 0));
  assert(self.unknowns.some(reason => reason.target === 'no-receipt' && reason.code === 'outcome-unrecorded'));
  assert(self.unknowns.some(reason => reason.target === 'unknown-receipt' && reason.code === 'reported-unknown'));
  assert.equal(self.selectedFacts.find(fact => fact.target === 'no-receipt')?.status, 'unknown');
  assert.equal(self.selectedFacts.find(fact => fact.target === 'no-receipt')?.receipt, undefined);
  assert.equal(self.selectedFacts.find(fact => fact.target === 'unknown-receipt')?.receipt?.state, 'unknown');
  assert(!self.selectedFacts.some(fact => fact.category === 'capability' || fact.status === 'completed' || fact.target === 'gender'));
  assert.deepEqual(self.sourceRefs.map(refKey).sort(), sources(f, [unrecorded, unknown]).dependencyRefs.map(refKey).sort());
  assert.match(self.factCard, /supporting memoryRef is missing/);
});

test('capability and receipt associations cannot borrow unrelated claim records', t => {
  const f = fixture(t), claim = f.memory('Synthetic identity claim, not an owner observation or episode.');
  const owner = createNativeCognitiveSelf(f.config([], { inference: { owner: f.inference, memoryRef: claim } }));
  assert.throws(owner.self, /NATIVE_SELF_OWNER_BASIS/);
  const episode = createNativeCognitiveSelf(f.config([], {
    experiences: [{ target: 'wrong-kind', receipt: receipt('completed'), memoryRef: claim }],
  }));
  assert.throws(episode.self, /NATIVE_SELF_CORE_invalid-input/);
});

test('changed native owner declarations invalidate supported cached facts without rebinding the old record', t => {
  const f = fixture(t), inference = f.memory('Synthetic inference owner observation.', 'status', 'observation', 100_100);
  const adapter = createNativeCognitiveSelf(f.config([], { inference: { owner: f.inference, memoryRef: inference } }));
  const consumer = runtime(adapter.self), prepared = prepare(consumer, sources(f, [inference]));
  assert.equal(prepared.current(), true);
  const originalVersion = f.inference.capabilities.modelVersion;
  f.inference.capabilities.modelVersion = 'synthetic-changed-model';
  assert.throws(prepared.current, /NATIVE_SELF_OWNER_CHANGED/);
  f.inference.capabilities.modelVersion = originalVersion;
  assert.throws(adapter.self, /NATIVE_SELF_UNAVAILABLE/, 'reverting a declaration does not revive an invalidated adapter');
});

test('published record and ancestor expiry invalidate a prepared cycle at the native boundary', async t => {
  for (const ancestor of [false, true]) await t.test(ancestor ? 'ancestor expiry' : 'record expiry', child => {
    const f = fixture(child), parent = f.memory('Synthetic expiring self report.', 'claim', 'self_report', 100_010);
    const ref = ancestor ? f.memory('Synthetic child with longer declared validity.', 'claim', 'self_report', null, [parent]) : parent;
    const adapter = createNativeCognitiveSelf(f.config([chosenName(ref)]));
    const prepared = prepare(runtime(adapter.self), sources(f, [ref]));
    const original = adapter.self();
    f.wall.advanceTo(100_009);
    assert.deepEqual(adapter.self(), original); assert.equal(prepared.current(), true);
    f.wall.advanceTo(100_010);
    assert.throws(prepared.current, /STALE_SOURCE|NATIVE_SELF_SOURCE_EXPIRED/);
    assert.throws(adapter.self, /NATIVE_SELF_UNAVAILABLE/);
  });
});

test('original source retraction and revision refuse old cached evidence and its original run', async t => {
  for (const revise of [false, true]) await t.test(revise ? 'original event revision' : 'original event retraction', child => {
    const f = fixture(child), ref = f.memory('Synthetic sourced name.');
    const event = f.store.retrievalSnapshotForRun(f.run, [ref]).selected[0]!.memory.sourceRefs[0]!;
    const adapter = createNativeCognitiveSelf(f.config([chosenName(ref)]));
    const prepared = prepare(runtime(adapter.self), sources(f, [ref]));
    assert.equal(prepared.current(), true);
    if (revise) f.store.reviseEvent(f.scope, { ...event }, { speakerId: WHO.subjectId, speakerRole: 'subject',
      mode: 'self_report', selectedText: 'Synthetic source correction.', occurredAt: 100_000 });
    else f.store.revoke(f.scope, { ...event });
    assert.throws(prepared.current, /STALE_RUN|STALE_SOURCE/);
    assert.throws(adapter.self, /NATIVE_SELF_UNAVAILABLE/);
  });
});

test('all four identity fields and the original run must match; core identity excludes sequence and runtime', t => {
  const f = fixture(t);
  for (const field of ['tenantId', 'subjectId', 'personaId', 'relationshipId'] as const) {
    const wrong = createNativeCognitiveSelf(f.config([], { identity: { ...WHO, [field]: 'different-synthetic-label' } }));
    assert.throws(wrong.self, /NATIVE_SELF_IDENTITY_MISMATCH/);
  }
  const other = f.store.ensureScope({ ...WHO, subjectId: 'another-synthetic-subject' });
  const wrongRun = createNativeCognitiveSelf(f.config([], { run: f.store.beginRun(other) }));
  assert.throws(wrongRun.self, /NATIVE_SELF_IDENTITY_MISMATCH/);
  const adapter = createNativeCognitiveSelf(f.config()), before = adapter.self(), sequence = f.vault.head.sequence;
  f.memory('An unrelated synthetic publication advances storage sequence.');
  assert(f.vault.head.sequence > sequence);
  assert.deepEqual(adapter.self(), before, 'storage writes outside fixed sources do not rewrite Self');
  const scope = f.store.setLearningConsent(f.scope, true);
  assert.throws(adapter.self, /STALE_CONSENT|STALE_RUN/);
  const next = createNativeCognitiveSelf(f.config([], { run: f.store.beginRun(scope) })).self();
  assert.equal(next.continuity.coreId, before.continuity.coreId);
  assert.notEqual(next.continuity.runtimeEpoch, before.continuity.runtimeEpoch);
  assert(!next.continuity.coreId.includes(f.root));
});

test('owner read callbacks cannot return cached facts after expiry or original source retraction', async t => {
  for (const expire of [true, false]) await t.test(expire ? 'passive terminal time' : 'native scope recheck', child => {
    const f = fixture(child), ref = f.memory('Synthetic owner observation.', 'status', 'observation', 100_010);
    const event = f.store.retrievalSnapshotForRun(f.run, [ref]).selected[0]!.memory.sourceRefs[0]!;
    let armed = false, reads = 0;
    const owner = { get capabilities() {
      if (armed && ++reads === 2) {
        armed = false;
        if (expire) f.wall.advanceTo(100_010);
        else f.store.revoke(f.scope, { ...event });
      }
      return f.inference.capabilities;
    } };
    const adapter = createNativeCognitiveSelf(f.config([], { inference: { owner, memoryRef: ref } }));
    assert(adapter.self().selectedFacts.some(fact => fact.target === 'inference.text'));
    armed = true;
    assert.throws(adapter.self, expire ? /NATIVE_SELF_SOURCE_EXPIRED/ : /NATIVE_SELF_RUN_MISMATCH/);
    assert.throws(adapter.self, /NATIVE_SELF_UNAVAILABLE/);
  });
});


// Deterministic elapsed-work instrumentation only, not formal CTX/model quality evidence.
// The real clone runs first; only the original fixture's passive manual wall is advanced.
test('native Self rejects expiry crossed during initial projection or cached output cloning', { concurrency: false }, async t => {
  for (const phase of ['initial projection', 'cached output cloning'] as const)
    await t.test(phase, { concurrency: false }, child => {
      const f = fixture(child), expiresAt = 100_010;
      const expiring = f.memory('Synthetic expiring source for the return boundary.', 'claim', 'self_report', expiresAt);
      // The cached arm expires an original ancestor while the selected child has no own TTL.
      const ref = phase === 'initial projection' ? expiring
        : f.memory('Synthetic child supported by an expiring ancestor.', 'claim', 'self_report', null, [expiring]);
      const adapter = createNativeCognitiveSelf(f.config([chosenName(ref)]));
      assert.equal(f.store.receiptSourceWindow(f.run, [ref]).expiresAt, expiresAt);
      f.wall.advanceTo(expiresAt - 1);
      if (phase === 'cached output cloning')
        assert(adapter.self().selectedFacts.some(fact => fact.id === ref.id && fact.target === 'name'));

      const originalClone = globalThis.structuredClone as typeof globalThis.structuredClone & (<T>(value: T, options?: StructuredSerializeOptions | Parameters<typeof globalThis.structuredClone>[1]) => T);
      let armed = true, crossings = 0, didReturn = false;
      let returned: ReturnType<typeof adapter.self> | null = null, thrown: unknown;
      globalThis.structuredClone = <T>(value: T, options?: Parameters<typeof originalClone>[1]): T => {
        const result = originalClone(value, options);
        if (armed && result !== null && typeof result === 'object') {
          const view = result as { factCard?: unknown; selectedFacts?: readonly { id?: unknown; target?: unknown }[];
            unknowns?: readonly unknown[] };
          const identityProjection = typeof view.factCard === 'string' && Array.isArray(view.selectedFacts)
            && view.selectedFacts.some(fact => fact.id === ref.id && fact.target === 'name');
          // In the initial arm this selects the real core's first identity context clone,
          // before the remaining projection/render work. A cached read has no core projection:
          // its matching clone is the adapter's detached complete output.
          if (identityProjection && (phase === 'cached output cloning'
            || (Array.isArray(view.unknowns) && view.unknowns.length === 0))) {
            armed = false; crossings++;
            f.wall.advanceTo(expiresAt);
          }
        }
        return result;
      };
      try {
        try { returned = adapter.self(); didReturn = true; } catch (error) { thrown = error; }
      } finally { globalThis.structuredClone = originalClone; }
      assert.equal(globalThis.structuredClone, originalClone);
      assert.equal(crossings, 1, 'the intended real clone must cross the native expiry exactly once');
      assert.equal(f.wall.read(), expiresAt);
      if (returned !== null)
        assert(returned.selectedFacts.some(fact => fact.id === ref.id && fact.target === 'name' && fact.status === 'chosen'));
      assert.equal(didReturn, false, `${phase}: self() returned supported facts after the source window expired`);
      assert(thrown instanceof Error);
      assert.equal(thrown.message, 'NATIVE_SELF_SOURCE_EXPIRED');
    });
});
