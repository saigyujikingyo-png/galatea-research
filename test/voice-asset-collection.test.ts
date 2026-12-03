import assert from 'node:assert/strict';
import { test } from 'node:test';
import { createHash } from 'node:crypto';
import { inspectVoiceAssetBinding, inspectVoiceAssetCollection, inspectVoiceAssetCollectionMigration,
  voiceAssetDigest, VOICE_COLLECTION_LIMITS } from '../src/voice-asset-contract.ts';
import type { HostVoiceCollection, SyntheticVoiceAsset, VoiceCollectionCurrent, VoiceCollectionEntry } from '../src/voice-asset-contract.ts';

const hash = (value: string) => createHash('sha256').update(value).digest('hex');
function fixtureAsset(assetId = 'fixture-primary', revision = 0): SyntheticVoiceAsset {
  const body: Omit<SyntheticVoiceAsset, 'digest'> = {
    version: 'SyntheticVoiceAsset/0.1', assetId, revision, provenance: 'TEXT_DESIGNED_SYNTHETIC',
    design: { text: 'An invented synthetic test voice with a measured cadence.',
      model: { modelId: 'fixture/design-engine', revision: 'a'.repeat(40), manifestSha256: hash('fixture design manifest') } },
    referenceAudioSha256: hash('fixture reference declaration only'),
    synthesisModel: { modelId: 'fixture/synthesis-engine', revision: 'b'.repeat(40), manifestSha256: hash('fixture synthesis manifest') },
  };
  return { ...body, digest: voiceAssetDigest(body) };
}
function entry(asset: SyntheticVoiceAsset, role: VoiceCollectionEntry['role'] = 'CANDIDATE'): VoiceCollectionEntry {
  return { role, asset };
}
function selected(asset: SyntheticVoiceAsset): VoiceCollectionCurrent {
  return { state: 'HOST_DECLARED_SELECTED', choiceReceiptSha256: hash('fixture choice receipt'),
    asset: { assetId: asset.assetId, revision: asset.revision, digest: asset.digest } };
}
function fixture(entries: readonly VoiceCollectionEntry[] = [entry(fixtureAsset()), entry(fixtureAsset('fixture-spare'), 'ALTERNATE'),
  entry(fixtureAsset('fixture-reference'), 'REFERENCE')], current: VoiceCollectionCurrent = { state: 'UNSELECTED' }): HostVoiceCollection {
  return { version: 'HostVoiceCollection/0.1', identity: { tenantId: 'fixture-tenant', subjectId: 'fixture-subject', personaId: 'fixture-persona' },
    generation: 7, entries, current };
}
function changedBody(original: SyntheticVoiceAsset) {
  const { digest: oldDigest, ...body } = structuredClone(original);
  assert.equal(typeof oldDigest, 'string');
  return { ...body, design: { ...body.design, model: { ...body.design.model } }, synthesisModel: { ...body.synthesisModel } };
}
function changedAsset(original: SyntheticVoiceAsset, change: (body: ReturnType<typeof changedBody>) => void): SyntheticVoiceAsset {
  const body = changedBody(original); change(body);
  return { ...body, digest: voiceAssetDigest(body) };
}
function rejected(value: unknown, expected = 'INVALID_DECLARATION') {
  const result = inspectVoiceAssetCollection(value);
  assert.equal(result.status, 'REJECTED'); assert.equal(result.code, expected);
  assert.equal(result.collection, null); assert.equal(result.assetDigest, null);
  assert.equal(result.authentication, 'NOT_AUTHENTICATED'); assert.equal(result.authorization, 'NOT_AUTHORIZED');
  assert.equal(result.audio, 'NOT_VERIFIED'); assert.equal(result.models, 'NOT_VERIFIED');
  assert.equal(result.activation, 'NOT_PERFORMED');
}

test('candidate roles never select a voice; unselected and declined retain their directory', () => {
  for (const current of [{ state: 'UNSELECTED' }, { state: 'DECLINED', choiceReceiptSha256: hash('fixture declined') }] as const) {
    for (const entries of [[], fixture().entries]) {
      const input = fixture(entries, current), result = inspectVoiceAssetCollection(input);
      assert.equal(result.status, 'DECLARATION_VALID_ONLY'); assert.deepEqual(result.collection, input);
      assert.equal(result.assetDigest, null); assert.deepEqual(result.collection?.current, current);
      assert.equal(result.authentication, 'NOT_AUTHENTICATED'); assert.equal(result.authorization, 'NOT_AUTHORIZED');
      assert.equal(result.audio, 'NOT_VERIFIED'); assert.equal(result.models, 'NOT_VERIFIED');
      assert.equal(result.activation, 'NOT_PERFORMED');
    }
  }
  rejected({ ...fixture(), current: { state: 'UNSELECTED', asset: selected(fixtureAsset()) } });
  rejected({ ...fixture(), current: { state: 'DECLINED' } });
});

test('current matches exactly one id revision and digest, including an explicitly chosen reference', () => {
  const first = fixtureAsset(), later = fixtureAsset(first.assetId, 1);
  const entries = [entry(first), entry(later, 'REFERENCE')];
  for (const target of [first, later]) {
    const input = fixture(entries, selected(target)), result = inspectVoiceAssetCollection(input);
    assert.equal(result.status, 'DECLARATION_VALID_ONLY'); assert.equal(result.code, 'HOST_SELECTION_DECLARED');
    assert.equal(result.assetDigest, target.digest); assert.deepEqual(result.collection?.current, selected(target));
    assert.equal(result.authorization, 'NOT_AUTHORIZED');
  }
  const current = selected(later);
  if (current.state !== 'HOST_DECLARED_SELECTED') assert.fail();
  for (const patch of [{ assetId: 'missing-asset' }, { revision: 2 }, { digest: first.digest }])
    rejected(fixture(entries, { ...current, asset: { ...current.asset, ...patch } }), 'CURRENT_ASSET_MISMATCH');
  rejected(fixture([], current), 'CURRENT_ASSET_MISMATCH');
  rejected({ ...fixture(), current: { ...current, asset: [current.asset, current.asset] } });
});

test('one asset revision cannot be aliased or replaced under multiple roles', () => {
  const original = fixtureAsset(), replacement = changedAsset(original, body => { body.design.text = 'A distinct invented design.'; });
  for (const duplicate of [original, replacement])
    rejected(fixture([entry(original), entry(duplicate, 'REFERENCE')]), 'DUPLICATE_ASSET_REVISION');
  rejected({ ...fixture(), entries: [{ role: 'PREFERRED', asset: original }] });
  const corruptUnused = { ...fixtureAsset('unused-reference'), digest: hash('wrong declaration digest') };
  rejected(fixture([entry(original), entry(corruptUnused, 'REFERENCE')], selected(original)), 'ASSET_DIGEST_MISMATCH');
});

test('same reference audio with a different model remains a distinct unverified execution binding', () => {
  const original = fixtureAsset();
  const next = changedAsset(original, body => { body.revision++; body.synthesisModel.revision = 'c'.repeat(40); });
  assert.equal(next.referenceAudioSha256, original.referenceAudioSha256); assert.notEqual(next.digest, original.digest);
  const result = inspectVoiceAssetCollection(fixture([entry(original), entry(next, 'ALTERNATE')], selected(next)));
  assert.equal(result.status, 'DECLARATION_VALID_ONLY'); assert.equal(result.collection?.entries.length, 2);
  assert.equal(result.assetDigest, next.digest); assert.equal(result.models, 'NOT_VERIFIED');
  rejected(fixture([entry(next)], selected(original)), 'CURRENT_ASSET_MISMATCH');
  rejected({ ...fixture(), verified: true });
  rejected({ ...fixture(), entries: [{ ...entry(original), verified: true }] });
  rejected(fixture([entry({ ...original, verified: true } as SyntheticVoiceAsset)]));
});

test('preservation migration ignores entry ordering and keeps all three explicit current states', () => {
  const initial = fixture();
  for (const current of [{ state: 'UNSELECTED' }, { state: 'DECLINED', choiceReceiptSha256: hash('fixture declined') },
    selected(initial.entries[1]!.asset)] as const) {
    const from = fixture(initial.entries, current), to = { ...from, generation: 8, entries: [...from.entries].reverse() };
    const result = inspectVoiceAssetCollectionMigration({ from, to });
    assert.equal(result.status, 'DECLARATIONS_MATCH_ONLY'); assert.equal(result.revalidation, 'NOT_EVALUATED');
    assert.equal(result.assetDigest, current.state === 'HOST_DECLARED_SELECTED' ? current.asset.digest : null);
    assert.equal(result.authentication, 'NOT_AUTHENTICATED'); assert.equal(result.authorization, 'NOT_AUTHORIZED');
    assert.equal(result.audio, 'NOT_VERIFIED'); assert.equal(result.models, 'NOT_VERIFIED');
    assert.equal(result.activation, 'NOT_PERFORMED');
  }
});

test('migration cannot change identity generation roles or explicit current and receipt', () => {
  const initial = fixture(), from = fixture(initial.entries, selected(initial.entries[0]!.asset));
  const to = { ...from, generation: 8 };
  for (const field of ['tenantId', 'subjectId', 'personaId'] as const)
    assert.equal(inspectVoiceAssetCollectionMigration({ from, to: { ...to, identity: { ...to.identity, [field]: 'other-fixture' } } }).code, 'IDENTITY_MISMATCH');
  for (const generation of [0, 7])
    assert.equal(inspectVoiceAssetCollectionMigration({ from, to: { ...to, generation } }).code, 'GENERATION_NOT_ADVANCED');
  assert.equal(inspectVoiceAssetCollectionMigration({ from, to: { ...to, entries: [entry(from.entries[0]!.asset, 'ALTERNATE'), ...from.entries.slice(1)] } }).code,
    'COLLECTION_ROLE_NOT_PRESERVED');
  for (const current of [{ state: 'UNSELECTED' }, { state: 'DECLINED', choiceReceiptSha256: hash('fixture declined') },
    selected(from.entries[1]!.asset), { ...from.current, choiceReceiptSha256: hash('different receipt') }] as const)
    assert.equal(inspectVoiceAssetCollectionMigration({ from, to: { ...to, current } }).code, 'CHOICE_NOT_PRESERVED');
});

test('valid replacement hashes cannot transfer preservation or verification to new assets or models', () => {
  const original = fixtureAsset(), from = fixture([entry(original)], selected(original));
  const changes: ((body: ReturnType<typeof changedBody>) => void)[] = [
    body => { body.assetId = 'another-fixture'; }, body => { body.revision++; },
    body => { body.design.text = 'An updated invented design.'; },
    body => { body.design.model.modelId = 'fixture/other-design'; },
    body => { body.design.model.revision = 'd'.repeat(40); },
    body => { body.design.model.manifestSha256 = hash('different design manifest'); },
    body => { body.referenceAudioSha256 = hash('different synthetic reference declaration'); },
    body => { body.synthesisModel.modelId = 'fixture/other-synthesis'; },
    body => { body.synthesisModel.revision = 'e'.repeat(40); },
    body => { body.synthesisModel.manifestSha256 = hash('different synthesis manifest'); },
  ];
  for (const change of changes) {
    const asset = changedAsset(original, change), to = { ...fixture([entry(asset)], selected(asset)), generation: 8 };
    assert.equal(inspectVoiceAssetCollection(to).status, 'DECLARATION_VALID_ONLY');
    const result = inspectVoiceAssetCollectionMigration({ from, to });
    assert.equal(result.status, 'REJECTED'); assert.equal(result.code, 'ASSET_BINDING_CHANGED_REVALIDATION_REQUIRED');
    assert.equal(result.revalidation, 'REQUIRED'); assert.equal(result.assetDigest, null);
    assert.equal(result.audio, 'NOT_VERIFIED'); assert.equal(result.models, 'NOT_VERIFIED');
    assert.equal(result.activation, 'NOT_PERFORMED');
  }
  const unselected = fixture([entry(original)]);
  for (const entries of [[], [entry(original), entry(fixtureAsset('added-fixture'))]]) {
    const result = inspectVoiceAssetCollectionMigration({ from: unselected, to: { ...unselected, generation: 8, entries } });
    assert.equal(result.code, 'ASSET_BINDING_CHANGED_REVALIDATION_REQUIRED');
  }
});

test('sixteen entries and an empty unselected collection are bounded; copied output is deeply frozen', () => {
  const entries = Array.from({ length: VOICE_COLLECTION_LIMITS.entries }, (_, index) => entry(fixtureAsset('fixture-' + index)));
  const input = fixture(entries), result = inspectVoiceAssetCollection(input);
  assert.equal(result.status, 'DECLARATION_VALID_ONLY'); assert.equal(result.collection?.entries.length, 16);
  assert(Object.isFrozen(result)); assert(Object.isFrozen(result.collection)); assert(Object.isFrozen(result.collection?.entries));
  assert(Object.isFrozen(result.collection?.entries[0])); assert(Object.isFrozen(result.collection?.entries[0]?.asset.design.model));
  assert(Object.isFrozen(result.collection?.current)); assert.notEqual(result.collection, input);
  const copied = result.collection!;
  entries[0] = entry(fixtureAsset('mutated-input'));
  assert.equal(copied.entries[0]?.asset.assetId, 'fixture-0');
  assert.equal(inspectVoiceAssetCollectionMigration({ from: copied, to: { ...copied, generation: 8, entries: [...copied.entries].reverse() } }).status,
    'DECLARATIONS_MATCH_ONLY');
  rejected(fixture([...entries, entry(fixtureAsset('overflow'))]), 'COLLECTION_LIMIT');
  rejected({ ...fixture(), generation: -0 });
});

test('migration accepts two full valid collections despite their combined escaped size', () => {
  const entries = Array.from({ length: VOICE_COLLECTION_LIMITS.entries }, (_, index) =>
    entry(changedAsset(fixtureAsset('full-fixture-' + index), body => { body.design.text = '\u0001'.repeat(2048); })));
  const from = fixture(entries), to = { ...from, generation: 8, entries: [...entries].reverse() };
  for (const value of [from, to]) {
    assert(Buffer.byteLength(JSON.stringify(value), 'utf8') < 262144);
    assert.equal(inspectVoiceAssetCollection(value).status, 'DECLARATION_VALID_ONLY');
  }
  assert(Buffer.byteLength(JSON.stringify({ from, to }), 'utf8') > 262144);
  assert.equal(inspectVoiceAssetCollectionMigration({ from, to }).status, 'DECLARATIONS_MATCH_ONLY');
});

test('closed data rejects getters proxies arrays with holes and hidden state without callbacks', () => {
  let callbacks = 0;
  const getter = { ...fixture() };
  Object.defineProperty(getter, 'current', { enumerable: true, get() { callbacks++; throw new Error('do not execute'); } });
  const proxy = new Proxy(fixture(), { get() { callbacks++; throw new Error('do not execute'); }, ownKeys() { callbacks++; return []; } });
  const nested = { ...fixtureAsset() };
  Object.defineProperty(nested, 'design', { enumerable: true, get() { callbacks++; throw new Error('do not execute'); } });
  for (const input of [getter, proxy, fixture([entry(nested)]), { ...fixture(), entries: new Array(1) },
    { ...fixture(), toJSON() { callbacks++; return {}; } }, { ...fixture(), audioBytes: new Uint8Array([1, 2]) }]) rejected(input);
  const hidden = { ...fixture() }; Object.defineProperty(hidden, 'verified', { value: true }); rejected(hidden);
  const cyclic: Record<string, unknown> = { ...fixture() }; cyclic.entries = [cyclic]; rejected(cyclic);
  assert.equal(inspectVoiceAssetCollectionMigration({ from: fixture(), to: proxy }).status, 'REJECTED');
  assert.equal(callbacks, 0);
});

test('legacy bindings retain their old declined spelling and reject collection fields', () => {
  const current = { state: 'DECLINED', choiceReceiptSha256: hash('fixture declined') } as const;
  const input = fixture([], current);
  const legacy = { version: 'HostVoiceBinding/0.1', identity: input.identity, generation: 7,
    choice: { ...current, state: 'DECLARED_DECLINED' } };
  assert.equal(inspectVoiceAssetBinding(legacy).code, 'DECLINED');
  assert.equal(inspectVoiceAssetBinding({ ...legacy, entries: [] }).status, 'REJECTED');
  assert.equal(inspectVoiceAssetBinding(input).status, 'REJECTED');
  rejected(legacy); rejected({ ...input, current: legacy.choice });
  assert.equal(inspectVoiceAssetCollection(input).status, 'DECLARATION_VALID_ONLY');
});

test('separate migration copy budgets preserve the closed outer and endpoint boundaries', () => {
  const from = fixture(), to = { ...from, generation: 8 };
  let callbacks = 0;
  const getter = { from, to };
  Object.defineProperty(getter, 'from', { enumerable: true, get() { callbacks++; throw new Error('must not execute'); } });
  const proxy = new Proxy({ from, to }, { getPrototypeOf() { callbacks++; throw new Error('must not execute'); } });
  const endpointProxy = new Proxy(to, { ownKeys() { callbacks++; throw new Error('must not execute'); } });
  const hidden = { from, to }; Object.defineProperty(hidden, 'verified', { value: true });
  for (const value of [getter, proxy, { from, to: endpointProxy }, hidden,
    { from, to, toJSON() { callbacks++; return {}; } }, { from, to, accepted: true }]) {
    const result = inspectVoiceAssetCollectionMigration(value);
    assert.equal(result.status, 'REJECTED'); assert.equal(result.assetDigest, null);
    assert.equal(result.authorization, 'NOT_AUTHORIZED');
  }
  assert.equal(callbacks, 0);
  assert.equal(inspectVoiceAssetCollectionMigration(Object.assign(Object.create(null), { from, to })).status, 'DECLARATIONS_MATCH_ONLY');
});
