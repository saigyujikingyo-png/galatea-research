import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { test } from 'node:test';
import { inspectVoiceAssetCollection, inspectVoiceAssetCollectionMigration, voiceAssetDigest,
  VOICE_COLLECTION_LIMITS } from '../src/voice-asset-contract.ts';
import type { HostVoiceCollection, SyntheticVoiceAsset, VoiceCollectionCurrent,
  VoiceCollectionEntry, VoiceCollectionInspection } from '../src/voice-asset-contract.ts';

// Invented metadata only: no audio bytes, private designs, listening notes or execution claims.
const hash = (label: string) => createHash('sha256').update(label).digest('hex');
const model = (label: string) => ({ modelId: `synthetic.${label}`, revision: hash(`${label}.revision`),
  manifestSha256: hash(`${label}.manifest`) });
type AssetBody = Omit<SyntheticVoiceAsset, 'digest'>;
function asset(assetId: string, revision = 1): SyntheticVoiceAsset {
  const body: AssetBody = { version: 'SyntheticVoiceAsset/0.1', assetId, revision,
    provenance: 'TEXT_DESIGNED_SYNTHETIC', design: { text: `Invented metadata design for ${assetId}`, model: model('design') },
    referenceAudioSha256: hash('not an audio file; synthetic metadata marker'), synthesisModel: model('synthesis') };
  return { ...body, digest: voiceAssetDigest(body) };
}
function changedAsset(original: SyntheticVoiceAsset, patch: Partial<AssetBody>): SyntheticVoiceAsset {
  const { digest: _oldDigest, ...body } = original;
  const next = { ...body, ...patch };
  return { ...next, digest: voiceAssetDigest(next) };
}
function entries(): VoiceCollectionEntry[] {
  return [{ role: 'CANDIDATE', asset: asset('voice.alpha', 1) },
    { role: 'REFERENCE', asset: asset('voice.alpha', 2) },
    { role: 'ALTERNATE', asset: asset('voice.beta', 1) }];
}
function selected(value: SyntheticVoiceAsset): VoiceCollectionCurrent {
  return { state: 'HOST_DECLARED_SELECTED', choiceReceiptSha256: hash('synthetic choice declaration'),
    asset: { assetId: value.assetId, revision: value.revision, digest: value.digest } };
}
function collection(items: readonly VoiceCollectionEntry[] = entries(), current: VoiceCollectionCurrent = { state: 'UNSELECTED' }): HostVoiceCollection {
  return { version: 'HostVoiceCollection/0.1', identity: { tenantId: 'synthetic.tenant', subjectId: 'synthetic.subject', personaId: 'synthetic.persona' },
    generation: 7, entries: items, current };
}
function selectedCollection(): HostVoiceCollection {
  const items = entries(); return collection(items, selected(items[1]!.asset));
}
type Assurance = Pick<VoiceCollectionInspection, 'authentication' | 'authorization' | 'audio' | 'models' | 'activation'>;
function unverified(value: Assurance) {
  assert.deepEqual({ authentication: value.authentication, authorization: value.authorization, audio: value.audio,
    models: value.models, activation: value.activation }, { authentication: 'NOT_AUTHENTICATED', authorization: 'NOT_AUTHORIZED',
    audio: 'NOT_VERIFIED', models: 'NOT_VERIFIED', activation: 'NOT_PERFORMED' });
}
function valid(value: unknown) {
  const result = inspectVoiceAssetCollection(value);
  assert.equal(result.status, 'DECLARATION_VALID_ONLY'); assert.ok(result.collection); unverified(result);
  return { result, parsed: result.collection };
}
function rejected(value: unknown, code: string) {
  const result = inspectVoiceAssetCollection(value);
  assert.equal(result.status, 'REJECTED'); assert.equal(result.code, code);
  assert.equal(result.collection, null); assert.equal(result.assetDigest, null); unverified(result);
}
function migrated(from: HostVoiceCollection, to: HostVoiceCollection) {
  const result = inspectVoiceAssetCollectionMigration({ from, to });
  assert.equal(result.status, 'DECLARATIONS_MATCH_ONLY'); assert.equal(result.revalidation, 'NOT_EVALUATED'); unverified(result);
  return result;
}
function rejectedMigration(from: HostVoiceCollection, to: HostVoiceCollection, code: string,
  revalidation: 'NOT_EVALUATED' | 'REQUIRED' = 'NOT_EVALUATED') {
  // Both endpoints must be independently valid declarations; a schema error cannot impersonate a migration gate.
  valid(from); valid(to);
  const result = inspectVoiceAssetCollectionMigration({ from, to });
  assert.equal(result.status, 'REJECTED'); assert.equal(result.code, code);
  assert.equal(result.assetDigest, null); assert.equal(result.revalidation, revalidation); unverified(result);
}

test('all catalogue roles and coexisting revisions require an explicit current pointer, never grant authority', () => {
  const items = entries(), unselected = valid(collection(items));
  assert.equal(unselected.result.code, 'UNSELECTED'); assert.equal(unselected.result.assetDigest, null);
  for (const entry of items) {
    const declared = collection(items, selected(entry.asset)), original = JSON.stringify(declared);
    const { result, parsed } = valid(declared);
    assert.equal(result.code, 'HOST_SELECTION_DECLARED'); assert.equal(result.assetDigest, entry.asset.digest);
    assert.deepEqual(parsed.current, declared.current); assert.deepEqual(parsed.entries, declared.entries);
    assert.notEqual(parsed.entries, declared.entries); assert.notEqual(parsed.current, declared.current);
    assert.ok(Object.isFrozen(result) && Object.isFrozen(parsed) && Object.isFrozen(parsed.entries) && Object.isFrozen(parsed.current));
    for (const returned of parsed.entries) assert.ok(Object.isFrozen(returned) && Object.isFrozen(returned.asset) && Object.isFrozen(returned.asset.synthesisModel));
    assert.equal(JSON.stringify(declared), original);
  }
});

test('current binds the full asset ID, revision and digest instead of position or any partial match', () => {
  const original = selectedCollection(); valid(original);
  assert.equal(original.current.state, 'HOST_DECLARED_SELECTED');
  if (original.current.state !== 'HOST_DECLARED_SELECTED') return;
  const pointer = original.current.asset;
  for (const wrong of [{ ...pointer, assetId: 'voice.absent' }, { ...pointer, revision: 1 },
    { ...pointer, digest: original.entries[0]!.asset.digest }]) {
    rejected({ ...original, current: { ...original.current, asset: wrong } }, 'CURRENT_ASSET_MISMATCH');
  }
  const { current: _removed, ...withoutCurrent } = original;
  rejected(withoutCurrent, 'INVALID_DECLARATION');
  rejected({ ...original, current: { state: 'HOST_DECLARED_SELECTED', choiceReceiptSha256: hash('receipt'), asset: 1 } }, 'INVALID_DECLARATION');
});

test('duplicate asset ID and revision cannot hide behind a different role or a valid new digest', () => {
  const first = entries()[0]!, altered = changedAsset(first.asset, { synthesisModel: model('another-synthesis') });
  const second: VoiceCollectionEntry = { role: 'REFERENCE', asset: altered };
  valid(collection([first], selected(first.asset))); valid(collection([second], selected(second.asset)));
  assert.notEqual(first.asset.digest, altered.digest);
  rejected(collection([first, second], selected(first.asset)), 'DUPLICATE_ASSET_REVISION');
  rejected(collection([first, { ...first, role: 'ALTERNATE' }]), 'DUPLICATE_ASSET_REVISION');
});

test('the collection boundary accepts the complete 16-entry catalogue and refuses a seventeenth entry', () => {
  assert.equal(VOICE_COLLECTION_LIMITS.entries, 16);
  const items: VoiceCollectionEntry[] = Array.from({ length: 17 }, (_, i) => ({ role: 'CANDIDATE', asset: asset(`voice.item${i}`) }));
  assert.equal(valid(collection(items.slice(0, 16))).parsed.entries.length, 16);
  rejected(collection(items), 'COLLECTION_LIMIT');
});

test('UNSELECTED and DECLINED retain empty or populated catalogues through a preserving migration', () => {
  const states: VoiceCollectionCurrent[] = [{ state: 'UNSELECTED' }, { state: 'DECLINED', choiceReceiptSha256: hash('declined metadata') }];
  for (const current of states) for (const items of [[], entries()] as readonly VoiceCollectionEntry[][]) {
    const from = collection(items, current), { result, parsed } = valid(from);
    assert.equal(result.code, current.state); assert.equal(result.assetDigest, null); assert.deepEqual(parsed.current, current);
    const to = { ...from, generation: 8, entries: [...from.entries].reverse() };
    const kept = migrated(from, to);
    assert.equal(kept.code, current.state === 'UNSELECTED' ? 'UNSELECTED_PRESERVED' : 'DECLINED_PRESERVED');
    assert.equal(kept.assetDigest, null);
  }
  rejected(collection(entries(), { state: 'DECLARED_DECLINED', choiceReceiptSha256: hash('legacy spelling') } as unknown as VoiceCollectionCurrent), 'INVALID_DECLARATION');
});

test('UNSELECTED and DECLINED cannot bypass asset, role, state or receipt preservation', () => {
  const states: VoiceCollectionCurrent[] = [{ state: 'UNSELECTED' }, { state: 'DECLINED', choiceReceiptSha256: hash('initial decline') }];
  for (const current of states) {
    const from = collection(entries(), current), first = from.entries[0]!;
    const changed = changedAsset(first.asset, { synthesisModel: model('changed-unselected-model') });
    rejectedMigration(from, { ...from, generation: 8,
      entries: from.entries.map((entry, i) => i === 0 ? { ...entry, asset: changed } : entry) },
    'ASSET_BINDING_CHANGED_REVALIDATION_REQUIRED', 'REQUIRED');
    rejectedMigration(from, { ...from, generation: 8,
      entries: from.entries.map((entry, i) => i === 0 ? { ...entry, role: 'REFERENCE' } : entry) }, 'COLLECTION_ROLE_NOT_PRESERVED');
    rejectedMigration(from, { ...from, generation: 8, current: selected(from.entries[1]!.asset) }, 'CHOICE_NOT_PRESERVED');
    const other: VoiceCollectionCurrent = current.state === 'UNSELECTED'
      ? { state: 'DECLINED', choiceReceiptSha256: hash('new decline') } : { state: 'UNSELECTED' };
    rejectedMigration(from, { ...from, generation: 8, current: other }, 'CHOICE_NOT_PRESERVED');
    if (current.state === 'DECLINED') rejectedMigration(from, { ...from, generation: 8,
      current: { ...current, choiceReceiptSha256: hash('changed decline receipt') } }, 'CHOICE_NOT_PRESERVED');
    const empty = collection([], current);
    rejectedMigration(empty, { ...empty, generation: 8, entries: from.entries }, 'ASSET_BINDING_CHANGED_REVALIDATION_REQUIRED', 'REQUIRED');
  }
});

test('a selected catalogue migration ignores ordering while preserving all entries, roles, receipt and current', () => {
  const from = selectedCollection(), before = JSON.stringify(from);
  const to = { ...from, generation: 9, entries: [from.entries[2]!, from.entries[0]!, from.entries[1]!] }, toBefore = JSON.stringify(to);
  const result = migrated(from, to);
  assert.equal(result.code, 'SELECTED_ASSET_PRESERVED'); assert.equal(result.assetDigest, from.entries[1]!.asset.digest);
  assert.equal(JSON.stringify(from), before); assert.equal(JSON.stringify(to), toBefore);
});

test('changing a non-current role, current pointer, selection state or receipt is not a preservation migration', () => {
  const from = selectedCollection(); assert.equal(from.current.state, 'HOST_DECLARED_SELECTED');
  if (from.current.state !== 'HOST_DECLARED_SELECTED') return;
  rejectedMigration(from, { ...from, generation: 8,
    entries: from.entries.map((entry, i) => i === 0 ? { ...entry, role: 'ALTERNATE' } : entry) }, 'COLLECTION_ROLE_NOT_PRESERVED');
  const replacements: VoiceCollectionCurrent[] = [selected(from.entries[0]!.asset), { state: 'UNSELECTED' },
    { state: 'DECLINED', choiceReceiptSha256: hash('new decline') }, { ...from.current, choiceReceiptSha256: hash('replacement receipt') }];
  for (const current of replacements) rejectedMigration(from, { ...from, generation: 8, current }, 'CHOICE_NOT_PRESERVED');
});

test('every non-current asset participates in migration preservation, including additions and removals', () => {
  const from = selectedCollection(), first = from.entries[0]!, additions: VoiceCollectionEntry = { role: 'REFERENCE', asset: asset('voice.new') };
  const changes: Partial<AssetBody>[] = [{ design: { ...first.asset.design, text: 'A distinct synthetic design declaration' } },
    { referenceAudioSha256: hash('a different synthetic audio metadata marker') }, { revision: 3 }, { assetId: 'voice.renamed' }];
  const catalogues = [from.entries.slice(1), [...from.entries, additions], ...changes.map(patch =>
    from.entries.map((entry, i) => i === 0 ? { ...entry, asset: changedAsset(entry.asset, patch) } : entry))];
  for (const items of catalogues) rejectedMigration(from, { ...from, generation: 8, entries: items },
    'ASSET_BINDING_CHANGED_REVALIDATION_REQUIRED', 'REQUIRED');
});

test('equal audio hashes with a different model revision or manifest never establish the same execution binding', () => {
  const from = selectedCollection(), first = from.entries[0]!;
  const changes: Partial<AssetBody>[] = [
    { synthesisModel: { ...first.asset.synthesisModel, revision: hash('new synthesis revision') } },
    { synthesisModel: { ...first.asset.synthesisModel, manifestSha256: hash('new synthesis manifest') } },
    { design: { ...first.asset.design, model: { ...first.asset.design.model, revision: hash('new design revision') } } },
  ];
  for (const patch of changes) {
    const next = changedAsset(first.asset, patch);
    assert.equal(next.referenceAudioSha256, first.asset.referenceAudioSha256); assert.notEqual(next.digest, first.asset.digest);
    const to = { ...from, generation: 8, entries: from.entries.map((entry, i) => i === 0 ? { ...entry, asset: next } : entry) };
    rejectedMigration(from, to, 'ASSET_BINDING_CHANGED_REVALIDATION_REQUIRED', 'REQUIRED');
  }
});

test('collection identity and generation cannot be repaired by preserving the selected asset', () => {
  const from = selectedCollection();
  for (const field of ['tenantId', 'subjectId', 'personaId'] as const)
    rejectedMigration(from, { ...from, generation: 8, identity: { ...from.identity, [field]: `synthetic.other.${field}` } }, 'IDENTITY_MISMATCH');
  for (const generation of [6, 7]) rejectedMigration(from, { ...from, generation }, 'GENERATION_NOT_ADVANCED');
});

test('an invalid non-current entry is rejected even when no voice is selected or selection is declined', () => {
  const from = selectedCollection(), corrupt = from.entries.map((entry, i) => i === 0
    ? { ...entry, asset: { ...entry.asset, digest: hash('intentionally wrong declaration digest') } } : entry);
  const states: VoiceCollectionCurrent[] = [from.current, { state: 'UNSELECTED' }, { state: 'DECLINED', choiceReceiptSha256: hash('decline') }];
  for (const current of states) rejected(collection(corrupt, current), 'ASSET_DIGEST_MISMATCH');
});

test('new collection, entry and current fields cannot store or inherit a claimed verified state', () => {
  const from = selectedCollection();
  const claimed = [{ ...from, verified: true }, { ...from, current: { ...from.current, verified: true } },
    { ...from, entries: from.entries.map((entry, i) => i === 0 ? { ...entry, verified: true } : entry) }];
  for (const value of claimed) {
    rejected(value, 'INVALID_DECLARATION');
    const result = inspectVoiceAssetCollectionMigration({ from, to: { ...value, generation: 8 } });
    assert.equal(result.status, 'REJECTED'); assert.equal(result.revalidation, 'NOT_EVALUATED');
    assert.equal(result.assetDigest, null); unverified(result);
  }
});

test('two individually valid maximum catalogues retain their per-endpoint bound during migration', () => {
  const items: VoiceCollectionEntry[] = Array.from({ length: 16 }, (_, i) => {
    const original = asset(`voice.escaped${i}`);
    return { role: 'REFERENCE', asset: changedAsset(original, {
      design: { ...original.design, text: '\u0001'.repeat(2048) },
    }) };
  });
  const from = collection(items, selected(items[15]!.asset));
  const to = { ...from, generation: 8, entries: [...items].reverse() };
  const bytes = (value: unknown) => Buffer.byteLength(JSON.stringify(value), 'utf8');
  assert.ok(bytes(from) < 262_144 && bytes(to) < 262_144);
  assert.ok(bytes({ from, to }) > 262_144, 'the pair must exceed a single endpoint copy budget');
  valid(from); valid(to);
  const result = migrated(from, to);
  assert.equal(result.code, 'SELECTED_ASSET_PRESERVED'); assert.equal(result.assetDigest, items[15]!.asset.digest);
});
