import assert from 'node:assert/strict';
import { test } from 'node:test';
import { createHash } from 'node:crypto';
import { inspectVoiceAssetBinding, inspectVoiceAssetMigration, voiceAssetDigest, VOICE_ASSET_LIMITS } from '../src/voice-asset-contract.ts';
import type { SyntheticVoiceAsset, HostVoiceBinding, HostVoiceChoice } from '../src/voice-asset-contract.ts';

const hash = (text: string) => createHash('sha256').update(text).digest('hex');
function asset(): SyntheticVoiceAsset {
  const body: Omit<SyntheticVoiceAsset, 'digest'> = {
    version: 'SyntheticVoiceAsset/0.1', assetId: 'synthetic-voice', revision: 0,
    provenance: 'TEXT_DESIGNED_SYNTHETIC',
    design: { text: 'A fictional neutral synthetic voice; no person or character reference.',
      model: { modelId: 'synthetic/design', revision: 'a'.repeat(40), manifestSha256: hash('design manifest') } },
    referenceAudioSha256: hash('synthetic audio declaration, not an audio file'),
    synthesisModel: { modelId: 'synthetic/synthesis', revision: 'b'.repeat(40), manifestSha256: hash('synthesis manifest') },
  };
  return { ...body, digest: voiceAssetDigest(body) };
}
function binding(choice: HostVoiceChoice = { state: 'UNSELECTED' }, generation = 0): HostVoiceBinding {
  return { version: 'HostVoiceBinding/0.1', identity: { tenantId: 'synthetic-tenant', subjectId: 'synthetic-subject', personaId: 'synthetic-persona' }, generation, choice };
}
const selected = (): HostVoiceChoice => ({ state: 'HOST_DECLARED_SELECTED', choiceReceiptSha256: hash('choice declaration'), asset: asset() });
function red(value: unknown, expected = 'INVALID_DECLARATION') {
  const result = inspectVoiceAssetBinding(value);
  assert.equal(result.status, 'REJECTED'); assert.equal(result.code, expected);
  assert.equal(result.binding, null); assert.equal(result.assetDigest, null);
}

test('unselected and declined stay explicit; no defaults create a selected asset', () => {
  for (const choice of [{ state: 'UNSELECTED' }, { state: 'DECLARED_DECLINED', choiceReceiptSha256: hash('declined') }] as const) {
    const result = inspectVoiceAssetBinding(binding(choice));
    assert.equal(result.status, 'DECLARATION_VALID_ONLY'); assert.equal(result.assetDigest, null);
    assert.deepEqual(result.binding?.choice, choice);
    assert.equal(result.authorization, 'NOT_AUTHORIZED'); assert.equal(result.authentication, 'NOT_AUTHENTICATED');
    assert.equal(result.audio, 'NOT_VERIFIED'); assert.equal(result.models, 'NOT_VERIFIED');
    assert.equal(result.activation, 'NOT_PERFORMED');
  }
  red({ ...binding(), choice: { state: 'UNSELECTED', asset: asset() } });
  red({ ...binding(), choice: { state: 'HOST_DECLARED_SELECTED' } });
  red({ ...binding(), choice: { state: 'DECLARED_DECLINED' } });
});

test('selected declarations bind design, immutable model manifests and audio hash without attesting them', () => {
  const input = binding(selected()), result = inspectVoiceAssetBinding(input);
  assert.equal(result.status, 'DECLARATION_VALID_ONLY'); assert.equal(result.code, 'HOST_SELECTION_DECLARED');
  assert.equal(result.authentication, 'NOT_AUTHENTICATED'); assert.equal(result.audio, 'NOT_VERIFIED');
  assert.equal(result.models, 'NOT_VERIFIED'); assert.equal(result.activation, 'NOT_PERFORMED');
  assert.deepEqual(result.binding, input);
  assert.notEqual(result.binding, input); assert(Object.isFrozen(result.binding));
  if (input.choice.state !== 'HOST_DECLARED_SELECTED' || result.binding?.choice.state !== 'HOST_DECLARED_SELECTED') assert.fail();
  assert(Object.isFrozen(result.binding.choice.asset.design.model));
  assert.equal(result.assetDigest, input.choice.asset.digest);
  const bad = { ...input, choice: { ...input.choice, asset: { ...input.choice.asset,
    design: { ...input.choice.asset.design, text: 'Changed design under the original digest' } } } };
  red(bad, 'ASSET_DIGEST_MISMATCH');
  assert.equal(result.binding.choice.asset.design.text, input.choice.asset.design.text);
});

test('migration compares exact identity and increasing generation while preserving all choice metadata', () => {
  const from = binding(selected(), 7), to = { ...structuredClone(from), generation: 8 };
  const result = inspectVoiceAssetMigration({ from, to });
  assert.equal(result.status, 'DECLARATIONS_MATCH_ONLY'); assert.equal(result.code, 'SELECTED_ASSET_PRESERVED');
  assert.equal(result.authentication, 'NOT_AUTHENTICATED'); assert.equal(result.authorization, 'NOT_AUTHORIZED');
  assert.equal(result.activation, 'NOT_PERFORMED');
  for (const field of ['tenantId', 'subjectId', 'personaId'] as const) {
    assert.equal(inspectVoiceAssetMigration({ from, to: { ...to, identity: { ...to.identity, [field]: 'other' } } }).code, 'IDENTITY_MISMATCH');
  }
  for (const generation of [0, 7]) assert.equal(inspectVoiceAssetMigration({ from, to: { ...to, generation } }).code, 'GENERATION_NOT_ADVANCED');
  assert.equal(inspectVoiceAssetMigration({ from, to: binding({ state: 'UNSELECTED' }, 8) }).code, 'CHOICE_NOT_PRESERVED');
  for (const choice of [{ state: 'UNSELECTED' }, { state: 'DECLARED_DECLINED', choiceReceiptSha256: hash('declined') }] as const) {
    const result = inspectVoiceAssetMigration({ from: binding(choice, 0), to: binding(choice, 1) });
    assert.equal(result.status, 'DECLARATIONS_MATCH_ONLY'); assert.equal(result.assetDigest, null);
    assert.equal(result.code, choice.state === 'UNSELECTED' ? 'UNSELECTED_PRESERVED' : 'DECLINED_PRESERVED');
  }
});

test('a newly valid digest cannot hide silent voice or derivation replacement during migration', () => {
  const from = binding(selected(), 1);
  const variants: ((value: ReturnType<typeof mutableAsset>) => void)[] = [
    a => { a.assetId = 'another-voice'; }, a => { a.revision++; },
    a => { a.referenceAudioSha256 = hash('other reference'); }, a => { a.design.text = 'another design'; },
    a => { a.design.model.revision = 'c'.repeat(40); }, a => { a.design.model.manifestSha256 = hash('other generator'); },
    a => { a.synthesisModel.revision = 'd'.repeat(40); }, a => { a.synthesisModel.manifestSha256 = hash('other synthesis'); },
  ];
  for (const change of variants) {
    const next = mutableAsset(); change(next);
    const { digest: _old, ...body } = next; next.digest = voiceAssetDigest(body);
    const to = binding({ state: 'HOST_DECLARED_SELECTED', choiceReceiptSha256: hash('choice declaration'), asset: next }, 2);
    assert.equal(inspectVoiceAssetBinding(to).status, 'DECLARATION_VALID_ONLY');
    assert.equal(inspectVoiceAssetMigration({ from, to }).code, 'CHOICE_NOT_PRESERVED');
  }
  const choice = selected();
  if (choice.state !== 'HOST_DECLARED_SELECTED') assert.fail();
  assert.equal(inspectVoiceAssetMigration({ from, to: binding({ ...choice, choiceReceiptSha256: hash('different choice') }, 2) }).code, 'CHOICE_NOT_PRESERVED');
});

// Mutable synthetic declarations for adversarial input construction, never production references.
function mutableAsset() {
  const a = asset();
  return { ...a, design: { ...a.design, model: { ...a.design.model } }, synthesisModel: { ...a.synthesisModel } };
}

test('closed bounded data rejects live objects without invoking getters, proxy traps or toJSON', () => {
  let calls = 0;
  const getter = { ...binding() };
  Object.defineProperty(getter, 'choice', { enumerable: true, get() { calls++; throw new Error('must not run'); } });
  red(getter);
  const proxy = new Proxy(binding(), { get() { calls++; throw new Error('must not run'); }, ownKeys() { calls++; throw new Error('must not run'); } });
  red(proxy);
  const nested = mutableAsset();
  Object.defineProperty(nested.design, 'text', { enumerable: true, get() { calls++; throw new Error('must not run'); } });
  red(binding({ state: 'HOST_DECLARED_SELECTED', choiceReceiptSha256: hash('choice'), asset: nested }));
  red({ ...binding(), toJSON() { calls++; return binding(); } });
  assert.equal(inspectVoiceAssetMigration({ from: binding(), to: proxy }).status, 'REJECTED');
  assert.throws(() => voiceAssetDigest(proxy as never)); assert.equal(calls, 0);
  red({ ...binding(), audioBytes: new Uint8Array([1, 2, 3]) });
  red({ ...binding(), generation: -0 }); red({ ...binding(), generation: Number.MAX_SAFE_INTEGER + 1 });
  const cyclic: Record<string, unknown> = { ...binding() }; cyclic.extra = cyclic; red(cyclic);
  for (const invalid of ['main', 'a'.repeat(12)]) {
    const a = mutableAsset(); a.design.model.revision = invalid;
    red(binding({ state: 'HOST_DECLARED_SELECTED', choiceReceiptSha256: hash('choice'), asset: a }));
  }
  const tooLong = mutableAsset(); tooLong.design.text = '音'.repeat(Math.floor(VOICE_ASSET_LIMITS.designBytes / 3) + 1);
  red(binding({ state: 'HOST_DECLARED_SELECTED', choiceReceiptSha256: hash('choice'), asset: tooLong }));
  const invalidOrigin = { ...mutableAsset(), provenance: 'REAL_PERSON_CLONE' };
  red(binding({ state: 'HOST_DECLARED_SELECTED', choiceReceiptSha256: hash('choice'), asset: invalidOrigin as never }));
});
