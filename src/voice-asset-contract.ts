import { copyJson, shape, text, id, digest, integer, canonical, hash } from './wf1-json.ts';
import type { ScopeIdentity } from './contracts.ts';

/** Metadata only. No media/model I/O, identity authentication, selection or speech effects. */
export const VOICE_ASSET_LIMITS = Object.freeze({ designBytes: 2048, modelIdBytes: 192 });
export type VoiceModelBinding = Readonly<{
  modelId: string; revision: string; manifestSha256: string;
}>;
export type SyntheticVoiceAsset = Readonly<{
  version: 'SyntheticVoiceAsset/0.1'; assetId: string; revision: number;
  provenance: 'TEXT_DESIGNED_SYNTHETIC';
  design: Readonly<{ text: string; model: VoiceModelBinding }>;
  referenceAudioSha256: string; synthesisModel: VoiceModelBinding; digest: string;
}>;
/** A host claim about a choice is not an authenticated user or subject choice. */
export type HostVoiceChoice =
  | Readonly<{ state: 'UNSELECTED' }>
  | Readonly<{ state: 'DECLARED_DECLINED'; choiceReceiptSha256: string }>
  | Readonly<{ state: 'HOST_DECLARED_SELECTED'; choiceReceiptSha256: string; asset: SyntheticVoiceAsset }>;
export type HostVoiceBinding = Readonly<{
  version: 'HostVoiceBinding/0.1';
  identity: Readonly<Pick<ScopeIdentity, 'tenantId' | 'subjectId' | 'personaId'>>;
  generation: number; choice: HostVoiceChoice;
}>;
type VoiceAssetCode = 'INVALID_DECLARATION' | 'ASSET_DIGEST_MISMATCH' |
  'UNSELECTED' | 'DECLINED' | 'HOST_SELECTION_DECLARED' | 'IDENTITY_MISMATCH' |
  'GENERATION_NOT_ADVANCED' | 'CHOICE_NOT_PRESERVED' |
  'UNSELECTED_PRESERVED' | 'DECLINED_PRESERVED' | 'SELECTED_ASSET_PRESERVED';
const assurance = Object.freeze({
  authentication: 'NOT_AUTHENTICATED', authorization: 'NOT_AUTHORIZED',
  audio: 'NOT_VERIFIED', models: 'NOT_VERIFIED', activation: 'NOT_PERFORMED',
} as const);
export type VoiceAssetInspection = Readonly<typeof assurance & {
  status: 'DECLARATION_VALID_ONLY' | 'REJECTED'; code: VoiceAssetCode;
  binding: HostVoiceBinding | null; assetDigest: string | null;
}>;
export type VoiceAssetMigrationInspection = Readonly<typeof assurance & {
  status: 'DECLARATIONS_MATCH_ONLY' | 'REJECTED'; code: VoiceAssetCode;
  assetDigest: string | null;
}>;
export class VoiceAssetError extends Error {
  readonly code: VoiceAssetCode;
  constructor(code: VoiceAssetCode) { super(code); this.name = 'VoiceAssetError'; this.code = code; }
}
function fail(code: VoiceAssetCode): never { throw new VoiceAssetError(code); }
function code(error: unknown): VoiceAssetCode {
  return error instanceof VoiceAssetError ? error.code : 'INVALID_DECLARATION';
}
function model(value: unknown): VoiceModelBinding {
  const m = shape(value, ['modelId', 'revision', 'manifestSha256']);
  const revision = text(m.revision, 64);
  // Immutable full revision, never a mutable branch name or abbreviated commit.
  if (!/^(?:[a-f0-9]{40}|[a-f0-9]{64})$/u.test(revision)) fail('INVALID_DECLARATION');
  return Object.freeze({ modelId: text(m.modelId, VOICE_ASSET_LIMITS.modelIdBytes), revision,
    manifestSha256: digest(m.manifestSha256) });
}
const assetKeys = ['version', 'assetId', 'revision', 'provenance', 'design', 'referenceAudioSha256', 'synthesisModel'] as const;
function assetBody(value: unknown, withDigest: boolean): Omit<SyntheticVoiceAsset, 'digest'> {
  const a = shape(value, withDigest ? [...assetKeys, 'digest'] : assetKeys);
  if (a.version !== 'SyntheticVoiceAsset/0.1' || a.provenance !== 'TEXT_DESIGNED_SYNTHETIC') fail('INVALID_DECLARATION');
  const d = shape(a.design, ['text', 'model']);
  return Object.freeze({ version: 'SyntheticVoiceAsset/0.1', assetId: id(a.assetId), revision: integer(a.revision),
    provenance: 'TEXT_DESIGNED_SYNTHETIC',
    design: Object.freeze({ text: text(d.text, VOICE_ASSET_LIMITS.designBytes), model: model(d.model) }),
    referenceAudioSha256: digest(a.referenceAudioSha256), synthesisModel: model(a.synthesisModel) });
}
const bodyDigest = (body: Omit<SyntheticVoiceAsset, 'digest'>): string =>
  hash(canonical(['synthetic-voice-asset-declaration', 1, body]));
/** Commits to declarations, not to verified audio/model bytes or genuine synthetic provenance. */
export function voiceAssetDigest(value: Omit<SyntheticVoiceAsset, 'digest'>): string {
  try { return bodyDigest(assetBody(copyJson(value), false)); }
  catch (error) { throw new VoiceAssetError(code(error)); }
}
function asset(value: unknown): SyntheticVoiceAsset {
  const body = assetBody(value, true);
  const declared = digest((value as Record<string, unknown>).digest);
  if (declared !== bodyDigest(body)) fail('ASSET_DIGEST_MISMATCH');
  return Object.freeze({ ...body, digest: declared });
}
function choice(value: unknown): HostVoiceChoice {
  // The outer entry point already made a bounded, data-only copy before this discriminant read.
  if (!value || typeof value !== 'object' || Array.isArray(value)) fail('INVALID_DECLARATION');
  const state = (value as Record<string, unknown>).state;
  if (state === 'UNSELECTED') { shape(value, ['state']); return Object.freeze({ state }); }
  if (state === 'DECLARED_DECLINED') {
    const c = shape(value, ['state', 'choiceReceiptSha256']);
    return Object.freeze({ state, choiceReceiptSha256: digest(c.choiceReceiptSha256) });
  }
  if (state === 'HOST_DECLARED_SELECTED') {
    const c = shape(value, ['state', 'choiceReceiptSha256', 'asset']);
    return Object.freeze({ state, choiceReceiptSha256: digest(c.choiceReceiptSha256), asset: asset(c.asset) });
  }
  return fail('INVALID_DECLARATION');
}
function binding(value: unknown): HostVoiceBinding {
  const b = shape(value, ['version', 'identity', 'generation', 'choice']);
  if (b.version !== 'HostVoiceBinding/0.1') fail('INVALID_DECLARATION');
  const i = shape(b.identity, ['tenantId', 'subjectId', 'personaId']);
  return Object.freeze({ version: 'HostVoiceBinding/0.1',
    identity: Object.freeze({ tenantId: id(i.tenantId), subjectId: id(i.subjectId), personaId: id(i.personaId) }),
    generation: integer(b.generation), choice: choice(b.choice) });
}
const selectedDigest = (b: HostVoiceBinding): string | null =>
  b.choice.state === 'HOST_DECLARED_SELECTED' ? b.choice.asset.digest : null;

/** Future host integration must separately authenticate choices, verify bytes and current permission. */
export function inspectVoiceAssetBinding(value: unknown): VoiceAssetInspection {
  try {
    const b = binding(copyJson(value));
    const resultCode = b.choice.state === 'UNSELECTED' ? 'UNSELECTED' :
      b.choice.state === 'DECLARED_DECLINED' ? 'DECLINED' : 'HOST_SELECTION_DECLARED';
    return Object.freeze({ ...assurance, status: 'DECLARATION_VALID_ONLY', code: resultCode,
      binding: b, assetDigest: selectedDigest(b) });
  } catch (error) {
    return Object.freeze({ ...assurance, status: 'REJECTED', code: code(error), binding: null, assetDigest: null });
  }
}

/** Comparison only: a higher declared generation does not authenticate a new runtime or grant. */
export function inspectVoiceAssetMigration(value: unknown): VoiceAssetMigrationInspection {
  try {
    const request = shape(copyJson(value), ['from', 'to']);
    const from = binding(request.from), to = binding(request.to);
    if (canonical(from.identity) !== canonical(to.identity)) fail('IDENTITY_MISMATCH');
    if (to.generation <= from.generation) fail('GENERATION_NOT_ADVANCED');
    // Includes receipt, exact model versions, design text, audio hash, asset ID/revision and its digest.
    if (canonical(from.choice) !== canonical(to.choice)) fail('CHOICE_NOT_PRESERVED');
    const resultCode = from.choice.state === 'UNSELECTED' ? 'UNSELECTED_PRESERVED' :
      from.choice.state === 'DECLARED_DECLINED' ? 'DECLINED_PRESERVED' : 'SELECTED_ASSET_PRESERVED';
    return Object.freeze({ ...assurance, status: 'DECLARATIONS_MATCH_ONLY', code: resultCode,
      assetDigest: selectedDigest(to) });
  } catch (error) {
    return Object.freeze({ ...assurance, status: 'REJECTED', code: code(error), assetDigest: null });
  }
}

export const VOICE_COLLECTION_LIMITS = Object.freeze({ entries: 16 });
export type VoiceCollectionEntry = Readonly<{
  role: 'CANDIDATE' | 'ALTERNATE' | 'REFERENCE'; asset: SyntheticVoiceAsset;
}>;
export type VoiceCollectionCurrent =
  | Readonly<{ state: 'UNSELECTED' }>
  | Readonly<{ state: 'DECLINED'; choiceReceiptSha256: string }>
  | Readonly<{ state: 'HOST_DECLARED_SELECTED'; choiceReceiptSha256: string;
      asset: Readonly<Pick<SyntheticVoiceAsset, 'assetId' | 'revision' | 'digest'>> }>;
export type HostVoiceCollection = Readonly<{
  version: 'HostVoiceCollection/0.1'; identity: HostVoiceBinding['identity']; generation: number;
  entries: readonly VoiceCollectionEntry[]; current: VoiceCollectionCurrent;
}>;
type VoiceCollectionCode = VoiceAssetCode | 'COLLECTION_LIMIT' | 'DUPLICATE_ASSET_REVISION' |
  'CURRENT_ASSET_MISMATCH' | 'COLLECTION_ROLE_NOT_PRESERVED' | 'ASSET_BINDING_CHANGED_REVALIDATION_REQUIRED';
export type VoiceCollectionInspection = Readonly<typeof assurance & {
  status: 'DECLARATION_VALID_ONLY' | 'REJECTED'; code: VoiceCollectionCode;
  collection: HostVoiceCollection | null; assetDigest: string | null;
}>;
export type VoiceCollectionMigrationInspection = Readonly<typeof assurance & {
  status: 'DECLARATIONS_MATCH_ONLY' | 'REJECTED'; code: VoiceCollectionCode;
  assetDigest: string | null; revalidation: 'NOT_EVALUATED' | 'REQUIRED';
}>;
class VoiceCollectionError extends Error {
  readonly code: VoiceCollectionCode;
  constructor(code: VoiceCollectionCode) { super(code); this.name = 'VoiceCollectionError'; this.code = code; }
}
function collectionFail(code: VoiceCollectionCode): never { throw new VoiceCollectionError(code); }
function collectionCode(error: unknown): VoiceCollectionCode {
  return error instanceof VoiceCollectionError ? error.code : code(error);
}
const assetRevisionKey = (value: Pick<SyntheticVoiceAsset, 'assetId' | 'revision'>): string =>
  canonical([value.assetId, value.revision]);

function collectionCurrent(value: unknown, entries: readonly VoiceCollectionEntry[]): VoiceCollectionCurrent {
  if (!value || typeof value !== 'object' || Array.isArray(value)) collectionFail('INVALID_DECLARATION');
  const state = (value as Record<string, unknown>).state;
  if (state === 'UNSELECTED') { shape(value, ['state']); return Object.freeze({ state }); }
  if (state === 'DECLINED') {
    const current = shape(value, ['state', 'choiceReceiptSha256']);
    return Object.freeze({ state, choiceReceiptSha256: digest(current.choiceReceiptSha256) });
  }
  if (state === 'HOST_DECLARED_SELECTED') {
    const current = shape(value, ['state', 'choiceReceiptSha256', 'asset']);
    const pointer = shape(current.asset, ['assetId', 'revision', 'digest']);
    const selected = Object.freeze({ assetId: id(pointer.assetId), revision: integer(pointer.revision), digest: digest(pointer.digest) });
    if (entries.filter(entry => assetRevisionKey(entry.asset) === assetRevisionKey(selected) && entry.asset.digest === selected.digest).length !== 1)
      collectionFail('CURRENT_ASSET_MISMATCH');
    return Object.freeze({ state, choiceReceiptSha256: digest(current.choiceReceiptSha256), asset: selected });
  }
  return collectionFail('INVALID_DECLARATION');
}

function collection(value: unknown): HostVoiceCollection {
  const declared = shape(value, ['version', 'identity', 'generation', 'entries', 'current']);
  if (declared.version !== 'HostVoiceCollection/0.1') collectionFail('INVALID_DECLARATION');
  const identity = shape(declared.identity, ['tenantId', 'subjectId', 'personaId']);
  if (!Array.isArray(declared.entries) || declared.entries.length > VOICE_COLLECTION_LIMITS.entries) collectionFail('COLLECTION_LIMIT');
  const keys = new Set<string>();
  const entries = Object.freeze(declared.entries.map((value: unknown): VoiceCollectionEntry => {
    const entry = shape(value, ['role', 'asset']);
    if (entry.role !== 'CANDIDATE' && entry.role !== 'ALTERNATE' && entry.role !== 'REFERENCE') collectionFail('INVALID_DECLARATION');
    const parsed = asset(entry.asset), key = assetRevisionKey(parsed);
    if (keys.has(key)) collectionFail('DUPLICATE_ASSET_REVISION');
    keys.add(key);
    return Object.freeze({ role: entry.role, asset: parsed });
  }));
  return Object.freeze({ version: 'HostVoiceCollection/0.1',
    identity: Object.freeze({ tenantId: id(identity.tenantId), subjectId: id(identity.subjectId), personaId: id(identity.personaId) }),
    generation: integer(declared.generation), entries, current: collectionCurrent(declared.current, entries) });
}
const currentAssetDigest = (value: HostVoiceCollection): string | null =>
  value.current.state === 'HOST_DECLARED_SELECTED' ? value.current.asset.digest : null;
function sortedCollectionEntries(value: HostVoiceCollection): readonly VoiceCollectionEntry[] {
  return [...value.entries].sort((left, right) => {
    const leftKey = assetRevisionKey(left.asset), rightKey = assetRevisionKey(right.asset);
    return leftKey < rightKey ? -1 : leftKey > rightKey ? 1 : 0;
  });
}

export function inspectVoiceAssetCollection(value: unknown): VoiceCollectionInspection {
  try {
    const parsed = collection(copyJson(value));
    const resultCode = parsed.current.state === 'UNSELECTED' ? 'UNSELECTED' :
      parsed.current.state === 'DECLINED' ? 'DECLINED' : 'HOST_SELECTION_DECLARED';
    return Object.freeze({ ...assurance, status: 'DECLARATION_VALID_ONLY', code: resultCode,
      collection: parsed, assetDigest: currentAssetDigest(parsed) });
  } catch (error) {
    return Object.freeze({ ...assurance, status: 'REJECTED', code: collectionCode(error), collection: null, assetDigest: null });
  }
}

export function inspectVoiceAssetCollectionMigration(value: unknown): VoiceCollectionMigrationInspection {
  try {
    const request = shape(value, ['from', 'to']);
    const from = collection(copyJson(request.from)), to = collection(copyJson(request.to));
    if (canonical(from.identity) !== canonical(to.identity)) collectionFail('IDENTITY_MISMATCH');
    if (to.generation <= from.generation) collectionFail('GENERATION_NOT_ADVANCED');
    const original = sortedCollectionEntries(from), next = sortedCollectionEntries(to);
    if (canonical(original.map(entry => entry.asset)) !== canonical(next.map(entry => entry.asset)))
      collectionFail('ASSET_BINDING_CHANGED_REVALIDATION_REQUIRED');
    if (canonical(original) !== canonical(next)) collectionFail('COLLECTION_ROLE_NOT_PRESERVED');
    if (canonical(from.current) !== canonical(to.current)) collectionFail('CHOICE_NOT_PRESERVED');
    const resultCode = from.current.state === 'UNSELECTED' ? 'UNSELECTED_PRESERVED' :
      from.current.state === 'DECLINED' ? 'DECLINED_PRESERVED' : 'SELECTED_ASSET_PRESERVED';
    return Object.freeze({ ...assurance, status: 'DECLARATIONS_MATCH_ONLY', code: resultCode,
      assetDigest: currentAssetDigest(to), revalidation: 'NOT_EVALUATED' });
  } catch (error) {
    const resultCode = collectionCode(error);
    return Object.freeze({ ...assurance, status: 'REJECTED', code: resultCode, assetDigest: null,
      revalidation: resultCode === 'ASSET_BINDING_CHANGED_REVALIDATION_REQUIRED' ? 'REQUIRED' : 'NOT_EVALUATED' });
  }
}
