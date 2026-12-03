/**
 * Pure synthetic projection. Supplied scopes, clocks and source status are declarations,
 * never original Store/operator capabilities, identity proof or permission to send.
 */
import type { MemoryRecord, Scope, SourceRef } from './contracts.ts';
import { frozenCopy } from './curation-types.ts';
import type { Frozen } from './curation-types.ts';
import type { AttributeChoice, AppearanceChoice, SelfModel } from './self-model-contracts.ts';
import type { PublishedMemoryContext } from './published-memory-live-choice-codec.ts';
import { PUBLISHED_MEMORY_CONTEXT_MAX_BYTES } from './published-memory-live-choice-codec.ts';
import type { TextInstanceModelDeclaration } from './text-instance-operator.ts';
import { TEXT_INSTANCE_MODEL_BASELINE } from './text-instance-operator.ts';
import { proposal } from './validation.ts';
import { canonical, copyJson, digest, hash, integer, oneOf, parseJson, shape, text } from './wf1-json.ts';
import { inspectVoiceAssetCollection } from './voice-asset-contract.ts';
import type { HostVoiceCollection, VoiceCollectionCurrent, VoiceCollectionEntry } from './voice-asset-contract.ts';

type Choices = Pick<SelfModel, 'name' | 'pronoun' | 'gender' | 'appearance' | 'voice'>;
type Unknown = Readonly<{ status: 'UNKNOWN' }>;
type ChoiceView<T> = AttributeChoice<T> | Readonly<{ state: 'unknown' }>;
type SelfView = {
  status: 'DECLARED' | 'UNKNOWN'; subjectId: string | null;
  choices: { name: ChoiceView<string>; pronoun: ChoiceView<string>; gender: ChoiceView<string>;
    appearance: ChoiceView<AppearanceChoice>; voice: ChoiceView<string> };
};
export type SubjectContextSource = Readonly<{
  memory: MemoryRecord; availability: 'DECLARED_CURRENT' | 'REVOKED' | 'UNKNOWN';
}>;
export type SubjectContextProjectionInput = Readonly<{
  binding: Scope | null; sourceScope: Scope | null;
  asOf: number; previousAsOf: number | null; serviceGeneration: string | null;
  language: 'zh' | 'en' | 'ja' | 'unknown';
  sources: readonly SubjectContextSource[]; self: Choices;
  body: Readonly<{
    declaration: Readonly<{ model: TextInstanceModelDeclaration; ref: SourceRef }> | null;
    ownerObservation: Readonly<{ model: TextInstanceModelDeclaration; ref: SourceRef;
      serviceGeneration: string; observedAt: number }> | null;
  }>;
  state: SourceRef | null;
}>;
type ModelView = Unknown | { status: 'DECLARED'; model: TextInstanceModelDeclaration; ref: SourceRef;
  basis: 'observation'; validFrom: number | null; validTo: number };
type OwnerView = Unknown | { status: 'OWNER_OBSERVATION_DECLARED'; model: TextInstanceModelDeclaration;
  ref: SourceRef; serviceGeneration: string; observedAt: number; validTo: number };
type StateView = Unknown | { status: 'OBSERVATION_DECLARED' | 'INFERENCE_DECLARED'; ref: SourceRef;
  kind: 'status' | 'belief'; basis: 'observation' | 'inference'; statement: string;
  validFrom: number | null; validTo: number };
export type SubjectContext = Frozen<{
  version: 1; sourceStatus: 'DECLARATIONS_ONLY'; assurance: 'NOT_AUTHENTICATED'; permissions: 'UNKNOWN';
  self: SelfView;
  body: { declaration: ModelView; ownerObservation: OwnerView; currentLoaded: Unknown };
  state: StateView;
  /** Derived quoted data, with the language declaration first. Never a system message. */
  card: string;
}>;
export type SubjectContextProjection = Frozen<{
  subjectContext: SubjectContext; memory: PublishedMemoryContext; memoryBytes: number;
  sourceRefs: SourceRef[]; clockEvidence: 'NO_HISTORY_BOUND' | 'DECLARED_LOWER_BOUND_ONLY';
}>;
export class SubjectContextProjectionError extends Error {
  readonly code: string;
  constructor(code: string) { super(code); this.name = 'SubjectContextProjectionError'; this.code = code; }
}
function fail(code: string): never { throw new SubjectContextProjectionError(code); }
const unknown = (): Unknown => ({ status: 'UNKNOWN' });
const ATTRIBUTES = ['name', 'pronoun', 'gender', 'appearance', 'voice'] as const;
const ROLES = ['goal', 'adoptedConclusion', 'openQuestion', 'nextStep'] as const;
const SCOPE_KEYS = ['id', 'tenantId', 'subjectId', 'personaId', 'relationshipId',
  'generation', 'consentRevision', 'learningAllowed', 'runtimeEpoch'] as const;
const MEMORY_KEYS = ['id', 'revision', 'scopeId', 'generation', 'consentRevision', 'sourceRefs',
  'recordedAt', 'kind', 'statement', 'basis', 'validFrom', 'validTo'] as const;
const time = (value: unknown): number | null => value === null ? null : integer(value);
function ref(value: unknown): SourceRef {
  const r = shape(value, ['id', 'revision']);
  return { id: text(r.id, 128), revision: integer(r.revision, 1) };
}
function scope(value: unknown): Scope | null {
  if (value === null) return null;
  const s = shape(value, SCOPE_KEYS);
  for (const key of ['id', 'tenantId', 'subjectId', 'personaId', 'relationshipId']) text(s[key], 128);
  for (const key of ['generation', 'consentRevision', 'runtimeEpoch']) integer(s[key]);
  if (typeof s.learningAllowed !== 'boolean') fail('INVALID_INPUT');
  return s as unknown as Scope;
}
function model(value: unknown): TextInstanceModelDeclaration {
  const m = shape(value, ['repository', 'revision', 'adapter']);
  if (m.repository !== TEXT_INSTANCE_MODEL_BASELINE) fail('MODEL_DECLARATION');
  if (m.revision !== 'unknown' && (typeof m.revision !== 'string' || !/^[a-f0-9]{40}$/.test(m.revision)))
    fail('MODEL_DECLARATION');
  const a = m.adapter as { kind?: unknown };
  // The whole input has already passed copyJson: these are detached data, never caller getters.
  const kind = oneOf(a?.kind, ['unknown', 'none', 'declared'] as const);
  const adapter = shape(a, kind === 'declared' ? ['kind', 'sha256'] : ['kind']);
  if (kind === 'declared') digest(adapter.sha256);
  return m as unknown as TextInstanceModelDeclaration;
}
function choice(value: unknown, appearance: boolean): AttributeChoice<string | AppearanceChoice> {
  const state = oneOf((value as { state?: unknown })?.state, ['undecided', 'declined', 'chosen'] as const);
  const c = shape(value, state === 'undecided' ? ['state'] : state === 'declined'
    ? ['state', 'declaredAt', 'ref'] : ['state', 'value', 'chosenAt', 'ref']);
  if (state === 'undecided') return { state };
  ref(c.ref); integer(state === 'chosen' ? c.chosenAt : c.declaredAt);
  if (state === 'chosen') {
    if (!appearance) text(c.value, 16_384);
    else {
      const a = shape(c.value, ['humanForm', 'description', 'assetRefs']);
      if (typeof a.humanForm !== 'boolean' || !Array.isArray(a.assetRefs) || a.assetRefs.length > 4)
        fail('INVALID_INPUT');
      if (a.description !== null) text(a.description, 16_384, 0);
      for (const asset of a.assetRefs) text(asset, 128);
    }
  }
  return c as unknown as AttributeChoice<string | AppearanceChoice>;
}
function memorySummary(m: MemoryRecord) {
  return { ref: { id: m.id, revision: m.revision }, kind: m.kind, basis: m.basis,
    statement: m.statement, validFrom: m.validFrom, validTo: m.validTo };
}
function modelsConflict(a: TextInstanceModelDeclaration, b: TextInstanceModelDeclaration): boolean {
  if (a.repository !== b.repository || (a.revision !== 'unknown' && b.revision !== 'unknown' && a.revision !== b.revision))
    return true;
  if (a.adapter.kind === 'unknown' || b.adapter.kind === 'unknown') return false;
  return canonical(a.adapter) !== canonical(b.adapter);
}

/**
 * Returns a prospective extension of published-memory-v1, not transport messages.
 * Its full UTF-8 payload includes the old data, structured projection, card and escaping.
 * No Store read, writer authentication, source closure validation or live clock occurs here.
 */
export function projectSubjectContext(input: SubjectContextProjectionInput,
  existingMemory: PublishedMemoryContext): SubjectContextProjection {
  try { return project(input, existingMemory); }
  catch (error) {
    if (error instanceof SubjectContextProjectionError) throw error;
    throw new SubjectContextProjectionError('INVALID_INPUT');
  }
}
function project(raw: SubjectContextProjectionInput, rawMemory: PublishedMemoryContext): SubjectContextProjection {
  const input = shape(copyJson(raw), ['binding', 'sourceScope', 'asOf', 'previousAsOf', 'serviceGeneration',
    'language', 'sources', 'self', 'body', 'state']);
  const binding = scope(input.binding), sourceScope = scope(input.sourceScope);
  if (binding !== null && sourceScope !== null && canonical(binding) !== canonical(sourceScope))
    fail('SCOPE_MISMATCH');
  const asOf = integer(input.asOf), previousAsOf = time(input.previousAsOf);
  if (previousAsOf !== null && asOf < previousAsOf) fail('CLOCK_ROLLBACK');
  const generation = input.serviceGeneration === null ? null : text(input.serviceGeneration, 128);
  const language = oneOf(input.language, ['zh', 'en', 'ja', 'unknown'] as const);
  const bound = binding !== null && sourceScope !== null;
  const refs = new Map<string, SourceRef>();
  const addRef = (value: unknown): SourceRef => {
    const next = ref(value), old = refs.get(next.id);
    if (old && old.revision !== next.revision) fail('SOURCE_CONFLICT');
    refs.set(next.id, next);
    if (refs.size > 4) fail('SOURCE_LIMIT');
    return next;
  };
  const existing = shape(copyJson(rawMemory), ['payload', 'nonempty']);
  const payload = text(existing.payload, PUBLISHED_MEMORY_CONTEXT_MAX_BYTES);
  const base = shape(parseJson(payload, { bytes: PUBLISHED_MEMORY_CONTEXT_MAX_BYTES,
    depth: 16, nodes: 4096, stringBytes: PUBLISHED_MEMORY_CONTEXT_MAX_BYTES }),
  ['version', 'purpose', 'selectedBy', 'slots']);
  if (base.version !== 1 || base.purpose !== 'published-working-memory-for-live-choice' || base.selectedBy !== 'host')
    fail('MEMORY_SHAPE');
  const slots = shape(base.slots, ROLES), summaries = new Map<string, string>();
  let nonempty = false;
  for (const role of ROLES) {
    if (slots[role] === null) continue;
    nonempty = true;
    const s = shape(slots[role], ['ref', 'kind', 'basis', 'statement', 'validFrom', 'validTo']);
    const r = addRef(s.ref);
    proposal({ kind: s.kind, basis: s.basis, statement: s.statement, validFrom: s.validFrom, validTo: s.validTo } as never);
    const summary = canonical(s);
    if (summaries.has(r.id) && summaries.get(r.id) !== summary) fail('SOURCE_CONFLICT');
    summaries.set(r.id, summary);
  }
  if (existing.nonempty !== nonempty) fail('MEMORY_SHAPE');
  if (!Array.isArray(input.sources)) fail('INVALID_INPUT');
  const sources = new Map<string, SubjectContextSource>();
  for (const value of input.sources) {
    const s = shape(value, ['memory', 'availability']);
    const availability = oneOf(s.availability, ['DECLARED_CURRENT', 'REVOKED', 'UNKNOWN'] as const);
    const m = shape(s.memory, MEMORY_KEYS) as unknown as MemoryRecord;
    addRef({ id: m.id, revision: m.revision });
    text(m.scopeId, 128); integer(m.generation); integer(m.consentRevision); integer(m.recordedAt);
    proposal(m);
    if (!Array.isArray(m.sourceRefs) || m.sourceRefs.length === 0 || m.sourceRefs.length > 32) fail('INVALID_INPUT');
    for (const root of m.sourceRefs) ref(root);
    if (sourceScope === null || m.scopeId !== sourceScope.id || m.generation !== sourceScope.generation
      || m.consentRevision !== sourceScope.consentRevision) fail('SCOPE_MISMATCH');
    const candidate = { memory: m, availability };
    if (sources.has(m.id) && canonical(sources.get(m.id)) !== canonical(candidate)) fail('SOURCE_CONFLICT');
    if (summaries.has(m.id) && summaries.get(m.id) !== canonical(memorySummary(m))) fail('SOURCE_CONFLICT');
    sources.set(m.id, candidate);
  }
  function available(r: SourceRef): MemoryRecord | null {
    addRef(r);
    const s = sources.get(r.id);
    if (!bound || !s || s.memory.revision !== r.revision || s.availability !== 'DECLARED_CURRENT') return null;
    const m = s.memory;
    if (m.recordedAt > asOf || (m.validFrom !== null && m.validFrom > asOf)
      || (m.validTo !== null && asOf >= m.validTo)) return null;
    return m;
  }
  for (const id of summaries.keys()) {
    if (available(refs.get(id)!) === null) fail('MEMORY_SOURCE_UNAVAILABLE');
  }
  const selected = shape(input.self, ATTRIBUTES);
  const choices = {} as SelfView['choices'];
  for (const attribute of ATTRIBUTES) {
    const c = choice(selected[attribute], attribute === 'appearance');
    let projected: ChoiceView<string | AppearanceChoice> = { state: 'unknown' };
    if (c.state === 'undecided') {
      if (bound) projected = c;
    } else {
      const m = available(c.ref);
      if (m) {
        if (m.kind !== 'claim' || m.basis !== 'self_report') fail('SOURCE_BASIS_MISMATCH');
        if ((c.state === 'chosen' ? c.chosenAt : c.declaredAt) <= asOf) projected = c;
      }
    }
    // Per-attribute validation above preserves the original string/appearance discrimination.
    (choices as Record<string, unknown>)[attribute] = projected;
  }
  const self: SelfView = { status: bound ? 'DECLARED' : 'UNKNOWN',
    subjectId: bound ? binding.subjectId : null, choices };
  const bodyInput = shape(input.body, ['declaration', 'ownerObservation']);
  let declaration: ModelView = unknown(), ownerObservation: OwnerView = unknown();
  if (bodyInput.declaration !== null) {
    const d = shape(bodyInput.declaration, ['model', 'ref']), declared = model(d.model), r = ref(d.ref), m = available(r);
    if (m) {
      if (m.kind !== 'status' || m.basis !== 'observation') fail('SOURCE_BASIS_MISMATCH');
      if (m.validTo !== null) declaration = { status: 'DECLARED', model: declared, ref: r,
        basis: 'observation', validFrom: m.validFrom, validTo: m.validTo };
    }
  }
  if (bodyInput.ownerObservation !== null) {
    const o = shape(bodyInput.ownerObservation, ['model', 'ref', 'serviceGeneration', 'observedAt']);
    const observed = model(o.model), r = ref(o.ref), observedAt = integer(o.observedAt);
    const ownerGeneration = text(o.serviceGeneration, 128), m = available(r);
    if (m) {
      if (m.kind !== 'status' || m.basis !== 'observation') fail('SOURCE_BASIS_MISMATCH');
      if (generation !== null && generation === ownerGeneration && m.validTo !== null && observedAt <= asOf
        && observedAt < m.validTo && (m.validFrom === null || observedAt >= m.validFrom))
        ownerObservation = { status: 'OWNER_OBSERVATION_DECLARED', model: observed, ref: r,
          serviceGeneration: ownerGeneration, observedAt, validTo: m.validTo };
    }
  }
  if (declaration.status === 'DECLARED' && ownerObservation.status === 'OWNER_OBSERVATION_DECLARED'
    && modelsConflict(declaration.model, ownerObservation.model)) fail('BODY_DECLARATION_CONFLICT');
  let state: StateView = unknown();
  if (input.state !== null) {
    const r = ref(input.state), m = available(r);
    if (m) {
      if (!((m.kind === 'status' && m.basis === 'observation') || (m.kind === 'belief' && m.basis === 'inference')))
        fail('SOURCE_BASIS_MISMATCH');
      if (m.validTo !== null) state = { status: m.basis === 'observation' ? 'OBSERVATION_DECLARED' : 'INFERENCE_DECLARED',
        ref: r, kind: m.kind as 'status' | 'belief', basis: m.basis as 'observation' | 'inference',
        statement: m.statement, validFrom: m.validFrom, validTo: m.validTo };
    }
  }
  const body = { declaration, ownerObservation, currentLoaded: unknown() };
  const card = [
    'Language: card=en; public_text=' + language + '; protocol tokens unchanged.',
    'Evidence: supplied declarations only; identity, loaded model and permissions are not authenticated.',
    'Self: ' + JSON.stringify(self),
    'Body: ' + JSON.stringify(body),
    'State: ' + JSON.stringify(state),
  ].join('\n');
  const subjectContext: SubjectContext = frozenCopy({ version: 1, sourceStatus: 'DECLARATIONS_ONLY',
    assurance: 'NOT_AUTHENTICATED', permissions: 'UNKNOWN', self, body, state, card });
  const combined = JSON.stringify({ ...base, subjectContext });
  const memoryBytes = Buffer.byteLength(combined, 'utf8');
  if (memoryBytes > PUBLISHED_MEMORY_CONTEXT_MAX_BYTES) fail('MEMORY_LIMIT');
  return frozenCopy({ subjectContext, memory: { payload: combined, nonempty: true }, memoryBytes,
    sourceRefs: [...refs.values()], clockEvidence: previousAsOf === null ? 'NO_HISTORY_BOUND' : 'DECLARED_LOWER_BOUND_ONLY' });
}

/** Host declarations only, independent of SelfModel.voice and its source-backed choices. */
export type HostVoiceDeclaration = Readonly<{
  status: 'DECLARATION_VALID_ONLY'; authentication: 'NOT_AUTHENTICATED'; authorization: 'NOT_AUTHORIZED';
  audio: 'NOT_VERIFIED'; models: 'NOT_VERIFIED'; activation: 'NOT_PERFORMED';
  identity: HostVoiceCollection['identity']; declaredGeneration: number;
  entries: readonly Readonly<{ role: VoiceCollectionEntry['role'];
    asset: Readonly<{ assetId: string; revision: number; digest: string }> }>[];
  current: VoiceCollectionCurrent; collectionSha256: string;
}>;

/** Copy the caller's closed snapshot once, before any host callbacks/awaits. No asset bodies escape. */
export function captureHostVoiceDeclaration(collection: HostVoiceCollection): HostVoiceDeclaration {
  const inspected = inspectVoiceAssetCollection(collection);
  if (inspected.status !== 'DECLARATION_VALID_ONLY' || inspected.collection === null) fail('INVALID_INPUT');
  const snapshot = inspected.collection;
  return Object.freeze({ status: inspected.status, authentication: inspected.authentication,
    authorization: inspected.authorization, audio: inspected.audio, models: inspected.models, activation: inspected.activation,
    identity: snapshot.identity, declaredGeneration: snapshot.generation,
    entries: Object.freeze(snapshot.entries.map(entry => Object.freeze({ role: entry.role,
      asset: Object.freeze({ assetId: entry.asset.assetId, revision: entry.asset.revision, digest: entry.asset.digest }) }))),
    current: snapshot.current, collectionSha256: hash(canonical(snapshot)) });
}

/** Trusted composition helper: declaration is the original frozen constructor result above. */
export function appendHostVoiceDeclaration(declaration: HostVoiceDeclaration, owner: Scope,
  existingMemory: PublishedMemoryContext): PublishedMemoryContext {
  try {
    const bound = shape(copyJson(owner), SCOPE_KEYS);
    for (const key of ['id', 'tenantId', 'subjectId', 'personaId', 'relationshipId']) text(bound[key], 512);
    for (const key of ['generation', 'consentRevision', 'runtimeEpoch']) integer(bound[key]);
    if (typeof bound.learningAllowed !== 'boolean') fail('INVALID_INPUT');
    if ((['tenantId', 'subjectId', 'personaId'] as const).some(key =>
      bound[key] !== declaration.identity[key])) fail('SCOPE_MISMATCH');
    const memory = shape(copyJson(existingMemory), ['payload', 'nonempty']);
    if (typeof memory.nonempty !== 'boolean') fail('MEMORY_SHAPE');
    const payload = text(memory.payload, PUBLISHED_MEMORY_CONTEXT_MAX_BYTES);
    const parsed = parseJson(payload, { bytes: PUBLISHED_MEMORY_CONTEXT_MAX_BYTES,
      depth: 32, nodes: 16_384, stringBytes: PUBLISHED_MEMORY_CONTEXT_MAX_BYTES });
    const base = shape(parsed, ['version', 'purpose', 'selectedBy', 'slots']);
    if (base.version !== 1 || base.purpose !== 'published-working-memory-for-live-choice'
      || base.selectedBy !== 'host') fail('MEMORY_SHAPE');
    shape(base.slots, ROLES);
    // Extend only the original encode payload; refuse existing extensions instead of replacing them.
    const combined = JSON.stringify({ ...base, hostVoice: declaration });
    if (Buffer.byteLength(combined, 'utf8') > PUBLISHED_MEMORY_CONTEXT_MAX_BYTES) fail('MEMORY_LIMIT');
    return Object.freeze({ payload: combined, nonempty: true });
  } catch (error) {
    if (error instanceof SubjectContextProjectionError) throw error;
    throw new SubjectContextProjectionError('INVALID_INPUT');
  }
}

/** Pure convenience projection; live hosts retain the constructor declaration and use append instead. */
export function projectHostVoiceDeclaration(collection: HostVoiceCollection, owner: Scope,
  existingMemory: PublishedMemoryContext): PublishedMemoryContext {
  return appendHostVoiceDeclaration(captureHostVoiceDeclaration(collection), owner, existingMemory);
}
