import type { InferenceCapabilities, MemoryRecord, ProjectionChange, Scope, ScopeIdentity, SourceRef } from './contracts.ts';
import type { SelfModel, AppearanceChoice } from './self-model-contracts.ts';
import type { ActionReceipt } from './cognitive-loop-contracts.ts';
import type { BodyChoiceContextSource, BodyChoiceObservation } from './body-choice-context.ts';
import type { SpeechCapabilities } from './speech-contract.ts';
import type { SelfBeliefResult } from './self-belief-update.ts';

/** Bounded RAM read model. These bounds confer neither retention nor execution permission. */
export const SUBJECT_SELF_LIMITS = Object.freeze({ records: 128, sourceHeads: 512,
  perUpdate: 128, refsPerRecord: 16, textChars: 4096, queryLimit: 16, evidenceBudget: 32 });
export type SelfLocale = 'en' | 'zh' | 'ja';
export type SelfAttribute = 'name' | 'pronoun' | 'gender' | 'appearance' | 'voice';
export type EmbodimentTarget = 'biological-anatomy' | 'computational-embodiment' | 'physical-action';
export type CapabilityTarget = 'inference.text' | 'inference.image' | 'inference.audio'
  | 'inference.structured-output' | 'inference.cancellation-acknowledged' | 'speech.output';
export type ExperienceOutcome = ActionReceipt['state'] | 'declined';

/** English is a caller contract, not language detection. Content is never parsed for identity or outcomes. */
export type CorePrimaryFact = {
  record: MemoryRecord; valueEn: string; status: 'present' | 'absent' | 'unknown';
} & ({ kind: 'identity'; target: string } | { kind: 'body'; target: EmbodimentTarget });
export type CoreChoiceEvidence = { [K in SelfAttribute]: {
  attribute: K; choice: SelfModel[K]; record: MemoryRecord;
} }[SelfAttribute];
export type CoreIdentityCard = Readonly<{
  coreId: string; scopeIdentity: ScopeIdentity; primaryLanguage: 'en';
  facts: readonly CorePrimaryFact[]; choices?: readonly CoreChoiceEvidence[];
}>;
export type OwnerCapabilitySnapshot<T> = {
  record: MemoryRecord; runtimeEpoch: number;
} & ({ status: 'available'; capabilities: T }
  | { status: 'unavailable' | 'unknown'; reasonEn: string });
/** Local composition input; no pre-existing OwnerCapabilities authority is implied. */
export type CoreOwnerCapabilities = Readonly<{
  inference?: OwnerCapabilitySnapshot<InferenceCapabilities>;
  speech?: OwnerCapabilitySnapshot<SpeechCapabilities>;
}>;
export type CoreExperience = Readonly<{
  target: string; record: MemoryRecord;
  outcome: { kind: 'receipt'; receipt: ActionReceipt }
    | { kind: 'declined'; declaredAt: number; ref: SourceRef }
    | { kind: 'unrecorded' };
}>;
export type SubjectSelfUpdate = Readonly<{
  coreId: string; scope: Scope; asOf: number;
  facts?: readonly CorePrimaryFact[]; choices?: readonly CoreChoiceEvidence[];
  owner?: CoreOwnerCapabilities; episodes?: readonly CoreExperience[];
  /** Native Store projection changes supplied by the composing caller, including removals. */
  sourceChanges?: readonly ProjectionChange[];
}>;
export type SelfUpdateIssue = 'identity-mismatch' | 'time-rollback' | 'epoch-rollback'
  | 'future-evidence' | 'source-binding-mismatch' | 'revision-conflict' | 'invalid-input' | 'capacity';
export type SubjectSelfUpdateResult = Readonly<{
  status: 'updated' | 'unchanged' | 'rejected'; revision: number; asOf: number | null;
  accepted: number; ignoredOlder: number; issue: SelfUpdateIssue | null;
}>;

type QueryOptions = Readonly<{
  locale?: SelfLocale; period?: 'current' | 'history'; limit?: number; evidenceBudget?: number;
  /** Exact ID AND revision. A source filter cannot revive a superseded current value. */
  source?: SourceRef;
}>;
export type SubjectSelfQuery = QueryOptions & (
  | { kind: 'identity'; target?: string }
  | { kind: 'body'; aspect: EmbodimentTarget | 'observation' | 'subjective-feeling'; channelId?: string;
      presupposition?: 'breathing' | 'heart-rate' | 'limbs' }
  | { kind: 'capability'; target?: CapabilityTarget }
  | { kind: 'experience'; target?: string; outcomes?: readonly ExperienceOutcome[];
      window?: Readonly<{ from: number; to: number }> }
  | { kind: 'continuity'; compareTo?: Readonly<{ coreId: string; scopeIdentity: ScopeIdentity }> }
);
export type SelfFactStatus = 'present' | 'absent' | 'available' | 'unavailable' | 'unknown'
  | 'chosen' | 'declined' | 'undecided' | ActionReceipt['state'] | 'same-subject' | 'different-subject';
export type SelfFactSupport = 'sourced-declaration' | 'owner-snapshot' | 'original-receipt'
  | 'explicit-declined' | 'native-body-capture' | 'explicit-identity-binding';
export type SelectedSelfFact = Readonly<{
  id: string; category: SubjectSelfQuery['kind']; target: string; status: SelfFactStatus;
  value: string | number | boolean | null | AppearanceChoice;
  statementEn: string; period: 'current' | 'historical'; support: SelfFactSupport;
  sourceRefs: readonly SourceRef[]; recordedAt: number; validFrom: number | null; validTo: number | null;
  timeDomain: 'wall' | 'monotonic';
  receipt?: Readonly<Pick<ActionReceipt, 'receiptId' | 'intentId' | 'state' | 'at'>>;
  observation?: BodyChoiceObservation;
}>;
export type SelfUnknownCode = 'not-initialized' | 'no-supported-evidence' | 'source-filter-miss'
  | 'source-revised' | 'source-retracted' | 'not-yet-valid' | 'expired' | 'runtime-changed'
  | 'body-source-missing' | 'body-unavailable' | 'body-no-longer-current' | 'body-history-unavailable'
  | 'not-inferred-from-telemetry' | 'outcome-unrecorded' | 'reported-unknown'
  | 'evidence-budget' | 'result-limit';
export type SelfUnknown = Readonly<{
  code: SelfUnknownCode; target: string; detail: string; sourceRefs: readonly SourceRef[];
}>;
export type SubjectSelfContinuity = Readonly<{
  coreId: string; scopeIdentity: ScopeIdentity; status: 'uninitialized' | 'same-subject' | 'different-subject';
  firstRuntimeEpoch: number | null; runtimeEpoch: number | null; runtimeChanged: boolean;
  scopeChanged: boolean; since: number | null; revision: number; retainedRecords: number;
  /** In-memory retained evidence is never a claim to exhaustive life history. */
  exhaustiveHistory: false;
}>;
/** Real consumer output; factCard is always English. Re-query before later use; this is an as-of view. */
export type SubjectSelfContext = Readonly<{
  factCard: string; selectedFacts: readonly SelectedSelfFact[]; unknowns: readonly SelfUnknown[];
  sourceRefs: readonly SourceRef[]; asOf: number | null; continuity: SubjectSelfContinuity;
  /** Original empirical source model, distinct from identity facts and calibrated confidence. */
  empiricalBelief?: SelfBeliefResult;
}>;
export type SubjectSelfAnswer = SubjectSelfContext & Readonly<{ locale: SelfLocale; localizedAnswer: string }>;
export type SubjectSelfModelCore = Readonly<{
  update(input: SubjectSelfUpdate): SubjectSelfUpdateResult;
  query(query: SubjectSelfQuery): SubjectSelfAnswer;
  context(query: SubjectSelfQuery): SubjectSelfContext;
}>;

type Entry = { kind: 'primary'; data: CorePrimaryFact } | { kind: 'choice'; data: CoreChoiceEvidence }
  | { kind: 'inference'; data: OwnerCapabilitySnapshot<InferenceCapabilities> }
  | { kind: 'speech'; data: OwnerCapabilitySnapshot<SpeechCapabilities> }
  | { kind: 'episode'; data: CoreExperience };
type SourceHead = { revision: number; removed: boolean; fingerprint: string | null };
type ProjectionSnapshot = Readonly<{
  scope: Scope | null; asOf: number | null;
  entries: ReadonlyMap<string, Entry>; heads: ReadonlyMap<string, SourceHead>;
  firstRuntimeEpoch: number | null; since: number | null; scopeChanged: boolean; revision: number;
}>;
type Candidate = { fact: SelectedSelfFact; entry: Entry | null; issue: SelfUnknown | null };
const attributes: readonly SelfAttribute[] = ['name', 'pronoun', 'gender', 'appearance', 'voice'];
const capabilityTargets: readonly CapabilityTarget[] = ['inference.text', 'inference.image', 'inference.audio',
  'inference.structured-output', 'inference.cancellation-acknowledged', 'speech.output'];
const embodimentTargets: readonly EmbodimentTarget[] = ['biological-anatomy', 'computational-embodiment', 'physical-action'];
const outcomes: readonly ExperienceOutcome[] = ['completed', 'failed', 'unknown', 'cancelled', 'declined'];

// These are consistency checks on caller-composed data, not a replacement for native source/permission validation.
function fail(issue: SelfUpdateIssue): never { throw new CoreInputError(issue); }
class CoreInputError extends Error {
  readonly issue: SelfUpdateIssue;
  constructor(issue: SelfUpdateIssue) { super(issue); this.issue = issue; }
}
function text(value: string): void {
  if (typeof value !== 'string' || value.length === 0 || value.length > SUBJECT_SELF_LIMITS.textChars) fail('invalid-input');
}
function time(value: number): void {
  if (!Number.isFinite(value) || value < 0 || value > Number.MAX_SAFE_INTEGER) fail('invalid-input');
}
function integer(value: number): void {
  time(value); if (!Number.isSafeInteger(value)) fail('invalid-input');
}
function notFuture(value: number, asOf: number): void { time(value); if (value > asOf) fail('future-evidence'); }
function validateRef(ref: SourceRef): void { text(ref.id); integer(ref.revision); }
function validateIdentity(identity: ScopeIdentity): void {
  for (const key of ['tenantId', 'subjectId', 'personaId', 'relationshipId'] as const) text(identity[key]);
}
function sameIdentity(a: ScopeIdentity, b: ScopeIdentity): boolean {
  return a.tenantId === b.tenantId && a.subjectId === b.subjectId
    && a.personaId === b.personaId && a.relationshipId === b.relationshipId;
}
function sameBinding(a: Scope, b: Scope): boolean {
  return a.id === b.id && a.generation === b.generation && a.consentRevision === b.consentRevision;
}
function sameRef(a: SourceRef, b: SourceRef): boolean { return a.id === b.id && a.revision === b.revision; }
function refKey(ref: SourceRef): string { return JSON.stringify([ref.id, ref.revision]); }
function compareText(a: string, b: string): number { return a < b ? -1 : a > b ? 1 : 0; }
function uniqueRefs(refs: readonly SourceRef[]): SourceRef[] {
  const byKey = new Map(refs.map(ref => [refKey(ref), { id: ref.id, revision: ref.revision }]));
  return [...byKey.values()].sort((a, b) => compareText(a.id, b.id) || a.revision - b.revision);
}
function refsOf(record: MemoryRecord): SourceRef[] {
  return uniqueRefs([{ id: record.id, revision: record.revision }, ...record.sourceRefs]);
}
function hasRef(record: MemoryRecord, ref: SourceRef): boolean { return refsOf(record).some(r => sameRef(r, ref)); }
function canonical(value: unknown): string {
  if (Array.isArray(value)) return '[' + value.map(canonical).join(',') + ']';
  if (value !== null && typeof value === 'object') {
    const object = value as Record<string, unknown>;
    return '{' + Object.keys(object).sort().map(k => JSON.stringify(k) + ':' + canonical(object[k])).join(',') + '}';
  }
  return JSON.stringify(value) ?? 'null';
}
function copyRecord(record: MemoryRecord, scope: Scope, asOf: number): MemoryRecord {
  validateRef(record); text(record.statement); notFuture(record.recordedAt, asOf);
  if (record.scopeId !== scope.id || record.generation !== scope.generation || record.consentRevision !== scope.consentRevision)
    fail('source-binding-mismatch');
  if (!['claim', 'status', 'belief', 'commitment', 'episode'].includes(record.kind)
    || !['self_report', 'observation', 'inference', 'quotation'].includes(record.basis)) fail('invalid-input');
  if (record.validFrom !== null) notFuture(record.validFrom, asOf);
  if (record.validTo !== null) {
    time(record.validTo);
    if (record.validFrom !== null && record.validTo <= record.validFrom) fail('invalid-input');
  }
  if (!Array.isArray(record.sourceRefs) || record.sourceRefs.length > SUBJECT_SELF_LIMITS.refsPerRecord) fail('invalid-input');
  for (const ref of record.sourceRefs) validateRef(ref);
  const refs = refsOf(record);
  if (new Set(refs.map(r => r.id)).size !== refs.length) fail('revision-conflict');
  return { id: record.id, revision: record.revision, scopeId: record.scopeId, generation: record.generation,
    consentRevision: record.consentRevision, sourceRefs: uniqueRefs(record.sourceRefs), recordedAt: record.recordedAt,
    kind: record.kind, statement: record.statement, basis: record.basis, validFrom: record.validFrom, validTo: record.validTo };
}
function copyEntry(entry: Entry, scope: Scope, asOf: number): Entry {
  const record = copyRecord(entry.data.record, scope, asOf);
  switch (entry.kind) {
    case 'primary': {
      const d = entry.data; text(d.target); text(d.valueEn);
      if (!['present', 'absent', 'unknown'].includes(d.status)) fail('invalid-input');
      if (d.kind === 'identity') {
        if (d.target === 'core-id' || attributes.some(a => a === d.target)) fail('invalid-input');
      } else if (d.kind !== 'body' || !embodimentTargets.includes(d.target)) fail('invalid-input');
      return { kind: 'primary', data: { ...d, record } };
    }
    case 'choice': {
      const d = entry.data, choice = d.choice;
      if (!attributes.includes(d.attribute) || !['chosen', 'declined', 'undecided'].includes(choice.state)) fail('invalid-input');
      if (choice.state !== 'undecided') {
        validateRef(choice.ref); if (!hasRef(record, choice.ref)) fail('invalid-input');
        notFuture(choice.state === 'chosen' ? choice.chosenAt : choice.declaredAt, asOf);
      }
      if (choice.state === 'chosen') {
        if (d.attribute === 'appearance' && d.choice.state === 'chosen') {
          const appearance = d.choice.value;
          if (typeof appearance.humanForm !== 'boolean' || !Array.isArray(appearance.assetRefs)
            || appearance.assetRefs.length > SUBJECT_SELF_LIMITS.refsPerRecord) fail('invalid-input');
          if (appearance.description !== null) text(appearance.description);
          for (const ref of appearance.assetRefs) text(ref);
        } else text(choice.value as string);
      }
      return { kind: 'choice', data: structuredClone({ ...d, record }) };
    }
    case 'inference': {
      const d = entry.data; integer(d.runtimeEpoch);
      if (d.runtimeEpoch !== scope.runtimeEpoch) fail('source-binding-mismatch');
      if (d.status !== 'available') {
        if (d.status !== 'unknown' && d.status !== 'unavailable') fail('invalid-input');
        text(d.reasonEn); return { kind: 'inference', data: { ...d, record } };
      }
      const c = d.capabilities; text(c.providerId); text(c.modelVersion);
      if (!Array.isArray(c.input) || c.input.length > 3 || new Set(c.input).size !== c.input.length
        || c.input.some(m => !['text', 'image', 'audio'].includes(m))
        || !['validated', 'best_effort', 'none'].includes(c.structuredOutput)
        || !['acknowledged', 'local_drop_only'].includes(c.cancellation)) fail('invalid-input');
      return { kind: 'inference', data: { ...d, record, capabilities: { ...c, input: [...c.input].sort() } } };
    }
    case 'speech': {
      const d = entry.data; integer(d.runtimeEpoch);
      if (d.runtimeEpoch !== scope.runtimeEpoch) fail('source-binding-mismatch');
      if (d.status !== 'available') {
        if (d.status !== 'unknown' && d.status !== 'unavailable') fail('invalid-input');
        text(d.reasonEn); return { kind: 'speech', data: { ...d, record } };
      }
      const c = d.capabilities; text(c.backendId); text(c.backendVersion);
      if (!['synthetic', 'windows-sapi'].includes(c.kind) || !Array.isArray(c.profiles) || c.profiles.length > 64) fail('invalid-input');
      // Profile validation and execution authority stay with the native speech owner.
      return { kind: 'speech', data: { ...d, record, capabilities: structuredClone(c) } };
    }
    case 'episode': {
      const d = entry.data; text(d.target); if (record.kind !== 'episode') fail('invalid-input');
      switch (d.outcome.kind) {
        case 'receipt': {
          const r = d.outcome.receipt; text(r.receiptId); text(r.intentId); notFuture(r.at, asOf);
          if (!['completed', 'failed', 'unknown', 'cancelled'].includes(r.state)) fail('invalid-input');
          // Keep an exact typed receipt reference/status, not arbitrary opaque evidence payloads.
          return { kind: 'episode', data: { ...d, record, outcome: { kind: 'receipt',
            receipt: { receiptId: r.receiptId, intentId: r.intentId, state: r.state, at: r.at, evidence: null } } } };
        }
        case 'declined':
          notFuture(d.outcome.declaredAt, asOf); validateRef(d.outcome.ref);
          if (!hasRef(record, d.outcome.ref)) fail('invalid-input');
          return { kind: 'episode', data: { ...d, record, outcome: { ...d.outcome, ref: { ...d.outcome.ref } } } };
        case 'unrecorded': return { kind: 'episode', data: { ...d, record, outcome: { kind: 'unrecorded' } } };
        default: fail('invalid-input');
      }
    }
  }
}
function eventTime(entry: Entry): number {
  if (entry.kind === 'choice') {
    const c = entry.data.choice;
    if (c.state === 'chosen') return c.chosenAt;
    if (c.state === 'declined') return c.declaredAt;
  }
  if (entry.kind === 'episode') {
    const o = entry.data.outcome;
    if (o.kind === 'receipt') return o.receipt.at;
    if (o.kind === 'declined') return o.declaredAt;
  }
  return entry.data.record.validFrom ?? entry.data.record.recordedAt;
}
function entryFamily(entry: Entry): string {
  switch (entry.kind) {
    case 'primary': return JSON.stringify([entry.kind, entry.data.kind, entry.data.target]);
    case 'choice': return JSON.stringify([entry.kind, entry.data.attribute]);
    case 'episode': return JSON.stringify([entry.kind, entry.data.target]);
    default: return entry.kind;
  }
}
function issue(code: SelfUnknownCode, target: string, detail: string, refs: readonly SourceRef[] = []): SelfUnknown {
  return { code, target, detail, sourceRefs: uniqueRefs(refs) };
}
function entryFacts(entry: Entry): SelectedSelfFact[] {
  const r = entry.data.record;
  const base = { id: r.id, sourceRefs: refsOf(r), recordedAt: r.recordedAt, validFrom: r.validFrom,
    validTo: r.validTo, period: 'current' as const, timeDomain: 'wall' as const };
  switch (entry.kind) {
    case 'primary': {
      const d = entry.data;
      return [{ ...base, category: d.kind, target: d.target, status: d.status, value: d.valueEn,
        statementEn: d.valueEn, support: 'sourced-declaration' }];
    }
    case 'choice': {
      const d = entry.data, c = d.choice;
      const value = c.state === 'chosen' ? c.value : null;
      return [{ ...base, category: 'identity', target: d.attribute, status: c.state, value,
        statementEn: c.state === 'chosen' ? `The recorded ${d.attribute} choice is ${JSON.stringify(value)}.`
          : c.state === 'declined' ? `The subject explicitly declined a ${d.attribute} choice.`
            : `The recorded ${d.attribute} choice is undecided.`, support: 'sourced-declaration' }];
    }
    case 'inference': {
      const d = entry.data;
      return capabilityTargets.filter(t => t !== 'speech.output').map<SelectedSelfFact>(target => {
        if (d.status !== 'available') return { ...base, category: 'capability', target,
          status: d.status, value: null, statementEn: d.reasonEn, support: 'owner-snapshot' };
        const c = d.capabilities;
        let available: boolean, value: string | boolean;
        switch (target) {
          case 'inference.text': available = c.input.includes('text'); value = available; break;
          case 'inference.image': available = c.input.includes('image'); value = available; break;
          case 'inference.audio': available = c.input.includes('audio'); value = available; break;
          case 'inference.structured-output': available = c.structuredOutput !== 'none'; value = c.structuredOutput; break;
          default: available = c.cancellation === 'acknowledged'; value = c.cancellation;
        }
        return { ...base, category: 'capability', target, status: available ? 'available' : 'unavailable', value,
          statementEn: `${c.providerId}/${c.modelVersion} declares ${target}: ${JSON.stringify(value)}. This is capability, not execution permission.`,
          support: 'owner-snapshot' };
      });
    }
    case 'speech': {
      const d = entry.data;
      const available = d.status === 'available' && d.capabilities.profiles.length > 0;
      return [{ ...base, category: 'capability', target: 'speech.output',
        status: d.status === 'unknown' ? 'unknown' : available ? 'available' : 'unavailable',
        value: d.status === 'available' ? d.capabilities.kind : null,
        statementEn: d.status === 'available'
          ? `${d.capabilities.backendId}/${d.capabilities.backendVersion} declares ${d.capabilities.profiles.length} speech profiles (${d.capabilities.kind}); no playback or permission is inferred.`
          : d.reasonEn, support: 'owner-snapshot' }];
    }
    case 'episode': {
      const d = entry.data, o = d.outcome;
      if (o.kind === 'receipt') {
        const { receiptId, intentId, state, at } = o.receipt;
        return [{ ...base, category: 'experience', target: d.target, status: state, value: r.statement,
          statementEn: `Receipt ${receiptId} for intent ${intentId} reports ${state}. Associated record: ${JSON.stringify(r.statement)}.`,
          support: 'original-receipt', receipt: { receiptId, intentId, state, at } }];
      }
      return [{ ...base, category: 'experience', target: d.target, status: o.kind === 'declined' ? 'declined' : 'unknown',
        value: r.statement, statementEn: o.kind === 'declined'
          ? `An explicit decline was recorded for ${d.target}: ${JSON.stringify(r.statement)}.`
          : `No action outcome was recorded for ${d.target}. Record text is not execution proof: ${JSON.stringify(r.statement)}.`,
        support: o.kind === 'declined' ? 'explicit-declined' : 'sourced-declaration' }];
    }
  }
}

function matchesIntent(fact: SelectedSelfFact, query: SubjectSelfQuery): boolean {
  if (fact.category !== query.kind) return false;
  if (query.kind === 'body') return fact.target === query.aspect;
  if (query.kind === 'continuity') return true;
  return query.target === undefined || fact.target === query.target;
}
function rank(a: Candidate, b: Candidate): number {
  const at = a.entry ? eventTime(a.entry) : a.fact.recordedAt;
  const bt = b.entry ? eventTime(b.entry) : b.fact.recordedAt;
  return bt - at || b.fact.recordedAt - a.fact.recordedAt
    || (b.entry?.data.record.revision ?? 0) - (a.entry?.data.record.revision ?? 0)
    || compareText(a.fact.id, b.fact.id) || compareText(a.fact.target, b.fact.target);
}
function validateQuery(query: SubjectSelfQuery): void {
  if (!['identity', 'body', 'capability', 'experience', 'continuity'].includes(query.kind)) fail('invalid-input');
  if (query.locale !== undefined && !['en', 'zh', 'ja'].includes(query.locale)) fail('invalid-input');
  if (query.period !== undefined && !['current', 'history'].includes(query.period)) fail('invalid-input');
  for (const [v, max] of [[query.limit, SUBJECT_SELF_LIMITS.queryLimit], [query.evidenceBudget, SUBJECT_SELF_LIMITS.evidenceBudget]] as const) {
    if (v !== undefined) { integer(v); if (v > max) fail('invalid-input'); }
  }
  if (query.source) validateRef(query.source);
  if ('target' in query && query.target !== undefined) text(query.target);
  if (query.kind === 'body') {
    if (![...embodimentTargets, 'observation', 'subjective-feeling'].includes(query.aspect)) fail('invalid-input');
    if (query.channelId !== undefined) text(query.channelId);
    if (query.presupposition !== undefined && !['breathing', 'heart-rate', 'limbs'].includes(query.presupposition)) fail('invalid-input');
  }
  if (query.kind === 'capability' && query.target !== undefined && !capabilityTargets.includes(query.target)) fail('invalid-input');
  if (query.kind === 'experience') {
    if (query.outcomes !== undefined && (!Array.isArray(query.outcomes) || query.outcomes.length > outcomes.length
      || query.outcomes.some(o => !outcomes.includes(o)))) fail('invalid-input');
    if (query.window) { time(query.window.from); time(query.window.to); if (query.window.to < query.window.from) fail('invalid-input'); }
  }
  if (query.kind === 'continuity' && query.compareTo) { text(query.compareTo.coreId); validateIdentity(query.compareTo.scopeIdentity); }
}

/**
 * Incremental, source-indexed self knowledge. No Store writes, action dispatch,
 * permission grants, receipt reconciliation, persistence or language inference.
 * Native validation before composition and again before external use remains the
 * caller's responsibility. Body capture/current delegates monotonic TTL entirely
 * to the supplied native source. All other times are caller-supplied wall times.
 */
export function createSubjectSelfModelCore(config: Readonly<{
  identity: CoreIdentityCard; body?: BodyChoiceContextSource;
}>): SubjectSelfModelCore {
  text(config.identity.coreId); validateIdentity(config.identity.scopeIdentity);
  if (config.identity.primaryLanguage !== 'en' || !Array.isArray(config.identity.facts)) fail('invalid-input');
  if (config.identity.facts.length + (config.identity.choices?.length ?? 0) > SUBJECT_SELF_LIMITS.perUpdate) fail('capacity');
  const identity = structuredClone(config.identity), body = config.body;
  let scope: Scope | null = null, asOf: number | null = null, revision = 0;
  let firstRuntimeEpoch: number | null = null, since: number | null = null;
  let scopeChanged = false;
  let entries = new Map<string, Entry>(), heads = new Map<string, SourceHead>();

  function update(input: SubjectSelfUpdate): SubjectSelfUpdateResult {
    const rejected = (issue: SelfUpdateIssue): SubjectSelfUpdateResult =>
      ({ status: 'rejected', revision, asOf, accepted: 0, ignoredOlder: 0, issue });
    try {
      time(input.asOf); text(input.coreId); validateIdentity(input.scope); text(input.scope.id);
      integer(input.scope.generation); integer(input.scope.consentRevision); integer(input.scope.runtimeEpoch);
      if (typeof input.scope.learningAllowed !== 'boolean') fail('invalid-input');
      if (input.coreId !== identity.coreId || !sameIdentity(identity.scopeIdentity, input.scope)) return rejected('identity-mismatch');
      if (asOf !== null && input.asOf < asOf) return rejected('time-rollback');
      if (scope !== null && input.scope.id === scope.id
        && (input.scope.generation < scope.generation || input.scope.consentRevision < scope.consentRevision
          || input.scope.runtimeEpoch < scope.runtimeEpoch)) return rejected('epoch-rollback');
      const reset = scope !== null && !sameBinding(scope, input.scope);
      const nextEntries = reset ? new Map<string, Entry>() : new Map(entries);
      const nextHeads = reset ? new Map<string, SourceHead>() : new Map(heads);
      const inputEntries: Entry[] = [];
      const add = (facts: readonly CorePrimaryFact[], choices: readonly CoreChoiceEvidence[]): void => {
        for (const data of facts) inputEntries.push({ kind: 'primary', data });
        for (const data of choices) inputEntries.push({ kind: 'choice', data });
      };
      // Seeds are consumed only with the first accepted scope; they are never re-authorized on a scope change.
      if (scope === null) add(identity.facts, identity.choices ?? []);
      add(input.facts ?? [], input.choices ?? []);
      if (input.owner?.inference) inputEntries.push({ kind: 'inference', data: input.owner.inference });
      if (input.owner?.speech) inputEntries.push({ kind: 'speech', data: input.owner.speech });
      for (const data of input.episodes ?? []) inputEntries.push({ kind: 'episode', data });
      if (inputEntries.length + (input.sourceChanges?.length ?? 0) > SUBJECT_SELF_LIMITS.perUpdate) fail('capacity');
      const copies = inputEntries.map(e => copyEntry(e, input.scope, input.asOf));
      const observations: { ref: SourceRef; removed: boolean; fingerprint: string | null }[] = [];
      const batchEntries = new Map<string, string>();
      for (const entry of copies) {
        const r = entry.data.record, key = refKey(r), fingerprint = canonical(entry);
        const previous = batchEntries.get(key);
        if (previous !== undefined && previous !== fingerprint) fail('revision-conflict');
        batchEntries.set(key, fingerprint);
        observations.push({ ref: r, removed: false, fingerprint: canonical(r) });
      }
      for (const change of input.sourceChanges ?? []) {
        if (change.operation === 'remove') {
          validateRef(change.ref); observations.push({ ref: change.ref, removed: true, fingerprint: null });
        } else if (change.operation === 'upsert') {
          const r = copyRecord(change.record, input.scope, input.asOf);
          observations.push({ ref: r, removed: false, fingerprint: canonical(r) });
        } else fail('invalid-input');
      }
      // Ascending revisions, then removal-last: batch order cannot change a correction or revive a removal.
      observations.sort((a, b) => compareText(a.ref.id, b.ref.id) || a.ref.revision - b.ref.revision
        || Number(a.removed) - Number(b.removed) || compareText(a.fingerprint ?? '', b.fingerprint ?? ''));
      const observe = (observation: typeof observations[number]): void => {
        const { ref, removed, fingerprint } = observation, old = nextHeads.get(ref.id);
        if (old && old.revision > ref.revision) return;
        if (old && old.revision === ref.revision) {
          if (old.fingerprint !== null && fingerprint !== null && old.fingerprint !== fingerprint) fail('revision-conflict');
          nextHeads.set(ref.id, { revision: ref.revision, removed: old.removed || removed,
            fingerprint: fingerprint ?? old.fingerprint });
        } else nextHeads.set(ref.id, { revision: ref.revision, removed, fingerprint });
      };
      for (const observation of observations) observe(observation);
      // A copied reference can establish an unseen dependency, not correct a known
      // source head. Corrections require a native record/upsert/removal. Sorting
      // unseen references also makes contradictory batch declarations deterministic.
      const initialReferences: SourceRef[] = [];
      for (const entry of copies) {
        const r = entry.data.record, head = nextHeads.get(r.id)!;
        if (head.revision === r.revision && !head.removed)
          initialReferences.push(...r.sourceRefs);
      }
      initialReferences.sort((a, b) => compareText(a.id, b.id) || b.revision - a.revision);
      for (const ref of initialReferences)
        if (!nextHeads.has(ref.id)) observe({ ref, removed: false, fingerprint: null });
      let accepted = 0, ignoredOlder = 0;
      const seen = new Set<string>();
      copies.sort((a, b) => compareText(a.data.record.id, b.data.record.id) || a.data.record.revision - b.data.record.revision);
      for (const entry of copies) {
        const r = entry.data.record, key = refKey(r);
        if (seen.has(key)) continue; seen.add(key);
        const head = nextHeads.get(r.id)!, old = nextEntries.get(r.id);
        if (head.revision > r.revision || head.removed) { ignoredOlder++; continue; }
        if (old && entryFamily(old) !== entryFamily(entry)) fail('revision-conflict');
        if (old && old.data.record.revision === r.revision) {
          if (canonical(old) !== canonical(entry)) fail('revision-conflict');
          continue;
        }
        nextEntries.set(r.id, entry); accepted++;
      }
      // Keep revision/removal heads when history is full. No eviction may resurrect an older copied fact.
      if (nextEntries.size > SUBJECT_SELF_LIMITS.records || nextHeads.size > SUBJECT_SELF_LIMITS.sourceHeads) fail('capacity');
      // Prepare the detached scope before committing any continuity metadata.
      const nextScope = structuredClone(input.scope);
      const mapText = <T>(map: Map<string, T>): string => canonical([...map].sort(([a], [b]) => compareText(a, b)));
      const changed = asOf !== input.asOf || canonical(scope) !== canonical(nextScope)
        || mapText(entries) !== mapText(nextEntries) || mapText(heads) !== mapText(nextHeads);
      if (scope === null) { firstRuntimeEpoch = input.scope.runtimeEpoch; since = input.asOf; }
      scopeChanged ||= reset;
      scope = nextScope; asOf = input.asOf; entries = nextEntries; heads = nextHeads;
      if (changed) revision++;
      return { status: changed ? 'updated' : 'unchanged', revision, asOf, accepted, ignoredOlder, issue: null };
    } catch (error) { return rejected(error instanceof CoreInputError ? error.issue : 'invalid-input'); }
  }

  function continuity(query: SubjectSelfQuery, snap: ProjectionSnapshot): SubjectSelfContinuity {
    const other = query.kind === 'continuity' ? query.compareTo : undefined;
    const different = other !== undefined && (other.coreId !== identity.coreId || !sameIdentity(other.scopeIdentity, identity.scopeIdentity));
    return { coreId: identity.coreId, scopeIdentity: { ...identity.scopeIdentity },
      status: snap.scope === null ? 'uninitialized' : different ? 'different-subject' : 'same-subject',
      firstRuntimeEpoch: snap.firstRuntimeEpoch, runtimeEpoch: snap.scope?.runtimeEpoch ?? null,
      runtimeChanged: snap.scope !== null && snap.scope.runtimeEpoch !== snap.firstRuntimeEpoch,
      scopeChanged: snap.scopeChanged, since: snap.since, revision: snap.revision,
      retainedRecords: snap.entries.size, exhaustiveHistory: false };
  }
  function eligibility(entry: Entry, fact: SelectedSelfFact, historical: boolean, snap: ProjectionSnapshot): SelfUnknown | null {
    const refs = fact.sourceRefs;
    for (const ref of refs) {
      const head = snap.heads.get(ref.id);
      const support = head ? [...refs, { id: ref.id, revision: head.revision }] : refs;
      if (head?.removed) return issue('source-retracted', fact.target, 'A supporting source was removed.', support);
      if (!head || head.revision !== ref.revision) return issue('source-revised', fact.target, 'The copied source revision does not match the known source head.', support);
    }
    if (!historical && (entry.kind === 'inference' || entry.kind === 'speech') && entry.data.runtimeEpoch !== snap.scope?.runtimeEpoch)
      return issue('runtime-changed', fact.target, 'The capability snapshot belongs to a previous runtime epoch.', refs);
    if (fact.validFrom !== null && fact.validFrom > snap.asOf!) return issue('not-yet-valid', fact.target, 'The record is not yet valid.', refs);
    if (!historical && fact.validTo !== null && snap.asOf! >= fact.validTo) return issue('expired', fact.target, 'The record validity interval has ended.', refs);
    return null;
  }
  function bodyCandidate(query: Extract<SubjectSelfQuery, { kind: 'body' }>): Candidate | SelfUnknown {
    if (query.period === 'history') return issue('body-history-unavailable', 'observation', 'Body captures are read live and are not retained as a sensor history.');
    if (!body) return issue('body-source-missing', 'observation', 'No native Body choice source was composed.');
    try {
      const capture = body.capture();
      if (capture.status !== 'available') return issue('body-unavailable', 'observation', capture.reason);
      const o = capture.observation, b = o.binding;
      // Local fact ID only; native Body provenance stays in observation, not Store references.
      const id = 'body:' + JSON.stringify([b.ownerEpoch, b.deviceId, b.sourceId,
        b.bootId, b.sourceEpoch, b.clockDomain, o.channel.id]);
      if (query.channelId !== undefined && query.channelId !== o.channel.id)
        return issue('no-supported-evidence', query.channelId, 'The native capture is for a different channel.');
      // Wall asOf is deliberately absent here. Only the native closure decides currentness.
      if (!capture.current()) return issue('body-no-longer-current', 'observation', 'The native capture failed its current() check.');
      return { entry: null, issue: null, fact: { id, category: 'body', target: 'observation', status: 'available',
        value: o.raw, statementEn: `Computational body channel ${o.channel.id}: ${o.raw} ${o.channel.unit}; fast ${o.fast}, slow ${o.slow}. This observation does not establish anatomy, feelings, or permission.`,
        period: 'current', support: 'native-body-capture', sourceRefs: [], recordedAt: o.receivedAtMs,
        validFrom: o.observedAtMs, validTo: o.expiresAtMs, timeDomain: 'monotonic', observation: o } };
    } catch { return issue('body-unavailable', 'observation', 'Native capture/current threw; no observation is selected.'); }
  }

  function context(query: SubjectSelfQuery): SubjectSelfContext {
    // update() replaces scope/maps; these captured references stay stable across native Body callbacks.
    const snap: ProjectionSnapshot = { scope, asOf, entries, heads, firstRuntimeEpoch, since, scopeChanged, revision };
    validateQuery(query);
    const link = continuity(query, snap), selectedFacts: SelectedSelfFact[] = [], unknowns: SelfUnknown[] = [];
    const candidateList: Candidate[] = [], pending: SelfUnknown[] = [];
    const historical = query.period === 'history' || (query.kind === 'experience' && query.period === undefined);
    const target = query.kind === 'body' ? query.aspect : 'target' in query ? query.target ?? query.kind : query.kind;
    if (snap.scope === null) pending.push(issue('not-initialized', target, 'No scope update has been accepted.'));
    else {
      for (const entry of snap.entries.values()) for (const fact of entryFacts(entry)) {
        if (!matchesIntent(fact, query)) continue;
        candidateList.push({ fact: { ...fact, period: historical ? 'historical' : 'current' }, entry,
          issue: eligibility(entry, fact, historical, snap) });
      }
      if (query.kind === 'identity' && (query.target === undefined || query.target === 'core-id')) {
        candidateList.push({ entry: null, issue: null, fact: { id: 'explicit-core-binding', category: 'identity', target: 'core-id',
          status: 'present', value: identity.coreId, statementEn: `The explicit core ID is ${JSON.stringify(identity.coreId)}. Names and appearance are not identity keys.`,
          period: 'current', support: 'explicit-identity-binding', sourceRefs: [], recordedAt: snap.since!, validFrom: null, validTo: null, timeDomain: 'wall' } });
      }
      if (query.kind === 'continuity') candidateList.push({ entry: null, issue: null, fact: {
        id: 'explicit-continuity-binding', category: 'continuity', target: 'subject', status: link.status === 'different-subject' ? 'different-subject' : 'same-subject',
        value: identity.coreId, statementEn: link.status === 'different-subject'
          ? 'The explicit core ID or scoped identity differs. These subjects are not merged.'
          : `The explicit core ID and scoped identity are unchanged; runtime epoch ${link.runtimeEpoch}, first observed epoch ${link.firstRuntimeEpoch}. This is declared identity continuity, not authentication or subjective continuity.`,
        period: 'current', support: 'explicit-identity-binding', sourceRefs: [], recordedAt: snap.asOf!, validFrom: null, validTo: null, timeDomain: 'wall' } });
      if (query.kind === 'body' && query.aspect === 'observation') {
        const observation = bodyCandidate(query);
        if ('fact' in observation) candidateList.push(observation); else pending.push(observation);
      }
      if (query.kind === 'body' && query.aspect === 'subjective-feeling')
        pending.push(issue('not-inferred-from-telemetry', target, 'Computational telemetry is not evidence of subjective feeling.'));
    }
    candidateList.sort(rank);
    const families = new Set<string>();
    const candidates = candidateList.filter(candidate => {
      if (historical) return true;
      const key = JSON.stringify([candidate.fact.category, candidate.fact.target]);
      if (families.has(key)) return false; families.add(key); return true;
    });
    const filtered = candidates.filter(c => {
      if (query.source && !c.fact.sourceRefs.some(r => sameRef(r, query.source!))) return false;
      if (query.kind === 'experience') {
        if (query.outcomes && !query.outcomes.includes(c.fact.status as ExperienceOutcome)) return false;
        const at = c.entry ? eventTime(c.entry) : c.fact.recordedAt;
        if (query.window && (at < query.window.from || at > query.window.to)) return false;
      }
      return true;
    });
    if (snap.scope !== null && filtered.length === 0 && pending.length === 0)
      pending.push(issue(query.source ? 'source-filter-miss' : 'no-supported-evidence', target,
        query.source ? 'No eligible candidate matches the exact source ID and revision.' : 'No retained evidence matches this structured intent.'));
    const usedRefs = new Map<string, SourceRef>();
    const evidenceBudget = query.evidenceBudget ?? 16, limit = query.limit ?? 8;
    let budgetOmitted = false, limitOmitted = false;
    const reserve = (refs: readonly SourceRef[]): boolean => {
      const fresh = uniqueRefs(refs).filter(ref => !usedRefs.has(refKey(ref)));
      if (usedRefs.size + fresh.length > evidenceBudget) return false;
      for (const ref of fresh) usedRefs.set(refKey(ref), ref); return true;
    };
    for (const candidate of filtered) {
      if (candidate.issue) { pending.push(candidate.issue); continue; }
      if (selectedFacts.length >= limit) { limitOmitted = true; continue; }
      if (!reserve(candidate.fact.sourceRefs)) { budgetOmitted = true; continue; }
      selectedFacts.push(candidate.fact);
      if (candidate.fact.status === 'unknown') {
        const missing = candidate.entry?.kind === 'episode' && candidate.entry.data.outcome.kind === 'unrecorded';
        pending.push(issue(missing ? 'outcome-unrecorded' : 'reported-unknown', candidate.fact.target,
          missing ? 'No typed outcome accompanies this episode.' : 'The source explicitly reports UNKNOWN.', candidate.fact.sourceRefs));
      }
    }
    const seenReasons = new Set<string>();
    for (const reason of pending) {
      const key = canonical(reason); if (seenReasons.has(key)) continue; seenReasons.add(key);
      if (unknowns.length >= SUBJECT_SELF_LIMITS.queryLimit) { limitOmitted = true; continue; }
      if (!reserve(reason.sourceRefs)) { budgetOmitted = true; continue; }
      unknowns.push(reason);
    }
    if (budgetOmitted) unknowns.push(issue('evidence-budget', target, 'Some evidence was omitted because complete source support exceeds the evidence budget.'));
    if (limitOmitted) unknowns.push(issue('result-limit', target, 'Some matching results were omitted by the result limit.'));
    const sourceRefs = uniqueRefs([...usedRefs.values()]);
    const factCard = renderCard(selectedFacts, unknowns, snap.asOf, 'en');
    // Detached results cannot mutate the retained model. They remain as-of data, not reusable authority.
    return structuredClone({ factCard, selectedFacts, unknowns, sourceRefs, asOf: snap.asOf, continuity: link });
  }
  return Object.freeze({ update, context, query(query: SubjectSelfQuery): SubjectSelfAnswer {
    const result = context(query), locale = query.locale ?? 'en';
    return { ...result, locale, localizedAnswer: renderCard(result.selectedFacts, result.unknowns, result.asOf, locale) };
  } });
}

const statusLabels: Record<SelfLocale, Record<SelfFactStatus, string>> = {
  en: { present: 'present', absent: 'absent', available: 'available', unavailable: 'unavailable', unknown: 'unknown',
    chosen: 'chosen', declined: 'declined', undecided: 'undecided', completed: 'completed', failed: 'failed', cancelled: 'cancelled',
    'same-subject': 'same subject', 'different-subject': 'different subject' },
  zh: { present: '\u5df2\u77e5\u5b58\u5728', absent: '\u5df2\u77e5\u4e0d\u5b58\u5728', available: '\u53ef\u7528', unavailable: '\u4e0d\u53ef\u7528', unknown: '\u672a\u77e5',
    chosen: '\u5df2\u9009\u62e9', declined: '\u5df2\u660e\u786e\u62d2\u7edd', undecided: '\u672a\u51b3\u5b9a', completed: '\u5df2\u5b8c\u6210', failed: '\u5931\u8d25', cancelled: '\u5df2\u53d6\u6d88',
    'same-subject': '\u540c\u4e00\u4e3b\u4f53', 'different-subject': '\u4e0d\u540c\u4e3b\u4f53' },
  ja: { present: '\u5b58\u5728\u304c\u65e2\u77e5', absent: '\u4e0d\u5728\u304c\u65e2\u77e5', available: '\u5229\u7528\u53ef\u80fd', unavailable: '\u5229\u7528\u4e0d\u53ef', unknown: '\u4e0d\u660e',
    chosen: '\u9078\u629e\u6e08\u307f', declined: '\u660e\u793a\u7684\u306b\u8f9e\u9000', undecided: '\u672a\u6c7a\u5b9a', completed: '\u5b8c\u4e86', failed: '\u5931\u6557', cancelled: '\u53d6\u308a\u6d88\u3057\u6e08\u307f',
    'same-subject': '\u540c\u4e00\u4e3b\u4f53', 'different-subject': '\u5225\u306e\u4e3b\u4f53' },
};
function renderCard(facts: readonly SelectedSelfFact[], unknowns: readonly SelfUnknown[], asOf: number | null, locale: SelfLocale): string {
  const words = {
    en: ['Self knowledge as of', 'English source statement', 'Unknown', 'source', 'support', 'time'],
    zh: ['\u81ea\u6211\u77e5\u8bc6\u65f6\u70b9', '\u82f1\u6587\u6765\u6e90\u9648\u8ff0', '\u672a\u77e5\u539f\u56e0', '\u6765\u6e90', '\u8bc1\u636e\u7c7b\u578b', '\u65f6\u95f4'],
    ja: ['\u81ea\u5df1\u77e5\u8b58\u306e\u6642\u70b9', '\u82f1\u8a9e\u306e\u51fa\u5178\u8a18\u8ff0', '\u4e0d\u660e\u306e\u7406\u7531', '\u51fa\u5178', '\u8a3c\u62e0\u306e\u7a2e\u985e', '\u6642\u523b'],
  }[locale];
  const lines = [`${words[0]} ${asOf ?? 'uninitialized'} (wall).`];
  for (const fact of facts) lines.push(`${fact.category}/${JSON.stringify(fact.target)}: ${statusLabels[locale][fact.status]}; ${fact.period}; `
    + `${words[1]}: ${JSON.stringify(fact.statementEn)}; ${words[3]}=${JSON.stringify(fact.sourceRefs)}; ${words[4]}=${fact.support}; `
    + `${words[5]}=${fact.timeDomain}:${fact.recordedAt}, valid=[${fact.validFrom},${fact.validTo}).`);
  for (const reason of unknowns) lines.push(`${words[2]} ${JSON.stringify(reason.target)}: ${reason.code}; ${JSON.stringify(reason.detail)}; ${words[3]}=${JSON.stringify(reason.sourceRefs)}.`);
  return lines.join('\n');
}
