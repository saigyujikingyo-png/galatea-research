import { createHash } from 'node:crypto';
import { captureSegmentStarts } from './hindsight-segments.ts';
import type { DatabaseSync } from 'node:sqlite';
import type { Evidence, MemoryRecord, Proposal, SourceRef } from './contracts.ts';
import type { Frozen } from './curation-types.ts';
import type { FormationItemRejection, FormationItemTopology, FormationKind, FormationLanguage, FormationSemanticClaim } from './memory-formation.ts';
import type { FactExtractionRow, FactSpan, GroundedFact, GroundedMention } from './memory-fact-concepts.ts';
import { canonical, copyJson, digest, fields, integer, list, oneOf, text } from './wf1-json.ts';

/** A bounded locator, never a file path, media object, credential, reader or access capability. */
type RecordPosition = Readonly<{
  journalId: string; bodyId: string; session: string; sequence: number; historyIndex: number;
  contentSha256: string; contentUnits: number;
  /** Millisecond lower bounds converted from Core seconds; observed null stays unknown. */
  receivedAtMs: number; observedAtMs: number | null;
}>;
export type ToolRecordRef = Readonly<RecordPosition & { kind: 'percept_record_ref' } & (
  | { percept: 'heard' | 'read'; readAction: string | null }
  | { percept: 'said'; action: string; outcome: 'said_in_full' | 'said_partly';
      visualMetadataSha256?: string; readAction?: never }
  | { percept: 'wrote'; action: string; outcome: 'sent:UNKNOWN' | 'sent:CLIENT_REPORTED_RECEIVED';
      visualMetadataSha256?: string; readAction?: never }
)>;
export type MemoryTraceV1 = Readonly<{
  version: 1; kind: 'memory_trace'; qualification: 'MODEL_CLAIMS_NOT_VERIFIED';
  statement: string; language: FormationLanguage; semanticKind: FormationKind;
  semantics: FormationSemanticClaim; validFromDay: string; validToDay: string | null;
  source: ToolRecordRef; formationSha256: string; extractionRecipeSha256: string;
  /** Owner's model reference at formation. Older stored traces can lack this evidence. */
  referenceDigest?: string;
  contributors: readonly Readonly<{ itemId: number; op: 'assert' | 'change' | 'correct'; targets: readonly number[];
    spans: readonly Readonly<{ start: number; end: number; quoteSha256: string }>[] }>[];
}>;
export type PerceptualMemoryInvalidation = Readonly<{ itemId: number; sourceRef: Readonly<SourceRef> }>;
/** This replaces raw selectedText for this native entry only. It retains no turn or quotation. */
export type PerceptualMemorySourceV1 = Readonly<{
  version: 1; kind: 'perceptual_memory_source'; record: ToolRecordRef;
  referenceDigest?: string; formationSha256: string; extractionRecipeSha256: string;
  topology: readonly FormationItemTopology[]; rejected: readonly FormationItemRejection[];
  suppressedItemIds: readonly number[]; approvedItemIds: readonly number[];
  invalidations: readonly PerceptualMemoryInvalidation[];
}>;
/** Whole-dialogue locators remain per original committed record, never a concatenated source. */
export type DialogueRecordRef = Readonly<RecordPosition & {
  kind: 'dialogue_record_ref'; percept: 'heard' | 'read' | 'said' | 'wrote'; action: string | null;
}>;
export type MemoryTraceV2 = Readonly<Omit<MemoryTraceV1, 'version' | 'source' | 'contributors'> & {
  version: 2; sources: readonly DialogueRecordRef[]; segmentStartTurns?: readonly number[];
  contributors: readonly Readonly<{ itemId: number; op: 'assert' | 'change' | 'correct'; targets: readonly number[];
    spans: readonly Readonly<{ turn: number; start: number; end: number; quoteSha256: string }>[] }>[];
}>;
export type MemoryTrace = MemoryTraceV1 | MemoryTraceV2;
export type PerceptualMemorySourceV2 = Readonly<Omit<PerceptualMemorySourceV1, 'version' | 'record'> & {
  version: 2; record: DialogueRecordRef; segmentStartTurns?: readonly number[];
  dialogue: Readonly<{ recordsSha256: string; count: number; index: number }>;
}>;
export type PerceptualMemorySource = PerceptualMemorySourceV1 | PerceptualMemorySourceV2;
export type ApprovedDialogueMemories = Readonly<{
  sources: readonly PerceptualMemorySourceV2[];
  items: readonly Readonly<{ itemId: number; proposal: Proposal & Readonly<{ trace: MemoryTraceV2 }> }>[];
}>;
export type DialogueMemoryReceipt = Readonly<{
  sourceRefs: readonly Readonly<SourceRef>[]; currentStatus: 'active' | 'revoked';
  results: PerceptualMemoryReceipt['results'];
}>;
export type ApprovedPerceptualMemories = Readonly<{
  source: PerceptualMemorySourceV1;
  items: readonly Readonly<{ itemId: number; proposal: Proposal & Readonly<{ trace: MemoryTraceV1 }> }>[];
}>;
export type PerceptualMemoryReceipt = Readonly<{
  sourceRef: Readonly<SourceRef>; currentStatus: 'active' | 'revoked';
  results: readonly Readonly<{ itemId: number; ref: Readonly<SourceRef>; currentStatus: 'active' | 'revoked' }>[];
}>;
export const PERCEPTUAL_MEMORY_SOURCE_MARKER = '[perceptual source metadata; original content is not stored]';
export const PERCEPTUAL_MEMORY_NAMESPACE = 'native-perceptual-memory-v1';
export const PERCEPTUAL_DIALOGUE_NAMESPACE = 'native-perceptual-dialogue-v2';
export const traceDigest = (value: unknown): string => createHash('sha256').update(canonical(value), 'utf8').digest('hex');
export const traceTextDigest = (value: string): string => createHash('sha256').update(value, 'utf8').digest('hex');
function freeze<T>(value: T): T {
  if (value !== null && typeof value === 'object') { for (const child of Object.values(value)) freeze(child); Object.freeze(value); }
  return value;
}
function check(value: unknown, code = 'MEMORY_TRACE_INVALID'): asserts value {
  if (!value) throw new Error(code);
}
function bounded(value: unknown, units: number): string {
  const s = text(value, units * 4); check(s.length <= units && s.trim().length > 0); return s;
}
function day(value: unknown): string {
  const s = bounded(value, 10), time = Date.parse(s + 'T00:00:00.000Z');
  check(/^\d{4}-\d{2}-\d{2}$/.test(s) && Number.isFinite(time) && new Date(time).toISOString().slice(0, 10) === s);
  return s;
}
export function captureToolRecordRef(value: unknown): ToolRecordRef {
  const common = ['kind', 'journalId', 'bodyId', 'session', 'sequence', 'historyIndex', 'percept',
    'contentSha256', 'contentUnits', 'receivedAtMs', 'observedAtMs'];
  // Validate data descriptors before inspecting the discriminant; no getter can supply provenance.
  const r = fields(value, common, ['readAction', 'action', 'outcome', 'visualMetadataSha256']);
  check(r.kind === 'percept_record_ref');
  const percept = oneOf(r.percept, ['heard', 'read', 'said', 'wrote'] as const);
  const head = { kind: 'percept_record_ref' as const, journalId: bounded(r.journalId, 128), bodyId: bounded(r.bodyId, 128),
    session: bounded(r.session, 128), sequence: integer(r.sequence, 0), historyIndex: integer(r.historyIndex, 0) };
  const tail = { contentSha256: digest(r.contentSha256), contentUnits: integer(r.contentUnits, 1, 4096),
    receivedAtMs: integer(r.receivedAtMs, 0), observedAtMs: r.observedAtMs === null ? null : integer(r.observedAtMs, 0) };
  if (percept === 'heard' || percept === 'read') {
    fields(r, [...common, 'readAction']);
    const readAction = r.readAction === null ? null : bounded(r.readAction, 128);
    check((percept === 'heard') === (readAction === null));
    return freeze({ ...head, percept, readAction, ...tail });
  }
  fields(r, [...common, 'action', 'outcome'], ['visualMetadataSha256']);
  const action = bounded(r.action, 128);
  const visual = Object.hasOwn(r, 'visualMetadataSha256') ? { visualMetadataSha256: digest(r.visualMetadataSha256) } : {};
  return percept === 'said'
    ? freeze({ ...head, percept, action, outcome: oneOf(r.outcome, ['said_in_full', 'said_partly'] as const), ...visual, ...tail })
    : freeze({ ...head, percept, action, outcome: oneOf(r.outcome, ['sent:UNKNOWN', 'sent:CLIENT_REPORTED_RECEIVED'] as const), ...visual, ...tail });
}
export function captureDialogueRecordRef(value: unknown): DialogueRecordRef {
  const r = fields(copyJson(value), ['kind', 'journalId', 'bodyId', 'session', 'sequence', 'historyIndex', 'percept', 'action',
    'contentSha256', 'contentUnits', 'receivedAtMs', 'observedAtMs']);
  check(r.kind === 'dialogue_record_ref');
  const percept = oneOf(r.percept, ['heard', 'read', 'said', 'wrote'] as const);
  const action = r.action === null ? null : bounded(r.action, 128);
  check((percept === 'heard') === (action === null));
  return freeze({ kind: 'dialogue_record_ref', journalId: bounded(r.journalId, 128), bodyId: bounded(r.bodyId, 128),
    session: bounded(r.session, 128), sequence: integer(r.sequence, 0), historyIndex: integer(r.historyIndex, 0),
    percept, action, contentSha256: digest(r.contentSha256), contentUnits: integer(r.contentUnits, 1, 4096),
    receivedAtMs: integer(r.receivedAtMs, 0), observedAtMs: r.observedAtMs === null ? null : integer(r.observedAtMs, 0) });
}
export function captureDialogueRecords(value: unknown): readonly DialogueRecordRef[] {
  const records = list(value, 32, 1).map(captureDialogueRecordRef);
  check(records.every((r, i) => r.journalId === records[0]!.journalId && (i === 0 || r.historyIndex > records[i - 1]!.historyIndex)));
  check(new Set(records.map(perceptualMemoryNativeKey)).size === records.length);
  return freeze(records);
}
export function dialogueSourceDigest(records: readonly DialogueRecordRef[], segmentStartTurns?: readonly number[]): string {
  return traceDigest(segmentStartTurns === undefined ? records : { records, segmentStartTurns });
}
export function memoryTraceRecords(trace: MemoryTrace): readonly (ToolRecordRef | DialogueRecordRef)[] {
  return trace.version === 1 ? [trace.source] : trace.sources;
}
export function memoryTraceAcquiredAt(trace: MemoryTrace): number {
  return Math.max(...memoryTraceRecords(trace).map(r => r.receivedAtMs));
}
/** Content digest is deliberately excluded: changing the bytes does not grant a new native once slot. */
export function perceptualMemoryNativeKey(record: ToolRecordRef | DialogueRecordRef): string {
  const r = record.kind === 'dialogue_record_ref' ? captureDialogueRecordRef(record) : captureToolRecordRef(record);
  return traceDigest([r.journalId, r.bodyId, r.session, r.sequence, r.historyIndex, r.percept,
    r.kind === 'dialogue_record_ref' ? r.action : r.percept === 'said' || r.percept === 'wrote' ? r.action : r.readAction]);
}
function semantic(value: unknown): FormationSemanticClaim {
  const s = fields(value, ['subject', 'relation', 'value', 'polarity', 'modality']);
  const subject = s.subject === null ? null : (() => {
    const m = fields(s.subject, ['text', 'kind']);
    return { text: bounded(m.text, 128), kind: oneOf(m.kind, ['named', 'description', 'pronoun'] as const) };
  })();
  const v = s.value === null ? null : (() => {
    const v = fields(s.value, ['kind', 'text', 'unit']);
    return { kind: oneOf(v.kind, ['number', 'text', 'boolean', 'entity'] as const), text: bounded(v.text, 128),
      unit: v.unit === null ? null : bounded(v.unit, 64) };
  })();
  return freeze({ subject, relation: s.relation === null ? null : bounded(s.relation, 128), value: v,
    polarity: oneOf(s.polarity, ['positive', 'negative', 'unknown'] as const),
    modality: oneOf(s.modality, ['asserted', 'uncertain', 'hypothetical', 'desired', 'unknown'] as const) });
}
export function captureMemoryTrace(value: { version: 1; [key: string]: unknown }): MemoryTraceV1;
export function captureMemoryTrace(value: { version: 2; [key: string]: unknown }): MemoryTraceV2;
export function captureMemoryTrace(value: unknown): MemoryTrace;
export function captureMemoryTrace(value: unknown): MemoryTrace {
  const copied = copyJson(value), version = (copied as { version?: unknown })?.version;
  const t = fields(copied, ['version', 'kind', 'qualification', 'statement', 'language', 'semanticKind', 'semantics',
    'validFromDay', 'validToDay', version === 2 ? 'sources' : 'source', 'formationSha256', 'extractionRecipeSha256', 'contributors'],
    ['referenceDigest', ...(version === 2 ? ['segmentStartTurns'] : [])]);
  check((t.version === 1 || t.version === 2) && t.kind === 'memory_trace' && t.qualification === 'MODEL_CLAIMS_NOT_VERIFIED');
  const sources = version === 2 ? captureDialogueRecords(t.sources) : [captureToolRecordRef(t.source)], validFromDay = day(t.validFromDay), validToDay = t.validToDay === null ? null : day(t.validToDay);
  check(validToDay === null || validToDay >= validFromDay);
  let previous = -1;
  const contributors = list(t.contributors, 16, 1).map(value => {
    const c = fields(value, ['itemId', 'op', 'targets', 'spans']), itemId = integer(c.itemId, previous + 1, 15); previous = itemId;
    const targets = list(c.targets, itemId).map(value => integer(value, 0, itemId - 1));
    const op = oneOf(c.op, ['assert', 'change', 'correct'] as const);
    check(new Set(targets).size === targets.length && (op !== 'assert' || targets.length === 0));
    return { itemId, op, targets, spans: list(c.spans, 16, 1).map(value => {
      const s = fields(value, [...(version === 2 ? ['turn'] : []), 'start', 'end', 'quoteSha256']);
      const turn = version === 2 ? integer(s.turn, 0, sources.length - 1) : 0, source = sources[turn]!;
      const start = integer(s.start, 0, source.contentUnits - 1);
      return { ...(version === 2 ? { turn } : {}), start, end: integer(s.end, start + 1, source.contentUnits), quoteSha256: digest(s.quoteSha256) };
    }) };
  });
  return freeze({ version, kind: 'memory_trace', qualification: 'MODEL_CLAIMS_NOT_VERIFIED', statement: bounded(t.statement, 256),
    language: oneOf(t.language, ['zh', 'en', 'ja', 'mixed'] as const),
    semanticKind: oneOf(t.semanticKind, ['fact', 'preference', 'plan', 'inference', 'self', 'episode'] as const),
    semantics: semantic(t.semantics), validFromDay, validToDay,
    ...(version === 2 ? { sources } : { source: sources[0] }),
    ...(t.segmentStartTurns === undefined ? {} : { segmentStartTurns: captureSegmentStarts(t.segmentStartTurns, sources.length) }),
    formationSha256: digest(t.formationSha256),
    extractionRecipeSha256: digest(t.extractionRecipeSha256), contributors,
    ...(t.referenceDigest === undefined ? {} : { referenceDigest: digest(t.referenceDigest) }) }) as MemoryTrace;
}
export function traceProposalFields(trace: MemoryTrace): Pick<Proposal, 'kind' | 'basis' | 'statement' | 'validFrom' | 'validTo'> {
  const t = captureMemoryTrace(trace);
  const kind = t.semanticKind === 'inference' ? 'belief' : t.semanticKind === 'plan' ? 'commitment' : t.semanticKind === 'episode' ? 'episode' : 'claim';
  const validFrom = Date.parse(t.validFromDay + 'T00:00:00.000Z');
  const validTo = t.validToDay === null ? null : Date.parse(t.validToDay + 'T00:00:00.000Z') + 86_400_000;
  check(Number.isSafeInteger(validFrom) && validFrom >= 0 && (validTo === null
    || (Number.isSafeInteger(validTo) && validTo > validFrom && validTo <= 8_640_000_000_000_000)), 'MEMORY_TRACE_TIME_UNSUPPORTED');
  return { kind, basis: kind === 'belief' ? 'inference' : 'observation', statement: t.statement, validFrom, validTo };
}
export function assertTraceProposal(proposal: Proposal, trace: MemoryTrace): void {
  const expected = traceProposalFields(trace);
  check(Object.keys(expected).every(key => proposal[key as keyof typeof expected] === expected[key as keyof typeof expected]));
  check(expected.kind !== 'belief' || expected.validTo !== null);
}
export function capturePerceptualMemorySource(value: { version: 1; [key: string]: unknown }): PerceptualMemorySourceV1;
export function capturePerceptualMemorySource(value: { version: 2; [key: string]: unknown }): PerceptualMemorySourceV2;
export function capturePerceptualMemorySource(value: unknown): PerceptualMemorySource;
export function capturePerceptualMemorySource(value: unknown): PerceptualMemorySource {
  const copied = copyJson(value), version = (copied as { version?: unknown })?.version;
  const s = fields(copied, ['version', 'kind', 'record', 'formationSha256', 'extractionRecipeSha256', 'topology',
    'rejected', 'suppressedItemIds', 'approvedItemIds', 'invalidations', ...(version === 2 ? ['dialogue'] : [])], ['referenceDigest', ...(version === 2 ? ['segmentStartTurns'] : [])]);
  check((version === 1 || version === 2) && s.kind === 'perceptual_memory_source');
  const topology = list(s.topology, 16).map((value, id) => {
    const t = fields(value, ['id', 'op', 'targets']); check(t.id === id);
    const op = oneOf(t.op, ['assert', 'change', 'correct', 'withdraw', 'do_not_remember', 'joke'] as const);
    const targets = list(t.targets, id).map(value => integer(value, 0, id - 1));
    check(new Set(targets).size === targets.length && (op !== 'assert' || targets.length === 0));
    return { id, op, targets };
  });
  const rejected = list(s.rejected, topology.length).map(value => {
    const r = fields(value, ['id', 'path', 'reason']);
    return { id: integer(r.id, 0, topology.length - 1), path: bounded(r.path, 256), reason: bounded(r.reason, 64) };
  });
  check(rejected.every((r, i) => i === 0 || r.id > rejected[i - 1]!.id));
  const rejectedIds = new Set(rejected.map(r => r.id));
  const suppressedItemIds = [...new Set(topology.filter(t => t.op !== 'assert' && t.op !== 'change').flatMap(t => t.targets))].sort((a, b) => a - b);
  check(canonical(s.suppressedItemIds) === canonical(suppressedItemIds));
  const approvedItemIds = list(s.approvedItemIds, 16).map(value => integer(value, 0, topology.length - 1));
  check(approvedItemIds.every((id, index) => (index === 0 || id > approvedItemIds[index - 1]!) && !rejectedIds.has(id)
    && !suppressedItemIds.includes(id) && ['assert', 'change', 'correct'].includes(topology[id]!.op)));
  for (const t of topology) if (t.targets.some(id => rejectedIds.has(id))) check(rejectedIds.has(t.id));
  const targets = new Set<string>();
  const invalidations = list(s.invalidations, 16).map(value => {
    const c = fields(value, ['itemId', 'sourceRef']), itemId = integer(c.itemId, 0, topology.length - 1);
    check(!rejectedIds.has(itemId) && ['correct', 'withdraw', 'do_not_remember', 'joke'].includes(topology[itemId]!.op));
    const r = fields(c.sourceRef, ['id', 'revision']), id = bounded(r.id, 128); check(!targets.has(id)); targets.add(id);
    return { itemId, sourceRef: { id, revision: integer(r.revision, 1) } };
  });
  const dialogue = version === 2 ? (() => {
    const d = fields(s.dialogue, ['recordsSha256', 'count', 'index']), count = integer(d.count, 1, 32);
    return { recordsSha256: digest(d.recordsSha256), count, index: integer(d.index, 0, count - 1) };
  })() : undefined;
  return freeze({ version, kind: 'perceptual_memory_source',
    record: version === 2 ? captureDialogueRecordRef(s.record) : captureToolRecordRef(s.record),
    ...(dialogue === undefined ? {} : { dialogue }),
    ...(s.segmentStartTurns === undefined ? {} : { segmentStartTurns: captureSegmentStarts(s.segmentStartTurns, dialogue!.count) }),
    formationSha256: digest(s.formationSha256), extractionRecipeSha256: digest(s.extractionRecipeSha256),
    topology, rejected, suppressedItemIds, approvedItemIds, invalidations,
    ...(s.referenceDigest === undefined ? {} : { referenceDigest: digest(s.referenceDigest) }) }) as PerceptualMemorySource;
}
export function assertTraceSource(trace: MemoryTrace, source: PerceptualMemorySource): void {
  check(trace.version === source.version);
  if (trace.version === 1 && source.version === 1) check(canonical(trace.source) === canonical(source.record));
  else if (trace.version === 2 && source.version === 2) check(trace.sources.length === source.dialogue.count
    && canonical(trace.segmentStartTurns ?? []) === canonical(source.segmentStartTurns ?? [])
    && traceDigest(trace.sources) === source.dialogue.recordsSha256
    && canonical(trace.sources[source.dialogue.index]) === canonical(source.record));
  check(trace.referenceDigest === source.referenceDigest && trace.formationSha256 === source.formationSha256
    && trace.extractionRecipeSha256 === source.extractionRecipeSha256 && source.approvedItemIds.includes(trace.contributors[0]!.itemId));
  for (const c of trace.contributors) {
    check(!source.rejected.some(r => r.id === c.itemId) && !source.suppressedItemIds.includes(c.itemId)
      && canonical(source.topology[c.itemId]) === canonical({ id: c.itemId, op: c.op, targets: c.targets }));
  }
}
export function perceptualSourceEvidence(source: PerceptualMemorySource): Evidence {
  const traceSource = capturePerceptualMemorySource(source);
  return freeze({ speakerId: traceSource.record.bodyId, speakerRole: 'sensor', mode: 'observation',
    selectedText: PERCEPTUAL_MEMORY_SOURCE_MARKER, occurredAt: null, traceSource });
}
/** Optional extension validation on the original snapshot, with no extra tables or persistence owner. */
export function validateMemoryTraceImage(db: DatabaseSync): void {
  // JSON escape spelling does not change a key's identity. Inspect parsed top-level keys.
  for (const row of db.prepare('SELECT id,type,body,valid_from,valid_to FROM nodes WHERE body IS NOT NULL').iterate()) {
    check(typeof row.body === 'string' && Buffer.byteLength(row.body, 'utf8') <= 262_144, 'MEMORY_TRACE_CORRUPT');
    let body: Record<string, unknown>;
    try { body = JSON.parse(row.body as string) as Record<string, unknown>; } catch { throw new Error('MEMORY_TRACE_CORRUPT'); }
    if (Object.hasOwn(body, 'traceSource')) {
      const source = capturePerceptualMemorySource(body.traceSource);
      check(row.type === 'event' && canonical(body) === canonical(perceptualSourceEvidence(source)), 'MEMORY_TRACE_CORRUPT');
      const outputs = db.prepare(`SELECT r.output_index,n.status,n.body FROM dependencies d
        JOIN memory_batch_results r ON r.memory_id=d.child_id JOIN nodes n ON n.id=r.memory_id
        WHERE d.parent_id=? ORDER BY r.output_index`).all(row.id as string);
      check(canonical(outputs.map(r => r.output_index)) === canonical(source.approvedItemIds), 'MEMORY_TRACE_CORRUPT');
      for (const output of outputs) if (output.status === 'active') {
        check(typeof output.body === 'string', 'MEMORY_TRACE_CORRUPT');
        const proposal = JSON.parse(output.body as string) as Proposal;
        const trace = captureMemoryTrace(proposal.trace); assertTraceProposal(proposal, trace); assertTraceSource(trace, source);
        check(trace.contributors[0]!.itemId === output.output_index, 'MEMORY_TRACE_CORRUPT');
      }
    }
    if (Object.hasOwn(body, 'trace')) {
      const trace = captureMemoryTrace(body.trace); assertTraceProposal(body as Proposal, trace);
      check(row.type === 'memory' && body.validFrom === row.valid_from && body.validTo === row.valid_to, 'MEMORY_TRACE_CORRUPT');
      const parents = db.prepare('SELECT n.body,n.revision,d.parent_revision FROM dependencies d JOIN nodes n ON n.id=d.parent_id WHERE d.child_id=?').all(row.id as string);
      check(parents.length === memoryTraceRecords(trace).length, 'MEMORY_TRACE_CORRUPT');
      const indices = new Set<number>();
      for (const parent of parents) {
        check(parent.revision === parent.parent_revision && typeof parent.body === 'string', 'MEMORY_TRACE_CORRUPT');
        const source = capturePerceptualMemorySource((JSON.parse(parent.body as string) as Evidence).traceSource);
        assertTraceSource(trace, source);
        const index = source.version === 1 ? 0 : source.dialogue.index;
        check(!indices.has(index), 'MEMORY_TRACE_CORRUPT'); indices.add(index);
      }
    }
  }
}
function uniqueSpan(statement: string, value: string | null): FactSpan | null {
  if (value === null) return null;
  const start = statement.indexOf(value);
  return start < 0 || statement.indexOf(value, start + 1) !== -1 ? null : [start, start + value.length];
}
/** Compatibility coordinates refer ONLY to the processed statement. No percept text is recovered.
 * observedAt is Core's known receipt time, not event time or later memory publication time.
 * Local mention IDs are unresolved claims, never global entity identities or lookup authority. */
export function memoryTraceFactRow(record: Frozen<MemoryRecord>): FactExtractionRow {
  const trace = captureMemoryTrace(record.trace); assertTraceProposal(record, trace);
  const statement = trace.statement, s = trace.semantics, whole: FactSpan = [0, statement.length];
  const memory = { memoryId: record.id, revision: record.revision, rootEventRefs: record.sourceRefs.map(r => ({ ...r })),
    originalText: statement, language: trace.language, observedAt: memoryTraceAcquiredAt(trace),
    validFrom: record.validFrom, validTo: record.validTo, revoked: false };
  const missing = (reason: string): FactExtractionRow => freeze({ memory, status: 'INCOMPLETE', reason, facts: [], mentions: [], claims: 'MODEL_CLAIMS_NOT_AUTHENTICATED' });
  if (s.relation === null || s.relation.length > 64 || s.polarity === 'unknown' || s.modality === 'unknown') return missing('UNRESOLVED_TRACE_SEMANTICS');
  if ((s.subject?.text.length ?? 0) > 96 || (s.value?.kind === 'entity' && s.value.text.length > 96)
    || (s.value?.unit?.length ?? 0) > 32 || (s.value?.unit !== null && s.value !== null && s.value.kind !== 'number')) return missing('TRACE_LEGACY_SHAPE_UNRESOLVED');
  const subjectSpan = uniqueSpan(statement, s.subject?.text ?? null), valueSpan = uniqueSpan(statement, s.value?.text ?? null);
  if ((s.subject !== null && subjectSpan === null) || (s.value !== null && valueSpan === null)) return missing('TRACE_STATEMENT_SPAN_UNRESOLVED');
  if (s.value?.kind === 'number' && (!/^-?(?:0|[1-9][0-9]*)(?:\.[0-9]*[1-9])?$/.test(s.value.text)
    || s.value.text === '-0' || !Number.isFinite(Number(s.value.text)))) return missing('TRACE_NUMBER_UNRESOLVED');
  if (s.value?.kind === 'boolean' && !['true', 'false'].includes(s.value.text)) return missing('TRACE_BOOLEAN_UNRESOLVED');
  const mentions: GroundedMention[] = [];
  if (s.subject !== null && subjectSpan !== null) mentions.push({ id: 'subject', span: subjectSpan, context: whole,
    kind: s.subject.kind, entityType: 'unknown', canonical: s.subject.text, identity: null, unresolved: true });
  if (s.value?.kind === 'entity' && valueSpan !== null) mentions.push({ id: 'value', span: valueSpan, context: whole,
    kind: 'description', entityType: 'unknown', canonical: s.value.text, identity: null, unresolved: true });
  // Only dates actually present in the processed statement ground the older time-span contract.
  const startSpan = uniqueSpan(statement, trace.validFromDay), endSpan = uniqueSpan(statement, trace.validToDay);
  const timeSpan: FactSpan | null = startSpan === null || (trace.validToDay !== null && endSpan === null) ? null
    : [Math.min(startSpan[0], endSpan?.[0] ?? startSpan[0]), Math.max(startSpan[1], endSpan?.[1] ?? startSpan[1])];
  const time: GroundedFact['time'] = timeSpan === null ? { kind: 'unresolved', start: null, end: null, span: null }
    : { kind: 'explicit', start: new Date(record.validFrom!).toISOString(),
      end: record.validTo === null ? null : new Date(record.validTo).toISOString(), span: timeSpan };
  const fact: GroundedFact = { id: 'fact', span: whole, subject: mentions.some(m => m.id === 'subject') ? 'subject' : null,
    relation: s.relation, value: s.value === null ? { kind: 'none', value: null, unit: null, mention: null, span: null }
      : { kind: s.value.kind, value: s.value.kind === 'entity' ? null : s.value.text, unit: s.value.unit,
        mention: s.value.kind === 'entity' ? 'value' : null, span: valueSpan },
    polarity: s.polarity, modality: s.modality, time,
    unresolved: ['subject', ...(time.kind === 'unresolved' || time.end === null ? ['time'] : [])] };
  return freeze({ memory, status: 'COMPLETE', reason: null, facts: [fact], mentions, claims: 'MODEL_CLAIMS_NOT_AUTHENTICATED' });
}