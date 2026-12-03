import { types } from 'node:util';
import type { MemoryRecord, Proposal, RunTicket, SourceRef } from './contracts.ts';
import type { Frozen } from './curation-types.ts';
import { createMemoryFormation, projectFormationPublication } from './memory-formation.ts';
import type { FormationExtractionRequest, FormationItemRejection, FormationItemTopology, FormationLanguage, MemoryFormationConfig } from './memory-formation.ts';
import { readPerceptualMemoryInput } from './perceptual-cycle.ts';
import type { PerceptualCycle } from './perceptual-cycle.ts';
import { assertTraceProposal, captureMemoryTrace, capturePerceptualMemorySource, perceptualMemoryNativeKey,
  traceDigest, traceProposalFields, traceTextDigest } from './memory-trace.ts';
import type { MemoryTraceV1 as MemoryTrace, PerceptualMemoryInvalidation, PerceptualMemoryReceipt, ToolRecordRef } from './memory-trace.ts';
import { MemoryStore } from './store.ts';
import { canonical, copyJson, digest, fields, integer, list, oneOf, text } from './wf1-json.ts';
import { fail, refs } from './validation.ts';

export type PerceptualMemoryCandidate = Readonly<{
  status: 'FORMED_NOT_PUBLISHED'; candidateSha256: string; record: ToolRecordRef;
  formationSha256: string; extractionRecipeSha256: string; referenceDigest?: string;
  topology: readonly FormationItemTopology[]; rejected: readonly FormationItemRejection[]; suppressedItemIds: readonly number[];
  targetSourceRefs: readonly Readonly<SourceRef>[];
  memories: readonly Readonly<{ itemId: number; contributorIds: readonly number[]; trace: MemoryTrace;
    eligibility: 'ELIGIBLE' | 'EXCLUDED'; exclusionReason: string | null }>[];
  controls: readonly Readonly<{ itemId: number; op: 'correct' | 'withdraw' | 'do_not_remember' | 'joke' }>[];
  invocations: Readonly<{ raw: number; embedding: number }>;
}>;
/** Trusted serving owner for this formation. The witness expires on a generation change,
 * including a return to the same weights. It never comes from the model's response. */
export type TraceProducer = Readonly<{ referenceDigest: string; current(): boolean }>;
export type PerceptualMemoryFormationConfig = Readonly<{
  bindTraceProducer?(run: RunTicket): TraceProducer | null;
  cycle: PerceptualCycle; store: MemoryStore; run: RunTicket; formation: MemoryFormationConfig;
  permissions: Readonly<{ transientRawText: boolean; publish: boolean; invalidate: boolean; recall: boolean }>;
}>;
export type PerceptualMemoryApproval = PerceptualMemoryReceipt | Readonly<{
  status: 'NO_CHANGE'; candidateSha256: string;
}>;
export type PerceptualMemoryFormation = Readonly<{
  form(input: Readonly<{ historyIndex: number; requestId: string; language: FormationLanguage; date: string;
    targetSourceRefs: readonly Readonly<SourceRef>[]; signal: AbortSignal }>): Promise<PerceptualMemoryCandidate | Readonly<{
      status: 'INCOMPLETE'; reason: string; invocations: Readonly<{ raw: number; embedding: number }> }>>;
  approve(input: Readonly<{ candidateSha256: string; itemIds: readonly number[];
    invalidations: readonly PerceptualMemoryInvalidation[] }>): PerceptualMemoryApproval;
  discard(input: Readonly<{ candidateSha256: string }>): void;
  recall(input: Readonly<{ query: string; limit: number }>): readonly Frozen<MemoryRecord>[];
  close(): void;
}>;
const native = MemoryStore.prototype;
const throwIfAborted = AbortSignal.prototype.throwIfAborted;
function frozen<T>(value: T): T {
  if (value !== null && typeof value === 'object') { for (const child of Object.values(value)) frozen(child); Object.freeze(value); }
  return value;
}
function referenceList(value: unknown): SourceRef[] {
  const input = list(value, 16);
  if (input.length === 0) return [];
  return refs(input.map(value => fields(value, ['id', 'revision']) as SourceRef));
}
/** One explicitly selected native percept -> original structured formation -> explicit atomic Store
 * publication. No Host, scheduler, media access, new persistence ledger or model-quality claim.
 * Raw strings and original observations stay local to form(); only processed candidates survive it. */
export function createPerceptualMemoryFormation(config: PerceptualMemoryFormationConfig): PerceptualMemoryFormation {
  const c = fields(config, ['cycle', 'store', 'run', 'formation', 'permissions'], ['bindTraceProducer']);
  const bindProducer = config.bindTraceProducer?.bind(config);
  const p = fields(copyJson(c.permissions), ['transientRawText', 'publish', 'invalidate', 'recall']);
  for (const v of Object.values(p)) if (typeof v !== 'boolean') fail('PERCEPTUAL_MEMORY_PERMISSION');
  const permissions = frozen(p as unknown as PerceptualMemoryFormationConfig['permissions']);
  const run = frozen(copyJson(c.run) as unknown as RunTicket);
  fields(run, ['id', 'generation', 'consentRevision', 'runtimeEpoch', 'artifactId']);
  const store = c.store as MemoryStore, cycle = c.cycle as PerceptualCycle;
  const fc = c.formation as MemoryFormationConfig;
  // The new native entry is explicitly admitted to this recipe. The original formation defaults do not change.
  if (fc.semanticMode !== 'subject-relation-v1' || fc.structuredOutput !== 'json-schema-v1' || fc.onDiagnostic !== undefined)
    fail('PERCEPTUAL_SEMANTIC_RECIPE_REQUIRED');
  const externalGate = fc.validateBeforeSend.bind(fc);
  const policy = {
    evidenceMode: fc.evidenceMode === undefined ? 'quote-v1' : fc.evidenceMode,
    itemPolicy: fc.itemPolicy === undefined ? 'reject-invalid-v1' : fc.itemPolicy,
  } as const;
  const extractionRequest: FormationExtractionRequest = frozen({ model: fc.rawConfig.model,
    maxTokens: fc.rawConfig.maxTokens ?? 1024,
    ...(fc.rawConfig.requestRecipe === undefined ? {} : { requestRecipe: { ...fc.rawConfig.requestRecipe } }),
    structuredOutput: fc.structuredOutput, semanticMode: fc.semanticMode,
    ...policy,
    ...(fc.phaseBudgets === undefined ? {} : { phaseBudgets: copyJson(fc.phaseBudgets) as unknown as NonNullable<FormationExtractionRequest['phaseBudgets']> }) });
  let closed = false, busy = false, activeRecord: ToolRecordRef | null = null;
  let activeProducer: TraceProducer | null = null;
  let pending: { candidate: PerceptualMemoryCandidate; signal: AbortSignal; producer: TraceProducer | null } | null = null;
  const attempted = new Set<string>();
  function current(): void {
    if (closed) fail('PERCEPTUAL_MEMORY_CLOSED');
    native.validateRun.call(store, run);
    if (closed) fail('PERCEPTUAL_MEMORY_CLOSED');
  }
  function selected(record: ToolRecordRef, producer = activeProducer): void {
    if (producer !== null && !producer.current()) fail('PERCEPTUAL_MEMORY_MODEL_CHANGED');
    current();
    const original = readPerceptualMemoryInput(cycle, record.historyIndex);
    if (original === null || canonical(original.record) !== canonical(record)) fail('PERCEPTUAL_MEMORY_SOURCE_CHANGED');
    if (native.readPerceptualMemoryReceipt.call(store, run, record) !== null) fail('PERCEPTUAL_ALREADY_CONSUMED');
    current();
  }
  const engine = createMemoryFormation({ ...fc, ...policy, validateBeforeSend(call) {
    if (!permissions.transientRawText || activeRecord === null) return false;
    try { selected(activeRecord); const granted = externalGate(call); selected(activeRecord); return granted; }
    catch { return false; }
  } });
  return Object.freeze({
    async form(input: Parameters<PerceptualMemoryFormation['form']>[0]) {
      if (busy || pending !== null) fail('PERCEPTUAL_MEMORY_BUSY');
      if (!permissions.transientRawText) fail('PERCEPTUAL_MEMORY_PERMISSION');
      const i = fields(input, ['historyIndex', 'requestId', 'language', 'date', 'targetSourceRefs', 'signal']);
      const captured = copyJson({ historyIndex: i.historyIndex, requestId: i.requestId, language: i.language,
        date: i.date, targetSourceRefs: i.targetSourceRefs }) as Record<string, unknown>;
      const historyIndex = integer(captured.historyIndex, 0), requestId = text(captured.requestId, 128);
      const language = oneOf(captured.language, ['zh', 'en', 'ja', 'mixed'] as const), date = text(captured.date, 10);
      const targetSourceRefs = referenceList(captured.targetSourceRefs), signal = i.signal as AbortSignal;
      if (types.isProxy(signal) || Object.getPrototypeOf(signal) !== AbortSignal.prototype) fail('INVALID_INPUT');
      if (targetSourceRefs.length > 0 && !permissions.invalidate) fail('PERCEPTUAL_MEMORY_PERMISSION');
      throwIfAborted.call(signal); current();
      const original = readPerceptualMemoryInput(cycle, historyIndex);
      if (original === null) fail('PERCEPTUAL_MEMORY_NOT_KNOWN');
      selected(original.record);
      const once = perceptualMemoryNativeKey(original.record);
      if (attempted.has(once)) fail('PERCEPTUAL_FORM_ALREADY_ATTEMPTED');
      if (attempted.size >= 16) fail('PERCEPTUAL_MEMORY_ATTEMPT_LIMIT');
      attempted.add(once); activeRecord = original.record; busy = true;
      try {
        if (bindProducer) {
          const bound = bindProducer(run);
          if (!bound) fail('PERCEPTUAL_MEMORY_MODEL_UNAVAILABLE');
          const witness = fields(bound, ['referenceDigest', 'current']);
          const version = digest(witness.referenceDigest), current = bound.current.bind(bound);
          // Once a serving generation is lost it cannot be restored for this candidate.
          let valid = true;
          activeProducer = { referenceDigest: version, current() {
            if (valid) {
              try { valid = current() === true; } catch { valid = false; }
            }
            return valid;
          } };
          selected(original.record);
        }
        const identity = activeProducer === null ? {} : { referenceDigest: activeProducer.referenceDigest };
        const dialogue = { dialogueId: 'percept-' + once, lang: language, date,
          turns: [{ lang: language, speaker: original.speaker ?? 'partner', text: original.content }] as const };
        const result = await engine.form({ dialogue, requestId, signal });
        throwIfAborted.call(signal); selected(original.record);
        const invocations = { raw: result.receipts.rawInvocations, embedding: result.receipts.encodeInvocations };
        if (result.status !== 'COMPLETE') return frozen({ status: 'INCOMPLETE' as const, reason: result.reason, invocations });
        // This consistency projection binds the actual extraction phase, including its schema and effort.
        // The COMPLETE string and observed raw HTTP bodies are discarded with this stack frame.
        const projected = projectFormationPublication({ dialogue, completeUtf8: JSON.stringify(result), extractionRequest });
        const first = result.receipts.calls[0]; if (first === undefined) fail('FORMATION_RECEIPT_UNAVAILABLE');
        const extractionRecipeSha256 = first.plannedBodySha256;
        const projectedItems = projected.items; if (projectedItems === undefined) fail('PERCEPTUAL_SEMANTIC_RECIPE_REQUIRED');
        const topology = projected.validation?.topology ?? projectedItems.map(({ id, op, targets }) => ({ id, op, targets }));
        const rejected = projected.validation?.rejected ?? [];
        const suppressedItemIds = [...new Set(topology.filter(t => t.op !== 'assert' && t.op !== 'change').flatMap(t => t.targets))].sort((a, b) => a - b);
        const memories = projected.output.memories.map((memory, outputIndex) => {
          const contributors = projected.contributors[outputIndex]!;
          if (contributors.length === 0 || contributors.some(item => item.semantics === undefined)) fail('PERCEPTUAL_SEMANTIC_RECIPE_REQUIRED');
          const trace = captureMemoryTrace({ version: 1, kind: 'memory_trace', qualification: 'MODEL_CLAIMS_NOT_VERIFIED',
            statement: memory.statement, language, semanticKind: memory.kind, semantics: contributors[0]!.semantics,
            validFromDay: memory.validFrom, validToDay: memory.validTo, source: original.record,
            ...identity, formationSha256: projected.formationSha256, extractionRecipeSha256,
            contributors: contributors.map(item => ({ itemId: item.id, op: item.op, targets: item.targets,
              spans: item.evidence.map(span => {
                if (span.turn !== 0) fail('FORMATION_EVIDENCE_OUTSIDE_SELECTION');
                return { start: span.start, end: span.end, quoteSha256: traceTextDigest(original.content.slice(span.start, span.end)) };
              }) })) });
          let exclusionReason: string | null = memory.conflicts.length > 0 ? 'UNRESOLVED_PRIOR_CONFLICT' : null;
          try { assertTraceProposal(traceProposalFields(trace), trace); } catch { exclusionReason ??= 'NATIVE_PROPOSAL_UNSUPPORTED'; }
          return { itemId: contributors[0]!.id, contributorIds: contributors.map(item => item.id), trace,
            eligibility: exclusionReason === null ? 'ELIGIBLE' as const : 'EXCLUDED' as const, exclusionReason };
        });
        const controls = projectedItems.filter(item => ['correct', 'withdraw', 'do_not_remember', 'joke'].includes(item.op))
          .map(item => ({ itemId: item.id, op: item.op as 'correct' | 'withdraw' | 'do_not_remember' | 'joke' }));
        const body = frozen({ status: 'FORMED_NOT_PUBLISHED' as const, record: original.record,
          ...identity, formationSha256: projected.formationSha256, extractionRecipeSha256, topology, rejected, suppressedItemIds,
          targetSourceRefs, memories, controls, invocations });
        const candidate = frozen({ ...body, candidateSha256: traceDigest(body) });
        throwIfAborted.call(signal); selected(original.record);
        pending = { candidate, signal, producer: activeProducer }; return candidate;
      } finally { activeProducer = null; activeRecord = null; busy = false; }
    },
    approve(input: Parameters<PerceptualMemoryFormation['approve']>[0]): PerceptualMemoryApproval {
      if (busy) fail('PERCEPTUAL_MEMORY_BUSY');
      if (!permissions.publish) fail('PERCEPTUAL_MEMORY_PERMISSION');
      const i = fields(copyJson(input), ['candidateSha256', 'itemIds', 'invalidations']);
      const saved = pending;
      if (saved === null || i.candidateSha256 !== saved.candidate.candidateSha256) fail('FORMATION_APPROVAL_MISMATCH');
      const { candidate, signal } = saved, itemIds = list(i.itemIds, 16).map(value => integer(value, 0, 15));
      if (!itemIds.every((id, index) => index === 0 || id > itemIds[index - 1]!)) fail('FORMATION_APPROVAL_MISMATCH');
      const items = itemIds.map(itemId => {
        const memory = candidate.memories.find(item => item.itemId === itemId);
        if (memory === undefined || memory.eligibility !== 'ELIGIBLE') fail('FORMATION_APPROVAL_MISMATCH');
        const proposal: Proposal & { trace: MemoryTrace } = { ...traceProposalFields(memory.trace), trace: memory.trace };
        return { itemId, proposal };
      });
      const invalidations = list(i.invalidations, 16).map(value => {
        const c = fields(value, ['itemId', 'sourceRef']), itemId = integer(c.itemId, 0, 15), sourceRef = referenceList([c.sourceRef])[0]!;
        if (!permissions.invalidate || !candidate.controls.some(control => control.itemId === itemId)
          || !candidate.targetSourceRefs.some(ref => canonical(ref) === canonical(sourceRef))) fail('FORMATION_APPROVAL_MISMATCH');
        return { itemId, sourceRef };
      });
      if (items.length === 0 && invalidations.length === 0) {
        // RAM-only release: no publication, source-validity claim or refund of the form attempt.
        pending = null;
        return frozen({ status: 'NO_CHANGE', candidateSha256: candidate.candidateSha256 });
      }
      if (items.length && !saved.producer) fail('PERCEPTUAL_MEMORY_MODEL_REFERENCE_REQUIRED');
      const source = capturePerceptualMemorySource({ version: 1, kind: 'perceptual_memory_source', record: candidate.record,
        ...(saved.producer === null ? {} : { referenceDigest: saved.producer.referenceDigest }),
        formationSha256: candidate.formationSha256, extractionRecipeSha256: candidate.extractionRecipeSha256,
        topology: candidate.topology, rejected: candidate.rejected, suppressedItemIds: candidate.suppressedItemIds,
        approvedItemIds: itemIds, invalidations });
      throwIfAborted.call(signal); selected(candidate.record, saved.producer);
      // Consume this RAM approval before entering persistence. A throw may mean UNKNOWN; never auto-replay it.
      pending = null; busy = true;
      try { return native.publishApprovedPerceptualMemories.call(store, run, { source, items }); }
      finally { busy = false; }
    },
    discard(input: Parameters<PerceptualMemoryFormation['discard']>[0]): void {
      if (busy) fail('PERCEPTUAL_MEMORY_BUSY');
      if (closed) fail('PERCEPTUAL_MEMORY_CLOSED');
      const i = fields(copyJson(input), ['candidateSha256']);
      if (pending === null || i.candidateSha256 !== pending.candidate.candidateSha256) fail('FORMATION_APPROVAL_MISMATCH');
      // An aborted or stale candidate may be discarded; attempted remains consumed.
      pending = null;
    },
    recall(input: Parameters<PerceptualMemoryFormation['recall']>[0]): readonly Frozen<MemoryRecord>[] {
      if (!permissions.recall) fail('PERCEPTUAL_MEMORY_PERMISSION');
      const i = fields(copyJson(input), ['query', 'limit']), query = text(i.query, 1024), limit = integer(i.limit, 1, 20);
      current();
      const found = native.search.call(store, run, query, limit);
      const snapshot = native.retrievalSnapshotForRun.call(store, run, found.map(({ id, revision }) => ({ id, revision })));
      current(); return frozen(snapshot.selected.map(item => item.memory));
    },
    close() { closed = true; pending = null; activeRecord = null; },
  });
}
