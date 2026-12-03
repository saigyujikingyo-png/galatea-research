import { types } from 'node:util';
import type { ApprovedMemoryBatch, Job, MemoryBatchReceipt, RunTicket, SourceRef } from './contracts.ts';
import { MemoryStore } from './store.ts';
import { projectFormationPublication } from './memory-formation.ts';
import type { FormationDialogue, FormationExtractionRequest } from './memory-formation.ts';
import { copyJson, fields, integer, digest } from './wf1-json.ts';
import { fail, proposal, refs } from './validation.ts';

export type ApprovedFormationPublication = Readonly<{
  selected: Readonly<{ source: string; eventKey: string; ref: SourceRef; turnIndex: number }>;
  dialogue: FormationDialogue; completeUtf8: string; extractionRequest: FormationExtractionRequest;
  approved: ApprovedMemoryBatch;
}>;
const { selectedEventForRun, scope, beginSelectedMemoryBatch, claimLease, validateMemoryJobLease,
  publishApprovedMemoryBatch, readSelectedMemoryBatch, abandonJob } = MemoryStore.prototype;
const throwIfAborted = AbortSignal.prototype.throwIfAborted;

/** Publish an explicitly approved new-facts subset through the original selected once slot.
 * COMPLETE and recipe checks bind content, not model execution or semantic truth. Other turns
 * are context only; all contributing evidence must be in the one selected native event.
 * No model, old single-extraction slot, retry, grant, or launcher wiring is performed here. */
export function publishApprovedFormationMemories(store: MemoryStore, run: RunTicket,
  input: ApprovedFormationPublication, signal = new AbortController().signal): MemoryBatchReceipt {
  const raw = fields(input, ['selected', 'dialogue', 'completeUtf8', 'extractionRequest', 'approved']);
  // Capture every data input before the first Store/clock callback; never invoke caller getters.
  const captured = copyJson({ run, selected: raw.selected, dialogue: raw.dialogue, approved: raw.approved }) as unknown as {
    run: RunTicket; selected: ApprovedFormationPublication['selected']; dialogue: FormationDialogue; approved: ApprovedMemoryBatch;
  };
  const projected = projectFormationPublication({ dialogue: captured.dialogue, completeUtf8: raw.completeUtf8 as string,
    extractionRequest: raw.extractionRequest as FormationExtractionRequest });
  const ticket = captured.run, selected = captured.selected, approved = captured.approved;
  fields(ticket, ['id', 'generation', 'consentRevision', 'runtimeEpoch', 'artifactId']);
  fields(selected, ['source', 'eventKey', 'ref', 'turnIndex']); fields(selected.ref, ['id', 'revision']);
  const ref = refs([selected.ref])[0]!, turn = integer(selected.turnIndex, 0, projected.dialogue.turns.length - 1);
  fields(approved, ['operation', 'formationSha256', 'items']);
  if (approved.operation !== 'save_new' || digest(approved.formationSha256) !== projected.formationSha256) fail('FORMATION_SNAPSHOT_MISMATCH');
  if (!Array.isArray(approved.items) || approved.items.length < 1 || approved.items.length > 16) fail('FORMATION_APPROVAL_MISMATCH');
  let previous = -1;
  for (const entry of approved.items) {
    fields(entry, ['outputIndex', 'proposal']);
    const index = integer(entry.outputIndex, previous + 1, projected.output.memories.length - 1); previous = index;
    fields(entry.proposal, ['kind', 'basis', 'statement', 'validFrom', 'validTo']);
    const p = proposal(entry.proposal), memory = projected.output.memories[index]!, contributors = projected.contributors[index]!;
    if (p.statement !== memory.statement) fail('FORMATION_APPROVAL_MISMATCH');
    if (p.kind !== 'claim' || !['self_report', 'observation'].includes(p.basis) || p.validFrom !== null || p.validTo !== null
      || memory.kind !== 'fact' || memory.validFrom !== projected.dialogue.date || memory.validTo !== null || memory.conflicts.length !== 0
      || contributors.some(item => item.op !== 'assert' || item.targets.length !== 0
        || projected.relations.some(relation => relation.itemId === item.id))) fail('FORMATION_UNSUPPORTED_SAVE_NEW');
    if (contributors.some(item => item.evidence.some(span => span.turn !== turn))) fail('FORMATION_EVIDENCE_OUTSIDE_SELECTION');
  }
  if (types.isProxy(signal) || Object.getPrototypeOf(signal) !== AbortSignal.prototype) fail('INVALID_INPUT');
  const active = (): void => { throwIfAborted.call(signal); };
  const selectedCurrent = (): void => {
    active();
    const current = selectedEventForRun.call(store, ticket, { source: selected.source, eventKey: selected.eventKey });
    if (!current || current.ref.id !== ref.id || current.ref.revision !== ref.revision
      || current.evidence.selectedText !== projected.dialogue.turns[turn]!.text) fail('FORMATION_SELECTED_EVENT_MISMATCH');
    const evidence = current.evidence;
    if ((evidence.mode !== 'self_report' && evidence.mode !== 'observation')
      || (evidence.mode === 'self_report' && (evidence.speakerRole !== 'subject' || evidence.speakerId !== scope.call(store, ticket.id).subjectId))
      || approved.items.some(item => item.proposal.basis !== evidence.mode)) fail('FORMATION_SOURCE_BASIS_MISMATCH');
    active();
  };
  selectedCurrent();
  let job: Job | undefined, token: string | undefined, publishEntered = false;
  try {
    job = beginSelectedMemoryBatch.call(store, ticket, ref, approved).job;
    active();
    token = claimLease.call(store, ticket, job.id).token;
    validateMemoryJobLease.call(store, job, token);
    selectedCurrent();
    publishEntered = true;
    const published = publishApprovedMemoryBatch.call(store, ticket, job.id, token, approved);
    active();
    // A late denial never means zero effects. Read through the original native source/run gate.
    const current = readSelectedMemoryBatch.call(store, ticket, ref);
    if (!current || current.batchSha256 !== published.batchSha256) fail('FORMATION_RECEIPT_UNAVAILABLE');
    active();
    return current;
  } catch (error) {
    // Only terminate our own pre-publication pending job. Once publication is entered,
    // preserve UNKNOWN/poison and the original authority's reconciliation/readback path.
    if (job && !publishEntered) { try { abandonJob.call(store, job, token); } catch { /* preserve the original failure */ } }
    throw error;
  }
}
