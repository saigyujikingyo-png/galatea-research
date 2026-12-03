import type { Epoch, Job, Receipt, RunTicket } from './contracts.ts';
import type { MemoryStore } from './store.ts';
import type { TrainingJournal } from './training-journal.ts';
import { TJ_LIMITS, tjCounter, tjId, TrainingJournalError } from './training-journal-format.ts';
import type { AttemptProjection, TrainingEvent } from './training-journal-format.ts';
import { CoreError, refs, text } from './validation.ts';

type ArtifactIdentity = Pick<AttemptProjection, 'runId' | 'attemptId' | 'runnerId' | 'sequence'> & {
  job: Job;
  receipt: Receipt;
  manifest: Parameters<MemoryStore['registerArtifact']>[3];
  expectedIntent?: Partial<Pick<Extract<TrainingEvent, { kind: 'INTENT' }>['data'],
    'requestDigest' | 'datasetDigest' | 'modelDigest'>> | null;
};
type Request = {
  candidate: ArtifactIdentity;
  parent: ArtifactIdentity | null;
  evaluation: { eventId: string; policyDigest: string };
  expectedRun: RunTicket;
};
type Code = 'INVALID_REQUEST' | 'STALE_SCOPE' | 'STALE_CONSENT' | 'STALE_RUN' | 'STALE_SOURCE' | 'ARTIFACT_NOT_ACTIVE' |
  'LEARNING_NOT_ALLOWED' | 'CURRENT_STATE_UNAVAILABLE' | 'JOURNAL_UNAVAILABLE' |
  'JOURNAL_INCOMPLETE' | 'JOURNAL_CHANGED' | 'ATTEMPT_NOT_FOUND' |
  'ATTEMPT_IDENTITY_MISMATCH' | 'INTENT_IDENTITY_MISMATCH' | 'INTENT_IDENTITY_UNCONFIRMED' |
  'ATTEMPT_CHANGED' | 'TRAINING_NOT_COMPLETED' |
  'TRAINING_UNKNOWN' | 'ARTIFACT_NOT_RECORDED' | 'ARTIFACT_REVOKED' |
  'PARENT_MISMATCH' | 'SOURCE_LINEAGE_MISMATCH' | 'ANNOTATED_ATTEMPT' |
  'RELOAD_MISSING' | 'RELOAD_FAILED' | 'RELOAD_UNKNOWN' | 'EVALUATION_MISSING' |
  'EVALUATION_MISMATCH' | 'EVALUATION_SUPERSEDED' | 'EVALUATION_FAILED' |
  'EVALUATION_UNKNOWN' | 'ACTIVATION_ALREADY_RECORDED' | 'ACTIVATION_UNKNOWN' |
  'ALREADY_ACTIVE' | 'TRUSTED_BINDINGS_REQUIRED';
type Inspection = Readonly<{
  review: 'REJECTED' | 'UNCONFIRMED' | 'REVIEWABLE_DECLARATIONS';
  admission: 'REJECTED' | 'UNCONFIRMED';
  code: Code;
  assurance: 'NOT_AUTHENTICATED';
  activation: 'NOT_PERFORMED';
}>;

function result(review: Inspection['review'], code: Code): Inspection {
  return Object.freeze({ review, admission: review === 'REJECTED' ? 'REJECTED' : 'UNCONFIRMED',
    code, assurance: 'NOT_AUTHENTICATED', activation: 'NOT_PERFORMED' });
}
const rejected = (code: Code) => result('REJECTED', code);
const unconfirmed = (code: Code) => result('UNCONFIRMED', code);
const sameEpoch = (a: Epoch, b: Epoch) =>
  a.id === b.id && a.generation === b.generation && a.consentRevision === b.consentRevision;

function copyEpoch(value: Epoch): Epoch {
  text(value.id, 128);
  for (const n of [value.generation, value.consentRevision])
    if (!Number.isSafeInteger(n) || n < 0) throw new Error('INVALID_REQUEST');
  return { id: value.id, generation: value.generation, consentRevision: value.consentRevision };
}
function digest(value: string): string {
  if (typeof value !== 'string' || !/^[a-f0-9]{64}$/.test(value)) throw new Error('INVALID_REQUEST');
  return value;
}
function copyIdentity(value: ArtifactIdentity): ArtifactIdentity {
  tjId(value.runId); tjId(value.attemptId); tjId(value.runnerId); tjCounter(value.sequence);
  tjId(value.job.id); text(value.receipt.id, 128); text(value.manifest.implementation, 256);
  if (!['active', 'revoked'].includes(value.receipt.currentStatus) ||
      !Array.isArray(value.job.sourceRefs) || value.job.sourceRefs.length < 1 || value.job.sourceRefs.length > 256)
    throw new Error('INVALID_REQUEST');
  const sourceRefs = value.job.sourceRefs.map(ref => refs([ref])[0]!);
  if (new Set(sourceRefs.map(ref => ref.id)).size !== sourceRefs.length) throw new Error('INVALID_REQUEST');
  const expectedIntent: NonNullable<ArtifactIdentity['expectedIntent']> = {};
  if (value.expectedIntent?.requestDigest !== undefined) expectedIntent.requestDigest = digest(value.expectedIntent.requestDigest);
  if (value.expectedIntent?.datasetDigest !== undefined) expectedIntent.datasetDigest = digest(value.expectedIntent.datasetDigest);
  if (value.expectedIntent?.modelDigest !== undefined)
    expectedIntent.modelDigest = value.expectedIntent.modelDigest === null ? null : digest(value.expectedIntent.modelDigest);
  return { runId: value.runId, attemptId: value.attemptId, runnerId: value.runnerId, sequence: value.sequence,
    job: { id: value.job.id, epoch: copyEpoch(value.job.epoch), sourceRefs },
    receipt: { id: value.receipt.id, currentStatus: value.receipt.currentStatus },
    manifest: { sha256: digest(value.manifest.sha256), implementation: value.manifest.implementation }, expectedIntent };
}
function copyRequest(value: Request): Request {
  const expectedRun = { ...copyEpoch(value.expectedRun), runtimeEpoch: value.expectedRun.runtimeEpoch,
    artifactId: value.expectedRun.artifactId };
  if (!Number.isSafeInteger(expectedRun.runtimeEpoch) || expectedRun.runtimeEpoch < 0) throw new Error('INVALID_REQUEST');
  if (expectedRun.artifactId !== null) text(expectedRun.artifactId, 128);
  return { candidate: copyIdentity(value.candidate), parent: value.parent === null ? null : copyIdentity(value.parent),
    expectedRun, evaluation: { eventId: tjId(value.evaluation.eventId), policyDigest: digest(value.evaluation.policyDigest) } };
}

function currentState(store: MemoryStore, request: Request): Inspection | null {
  const { candidate, parent, expectedRun } = request;
  if (!sameEpoch(candidate.job.epoch, expectedRun) || (parent && !sameEpoch(parent.job.epoch, expectedRun)))
    return rejected('ATTEMPT_IDENTITY_MISMATCH');
  try {
    store.validateRun(expectedRun);
    const scope = store.scope(expectedRun.id);
    if (scope.generation !== expectedRun.generation) return rejected('STALE_SCOPE');
    if (scope.consentRevision !== expectedRun.consentRevision) return rejected('STALE_CONSENT');
    if (scope.runtimeEpoch !== expectedRun.runtimeEpoch) return rejected('STALE_RUN');
    if (!scope.learningAllowed) return rejected('LEARNING_NOT_ALLOWED');
  } catch (error) {
    if (error instanceof CoreError) {
      if (error.code === 'STALE_SCOPE' || error.code === 'STALE_CONSENT' || error.code === 'STALE_RUN' ||
          error.code === 'STALE_SOURCE' || error.code === 'ARTIFACT_NOT_ACTIVE')
        return rejected(error.code);
      if (error.code === 'ARTIFACT_REVOKED') return rejected('ARTIFACT_REVOKED');
    }
    return unconfirmed('CURRENT_STATE_UNAVAILABLE');
  }
  if (expectedRun.artifactId === candidate.receipt.id) return rejected('ALREADY_ACTIVE');
  return null;
}

function attemptEvents(events: TrainingEvent[], identity: ArtifactIdentity): TrainingEvent[] {
  return events.filter(e => e.runId === identity.runId && e.attemptId === identity.attemptId);
}
function inspectIntent(identity: ArtifactIdentity, events: TrainingEvent[]): Inspection | null {
  const intent = events[0];
  if (intent?.kind !== 'INTENT') return unconfirmed('JOURNAL_UNAVAILABLE');
  let missing = false;
  for (const field of ['requestDigest', 'datasetDigest', 'modelDigest'] as const) {
    const expected = identity.expectedIntent?.[field], declared = intent.data[field];
    if (expected == null || declared === null) missing = true;
    else if (expected !== declared) return rejected('INTENT_IDENTITY_MISMATCH');
  }
  return missing ? unconfirmed('INTENT_IDENTITY_UNCONFIRMED') : null;
}
function inspectIdentity(identity: ArtifactIdentity, events: TrainingEvent[], projection: AttemptProjection | null): Inspection | null {
  if (projection && (projection.runnerId !== identity.runnerId || projection.jobId !== identity.job.id))
    return rejected('ATTEMPT_IDENTITY_MISMATCH');
  if (projection && projection.sequence !== identity.sequence) return rejected('ATTEMPT_CHANGED');
  if (identity.receipt.currentStatus === 'revoked') return rejected('ARTIFACT_REVOKED');
  if (!projection) return unconfirmed('ATTEMPT_NOT_FOUND');
  if (projection.state === 'UNKNOWN') return unconfirmed('TRAINING_UNKNOWN');
  if (projection.state !== 'COMPLETED') return rejected('TRAINING_NOT_COMPLETED');
  if (!projection.artifacts.includes(identity.manifest.sha256)) return unconfirmed('ARTIFACT_NOT_RECORDED');
  if (events.some(e => e.kind === 'NOTE')) return unconfirmed('ANNOTATED_ATTEMPT');
  return null;
}

function inspectParent(candidate: ArtifactIdentity, parent: ArtifactIdentity | null,
  intent: TrainingEvent | undefined, parentIntent: TrainingEvent | undefined): Inspection | null {
  if (intent?.kind === 'INTENT' && intent.data.parentAttemptId !== (parent?.attemptId ?? null)) return rejected('PARENT_MISMATCH');
  if (!parent) return null;
  if (parent.runId !== candidate.runId || parent.attemptId === candidate.attemptId ||
      parent.job.id === candidate.job.id || parent.receipt.id === candidate.receipt.id) return rejected('PARENT_MISMATCH');
  if (intent?.kind === 'INTENT' && parentIntent?.kind === 'INTENT' && intent.runId === parentIntent.runId &&
      intent.data.parentAttemptId === parentIntent.attemptId && parentIntent.data.parentAttemptId === intent.attemptId)
    return rejected('PARENT_MISMATCH');
  const inherited = new Map(candidate.job.sourceRefs.map(ref => [ref.id, ref.revision]));
  return parent.job.sourceRefs.some(ref => inherited.get(ref.id) !== ref.revision) ? rejected('SOURCE_LINEAGE_MISMATCH') : null;
}
function inspectActivationHistory(events: TrainingEvent[], candidate: ArtifactIdentity, parent: ArtifactIdentity | null): Inspection | null {
  const hash = candidate.manifest.sha256;
  if (events.some(e => e.kind === 'ACTIVATION' && e.data.state === 'UNKNOWN' &&
      ((e.jobId === candidate.job.id && e.data.artifactDigest === hash) ||
       (parent && e.jobId === parent.job.id && e.data.artifactDigest === parent.manifest.sha256))))
    return unconfirmed('ACTIVATION_UNKNOWN');
  if (events.some(e => e.kind === 'ACTIVATION' && e.jobId === candidate.job.id && e.data.artifactDigest === hash))
    return rejected('ACTIVATION_ALREADY_RECORDED');
  return null;
}
function inspectReload(candidateEvents: TrainingEvent[], hash: string): Inspection | null {
  const reload = candidateEvents.findLast(e => e.kind === 'RELOAD' && e.data.artifactDigest === hash);
  if (reload?.kind !== 'RELOAD') return unconfirmed('RELOAD_MISSING');
  if (reload.data.result === 'UNKNOWN') return unconfirmed('RELOAD_UNKNOWN');
  return reload.data.result === 'FAIL' ? rejected('RELOAD_FAILED') : null;
}
function inspectEvaluation(candidateEvents: TrainingEvent[], hash: string, evaluation: Request['evaluation']): Inspection | null {
  const selected = candidateEvents.find(e => e.eventId === evaluation.eventId);
  if (!selected) return unconfirmed('EVALUATION_MISSING');
  if (selected.kind !== 'EVALUATION' || selected.data.artifactDigest !== hash || selected.data.policyDigest !== evaluation.policyDigest)
    return rejected('EVALUATION_MISMATCH');
  if (selected !== candidateEvents.findLast(e => e.kind === 'EVALUATION' && e.data.artifactDigest === hash))
    return rejected('EVALUATION_SUPERSEDED');
  if (selected.data.result === 'UNKNOWN') return unconfirmed('EVALUATION_UNKNOWN');
  return selected.data.result === 'FAIL' ? rejected('EVALUATION_FAILED') : null;
}
function inspectEvidence(request: Request, candidateEvents: TrainingEvent[], projection: AttemptProjection | null,
  parentEvents: TrainingEvent[], parentProjection: AttemptProjection | null, events: TrainingEvent[]): Inspection {
  const { candidate, parent } = request;
  const candidateIntent = inspectIntent(candidate, candidateEvents), parentIntent = parent && inspectIntent(parent, parentEvents);
  const candidateAttempt = inspectIdentity(candidate, candidateEvents, projection);
  const parentAttempt = parent && inspectIdentity(parent, parentEvents, parentProjection);
  const lineage = inspectParent(candidate, parent, candidateEvents[0], parentEvents[0]);
  const activation = inspectActivationHistory(events, candidate, parent);
  const reload = inspectReload(candidateEvents, candidate.manifest.sha256);
  const evaluation = inspectEvaluation(candidateEvents, candidate.manifest.sha256, request.evaluation);
  const rejection = [candidateIntent, parentIntent, candidateAttempt, parentAttempt, lineage, activation, reload, evaluation]
    .find(issue => issue?.review === 'REJECTED');
  return rejection ?? activation ?? candidateAttempt ?? parentAttempt ?? reload ?? evaluation ?? candidateIntent ?? parentIntent ??
    result('REVIEWABLE_DECLARATIONS', 'TRUSTED_BINDINGS_REQUIRED');
}

export function inspectTrainingActivationAdmission(store: MemoryStore, journal: TrainingJournal, input: Request): Inspection {
  let request: Request;
  try { request = copyRequest(input); } catch { return rejected('INVALID_REQUEST'); }
  const initial = currentState(store, request);
  if (initial) return initial;
  let inspection: Inspection;
  try {
    const before = journal.status();
    if (before.recovery !== 'COMPLETE') return unconfirmed('JOURNAL_INCOMPLETE');
    if (!Number.isSafeInteger(before.events) || before.events < 0 || before.events > TJ_LIMITS.events)
      return unconfirmed('JOURNAL_UNAVAILABLE');
    const events: TrainingEvent[] = [];
    for (let sequence = 1; sequence <= before.events; sequence++) events.push(journal.readEvent(sequence).event);
    const candidateEvents = attemptEvents(events, request.candidate);
    const parentEvents = request.parent ? attemptEvents(events, request.parent) : [];
    const candidate = candidateEvents.length ? journal.readAttempt(request.candidate.runId, request.candidate.attemptId).projection : null;
    const parent = request.parent && parentEvents.length
      ? journal.readAttempt(request.parent.runId, request.parent.attemptId).projection : null;
    inspection = inspectEvidence(request, candidateEvents, candidate, parentEvents, parent, events);
    const after = journal.status();
    if (after.recovery !== 'COMPLETE' || after.events !== before.events || after.committedBytes !== before.committedBytes)
      return unconfirmed('JOURNAL_CHANGED');
  } catch (error) {
    if (error instanceof TrainingJournalError && error.code === 'TJ_CHANGED') return unconfirmed('JOURNAL_CHANGED');
    return unconfirmed('JOURNAL_UNAVAILABLE');
  }
  return currentState(store, request) ?? inspection;
}
