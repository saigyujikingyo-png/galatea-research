/** Observed task evidence, projected into the SAME opt-in n2 recurrent state.
 * This codec grants no authority. The native journal owner verifies source/cause,
 * current goal, deduplication and commit before publishing a projection. No clock,
 * I/O, outcome inference, journal replay, reward target or second encoder lives here. */
import { DECISION_OPTIONS } from './cognitive-decision-codec.ts';
import type { DecisionOption } from './cognitive-decision-codec.ts';
import { captureActionValueGoal } from './cognitive-action-value.ts';
import type { ActionValueGoal } from './cognitive-action-value.ts';
import { closedRecord, finite, integer, label, oneOf, fail } from './sensory-validation.ts';

export const TASK_FEEDBACK_SCHEMA = 'task-feedback-v1';
export const TASK_FEEDBACK_PROFILE = 'observed-task-v1';
export const TASK_FEEDBACK_SOURCE_VERSION = 'core-task-feedback/1';
export const TASK_FEEDBACK_DIMENSION = 15;

/** Stable identity supplied by the actual observer, never inferred from content,
 * a timestamp or a transport ACK. Repeated identity is the journal owner's concern. */
export type TaskFeedbackSourceRef = Readonly<{ sourceId: string; observationId: string }>;
export type TaskGoalIdentity = Readonly<{ id: string; revision: number }>;
export type TaskFeedbackCause = Readonly<{
  requestId: string; actionId: string | null; option: DecisionOption | null;
}>;
type Common = Readonly<{ schema: typeof TASK_FEEDBACK_SCHEMA;
  sourceRef: TaskFeedbackSourceRef; goal: ActionValueGoal }>;
export type TaskFeedbackInput = Common & (
  Readonly<{ kind: 'task_result'; status: 'achieved' | 'not-achieved' | 'unknown';
    /** Null means no proven action attribution, NOT a fabricated no-output action. */
    cause: TaskFeedbackCause | null }>
  | Readonly<{ kind: 'goal_set'; previousGoal: TaskGoalIdentity | null }>
);
/** Core captures these fields at admission. Unknown observation age remains null;
 * receipt time does not establish that the underlying observation is fresh. */
export type TaskFeedbackContext = Readonly<{
  arrivalMs: number; ageMs: number | null; currentGoal: ActionValueGoal;
}>;
export type TaskFeedbackRecord = TaskFeedbackContext & Readonly<{ feedback: TaskFeedbackInput }>;
export type TaskFeedbackProjection = Readonly<{
  arrivalMs: number; externalStimulus: false;
  groups: Readonly<{ T15: Readonly<{ sourceVersion: typeof TASK_FEEDBACK_SOURCE_VERSION;
    values: readonly number[]; mask: readonly boolean[]; ageMs: number | null }> }>;
}>;

const CODE = 'TASK_FEEDBACK_INPUT';
const identity = (value: unknown): TaskGoalIdentity => {
  const r = closedRecord(value, ['id', 'revision'], [], CODE);
  return Object.freeze({ id: label(r.id, 256, CODE), revision: integer(r.revision, 0, Number.MAX_SAFE_INTEGER, CODE) });
};
function sameIdentity(a: TaskGoalIdentity, b: TaskGoalIdentity): boolean {
  return a.id === b.id && a.revision === b.revision;
}
function sameGoal(a: ActionValueGoal, b: ActionValueGoal): boolean {
  return sameIdentity(a, b) && a.values.every((v, i) => v === b.values[i]);
}

/** Closed data-only input. Status must be explicit: absence/pending/unresolved
 * delivery is not converted to not-achieved. Even achieved is observer evidence,
 * not a claim that this codec verified the task or that a SAY succeeded. */
export function captureTaskFeedback(value: unknown): TaskFeedbackInput {
  const common = ['schema', 'kind', 'sourceRef', 'goal'];
  const header = closedRecord(value, common, ['status', 'cause', 'previousGoal'], CODE);
  const kind = oneOf(header.kind, ['task_result', 'goal_set'] as const, CODE);
  const r = closedRecord(value, [...common, ...(kind === 'task_result' ? ['status', 'cause'] : ['previousGoal'])], [], CODE);
  if (r.schema !== TASK_FEEDBACK_SCHEMA) fail(CODE);
  const s = closedRecord(r.sourceRef, ['sourceId', 'observationId'], [], CODE);
  const sourceRef = Object.freeze({ sourceId: label(s.sourceId, 256, CODE), observationId: label(s.observationId, 256, CODE) });
  const goal = captureActionValueGoal(r.goal);
  if (kind === 'task_result') {
    const status = oneOf(r.status, ['achieved', 'not-achieved', 'unknown'] as const, CODE);
    const cause = r.cause === null ? null : (() => {
      const c = closedRecord(r.cause, ['requestId', 'actionId', 'option'], [], CODE);
      return Object.freeze({ requestId: label(c.requestId, 256, CODE),
        actionId: c.actionId === null ? null : label(c.actionId, 256, CODE),
        option: c.option === null ? null : oneOf(c.option, DECISION_OPTIONS, CODE) });
    })();
    return Object.freeze({ schema: TASK_FEEDBACK_SCHEMA, kind, sourceRef, goal, status, cause });
  }
  const previousGoal = r.previousGoal === null ? null : identity(r.previousGoal);
  // A new goal ID is allowed. The native owner, not this pure codec, checks that
  // previousGoal exactly identifies its prior live goal before accepting the set.
  if (previousGoal !== null && previousGoal.id === goal.id && previousGoal.revision >= goal.revision) fail(CODE);
  return Object.freeze({ schema: TASK_FEEDBACK_SCHEMA, kind, sourceRef, goal, previousGoal });
}

/** Immutable admission snapshot, not a journal append or a trusted capability.
 * A goal_set uses the new currentGoal after the owner verified previousGoal.
 * Cross-task results may be kept in the original journal but have no T15 input. */
export function captureTaskFeedbackRecord(input: unknown, context: unknown): TaskFeedbackRecord {
  const feedback = captureTaskFeedback(input);
  const c = closedRecord(context, ['arrivalMs', 'ageMs', 'currentGoal'], [], CODE);
  const arrivalMs = finite(c.arrivalMs, 0, 1e12, CODE);
  const ageMs = c.ageMs === null ? null : finite(c.ageMs, 0, 1e12, CODE);
  const currentGoal = captureActionValueGoal(c.currentGoal);
  if (feedback.kind === 'goal_set') {
    if (!sameGoal(feedback.goal, currentGoal)) fail(CODE);
  } else if (feedback.goal.id === currentGoal.id) {
    if (feedback.goal.revision > currentGoal.revision
      || (feedback.goal.revision === currentGoal.revision && !sameGoal(feedback.goal, currentGoal))) fail(CODE);
  }
  return Object.freeze({ feedback, arrivalMs, ageMs, currentGoal });
}

/** T15: result kind, goal-set kind, signed observed result, current-revision bit,
 * seven options in DECISION_OPTIONS order, then the evidence's own goal4.
 * Unknown result is 0/mask=false; no result event is a distinct absence of T15.
 * Goal-set and unproven options have all seven option masks false. IDs never enter
 * values. Old-revision evidence retains its OLD goal4 and current-revision=0.
 * Task projection is internal: actual external heard events retain their separate
 * original stimulus provenance; this projection never renews quiet on its own. */
export function projectTaskFeedback(value: TaskFeedbackRecord): TaskFeedbackProjection | null {
  const r = closedRecord(value, ['feedback', 'arrivalMs', 'ageMs', 'currentGoal'], [], CODE);
  const record = captureTaskFeedbackRecord(r.feedback, { arrivalMs: r.arrivalMs, ageMs: r.ageMs, currentGoal: r.currentGoal });
  const { feedback, currentGoal } = record;
  if (feedback.kind === 'task_result' && feedback.goal.id !== currentGoal.id) return null;
  const result = feedback.kind === 'task_result', known = result && feedback.status !== 'unknown';
  const option = result ? feedback.cause?.option ?? null : null;
  const values = [result ? 1 : 0, result ? 0 : 1,
    known ? feedback.status === 'achieved' ? 1 : -1 : 0,
    sameIdentity(feedback.goal, currentGoal) ? 1 : 0,
    ...DECISION_OPTIONS.map(o => option === o ? 1 : 0), ...feedback.goal.values.map(Math.fround)];
  const mask = [true, true, known, true, ...DECISION_OPTIONS.map(() => option !== null), true, true, true, true];
  return Object.freeze({ arrivalMs: record.arrivalMs, externalStimulus: false,
    groups: Object.freeze({ T15: Object.freeze({ sourceVersion: TASK_FEEDBACK_SOURCE_VERSION,
      values: Object.freeze(values), mask: Object.freeze(mask), ageMs: record.ageMs }) }) });
}
