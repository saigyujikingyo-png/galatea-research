/** One explicit auxiliary participation call and at most one selected-inbox seven call.
 * This is orchestration only: native request ledgers, gates and observations retain authority. */
import { inboxIdentity, inboxRecord } from '../../src/text-instance-inbox-journal-format.ts';
import type { InboxIdentity } from '../../src/text-instance-inbox-journal.ts';
import { readNativeConsiderObservation, readNativeSevenOpportunityObservation } from '../../src/text-instance-launcher.ts';
import type { TextInstance, TextInstanceSnapshot } from '../../src/text-instance-launcher.ts';
import type { NativeConsiderObservation, NativeConsiderObservationSnapshot, NativeSevenOpportunityObservation,
  NativeSevenObservationSnapshot, SevenObservationIntent } from '../../src/native-seven-observation-types.ts';

export type AuxiliarySevenInput = Readonly<{
  auxiliaryRequestId: string; targetIntent: SevenObservationIntent; selectedInbox: InboxIdentity;
}>;
type AuxiliaryPhase = 'BEFORE_SNAPSHOT' | 'SELECTION' | 'CALL' | 'AFTER_SNAPSHOT';
type TargetPhase = 'SELECTION' | 'CALL';
export type AuxiliarySevenResult = Readonly<{
  before: TextInstanceSnapshot | null;
  auxiliaryInvoked: boolean;
  auxiliaryObservation: NativeConsiderObservation | null;
  auxiliarySnapshot: NativeConsiderObservationSnapshot | null;
  auxiliaryError: unknown;
  auxiliaryErrorPhase: AuxiliaryPhase | null;
  auxiliaryObservationIssue: 'UNAVAILABLE' | 'REQUEST_ID_MISMATCH' | null;
  afterAux: TextInstanceSnapshot | null;
  /** Set before target selection, and retained even if selection or the target call throws. */
  eligible: boolean;
  eligibility: 'ELIGIBLE' | 'INELIGIBLE' | 'UNKNOWN';
  targetInvoked: boolean;
  targetObservation: NativeSevenOpportunityObservation | null;
  targetSnapshot: NativeSevenObservationSnapshot | null;
  targetError: unknown;
  targetErrorPhase: TargetPhase | null;
  targetObservationIssue: 'UNAVAILABLE' | null;
}>;
export class AuxiliarySevenInputError extends Error {
  readonly code = 'AUXILIARY_SEVEN_INPUT' as const;
  constructor() { super('AUXILIARY_SEVEN_INPUT'); this.name = 'AuxiliarySevenInputError'; }
}
function invalid(): never { throw new AuxiliarySevenInputError(); }
function requestId(value: unknown): string {
  if (typeof value !== 'string' || value.trim() === '' || value.length > 128 || Buffer.byteLength(value, 'utf8') > 128
    || /[\u0000-\u001f\u007f-\u009f]/u.test(value) || Buffer.from(value, 'utf8').toString('utf8') !== value) invalid();
  return value;
}
function frozenInput(input: unknown): AuxiliarySevenInput {
  try {
    const outer = inboxRecord(input, ['auxiliaryRequestId', 'targetIntent', 'selectedInbox']);
    const intent = inboxRecord(outer.targetIntent, ['planId', 'protocolSha256', 'datasetSha256', 'opportunityId',
      'promptId', 'languageId', 'promptSha256', 'capId', 'maxTokens', 'nativeRequestId']);
    // Copy closed own-data primitives, without duplicating the launcher's intent-association schema.
    // Invalid hash/plan/cap associations still belong to the original observed seven entry.
    for (const key of ['planId', 'protocolSha256', 'datasetSha256', 'opportunityId', 'promptId',
      'languageId', 'promptSha256', 'capId', 'nativeRequestId']) {
      const value = intent[key];
      if (typeof value !== 'string' || Buffer.byteLength(value, 'utf8') > 256
        || Buffer.from(value, 'utf8').toString('utf8') !== value) invalid();
    }
    if (typeof intent.maxTokens !== 'number' || !Number.isSafeInteger(intent.maxTokens)) invalid();
    const auxiliaryRequestId = requestId(outer.auxiliaryRequestId);
    const targetRequestId = requestId(intent.nativeRequestId);
    if (auxiliaryRequestId === targetRequestId) invalid();
    return Object.freeze({ auxiliaryRequestId, targetIntent: Object.freeze(intent) as SevenObservationIntent,
      selectedInbox: inboxIdentity(outer.selectedInbox) });
  } catch { return invalid(); }
}
const emptySlots = () => ({ goal: null, adoptedConclusion: null, openQuestion: null, nextStep: null });

/** Bad input rejects before any instance property is read or callback is entered. There is no fallback,
 * pre-reservation, wait, refund or third call. Cross-invocation once remains the native ID ledger's job. */
export async function runAuxiliarySevenOnce(instance: TextInstance, input: AuxiliarySevenInput): Promise<AuxiliarySevenResult> {
  const frozen = frozenInput(input);
  const result: { -readonly [K in keyof AuxiliarySevenResult]: AuxiliarySevenResult[K] } = {
    before: null, auxiliaryInvoked: false, auxiliaryObservation: null, auxiliarySnapshot: null,
    auxiliaryError: null, auxiliaryErrorPhase: null, auxiliaryObservationIssue: null, afterAux: null,
    eligible: false, eligibility: 'UNKNOWN', targetInvoked: false, targetObservation: null, targetSnapshot: null,
    targetError: null, targetErrorPhase: null, targetObservationIssue: null,
  };
  let auxiliaryPhase: AuxiliaryPhase = 'BEFORE_SNAPSHOT';
  try {
    result.before = instance.snapshot();
    auxiliaryPhase = 'SELECTION';
    const selection = instance.select(emptySlots());
    auxiliaryPhase = 'CALL';
    const considerObserved = instance.considerObserved;
    result.auxiliaryInvoked = true;
    result.auxiliaryObservation = await considerObserved.call(instance, { requestId: frozen.auxiliaryRequestId, selection });
    result.auxiliarySnapshot = readNativeConsiderObservation(result.auxiliaryObservation);
    if (result.auxiliarySnapshot === null) {
      result.auxiliaryObservationIssue = 'UNAVAILABLE'; return Object.freeze(result);
    }
    if (result.auxiliarySnapshot.nativeRequestId !== frozen.auxiliaryRequestId) {
      result.auxiliaryObservationIssue = 'REQUEST_ID_MISMATCH'; return Object.freeze(result);
    }
    auxiliaryPhase = 'AFTER_SNAPSHOT';
    result.afterAux = instance.snapshot();
  } catch (error) {
    result.auxiliaryError = error; result.auxiliaryErrorPhase = auxiliaryPhase;
    return Object.freeze(result);
  }
  const native = result.auxiliarySnapshot.nativeResult, after = result.afterAux;
  result.eligible = native.kind === 'DECIDED' && native.choice === 'ENTER'
    && after.live.state === 'PARTICIPATING' && after.live.logicalPending === false && after.live.actualPending === false;
  result.eligibility = result.eligible ? 'ELIGIBLE' : 'INELIGIBLE';
  if (!result.eligible) return Object.freeze(result);
  let targetPhase: TargetPhase = 'SELECTION';
  try {
    const selection = instance.select(emptySlots());
    targetPhase = 'CALL';
    const considerSevenObserved = instance.considerSevenObserved;
    result.targetInvoked = true;
    result.targetObservation = await considerSevenObserved.call(instance,
      { requestId: frozen.targetIntent.nativeRequestId, selection }, frozen.targetIntent, frozen.selectedInbox);
    result.targetSnapshot = readNativeSevenOpportunityObservation(result.targetObservation);
    if (result.targetSnapshot === null) result.targetObservationIssue = 'UNAVAILABLE';
  } catch (error) {
    result.targetError = error; result.targetErrorPhase = targetPhase;
  }
  return Object.freeze(result);
}
