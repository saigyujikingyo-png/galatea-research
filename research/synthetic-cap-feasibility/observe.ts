/** Pure projection of one original HOST_RETURN. No dispatch, retry, ledger or late observation. */
import { createHash } from 'node:crypto';
import { RAW_TEXT_HTTP_LIMITS } from '../../src/raw-text-http.ts';
import { readNativeSevenOpportunityObservation } from '../../src/text-instance-launcher.ts';
import type { NativeSevenObservationSnapshot, NativeSevenOpportunityObservation,
  SevenObservationIntent } from '../../src/native-seven-observation-types.ts';
import type { CapDatasetBinding, SyntheticCapPlan, SyntheticCapResultRow } from './contracts.ts';
import { validateSyntheticCapPlan } from './plan.ts';

export type StaticCapProjectionFailure = 'NO_NATIVE_SOURCE' | 'NATIVE_ASSOCIATION_UNBOUND' | 'INVALID_PLAN'
  | 'INTENT_MISMATCH' | 'NATIVE_REQUEST_MISMATCH' | 'RAW_SOURCE_UNBOUND' | 'RAW_REQUEST_MISMATCH'
  | 'RAW_BODY_INVALID' | 'ACTUAL_CAP_CONFLICT' | 'ACTUAL_ENVELOPE_CONFLICT' | 'ACTUAL_PROMPT_CONFLICT'
  | 'SELECTED_INBOX_CONFLICT';
type ProjectionBase = Readonly<{
  /** Association is local provenance for this invocation, never experimental condition acceptance. */
  designConditions: 'NOT_EVALUATED';
  /** Keep the caller's object even when it is not a registered native source. Do not inspect its properties. */
  observation: NativeSevenOpportunityObservation;
}>;
export type StaticCapProjection = ProjectionBase & (Readonly<{
  association: 'BOUND'; reason: null; sourceSnapshot: NativeSevenObservationSnapshot; row: SyntheticCapResultRow;
}> | Readonly<{
  association: 'UNBOUND'; reason: StaticCapProjectionFailure;
  /** Retains actual work, partial usage and budget stages even when it cannot be assigned to this plan. */
  sourceSnapshot: NativeSevenObservationSnapshot | null; row: null;
}>);

const sha256 = (text: string): string => createHash('sha256').update(text, 'utf8').digest('hex');
// These objects come only from JSON.parse of the factory's exact body, never caller/provider objects.
function jsonObject(value: unknown): Record<string, unknown> | null {
  return value !== null && typeof value === 'object' && !Array.isArray(value) ? value as Record<string, unknown> : null;
}
function jsonObjectText(value: unknown): Record<string, unknown> | null {
  if (typeof value !== 'string') return null;
  try { return jsonObject(JSON.parse(value)); } catch { return null; }
}
function sameFields(value: unknown, expected: object): boolean {
  const record = jsonObject(value), entries = Object.entries(expected);
  return record !== null && Object.keys(record).length === entries.length
    && entries.every(([key, field]) => Object.hasOwn(record, key) && record[key] === field);
}

/** Necessary contradiction checks only. The full model/recipe, system messages, PWS, recall and prior
 * receipt profile has not been frozen for this study. Neither these checks nor a body hash evaluate it. */
function actualConflict(snapshot: NativeSevenObservationSnapshot, intent: SevenObservationIntent): StaticCapProjectionFailure | null {
  const raw = snapshot.raw;
  if (snapshot.rawBinding === 'UNBOUND' || (snapshot.rawBinding === 'BOUND') !== (raw !== null))
    return 'RAW_SOURCE_UNBOUND';
  // A native preflight/early return has no actual prompt. Keep its native result and planned denominator.
  if (raw === null) return null;
  if (raw.requestId !== intent.nativeRequestId) return 'RAW_REQUEST_MISMATCH';
  if (raw.actualMaxTokens !== null && raw.actualMaxTokens !== intent.maxTokens) return 'ACTUAL_CAP_CONFLICT';
  if (raw.actualBodyUtf8 === null) return null;
  const body = raw.actualBodyUtf8;
  if (Buffer.byteLength(body, 'utf8') > RAW_TEXT_HTTP_LIMITS.requestBytes
    || Buffer.byteLength(body, 'utf8') !== raw.actualBodyUtf8Bytes
    || sha256(body) !== raw.actualBodyUtf8Sha256) return 'RAW_BODY_INVALID';
  const envelope = jsonObjectText(body);
  if (!envelope) return 'RAW_BODY_INVALID';
  if (envelope.max_tokens !== intent.maxTokens) return 'ACTUAL_CAP_CONFLICT';
  const messages = envelope.messages;
  if (!Array.isArray(messages) || messages.length < 2 || messages.length > RAW_TEXT_HTTP_LIMITS.messages)
    return 'ACTUAL_ENVELOPE_CONFLICT';
  const records = messages.map(jsonObject);
  if (records.some(message => message === null || (message.role !== 'system' && message.role !== 'user')
      || typeof message.content !== 'string')
    || records[0]?.role !== 'system' || records[1]?.role !== 'user') return 'ACTUAL_ENVELOPE_CONFLICT';
  const context = jsonObjectText(records[1]!.content);
  if (!context || context.version !== 1 || context.purpose !== 'cognitive-seven-choice'
    || context.mode !== 'PARTICIPATING' || context.cycleId !== intent.nativeRequestId)
    return 'ACTUAL_ENVELOPE_CONFLICT';
  const input = jsonObject(context.input);
  if (!input) return 'ACTUAL_PROMPT_CONFLICT';
  let text: unknown;
  if (input.kind === 'DURABLE_INBOX_INPUT') {
    const actual = jsonObject(input.input), selected = snapshot.source.selectedInbox;
    if (!actual || selected === null || actual.clientMessageId !== selected.clientMessageId
      || !sameFields(actual.scope, selected.scope) || !sameFields(actual.source, selected.source))
      return 'SELECTED_INBOX_CONFLICT';
    text = actual.text;
  } else if (input.kind === 'LIVE_INPUT_VOLATILE') {
    const route = snapshot.source.routeGeneration;
    if (snapshot.source.selectedInbox !== null || input.serverEpoch !== route.serverEpoch
      || input.roomEpoch !== route.roomEpoch || jsonObject(input.sender)?.id !== route.senderId
      || jsonObject(input.channel)?.id !== route.channelId) return 'SELECTED_INBOX_CONFLICT';
    text = input.text;
  } else return 'ACTUAL_ENVELOPE_CONFLICT';
  return typeof text === 'string' && sha256(text) === intent.promptSha256 ? null : 'ACTUAL_PROMPT_CONFLICT';
}

/** The producer pre-binds the slot before the original native call. There is deliberately no opportunity-ID
 * argument here. Repeated reads are pure; the original host's once identity remains the only replay protection.
 * A clone, brand assertion, frozen literal or JSON record cannot enter the launcher's private source registry. */
export function projectStaticCapOpportunity(plan: SyntheticCapPlan, dataset: CapDatasetBinding,
  observation: NativeSevenOpportunityObservation): StaticCapProjection {
  const sourceSnapshot = readNativeSevenOpportunityObservation(observation);
  const unbound = (reason: StaticCapProjectionFailure): StaticCapProjection => Object.freeze({
    association: 'UNBOUND', reason, designConditions: 'NOT_EVALUATED', observation, sourceSnapshot, row: null,
  });
  if (sourceSnapshot === null) return unbound('NO_NATIVE_SOURCE');
  if (sourceSnapshot.association !== 'BOUND' || sourceSnapshot.intent === null)
    return unbound('NATIVE_ASSOCIATION_UNBOUND');
  let checked: SyntheticCapPlan;
  try { checked = validateSyntheticCapPlan(plan, dataset); } catch { return unbound('INVALID_PLAN'); }
  const intent = sourceSnapshot.intent;
  const opportunity = checked.planned.find(item => item.opportunityId === intent.opportunityId);
  const prompt = checked.prompts.find(item => item.promptId === intent.promptId);
  const arm = checked.caps.find(item => item.capId === intent.capId);
  if (intent.planId !== checked.planId || intent.protocolSha256 !== checked.protocolSha256
    || intent.datasetSha256 !== checked.datasetSha256 || !opportunity || !prompt || !arm
    || opportunity.promptId !== intent.promptId || opportunity.languageId !== intent.languageId
    || opportunity.capId !== intent.capId || prompt.languageId !== intent.languageId
    || prompt.promptSha256 !== intent.promptSha256 || arm.maxTokens !== intent.maxTokens)
    return unbound('INTENT_MISMATCH');
  if (sourceSnapshot.nativeResult.kind !== 'NOT_STARTED'
    && sourceSnapshot.nativeResult.cycleId !== intent.nativeRequestId) return unbound('NATIVE_REQUEST_MISMATCH');
  const conflict = actualConflict(sourceSnapshot, intent);
  if (conflict !== null) return unbound(conflict);
  const row: SyntheticCapResultRow = Object.freeze({ ...opportunity, captureKind: 'NATIVE_CAPTURE_UNVERIFIED',
    // Every V1 snapshot is an actual HOST_RETURN, including UNKNOWN and NOT_STARTED. No abort/N=0 inference.
    collectionStatus: 'RECORDED', nativeResult: sourceSnapshot.nativeResult,
    diagnostic: sourceSnapshot.raw?.diagnostic ?? null, publicText: sourceSnapshot.publicText });
  return Object.freeze({ association: 'BOUND', reason: null, designConditions: 'NOT_EVALUATED',
    observation, sourceSnapshot, row });
}
