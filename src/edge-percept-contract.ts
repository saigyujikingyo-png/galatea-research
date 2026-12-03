import { decodeVisualSceneRecord } from './visual-scene-contract.ts';
import type { VisualSceneRecord } from './visual-scene-contract.ts';
import { decodeVisualSemanticRecord } from './visual-semantic-contract.ts';
import type { VisualSemanticRecord } from './visual-semantic-contract.ts';
import { decodeVisualRecord, checkVisualCommand } from './visual-glance-contract.ts';
import type { VisualRecord, VisualCommand } from './visual-glance-contract.ts';
import { decodeEdgeBodySummary, decodeEdgeBodyControlReceipt, checkEdgeBodyControl } from './edge-body-summary.ts';
import type { EdgeBodySummaryRecord, EdgeBodyControlReceipt, EdgeBodyControlCommand } from './edge-body-summary.ts';
import { decodeAffectFeatures } from './affect-feature-input.ts';
import type { AffectFeatureRecord } from './affect-feature-input.ts';
import { decodeAmbientObservation } from './ambient-observation.ts';
import type { AmbientObservationRecord } from './ambient-observation.ts';
/** S2-1: closed decoder for edge perception interface v0.3 and opt-in v0.4 eye kinds,
 * and their body effector commands (Core -> edge). Replaces `audio-input-contract.ts`, which demanded final text and a
 * host-verified speaker and always refused.
 *
 * Interface v0.3 (2026-11-07 addendum over v0.2 §3): `speaker_hyp` is a guess, never identity; `addressed` is
 * to_her / other / unknown with confidence; `retain` is text / event_only, and speech not addressed to her is
 * always event_only; text is no longer a sense: a message arrives as a `text_arrival` cue without its body, and the
 * body only comes back as a `read_result` after her own READ action. Reception is probabilistic: content is what
 * was heard, not what was said.
 *
 * Where v0.3 is silent this decoder makes a choice and names it (PORTING.md §4): `iface` version tag,
 * `stage`/`segment` for partial hypotheses, the `size` bucket on arrivals, the effector report kinds, the
 * per-command `nonce` every report must echo, and the link probe / echo that establishes the session and anchors
 * the body's clocks. */
import { isProxy } from 'node:util/types';
import { liveText } from './live-choice-wire.ts';
import type { EyeWakeRequest, EyeReflexOpen, EyeSensoryStatus, EyeReflexSettings } from './eye-state.ts';
import {
  bool, closedArray, closedRecord, codePoints, fail, finite, integer, label, nullableLabel, oneOf, probability, text,
} from './sensory-validation.ts';

export const EDGE_IFACE = 'edge-perception/0.3' as const;
export const EYE_IFACE = 'edge-perception/0.4' as const;
export const EDGE_LIMITS = Object.freeze({
  idBytes: 128, labelBytes: 64, senderBytes: 24, heardBytes: 4096, readBytes: 16384, sayBytes: 1024,
  /** Same as Core's chat service today (CHAT_HTTP_LIMITS: 4096 UTF-16 units, 16384 UTF-8 bytes). */
  writeUnits: 4096, writeBytes: 16384,
  alternatives: 8, events: 8, mapEntries: 16, maxEdgeSeconds: 1e10, maxClockUncertainty: 60,
  /** Sanity floor for reading time: no edge may report more code points read per second than this. */
  maxReadUnitsPerSecond: 60,
});

/** Uncertain turn observation only; it neither grants output authority nor demands a response. */
export type TurnObservation = Readonly<{ endProbability: number; backchannel: boolean; event: 'started' | 'continuing' | 'ended' }>;
export type AddressedValue = 'to_her' | 'other' | 'unknown';
export type Hypothesis = Readonly<{ content: string; confidence: number }>;
export type SpeakerHypothesis = Readonly<{ label: string; confidence: number }>;
export type RecordRef = Readonly<{ body_id: string; session: string; seq: number }>;

/** One heard segment from the microphone (v0.2 §3 fields plus the v0.3 additions). */
export type HeardRecord = Readonly<RecordRef & {
  iface: typeof EDGE_IFACE; kind: 'observed'; sense: 'mic';
  artifact: Readonly<Record<string, string | readonly string[]>>; label_ns: string;
  calib: Readonly<Record<string, string | null>>;
  t_start: number; t_end: number; clock: string; clock_unc: number; valid_until: number | null;
  /** Lab addition (v0.3 is silent): partial hypotheses carry `segment`; the final of the segment supersedes them. */
  stage: 'partial' | 'final'; segment: number | null;
  content: string | null; confidence: number | null; alternatives: readonly Hypothesis[];
  lang: string | null; affect_other: Readonly<{ label: string; calibrated: boolean }> | null;
  events: readonly string[]; track_id: string | null; speaker_hyp: SpeakerHypothesis | null;
  addressed: Readonly<{ value: AddressedValue; confidence: number }>;
  retain: 'text' | 'event_only'; self_output: boolean; turn?: TurnObservation;
  raw_ref: Readonly<{ cache: string; offset: number; until: number }> | null;
}>;
/** A message reached a device. No body, no preview: device, displayed sender label and arrival time only. */
export type TextArrivalRecord = Readonly<RecordRef & {
  iface: typeof EDGE_IFACE; kind: 'text_arrival'; device: 'chat' | 'mail'; item: string;
  sender_label: string | null; t_arrival: number; clock: string; size: 'short' | 'medium' | 'long' | null;
}>;
/** What she read with her own READ action: the part actually read, with the time it took. */
export type ReadResultRecord = Readonly<RecordRef & {
  iface: typeof EDGE_IFACE; kind: 'read_result'; action: string; nonce: string; device: 'chat' | 'mail'; item: string;
  sender_label: string | null; text: string | null; from: number; upto: number; total: number; complete: boolean;
  read_s: number; interrupted_by: 'speech_to_her' | 'stopped' | 'fault' | null;
  t_start: number; t_end: number; clock: string;
}>;
/** Edge speaker cursor for one SAY action: how many code points of the commanded text the device actually played. */
export type PlaybackRecord = Readonly<RecordRef & {
  iface: typeof EDGE_IFACE; kind: 'playback'; action: string; nonce: string; played_units: number; total_units: number;
  complete: boolean; interrupted_by: 'speech_to_her' | 'stopped' | 'voice_off' | 'fault' | null;
  t_start: number; t_end: number; clock: string;
}>;
/** Body-origin short sound, not a SAY action or a semantic reply. Sample counts
 * are actual 24 kHz playback cursors; missing evidence stays null. */
export type BodyVocalizationRecord = Readonly<RecordRef & {
  iface: typeof EYE_IFACE; kind: 'body_vocalization'; version: 'body-vocalization/1';
  clip_id: number; context: 'mid' | 'post'; text: string | null; lang: string | null;
  outcome: 'completed' | 'interrupted' | 'not_started' | 'unknown';
  played24: number | null; queued24: number | null;
  t_start: number | null; t_end: number | null; clock: 'edge-mono';
}>;
/** Chat-tool receipt for one WRITE action. A later receipt may only move forward (see effector-ledger.ts). */
export type WriteReceiptRecord = Readonly<RecordRef & {
  iface: typeof EDGE_IFACE; kind: 'write_receipt'; action: string; nonce: string; state: 'sent' | 'unsent' | 'handed_over';
  delivery: 'UNKNOWN' | 'CLIENT_REPORTED_RECEIVED' | null;
  why: 'speech_to_her_while_typing' | 'tool_unavailable' | 'stopped' | null;
  typing_s: number | null; t: number; clock: string;
}>;
export type ReportRecord = ReadResultRecord | PlaybackRecord | WriteReceiptRecord;
/** Lab addition (v0.3 is silent): the body's answer to Core's latest link probe. It names the session the body is in
 * now and the current reading of each of its clocks. Because it echoes a fresh nonce Core chose, it is live, not a
 * backlog: it is the only thing that establishes or rotates the session Core sends her commands to, and it anchors
 * each (session, clock) to Core time within the probe's round trip. */
export type LinkEchoRecord = Readonly<RecordRef & {
  iface: typeof EDGE_IFACE; kind: 'link_echo'; nonce: string; clocks: Readonly<Record<string, number>>;
}>;
export type EyeReflexAssessment = Readonly<{ evaluated: boolean; why_not: 'self_caused' | 'darker' | 'late' | 'no_settings' | 'link_down' | 'mode_off' | null;
  mode: 'off' | 'shadow' | 'enabled' | null; params_version: 'eye-reflex/1' | null; action: 'none' | 'shadow' | 'opening';
  I?: number; S?: number; U?: number; n?: number; q?: number; A?: number; H?: number; g?: number; E?: number; Eg?: number; threshold?: number; reached?: boolean }>;
export type WakeRequestRecord = EyeWakeRequest & Readonly<{ iface: typeof EYE_IFACE; sense: 'camera'; reflex: EyeReflexAssessment | null }>;
export type ReflexOpenRecord = EyeReflexOpen & Readonly<{ iface: typeof EYE_IFACE; params_version: 'eye-reflex/1'; switch_s: number; first_frame_s: number | null }>;
export type SensoryStatusRecord = EyeSensoryStatus & Readonly<{ iface: typeof EYE_IFACE; sense: 'camera' }>;
export type EyeRecord = WakeRequestRecord | ReflexOpenRecord | SensoryStatusRecord;
export type EdgeRecord = BodyVocalizationRecord | VisualSemanticRecord | VisualSceneRecord | VisualRecord | HeardRecord | TextArrivalRecord | ReportRecord | LinkEchoRecord | EyeRecord | AffectFeatureRecord | AmbientObservationRecord | EdgeBodySummaryRecord | EdgeBodyControlReceipt;
/** Core -> body: a link probe. The body answers at once with a `link_echo` carrying the same nonce. Sent when the body
 * connects and then every so often (a heartbeat), never by her: it is the body link checking itself. */
export type LinkProbe = Readonly<{ iface: typeof EDGE_IFACE; kind: 'link_probe'; body_id: string; nonce: string }>;

/** Body effector commands, Core -> edge. Speech is its own command; nothing derives it from written text.
 * `nonce` is a fresh unguessable value per command; the body echoes it in its report (bound like Core's
 * nonce-bound client ACK), so a report cannot be forged by guessing an action id. */
/** Optional Core intent; not a claim that an edge has a physical voice adapter for these values. */
export type SpeechProsody = Readonly<{ rate?: number; pitch?: number; energy?: number }>;
export type SayCommand = Readonly<{ iface: typeof EDGE_IFACE; kind: 'say'; body_id: string; session: string;
  action: string; nonce: string; text: string; lang: string | null; prosody?: SpeechProsody; priority?: 'normal' | 'urgent';
  floor_function?: 'answer' | 'thinking'; floor_parent?: Readonly<{ action: string; nonce: string }> }>;
/** Volatile computation hint, not an effector action or a playback receipt. */
export const SPEECH_PREPARATION_IFACE = 'speech-preparation/1' as const;
export type SpeechPreparationScope = Readonly<{ iface: typeof SPEECH_PREPARATION_IFACE; body_id: string; session: string;
  parent_action: string; parent_nonce: string; next_action: string; next_nonce: string }>;
export type SpeechPreparationMessage = SpeechPreparationScope & (
  | Readonly<{ kind: 'prepare_say'; text: string; lang: string | null; prosody?: SpeechProsody;
    priority?: 'normal' | 'urgent'; ttl_ms: number }>
  | Readonly<{ kind: 'drop_prepared_say' }>);
export type WriteCommand = Readonly<{ iface: typeof EDGE_IFACE; kind: 'write'; body_id: string; session: string;
  action: string; nonce: string; device: 'chat'; text: string }>;
export type ReadCommand = Readonly<{ iface: typeof EDGE_IFACE; kind: 'read'; body_id: string; session: string;
  action: string; nonce: string; device: 'chat' | 'mail'; item: string; from: number }>;
export type EyeCommand = Readonly<{ iface: typeof EYE_IFACE; kind: 'close_eyes' | 'open_eyes'; body_id: string; session: string;
  action: string; nonce: string; reason?: string; reflex?: EyeReflexSettings }>;
export type EffectorCommand = VisualCommand | SayCommand | WriteCommand | ReadCommand | EyeCommand | EdgeBodyControlCommand;

export const LANG = /^[a-z]{2,3}(-[A-Za-z0-9]{2,8})*$/u;
const NONCE = /^[0-9a-f]{32}$/u;
const BODY_FIELDS = ['text', 'content', 'body', 'preview', 'snippet', 'subject'] as const;
/** "Sender: preview" is how many platforms render a notification. A displayed sender label is a short name only:
 * letters, marks and digits with a few name characters, at most two single spaces, no sentence punctuation. A short
 * preview without any punctuation can still pass; the real fix is Core mapping labels to contacts it knows (PORTING §4). */
const SENDER_ALLOWED = /^[\p{L}\p{M}\p{N}·・'’._()-]+(?: [\p{L}\p{M}\p{N}·・'’._()-]+){0,2}$/u;
const ref = (r: Record<string, unknown>) => ({
  body_id: label(r.body_id, EDGE_LIMITS.idBytes, 'REF'), session: label(r.session, EDGE_LIMITS.idBytes, 'REF'),
  seq: integer(r.seq, 0, Number.MAX_SAFE_INTEGER, 'REF'),
});
const edgeTime = (value: unknown) => finite(value, 0, EDGE_LIMITS.maxEdgeSeconds, 'TIME');
function interval(r: Record<string, unknown>) {
  const t_start = edgeTime(r.t_start), t_end = edgeTime(r.t_end);
  if (t_end < t_start) fail('TIME');
  return { t_start, t_end, clock: label(r.clock, EDGE_LIMITS.labelBytes, 'TIME') };
}
function iface(r: Record<string, unknown>): typeof EDGE_IFACE {
  if (r.iface !== EDGE_IFACE) fail('IFACE_VERSION');
  return EDGE_IFACE;
}
export function nonce(value: unknown): string {
  if (typeof value !== 'string' || !NONCE.test(value)) fail('NONCE');
  return value;
}
function senderLabel(value: unknown): string | null {
  const result = nullableLabel(value, EDGE_LIMITS.senderBytes, 'SENDER_LABEL');
  if (result !== null && !SENDER_ALLOWED.test(result)) fail('SENDER_LABEL');
  return result;
}
/** Small closed-vocabulary maps (artifact hashes, calibration versions). Keys and values are labels only. */
function labelMap<T>(value: unknown, readValue: (v: unknown) => T): Readonly<Record<string, T>> {
  if (value === null || typeof value !== 'object' || Array.isArray(value) || isProxy(value)) fail('SHAPE');
  const keys = Reflect.ownKeys(value);
  if (keys.length > EDGE_LIMITS.mapEntries || keys.some(k => typeof k !== 'string')) fail('SHAPE');
  const r = closedRecord(value, keys as string[]);
  const out: Record<string, T> = {};
  for (const key of keys as string[]) out[label(key, EDGE_LIMITS.labelBytes)] = readValue(r[key]);
  return Object.freeze(out);
}
const artifactValue = (v: unknown): string | readonly string[] => Array.isArray(v)
  ? closedArray(v, 8, item => label(item, 256)) : label(v, 256);
const calibValue = (v: unknown): string | null => v === null ? null : label(v, 256);
function hypothesis(value: unknown): Hypothesis {
  const r = closedRecord(value, ['content', 'confidence']);
  return Object.freeze({ content: text(r.content, EDGE_LIMITS.heardBytes, 'CONTENT'), confidence: probability(r.confidence) });
}
export function lang(value: unknown): string | null {
  if (value === null) return null;
  const result = label(value, 16, 'LANG');
  if (!LANG.test(result)) fail('LANG');
  return result;
}

function decodeHeard(input: unknown): HeardRecord {
  const r = closedRecord(input, ['iface', 'kind', 'sense', 'body_id', 'session', 'seq', 'artifact', 'label_ns', 'calib',
    't_start', 't_end', 'clock', 'clock_unc', 'valid_until', 'content', 'confidence', 'alternatives', 'lang',
    'affect_other', 'track_id', 'speaker_hyp', 'addressed', 'retain', 'self_output', 'raw_ref'],
  ['stage', 'segment', 'events', 'turn']);
  const version = iface(r);
  if (r.sense === 'text_channel') fail('TEXT_IS_NOT_A_SENSE');
  if (r.sense !== 'mic') fail('UNSUPPORTED_SENSE');
  // Predictions and inferences are not hearing; v0.2 keeps the three kinds apart, and this ingress takes hearing only.
  if (r.kind !== 'observed') fail('UNSUPPORTED_EPISTEMIC_KIND');
  const span = interval(r);
  const valid_until = r.valid_until === null ? null : edgeTime(r.valid_until);
  if (valid_until !== null && valid_until < span.t_end) fail('TIME');
  const stage = r.stage === undefined ? 'final' : oneOf(r.stage, ['partial', 'final'] as const, 'STAGE');
  const segment = r.segment === undefined || r.segment === null ? null : integer(r.segment, 0, Number.MAX_SAFE_INTEGER, 'STAGE');
  if (stage === 'partial' && segment === null) fail('PARTIAL_WITHOUT_SEGMENT');
  const addressedRecord = closedRecord(r.addressed, ['value', 'confidence']);
  const addressed = Object.freeze({ value: oneOf(addressedRecord.value, ['to_her', 'other', 'unknown'] as const, 'ADDRESSED'),
    confidence: probability(addressedRecord.confidence) });
  const retain = oneOf(r.retain, ['text', 'event_only'] as const, 'RETAIN');
  const alternatives = closedArray(r.alternatives, EDGE_LIMITS.alternatives, hypothesis);
  let content: string | null = null, confidence: number | null = null;
  if (retain === 'event_only') {
    // "Someone was talking" carries no words: not as content, not as an alternative.
    if (r.content !== null || r.confidence !== null || alternatives.length !== 0) fail('EVENT_ONLY_CARRIES_TEXT');
  } else {
    if (r.content === null) fail('TEXT_RECORD_WITHOUT_CONTENT');
    content = text(r.content, EDGE_LIMITS.heardBytes, 'CONTENT'); confidence = probability(r.confidence);
  }
  // v0.3 §1: speech not addressed to her is always event_only. The ingress keeps the fact that someone spoke
  // (hearing is forced) but never the words of a record that breaks this.
  if (addressed.value === 'other' && retain !== 'event_only') fail('THIRD_PARTY_TEXT');
  if (stage === 'partial' && (addressed.value !== 'to_her' || retain !== 'text')) fail('PARTIAL_NOT_TO_HER');
  const speaker = r.speaker_hyp === null ? null : closedRecord(r.speaker_hyp, ['label', 'confidence']);
  const affect = r.affect_other === null ? null : closedRecord(r.affect_other, ['label', 'calibrated']);
  const raw = r.raw_ref === null ? null : closedRecord(r.raw_ref, ['cache', 'offset', 'until']);
  let turn: TurnObservation | undefined;
  if (Object.hasOwn(r, 'turn')) {
    const t = closedRecord(r.turn, ['endProbability', 'backchannel', 'event'], [], 'TURN');
    turn = Object.freeze({ endProbability: probability(t.endProbability, 'TURN'), backchannel: bool(t.backchannel, 'TURN'),
      event: oneOf(t.event, ['started', 'continuing', 'ended'] as const, 'TURN') });
  }
  return Object.freeze({
    iface: version, kind: 'observed', sense: 'mic', ...ref(r),
    artifact: labelMap(r.artifact, artifactValue), label_ns: label(r.label_ns, EDGE_LIMITS.labelBytes),
    calib: labelMap(r.calib, calibValue), ...span,
    clock_unc: finite(r.clock_unc, 0, EDGE_LIMITS.maxClockUncertainty, 'TIME'), valid_until, stage, segment,
    content, confidence, alternatives, lang: lang(r.lang),
    affect_other: affect === null ? null : Object.freeze({ label: label(affect.label, EDGE_LIMITS.labelBytes), calibrated: bool(affect.calibrated) }),
    events: r.events === undefined ? Object.freeze([]) : closedArray(r.events, EDGE_LIMITS.events, e => label(e, EDGE_LIMITS.labelBytes)),
    track_id: nullableLabel(r.track_id, EDGE_LIMITS.labelBytes),
    speaker_hyp: speaker === null ? null : Object.freeze({ label: label(speaker.label, EDGE_LIMITS.labelBytes), confidence: probability(speaker.confidence) }),
    addressed, retain, self_output: bool(r.self_output), ...(turn === undefined ? {} : { turn }),
    raw_ref: raw === null ? null : Object.freeze({ cache: label(raw.cache, EDGE_LIMITS.idBytes),
      offset: finite(raw.offset, 0, EDGE_LIMITS.maxEdgeSeconds), until: edgeTime(raw.until) }),
  });
}

function decodeArrival(input: unknown): TextArrivalRecord {
  if (input !== null && typeof input === 'object' && BODY_FIELDS.some(key => Object.hasOwn(input, key)))
    fail('ARRIVAL_CARRIES_BODY');
  const r = closedRecord(input, ['iface', 'kind', 'body_id', 'session', 'seq', 'device', 'item', 'sender_label',
    't_arrival', 'clock'], ['size']);
  return Object.freeze({ iface: iface(r), kind: 'text_arrival', ...ref(r),
    device: oneOf(r.device, ['chat', 'mail'] as const, 'DEVICE'), item: label(r.item, EDGE_LIMITS.idBytes, 'REF'),
    sender_label: senderLabel(r.sender_label), t_arrival: edgeTime(r.t_arrival),
    clock: label(r.clock, EDGE_LIMITS.labelBytes, 'TIME'),
    size: r.size === undefined || r.size === null ? null : oneOf(r.size, ['short', 'medium', 'long'] as const, 'SIZE') });
}

function decodeRead(input: unknown): ReadResultRecord {
  const r = closedRecord(input, ['iface', 'kind', 'body_id', 'session', 'seq', 'action', 'nonce', 'device', 'item',
    'sender_label', 'text', 'from', 'upto', 'total', 'complete', 'read_s', 'interrupted_by', 't_start', 't_end', 'clock']);
  // total 0 is a message without text (only an attachment or a sticker): reading it finds nothing to read.
  const from = integer(r.from, 0, 1 << 20, 'READ_RANGE'), upto = integer(r.upto, 0, 1 << 20, 'READ_RANGE');
  const total = integer(r.total, 0, 1 << 20, 'READ_RANGE'), complete = bool(r.complete);
  if (!(from <= upto && upto <= total) || complete !== (upto === total)) fail('READ_RANGE');
  const body = r.text === null ? null : text(r.text, EDGE_LIMITS.readBytes, 'CONTENT');
  if ((body === null ? 0 : codePoints(body)) !== upto - from) fail('READ_RANGE');
  const interrupted_by = r.interrupted_by === null ? null
    : oneOf(r.interrupted_by, ['speech_to_her', 'stopped', 'fault'] as const, 'INTERRUPTED_BY');
  if ((interrupted_by === null) !== complete) fail('INTERRUPTED_BY');
  const read_s = finite(r.read_s, 0, 86_400, 'READ_COST');
  // Reading costs time that grows with length. Text that "arrives read" faster than this is not reading.
  if (upto - from > read_s * EDGE_LIMITS.maxReadUnitsPerSecond) fail('READ_TOO_FAST');
  return Object.freeze({ iface: iface(r), kind: 'read_result', ...ref(r), action: label(r.action, EDGE_LIMITS.idBytes, 'REF'),
    nonce: nonce(r.nonce), device: oneOf(r.device, ['chat', 'mail'] as const, 'DEVICE'), item: label(r.item, EDGE_LIMITS.idBytes, 'REF'),
    sender_label: senderLabel(r.sender_label), text: body, from, upto, total, complete,
    read_s, interrupted_by, ...interval(r) });
}

function decodePlayback(input: unknown): PlaybackRecord {
  const r = closedRecord(input, ['iface', 'kind', 'body_id', 'session', 'seq', 'action', 'nonce', 'played_units',
    'total_units', 'complete', 'interrupted_by', 't_start', 't_end', 'clock']);
  const played = integer(r.played_units, 0, 1 << 16, 'PLAYBACK'), total = integer(r.total_units, 1, 1 << 16, 'PLAYBACK');
  const complete = bool(r.complete);
  if (played > total || complete !== (played === total)) fail('PLAYBACK');
  const interrupted_by = r.interrupted_by === null ? null
    : oneOf(r.interrupted_by, ['speech_to_her', 'stopped', 'voice_off', 'fault'] as const, 'INTERRUPTED_BY');
  if ((interrupted_by === null) !== complete) fail('INTERRUPTED_BY');
  return Object.freeze({ iface: iface(r), kind: 'playback', ...ref(r), action: label(r.action, EDGE_LIMITS.idBytes, 'REF'),
    nonce: nonce(r.nonce), played_units: played, total_units: total, complete, interrupted_by, ...interval(r) });
}

function decodeBodyVocalization(input: unknown): BodyVocalizationRecord {
  const r = closedRecord(input, ['iface', 'kind', 'version', 'body_id', 'session', 'seq', 'clip_id',
    'context', 'text', 'lang', 'outcome', 'played24', 'queued24', 't_start', 't_end', 'clock']);
  if (r.iface !== EYE_IFACE) fail('IFACE_VERSION');
  if (r.version !== 'body-vocalization/1') fail('BODY_VOCALIZATION_VERSION');
  if (r.clock !== 'edge-mono') fail('TIME');
  const clip_id = integer(r.clip_id, Number.MIN_SAFE_INTEGER, -1, 'BODY_VOCALIZATION_CLIP');
  const context = oneOf(r.context, ['mid', 'post'] as const, 'BODY_VOCALIZATION_CONTEXT');
  const outcome = oneOf(r.outcome, ['completed', 'interrupted', 'not_started', 'unknown'] as const, 'BODY_VOCALIZATION_OUTCOME');
  const played24 = r.played24 === null ? null : integer(r.played24, 0, Number.MAX_SAFE_INTEGER, 'BODY_VOCALIZATION_COUNT');
  const queued24 = r.queued24 === null ? null : integer(r.queued24, 0, Number.MAX_SAFE_INTEGER, 'BODY_VOCALIZATION_COUNT');
  const t_start = r.t_start === null ? null : edgeTime(r.t_start);
  const t_end = r.t_end === null ? null : edgeTime(r.t_end);
  if (t_start !== null && t_end !== null && t_end < t_start) fail('TIME');
  if (played24 !== null && queued24 !== null && played24 > queued24) fail('BODY_VOCALIZATION_COUNT');
  if (outcome === 'completed' && (played24 === null || played24 <= 0 || played24 !== queued24
    || t_start === null || t_end === null || t_end <= t_start)) fail('BODY_VOCALIZATION_INCOMPLETE');
  if (outcome === 'not_started' && played24 !== 0) fail('BODY_VOCALIZATION_COUNT');
  if (outcome !== 'completed' && (r.text !== null || r.lang !== null)) fail('BODY_VOCALIZATION_TEXT');
  return Object.freeze({ iface: EYE_IFACE, kind: 'body_vocalization', version: 'body-vocalization/1', ...ref(r),
    clip_id, context, text: r.text === null ? null : text(r.text, EDGE_LIMITS.sayBytes, 'BODY_VOCALIZATION_TEXT'),
    lang: lang(r.lang), outcome, played24, queued24, t_start, t_end, clock: 'edge-mono' });
}

function decodeReceipt(input: unknown): WriteReceiptRecord {
  const r = closedRecord(input, ['iface', 'kind', 'body_id', 'session', 'seq', 'action', 'nonce', 'state', 'delivery', 'why',
    't', 'clock'], ['typing_s']);
  const state = oneOf(r.state, ['sent', 'unsent', 'handed_over'] as const, 'RECEIPT');
  const delivery = r.delivery === null ? null : oneOf(r.delivery, ['UNKNOWN', 'CLIENT_REPORTED_RECEIVED'] as const, 'RECEIPT');
  const why = r.why === null ? null
    : oneOf(r.why, ['speech_to_her_while_typing', 'tool_unavailable', 'stopped'] as const, 'RECEIPT');
  if (state === 'unsent' ? delivery !== null || why === null
    : state === 'sent' ? delivery === null || why !== null
      : delivery !== 'UNKNOWN' || why !== null) fail('RECEIPT');
  return Object.freeze({ iface: iface(r), kind: 'write_receipt', ...ref(r), action: label(r.action, EDGE_LIMITS.idBytes, 'REF'),
    nonce: nonce(r.nonce), state, delivery, why,
    typing_s: r.typing_s === undefined || r.typing_s === null ? null : finite(r.typing_s, 0, 86_400, 'RECEIPT'),
    t: edgeTime(r.t), clock: label(r.clock, EDGE_LIMITS.labelBytes, 'TIME') });
}

function decodeLinkEcho(input: unknown): LinkEchoRecord {
  const r = closedRecord(input, ['iface', 'kind', 'body_id', 'session', 'seq', 'nonce', 'clocks']);
  const clocks = labelMap(r.clocks, edgeTime);
  if (Object.keys(clocks).length === 0) fail('LINK');
  return Object.freeze({ iface: iface(r), kind: 'link_echo', ...ref(r), nonce: nonce(r.nonce), clocks });
}

const eyeVersion = (r: Record<string, unknown>): typeof EYE_IFACE => { if (r.iface !== EYE_IFACE) fail('IFACE_VERSION'); return EYE_IFACE; };
const eyeCause = (value: unknown) => oneOf(value, ['brighter', 'darker', 'motion'] as const, 'EYE_CAUSE');
const shortCode = (value: unknown): string => {
  if (typeof value !== 'string' || !/^[A-Za-z0-9_.-]{1,40}$/.test(value)) fail('EYE_CODE');
  return value;
};
function nullableCommand(r: Record<string, unknown>, actionKey: string, nonceKey: string) {
  const action = r[actionKey] === null ? null : label(r[actionKey], EDGE_LIMITS.idBytes, 'REF');
  const secret = r[nonceKey] === null ? null : nonce(r[nonceKey]);
  if ((action === null) !== (secret === null)) fail('EYE_COMMAND_REF');
  return { action, nonce: secret };
}
function decodeReflexAssessment(value: unknown): EyeReflexAssessment | null {
  if (value === null) return null;
  const numeric = ['I', 'S', 'U', 'n', 'q', 'A', 'H', 'g', 'E', 'Eg', 'threshold'] as const;
  const r = closedRecord(value, ['evaluated', 'why_not', 'mode', 'params_version', 'action'], [...numeric, 'reached']);
  const evaluated = bool(r.evaluated), why_not = r.why_not === null ? null
    : oneOf(r.why_not, ['self_caused', 'darker', 'late', 'no_settings', 'link_down', 'mode_off'] as const, 'EYE_REFLEX');
  const mode = r.mode === null ? null : oneOf(r.mode, ['off', 'shadow', 'enabled'] as const, 'EYE_REFLEX');
  const params_version = r.params_version === null ? null : oneOf(r.params_version, ['eye-reflex/1'] as const, 'EYE_REFLEX');
  const action = oneOf(r.action, ['none', 'shadow', 'opening'] as const, 'EYE_REFLEX');
  const base = { evaluated, why_not, mode, params_version, action };
  if (!evaluated) {
    if (why_not === null || action !== 'none' || [...numeric, 'reached'].some(key => Object.hasOwn(r, key))) fail('EYE_REFLEX');
    return Object.freeze(base);
  }
  if (why_not !== null || mode === null || mode === 'off' || params_version === null
    || numeric.some(key => !Object.hasOwn(r, key)) || !Object.hasOwn(r, 'reached')) fail('EYE_REFLEX');
  const reached = bool(r.reached);
  if (action !== (mode === 'shadow' ? 'shadow' : reached ? 'opening' : 'none')) fail('EYE_REFLEX');
  return Object.freeze({ ...base, I: probability(r.I), S: probability(r.S), U: probability(r.U),
    n: integer(r.n, 0, Number.MAX_SAFE_INTEGER), q: probability(r.q), A: probability(r.A), H: probability(r.H),
    g: finite(r.g, .5, 2), E: probability(r.E), Eg: finite(r.Eg, 0, 2), threshold: finite(r.threshold, Number.MIN_VALUE, Number.MAX_VALUE), reached });
}
function decodeEyeRecord(input: unknown, kind: EyeRecord['kind']): EyeRecord {
  const common = ['iface', 'kind', 'body_id', 'session', 'seq', 'clock'];
  if (kind === 'wake_request') {
    const r = closedRecord(input, [...common, 'sense', 'cause', 'magnitude', 'suddenness', 'late', 'repeats', 'reflex',
      'self_caused', 'self_caused_by', 'close_action', 'close_nonce', 't', 't_evaluated', 't_reported']);
    const version = eyeVersion(r); if (r.sense !== 'camera') fail('UNSUPPORTED_SENSE');
    const cause = eyeCause(r.cause), magnitude = finite(r.magnitude, -Number.MAX_VALUE, Number.MAX_VALUE, 'EYE_MAGNITUDE');
    if ((cause === 'brighter' && magnitude < 0) || (cause === 'darker' && magnitude > 0)
      // The edge's normalized cell-delta statistic is not a probability and may exceed 1.
      || (cause === 'motion' && magnitude < 0)) fail('EYE_MAGNITUDE');
    const t = edgeTime(r.t), t_evaluated = edgeTime(r.t_evaluated), t_reported = edgeTime(r.t_reported);
    if (t > t_evaluated || t_evaluated > t_reported) fail('TIME');
    const self_caused = bool(r.self_caused), self_caused_by = r.self_caused_by === null ? null
      : oneOf(r.self_caused_by, ['screen', 'case_lights', 'both'] as const, 'EYE_SELF_CAUSE');
    if (self_caused !== (self_caused_by !== null)) fail('EYE_SELF_CAUSE');
    const close = nullableCommand(r, 'close_action', 'close_nonce');
    return Object.freeze({ iface: version, kind, sense: 'camera', ...ref(r), cause, magnitude, suddenness: probability(r.suddenness),
      late: bool(r.late), repeats: r.repeats === null ? null : integer(r.repeats, 0, Number.MAX_SAFE_INTEGER),
      reflex: decodeReflexAssessment(r.reflex), self_caused, self_caused_by, close_action: close.action, close_nonce: close.nonce,
      t, t_evaluated, t_reported, clock: label(r.clock, EDGE_LIMITS.labelBytes, 'TIME') });
  }
  if (kind === 'sensory_status') {
    const r = closedRecord(input, [...common, 'sense', 'action', 'nonce', 'state', 'frame_ready', 'why', 't']);
    const version = eyeVersion(r); if (r.sense !== 'camera') fail('UNSUPPORTED_SENSE');
    const state = oneOf(r.state, ['closed', 'opening', 'open', 'failed', 'unknown'] as const, 'EYE_STATE'), frame_ready = bool(r.frame_ready);
    if (frame_ready && state !== 'closed' && state !== 'open') fail('EYE_FRAME');
    return Object.freeze({ iface: version, kind, sense: 'camera', ...ref(r), ...nullableCommand(r, 'action', 'nonce'), state, frame_ready,
      why: r.why === null ? null : shortCode(r.why), t: edgeTime(r.t), clock: label(r.clock, EDGE_LIMITS.labelBytes, 'TIME') });
  }
  const r = closedRecord(input, [...common, 'outcome', 'frame_ready', 'cause', 'request_session', 'request_seq', 'close_action', 'close_nonce',
    'params_version', 'switch_s', 'first_frame_s', 'why', 't']);
  const outcome = oneOf(r.outcome, ['opened', 'failed'] as const, 'EYE_OUTCOME'), frame_ready = bool(r.frame_ready);
  if (outcome === 'opened' ? !frame_ready || r.first_frame_s === null || r.why !== null : frame_ready || r.first_frame_s !== null || r.why === null) fail('EYE_FRAME');
  return Object.freeze({ iface: eyeVersion(r), kind, ...ref(r), outcome, frame_ready, cause: eyeCause(r.cause),
    request_session: label(r.request_session, EDGE_LIMITS.idBytes, 'REF'), request_seq: integer(r.request_seq, 0, Number.MAX_SAFE_INTEGER),
    close_action: label(r.close_action, EDGE_LIMITS.idBytes, 'REF'), close_nonce: nonce(r.close_nonce),
    params_version: oneOf(r.params_version, ['eye-reflex/1'] as const, 'EYE_REFLEX'), switch_s: finite(r.switch_s, 0, 86400),
    first_frame_s: r.first_frame_s === null ? null : finite(r.first_frame_s, 0, 86400), why: r.why === null ? null : shortCode(r.why),
    t: edgeTime(r.t), clock: label(r.clock, EDGE_LIMITS.labelBytes, 'TIME') });
}

/** Exact v0.4 settings shape; not permission to enable a device reflex. */
export function checkEyeReflexSettings(value: unknown): EyeReflexSettings {
  const r = closedRecord(value, ['params', 'mode', 'q', 'A', 'H']), p = closedRecord(r.params,
    ['version', 'intensity_cap', 'repeat_discount', 'window_s', 'threshold', 'arousal_neutral']);
  const mode = closedRecord(r.mode, ['light', 'motion']), q = closedRecord(r.q, ['light', 'motion']);
  const item = (v: unknown) => {
    if (v === null) return null;
    const x = closedRecord(v, ['value', 'until', 'clock']);
    return Object.freeze({ value: probability(x.value), until: x.until === null ? null : edgeTime(x.until), clock: label(x.clock, EDGE_LIMITS.labelBytes, 'TIME') });
  };
  return Object.freeze({ params: Object.freeze({ version: oneOf(p.version, ['eye-reflex/1'] as const, 'EYE_REFLEX'),
    intensity_cap: finite(p.intensity_cap, 1, Number.MAX_VALUE), repeat_discount: finite(p.repeat_discount, Number.MIN_VALUE, 1),
    window_s: finite(p.window_s, Number.MIN_VALUE, 86400), threshold: finite(p.threshold, Number.MIN_VALUE, Number.MAX_VALUE),
    arousal_neutral: probability(p.arousal_neutral) }), mode: Object.freeze({ light: oneOf(mode.light, ['off', 'shadow', 'enabled'] as const, 'EYE_REFLEX'),
      motion: oneOf(mode.motion, ['off', 'shadow'] as const, 'EYE_REFLEX') }), q: Object.freeze({ light: item(q.light), motion: item(q.motion) }),
    A: r.A === null ? null : probability(r.A), H: probability(r.H) });
}

/** Decodes exactly one record into a fresh frozen copy, or throws a SensoryError with a stable code. */
export function decodeEdgeRecord(input: unknown): EdgeRecord {
  // No proxy trap or getter runs before the closed copy (Core's inbox-cue-ingress.ts rule).
  if (input === null || typeof input !== 'object' || Array.isArray(input) || isProxy(input)) fail('SHAPE');
  const kind = Object.getOwnPropertyDescriptor(input, 'kind');
  if (!kind || !Object.hasOwn(kind, 'value')) fail('SHAPE');
  switch (kind.value) {
    case 'scene_snapshot': return decodeVisualSceneRecord(input);
    case 'visual_semantic': return decodeVisualSemanticRecord(input);
    case 'look_result': case 'visual_attention': return decodeVisualRecord(input);
    case 'observed': case 'predicted': case 'inferred': return decodeHeard(input);
    case 'text_arrival': return decodeArrival(input);
    case 'read_result': return decodeRead(input);
    case 'playback': return decodePlayback(input);
    case 'body_vocalization': return decodeBodyVocalization(input);
    case 'write_receipt': return decodeReceipt(input);
    case 'link_echo': return decodeLinkEcho(input);
    case 'affect_features': return decodeAffectFeatures(input);
    case 'ambient_observation': return decodeAmbientObservation(input);
    case 'body_summary': return decodeEdgeBodySummary(input);
    case 'body_control_receipt': return decodeEdgeBodyControlReceipt(input);
    case 'wake_request': case 'reflex_open': case 'sensory_status': return decodeEyeRecord(input, kind.value);
    default: return fail('UNKNOWN_RECORD_KIND');
  }
}

/** Closed command copy. Optional voice intent is bound to this SAY text and nonce, never to WRITE. */
export function checkEffectorCommand(command: EffectorCommand): EffectorCommand {
  if (command === null || typeof command !== 'object' || isProxy(command)) fail('SHAPE');
  const kind = Object.getOwnPropertyDescriptor(command, 'kind')?.value as unknown;
  const required = ['iface', 'kind', 'body_id', 'session', 'action', 'nonce'];
  if (kind === 'look' || kind === 'set_gaze') return checkVisualCommand(command);
  if (kind === 'body_control') return checkEdgeBodyControl(command);
  if (kind === 'close_eyes' || kind === 'open_eyes') {
    const r = closedRecord(command, required, kind === 'close_eyes' ? ['reason', 'reflex'] : ['reason']);
    return Object.freeze({ iface: eyeVersion(r), kind, body_id: label(r.body_id, EDGE_LIMITS.idBytes, 'REF'),
      session: label(r.session, EDGE_LIMITS.idBytes, 'REF'), action: label(r.action, EDGE_LIMITS.idBytes, 'REF'), nonce: nonce(r.nonce),
      ...(r.reason === undefined ? {} : { reason: shortCode(r.reason) }), ...(r.reflex === undefined ? {} : { reflex: checkEyeReflexSettings(r.reflex) }) });
  }
  const r = kind === 'say' ? closedRecord(command, [...required, 'text', 'lang'], ['prosody', 'priority', 'floor_function', 'floor_parent'])
    : kind === 'write' ? closedRecord(command, [...required, 'text', 'device'])
      : closedRecord(command, [...required, 'device', 'item', 'from']);
  const base = { iface: iface(r), body_id: label(r.body_id, EDGE_LIMITS.idBytes, 'REF'),
    session: label(r.session, EDGE_LIMITS.idBytes, 'REF'), action: label(r.action, EDGE_LIMITS.idBytes, 'REF'),
    nonce: nonce(r.nonce) };
  switch (r.kind) {
    case 'say': {
      const prosody = Object.hasOwn(r, 'prosody') ? speechProsody(r.prosody) : undefined;
      const parent = Object.hasOwn(r, 'floor_parent') ? closedRecord(r.floor_parent, ['action', 'nonce']) : undefined;
      return Object.freeze({ ...base, kind: 'say',
        ...(Object.hasOwn(r, 'floor_function') ? { floor_function: oneOf(r.floor_function, ['answer', 'thinking'] as const, 'FLOOR_FUNCTION') } : {}),
        ...(parent ? { floor_parent: Object.freeze({ action: label(parent.action, EDGE_LIMITS.idBytes, 'REF'), nonce: nonce(parent.nonce) }) } : {}), text: text(r.text, EDGE_LIMITS.sayBytes, 'SAY_TEXT'), lang: lang(r.lang),
        ...(prosody === undefined ? {} : { prosody }),
        ...(Object.hasOwn(r, 'priority') ? { priority: oneOf(r.priority, ['normal', 'urgent'] as const, 'PRIORITY') } : {}) });
    }
    case 'write': {
      if (r.device !== 'chat') fail('DEVICE');
      // Preserve the existing Core writing contract, including an escaped NUL accepted by V5/liveText.
      if (!liveText(r.text)) fail('WRITE_TEXT');
      const body = r.text;
      return Object.freeze({ ...base, kind: 'write', device: 'chat', text: body });
    }
    case 'read': return Object.freeze({ ...base, kind: 'read', device: oneOf(r.device, ['chat', 'mail'] as const, 'DEVICE'),
      item: label(r.item, EDGE_LIMITS.idBytes, 'REF'), from: integer(r.from, 0, 1 << 20, 'READ_RANGE') });
    default: return fail('COMMAND_KIND');
  }
}

function speechProsody(value: unknown): SpeechProsody {
  const p = closedRecord(value, [], ['rate', 'pitch', 'energy'], 'PROSODY');
  if (Object.keys(p).length === 0) fail('PROSODY');
  return Object.freeze({
    ...(Object.hasOwn(p, 'rate') ? { rate: finite(p.rate, -1, 1, 'PROSODY') } : {}),
    ...(Object.hasOwn(p, 'pitch') ? { pitch: finite(p.pitch, -1, 1, 'PROSODY') } : {}),
    ...(Object.hasOwn(p, 'energy') ? { energy: finite(p.energy, -1, 1, 'PROSODY') } : {}),
  });
}
/** Closed separate wire; never pass a preparation through action/nonce dedup or the effector ledger. */
export function checkSpeechPreparationMessage(value: unknown): SpeechPreparationMessage {
  if (value === null || typeof value !== 'object' || isProxy(value)) fail('SPEECH_PREPARATION_SHAPE');
  const kind = Object.getOwnPropertyDescriptor(value, 'kind')?.value as unknown;
  if (kind !== 'prepare_say' && kind !== 'drop_prepared_say') fail('SPEECH_PREPARATION_KIND');
  const required = ['iface', 'kind', 'body_id', 'session', 'parent_action', 'parent_nonce', 'next_action', 'next_nonce'];
  const r = closedRecord(value, kind === 'prepare_say' ? [...required, 'text', 'lang', 'ttl_ms'] : required,
    kind === 'prepare_say' ? ['prosody', 'priority'] : [], 'SPEECH_PREPARATION_SHAPE');
  if (r.iface !== SPEECH_PREPARATION_IFACE) fail('SPEECH_PREPARATION_IFACE');
  const scope: SpeechPreparationScope = Object.freeze({ iface: SPEECH_PREPARATION_IFACE,
    body_id: label(r.body_id, EDGE_LIMITS.idBytes, 'REF'), session: label(r.session, EDGE_LIMITS.idBytes, 'REF'),
    parent_action: label(r.parent_action, EDGE_LIMITS.idBytes, 'REF'), parent_nonce: nonce(r.parent_nonce),
    next_action: label(r.next_action, EDGE_LIMITS.idBytes, 'REF'), next_nonce: nonce(r.next_nonce) });
  if (kind === 'drop_prepared_say') return Object.freeze({ ...scope, kind });
  return Object.freeze({ ...scope, kind, text: text(r.text, EDGE_LIMITS.sayBytes, 'SAY_TEXT'), lang: lang(r.lang),
    ...(Object.hasOwn(r, 'prosody') ? { prosody: speechProsody(r.prosody) } : {}),
    ...(Object.hasOwn(r, 'priority') ? { priority: oneOf(r.priority, ['normal', 'urgent'] as const, 'PRIORITY') } : {}),
    ttl_ms: integer(r.ttl_ms, 1, 300_000, 'SPEECH_PREPARATION_TTL') });
}
