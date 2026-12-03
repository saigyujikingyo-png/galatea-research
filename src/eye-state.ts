/** V1b's pure projection of already validated, journal-ordered events. No I/O, clocks,
 * device commands, model opportunities or affect-network calls. The original journal
 * remains authoritative; replay these typed events and coverage commits to rebuild.
 * Sequence admission and the existing command once ledger belong to the caller. */
import type { RecordRef } from './edge-percept-contract.ts';

export type EyeCause = 'brighter' | 'darker' | 'motion';
export type EyeHabitClass = 'light' | 'motion';
export type EyeStrength = 'weak' | 'medium' | 'strong';
export const EYE_PARAMETERS = Object.freeze({
  version: 'eye-reflex/1' as const, intensity_cap: 3, repeat_discount: 0.5,
  window_s: 300, threshold: 0.8, arousal_neutral: 0.5, close_intent_default: 0.5,
});
export type EyeBinding = Readonly<{ body_id: string; session: string; clock: string }>;
export type EyeCommandRef = Readonly<{ action: string; nonce: string }>;
export type EyeScalarSource = Readonly<{ value: number; source: string }>;
export type EyeExpectation = Readonly<{ start: number; end: number; q: number; clock: string; source: string }>;
/** Exact existing downstream shape. Validity/calibration is checked by the original codec.
 * Holding this data is not dispatch or permission to enable a reflex. */
export type EyeReflexSettings = Readonly<{
  params: Readonly<{ version: 'eye-reflex/1'; intensity_cap: number; repeat_discount: number;
    window_s: number; threshold: number; arousal_neutral: number }>;
  mode: Readonly<{ light: 'off' | 'shadow' | 'enabled'; motion: 'off' | 'shadow' }>;
  q: Readonly<Record<EyeHabitClass, Readonly<{ value: number; until: number | null; clock: string }> | null>>;
  A: number | null; H: number;
}>;
export type EyeRequestEvidence = Readonly<RecordRef & {
  cause: EyeCause; t_evaluated: number; clock: string; self_caused: boolean;
}>;
export type EyeWakeRequest = Readonly<EyeRequestEvidence & {
  kind: 'wake_request'; magnitude: number; suddenness: number; late: boolean; repeats: number | null;
  self_caused_by: null | 'screen' | 'case_lights' | 'both';
  close_action: string | null; close_nonce: string | null;
  /** t is a detector-support start, not the inferred physical onset. All times are edge seconds. */
  t: number; t_reported: number;
  reflex: Readonly<{ evaluated: boolean; mode: 'off' | 'shadow' | 'enabled' | null;
    action: 'none' | 'shadow' | 'opening'; reached?: boolean }> | null;
}>;
export type EyeReflexOpen = Readonly<RecordRef & {
  kind: 'reflex_open'; outcome: 'opened' | 'failed'; frame_ready: boolean; cause: EyeCause;
  request_session: string; request_seq: number; close_action: string; close_nonce: string;
  t: number; clock: string; why: string | null;
}>;
export type EyeSensoryStatus = Readonly<RecordRef & {
  kind: 'sensory_status'; state: 'closed' | 'opening' | 'open' | 'failed' | 'unknown';
  frame_ready: boolean; action: string | null; nonce: string | null;
  t: number; clock: string; why: string | null;
}>;
export type EyeSleep = Readonly<{ bound: false; source: 'UNBOUND' }>
  | Readonly<{ bound: true; asleep: boolean; source: string }>;
export type EyeEvent = EyeWakeRequest | EyeReflexOpen | EyeSensoryStatus
  | Readonly<EyeBinding & { kind: 'bind_session'; seq: number }>
  | Readonly<EyeBinding & EyeCommandRef & { kind: 'close_eyes'; origin: 'subject' | 'engineering' | 'sleep' | 'maintain';
      determined?: boolean; reflex?: EyeReflexSettings }>
  | Readonly<EyeBinding & EyeCommandRef & { kind: 'open_eyes'; origin: 'subject' | 'engineering' | 'wake' }>
  | Readonly<{ kind: 'sleep'; value: EyeSleep }>
  | Readonly<{ kind: 'body_wake' }>
  | Readonly<{ kind: 'expectation'; habit: EyeHabitClass; value: EyeExpectation | null }>
  | Readonly<{ kind: 'arousal'; value: EyeScalarSource }>;

export type EyeAssessment = Readonly<{
  I: number; U: number; n: number; q: number; q_source: string; s: number; level: EyeStrength;
  A: number; A_source: string; H: number; params_version: 'eye-reflex/1';
  magnitude_unit: 'delta-ln-light' | 'motion-ratio'; threshold: number; threshold_source: string;
}>;
export type EyeAttentionEntry = Readonly<{ ref: RecordRef; cause: EyeCause; t: number; t_evaluated: number;
  strength: EyeAssessment; reflex_opened: boolean }>;
export type EyeAttentionItem = Readonly<{ cause: EyeCause; count: number; strongest: EyeStrength;
  max_strength: number; latest_t: number; latest_t_evaluated: number; reflex_opened: boolean;
  refs: readonly RecordRef[] }>;
export type EyeAttentionCapture = Readonly<{ items: readonly EyeAttentionItem[]; coveredRefs: readonly RecordRef[] }>;
export type EyeHistory = Readonly<
  { kind: 'visual_request'; request: EyeWakeRequest; assessment: EyeAssessment; sleep_source: string }
  | { kind: 'eye_intent'; choice: 'closed' | 'open'; origin: 'subject' | 'engineering'; command: EyeCommandRef }
  | { kind: 'eye_reflex_opened' | 'eye_reflex_failed'; report: EyeReflexOpen }
  | { kind: 'sleep_visual_summary'; counts: Readonly<Record<EyeCause, number>>; total: number }
>;
export type EyeShadowPulse = Readonly<{ kind: 'eye-arousal-shadow'; ref: RecordRef; cause: EyeCause;
  t: number; t_evaluated: number; strength: number; A: number; A_source: string;
  delivery: 'SHADOW_ONLY'; affectConsumer: 'UNBOUND' }>;
export type EyeState = Readonly<{
  binding: EyeBinding | null;
  intent: Readonly<{ state: 'UNSET' | 'CLOSED' | 'OPEN'; source: 'UNBOUND' | 'subject' | 'engineering' | 'reflex-confirmed'; H: number }>;
  sleep: EyeSleep;
  device: Readonly<{ state: EyeSensoryStatus['state']; frame_ready: boolean; why: string | null; ref: RecordRef | null }>;
  command: (EyeCommandRef & Readonly<{ kind: 'close_eyes' | 'open_eyes' }>) | null;
  close: EyeCommandRef | null; settings: EyeReflexSettings | null;
  opening: Readonly<{ ref: RecordRef; cause: EyeCause; close_action: string; close_nonce: string }> | null;
  arousal: EyeScalarSource; motion_threshold: EyeScalarSource;
  expectations: Readonly<Record<EyeHabitClass, EyeExpectation | null>>;
  pending: readonly EyeAttentionEntry[];
  sleepSummary: Readonly<Record<EyeCause, number>>;
  selfCausedCount: number; repeatsMismatchCount: number;
}>;
export type EyeReduction = Readonly<{ state: EyeState; history: readonly EyeHistory[]; pulse: EyeShadowPulse | null;
  assessment: EyeAssessment | null; status: 'applied' | 'duplicate' | 'foreign'; opensOpportunity: false }>;

function fail(): never { throw new Error('EYE_STATE_INVALID'); }
function finite(value: number): void { if (!Number.isFinite(value)) fail(); }
function time(value: number): void { finite(value); if (value < 0) fail(); }
function unit(value: number): void { finite(value); if (value < 0 || value > 1) fail(); }
function seq(value: number): void { if (!Number.isSafeInteger(value) || value < 0) fail(); }
function label(value: string): void { if (typeof value !== 'string' || value.length === 0 || value.includes('\0')) fail(); }
function freeze<T>(value: T): T {
  if (value !== null && typeof value === 'object') {
    for (const child of Object.values(value)) freeze(child);
    Object.freeze(value);
  }
  return value;
}
const copy = <T>(value: T): T => structuredClone(value);
const habit = (cause: EyeCause): EyeHabitClass => cause === 'motion' ? 'motion' : 'light';
const ref = (value: RecordRef): RecordRef => ({ body_id: value.body_id, session: value.session, seq: value.seq });
const refKey = (value: RecordRef): string => JSON.stringify([value.body_id, value.session, value.seq]);
const commandMatches = (a: EyeCommandRef | null, action: string | null, nonce: string | null): boolean =>
  a !== null && a.action === action && a.nonce === nonce;
const emptyCounts = (): Record<EyeCause, number> => ({ brighter: 0, darker: 0, motion: 0 });
const isAsleep = (state: EyeState): boolean => state.sleep.bound && state.sleep.asleep;
const countTotal = (counts: Readonly<Record<EyeCause, number>>): number => counts.brighter + counts.darker + counts.motion;
function result(state: EyeState, history: readonly EyeHistory[] = [], pulse: EyeShadowPulse | null = null,
  assessment: EyeAssessment | null = null, status: EyeReduction['status'] = 'applied'): EyeReduction {
  return freeze(copy({ state, history, pulse, assessment, status, opensOpportunity: false }));
}
function sameBinding(state: EyeState, value: EyeBinding): boolean {
  return state.binding !== null && state.binding.body_id === value.body_id && state.binding.session === value.session
    && state.binding.clock === value.clock;
}
function validateBinding(value: EyeBinding): void { label(value.body_id); label(value.session); label(value.clock); }
function validateRequest(value: EyeWakeRequest): void {
  seq(value.seq); finite(value.magnitude); unit(value.suddenness);
  time(value.t); time(value.t_evaluated); time(value.t_reported);
  if (value.t > value.t_evaluated || value.t_evaluated > value.t_reported
    || (value.cause === 'brighter' && value.magnitude < 0) || (value.cause === 'darker' && value.magnitude > 0)
    || (value.cause === 'motion' && value.magnitude < 0)
    || value.self_caused !== (value.self_caused_by !== null)) fail();
  if (value.repeats !== null) seq(value.repeats);
}

/** The motion denominator is the existing edge parameter, explicitly bound by the
 * constructor. It is not a seventh Core behavior constant. No real sleep source is assumed. */
export function createEyeState(options: Readonly<{ motion_threshold: EyeScalarSource }>): EyeState {
  finite(options.motion_threshold.value); label(options.motion_threshold.source);
  if (options.motion_threshold.value <= 0) fail();
  return freeze({ binding: null, intent: { state: 'UNSET', source: 'UNBOUND', H: EYE_PARAMETERS.close_intent_default },
    sleep: { bound: false, source: 'UNBOUND' }, device: { state: 'unknown', frame_ready: false, why: null, ref: null },
    command: null, close: null, settings: null, opening: null,
    arousal: { value: EYE_PARAMETERS.arousal_neutral, source: 'neutral-config' }, motion_threshold: copy(options.motion_threshold),
    expectations: { light: null, motion: null }, pending: [], sleepSummary: emptyCounts(), selfCausedCount: 0, repeatsMismatchCount: 0 });
}

/** priorRequests is the ORIGINAL journal's already recorded prefix, not edge n.
 * A wake request requires an explicit prefix (an empty first prefix is valid).
 * It identifies exact request replays; other records use the caller's original
 * admission/once path. Wire seq is identity, not journal order or a high-water gate.
 * No second repetition ledger is retained. Different clock/session domains are
 * never compared; the caller must not inject later journal rows during replay. */
export function reduceEyeState(state: EyeState, event: EyeEvent,
  priorRequests?: readonly EyeRequestEvidence[], nativeBodyAsleep = false): EyeReduction {
  if (event.kind === 'bind_session') {
    validateBinding(event); seq(event.seq);
    if (sameBinding(state, event)) return result(state, [], null, null, 'duplicate');
    return result({ ...state, binding: { body_id: event.body_id, session: event.session, clock: event.clock },
      command: null, close: null, settings: null, opening: null, expectations: { light: null, motion: null },
      device: { state: 'unknown', frame_ready: false, why: null, ref: null } });
  }
  if (event.kind === 'expectation') {
    if (event.value !== null) {
      time(event.value.start); time(event.value.end); unit(event.value.q); label(event.value.clock); label(event.value.source);
      if (event.value.end < event.value.start) fail();
    }
    return result({ ...state, expectations: { ...state.expectations, [event.habit]: copy(event.value) } });
  }
  if (event.kind === 'arousal') {
    unit(event.value.value); label(event.value.source);
    return result({ ...state, arousal: copy(event.value) });
  }
  if (event.kind === 'sleep' || event.kind === 'body_wake') {
    const sleep = event.kind === 'sleep' ? copy(event.value) : state.sleep;
    label(sleep.source);
    // A real Body wake can settle an unbound eye. A still-sleeping independent source retains its counts.
    const waking = !nativeBodyAsleep && (sleep.bound ? !sleep.asleep : event.kind === 'body_wake');
    const total = countTotal(state.sleepSummary);
    const history: EyeHistory[] = waking && total > 0
      ? [{ kind: 'sleep_visual_summary', counts: copy(state.sleepSummary), total }] : [];
    return result({ ...state, sleep, sleepSummary: waking ? emptyCounts() : state.sleepSummary }, history);
  }
  validateBinding(event);
  if (!sameBinding(state, event)) return result(state, [], null, null, 'foreign');
  if (event.kind === 'close_eyes' || event.kind === 'open_eyes') {
    label(event.action); label(event.nonce);
    if (commandMatches(state.command, event.action, event.nonce)) return result(state, [], null, null, 'duplicate');
    const command = { kind: event.kind, action: event.action, nonce: event.nonce };
    if (event.kind === 'close_eyes') {
      const own = event.origin === 'subject' || event.origin === 'engineering';
      const intent = own ? { state: 'CLOSED' as const, source: event.origin as 'subject' | 'engineering',
        H: event.determined ? 1 : EYE_PARAMETERS.close_intent_default } : state.intent;
      return result({ ...state, command, close: { action: event.action, nonce: event.nonce }, opening: null, intent,
        settings: event.reflex === undefined ? state.settings : copy(event.reflex) },
      own ? [{ kind: 'eye_intent', choice: 'closed', origin: event.origin as 'subject' | 'engineering', command }] : []);
    }
    const own = event.origin !== 'wake';
    return result({ ...state, command, close: null, settings: null, opening: null,
      intent: own ? { ...state.intent, state: 'OPEN', source: event.origin as 'subject' | 'engineering' } : state.intent },
    own ? [{ kind: 'eye_intent', choice: 'open', origin: event.origin as 'subject' | 'engineering', command }] : []);
  }
  seq(event.seq);
  if (event.kind === 'sensory_status') {
    time(event.t);
    if (event.action !== null || event.nonce !== null) {
      if (!commandMatches(state.command, event.action, event.nonce)) return result(state);
    }
    const refused = event.why === 'reflex_shape' || event.why === 'reflex_range' || event.why === 'reflex_not_calibrated';
    return result({ ...state, device: { state: event.state, frame_ready: event.frame_ready, why: event.why, ref: ref(event) },
      settings: event.state === 'open' || refused ? null : state.settings });
  }
  if (event.kind === 'reflex_open') {
    time(event.t); seq(event.request_seq);
    const pending = state.opening;
    const matches = commandMatches(state.close, event.close_action, event.close_nonce) && pending !== null
      && pending.ref.body_id === event.body_id && pending.ref.session === event.request_session
      && event.request_session === event.session && pending.ref.seq === event.request_seq && pending.cause === event.cause
      && pending.close_action === event.close_action && pending.close_nonce === event.close_nonce;
    if (!matches || (event.outcome === 'opened' && !event.frame_ready)) return result(state);
    if (event.outcome === 'failed') return result({ ...state, opening: null,
      device: { state: 'closed', frame_ready: false, why: event.why, ref: ref(event) } }, [{ kind: 'eye_reflex_failed', report: copy(event) }]);
    return result({ ...state, close: null, settings: null, opening: null,
      intent: { ...state.intent, state: 'OPEN', source: 'reflex-confirmed' },
      device: { state: 'open', frame_ready: true, why: null, ref: ref(event) },
      pending: state.pending.map(entry => refKey(entry.ref) === refKey(pending.ref) ? { ...entry, reflex_opened: true } : entry) },
    [{ kind: 'eye_reflex_opened', report: copy(event) }]);
  }
  validateRequest(event);
  if (priorRequests === undefined) throw new Error('EYE_JOURNAL_PREFIX_REQUIRED');
  if (priorRequests.some(previous => refKey(previous) === refKey(event))) return result(state, [], null, null, 'duplicate');
  const seen = new Set<string>();
  let n = 0;
  for (const previous of priorRequests) {
    const key = refKey(previous);
    if (seen.has(key)) continue;
    seen.add(key);
    if (previous.body_id === event.body_id && previous.session === event.session && previous.clock === event.clock
      && !previous.self_caused && habit(previous.cause) === habit(event.cause)
      && previous.t_evaluated >= event.t_evaluated - EYE_PARAMETERS.window_s && previous.t_evaluated < event.t_evaluated) n++;
  }
  const expectation = state.expectations[habit(event.cause)];
  const expected = expectation !== null && expectation.clock === event.clock
    && expectation.start <= event.t_evaluated && event.t_evaluated <= expectation.end;
  const q = expected ? expectation.q : 0;
  const q_source = expected ? expectation.source : expectation === null ? 'UNBOUND'
    : expectation.clock !== event.clock ? 'clock-unbound' : 'outside-window';
  const threshold = event.cause === 'motion' ? state.motion_threshold.value : Math.LN2;
  const I = Math.min(EYE_PARAMETERS.intensity_cap, Math.abs(event.magnitude) / threshold) / EYE_PARAMETERS.intensity_cap;
  const U = event.self_caused ? 0 : EYE_PARAMETERS.repeat_discount ** n * (1 - q);
  const s = I * U;
  const assessment: EyeAssessment = { I, U, n, q, q_source, s, level: s < 1 / 3 ? 'weak' : s <= 2 / 3 ? 'medium' : 'strong',
    A: state.arousal.value, A_source: state.arousal.source, H: state.intent.H, params_version: EYE_PARAMETERS.version,
    magnitude_unit: event.cause === 'motion' ? 'motion-ratio' : 'delta-ln-light', threshold,
    threshold_source: event.cause === 'motion' ? state.motion_threshold.source : 'edge-eyelid/LIGHT_THRESHOLD' };
  let next: EyeState = { ...state, repeatsMismatchCount: state.repeatsMismatchCount
    + (event.repeats !== null && event.repeats !== n ? 1 : 0) };
  if (event.self_caused) return result({ ...next, selfCausedCount: state.selfCausedCount + 1 }, [], null, assessment);
  if (nativeBodyAsleep || isAsleep(state)) return result({ ...next, sleepSummary: { ...state.sleepSummary, [event.cause]: state.sleepSummary[event.cause] + 1 } }, [], null, assessment);
  if (state.intent.state !== 'CLOSED') return result(next, [], null, assessment);
  const opening = event.reflex?.evaluated && event.reflex.mode === 'enabled' && event.reflex.reached === true
    && event.reflex.action === 'opening' && !event.late && event.cause !== 'darker'
    && commandMatches(state.close, event.close_action, event.close_nonce);
  if (opening) next = { ...next, opening: { ref: ref(event), cause: event.cause,
    close_action: event.close_action!, close_nonce: event.close_nonce! },
    device: { state: 'opening', frame_ready: false, why: null, ref: ref(event) } };
  next = { ...next, pending: [...state.pending, { ref: ref(event), cause: event.cause, t: event.t,
    t_evaluated: event.t_evaluated, strength: assessment, reflex_opened: false }] };
  return result(next, [{ kind: 'visual_request', request: copy(event), assessment,
    sleep_source: state.sleep.bound ? state.sleep.source : 'UNBOUND' }],
  { kind: 'eye-arousal-shadow', ref: ref(event), cause: event.cause, t: event.t, t_evaluated: event.t_evaluated,
    strength: s, A: state.arousal.value, A_source: state.arousal.source, delivery: 'SHADOW_ONLY', affectConsumer: 'UNBOUND' }, assessment);
}

/** Captures never consume. Each cause is one context item; brighter/darker share
 * habituation but remain distinct attention items. No pulse is generated here. */
export function captureEyeAttention(state: EyeState): EyeAttentionCapture {
  const items: EyeAttentionItem[] = [];
  for (const cause of ['brighter', 'darker', 'motion'] as const) {
    const entries = state.pending.filter(entry => entry.cause === cause);
    if (!entries.length) continue;
    const max = entries.reduce((value, entry) => Math.max(value, entry.strength.s), 0);
    const latest = entries.reduce((a, b) => a.t_evaluated > b.t_evaluated ? a : b);
    items.push({ cause, count: entries.length, strongest: max < 1 / 3 ? 'weak' : max <= 2 / 3 ? 'medium' : 'strong',
      max_strength: max, latest_t: latest.t, latest_t_evaluated: latest.t_evaluated,
      reflex_opened: entries.some(entry => entry.reflex_opened), refs: entries.map(entry => copy(entry.ref)) });
  }
  return freeze({ items, coveredRefs: items.flatMap(item => item.refs) });
}

/** Caller commits only refs actually covered by its successful original cycle.
 * Budget-omitted causes and requests arriving after capture remain pending.
 * Reusing a capture for THINK or replaying this commit never emits another pulse. */
export function commitEyeAttention(state: EyeState, capture: EyeAttentionCapture, coveredRefs: readonly RecordRef[]): EyeState {
  const captured = new Set(capture.coveredRefs.map(refKey));
  const covered = new Set(coveredRefs.map(refKey));
  if ([...covered].some(key => !captured.has(key))) throw new Error('EYE_COVERAGE_NOT_CAPTURED');
  return freeze(copy({ ...state, pending: state.pending.filter(entry => !covered.has(refKey(entry.ref))) }));
}

export function readEyeState(state: EyeState): Readonly<{
  intent: EyeState['intent']; sleep: EyeSleep; device: EyeState['device'];
  desired: 'closed' | 'open' | 'UNBOUND'; reflex_mode: EyeReflexSettings['mode'];
  A: EyeScalarSource; affectConsumer: 'UNBOUND'; opensOpportunity: false;
}> {
  const desired = isAsleep(state) || state.intent.state === 'CLOSED' ? 'closed'
    : state.intent.state === 'OPEN' || state.sleep.bound ? 'open' : 'UNBOUND';
  // A view of already supplied settings, never a command or an implicit grant.
  const reflex_mode: EyeReflexSettings['mode'] = isAsleep(state) || state.settings === null
    ? { light: 'off', motion: 'off' } : copy(state.settings.mode);
  return freeze({ intent: copy(state.intent), sleep: copy(state.sleep), device: copy(state.device), desired,
    reflex_mode, A: copy(state.arousal), affectConsumer: 'UNBOUND', opensOpportunity: false });
}
