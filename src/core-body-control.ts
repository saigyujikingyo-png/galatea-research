import { advanceBodyLoad, validateBodyLoadProfile } from './body-load-dynamics.ts';
import type { BodyLoadNumerics, BodyLoadProfile, BodyLoadState } from './body-load-dynamics.ts';
import { projectBodyLoadDrive } from './body-load-input.ts';
import type { BodyLoadInputChannel, BodyLoadInputResult } from './body-load-input.ts';
import type { BodyChoiceBinding, BodyChoiceContextSource } from './body-choice-context.ts';
import type { BodyChannel, BodyStateOwner } from './body-state.ts';
import { readCognitiveModulationBodySnapshot } from './cognitive-modulation-input.ts';

export const CORE_BODY_CONTROL_LIMITS = Object.freeze({ slots: 16, inputChannels: 7, maxTtlMs: 2000 });
export type BodyMode = 'AWAKE_TALKING' | 'AWAKE_IDLE' | 'NORMAL_SLEEP';
declare const bodyRunHandoffBrand: unique symbol;
/** Original Host-issued RAM identity only; no serializable engineering snapshot. */
export type BodyRunHandoff = Readonly<{ [bodyRunHandoffBrand]: true }>;
export type ControlKind = 'gain' | 'drive' | 'gate' | 'teaching';
export type Signal = Readonly<{ channel: string; value: number }>;
export type BodyControl = Readonly<{
  kind: 'CORE_BODY_CONTROL_V1'; requestId: string; linkSession: string; generation: number; sequence: number;
  binding: BodyChoiceBinding; mode: BodyMode; sourceObservedAtMs: number; sourceExpiresAtMs: number;
  issuedAtMs: number; expiresAtMs: number; remainingTtlMs: number;
  values: Readonly<Record<ControlKind, readonly Signal[] | null>>;
}>;
export type CoreBodyPort = Readonly<{
  captureBody: BodyChoiceContextSource['capture'];
  /** Synchronous handoff only. Call validateBeforeSend at the actual handoff boundary.
   * A true check grants no physical execution or delivery claim. */
  send(packet: BodyControl, validateBeforeSend: () => boolean): 'handed_over' | 'not_sent' | 'unknown';
}>;
export type CoreBodyControlRequest = Readonly<{
  requestId: string; linkSession: string; generation: number; sequence: number;
  mode: BodyMode; expiresAtMs: number;
}>;
export type CoreBodyControlGuard = Readonly<{
  /** Trusted Host clock in the original Body monotonic domain. */
  clock: () => number;
  /** Existing Host request/link/generation/once guard; this module adds no ledger. */
  current: () => boolean;
}>;
export type CoreBodyControlConfig = Readonly<{
  owner: BodyStateOwner; expected: BodyChoiceBinding; inputs: readonly BodyLoadInputChannel[];
  profile: BodyLoadProfile; initialState: BodyLoadState; numerics: BodyLoadNumerics;
  /** Explicit engineering initialization at the first valid live sample, with zero elapsed forcing. */
  startAtFirstSample?: true;
}>;
export type CoreBodyControlAdvance = Readonly<{
  status: 'advanced'; state: BodyLoadState; sourceObservedAtMs: number; sourceExpiresAtMs: number;
}> | Readonly<{ status: 'unavailable'; reason: string; state: null }>;
export type CoreBodyControlSend = Readonly<{
  status: 'handed_over' | 'not_sent' | 'unknown'; packet: BodyControl | null; reason: string | null;
}>;
export type CoreBodyControlSource = Readonly<{
  /** Fixed at construction: one reserve plus fast/slow per configured channel, all [0,1]. */
  controlProfile: readonly Readonly<{ kind: 'drive'; channel: string; unit: 'dimensionless'; low: 0; high: 1 }>[];
  advanceHeld(interval: Readonly<{ fromMs: number; toMs: number }>): CoreBodyControlAdvance;
  disconnect(): void;
  send(request: CoreBodyControlRequest, port: CoreBodyPort, guard: CoreBodyControlGuard): CoreBodyControlSend;
}>;

type Projection = Extract<BodyLoadInputResult, { status: 'available' }>;
type Held = Readonly<{ projection: Projection; asOfMs: number; observedAtMs: number; expiresAtMs: number }>;
const bindingKeys = ['ownerEpoch', 'deviceId', 'sourceId', 'bootId', 'sourceEpoch', 'clockDomain'] as const;
const channelKeys = ['id', 'unit', 'calibrationVersion', 'low', 'high', 'fastTauMs', 'slowTauMs', 'maxAgeMs'] as const;
const sameBinding = (a: BodyChoiceBinding, b: BodyChoiceBinding): boolean => bindingKeys.every(key => a[key] === b[key]);
const sameChannel = (a: BodyChannel, b: BodyChannel): boolean => channelKeys.every(key => a[key] === b[key]);
const validTime = (n: number): boolean => Number.isFinite(n) && n >= 0 && n <= Number.MAX_SAFE_INTEGER;
const validLabel = (s: string): boolean => typeof s === 'string' && s.length > 0 && Buffer.byteLength(s) <= 128 && !/[\ud800-\udfff\u0000]/u.test(s);
const unavailable = (reason: string): CoreBodyControlAdvance => Object.freeze({ status: 'unavailable', reason, state: null });
const sent = (status: CoreBodyControlSend['status'], packet: BodyControl | null, reason: string | null): CoreBodyControlSend =>
  Object.freeze({ status, packet, reason });

/** B7 engineering reserve/load and B9 private control share the calculated state.
 * No learned gain/gate/teaching producer is installed: those groups remain null.
 * Initial reserve and fatigue are explicit engineering conditions, never inferred
 * from temperature. Mode belongs to the Host and is only copied into each packet.
 *
 * Establish the first hold with advanceHeld({fromMs:t,toMs:t}) at snapshot.asOf.
 * Each subsequent interval is the trusted Host's explicit continuous held-input
 * declaration. Sequence continuity detects missed accepted frames, but cannot prove
 * physical sensor continuity. The caller must notify disconnect and must not declare
 * unobserved time covered. A new sample may replace a hold only at its actual asOf
 * boundary; a late endpoint cannot establish earlier forcing.
 *
 * Source loss, UNKNOWN, a gap or rebinding permanently invalidate this instance.
 * Recovery requires a new instance with an explicit engineering initial state and
 * binding. There is no implicit healthy reset, idle/sleep recovery or gap filling.
 * The state already integrated under valid holds may survive their later expiry;
 * each new forcing and control still keeps its own original, exclusive expiry.
 */
export function createCoreBodyControl(config: CoreBodyControlConfig): CoreBodyControlSource {
  if (config.startAtFirstSample !== undefined && config.startAtFirstSample !== true) throw new Error('INVALID_CORE_BODY_CONTROL_CONFIG');
  const firstSampleStart = config.startAtFirstSample === true;
  const profile = validateBodyLoadProfile(config.profile);
  const inputs = Object.freeze(config.inputs.map(input => Object.freeze({ channel: Object.freeze({ ...input.channel }), direction: input.direction })));
  const expected: BodyChoiceBinding = Object.freeze({ ...config.expected });
  const numerics = Object.freeze({ ...config.numerics });
  const owner = config.owner;
  if (inputs.length < 1 || inputs.length > CORE_BODY_CONTROL_LIMITS.inputChannels
    || inputs.length !== profile.channels.length || new Set(inputs.map(i => i.channel.id)).size !== inputs.length
    || profile.channels.some(c => !inputs.some(i => i.channel.id === c.id))
    || bindingKeys.some(key => !validLabel(expected[key]))) throw new Error('INVALID_CORE_BODY_CONTROL_CONFIG');
  let state: BodyLoadState = Object.freeze({ ...config.initialState,
    channels: Object.freeze(config.initialState.channels.map(c => Object.freeze({ ...c }))) });
  let atMs: number | null = null, held: Held | null = null, fault: string | null = null, busy = false;
  const controlProfile = Object.freeze(['reserve', ...profile.channels.flatMap(c => [`fast:${c.id}`, `slow:${c.id}`])]
    .map(channel => Object.freeze({ kind: 'drive' as const, channel, unit: 'dimensionless' as const, low: 0 as const, high: 1 as const })));
  function refuse(reason: string): CoreBodyControlAdvance { fault ??= reason; return unavailable(fault); }
  function read(): Held | null {
    const native = readCognitiveModulationBodySnapshot(owner);
    if (native.status !== 'available') { fault ??= 'owner-unavailable'; return null; }
    const snapshot = native.snapshot, projection = projectBodyLoadDrive(snapshot, expected, inputs);
    if (projection.status !== 'available') { fault ??= projection.reason; return null; }
    const readings = inputs.map(input => snapshot.channels.find(r => r.channel.id === input.channel.id)!);
    // Projection has checked each required VALID reading. Keep the original ms;
    // converting its seconds back to milliseconds can lose fractional-clock bits.
    return Object.freeze({ projection, asOfMs: snapshot.asOfMonotonicMs,
      observedAtMs: Math.min(...readings.map(r => r.observedAtMs!)),
      expiresAtMs: Math.min(...readings.map(r => r.expiresAtMs!)) });
  }
  function advanceHeld(interval: Readonly<{ fromMs: number; toMs: number }>): CoreBodyControlAdvance {
    if (fault !== null) return unavailable(fault);
    if (busy) return refuse('reentrant');
    busy = true;
    try {
      const { fromMs, toMs } = interval;
      if (!validTime(fromMs) || !validTime(toMs) || toMs < fromMs
        || (atMs === null ? !firstSampleStart && fromMs / 1000 !== state.atSeconds : fromMs !== atMs)) return refuse('drive-gap');
      const latest = read();
      if (latest === null) return unavailable(fault!);
      if (latest.asOfMs > toMs) return refuse('future-source');
      if (held === null) {
        if (fromMs !== toMs || latest.asOfMs !== fromMs) return refuse('initial-hold-required');
        // Only the time origin moves. Declared reserve/fatigue remain unchanged; no missing
        // startup interval is integrated and later gaps retain the original refusal.
        const initial = firstSampleStart ? Object.freeze({ ...state, atSeconds: fromMs / 1000 }) : state;
        const initialized = advanceBodyLoad(profile, initial, latest.projection.drive, toMs / 1000, numerics);
        if (initialized.status !== 'advanced') return refuse(initialized.reason);
        state = initialized.state; held = latest; atMs = toMs;
      } else {
        const previous = held;
        const step = latest.projection.sequence - previous.projection.sequence;
        if (step < 0 || step > 1) return refuse('sequence-gap');
        if (latest.asOfMs < previous.asOfMs) return refuse('snapshot-rollback');
        let nextState = state;
        if (step === 1) {
          // Switch at the native asOf boundary, including delayed reception.
          // The new raw reading never supplies forcing before that boundary.
          if (latest.asOfMs < fromMs) return refuse('drive-gap');
          const prior = advanceBodyLoad(profile, nextState, previous.projection.drive, latest.asOfMs / 1000, numerics);
          if (prior.status !== 'advanced') return refuse(prior.reason);
          nextState = prior.state;
        }
        const active = step === 1 ? latest : previous;
        const advanced = advanceBodyLoad(profile, nextState, active.projection.drive, toMs / 1000, numerics);
        if (advanced.status !== 'advanced') return refuse(advanced.reason);
        // Publish atomically only after both sides of a sample transition succeed.
        state = advanced.state; held = active; atMs = toMs;
      }
      return Object.freeze({ status: 'advanced', state, sourceObservedAtMs: held.observedAtMs, sourceExpiresAtMs: held.expiresAtMs });
    } finally { busy = false; }
  }
  function send(requestInput: CoreBodyControlRequest, port: CoreBodyPort, guard: CoreBodyControlGuard): CoreBodyControlSend {
    if (fault !== null) return sent('not_sent', null, fault);
    if (busy) { refuse('reentrant'); return sent('not_sent', null, fault); }
    if (held === null || atMs === null) return sent('not_sent', null, 'initial-hold-required');
    const request = Object.freeze({ ...requestInput });
    if (!validLabel(request.requestId) || !validLabel(request.linkSession)
      || !Number.isSafeInteger(request.generation) || request.generation < 0
      || !Number.isSafeInteger(request.sequence) || request.sequence < 1 || !validTime(request.expiresAtMs)
      || !['AWAKE_TALKING', 'AWAKE_IDLE', 'NORMAL_SLEEP'].includes(request.mode)) return sent('not_sent', null, 'invalid-request');
    busy = true;
    try {
      let capture: ReturnType<CoreBodyPort['captureBody']>, issuedAtMs: number;
      try { capture = port.captureBody(); issuedAtMs = guard.clock(); }
      catch { return sent('not_sent', null, 'capture-unavailable'); }
      if (capture.status !== 'available') return sent('not_sent', null, capture.reason);
      const bodyCapture = capture, observation = bodyCapture.observation, active = held;
      if (!sameBinding(observation.binding, expected) || !inputs.some(i => sameChannel(i.channel, observation.channel))
        || observation.sequence > active.projection.sequence) return sent('not_sent', null, 'capture-mismatch');
      if (!validTime(issuedAtMs) || issuedAtMs < atMs || issuedAtMs < observation.capturedAtMonotonicMs
        || issuedAtMs < active.asOfMs) return sent('not_sent', null, 'clock-invalid');
      const sourceExpiresAtMs = Math.min(active.expiresAtMs, observation.expiresAtMs);
      const expiresAtMs = Math.min(request.expiresAtMs, issuedAtMs + CORE_BODY_CONTROL_LIMITS.maxTtlMs, sourceExpiresAtMs);
      if (issuedAtMs >= expiresAtMs) return sent('not_sent', null, 'expired');
      const drive = Object.freeze([Object.freeze({ channel: 'reserve', value: state.reserve }),
        ...state.channels.flatMap(c => [Object.freeze({ channel: `fast:${c.id}`, value: c.fast }), Object.freeze({ channel: `slow:${c.id}`, value: c.slow })])]);
      const packet: BodyControl = Object.freeze({ kind: 'CORE_BODY_CONTROL_V1', requestId: request.requestId,
        linkSession: request.linkSession, generation: request.generation, sequence: request.sequence, binding: expected, mode: request.mode,
        sourceObservedAtMs: Math.min(active.observedAtMs, observation.observedAtMs), sourceExpiresAtMs, issuedAtMs,
        expiresAtMs, remainingTtlMs: expiresAtMs - issuedAtMs,
        values: Object.freeze({ gain: null, drive, gate: null, teaching: null }) });
      let open = true, checked = false, lastValid = false, reason = 'guard-rejected';
      const validateBeforeSend = (): boolean => {
        lastValid = false;
        if (!open || fault !== null) { reason = fault ?? 'guard-closed'; return false; }
        checked = true;
        let bodyCurrent: boolean, now: number, hostCurrent: boolean;
        try { bodyCurrent = bodyCapture.current(); hostCurrent = guard.current(); now = guard.clock(); }
        catch { lastValid = false; reason = 'guard-fault'; return false; }
        // Native read follows all injected callbacks. Historical capture.current()
        // may permit newer samples, but is never used as continuity evidence.
        const latest = read();
        if (latest === null || fault !== null) { lastValid = false; reason = fault!; return false; }
        if (latest.projection.sequence !== active.projection.sequence) {
          if (latest.projection.sequence < active.projection.sequence || latest.projection.sequence > active.projection.sequence + 1) refuse('sequence-gap');
          lastValid = false; reason = fault ?? 'unadvanced-source'; return false;
        }
        lastValid = bodyCurrent === true && hostCurrent === true && validTime(now) && now >= issuedAtMs && now < packet.expiresAtMs;
        reason = bodyCurrent !== true ? 'capture-stale' : hostCurrent !== true ? 'guard-rejected' : 'expired';
        return lastValid;
      };
      // Initial rejection prevents invoking the port at all; the same closure is
      // required once more at its actual synchronous handoff boundary.
      if (!validateBeforeSend()) { open = false; return sent('not_sent', packet, reason); }
      checked = false; lastValid = false;
      try {
        const result = port.send(packet, validateBeforeSend);
        if (result === 'handed_over') return checked && lastValid
          ? sent(result, packet, null) : sent('unknown', packet, 'unvalidated-handover');
        if (result === 'not_sent') return sent(result, packet, checked && !lastValid ? reason : null);
        return sent('unknown', packet, result === 'unknown' ? null : 'invalid-port-result');
      } catch { return sent('unknown', packet, 'port-fault'); }
      finally { open = false; }
    } finally { busy = false; }
  }
  return Object.freeze({ controlProfile, advanceHeld, disconnect(): void { fault ??= 'disconnected'; }, send });
}

/** Local edge E0/E1 only: elapsed whole round trip consumes the original budget.
 * Never subtract a Core absolute clock from an edge absolute clock. */
export function bodyControlEdgeDeadline(remainingTtlMs: number, requestStartedAtMs: number, receivedAtMs: number): number | null {
  if (!Number.isFinite(remainingTtlMs) || remainingTtlMs <= 0 || remainingTtlMs > CORE_BODY_CONTROL_LIMITS.maxTtlMs
    || !validTime(requestStartedAtMs) || !validTime(receivedAtMs) || receivedAtMs < requestStartedAtMs) return null;
  const expiry = requestStartedAtMs + remainingTtlMs;
  return validTime(expiry) && receivedAtMs < expiry ? expiry : null;
}
