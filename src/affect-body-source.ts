import { isProxy } from 'node:util/types';
import { BODY_STATE_LIMITS, BodyStateOwner } from './body-state.ts';
import type { BodyChannel } from './body-state.ts';
import type { BodyChoiceBinding } from './body-choice-context.ts';
import { readCognitiveModulationBodySnapshot } from './cognitive-modulation-input.ts';
import { passiveTimeReader, systemWall } from './passive-time.ts';
import { affectInvalid, affectLabel, affectRecord } from './affect-feature-contract.ts';

/** Trusted assembly must supply the original approved owner, binding, channel and clock.
 * A native object or matching clock-domain string alone does not authenticate a device or grant memory access.
 */
export type AffectBodyConfig = Readonly<{
  purpose: 'BODY_OBSERVATION_FOR_PRIVATE_AFFECT'; owner: BodyStateOwner;
  expected: BodyChoiceBinding; channel: BodyChannel; clock: () => number;
}>;
export type AffectBodyObservation = Readonly<{
  origin: 'native-body'; visibility: 'PRIVATE_SHADOW_ONLY'; semantics: 'AS_OF_ONLY_NOT_CURRENT_PERMISSION';
  binding: BodyChoiceBinding; channel: BodyChannel; sequence: number;
  asOfMonotonicMs: number; capturedAtMonotonicMs: number;
  observedAtMs: number; receivedAtMs: number; expiresAtMs: number;
  normalized: Readonly<{ fast: number; slow: number }>; outOfRange: boolean;
}>;
export type AffectBodyFailure = 'owner-unavailable' | 'binding-mismatch' | 'channel-mismatch'
  | 'unknown-reading' | 'expired' | 'clock-fault' | 'snapshot-rollback' | 'reentry';
type BodyRead = Readonly<{ status: 'available'; now: number; observation: AffectBodyObservation }>
  | Readonly<{ status: 'unavailable'; reason: AffectBodyFailure }>;
export type AffectBodySource = Readonly<{ current(): BodyRead; peek(): BodyRead }>;

const nativeRead = readCognitiveModulationBodySnapshot, ownerPrototype = BodyStateOwner.prototype;
const bindingKeys = ['ownerEpoch', 'deviceId', 'sourceId', 'bootId', 'sourceEpoch', 'clockDomain'] as const;
const channelKeys = ['id', 'unit', 'calibrationVersion', 'low', 'high', 'fastTauMs', 'slowTauMs', 'maxAgeMs'] as const;
const finiteTime = (value: unknown): value is number => typeof value === 'number' && Number.isFinite(value)
  && value >= 0 && value <= Number.MAX_SAFE_INTEGER;
function finite(value: unknown): number {
  if (typeof value !== 'number' || !Number.isFinite(value)) affectInvalid('AFFECT_BODY_INVALID');
  return value === 0 ? 0 : value;
}
function duration(value: unknown): number {
  const n = finite(value);
  if (n < BODY_STATE_LIMITS.minTimeMs || n > BODY_STATE_LIMITS.maxTimeMs) affectInvalid('AFFECT_BODY_INVALID');
  return n;
}

/** Pure construction: no clock/owner read, callback, sampling, advancement or I/O.
 * The host constructs this source internally; it never accepts a caller's source/capture/current callback.
 * Ordinary current() runs the original clock before the host's Store validation. peek() is native RAM
 * and the original passive clock only. Every observed failure is terminal for this binding.
 */
export function createAffectBodySource(config: unknown, hostClock: () => number, clockDomain: string): AffectBodySource {
  const c = affectRecord(config, ['purpose', 'owner', 'expected', 'channel', 'clock']);
  const b = affectRecord(c.expected, bindingKeys), r = affectRecord(c.channel, channelKeys);
  const expected: BodyChoiceBinding = Object.freeze({ ownerEpoch: affectLabel(b.ownerEpoch), deviceId: affectLabel(b.deviceId),
    sourceId: affectLabel(b.sourceId), bootId: affectLabel(b.bootId), sourceEpoch: affectLabel(b.sourceEpoch), clockDomain: affectLabel(b.clockDomain) });
  const channel: BodyChannel = Object.freeze({ id: affectLabel(r.id), unit: affectLabel(r.unit), calibrationVersion: affectLabel(r.calibrationVersion),
    low: finite(r.low), high: finite(r.high), fastTauMs: duration(r.fastTauMs), slowTauMs: duration(r.slowTauMs), maxAgeMs: duration(r.maxAgeMs) });
  if (c.purpose !== 'BODY_OBSERVATION_FOR_PRIVATE_AFFECT' || c.owner === null || typeof c.owner !== 'object'
    || isProxy(c.owner) || Object.getPrototypeOf(c.owner) !== ownerPrototype
    || typeof c.clock !== 'function' || isProxy(c.clock) || c.clock === systemWall || c.clock !== hostClock
    || expected.clockDomain !== clockDomain || channel.high <= channel.low || !Number.isFinite(channel.high - channel.low)
    || channel.fastTauMs > channel.slowTauMs) affectInvalid('AFFECT_BODY_INVALID');
  const clock = c.clock as () => number, passiveClock = passiveTimeReader(clock), owner = c.owner as BodyStateOwner;
  if (!passiveClock) affectInvalid('AFFECT_BODY_INVALID');
  let highWater: number | null = null, sequenceHighWater: number | null = null, asOfHighWater: number | null = null;
  let failed: AffectBodyFailure | null = null, busy = false;
  const deny = (reason: AffectBodyFailure): BodyRead => {
    failed ??= reason; return Object.freeze({ status: 'unavailable', reason: failed });
  };
  const time = (value: unknown): value is number => {
    if (!finiteTime(value) || (highWater !== null && value < highWater)) return false;
    highWater = value; return true;
  };
  const read = (sample: boolean): BodyRead => {
    if (failed !== null) return deny(failed);
    if (busy) return deny('reentry');
    busy = true;
    try {
      if (sample) {
        let at: unknown;
        try { at = Reflect.apply(clock, undefined, []); } catch { return deny('clock-fault'); }
        if (failed !== null) return deny(failed);
        if (!time(at)) return deny('clock-fault');
      }
      if (Object.getPrototypeOf(owner) !== ownerPrototype) return deny('owner-unavailable');
      const result = nativeRead(owner), now = passiveClock();
      if (!time(now)) return deny('clock-fault');
      if (result.status !== 'available') return deny('owner-unavailable');
      const s = result.snapshot, source = s.source;
      if (s.status !== 'ACTIVE' || source === null) return deny('owner-unavailable');
      if (s.ownerEpoch !== expected.ownerEpoch || s.deviceId !== expected.deviceId || s.clockDomain !== expected.clockDomain
        || source.sourceId !== expected.sourceId || source.bootId !== expected.bootId || source.epoch !== expected.sourceEpoch) return deny('binding-mismatch');
      if (s.sequence === null) return deny('unknown-reading');
      if (!Number.isSafeInteger(s.sequence) || s.sequence < 1 || !finiteTime(s.asOfMonotonicMs)
        || (sequenceHighWater !== null && s.sequence < sequenceHighWater) || (asOfHighWater !== null && s.asOfMonotonicMs < asOfHighWater)) return deny('snapshot-rollback');
      sequenceHighWater = s.sequence; asOfHighWater = s.asOfMonotonicMs;
      if (now < s.asOfMonotonicMs) return deny('clock-fault');
      const readings = s.channels.filter(value => value.channel.id === channel.id), reading = readings[0];
      if (readings.length !== 1 || !reading || channelKeys.some(key => reading.channel[key] !== channel[key])) return deny('channel-mismatch');
      if (reading.validity !== 'VALID_AT_AS_OF') return deny(reading.reason === 'expired' ? 'expired' : 'unknown-reading');
      if (now < reading.observedAtMs || now < reading.receivedAtMs) return deny('clock-fault');
      if (now >= reading.expiresAtMs) return deny('expired');
      const normalized = reading.normalized;
      if (!normalized || ![normalized.fast, normalized.slow].every(value => Number.isFinite(value) && value >= 0 && value <= 1)
        || typeof reading.outOfRange !== 'boolean') return deny('unknown-reading');
      const observation: AffectBodyObservation = Object.freeze({ origin: 'native-body', visibility: 'PRIVATE_SHADOW_ONLY',
        semantics: 'AS_OF_ONLY_NOT_CURRENT_PERMISSION', binding: expected, channel, sequence: s.sequence,
        asOfMonotonicMs: s.asOfMonotonicMs, capturedAtMonotonicMs: now, observedAtMs: reading.observedAtMs,
        receivedAtMs: reading.receivedAtMs, expiresAtMs: reading.expiresAtMs,
        normalized: Object.freeze({ fast: normalized.fast, slow: normalized.slow }), outOfRange: reading.outOfRange });
      return Object.freeze({ status: 'available', now, observation });
    } catch { return deny('owner-unavailable'); }
    finally { busy = false; }
  };
  return Object.freeze({ current: () => read(true), peek: () => read(false) });
}
