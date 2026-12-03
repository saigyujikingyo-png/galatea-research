import { isProxy } from 'node:util/types';
import { BodyStateOwner, BODY_STATE_LIMITS } from './body-state.ts';
import type { BodyChannel, BodyChannelSnapshot, BodySnapshot } from './body-state.ts';
import { readCognitiveModulationBodySnapshot } from './cognitive-modulation-input.ts';

export const BODY_CHOICE_CONTEXT_MAX_BYTES = 8192;
export type BodyChoiceBinding = Readonly<{
  ownerEpoch: string; deviceId: string; sourceId: string; bootId: string; sourceEpoch: string; clockDomain: string;
}>;
export type BodyChoiceContextConfig = Readonly<{
  purpose: 'BODY_OBSERVATION_FOR_EXPLICIT_CHOICE'; owner: BodyStateOwner;
  expected: BodyChoiceBinding; channel: BodyChannel;
  /** Trusted host declaration: the same monotonic domain as the original owner. Not clock authentication. */
  clock: () => number;
}>;
export type BodyChoiceObservation = Readonly<{
  version: 1; purpose: 'body-observation-for-explicit-choice';
  semantics: 'AS_OF_ONLY_NOT_CURRENT_PERMISSION'; historical: true;
  binding: BodyChoiceBinding; channel: BodyChannel; sequence: number;
  asOfMonotonicMs: number; capturedAtMonotonicMs: number;
  observedAtMs: number; receivedAtMs: number; expiresAtMs: number;
  raw: number; fast: number; slow: number; outOfRange: boolean;
}>;
export type BodyChoiceUnavailableReason =
  | 'owner-unavailable' | 'closed' | 'clock-fault' | 'clock-invalid' | 'clock-rollback' | 'reentrant'
  | 'unbound' | 'binding-mismatch' | 'channel-mismatch' | 'no-sample' | 'unknown-reading'
  | 'expired' | 'future' | 'snapshot-rollback' | 'payload-limit';
type Unavailable = Readonly<{ status: 'unavailable'; reason: BodyChoiceUnavailableReason }>;
export type BodyChoiceCapture = Unavailable | Readonly<{
  status: 'available'; observation: BodyChoiceObservation; payload: string; current: () => boolean;
}>;
export type BodyChoiceContextSource = Readonly<{ capture: () => BodyChoiceCapture }>;

const nativeRead = readCognitiveModulationBodySnapshot;
const ownerPrototype = BodyStateOwner.prototype;
const bindingKeys = ['ownerEpoch', 'deviceId', 'sourceId', 'bootId', 'sourceEpoch', 'clockDomain'] as const;
const channelKeys = ['id', 'unit', 'calibrationVersion', 'low', 'high', 'fastTauMs', 'slowTauMs', 'maxAgeMs'] as const;
type ValidReading = Extract<BodyChannelSnapshot, { validity: 'VALID_AT_AS_OF' }>;
type NativeRead = Unavailable | Readonly<{ status: 'available'; now: number; snapshot: BodySnapshot; reading: ValidReading }>;

function invalid(): never { throw new Error('INVALID_BODY_CHOICE_CONTEXT_CONFIG'); }
function record(value: unknown, keys: readonly string[]): Record<string, unknown> {
  if (value === null || typeof value !== 'object' || isProxy(value)
    || ![Object.prototype, null].includes(Object.getPrototypeOf(value))) invalid();
  const own = Reflect.ownKeys(value);
  if (own.length !== keys.length || own.some(key => typeof key !== 'string' || !keys.includes(key))) invalid();
  const copy: Record<string, unknown> = Object.create(null) as Record<string, unknown>;
  for (const key of keys) {
    const d = Object.getOwnPropertyDescriptor(value, key);
    if (!d || !Object.hasOwn(d, 'value') || !d.enumerable) invalid();
    copy[key] = d.value as unknown;
  }
  return copy;
}
function label(value: unknown): string {
  if (typeof value !== 'string' || !value.length || value.length > BODY_STATE_LIMITS.labelBytes
    || /[\ud800-\udfff\u0000]/u.test(value) || Buffer.byteLength(value) > BODY_STATE_LIMITS.labelBytes) invalid();
  return value;
}
function finite(value: unknown): number {
  if (typeof value !== 'number' || !Number.isFinite(value)) invalid();
  return value === 0 ? 0 : value;
}
function duration(value: unknown): number {
  const n = finite(value);
  if (n < BODY_STATE_LIMITS.minTimeMs || n > BODY_STATE_LIMITS.maxTimeMs) invalid();
  return n;
}
function copyConfig(value: unknown): BodyChoiceContextConfig {
  const c = record(value, ['purpose', 'owner', 'expected', 'channel', 'clock']);
  if (c.purpose !== 'BODY_OBSERVATION_FOR_EXPLICIT_CHOICE' || c.owner === null || typeof c.owner !== 'object'
    || isProxy(c.owner) || Object.getPrototypeOf(c.owner) !== ownerPrototype
    || typeof c.clock !== 'function' || isProxy(c.clock)) invalid();
  const b = record(c.expected, bindingKeys), r = record(c.channel, channelKeys);
  const expected = Object.freeze({ ownerEpoch: label(b.ownerEpoch), deviceId: label(b.deviceId),
    sourceId: label(b.sourceId), bootId: label(b.bootId), sourceEpoch: label(b.sourceEpoch), clockDomain: label(b.clockDomain) });
  const channel = Object.freeze({ id: label(r.id), unit: label(r.unit), calibrationVersion: label(r.calibrationVersion),
    low: finite(r.low), high: finite(r.high), fastTauMs: duration(r.fastTauMs), slowTauMs: duration(r.slowTauMs),
    maxAgeMs: duration(r.maxAgeMs) });
  if (channel.high <= channel.low || !Number.isFinite(channel.high - channel.low) || channel.fastTauMs > channel.slowTauMs) invalid();
  return Object.freeze({ purpose: c.purpose, owner: c.owner as BodyStateOwner, expected, channel, clock: c.clock as () => number });
}
function unavailable(reason: BodyChoiceUnavailableReason): Unavailable { return Object.freeze({ status: 'unavailable', reason }); }

/**
 * One explicit technical input for a future native choice consumer. No sampling,
 * advancement, model, Store, permission, budget, persistence or psychological label.
 * Construction copies descriptors but does not read the owner or call the clock.
 *
 * Each capture is historical. current() permits later valid samples, never replaces
 * its payload, and never extends its original expiry. A source failure actually
 * observed by this helper rejects its older captures; a fresh capture may observe
 * recovery. Expiry of one historical capture does not expire a newer capture.
 * The passive native reader cannot reveal UNKNOWN/clock changes between reads.
 * This is no claim of continuous health, device authentication or global atomicity.
 * The integrating host must separately bind its cycle, disclosure and permission.
 */
export function createBodyChoiceContext(config: BodyChoiceContextConfig): BodyChoiceContextSource {
  const c = copyConfig(config);
  let busy = false, fenced: BodyChoiceUnavailableReason | null = null;
  let validity: object = {};
  let clockHighWater: number | undefined, asOfHighWater: number | undefined, sequenceHighWater: number | undefined;
  function refuse(reason: BodyChoiceUnavailableReason): Unavailable { validity = {}; return unavailable(reason); }
  function fence(reason: BodyChoiceUnavailableReason): Unavailable { fenced ??= reason; return refuse(fenced); }
  function read(): NativeRead {
    if (fenced !== null) return refuse(fenced);
    if (busy) return fence('reentrant');
    busy = true;
    try {
      let now: unknown;
      try { now = Reflect.apply(c.clock, undefined, []); } catch { return fence('clock-invalid'); }
      if (fenced !== null) return refuse(fenced);
      if (typeof now !== 'number' || !Number.isFinite(now) || now < 0 || now > Number.MAX_SAFE_INTEGER) return fence('clock-invalid');
      if (clockHighWater !== undefined && now < clockHighWater) return fence('clock-rollback');
      clockHighWater = now;
      // No caller callback follows this native read. snapshot() itself never calls a clock.
      if (Object.getPrototypeOf(c.owner) !== ownerPrototype) return refuse('owner-unavailable');
      const result = nativeRead(c.owner);
      if (result.status !== 'available') return refuse('owner-unavailable');
      const snapshot = result.snapshot;
      if (snapshot.status === 'CLOSED') return refuse('closed');
      if (snapshot.status === 'CLOCK_FAULT') return refuse('clock-fault');
      if (snapshot.status !== 'ACTIVE') return refuse('owner-unavailable');
      const source = snapshot.source, expected = c.expected;
      if (source === null) return refuse('unbound');
      if (snapshot.ownerEpoch !== expected.ownerEpoch || snapshot.deviceId !== expected.deviceId
        || snapshot.clockDomain !== expected.clockDomain || source.sourceId !== expected.sourceId
        || source.bootId !== expected.bootId || source.epoch !== expected.sourceEpoch) return refuse('binding-mismatch');
      if (snapshot.sequence === null) return refuse('no-sample');
      if ((asOfHighWater !== undefined && snapshot.asOfMonotonicMs < asOfHighWater)
        || (sequenceHighWater !== undefined && snapshot.sequence < sequenceHighWater)) return fence('snapshot-rollback');
      asOfHighWater = snapshot.asOfMonotonicMs; sequenceHighWater = snapshot.sequence;
      if (snapshot.asOfMonotonicMs > now) return refuse('future');
      const matches = snapshot.channels.filter(reading => reading.channel.id === c.channel.id);
      if (matches.length !== 1) return refuse('channel-mismatch');
      const reading = matches[0]!;
      if (channelKeys.some(key => reading.channel[key] !== c.channel[key])) return refuse('channel-mismatch');
      if (reading.validity !== 'VALID_AT_AS_OF') return refuse(reading.reason === 'expired' ? 'expired' : 'unknown-reading');
      if (now < reading.observedAtMs || now < reading.receivedAtMs) return refuse('future');
      if (now >= reading.expiresAtMs) return refuse('expired');
      return { status: 'available', now, snapshot, reading };
    } finally { busy = false; }
  }
  return Object.freeze({ capture(): BodyChoiceCapture {
    const first = read();
    if (first.status !== 'available') return first;
    const { snapshot, reading } = first;
    const observation: BodyChoiceObservation = Object.freeze({
      version: 1, purpose: 'body-observation-for-explicit-choice', semantics: 'AS_OF_ONLY_NOT_CURRENT_PERMISSION', historical: true,
      binding: c.expected, channel: c.channel, sequence: snapshot.sequence!, asOfMonotonicMs: snapshot.asOfMonotonicMs,
      capturedAtMonotonicMs: first.now, observedAtMs: reading.observedAtMs, receivedAtMs: reading.receivedAtMs,
      expiresAtMs: reading.expiresAtMs, raw: reading.raw, fast: reading.fast, slow: reading.slow, outOfRange: reading.outOfRange!,
    });
    const payload = JSON.stringify(observation);
    if (Buffer.byteLength(payload, 'utf8') > BODY_CHOICE_CONTEXT_MAX_BYTES) return unavailable('payload-limit');
    const capturedValidity = validity;
    let usable = true;
    return Object.freeze({ status: 'available', observation, payload, current(): boolean {
      if (!usable || capturedValidity !== validity) { usable = false; return false; }
      const latest = read();
      if (latest.status !== 'available' || latest.now >= observation.expiresAtMs
        || latest.snapshot.sequence! < observation.sequence || latest.snapshot.asOfMonotonicMs < observation.asOfMonotonicMs) {
        usable = false; return false;
      }
      return true;
    } });
  } });
}
