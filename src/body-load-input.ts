import { isProxy } from 'node:util/types';
import type { BodyChannel, BodySnapshot } from './body-state.ts';
import type { BodyChoiceBinding } from './body-choice-context.ts';
import { BODY_STATE_LIMITS } from './body-state.ts';
import type { BodyLoadDrive } from './body-load-dynamics.ts';

export type BodyLoadInputChannel = Readonly<{ channel: BodyChannel; direction: 'increasing' | 'decreasing' }>;
type InputReason = 'invalid-input' | 'owner-unavailable' | 'binding-mismatch' | 'channel-mismatch'
  | 'unknown-reading' | 'expired' | 'time-resolution';
export type BodyLoadInputResult = Readonly<{ semantics: 'DECLARED_AS_OF_INPUT_NOT_CURRENT_AUTHORITY' }> & (
  Readonly<{ status: 'available'; binding: BodyChoiceBinding; sequence: number; drive: BodyLoadDrive;
    channels: readonly Readonly<{ id: string; unit: string; calibrationVersion: string; direction: 'increasing' | 'decreasing';
      raw: number; outOfRange: boolean; observedAtSeconds: number; receivedAtSeconds: number; expiresAtSeconds: number }>[] }>
  | Readonly<{ status: 'unavailable'; reason: InputReason; drive: null }>
);
const semantics = 'DECLARED_AS_OF_INPUT_NOT_CURRENT_AUTHORITY' as const;
const bindingKeys = ['ownerEpoch', 'deviceId', 'sourceId', 'bootId', 'sourceEpoch', 'clockDomain'] as const;
const channelKeys = ['id', 'unit', 'calibrationVersion', 'low', 'high', 'fastTauMs', 'slowTauMs', 'maxAgeMs'] as const;
class Refusal extends Error {
  readonly reason: InputReason;
  constructor(reason: InputReason) { super(reason); this.reason = reason; }
}
function refuse(reason: InputReason = 'invalid-input'): never { throw new Refusal(reason); }
function record(value: unknown, keys: readonly string[]): Record<string, unknown> {
  if (value === null || typeof value !== 'object' || isProxy(value)
    || ![Object.prototype, null].includes(Object.getPrototypeOf(value))) refuse();
  const own = Reflect.ownKeys(value);
  if (own.length !== keys.length || own.some(k => typeof k !== 'string' || !keys.includes(k))) refuse();
  const out: Record<string, unknown> = Object.create(null) as Record<string, unknown>;
  for (const key of keys) {
    const d = Object.getOwnPropertyDescriptor(value, key);
    if (!d || !d.enumerable || !Object.hasOwn(d, 'value')) refuse(); out[key] = d.value as unknown;
  }
  return out;
}
function list(value: unknown): unknown[] {
  if (!Array.isArray(value) || isProxy(value) || Object.getPrototypeOf(value) !== Array.prototype || value.length < 1
    || value.length > BODY_STATE_LIMITS.channels || Reflect.ownKeys(value).length !== value.length + 1) refuse();
  return Array.from({ length: value.length }, (_, i) => {
    const d = Object.getOwnPropertyDescriptor(value, String(i));
    if (!d || !d.enumerable || !Object.hasOwn(d, 'value')) refuse(); return d.value as unknown;
  });
}
function label(value: unknown): string {
  if (typeof value !== 'string' || !value.length || value.length > BODY_STATE_LIMITS.labelBytes
    || /[\ud800-\udfff\u0000]/u.test(value) || Buffer.byteLength(value) > BODY_STATE_LIMITS.labelBytes) refuse(); return value;
}
function number(value: unknown, min = -Number.MAX_VALUE, max = Number.MAX_VALUE): number {
  if (typeof value !== 'number' || !Number.isFinite(value) || value < min || value > max) refuse(); return value === 0 ? 0 : value;
}
const time = (value: unknown): number => number(value, 0, Number.MAX_SAFE_INTEGER);
function channel(value: unknown): BodyChannel {
  const c = record(value, channelKeys), duration = (v: unknown) => number(v, BODY_STATE_LIMITS.minTimeMs, BODY_STATE_LIMITS.maxTimeMs);
  const result = { id: label(c.id), unit: label(c.unit), calibrationVersion: label(c.calibrationVersion), low: number(c.low), high: number(c.high),
    fastTauMs: duration(c.fastTauMs), slowTauMs: duration(c.slowTauMs), maxAgeMs: duration(c.maxAgeMs) };
  if (!(result.high > result.low) || !Number.isFinite(result.high - result.low) || result.fastTauMs > result.slowTauMs) refuse();
  return Object.freeze(result);
}

/** Pure projection of DECLARED data only; no owner/clock callback or native authority.
 * Uses calibrated RAW gauges as forcing, avoiding another filtering of B0's fast/slow.
 * The hold starts at snapshot.asOf, never at a guessed earlier observation. It cannot
 * recover missed intermediate samples, identify latent reserve, bridge UNKNOWN, renew
 * TTL, or establish live currentness. Required missing channels never become zero/rest.
 * A native consumer must separately validate its original owner, clock, source and
 * continuous held-input schedule. Existing B0/AFFECT slots and weights are unchanged.
 */
export function projectBodyLoadDrive(snapshot: BodySnapshot, expectedBinding: BodyChoiceBinding,
  inputs: readonly BodyLoadInputChannel[]): BodyLoadInputResult {
  try {
    const b = record(expectedBinding, bindingKeys);
    const binding: BodyChoiceBinding = Object.freeze({ ownerEpoch: label(b.ownerEpoch), deviceId: label(b.deviceId), sourceId: label(b.sourceId),
      bootId: label(b.bootId), sourceEpoch: label(b.sourceEpoch), clockDomain: label(b.clockDomain) });
    const selected = list(inputs).map(value => {
      const r = record(value, ['channel', 'direction']);
      if (r.direction !== 'increasing' && r.direction !== 'decreasing') refuse();
      return { channel: channel(r.channel), direction: r.direction as 'increasing' | 'decreasing' };
    }).sort((a, b) => a.channel.id < b.channel.id ? -1 : a.channel.id > b.channel.id ? 1 : 0);
    if (new Set(selected.map(s => s.channel.id)).size !== selected.length) refuse();
    const s = record(snapshot, ['prototype', 'semantics', 'ownerEpoch', 'deviceId', 'clockDomain', 'status', 'asOfMonotonicMs', 'source', 'sequence', 'channels']);
    if (s.prototype !== 'B0_STATE_PROTOTYPE' || s.semantics !== 'AS_OF_ONLY_NOT_CURRENT_PERMISSION') refuse();
    if (s.status !== 'ACTIVE' || s.source === null) refuse('owner-unavailable');
    const source = record(s.source, ['sourceId', 'bootId', 'epoch']);
    if (s.ownerEpoch !== binding.ownerEpoch || s.deviceId !== binding.deviceId || s.clockDomain !== binding.clockDomain
      || source.sourceId !== binding.sourceId || source.bootId !== binding.bootId || source.epoch !== binding.sourceEpoch) refuse('binding-mismatch');
    const sequence = number(s.sequence, 1, Number.MAX_SAFE_INTEGER); if (!Number.isSafeInteger(sequence)) refuse();
    const asOf = time(s.asOfMonotonicMs), readings = list(s.channels).map(value => {
      const r = record(value, ['observedAtMs', 'receivedAtMs', 'expiresAtMs', 'validity', 'reason', 'raw', 'fast', 'slow', 'channel', 'normalized', 'outOfRange']);
      return { r, channel: channel(r.channel) };
    });
    const values = selected.map(item => {
      const matches = readings.filter(r => r.channel.id === item.channel.id);
      if (matches.length !== 1) refuse('channel-mismatch');
      const { r, channel: actual } = matches[0]!;
      if (channelKeys.some(key => actual[key] !== item.channel[key])) refuse('channel-mismatch');
      if (r.validity === 'UNKNOWN') refuse(r.reason === 'expired' ? 'expired' : 'unknown-reading');
      if (r.validity !== 'VALID_AT_AS_OF' || r.reason !== null) refuse();
      const observed = time(r.observedAtMs), received = time(r.receivedAtMs), expiry = time(r.expiresAtMs), raw = number(r.raw);
      if (observed > received || received > asOf || expiry !== observed + actual.maxAgeMs) refuse();
      if (asOf >= expiry) refuse('expired');
      const normalized = raw <= actual.low ? 0 : raw >= actual.high ? 1 : (raw - actual.low) / (actual.high - actual.low);
      return { id: actual.id, load: item.direction === 'increasing' ? normalized : 1 - normalized,
        detail: Object.freeze({ id: actual.id, unit: actual.unit, calibrationVersion: actual.calibrationVersion, direction: item.direction,
          raw, outOfRange: raw < actual.low || raw > actual.high,
          observedAtSeconds: observed / 1000, receivedAtSeconds: received / 1000, expiresAtSeconds: expiry / 1000 }) };
    });
    const fromSeconds = asOf / 1000, expiresAtSeconds = Math.min(...values.map(v => v.detail.expiresAtSeconds));
    if (!(expiresAtSeconds > fromSeconds)) refuse('time-resolution');
    return Object.freeze({ semantics, status: 'available', binding, sequence,
      drive: Object.freeze({ fromSeconds, expiresAtSeconds, channels: Object.freeze(values.map(v => Object.freeze({ id: v.id, load: v.load }))) }),
      channels: Object.freeze(values.map(v => v.detail)) });
  } catch (error) {
    if (!(error instanceof Refusal)) throw error;
    return Object.freeze({ semantics, status: 'unavailable', reason: error.reason, drive: null });
  }
}
