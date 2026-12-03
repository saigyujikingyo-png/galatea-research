import { isProxy } from 'node:util/types';
import type { BodyChannel, BodyStateOwner } from './body-state.ts';
import { readCognitiveModulationBodySnapshot } from './cognitive-modulation-input.ts';
import { validateSpeechProfile } from './speech-contract.ts';
import type { SpeechProfile } from './speech-contract.ts';

const semantics = 'AS_OF_EXPRESSION_ONLY_NOT_PERMISSION' as const;
type ChannelBinding = Readonly<Pick<BodyChannel, 'id' | 'unit' | 'calibrationVersion' | 'low' | 'high'>>;
type SourceBinding = Readonly<{
  ownerEpoch: string; deviceId: string; clockDomain: string;
  sourceId: string; bootId: string; sourceEpoch: string;
}>;
type RateBand = Readonly<{ upTo: number; maxRate: number }>;

export type SpeechRateProjectionRequest = Readonly<{
  /** Backend-native integer level, not a playback multiplier or token rate. */
  desiredRate: number;
  profiles: readonly SpeechProfile[];
  policy: Readonly<{ channel: ChannelBinding; bands: readonly RateBand[] }>;
  expected: SourceBinding;
  /** Caller-supplied healthy monotonic observation in expected.clockDomain. */
  nowMs: number;
}>;

export type SpeechRateUnavailableReason =
  | 'invalid-request' | 'owner-missing' | 'owner-unavailable' | 'closed' | 'clock-fault'
  | 'unbound' | 'binding-mismatch' | 'channel-mismatch' | 'no-sample'
  | 'unknown-reading' | 'expired' | 'future' | 'out-of-range' | 'no-profile';

export type SpeechRateProjection = Readonly<{
  status: 'unavailable'; semantics: typeof semantics; reason: SpeechRateUnavailableReason;
}> | Readonly<{
  status: 'available'; semantics: typeof semantics;
  profile: SpeechProfile; desiredRate: number; ceilingRate: number;
  provenance: Readonly<{
    binding: SourceBinding; sequence: number; asOfMonotonicMs: number; evaluatedAtMonotonicMs: number;
    channel: ChannelBinding; raw: number; observedAtMs: number; receivedAtMs: number; expiresAtMs: number;
    band: RateBand;
  }>;
}>;

const profileKeys = ['cognitiveBundleId', 'voiceBackendId', 'backendVersion', 'voiceProfileId',
  'voiceTokenId', 'voiceRevision', 'locale', 'rate', 'volume', 'style', 'deviceTokenId',
  'transportProfileId'] as const;
const bindingKeys = ['ownerEpoch', 'deviceId', 'clockDomain', 'sourceId', 'bootId', 'sourceEpoch'] as const;

function invalid(): never { throw new Error('INVALID_SPEECH_RATE_REQUEST'); }
function record(value: unknown, keys: readonly string[]): Record<string, unknown> {
  if (value === null || typeof value !== 'object' || isProxy(value)
    || ![Object.prototype, null].includes(Object.getPrototypeOf(value))) invalid();
  const names = Reflect.ownKeys(value);
  if (names.length !== keys.length || names.some(key => typeof key !== 'string' || !keys.includes(key))) invalid();
  const copy: Record<string, unknown> = Object.create(null) as Record<string, unknown>;
  for (const key of keys) {
    const descriptor = Object.getOwnPropertyDescriptor(value, key);
    if (!descriptor || !Object.hasOwn(descriptor, 'value') || !descriptor.enumerable) invalid();
    copy[key] = descriptor.value as unknown;
  }
  return copy;
}
function list(value: unknown, maximum: number): unknown[] {
  if (value === null || typeof value !== 'object' || isProxy(value) || !Array.isArray(value)
    || Object.getPrototypeOf(value) !== Array.prototype || value.length < 1 || value.length > maximum
    || Reflect.ownKeys(value).length !== value.length + 1) invalid();
  const copy: unknown[] = [];
  for (let index = 0; index < value.length; index++) {
    const descriptor = Object.getOwnPropertyDescriptor(value, String(index));
    if (!descriptor || !Object.hasOwn(descriptor, 'value') || !descriptor.enumerable) invalid();
    copy.push(descriptor.value as unknown);
  }
  return copy;
}
function finite(value: unknown): number {
  if (typeof value !== 'number' || !Number.isFinite(value)) invalid();
  return value === 0 ? 0 : value;
}
function rate(value: unknown): number {
  const result = finite(value);
  if (!Number.isInteger(result) || result < -10 || result > 10) invalid();
  return result;
}
function label(value: unknown): string {
  if (typeof value !== 'string' || !value.length || value.length > 128
    || Buffer.byteLength(value, 'utf8') > 128 || /[\u0000\ud800-\udfff]/u.test(value)) invalid();
  return value;
}
function requestCopy(value: unknown): SpeechRateProjectionRequest {
  const input = record(value, ['desiredRate', 'profiles', 'policy', 'expected', 'nowMs']);
  const desiredRate = rate(input.desiredRate), nowMs = finite(input.nowMs);
  if (nowMs < 0 || nowMs > Number.MAX_SAFE_INTEGER) invalid();
  const profiles = list(input.profiles, 21).map(value => validateSpeechProfile(record(value, profileKeys)));
  const first = profiles[0]!;
  if (new Set(profiles.map(profile => profile.rate)).size !== profiles.length
    || profiles.some(profile => profileKeys.some(key => key !== 'rate' && profile[key] !== first[key]))) invalid();
  const policy = record(input.policy, ['channel', 'bands']);
  const channelInput = record(policy.channel, ['id', 'unit', 'calibrationVersion', 'low', 'high']);
  const channel = Object.freeze({
    id: label(channelInput.id), unit: label(channelInput.unit), calibrationVersion: label(channelInput.calibrationVersion),
    low: finite(channelInput.low), high: finite(channelInput.high),
  });
  if (channel.low >= channel.high || !Number.isFinite(channel.high - channel.low)) invalid();
  let last = -Infinity;
  const bands = list(policy.bands, 16).map(value => {
    const band = record(value, ['upTo', 'maxRate']);
    const upTo = finite(band.upTo), maxRate = rate(band.maxRate);
    if (upTo <= last) invalid();
    last = upTo;
    return Object.freeze({ upTo, maxRate });
  });
  if (last < channel.high) invalid();
  const bindingInput = record(input.expected, bindingKeys);
  const expected = Object.freeze({
    ownerEpoch: label(bindingInput.ownerEpoch), deviceId: label(bindingInput.deviceId),
    clockDomain: label(bindingInput.clockDomain), sourceId: label(bindingInput.sourceId),
    bootId: label(bindingInput.bootId), sourceEpoch: label(bindingInput.sourceEpoch),
  });
  return Object.freeze({ desiredRate, nowMs, expected, profiles: Object.freeze(profiles),
    policy: Object.freeze({ channel, bands: Object.freeze(bands) }) });
}
function unavailable(reason: SpeechRateUnavailableReason): SpeechRateProjection {
  return Object.freeze({ status: 'unavailable', semantics, reason });
}

/**
 * Pure, bounded expression advice: no clock callback, sampling, advancement or authority.
 * The trusted caller supplies the original owner and healthy same-domain nowMs.
 * Copied output is historical. Read again at the host's actual application boundary
 * after any wait/rebind; never mutate an already claimed SpeechPlan or retry its effect.
 */
export function projectSpeechRate(
  owner: BodyStateOwner | null | undefined, request: SpeechRateProjectionRequest,
): SpeechRateProjection {
  let input: SpeechRateProjectionRequest;
  try { input = requestCopy(request); }
  catch { return unavailable('invalid-request'); }
  // Complete request validation precedes every native owner read.
  if (owner === null || owner === undefined) return unavailable('owner-missing');
  if (typeof owner !== 'object' || isProxy(owner)) return unavailable('owner-unavailable');
  const read = readCognitiveModulationBodySnapshot(owner);
  if (read.status !== 'available') return unavailable('owner-unavailable');
  const snapshot = read.snapshot;
  if (snapshot.status === 'CLOSED') return unavailable('closed');
  if (snapshot.status === 'CLOCK_FAULT') return unavailable('clock-fault');
  if (snapshot.status !== 'ACTIVE') return unavailable('owner-unavailable');
  if (snapshot.source === null) return unavailable('unbound');
  const expected = input.expected, source = snapshot.source;
  if (snapshot.ownerEpoch !== expected.ownerEpoch || snapshot.deviceId !== expected.deviceId
    || snapshot.clockDomain !== expected.clockDomain || source.sourceId !== expected.sourceId
    || source.bootId !== expected.bootId || source.epoch !== expected.sourceEpoch) return unavailable('binding-mismatch');
  if (snapshot.sequence === null) return unavailable('no-sample');
  const channel = input.policy.channel;
  const matches = snapshot.channels.filter(value => value.channel.id === channel.id);
  if (matches.length !== 1) return unavailable('channel-mismatch');
  const reading = matches[0]!;
  if (reading.channel.unit !== channel.unit || reading.channel.calibrationVersion !== channel.calibrationVersion
    || reading.channel.low !== channel.low || reading.channel.high !== channel.high) return unavailable('channel-mismatch');
  if (input.nowMs < snapshot.asOfMonotonicMs) return unavailable('future');
  if (reading.validity !== 'VALID_AT_AS_OF') {
    return unavailable(reading.reason === 'expired' ? 'expired' : 'unknown-reading');
  }
  if (input.nowMs < reading.observedAtMs || input.nowMs < reading.receivedAtMs) return unavailable('future');
  if (input.nowMs >= reading.expiresAtMs) return unavailable('expired');
  if (!Number.isFinite(reading.raw) || reading.raw < channel.low || reading.raw > channel.high) return unavailable('out-of-range');
  const band = input.policy.bands.find(value => reading.raw <= value.upTo)!;
  const ceilingRate = band.maxRate, maximum = Math.min(input.desiredRate, ceilingRate);
  let selected: SpeechProfile | undefined;
  for (const profile of input.profiles) {
    if (profile.rate <= maximum && (selected === undefined || profile.rate > selected.rate)) selected = profile;
  }
  if (selected === undefined) return unavailable('no-profile');
  return Object.freeze({
    status: 'available', semantics, profile: selected, desiredRate: input.desiredRate, ceilingRate,
    provenance: Object.freeze({
      binding: expected, sequence: snapshot.sequence, asOfMonotonicMs: snapshot.asOfMonotonicMs,
      evaluatedAtMonotonicMs: input.nowMs, channel, raw: reading.raw,
      observedAtMs: reading.observedAtMs, receivedAtMs: reading.receivedAtMs, expiresAtMs: reading.expiresAtMs, band,
    }),
  });
}
