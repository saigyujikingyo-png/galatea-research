import { isProxy } from 'node:util/types';
import type { BodyChannel, BodyChannelSnapshot, BodySnapshot } from './body-state.ts';
import type { BackgroundView } from './background-state.ts';
import type { BudgetView, Modulation } from './cognitive-loop-contracts.ts';

export const COGNITIVE_MODULATION_VERSION = 'galatea-modulation-linear-v1';
export const COGNITIVE_MODULATION_HEURISTICS = Object.freeze({
  version: COGNITIVE_MODULATION_VERSION,
  bodyRole: 'rest-pressure',
  normalizedUsage: 'mean-fast-slow',
  bodyFastWeight: 0.5,
  bodySlowWeight: 0.5,
  budgetCallPressureWeight: 0.5,
  budgetTokenPressureWeight: 0.5,
  saturation: 'none-required-for-validated-unit-inputs',
  coefficients: Object.freeze({
    explorationTemperature: Object.freeze({ default: 0.75, body: -0.25, background: -0.25, budget: -0.25 }),
    proactiveThreshold: Object.freeze({ default: 0.125, body: 0.25, background: 0.375, budget: 0.25 }),
    restBias: Object.freeze({ default: 0.125, body: 0.375, background: 0.375, budget: 0.125 }),
    verbosity: Object.freeze({ default: 0.75, body: -0.125, background: -0.125, budget: -0.5 }),
    riskAversion: Object.freeze({ default: 0.25, body: 0.125, background: 0.25, budget: 0.375 }),
  }),
});

export type ModulationSnapshotFreshness = Readonly<{
  snapshotClock: Readonly<{ kind: 'monotonic' | 'unix-epoch-ms'; domain: string; nowMs: number }>;
  observedAtMs: number;
  validUntilMs: number;
}>;

export type ModulationBodyBinding = Readonly<{
  role: 'rest-pressure';
  normalizedUsage: 'mean-fast-slow';
  channel: Readonly<Pick<BodyChannel, 'id' | 'unit' | 'calibrationVersion' | 'low' | 'high'>>;
}>;

type AbsentSource = Readonly<{ status: 'unavailable'; reason: 'missing' | 'disabled' | 'unknown' | 'clock-fault' }>;
export type CognitiveModulationInput = Readonly<{
  body: AbsentSource | null | Readonly<{
    status: 'available'; snapshot: BodySnapshot; freshness: ModulationSnapshotFreshness; binding: ModulationBodyBinding;
  }>;
  background: AbsentSource | null | Readonly<{
    status: 'available'; snapshot: BackgroundView; freshness: ModulationSnapshotFreshness;
  }>;
  budget: AbsentSource | null | Readonly<{
    status: 'available'; snapshot: BudgetView; freshness: ModulationSnapshotFreshness;
    capacity: Readonly<{ calls: number; tokens: number }>;
  }>;
}>;

type UnavailableReason = Exclude<BodyChannelSnapshot['reason'], null> | AbsentSource['reason']
  | 'invalid-input' | 'clock-mismatch' | 'binding-mismatch' | 'ambiguous-channel'
  | 'paused' | 'no-state' | 'stale' | 'future' | 'window-reset';
export type CognitiveModulationResult = Readonly<{ version: typeof COGNITIVE_MODULATION_VERSION }> & (
  Readonly<{ status: 'available'; modulation: Modulation }>
  | Readonly<{ status: 'unavailable'; source: 'input' | 'body' | 'background' | 'budget'; reason: UnavailableReason }>
);

class Unavailable extends Error {
  readonly reason: UnavailableReason;
  constructor(reason: UnavailableReason) {
    super(reason);
    this.reason = reason;
  }
}

function reject(reason: UnavailableReason = 'invalid-input'): never {
  throw new Unavailable(reason);
}

function field(value: unknown, name: string): unknown {
  if (value === null || typeof value !== 'object' || isProxy(value)) reject();
  const prototype = Object.getPrototypeOf(value);
  if (prototype !== Object.prototype && prototype !== null) reject();
  const descriptor = Object.getOwnPropertyDescriptor(value, name);
  if (descriptor === undefined) return undefined;
  if (!Object.hasOwn(descriptor, 'value')) reject();
  return descriptor.value as unknown;
}

function label(value: unknown): string {
  if (typeof value !== 'string' || value.length === 0 || value.length > 128 || value.includes('\0')) reject();
  return value;
}

function finite(value: unknown, minimum = -Number.MAX_VALUE, maximum = Number.MAX_VALUE): number {
  if (typeof value !== 'number' || !Number.isFinite(value) || value < minimum || value > maximum) reject();
  return value;
}

function count(value: unknown, minimum = 0): number {
  const result = finite(value, minimum, Number.MAX_SAFE_INTEGER);
  if (!Number.isSafeInteger(result)) reject();
  return result;
}

function available(value: unknown): unknown {
  if (value === null || value === undefined) reject('missing');
  const status = field(value, 'status');
  if (status === 'unavailable') {
    const reason = field(value, 'reason');
    if (reason === 'missing' || reason === 'disabled' || reason === 'unknown' || reason === 'clock-fault') reject(reason);
    reject();
  }
  if (status !== 'available') reject();
  return value;
}

function freshness(value: unknown, monotonic: boolean) {
  const clock = field(value, 'snapshotClock');
  const kind = field(clock, 'kind');
  if (kind !== 'monotonic' && kind !== 'unix-epoch-ms') reject();
  if (monotonic && kind !== 'monotonic') reject('clock-mismatch');
  const domain = label(field(clock, 'domain'));
  const now = finite(field(clock, 'nowMs'), 0, Number.MAX_SAFE_INTEGER);
  const observed = finite(field(value, 'observedAtMs'), 0, Number.MAX_SAFE_INTEGER);
  const until = finite(field(value, 'validUntilMs'), 0, Number.MAX_SAFE_INTEGER);
  if (until <= observed) reject();
  if (observed > now) reject('future');
  if (now >= until) reject('stale');
  return { domain, now, observed };
}

function bodyPressure(value: unknown): number {
  const snapshot = field(value, 'snapshot');
  const status = field(snapshot, 'status');
  if (status === 'CLOSED') reject('closed');
  if (status === 'CLOCK_FAULT') reject('clock-fault');
  if (status !== 'ACTIVE' || field(snapshot, 'prototype') !== 'B0_STATE_PROTOTYPE'
    || field(snapshot, 'semantics') !== 'AS_OF_ONLY_NOT_CURRENT_PERMISSION') reject();
  const source = field(snapshot, 'source');
  if (source === null) reject('unbound');
  for (const identity of ['sourceId', 'bootId', 'epoch']) label(field(source, identity));
  if (field(snapshot, 'sequence') === null) reject('no-sample');
  count(field(snapshot, 'sequence'));
  const time = freshness(field(value, 'freshness'), true);
  if (label(field(snapshot, 'clockDomain')) !== time.domain) reject('clock-mismatch');
  const asOf = finite(field(snapshot, 'asOfMonotonicMs'), 0, Number.MAX_SAFE_INTEGER);
  if (asOf !== time.observed) reject('binding-mismatch');
  const binding = field(value, 'binding');
  if (field(binding, 'role') !== COGNITIVE_MODULATION_HEURISTICS.bodyRole
    || field(binding, 'normalizedUsage') !== COGNITIVE_MODULATION_HEURISTICS.normalizedUsage) reject();
  const expected = field(binding, 'channel');
  const selectedId = label(field(expected, 'id'));
  const unit = label(field(expected, 'unit'));
  const calibrationVersion = label(field(expected, 'calibrationVersion'));
  const low = finite(field(expected, 'low'));
  const high = finite(field(expected, 'high'));
  if (high <= low || !Number.isFinite(high - low)) reject();
  const channels = field(snapshot, 'channels');
  if (channels === null || typeof channels !== 'object' || isProxy(channels) || !Array.isArray(channels)) reject();
  if (channels.length > 16) reject();
  let selected: unknown;
  for (let index = 0; index < channels.length; index += 1) {
    const descriptor = Object.getOwnPropertyDescriptor(channels, String(index));
    if (descriptor === undefined || !Object.hasOwn(descriptor, 'value')) reject();
    const candidate = descriptor.value as unknown;
    if (label(field(field(candidate, 'channel'), 'id')) !== selectedId) continue;
    if (selected !== undefined) reject('ambiguous-channel');
    selected = candidate;
  }
  if (selected === undefined) reject('missing');
  const channel = field(selected, 'channel');
  if (label(field(channel, 'unit')) !== unit || label(field(channel, 'calibrationVersion')) !== calibrationVersion
    || finite(field(channel, 'low')) !== low || finite(field(channel, 'high')) !== high) reject('binding-mismatch');
  const validity = field(selected, 'validity');
  const reason = field(selected, 'reason');
  if (validity === 'UNKNOWN') {
    if (reason === 'missing' || reason === 'unsupported' || reason === 'permission-denied' || reason === 'sensor-error'
      || reason === 'unbound' || reason === 'no-sample' || reason === 'expired' || reason === 'closed'
      || reason === 'clock-fault') reject(reason);
    reject();
  }
  if (validity !== 'VALID_AT_AS_OF' || reason !== null) reject();
  const observed = finite(field(selected, 'observedAtMs'), 0, Number.MAX_SAFE_INTEGER);
  const received = finite(field(selected, 'receivedAtMs'), 0, Number.MAX_SAFE_INTEGER);
  const expires = finite(field(selected, 'expiresAtMs'), 0, Number.MAX_SAFE_INTEGER);
  if (observed > received || received > asOf || expires <= asOf) reject();
  if (time.now >= expires) reject('expired');
  const normalized = field(selected, 'normalized');
  const fast = finite(field(normalized, 'fast'), 0, 1);
  const slow = finite(field(normalized, 'slow'), 0, 1);
  return fast * COGNITIVE_MODULATION_HEURISTICS.bodyFastWeight + slow * COGNITIVE_MODULATION_HEURISTICS.bodySlowWeight;
}

function backgroundWithdrawal(value: unknown): number {
  const snapshot = field(value, 'snapshot');
  if (field(snapshot, 'kind') !== 'engineered-background-prior') reject();
  const paused = field(snapshot, 'paused');
  if (paused === true) reject('paused');
  if (paused !== false) reject();
  const ablation = field(snapshot, 'ablation');
  if (ablation === 'no-state') reject('no-state');
  if (ablation !== 'none') reject();
  const time = freshness(field(value, 'freshness'), true);
  if (finite(field(snapshot, 'atMonotonicMs'), 0, Number.MAX_SAFE_INTEGER) !== time.observed) reject('binding-mismatch');
  return finite(field(field(snapshot, 'latent'), 'withdrawal'), 0, 1);
}

function budgetPressure(value: unknown): number {
  const snapshot = field(value, 'snapshot');
  const time = freshness(field(value, 'freshness'), false);
  const resets = finite(field(snapshot, 'windowResetsAt'), 0, Number.MAX_SAFE_INTEGER);
  if (resets <= time.observed) reject();
  if (time.now >= resets) reject('window-reset');
  const capacity = field(value, 'capacity');
  const calls = count(field(capacity, 'calls'), 1);
  const tokens = count(field(capacity, 'tokens'), 1);
  const remainingCalls = count(field(snapshot, 'callsRemainingWindow'));
  const remainingTokens = count(field(snapshot, 'tokensRemainingWindow'));
  if (remainingCalls > calls || remainingTokens > tokens) reject();
  return (1 - remainingCalls / calls) * COGNITIVE_MODULATION_HEURISTICS.budgetCallPressureWeight
    + (1 - remainingTokens / tokens) * COGNITIVE_MODULATION_HEURISTICS.budgetTokenPressureWeight;
}

export function evaluateCognitiveModulation(input: CognitiveModulationInput): CognitiveModulationResult {
  let source: 'input' | 'body' | 'background' | 'budget' = 'input';
  try {
    const bodyInput = field(input, 'body');
    source = 'body';
    const body = bodyPressure(available(bodyInput));
    source = 'background';
    const background = backgroundWithdrawal(available(field(input, 'background')));
    source = 'budget';
    const budget = budgetPressure(available(field(input, 'budget')));
    const provenance: Array<Modulation['provenance'][number]> = [];
    const modulation: Modulation = {
      explorationTemperature: 0, proactiveThreshold: 0, restBias: 0, verbosity: 0, riskAversion: 0, provenance,
    };
    const parameters = ['explorationTemperature', 'proactiveThreshold', 'restBias', 'verbosity', 'riskAversion'] as const;
    for (const parameter of parameters) {
      const coefficients = COGNITIVE_MODULATION_HEURISTICS.coefficients[parameter];
      const contributions = [
        { parameter, source: 'default' as const, contribution: coefficients.default },
        { parameter, source: 'body' as const, contribution: coefficients.body * body },
        { parameter, source: 'background' as const, contribution: coefficients.background * background },
        { parameter, source: 'budget' as const, contribution: coefficients.budget * budget },
      ];
      for (const contribution of contributions) {
        modulation[parameter] += contribution.contribution;
        provenance.push(Object.freeze(contribution));
      }
    }
    Object.freeze(provenance);
    return Object.freeze({ version: COGNITIVE_MODULATION_VERSION, status: 'available', modulation: Object.freeze(modulation) });
  } catch (error) {
    if (!(error instanceof Unavailable)) throw error;
    return Object.freeze({ version: COGNITIVE_MODULATION_VERSION, status: 'unavailable', source, reason: error.reason });
  }
}
