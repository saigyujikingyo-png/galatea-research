import { isProxy } from 'node:util/types';

export const FINITE_EVENT_LIMITS = Object.freeze({
  worlds: 128, actions: 8, outcomes: 32, identifierCodeUnits: 128, normalizationTolerance: 1e-12,
});
export type FiniteEventWorld = Readonly<{ id: string; probability: number }>;
export type FiniteEventResponse = Readonly<{ actionId: string; worldId: string; outcomeId: string }>;
export type FiniteEventUtility = Readonly<{ actionId: string; outcomeId: string; utility: number }>;
/** A complete, caller-declared do(a) response model, conditional on these finite worlds.
 * The same world specifies every alternative action's potential outcome; marginal distributions
 * do not identify this coupling. No independent potential-outcome coupling is assumed.
 * Beliefs must precede the actual event. An upstream Bayesian posterior that already used this
 * event must NOT be supplied as the prior: that would absorb the factual evidence twice.
 * Utilities have one explicit unit and include any desired action costs in advance.
 * These declarations are not authenticated observations, learned rewards or source authority.
 * No native semantic producer or connection to AFFECT's 16 slots / Host is supplied here.
 */
export type FiniteEventInput = Readonly<{
  worlds: readonly FiniteEventWorld[]; actions: readonly string[]; outcomes: readonly string[];
  responses: readonly FiniteEventResponse[] | null;
  utilities: readonly FiniteEventUtility[] | null; utilityUnit: string | null;
  actual: Readonly<{ actionId: string; outcomeId: string }> | null;
}>;
export type FiniteEventExpectation = Readonly<{
  actionId: string; expectedUtility: number;
  outcomes: readonly Readonly<{ outcomeId: string; probability: number }>[];
}>;
export type FiniteEventUnavailableReason =
  | 'INVALID_INPUT' | 'LIMIT_EXCEEDED' | 'DUPLICATE_ID' | 'DUPLICATE_CELL'
  | 'INVALID_PROBABILITY' | 'PROBABILITY_SUM_INVALID'
  | 'RESPONSE_MODEL_MISSING' | 'RESPONSE_MODEL_INCOMPLETE'
  | 'UTILITY_MISSING' | 'UTILITY_MODEL_INCOMPLETE'
  | 'ACTUAL_MISSING' | 'ACTUAL_OUTSIDE_MODEL' | 'NUMERICAL_FAILURE';
export type FiniteEventSummary = Readonly<{
  utilityUnit: string; inputProbabilitySum: number;
  conditioning: 'SUPPLIED_FINITE_RESPONSE_MODEL';
  expectations: readonly FiniteEventExpectation[];
  actual: Readonly<{ actionId: string; outcomeId: string }>;
  /** Computed from the supplied utility table; not an authenticated real-world reward. */
  actualUtility: number; utilityPredictionError: number;
}>;
export type FiniteEventResult =
  | Readonly<{ status: 'UNAVAILABLE'; reason: FiniteEventUnavailableReason }>
  | (FiniteEventSummary & Readonly<{
      status: 'ZERO_EVIDENCE'; reason: 'ACTUAL_OUTCOME_HAS_ZERO_MASS';
      surprisalNats: null; posterior: null; counterfactuals: null;
    }>)
  | (FiniteEventSummary & Readonly<{
      status: 'APPRAISED'; surprisalNats: number;
      posterior: readonly Readonly<{ worldId: string; probability: number }>[];
      /** Hindsight conditional contrasts, not instructions or current-action selection values. */
      counterfactuals: readonly Readonly<{ actionId: string; expectedUtility: number; differenceFromActual: number }>[];
    }>);

class InputFailure extends Error {
  readonly reason: FiniteEventUnavailableReason;
  constructor(reason: FiniteEventUnavailableReason) { super(reason); this.reason = reason; }
}
function fail(reason: FiniteEventUnavailableReason): never { throw new InputFailure(reason); }
function record(value: unknown, keys: readonly string[]): Record<string, unknown> {
  if (value === null || typeof value !== 'object' || isProxy(value)) fail('INVALID_INPUT');
  const prototype: unknown = Object.getPrototypeOf(value);
  if (prototype !== Object.prototype && prototype !== null) fail('INVALID_INPUT');
  const names = Reflect.ownKeys(value);
  if (names.length !== keys.length || names.some(k => typeof k !== 'string' || !keys.includes(k))) fail('INVALID_INPUT');
  const copy = Object.create(null) as Record<string, unknown>;
  for (const name of names as string[]) {
    const descriptor = Object.getOwnPropertyDescriptor(value, name)!;
    if (!('value' in descriptor) || !descriptor.enumerable) fail('INVALID_INPUT');
    copy[name] = descriptor.value;
  }
  return copy;
}
function array(value: unknown, maximum: number): unknown[] {
  if (value === null || typeof value !== 'object' || isProxy(value) || !Array.isArray(value)) fail('INVALID_INPUT');
  if (value.length > maximum) fail('LIMIT_EXCEEDED');
  if (Reflect.ownKeys(value).length !== value.length + 1) fail('INVALID_INPUT');
  const copy: unknown[] = [];
  for (let i = 0; i < value.length; i++) {
    const descriptor = Object.getOwnPropertyDescriptor(value, String(i));
    if (descriptor === undefined || !('value' in descriptor) || !descriptor.enumerable) fail('INVALID_INPUT');
    copy.push(descriptor.value);
  }
  return copy;
}
function id(value: unknown): string {
  if (typeof value !== 'string' || !value.trim() || value.includes('\0')
    || Buffer.from(value, 'utf8').toString('utf8') !== value) fail('INVALID_INPUT');
  if (value.length > FINITE_EVENT_LIMITS.identifierCodeUnits) fail('LIMIT_EXCEEDED');
  return value;
}
function ids(value: unknown, maximum: number): string[] {
  const result = array(value, maximum).map(id);
  if (!result.length) fail('INVALID_INPUT');
  if (new Set(result).size !== result.length) fail('DUPLICATE_ID');
  return result.sort();
}
function sum(values: readonly number[]): number {
  let total = 0, correction = 0;
  for (const value of values) {
    const next = total + value;
    correction += Math.abs(total) >= Math.abs(value) ? (total - next) + value : (value - next) + total;
    total = next;
  }
  const result = total + correction;
  if (!Number.isFinite(result)) fail('NUMERICAL_FAILURE');
  return result === 0 ? 0 : result;
}
/** Rescale BEFORE multiplying by utility, so a subnormal factual mass can still yield an ordinary conditional mean. */
function mean(values: readonly number[], weights: readonly number[]): number {
  const maximum = Math.max(...weights);
  if (!(maximum > 0)) fail('NUMERICAL_FAILURE');
  const scaled = weights.map(weight => weight / maximum);
  const result = sum(values.map((value, i) => value * scaled[i]!)) / sum(scaled);
  if (!Number.isFinite(result)) fail('NUMERICAL_FAILURE');
  return result === 0 ? 0 : result;
}
type Model = {
  worlds: FiniteEventWorld[]; actions: string[]; outcomes: string[];
  responses: number[][]; utilities: number[][]; utilityUnit: string;
  actual: { actionId: string; outcomeId: string; actionIndex: number; outcomeIndex: number }; total: number;
};
function capture(value: unknown): Model {
  const input = record(value, ['worlds', 'actions', 'outcomes', 'responses', 'utilities', 'utilityUnit', 'actual']);
  const worlds = array(input.worlds, FINITE_EVENT_LIMITS.worlds).map(value => {
    const w = record(value, ['id', 'probability']), worldId = id(w.id), p = w.probability;
    if (typeof p !== 'number' || !Number.isFinite(p) || p < 0 || p > 1) fail('INVALID_PROBABILITY');
    return { id: worldId, probability: p === 0 ? 0 : p };
  }).sort((a, b) => a.id < b.id ? -1 : a.id > b.id ? 1 : 0);
  if (!worlds.length) fail('INVALID_INPUT');
  if (new Set(worlds.map(w => w.id)).size !== worlds.length) fail('DUPLICATE_ID');
  const total = sum(worlds.map(w => w.probability));
  if (Math.abs(total - 1) > FINITE_EVENT_LIMITS.normalizationTolerance) fail('PROBABILITY_SUM_INVALID');
  const actions = ids(input.actions, FINITE_EVENT_LIMITS.actions), outcomes = ids(input.outcomes, FINITE_EVENT_LIMITS.outcomes);
  const wi = new Map(worlds.map((w, i) => [w.id, i])), ai = new Map(actions.map((a, i) => [a, i]));
  const oi = new Map(outcomes.map((o, i) => [o, i]));
  if (input.responses === null) fail('RESPONSE_MODEL_MISSING');
  const responses = actions.map(() => Array<number>(worlds.length).fill(-1));
  for (const raw of array(input.responses, FINITE_EVENT_LIMITS.actions * FINITE_EVENT_LIMITS.worlds)) {
    const r = record(raw, ['actionId', 'worldId', 'outcomeId']);
    const a = ai.get(id(r.actionId)), w = wi.get(id(r.worldId)), o = oi.get(id(r.outcomeId));
    if (a === undefined || w === undefined || o === undefined) fail('RESPONSE_MODEL_INCOMPLETE');
    if (responses[a]![w] !== -1) fail('DUPLICATE_CELL');
    responses[a]![w] = o;
  }
  if (responses.some(row => row.some(o => o < 0))) fail('RESPONSE_MODEL_INCOMPLETE');
  if (input.utilities === null || input.utilityUnit === null) fail('UTILITY_MISSING');
  const utilityUnit = id(input.utilityUnit), utilities = actions.map(() => Array<number>(outcomes.length).fill(NaN));
  for (const raw of array(input.utilities, FINITE_EVENT_LIMITS.actions * FINITE_EVENT_LIMITS.outcomes)) {
    const r = record(raw, ['actionId', 'outcomeId', 'utility']);
    const a = ai.get(id(r.actionId)), o = oi.get(id(r.outcomeId)), utility = r.utility;
    if (a === undefined || o === undefined) fail('UTILITY_MODEL_INCOMPLETE');
    if (typeof utility !== 'number' || !Number.isFinite(utility) || utility < -1 || utility > 1) fail('INVALID_INPUT');
    if (!Number.isNaN(utilities[a]![o])) fail('DUPLICATE_CELL');
    utilities[a]![o] = utility === 0 ? 0 : utility;
  }
  if (utilities.some(row => row.some(Number.isNaN))) fail('UTILITY_MODEL_INCOMPLETE');
  if (input.actual === null) fail('ACTUAL_MISSING');
  const actual = record(input.actual, ['actionId', 'outcomeId']);
  const actionId = id(actual.actionId), outcomeId = id(actual.outcomeId), actionIndex = ai.get(actionId), outcomeIndex = oi.get(outcomeId);
  if (actionIndex === undefined || outcomeIndex === undefined) fail('ACTUAL_OUTSIDE_MODEL');
  return { worlds, actions, outcomes, responses, utilities, utilityUnit,
    actual: { actionId, outcomeId, actionIndex, outcomeIndex }, total };
}
function freeze<T>(value: T): T {
  if (value !== null && typeof value === 'object' && !Object.isFrozen(value)) {
    for (const child of Object.values(value)) freeze(child);
    Object.freeze(value);
  }
  return value;
}

/** One-step abduction and same-world counterfactual evaluation of a supplied response-function model.
 * No state, RNG, callbacks, I/O, source authentication, emotion labels or action selection.
 * Full input mass is used; deviations within 1e-12 are normalized and exposed as inputProbabilitySum.
 * Signed differences are averaged directly rather than subtracting rounded means.
 * A structural zero is never replaced by epsilon, and missing models/outcomes never become neutral utility.
 * It cannot detect a caller's false causal assumptions, misdated prior or fabricated actual outcome.
 * Method background: https://arxiv.org/pdf/1302.6784 (shared response functions across both worlds).
 */
export function evaluateFiniteEvent(input: FiniteEventInput): FiniteEventResult {
  try {
    const model = capture(input), weights = model.worlds.map(w => w.probability);
    const values = model.actions.map((_, a) => model.worlds.map((_, w) => model.utilities[a]![model.responses[a]![w]!]!));
    const expectations = model.actions.map((actionId, a): FiniteEventExpectation => {
      const masses = model.outcomes.map(() => [] as number[]);
      for (let w = 0; w < weights.length; w++) masses[model.responses[a]![w]!]!.push(weights[w]!);
      return { actionId, expectedUtility: mean(values[a]!, weights),
        outcomes: model.outcomes.map((outcomeId, o) => ({ outcomeId, probability: sum(masses[o]!) / model.total })) };
    });
    const actualUtility = model.utilities[model.actual.actionIndex]![model.actual.outcomeIndex]!;
    const common: FiniteEventSummary = {
      utilityUnit: model.utilityUnit, inputProbabilitySum: model.total, conditioning: 'SUPPLIED_FINITE_RESPONSE_MODEL',
      expectations, actual: { actionId: model.actual.actionId, outcomeId: model.actual.outcomeId }, actualUtility,
      utilityPredictionError: mean(values[model.actual.actionIndex]!.map(value => actualUtility - value), weights),
    };
    const factual = weights.map((weight, w) => model.responses[model.actual.actionIndex]![w] === model.actual.outcomeIndex ? weight : 0);
    const factualMass = sum(factual);
    if (factualMass === 0) return freeze({ ...common, status: 'ZERO_EVIDENCE', reason: 'ACTUAL_OUTCOME_HAS_ZERO_MASS',
      surprisalNats: null, posterior: null, counterfactuals: null });
    const probability = factualMass / model.total;
    if (!(probability > 0 && probability <= 1)) fail('NUMERICAL_FAILURE');
    const surprisalNats = probability === 1 ? 0 : -Math.log(probability);
    return freeze({ ...common, status: 'APPRAISED', surprisalNats,
      posterior: model.worlds.map((world, w) => ({ worldId: world.id, probability: factual[w]! / factualMass })),
      counterfactuals: model.actions.map((actionId, a) => ({ actionId, expectedUtility: mean(values[a]!, factual),
        differenceFromActual: mean(values[a]!.map(value => value - actualUtility), factual) })),
    });
  } catch (error) {
    if (error instanceof InputFailure) return freeze({ status: 'UNAVAILABLE', reason: error.reason });
    throw error;
  }
}
