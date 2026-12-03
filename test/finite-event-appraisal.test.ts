import assert from 'node:assert/strict';
import test from 'node:test';
import { evaluateFiniteEvent, FINITE_EVENT_LIMITS } from '../src/finite-event-appraisal.ts';
import type { FiniteEventInput, FiniteEventResult } from '../src/finite-event-appraisal.ts';
import { twoWorldExample, compareSyntheticCounterfactuals } from '../research/finite-event-appraisal.ts';

function appraised(input: FiniteEventInput) {
  const result = evaluateFiniteEvent(input); assert(result.status === 'APPRAISED'); return result;
}
function unavailable(input: unknown, reason: string): void {
  assert.deepEqual(evaluateFiniteEvent(input as FiniteEventInput), { status: 'UNAVAILABLE', reason });
}
function close(actual: number, expected: number, tolerance = 2e-14): void {
  assert(Math.abs(actual - expected) <= tolerance, `${actual} versus ${expected}`);
}
function action(result: Extract<FiniteEventResult, { status: 'APPRAISED' }>, id: string) {
  return result.counterfactuals.find(row => row.actionId === id)!;
}

test('golden factual failure updates the shared world and produces the exact counterfactual contrast', () => {
  const result = appraised(twoWorldExample());
  close(result.expectations.find(a => a.actionId === 'A')!.expectedUtility, 0.2);
  close(result.expectations.find(a => a.actionId === 'B')!.expectedUtility, -0.2);
  assert.equal(result.actualUtility, -1); close(result.utilityPredictionError, -1.2);
  close(result.surprisalNats, 0.916290731874155);
  assert.deepEqual(result.posterior, [{ worldId: 'w1', probability: 0 }, { worldId: 'w2', probability: 1 }]);
  assert.deepEqual(action(result, 'A'), { actionId: 'A', expectedUtility: -1, differenceFromActual: 0 });
  assert.deepEqual(action(result, 'B'), { actionId: 'B', expectedUtility: 1, differenceFromActual: 2 });
  assert.equal(result.conditioning, 'SUPPLIED_FINITE_RESPONSE_MODEL');
});

test('the original B0 and B1 baselines retain weighted MSE 4 and .96 versus zero for the supplied correct mechanism', () => {
  const comparison = compareSyntheticCounterfactuals(twoWorldExample());
  assert.equal(comparison.rows.length, 2);
  assert.deepEqual(comparison.rows.map(r => r.alternativeTruth), [-1, 1]);
  close(comparison.mse.B0_outcomeOnly, 4); close(comparison.mse.B1_marginalOnly, 0.96);
  assert.equal(comparison.mse.conditionalCore, 0);
});

test('the same observed utility has different prediction error and surprise under different prior expectation', () => {
  const expectedFailure = appraised(twoWorldExample('opposed', 0.1)), surpriseFailure = appraised(twoWorldExample());
  assert.equal(expectedFailure.actualUtility, surpriseFailure.actualUtility);
  close(expectedFailure.utilityPredictionError, -0.2); close(expectedFailure.surprisalNats, -Math.log(0.9));
  assert(expectedFailure.surprisalNats < surpriseFailure.surprisalNats);
});

test('a rare event with zero utility has positive surprise and zero utility prediction error', () => {
  const input = twoWorldExample('opposed', 1e-300);
  const result = appraised({ ...input, actual: { actionId: 'A', outcomeId: 'success' },
    utilities: input.utilities!.map(u => ({ ...u, utility: 0 })) });
  close(result.surprisalNats, 690.7755278982137, 1e-12);
  assert.equal(result.actualUtility, 0); assert.equal(result.utilityPredictionError, 0);
  assert(result.counterfactuals.every(c => c.expectedUtility === 0 && c.differenceFromActual === 0));
});

test('1e-300 factual probability retains its posterior and full-sized counterfactual effect', () => {
  const input = twoWorldExample('opposed', 1e-300);
  const result = appraised({ ...input, actual: { actionId: 'A', outcomeId: 'success' } });
  assert.equal(result.expectations.find(a => a.actionId === 'A')!.outcomes.find(o => o.outcomeId === 'success')!.probability, 1e-300);
  assert.deepEqual(result.posterior, [{ worldId: 'w1', probability: 1 }, { worldId: 'w2', probability: 0 }]);
  assert.equal(action(result, 'B').differenceFromActual, -2);
});

test('subnormal evidence is scaled before multiplying utilities, rather than losing the conditional mean', () => {
  const input = twoWorldExample('opposed', Number.MIN_VALUE);
  const result = appraised({ ...input, actual: { actionId: 'A', outcomeId: 'success' },
    utilities: input.utilities!.map(u => u.actionId === 'B' && u.outcomeId === 'failure' ? { ...u, utility: 0.5 } : u) });
  assert.equal(result.posterior[0]!.probability, 1);
  assert.equal(action(result, 'B').expectedUtility, 0.5);
  assert.equal(action(result, 'B').differenceFromActual, -0.5);
  close(result.surprisalNats, -Math.log(Number.MIN_VALUE), 1e-12);
});

test('direct weighted differences preserve tiny residuals lost by subtracting rounded means', () => {
  const input = twoWorldExample('opposed', 1e-300), result = appraised(input);
  assert.equal(result.actualUtility - result.expectations.find(a => a.actionId === 'A')!.expectedUtility, 0);
  close(result.utilityPredictionError, -2e-300, 1e-314);
  const sameFactualOutcome = { ...input, actual: { actionId: 'A', outcomeId: 'success' },
    responses: input.responses!.map(r => r.actionId === 'A' ? { ...r, outcomeId: 'success' } : r) };
  const second = appraised(sameFactualOutcome);
  assert.equal(action(second, 'B').expectedUtility - second.actualUtility, 0);
  close(action(second, 'B').differenceFromActual, -2e-300, 1e-314);
});

test('compensated signed expectation preserves a residual between cancelling terms', () => {
  const input = twoWorldExample();
  const result = appraised({ ...input,
    worlds: [{ id: 'a', probability: 0.5 }, { id: 'b', probability: 1e-300 }, { id: 'c', probability: 0.5 }],
    responses: ['A', 'B'].flatMap(actionId => ['a', 'b', 'c'].map(worldId => ({
      actionId, worldId, outcomeId: worldId === 'c' ? 'failure' : 'success',
    }))),
  });
  close(result.expectations[0]!.expectedUtility, 1e-300, 1e-314);
});

test('structural zero evidence has no fabricated posterior, counterfactuals or JSON Infinity', () => {
  const result = evaluateFiniteEvent(twoWorldExample('opposed', 1));
  assert(result.status === 'ZERO_EVIDENCE');
  assert.equal(result.actualUtility, -1); assert.equal(result.utilityPredictionError, -2);
  assert.equal(result.surprisalNats, null); assert.equal(result.posterior, null); assert.equal(result.counterfactuals, null);
  const roundTrip: unknown = JSON.parse(JSON.stringify(result));
  assert.deepEqual(roundTrip, result);
});

test('a zero-probability world still requires a complete response table', () => {
  const input = twoWorldExample('opposed', 1);
  unavailable({ ...input, responses: input.responses!.filter(r => r.worldId !== 'w2') }, 'RESPONSE_MODEL_INCOMPLETE');
});

test('no-action-influence is a negative control; B1 retains its spurious attribution rather than being redefined', () => {
  const input = twoWorldExample('same'), result = appraised(input), comparison = compareSyntheticCounterfactuals(input);
  assert(result.counterfactuals.every(c => c.differenceFromActual === 0));
  assert.equal(comparison.mse.B0_outcomeOnly, 0); assert.equal(comparison.mse.conditionalCore, 0);
  close(comparison.mse.B1_marginalOnly, 0.96);
});

test('the explicitly wrong mechanism loses to B0 on action-invariant truth', () => {
  const comparison = compareSyntheticCounterfactuals(twoWorldExample('same'), twoWorldExample('opposed'));
  assert.equal(comparison.mse.B0_outcomeOnly, 0); close(comparison.mse.B1_marginalOnly, 1.12);
  assert.equal(comparison.mse.conditionalCore, 4);
});

test('identical interventional marginals do not identify the factual-conditioned counterfactual', () => {
  const m1 = twoWorldExample('same', 0.5), m2 = twoWorldExample('opposed', 0.5);
  const same = appraised(m1), opposed = appraised(m2);
  assert.deepEqual(same.expectations, opposed.expectations);
  assert.equal(action(same, 'B').differenceFromActual, 0);
  assert.equal(action(opposed, 'B').differenceFromActual, 2);
  unavailable({ ...m1, responses: null }, 'RESPONSE_MODEL_MISSING');
  unavailable({ ...m1, responses: null, independentCoupling: true }, 'INVALID_INPUT');
});

test('ambiguous factual evidence retains a nondegenerate posterior and conditional expected contrast', () => {
  const input = twoWorldExample();
  const result = appraised({ ...input,
    worlds: [{ id: 'w1', probability: 0.2 }, { id: 'w2', probability: 0.3 }, { id: 'w3', probability: 0.5 }],
    responses: [...input.responses!, { actionId: 'A', worldId: 'w3', outcomeId: 'failure' },
      { actionId: 'B', worldId: 'w3', outcomeId: 'failure' }],
  });
  close(result.posterior[1]!.probability, 0.375); close(result.posterior[2]!.probability, 0.625);
  close(action(result, 'B').expectedUtility, -0.25); close(action(result, 'B').differenceFromActual, 0.75);
});

test('uniform positive affine utility changes scale differences without changing factual belief or surprise', () => {
  const input = twoWorldExample(), original = appraised(input);
  const scaled = appraised({ ...input, utilityUnit: 'translated-scaled-synthetic-utility',
    utilities: input.utilities!.map(u => ({ ...u, utility: 0.25 * u.utility + 0.3 })) });
  assert.deepEqual(scaled.posterior, original.posterior); assert.equal(scaled.surprisalNats, original.surprisalNats);
  close(scaled.utilityPredictionError, 0.25 * original.utilityPredictionError);
  close(action(scaled, 'B').differenceFromActual, 0.5);
});

test('normalization uses every supplied mass, exposes tolerated discrepancy, and refuses larger discrepancies', () => {
  const input = twoWorldExample(), extra = 5e-13;
  const result = appraised({ ...input, worlds: [{ id: 'w1', probability: 0.6 }, { id: 'w2', probability: 0.4 + extra }] });
  assert.equal(result.inputProbabilitySum, 0.6 + 0.4 + extra);
  const p = result.expectations[0]!.outcomes.find(o => o.outcomeId === 'failure')!.probability;
  close(p, (0.4 + extra) / (1 + extra));
  unavailable({ ...input, worlds: [{ id: 'w1', probability: 0.6 }, { id: 'w2', probability: 0.4 + 2e-12 }] }, 'PROBABILITY_SUM_INVALID');
  for (const probability of [-0.1, 1.1, NaN, Infinity, -Infinity])
    unavailable({ ...input, worlds: [{ id: 'w1', probability }] }, 'INVALID_PROBABILITY');
  unavailable({ ...input, worlds: input.worlds.map(w => ({ ...w, probability: 0 })) }, 'PROBABILITY_SUM_INVALID');
});

test('missing actual, utility or mechanism data never becomes a neutral event', () => {
  const input = twoWorldExample();
  unavailable({ ...input, actual: null }, 'ACTUAL_MISSING');
  unavailable({ ...input, actual: { actionId: 'A', outcomeId: 'unknown' } }, 'ACTUAL_OUTSIDE_MODEL');
  unavailable({ ...input, actual: { actionId: 'unknown', outcomeId: 'failure' } }, 'ACTUAL_OUTSIDE_MODEL');
  unavailable({ ...input, utilities: null }, 'UTILITY_MISSING');
  unavailable({ ...input, utilityUnit: null }, 'UTILITY_MISSING');
  unavailable({ ...input, utilityUnit: '' }, 'INVALID_INPUT');
  unavailable({ ...input, responses: null }, 'RESPONSE_MODEL_MISSING');
});

test('duplicate and incomplete tables reject even identical duplicate rows, with no last-wins or omitted worlds', () => {
  const input = twoWorldExample();
  unavailable({ ...input, worlds: [...input.worlds, input.worlds[0]] }, 'DUPLICATE_ID');
  unavailable({ ...input, actions: ['A', 'A'] }, 'DUPLICATE_ID');
  unavailable({ ...input, outcomes: ['failure', 'failure'] }, 'DUPLICATE_ID');
  unavailable({ ...input, responses: [...input.responses!, input.responses![0]] }, 'DUPLICATE_CELL');
  unavailable({ ...input, utilities: [...input.utilities!, { ...input.utilities![0], utility: -1 }] }, 'DUPLICATE_CELL');
  unavailable({ ...input, responses: input.responses!.slice(1) }, 'RESPONSE_MODEL_INCOMPLETE');
  unavailable({ ...input, utilities: input.utilities!.slice(1) }, 'UTILITY_MODEL_INCOMPLETE');
  unavailable({ ...input, responses: input.responses!.map((r, i) => i === 0 ? { ...r, worldId: 'missing' } : r) }, 'RESPONSE_MODEL_INCOMPLETE');
  unavailable({ ...input, utilities: input.utilities!.map((u, i) => i === 0 ? { ...u, outcomeId: 'missing' } : u) }, 'UTILITY_MODEL_INCOMPLETE');
  for (const utility of [NaN, Infinity, 1.01, -1.01])
    unavailable({ ...input, utilities: input.utilities!.map(u => ({ ...u, utility })) }, 'INVALID_INPUT');
});

test('all valid input permutations produce identical sorted output and do not mutate callers', () => {
  const input = twoWorldExample(), before = structuredClone(input), first = appraised(input);
  const permuted = { ...input, worlds: [...input.worlds].reverse(), actions: [...input.actions].reverse(),
    outcomes: [...input.outcomes].reverse(), responses: [...input.responses!].reverse(), utilities: [...input.utilities!].reverse() };
  assert.deepEqual(appraised(permuted), first); assert.deepEqual(appraised(input), first); assert.deepEqual(input, before);
  assert.equal(Object.isFrozen(input), false); assert(Object.isFrozen(first.counterfactuals[0]));
  assert(Object.isFrozen(first.expectations[0]!.outcomes[0]));
  assert.throws(() => Object.assign(first.posterior[0]!, { probability: 999 }), TypeError);
  Object.assign(input.worlds[0]!, { probability: 0.1 });
  assert.equal(first.posterior[0]!.probability, 0);
});

test('accessors, proxies, sparse data and extraneous input fields reject without executing caller code', () => {
  let called = 0;
  const input = twoWorldExample(), accessor = { ...input, get worlds() { called++; return input.worlds; } };
  unavailable(accessor, 'INVALID_INPUT');
  unavailable(new Proxy(input, { ownKeys() { called++; return []; } }), 'INVALID_INPUT');
  unavailable({ ...input, worlds: new Array(2) }, 'INVALID_INPUT');
  unavailable({ ...input, actual: { get actionId() { called++; return 'A'; }, outcomeId: 'failure' } }, 'INVALID_INPUT');
  unavailable({ ...input, emotion: 'invented-label' }, 'INVALID_INPUT');
  assert.equal(called, 0);
});

test('minimum closed model has zero error and surprise and a unit posterior', () => {
  const result = appraised({ worlds: [{ id: 'w', probability: 1 }], actions: ['a'], outcomes: ['o'],
    responses: [{ actionId: 'a', worldId: 'w', outcomeId: 'o' }],
    utilities: [{ actionId: 'a', outcomeId: 'o', utility: 0.4 }], utilityUnit: 'u', actual: { actionId: 'a', outcomeId: 'o' } });
  assert.equal(result.actualUtility, 0.4); assert.equal(result.utilityPredictionError, 0); assert.equal(result.surprisalNats, 0);
  assert.equal(result.counterfactuals[0]!.differenceFromActual, 0);
});

test('maximum closed world/action/outcome tables execute with bounded work and preserve every world', () => {
  const worlds = Array.from({ length: 128 }, (_, i) => ({ id: `w${String(i).padStart(3, '0')}`, probability: 1 / 128 }));
  const actions = Array.from({ length: 8 }, (_, i) => `a${i}`), outcomes = Array.from({ length: 32 }, (_, i) => `o${i}`);
  const result = appraised({ worlds, actions, outcomes, utilityUnit: 'u', actual: { actionId: 'a0', outcomeId: 'o0' },
    responses: actions.flatMap((actionId, a) => worlds.map((w, i) => ({ actionId, worldId: w.id, outcomeId: outcomes[(i + a) % 32]! }))),
    utilities: actions.flatMap(actionId => outcomes.map((outcomeId, i) => ({ actionId, outcomeId, utility: (i - 15.5) / 15.5 }))),
  });
  assert.equal(result.posterior.length, 128); assert.equal(result.expectations.length, 8);
  assert.equal(result.posterior.filter(w => w.probability > 0).length, 4);
  close(result.surprisalNats, Math.log(32)); assert.equal(result.counterfactuals.length, 8);
});

test('empty or oversized domains and oversized identifiers refuse before computation', () => {
  const input = twoWorldExample();
  unavailable({ ...input, worlds: [] }, 'INVALID_INPUT'); unavailable({ ...input, actions: [] }, 'INVALID_INPUT');
  unavailable({ ...input, outcomes: [] }, 'INVALID_INPUT');
  unavailable({ ...input, worlds: Array.from({ length: FINITE_EVENT_LIMITS.worlds + 1 }, (_, i) => ({ id: `w${i}`, probability: 1 / 129 })) }, 'LIMIT_EXCEEDED');
  unavailable({ ...input, actions: Array.from({ length: 9 }, (_, i) => `a${i}`) }, 'LIMIT_EXCEEDED');
  unavailable({ ...input, outcomes: Array.from({ length: 33 }, (_, i) => `o${i}`) }, 'LIMIT_EXCEEDED');
  unavailable({ ...input, utilityUnit: 'x'.repeat(129) }, 'LIMIT_EXCEEDED');
});
