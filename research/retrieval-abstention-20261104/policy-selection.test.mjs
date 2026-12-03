import test from 'node:test';
import assert from 'node:assert/strict';
import { DevSummaryInputError, POLICY_GRID, selectDevPolicy } from './policy-selection.mjs';

// Handwritten external summaries, not gold scoring or a research cohort.
function summary(overrides = {}) {
  return {
    planned: 12, observed: 12, evaluable: 12, hardFailures: 0, nonSuccess: 0,
    fullSupport: 8, strictSupport: 6, correctAbstention: 2, insufficientNonempty: 0,
    ...overrides,
  };
}
function selection() {
  return {
    baseline: summary({ insufficientNonempty: 2 }),
    evaluations: POLICY_GRID.map((policy) => ({ policy, summary: summary({ insufficientNonempty: 1 }) })),
  };
}
function setEntry(input, topScore, coverage, fields) {
  const entry = input.evaluations.find(({ policy }) => policy.minTopScore === topScore && policy.minQueryCoverage === coverage);
  entry.summary = summary(fields);
  return entry;
}

test('preregistered grid has exactly 35 immutable unique policies', () => {
  assert.equal(POLICY_GRID.length, 35);
  assert.equal(new Set(POLICY_GRID.map((policy) => JSON.stringify(policy))).size, 35);
  assert.deepEqual([...new Set(POLICY_GRID.map((policy) => policy.minTopScore))], [0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6]);
  assert.deepEqual([...new Set(POLICY_GRID.map((policy) => policy.minQueryCoverage))], [0, 0.25, 0.5, 0.75, 1]);
  assert.ok(Object.isFrozen(POLICY_GRID));
  assert.ok(POLICY_GRID.every(Object.isFrozen));
});

test('eligibility requires positive full support, relative retention and no insufficient package', () => {
  const input = selection();
  setEntry(input, 0, 0, { fullSupport: 5, strictSupport: 5, correctAbstention: 7 });
  setEntry(input, 0.1, 0.25, { fullSupport: 0, strictSupport: 0, correctAbstention: 12 });
  setEntry(input, 0.2, 0.5, { fullSupport: 8, strictSupport: 6, insufficientNonempty: 1 });
  setEntry(input, 0.3, 0.75, { fullSupport: 6, strictSupport: 4, correctAbstention: 4 });
  const result = selectDevPolicy(input);
  assert.equal(result.state, 'SELECTED_DEV_POLICY');
  assert.equal(result.minimumFullSupport, 6);
  assert.equal(result.eligibleCount, 1);
  assert.deepEqual(result.policy, { mode: 'gated', minTopScore: 0.3, minQueryCoverage: 0.75 });
});

test('partial support is disqualifying even if no unanswerable nonempty error is reported', () => {
  const input = selection();
  // The external scorer marks a partial answerable package insufficientNonempty=1.
  // Selection must use that field, not substitute an unanswerable-only metric.
  setEntry(input, 0.6, 1, { fullSupport: 9, strictSupport: 8, correctAbstention: 2, insufficientNonempty: 1 });
  assert.equal(selectDevPolicy(input).state, 'NO_DEV_POLICY');
});

test('ranking is fullSupport, correctAbstention, coverage, then score', () => {
  const input = selection();
  setEntry(input, 0.6, 1, { fullSupport: 6, strictSupport: 6, correctAbstention: 6 });
  setEntry(input, 0.5, 1, { fullSupport: 7, strictSupport: 7, correctAbstention: 1 });
  setEntry(input, 0.4, 0.25, { fullSupport: 7, strictSupport: 7, correctAbstention: 2 });
  setEntry(input, 0.1, 0.75, { fullSupport: 7, strictSupport: 6, correctAbstention: 2 });
  setEntry(input, 0.2, 0.75, { fullSupport: 7, strictSupport: 4, correctAbstention: 2 });
  const result = selectDevPolicy(input);
  assert.deepEqual(result.policy, { mode: 'gated', minTopScore: 0.2, minQueryCoverage: 0.75 });
  // strictSupport is a distinct supplied metric, never silently substituted for fullSupport.
  input.evaluations.reverse();
  assert.deepEqual(selectDevPolicy(input), result);
});

test('ceil retention and a floor of one prevent selecting an all-abstain policy', () => {
  const input = selection();
  input.baseline = summary({ fullSupport: 5, strictSupport: 5 });
  setEntry(input, 0, 0, { fullSupport: 3, strictSupport: 3 });
  setEntry(input, 0.1, 0, { fullSupport: 4, strictSupport: 3 });
  assert.equal(selectDevPolicy(input).minimumFullSupport, 4);
  input.baseline = summary({ fullSupport: 0, strictSupport: 0 });
  for (const entry of input.evaluations) {
    entry.summary = summary({ fullSupport: 0, strictSupport: 0, correctAbstention: 12 });
  }
  assert.deepEqual(selectDevPolicy(input), {
    state: 'NO_DEV_POLICY', policy: null, minimumFullSupport: 1, eligibleCount: 0, reason: 'NO_QUALIFYING_POLICY',
  });
});

test('non-success, failures and incomplete plans cannot qualify using their observed counts', () => {
  const input = selection();
  setEntry(input, 0, 0, { observed: 11, evaluable: 11, fullSupport: 10, strictSupport: 9 });
  setEntry(input, 0.1, 0, { evaluable: 11, nonSuccess: 1, fullSupport: 10, strictSupport: 9 });
  setEntry(input, 0.2, 0, { evaluable: 11, hardFailures: 1, fullSupport: 10, strictSupport: 9 });
  setEntry(input, 0.3, 0, { observed: 11, evaluable: 10, nonSuccess: 1,
    fullSupport: null, strictSupport: null, correctAbstention: null, insufficientNonempty: null });
  assert.equal(selectDevPolicy(input).state, 'NO_DEV_POLICY');
  input.baseline = summary({ observed: 11, evaluable: 11 });
  setEntry(input, 0.6, 1, {});
  assert.deepEqual(selectDevPolicy(input), {
    state: 'NO_DEV_POLICY', policy: null, minimumFullSupport: null, eligibleCount: 0, reason: 'BASELINE_NOT_COMPLETE_CLEAN',
  });
});

test('missing or null summaries and incomplete/duplicate grids are explicit errors', () => {
  const variants = [
    (input) => { input.baseline = null; },
    (input) => { input.evaluations[0].summary = null; },
    (input) => { delete input.evaluations[0].summary.fullSupport; },
    (input) => { input.evaluations.pop(); },
    (input) => { input.evaluations[1] = input.evaluations[0]; },
    (input) => { input.evaluations[0].policy = { mode: 'gated', minTopScore: 0.7, minQueryCoverage: 0 }; },
    (input) => { input.evaluations[0].summary.fullSupport = null; },
    (input) => { input.evaluations[0].summary.correctAbstention = NaN; },
    (input) => { input.evaluations[0].summary.nonSuccess = -1; },
    (input) => { input.evaluations[0].summary.observed = 13; },
    (input) => { input.evaluations[0].summary.hardFailures = 13; },
    (input) => { input.evaluations[0].summary.nonSuccess = 13; },
    (input) => { input.evaluations[0].summary.strictSupport = 9; },
    (input) => { input.evaluations[0].summary = summary({ planned: 11, observed: 11, evaluable: 11 }); },
  ];
  for (const mutate of variants) {
    const input = selection();
    mutate(input);
    assert.throws(() => selectDevPolicy(input), DevSummaryInputError);
  }
});

test('no qualifying policy leaves no fallback and does not mutate summaries', () => {
  const input = selection();
  const before = JSON.stringify(input);
  const result = selectDevPolicy(input);
  assert.equal(result.state, 'NO_DEV_POLICY');
  assert.equal(result.policy, null);
  assert.equal(JSON.stringify(input), before);
});
