import test from 'node:test';
import assert from 'node:assert/strict';
import { OUTPUT_STATES } from './selector.mjs';
import { POLICY_GRID } from './policy-selection.mjs';
import { DevelopmentCalibrationError, calibrateDevelopment } from './development.mjs';

function cohort(statement = 'ab') {
  return { version: 1, id: 'orchestration-micro-case', synthetic: true, panels: [{
    id: 'panel', documents: [{ id: 'd', statement, sourceGroup: 'g' }], tombstones: [],
    queries: [{ id: 'q', text: 'ab' }],
  }] };
}

// This is a mock declaration for one handcrafted query, not the gold scorer.
function declaredResult(input, outputs, violations = false) {
  const state = outputs[0].state;
  const success = state === 'RETURNED_EMPTY' || state === 'RETURNED_NONEMPTY';
  const qualityEvaluable = success && !violations;
  const declaredFullSupport = qualityEvaluable && state === 'RETURNED_NONEMPTY';
  const states = Object.fromEntries(OUTPUT_STATES.map((name) => [name, name === state ? 1 : 0]));
  return {
    version: 1, cohortId: input.id,
    totals: {
      queries: 1, observedQueries: 1, evaluableQueries: qualityEvaluable ? 1 : 0,
      fullSupport: Number(declaredFullSupport), strictSupport: Number(declaredFullSupport),
      correctAbstention: 0, insufficientNonempty: 0,
      authorityViolations: Number(violations), budgetViolations: Number(violations), states,
    },
    rates: { opaqueMockRate: 'retained without recomputing' },
    rows: [{
      queryId: 'q', panelId: 'panel', category: 'mock-category', language: 'mock-language', state,
      qualityEvaluable, authorityViolation: violations, budgetViolation: violations,
      fullSupport: qualityEvaluable ? declaredFullSupport : null,
      strictSupport: qualityEvaluable ? declaredFullSupport : null,
      correctAbstention: qualityEvaluable ? false : null,
      falseAbstention: qualityEvaluable ? !declaredFullSupport : null,
    }],
  };
}

test('helper calls only the external scorer once per control/grid arm and retains every record', () => {
  const input = cohort();
  const gold = new Proxy({}, { get() { throw new Error('Helper must not inspect opaque gold'); } });
  const scoredObjects = [];
  let calls = 0;
  const result = calibrateDevelopment({ cohort: input, gold, evaluate(seenInput, seenGold, outputs) {
    calls += 1;
    assert.equal(seenInput, input);
    assert.equal(seenGold, gold);
    const scored = declaredResult(seenInput, outputs);
    scoredObjects.push(scored);
    return scored;
  } });
  assert.equal(calls, 37);
  assert.equal(result.arms.length, 37);
  assert.deepEqual(result.arms.slice(0, 2).map((arm) => arm.id), ['same-ranking-ungated', 'always-abstain']);
  assert.deepEqual(result.arms.slice(2).map((arm) => arm.policy), POLICY_GRID);
  assert.equal(new Set(result.arms.map((arm) => arm.id)).size, 37);
  for (const [i, arm] of result.arms.entries()) {
    assert.equal(arm.scorer, scoredObjects[i]);
    assert.equal(arm.outputs.length, 1);
    assert.equal(arm.diagnostics.length, 1);
    assert.equal(arm.summary.planned, 1);
    assert.equal(arm.scorer.rows[0].language, 'mock-language');
    assert.equal(arm.scorer.rows[0].category, 'mock-category');
  }
  assert.deepEqual(result.selection.policy, { mode: 'gated', minTopScore: 0.6, minQueryCoverage: 1 });
  assert.equal(result.arms[1].outputs[0].state, 'RETURNED_EMPTY');
});

test('authority and budget violations on one row count as one hard failure', () => {
  const result = calibrateDevelopment({ cohort: cohort(), gold: {}, evaluate(input, _gold, outputs) {
    return declaredResult(input, outputs, true);
  } });
  assert.ok(result.arms.every((arm) => arm.summary.hardFailures === 1));
  assert.ok(result.arms.every((arm) => arm.summary.evaluable === 0));
  assert.equal(result.selection.state, 'NO_DEV_POLICY');
  assert.equal(result.selection.minimumFullSupport, null);
});

test('budget non-success preserves planned count and null row quality', () => {
  const result = calibrateDevelopment({ cohort: cohort('ab'.repeat(1100)), gold: {}, evaluate(input, _gold, outputs) {
    return declaredResult(input, outputs);
  } });
  for (const arm of result.arms) {
    assert.equal(arm.outputs[0].state, 'BUDGET_BLOCKED');
    assert.equal(arm.summary.planned, 1);
    assert.equal(arm.summary.nonSuccess, 1);
    assert.equal(arm.summary.evaluable, 0);
    assert.equal(arm.scorer.rows[0].fullSupport, null);
    assert.equal(arm.scorer.rows[0].correctAbstention, null);
  }
  assert.equal(result.selection.state, 'NO_DEV_POLICY');
});

test('scorer exceptions retain completed and failed arms and never retry', () => {
  let calls = 0;
  const original = new Error('synthetic scorer failure');
  assert.throws(() => calibrateDevelopment({ cohort: cohort(), gold: {}, evaluate(input, _gold, outputs) {
    calls += 1;
    if (calls === 3) throw original;
    return declaredResult(input, outputs);
  } }), (error) => {
    assert.ok(error instanceof DevelopmentCalibrationError);
    assert.equal(error.cause, original);
    assert.equal(error.completedArms.length, 2);
    assert.equal(error.failedArm.id, 'grid-01');
    assert.equal(error.failedArm.outputs.length, 1);
    return true;
  });
  assert.equal(calls, 3);
});

test('malformed scorer identity, counts and row states stop immediately', () => {
  const mutations = [
    (scored) => { scored.cohortId = 'wrong-cohort'; },
    (scored) => { scored.totals.queries = 2; },
    (scored) => { scored.totals.observedQueries = 0; },
    (scored) => { scored.totals.evaluableQueries = 0; },
    (scored) => { scored.totals.states.RETURNED_NONEMPTY = 0; },
    (scored) => { scored.rows = []; },
    (scored) => { scored.rows[0].queryId = 'unplanned'; },
    (scored) => { scored.rows[0].state = 'RETURNED_EMPTY'; },
    (scored) => { scored.rows[0].fullSupport = null; },
    (scored) => { scored.totals.fullSupport = null; },
  ];
  for (const mutate of mutations) {
    let calls = 0;
    assert.throws(() => calibrateDevelopment({ cohort: cohort(), gold: {}, evaluate(input, _gold, outputs) {
      calls += 1;
      const scored = declaredResult(input, outputs);
      mutate(scored);
      return scored;
    } }), DevelopmentCalibrationError);
    assert.equal(calls, 1);
  }
});
