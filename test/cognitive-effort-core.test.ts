import assert from 'node:assert/strict';
import test from 'node:test';
import { assessMemoryConfidence, fitMemoryConfidence } from '../src/memory-confidence-core.ts';
import type { MemoryConfidenceExample, MemoryConfidenceObservation } from '../src/memory-confidence-core.ts';
import { chooseCognitiveEffort, fitCognitiveEffort } from '../src/cognitive-effort-core.ts';
import type { CognitiveEffortArm, CognitiveEffortBudget, CognitiveEffortPair } from '../src/cognitive-effort-core.ts';

const loss = { unsupported: 1, abstain: 0.25 };
const fitOptions = { loss, iterations: 500, learningRate: 0.02, l2: 0.001 };
const good: MemoryConfidenceObservation = { scope: 'native-4', supportScore: 0.85, margin: 0.5,
  disagreement: 0.05, coverage: 0.9, sourceFreshness: 0.9, hasEligibleHit: true };
const weak: MemoryConfidenceObservation = { scope: 'native-4', supportScore: 0.8, margin: 0.02,
  disagreement: 0.9, coverage: 0.2, sourceFreshness: 0.1, hasEligibleHit: true };
function confidence() {
  const rows: MemoryConfidenceExample[] = [good, weak].flatMap((observation, i) => (['zh', 'en', 'ja'] as const)
    .map(language => ({ familyId: `calibration-${i}`, language, observation, relevant: (i === 0 ? 1 : 0) as 0 | 1 })));
  return fitMemoryConfidence(rows, { scope: 'native-4', iterations: 600, learningRate: 0.2, l2: 0.001 });
}
const arms: readonly CognitiveEffortArm[] = [
  { id: 'check-64', action: 'recheck', effort: 'low', maxTokens: 64, maxCalls: 1 },
  { id: 'recall-256', action: 'recall', effort: 'high', maxTokens: 256, maxCalls: 1 },
];
const budget: CognitiveEffortBudget = { callsRemaining: 1, perCallTokenCap: 256, outputTokenQuota: { status: 'not-tracked' } };
const prices = { calls: 0.01, tokens: 0.001, latencyMs: 0.00001 };
function pairs(prefix = 'effort-fit', observation = weak): CognitiveEffortPair[] {
  return (['zh', 'en', 'ja'] as const).flatMap(language => arms.map((arm, i) => ({
    pairId: `${prefix}-${language}`, familyId: prefix, language, armId: arm.id,
    baselineSnapshotId: `${prefix}-${language}-snapshot`, actionStartSnapshotId: `${prefix}-${language}-snapshot`, observation,
    afterObservation: good,
    before: { decision: 'unknown' as const, relevant: null }, after: { decision: 'answer' as const, relevant: 1 as const },
    actualIncremental: { calls: 1, tokens: i === 0 ? 20 : 180, latencyMs: i === 0 ? 100 : 300 },
  })));
}

test('paired terminal-loss gain buys one useful lower-cost computation and preserves the exact trained cap', () => {
  const fitted = fitCognitiveEffort(confidence(), arms, pairs(), fitOptions);
  const choice = chooseCognitiveEffort(fitted, weak, budget, prices);
  assert.equal(choice.baseline.terminalAction, 'unknown'); assert.equal(choice.selectedArmId, 'check-64');
  assert.equal(choice.action, 'recheck'); assert.equal(choice.effort, 'low');
  assert.equal(choice.maxTokens, 64); assert.equal(choice.maxCalls, 1);
  assert(choice.netValue! > 0); assert(Math.abs(choice.estimatedGain! - 0.25) < 1e-9);
  assert(Object.isFrozen(choice) && Object.isFrozen(choice.alternatives) && Object.isFrozen(fitted.arms));
  const expensive = chooseCognitiveEffort(fitted, weak, budget, { calls: 1, tokens: 1, latencyMs: 1 });
  assert.equal(expensive.selectedArmId, null); assert.equal(expensive.action, 'unknown'); assert.equal(expensive.maxTokens, 0);
});

test('absolute success without improvement has zero value and cannot beat stopping', () => {
  const observed = pairs('already-supported', good).map(row => ({ ...row,
    before: { decision: 'answer' as const, relevant: 1 as const }, after: { decision: 'answer' as const, relevant: 1 as const } }));
  const c = confidence(); assert.equal(assessMemoryConfidence(c, good, loss).terminalAction, 'answer');
  const fitted = fitCognitiveEffort(c, arms, observed, fitOptions), choice = chooseCognitiveEffort(fitted, good, budget, prices);
  assert.equal(choice.action, 'answer'); assert.equal(choice.selectedArmId, null);
  assert(choice.alternatives.every(arm => arm.estimatedGain === 0 && arm.netValue! < 0));
});

test('caps use declared worst-case allocation, not predicted average usage or a silently shortened arm', () => {
  const history = pairs().map(row => ({ ...row, actualIncremental: { calls: 1, tokens: 2, latencyMs: 1 } }));
  const fitted = fitCognitiveEffort(confidence(), arms, history, fitOptions);
  const short = chooseCognitiveEffort(fitted, weak, { ...budget, perCallTokenCap: 32 }, prices);
  assert.equal(short.selectedArmId, null); assert.equal(short.maxTokens, 0);
  assert(short.alternatives.every(row => row.status === 'CAP_EXCEEDED'));
  assert.equal(chooseCognitiveEffort(fitted, weak, { ...budget, callsRemaining: 0 }, prices).selectedArmId, null);
  assert.equal(chooseCognitiveEffort(fitted, weak, { ...budget, outputTokenQuota: { status: 'known', remaining: 63 } }, prices).selectedArmId, null);
  assert.equal(chooseCognitiveEffort(fitted, weak, { ...budget, outputTokenQuota: { status: 'known', remaining: 64 } }, prices).maxTokens, 64);
});

test('unknown quota differs from absent quota and unknown history differs from zero cost or explicit abstention', () => {
  const fitted = fitCognitiveEffort(confidence(), arms, pairs(), fitOptions);
  for (const unavailable of [{ ...budget, callsRemaining: null }, { ...budget, outputTokenQuota: { status: 'unknown' as const } }]) {
    const choice = chooseCognitiveEffort(fitted, weak, unavailable, prices);
    assert.equal(choice.selectedArmId, null); assert(choice.alternatives.every(row => row.status === 'BUDGET_UNKNOWN'));
  }
  const empty = fitCognitiveEffort(confidence(), arms, [], fitOptions);
  assert(chooseCognitiveEffort(empty, weak, budget, prices).alternatives.every(row => row.status === 'NOT_IDENTIFIED' && row.estimatedGain === null));
  const unknown = fitCognitiveEffort(confidence(), arms, pairs().map(row => ({ ...row, after: null })), fitOptions);
  assert(chooseCognitiveEffort(unknown, weak, budget, prices).alternatives.every(row => row.status === 'NOT_IDENTIFIED'));
  const partial = fitCognitiveEffort(confidence(), arms, pairs().map((row, i) => i === 0 ? { ...row, after: null } : row), fitOptions);
  const partiallyObserved = chooseCognitiveEffort(partial, weak, budget, prices).alternatives[0]!;
  assert.equal(partiallyObserved.identifiedPairs, 2); assert.equal(partiallyObserved.pairs, 3);
  assert.equal(partiallyObserved.status, 'NOT_IDENTIFIED');
  const noCost = fitCognitiveEffort(confidence(), arms, pairs().map(row => ({ ...row,
    actualIncremental: { ...row.actualIncremental, tokens: null } })), fitOptions);
  assert(chooseCognitiveEffort(noCost, weak, budget, prices).alternatives.every(row => row.status === 'COST_UNKNOWN' && row.estimatedIncremental.tokens === null));
  const local: CognitiveEffortArm = { id: 'local-source', action: 'recheck', effort: 'low', maxTokens: 0, maxCalls: 0 };
  const localHistory = pairs().filter(row => row.armId === arms[0]!.id).map(row => ({ ...row, armId: local.id,
    actualIncremental: { calls: 0, tokens: 0, latencyMs: 0 } }));
  const free = fitCognitiveEffort(confidence(), [local], localHistory, fitOptions);
  const choice = chooseCognitiveEffort(free, weak, { callsRemaining: null, perCallTokenCap: 0, outputTokenQuota: { status: 'unknown' } }, prices);
  assert.equal(choice.selectedArmId, local.id); assert.equal(choice.estimatedIncremental!.tokens, 0);
});

test('unmatched snapshots, reused families, duplicate arms and incompatible stop policies cannot identify gain', () => {
  const c = confidence(), history = pairs();
  assert.throws(() => fitCognitiveEffort(c, arms, history.map(row => ({ ...row, actionStartSnapshotId: 'different' })), fitOptions), /PAIR/);
  assert.throws(() => fitCognitiveEffort(c, arms, history.map(row => ({ ...row, familyId: 'calibration-0' })), fitOptions), /FAMILY_LEAKAGE/);
  assert.throws(() => fitCognitiveEffort(c, arms, [...history, history[0]!], fitOptions), /DUPLICATE_PAIR_ARM/);
  assert.throws(() => fitCognitiveEffort(c, arms, history.map(row => ({ ...row,
    before: { decision: 'answer' as const, relevant: 1 as const } })), fitOptions), /STOP_POLICY_MISMATCH/);
  assert.throws(() => fitCognitiveEffort(c, arms, history.map(row => ({ ...row, afterObservation: weak })), fitOptions), /POST_STOP_POLICY_MISMATCH/);
  const inconsistent = history.map((row, i) => i === 1 ? { ...row, observation: { ...row.observation, coverage: 0.1 } } : row);
  assert.throws(() => fitCognitiveEffort(c, arms, inconsistent, fitOptions), /PAIR_STATE_MISMATCH/);
});

test('learned value responds to the pre-computation evidence instead of choosing a fixed effort', () => {
  const other = { ...weak, hasEligibleHit: false, coverage: 0.8, sourceFreshness: 0.8 };
  const history = [weak, other].flatMap((pre, context) => pairs(`effort-context-${context}`, pre).map(row => {
    const useful = row.armId === arms[context]!.id;
    return { ...row, afterObservation: useful ? good : weak,
      after: { decision: useful ? 'answer' as const : 'unknown' as const, relevant: useful ? 1 as const : null },
      actualIncremental: { calls: 1, tokens: 20, latencyMs: 100 } };
  }));
  const fitted = fitCognitiveEffort(confidence(), arms, history, fitOptions);
  assert.equal(chooseCognitiveEffort(fitted, weak, budget, prices).selectedArmId, 'check-64');
  assert.equal(chooseCognitiveEffort(fitted, other, budget, prices).selectedArmId, 'recall-256');
  const harmful = pairs('harmful').map(row => ({ ...row, after: { decision: 'answer' as const, relevant: 0 as const } }));
  const negative = chooseCognitiveEffort(fitCognitiveEffort(confidence(), arms, harmful, fitOptions), weak, budget, prices);
  assert.equal(negative.selectedArmId, null); assert(negative.alternatives.every(row => row.estimatedGain! < 0));
});

test('post-action gold and identifiers never enter selection; arm ordering does not change a tied proposal', () => {
  const history = pairs().map(row => ({ ...row, actualIncremental: { calls: 1, tokens: 20, latencyMs: 100 } }));
  const fitted = fitCognitiveEffort(confidence(), arms, history, fitOptions);
  const a = { ...weak, relevant: 0, postActionOutcome: 'wrong', pairId: 'a' };
  const b = { ...weak, relevant: 1, postActionOutcome: 'right', pairId: 'b' };
  assert.deepEqual(chooseCognitiveEffort(fitted, a, budget, prices), chooseCognitiveEffort(fitted, b, budget, prices));
  const reversed = fitCognitiveEffort(confidence(), [...arms].reverse(), history, fitOptions);
  assert.equal(chooseCognitiveEffort(fitted, weak, budget, prices).selectedArmId,
    chooseCognitiveEffort(reversed, weak, budget, prices).selectedArmId);
});

test('development comparison reports realized paired gain and actual cost against fixed-max and seeded-random allocation', t => {
  const fitted = fitCognitiveEffort(confidence(), arms, pairs(), fitOptions);
  const scoring = pairs('effort-score', { ...weak, disagreement: 0.88, sourceFreshness: 0.12 });
  assert(scoring.every(row => !fitted.trainingFamilies.includes(row.familyId)));
  const totals = { candidate: { gain: 0, calls: 0, tokens: 0, latencyMs: 0 },
    fixedMax: { gain: 0, calls: 0, tokens: 0, latencyMs: 0 }, random: { gain: 0, calls: 0, tokens: 0, latencyMs: 0 } };
  let seed = 7;
  for (const language of ['zh', 'en', 'ja'] as const) {
    const trial = scoring.filter(row => row.language === language), observation = trial[0]!.observation;
    const proposal = chooseCognitiveEffort(fitted, observation, budget, prices);
    seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0;
    const selections = { candidate: proposal.selectedArmId, fixedMax: 'recall-256', random: arms[seed % arms.length]!.id };
    for (const method of ['candidate', 'fixedMax', 'random'] as const) {
      const row = trial.find(row => row.armId === selections[method]);
      if (!row) continue;
      assert.equal(row.before!.decision, 'unknown'); assert.equal(row.after!.decision, 'answer');
      totals[method].gain += loss.abstain - (1 - row.after!.relevant!) * loss.unsupported;
      totals[method].calls += row.actualIncremental.calls!; totals[method].tokens += row.actualIncremental.tokens!;
      totals[method].latencyMs += row.actualIncremental.latencyMs!;
    }
  }
  assert.equal(totals.candidate.gain, totals.fixedMax.gain); assert(totals.candidate.tokens < totals.fixedMax.tokens);
  assert(totals.candidate.tokens < totals.random.tokens);
  t.diagnostic('SYNTHETIC_PAIRED_DEVELOPMENT_ONLY ' + JSON.stringify(totals));
});
