/**
 * Direct CPU-only synthetic consumer: node research/finite-event-appraisal.ts
 * Response mechanisms and utilities are supplied, NOT learned. No model, Host, state file or scheduler.
 * This example demonstrates arithmetic under declared mechanisms, including negative results and non-identifiability.
 */
import { pathToFileURL } from 'node:url';
import { evaluateFiniteEvent } from '../src/finite-event-appraisal.ts';
import type { FiniteEventInput, FiniteEventResult } from '../src/finite-event-appraisal.ts';

export function twoWorldExample(kind: 'opposed' | 'same' = 'opposed', firstProbability = 0.6): FiniteEventInput {
  return {
    worlds: [{ id: 'w1', probability: firstProbability }, { id: 'w2', probability: 1 - firstProbability }],
    actions: ['A', 'B'], outcomes: ['success', 'failure'],
    responses: [
      { actionId: 'A', worldId: 'w1', outcomeId: 'success' },
      { actionId: 'A', worldId: 'w2', outcomeId: 'failure' },
      { actionId: 'B', worldId: 'w1', outcomeId: kind === 'opposed' ? 'failure' : 'success' },
      { actionId: 'B', worldId: 'w2', outcomeId: kind === 'opposed' ? 'success' : 'failure' },
    ],
    utilities: ['A', 'B'].flatMap(actionId => [
      { actionId, outcomeId: 'success', utility: 1 }, { actionId, outcomeId: 'failure', utility: -1 },
    ]),
    utilityUnit: 'synthetic-goal-utility', actual: { actionId: 'A', outcomeId: 'failure' },
  };
}
function appraised(input: FiniteEventInput): Extract<FiniteEventResult, { status: 'APPRAISED' }> {
  const result = evaluateFiniteEvent(input);
  if (result.status !== 'APPRAISED') throw new Error('SYNTHETIC_EXAMPLE_NOT_APPRAISED');
  return result;
}
function outcome(model: FiniteEventInput, actionId: string, worldId: string): string {
  const row = model.responses?.find(row => row.actionId === actionId && row.worldId === worldId);
  if (!row) throw new Error('SYNTHETIC_RESPONSE_MISSING');
  return row.outcomeId;
}
function utility(model: FiniteEventInput, actionId: string, outcomeId: string): number {
  const row = model.utilities?.find(row => row.actionId === actionId && row.outcomeId === outcomeId);
  if (!row) throw new Error('SYNTHETIC_UTILITY_MISSING');
  return row.utility;
}

/** Evaluate the fixed intervention A and alternative B in the explicit two-world synthetic problems.
 * B0 predicts zero counterfactual difference (alternative utility = observed utility).
 * B1 predicts the assumed model's unconditional B utility, without factual abduction.
 * Only the conditional core uses the actual A result to update the shared-world belief.
 */
export function compareSyntheticCounterfactuals(truth: FiniteEventInput, assumed: FiniteEventInput = truth) {
  if (truth.utilityUnit !== assumed.utilityUnit) throw new Error('SYNTHETIC_UTILITY_UNIT_MISMATCH');
  const rows = truth.worlds.filter(w => w.probability > 0).map(world => {
    const actualOutcome = outcome(truth, 'A', world.id), actualUtility = utility(truth, 'A', actualOutcome);
    const alternativeTruth = utility(truth, 'B', outcome(truth, 'B', world.id));
    const result = appraised({ ...assumed, actual: { actionId: 'A', outcomeId: actualOutcome } });
    const predictions = {
      B0_outcomeOnly: actualUtility,
      B1_marginalOnly: result.expectations.find(a => a.actionId === 'B')!.expectedUtility,
      conditionalCore: result.counterfactuals.find(a => a.actionId === 'B')!.expectedUtility,
    };
    const squaredErrors = {
      B0_outcomeOnly: (predictions.B0_outcomeOnly - alternativeTruth) ** 2,
      B1_marginalOnly: (predictions.B1_marginalOnly - alternativeTruth) ** 2,
      conditionalCore: (predictions.conditionalCore - alternativeTruth) ** 2,
    };
    return { worldId: world.id, probability: world.probability, actualOutcome, actualUtility, alternativeTruth,
      predictions, squaredErrors };
  });
  const total = rows.reduce((sum, row) => sum + row.probability, 0);
  return {
    target: 'alternative-B utility after factual intervention A',
    squaredUtilityUnit: truth.utilityUnit,
    weighting: 'all positive-mass truth worlds; no sampling or case selection',
    rows, mse: {
      B0_outcomeOnly: rows.reduce((sum, row) => sum + row.probability * row.squaredErrors.B0_outcomeOnly, 0) / total,
      B1_marginalOnly: rows.reduce((sum, row) => sum + row.probability * row.squaredErrors.B1_marginalOnly, 0) / total,
      conditionalCore: rows.reduce((sum, row) => sum + row.probability * row.squaredErrors.conditionalCore, 0) / total,
    },
  };
}

export function runFiniteEventDemonstration() {
  const opposed = twoWorldExample(), same = twoWorldExample('same');
  const golden = appraised(opposed), changedExpectation = appraised(twoWorldExample('opposed', 0.1));
  const rare = twoWorldExample('opposed', 1e-300);
  const rareZeroUtility = appraised({ ...rare, actual: { actionId: 'A', outcomeId: 'success' },
    utilities: rare.utilities!.map(u => ({ ...u, utility: 0 })) });
  const m1 = twoWorldExample('same', 0.5), m2 = twoWorldExample('opposed', 0.5);
  const m1Result = appraised(m1), m2Result = appraised(m2);
  return {
    scope: 'Synthetic arithmetic under supplied finite do(a) mechanisms and declared utility; mechanisms are NOT learned.',
    limits: 'No native semantic input chain, emotion labels, moral responsibility or selected action is produced.',
    golden: { input: opposed, result: golden },
    baselineComparison: compareSyntheticCounterfactuals(opposed),
    sameOutcomeDifferentExpectation: { successProbability: 0.1, result: changedExpectation },
    rareZeroUtility: { actualProbability: 1e-300, result: rareZeroUtility },
    zeroEvidence: evaluateFiniteEvent(twoWorldExample('opposed', 1)),
    noActionInfluence: {
      note: 'Within each world A and B coincide: the core and B0 give zero attribution; B1 can give a spurious hindsight difference.',
      result: appraised(same), comparison: compareSyntheticCounterfactuals(same),
    },
    wrongMechanism: {
      note: 'Truth is action-invariant, assumed model is opposed. The conditional core loses to B0; correct arithmetic does not validate the mechanism.',
      comparison: compareSyntheticCounterfactuals(same, opposed),
    },
    nonIdentifiability: {
      note: 'M1 and M2 have identical interventional outcome marginals but different shared-world couplings. Marginals alone cannot choose a counterfactual point value.',
      marginalsEqual: JSON.stringify(m1Result.expectations) === JSON.stringify(m2Result.expectations),
      M1: m1Result, M2: m2Result,
      missingCoupling: evaluateFiniteEvent({ ...m1, responses: null }),
    },
  };
}

// Importing the synthetic fixture/comparison helpers runs no demonstration or process.
if (process.argv[1] !== undefined && import.meta.url === pathToFileURL(process.argv[1]).href)
  process.stdout.write(JSON.stringify(runFiniteEventDemonstration(), null, 2) + '\n');
