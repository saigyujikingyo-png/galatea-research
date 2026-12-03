import { ALWAYS_ABSTAIN, OUTPUT_STATES, SAME_RANKING_UNGATED, selectRetrieval } from './selector.mjs';
import { POLICY_GRID, selectDevPolicy, validateDevSummary } from './policy-selection.mjs';

export class DevelopmentCalibrationError extends Error {
  constructor(cause, completedArms, failedArm) {
    super('Development calibration stopped; preserve this failure and do not silently rerun.', { cause });
    this.name = 'DevelopmentCalibrationError';
    this.completedArms = completedArms;
    this.failedArm = failedArm;
  }
}

function requireScorer(condition, message) {
  if (!condition) throw new TypeError(`Invalid external scorer result: ${message}`);
}

// Consistency checks only: no answerability, required-set, or gold-scoring logic.
function scorerSummary(scored, cohort, outputs) {
  requireScorer(scored !== null && typeof scored === 'object', 'expected an object');
  requireScorer(scored.version === 1 && scored.cohortId === cohort.id, 'version/cohortId mismatch');
  const totals = scored.totals;
  requireScorer(totals !== null && typeof totals === 'object', 'totals missing');
  requireScorer(totals.queries === outputs.length, 'planned query denominator mismatch');
  requireScorer(totals.states !== null && typeof totals.states === 'object', 'states missing');
  requireScorer(Object.keys(totals.states).length === OUTPUT_STATES.length
    && OUTPUT_STATES.every((state) => Object.hasOwn(totals.states, state)), 'state domain mismatch');
  const expectedStates = Object.fromEntries(OUTPUT_STATES.map((state) => [state, 0]));
  for (const output of outputs) expectedStates[output.state] += 1;
  for (const state of OUTPUT_STATES) {
    requireScorer(Number.isSafeInteger(totals.states[state]) && totals.states[state] >= 0
      && totals.states[state] === expectedStates[state], 'state count does not match the supplied outputs');
  }
  requireScorer(totals.observedQueries === totals.queries - totals.states.NOT_RUN - totals.states.UNKNOWN,
    'observed count disagrees with planned states');
  requireScorer(Array.isArray(scored.rows) && scored.rows.length === outputs.length, 'planned rows missing');
  const expected = new Map(outputs.map((output) => [output.queryId, output]));
  const panelByQuery = new Map(cohort.panels.flatMap((panel) => panel.queries.map((query) => [query.id, panel.id])));
  const seen = new Set();
  let hardFailures = 0;
  let authorityFailures = 0;
  let budgetFailures = 0;
  let evaluable = 0;
  for (const row of scored.rows) {
    requireScorer(row !== null && typeof row === 'object' && expected.has(row.queryId)
      && !seen.has(row.queryId), 'unexpected or duplicate row');
    seen.add(row.queryId);
    requireScorer(row.state === expected.get(row.queryId).state && row.panelId === panelByQuery.get(row.queryId),
      'row does not correspond to the supplied output/panel');
    requireScorer(['authorityViolation', 'budgetViolation', 'qualityEvaluable'].every((key) => typeof row[key] === 'boolean'),
      'row status flags must be booleans');
    requireScorer(['fullSupport', 'strictSupport', 'correctAbstention', 'falseAbstention'].every((key) =>
      row.qualityEvaluable ? typeof row[key] === 'boolean' : row[key] === null), 'row quality nullability mismatch');
    if (row.qualityEvaluable) {
      requireScorer((row.state === 'RETURNED_EMPTY' || row.state === 'RETURNED_NONEMPTY')
        && !row.authorityViolation && !row.budgetViolation, 'non-success/violating row is quality-evaluable');
      evaluable += 1;
    }
    if (row.authorityViolation) authorityFailures += 1;
    if (row.budgetViolation) budgetFailures += 1;
    if (row.authorityViolation || row.budgetViolation) hardFailures += 1;
  }
  requireScorer(totals.evaluableQueries === evaluable, 'evaluable total/row mismatch');
  requireScorer(totals.authorityViolations === authorityFailures && totals.budgetViolations === budgetFailures,
    'violation total/row mismatch');
  return validateDevSummary({
    planned: totals.queries,
    observed: totals.observedQueries,
    evaluable: totals.evaluableQueries,
    hardFailures,
    nonSuccess: totals.queries - totals.states.RETURNED_EMPTY - totals.states.RETURNED_NONEMPTY,
    fullSupport: totals.fullSupport,
    strictSupport: totals.strictSupport,
    correctAbstention: totals.correctAbstention,
    insufficientNonempty: totals.insufficientNonempty,
  });
}

/**
 * Pure synchronous in-memory orchestration. The caller pins inputs/scorer and owns
 * authorization and once-only execution. Gold is opaque here and only passed to evaluate.
 */
export function calibrateDevelopment({ cohort, gold, evaluate }) {
  if (typeof evaluate !== 'function') throw new TypeError('An explicit external evaluate function is required');
  const arms = [];
  function runArm(id, policy) {
    const arm = { id, policy: { ...policy } };
    try {
      const selected = selectRetrieval(cohort, policy);
      arm.outputs = selected.outputs;
      arm.diagnostics = selected.diagnostics;
      arm.scorer = evaluate(cohort, gold, selected.outputs);
      arm.summary = scorerSummary(arm.scorer, cohort, selected.outputs);
    } catch (cause) {
      throw new DevelopmentCalibrationError(cause, arms, arm);
    }
    arms.push(arm);
    return arm;
  }
  const baseline = runArm('same-ranking-ungated', SAME_RANKING_UNGATED);
  runArm('always-abstain', ALWAYS_ABSTAIN);
  const evaluations = POLICY_GRID.map((policy, i) => {
    const arm = runArm(`grid-${String(i + 1).padStart(2, '0')}`, policy);
    return { policy, summary: arm.summary };
  });
  const selection = selectDevPolicy({ baseline: baseline.summary, evaluations });
  return { version: 1, cohortId: cohort.id, selection, arms };
}
