// Only summaries from the independently owned scorer enter this module; no gold reader.
const TOP_SCORE_GRID = Object.freeze([0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6]);
const COVERAGE_GRID = Object.freeze([0, 0.25, 0.5, 0.75, 1]);
export const POLICY_GRID = Object.freeze(TOP_SCORE_GRID.flatMap((minTopScore) =>
  COVERAGE_GRID.map((minQueryCoverage) => Object.freeze({ mode: 'gated', minTopScore, minQueryCoverage }))));

const COUNTS = ['planned', 'observed', 'evaluable', 'hardFailures', 'nonSuccess'];
const QUALITY = ['fullSupport', 'strictSupport', 'correctAbstention', 'insufficientNonempty'];

export class DevSummaryInputError extends TypeError {
  constructor(path, expectation) {
    super(`${path}: ${expectation}`);
    this.name = 'DevSummaryInputError';
  }
}

function record(value, keys, path) {
  if (value === null || typeof value !== 'object'
      || ![Object.prototype, null].includes(Object.getPrototypeOf(value))) {
    throw new DevSummaryInputError(path, 'expected an inert summary object');
  }
  const actual = Reflect.ownKeys(value);
  if (actual.length !== keys.length || keys.some((key) => !actual.includes(key))) {
    throw new DevSummaryInputError(path, 'unexpected or missing summary fields');
  }
  for (const key of keys) {
    const descriptor = Object.getOwnPropertyDescriptor(value, key);
    if (!descriptor.enumerable || !Object.hasOwn(descriptor, 'value')) {
      throw new DevSummaryInputError(path, 'accessor or non-enumerable field');
    }
  }
}

function completeClean(summary) {
  return summary.observed === summary.planned && summary.evaluable === summary.planned
    && summary.hardFailures === 0 && summary.nonSuccess === 0;
}

export function validateDevSummary(value, path = 'summary') {
  record(value, [...COUNTS, ...QUALITY], path);
  const summary = {};
  for (const key of [...COUNTS, ...QUALITY]) {
    const count = value[key];
    if (count === null && QUALITY.includes(key)) {
      summary[key] = null;
    } else if (!Number.isSafeInteger(count) || count < 0) {
      throw new DevSummaryInputError(`${path}.${key}`, 'expected a nonnegative safe integer (quality counts may be null)');
    } else {
      summary[key] = count;
    }
  }
  for (const key of ['observed', 'hardFailures', 'nonSuccess']) {
    if (summary[key] > summary.planned) {
      throw new DevSummaryInputError(`${path}.${key}`, 'count exceeds the planned denominator');
    }
  }
  if (summary.evaluable > summary.planned || summary.evaluable > summary.observed) {
    throw new DevSummaryInputError(path, 'evaluable count exceeds planned or observed count');
  }
  for (const key of QUALITY) {
    if (summary[key] !== null && summary[key] > summary.evaluable) {
      throw new DevSummaryInputError(`${path}.${key}`, 'quality count exceeds evaluable count');
    }
  }
  if (summary.strictSupport !== null && summary.fullSupport !== null
      && summary.strictSupport > summary.fullSupport) {
    throw new DevSummaryInputError(path, 'strictSupport exceeds fullSupport');
  }
  if (completeClean(summary) && QUALITY.some((key) => summary[key] === null)) {
    throw new DevSummaryInputError(path, 'a complete clean plan requires every quality count');
  }
  return summary;
}

function policyKey(policy, path) {
  record(policy, ['mode', 'minTopScore', 'minQueryCoverage'], path);
  if (policy.mode !== 'gated' || !TOP_SCORE_GRID.includes(policy.minTopScore)
      || !COVERAGE_GRID.includes(policy.minQueryCoverage)) {
    throw new DevSummaryInputError(path, 'policy is outside the preregistered 35-entry grid');
  }
  return `${policy.minTopScore}|${policy.minQueryCoverage}`;
}

/**
 * Exactly 35 external summaries on the same planned public-dev denominator.
 * Missing, malformed, or null summaries are errors, never an implicit zero score.
 */
export function selectDevPolicy(input) {
  record(input, ['baseline', 'evaluations'], 'selection');
  const baseline = validateDevSummary(input.baseline, 'selection.baseline');
  const evaluations = input.evaluations;
  if (!Array.isArray(evaluations) || evaluations.length !== POLICY_GRID.length
      || Reflect.ownKeys(evaluations).length !== evaluations.length + 1) {
    throw new DevSummaryInputError('selection.evaluations', 'exactly 35 dense grid evaluations are required');
  }
  const byPolicy = new Map();
  for (let i = 0; i < evaluations.length; i += 1) {
    const at = `selection.evaluations[${i}]`;
    const descriptor = Object.getOwnPropertyDescriptor(evaluations, String(i));
    if (!descriptor || !descriptor.enumerable || !Object.hasOwn(descriptor, 'value')) {
      throw new DevSummaryInputError(at, 'accessor or sparse evaluation array');
    }
    const evaluation = descriptor.value;
    record(evaluation, ['policy', 'summary'], at);
    const key = policyKey(evaluation.policy, `${at}.policy`);
    if (byPolicy.has(key)) throw new DevSummaryInputError(at, 'duplicate grid policy');
    const summary = validateDevSummary(evaluation.summary, `${at}.summary`);
    if (summary.planned !== baseline.planned) {
      throw new DevSummaryInputError(at, 'candidate and baseline planned denominators differ');
    }
    byPolicy.set(key, summary);
  }

  if (!completeClean(baseline)) {
    return { state: 'NO_DEV_POLICY', policy: null, minimumFullSupport: null, eligibleCount: 0, reason: 'BASELINE_NOT_COMPLETE_CLEAN' };
  }
  const minimumFullSupport = Math.max(1, Math.ceil(0.75 * baseline.fullSupport));
  const eligible = POLICY_GRID.flatMap((policy) => {
    const summary = byPolicy.get(`${policy.minTopScore}|${policy.minQueryCoverage}`);
    // Grid uniqueness and cardinality above guarantee every key exists.
    if (!completeClean(summary) || summary.insufficientNonempty !== 0
        || summary.fullSupport < minimumFullSupport) return [];
    return [{ policy, summary }];
  }).sort((a, b) => b.summary.fullSupport - a.summary.fullSupport
    || b.summary.correctAbstention - a.summary.correctAbstention
    || b.policy.minQueryCoverage - a.policy.minQueryCoverage
    || b.policy.minTopScore - a.policy.minTopScore);
  if (eligible.length === 0) {
    return { state: 'NO_DEV_POLICY', policy: null, minimumFullSupport, eligibleCount: 0, reason: 'NO_QUALIFYING_POLICY' };
  }
  return {
    state: 'SELECTED_DEV_POLICY', policy: { ...eligible[0].policy },
    minimumFullSupport, eligibleCount: eligible.length,
  };
}
