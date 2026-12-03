export const MAX_TOP_T_KL_ENTRIES = 4096;

export type TokenLogprob = { tokenId: number; logprob: number };
type FailureStatus = 'INVALID' | 'UNKNOWN';
type Boundary = {
  scope: 'SUPPLIED_REFERENCE_SUPPORT';
  evidence: 'UNATTESTED_NUMERICAL_INPUTS';
  serverExecution: 'UNKNOWN';
  trainingEffect: 'NOT_EVALUATED';
};
export type TopTKlResult = Boundary & ({
  status: 'COMPUTED';
  supportSize: number;
  klT: number;
  klAmend2: number;
  referenceLogMass: number;
  candidateLogMass: number;
  referenceMass: number;
  candidateMass: number;
} | { status: FailureStatus; reason: string });

const roundoff = 64 * Number.EPSILON;
const boundary: Boundary = {
  scope: 'SUPPLIED_REFERENCE_SUPPORT', evidence: 'UNATTESTED_NUMERICAL_INPUTS',
  serverExecution: 'UNKNOWN', trainingEffect: 'NOT_EVALUATED',
};

class ScoreFailure extends Error {
  readonly status: FailureStatus;
  constructor(status: FailureStatus, reason: string) {
    super(reason);
    this.status = status;
  }
}

function fail(status: FailureStatus, reason: string): never {
  throw new ScoreFailure(status, reason);
}

function entries(value: unknown): Map<number, number> {
  if (!Array.isArray(value) || value.length === 0 || value.length > MAX_TOP_T_KL_ENTRIES)
    fail('INVALID', 'ENTRY_COUNT');
  const result = new Map<number, number>();
  for (const item of value) {
    if (item === null || typeof item !== 'object' || Array.isArray(item) ||
        Object.keys(item).length !== 2 || !Object.hasOwn(item, 'tokenId') || !Object.hasOwn(item, 'logprob'))
      fail('INVALID', 'ENTRY_FIELDS');
    const { tokenId, logprob } = item as Record<string, unknown>;
    if (typeof tokenId !== 'number' || !Number.isSafeInteger(tokenId) || Object.is(tokenId, -0) ||
        tokenId < 0 || tokenId > 2147483647) fail('INVALID', 'TOKEN_ID');
    if (result.has(tokenId)) fail('INVALID', 'DUPLICATE_TOKEN_ID');
    if (logprob === null || logprob === undefined) fail('UNKNOWN', 'MISSING_LOGPROB');
    if (typeof logprob !== 'number' || !Number.isFinite(logprob) || logprob > 0)
      fail('INVALID', 'FINITE_LOGPROB_REQUIRED');
    if (logprob === -9999) fail('UNKNOWN', 'AMBIGUOUS_CLAMPED_LOGPROB');
    result.set(tokenId, logprob);
  }
  return result;
}

function sum(values: readonly number[]): number {
  let total = 0, correction = 0;
  for (const value of values) {
    const adjusted = value - correction;
    const next = total + adjusted;
    correction = (next - total) - adjusted;
    total = next;
  }
  return total;
}

function normalize(values: readonly number[]): { logMass: number; logprobs: number[] } {
  const maximum = values.reduce((largest, value) => Math.max(largest, value), -Infinity);
  const centered = values.map(value => value - maximum);
  const logScale = Math.log(sum(centered.map(value => Math.exp(value))));
  const logMass = maximum + logScale;
  if (!Number.isFinite(logMass)) fail('INVALID', 'NUMERICAL_OVERFLOW');
  if (logMass > roundoff) fail('INVALID', 'PROBABILITY_MASS_EXCEEDS_ONE');
  return { logMass, logprobs:centered.map(value => value - logScale) };
}

function weightedTerm(logWeight: number, difference: number): number {
  if (difference === 0) return 0;
  const weight = Math.exp(logWeight);
  if (weight >= 2 ** -1022) return weight * difference;
  return Math.sign(difference) * Math.exp(logWeight + Math.log(Math.abs(difference)));
}

export function computeTopTKl(referenceTopT: unknown, candidateLogprobs: unknown): TopTKlResult {
  try {
    const reference = entries(referenceTopT), candidate = entries(candidateLogprobs);
    normalize([...candidate.values()]);
    const support = [...reference.keys()].sort((left, right) => left - right);
    const referenceValues = support.map(tokenId => reference.get(tokenId)!);
    const candidateValues = support.map(tokenId => {
      const value = candidate.get(tokenId);
      if (value === undefined) fail('UNKNOWN', 'MISSING_SUPPORT_LOGPROB');
      return value;
    });
    const referenceNormalized = normalize(referenceValues), candidateNormalized = normalize(candidateValues);
    const klTerms: number[] = [], legacyTerms: number[] = [];
    for (let index = 0; index < support.length; index++) {
      const referenceLogprob = referenceNormalized.logprobs[index]!;
      klTerms.push(weightedTerm(referenceLogprob, referenceLogprob - candidateNormalized.logprobs[index]!));
      legacyTerms.push(weightedTerm(referenceLogprob, referenceLogprob - candidateValues[index]!));
    }
    const klT = sum(klTerms), klAmend2 = sum(legacyTerms);
    const klAbsoluteTerms = sum(klTerms.map(value => Math.abs(value)));
    const legacyAbsoluteTerms = sum(legacyTerms.map(value => Math.abs(value)));
    if (![klT, klAmend2, klAbsoluteTerms, legacyAbsoluteTerms].every(Number.isFinite))
      fail('INVALID', 'NUMERICAL_OVERFLOW');
    if (klT < -roundoff * Math.max(1, klAbsoluteTerms) ||
        klAmend2 < -roundoff * Math.max(1, legacyAbsoluteTerms)) fail('INVALID', 'NEGATIVE_DIVERGENCE');
    return { ...boundary, status:'COMPUTED', supportSize:support.length,
      klT:Math.max(0, klT), klAmend2:Math.max(0, klAmend2),
      referenceLogMass:referenceNormalized.logMass, candidateLogMass:candidateNormalized.logMass,
      referenceMass:Math.exp(referenceNormalized.logMass), candidateMass:Math.exp(candidateNormalized.logMass) };
  } catch (error) {
    if (error instanceof ScoreFailure) return { ...boundary, status:error.status, reason:error.message };
    throw error;
  }
}
