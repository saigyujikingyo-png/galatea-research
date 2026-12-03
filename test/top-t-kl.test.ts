import assert from 'node:assert/strict';
import test from 'node:test';
import { computeTopTKl, MAX_TOP_T_KL_ENTRIES } from '../src/top-t-kl.ts';
import type { TokenLogprob, TopTKlResult } from '../src/top-t-kl.ts';

function scores(probabilities: readonly number[], tokenIds = [7, 19]): TokenLogprob[] {
  return probabilities.map((probability, index) => ({ tokenId:tokenIds[index]!, logprob:Math.log(probability) }));
}

function computed(reference: unknown, candidate: unknown): Extract<TopTKlResult, { status: 'COMPUTED' }> {
  const result = computeTopTKl(reference, candidate);
  assert.equal(result.status, 'COMPUTED', JSON.stringify(result));
  if (result.status !== 'COMPUTED') throw new Error('Expected a numerical result');
  return result;
}

function close(actual: number, expected: number, tolerance = 2e-14): void {
  assert.ok(Number.isFinite(actual));
  assert.ok(Math.abs(actual - expected) <= tolerance, `${actual} != ${expected}`);
}

function unavailable(reference: unknown, candidate: unknown, status: string, reason: string): void {
  const result = computeTopTKl(reference, candidate);
  assert.deepEqual(result, { scope:'SUPPLIED_REFERENCE_SUPPORT', evidence:'UNATTESTED_NUMERICAL_INPUTS',
    serverExecution:'UNKNOWN', trainingEffect:'NOT_EVALUATED', status, reason });
}

test('independent self inputs have zero conditional KL but retain the positive legacy offset', () => {
  const result = computed(scores([0.4, 0.1]), scores([0.4, 0.1]).reverse());
  assert.equal(result.klT, 0);
  close(result.klAmend2, Math.LN2);
  close(result.referenceMass, 0.5);
  close(result.candidateMass, 0.5);
  close(result.referenceLogMass, -Math.LN2);
  close(result.candidateLogMass, -Math.LN2);
  assert.equal(result.supportSize, 2);
  assert.equal(result.evidence, 'UNATTESTED_NUMERICAL_INPUTS');
  assert.equal(result.serverExecution, 'UNKNOWN');
  assert.equal(result.trainingEffect, 'NOT_EVALUATED');
});

test('reversed three-to-one odds give half log three, not the one-sided historical value', () => {
  const result = computed(scores([0.3, 0.1]), scores([0.1, 0.3]));
  close(result.klT, Math.log(3) / 2);
  close(result.klAmend2, Math.log(3) / 2 + Math.log(2.5));
  close(result.referenceMass, 0.4);
  close(result.candidateMass, 0.4);
  close(result.klAmend2 + result.candidateLogMass, result.klT);
  assert.ok(result.klT > 0);
});

test('both sides are normalized on reference T, never the candidate top set or its union', () => {
  const reference = scores([0.3, 0.1]);
  const candidate = scores([0.1, 0.3]);
  const result = computed(reference, [...candidate, { tokenId:88, logprob:Math.log(0.5) }]);
  assert.deepEqual(result, computed(reference, candidate));
  close(result.klT, Math.log(3) / 2);
  close(result.candidateMass, 0.4);
});

test('three-token unequal coverage has the independent quarter-log-two closed form', () => {
  const reference = scores([0.25, 0.125, 0.125], [7, 19, 31]);
  const candidate = scores([0.0625, 0.125, 0.0625], [7, 19, 31]).reverse();
  const result = computed(reference, candidate);
  close(result.klT, Math.LN2 / 4);
  close(result.klAmend2, 9 * Math.LN2 / 4);
  close(result.referenceMass, 0.5);
  close(result.candidateMass, 0.25);
});

test('KL remains directional even though both distributions are normalized', () => {
  const uniform = scores([0.5, 0.5]), skew = scores([0.75, 0.25]);
  const forward = computed(uniform, skew), reverse = computed(skew, uniform);
  close(forward.klT, Math.log(4 / 3) / 2);
  close(reverse.klT, 0.75 * Math.log(3) - Math.LN2);
  assert.ok(forward.klT > reverse.klT);
  close(forward.klAmend2, forward.klT);
  close(reverse.klAmend2, reverse.klT);
});

test('equal conditional shapes with different captured masses are not full-model equality', () => {
  const result = computed(scores([0.4, 0.1]), scores([0.2, 0.05]));
  close(result.klT, 0);
  close(result.klAmend2, Math.log(4));
  close(result.referenceMass, 0.5);
  close(result.candidateMass, 0.25);
  assert.equal(result.scope, 'SUPPLIED_REFERENCE_SUPPORT');
  assert.equal(result.serverExecution, 'UNKNOWN');
});

test('independent log-mass shifts preserve KL and shift only the legacy candidate-mass term', () => {
  const reference = scores([0.3, 0.1]).map(entry => ({ ...entry, logprob:entry.logprob - 3 }));
  const candidate = scores([0.1, 0.3]).map(entry => ({ ...entry, logprob:entry.logprob - 7 }));
  const result = computed(reference, candidate);
  close(result.klT, Math.log(3) / 2);
  close(result.klAmend2, Math.log(3) / 2 + Math.log(2.5) + 7);
  close(result.referenceLogMass, Math.log(0.4) - 3);
  close(result.candidateLogMass, Math.log(0.4) - 7);
});

test('finite log-space inputs remain comparable when both raw masses underflow', () => {
  const reference = scores([0.3, 0.1]).map(entry => ({ ...entry, logprob:entry.logprob - 1000 }));
  const candidate = scores([0.1, 0.3]).map(entry => ({ ...entry, logprob:entry.logprob - 1200 }));
  const result = computed(reference, candidate);
  close(result.klT, Math.log(3) / 2, 2e-12);
  close(result.klAmend2, Math.log(3) / 2 + Math.log(2.5) + 1200, 2e-12);
  close(result.referenceLogMass, Math.log(0.4) - 1000, 2e-12);
  close(result.candidateLogMass, Math.log(0.4) - 1200, 2e-12);
  assert.equal(result.referenceMass, 0);
  assert.equal(result.candidateMass, 0);
});

test('centered log normalization preserves self identity even when log mass loses its additive scale', () => {
  const result = computed([{ tokenId:0, logprob:-1e300 }, { tokenId:1, logprob:-1e300 }],
    [{ tokenId:1, logprob:-1e300 }, { tokenId:0, logprob:-1e300 }]);
  assert.equal(result.klT, 0);
  assert.equal(result.klAmend2, 1e300);
  assert.equal(result.referenceLogMass, -1e300);
});

test('an individually underflowing candidate probability still contributes finite log-space divergence', () => {
  const result = computed(scores([0.5, 0.5]),
    [{ tokenId:7, logprob:-Math.LN2 }, { tokenId:19, logprob:-Math.LN2 - 2000 }]);
  close(result.klT, 1000 - Math.LN2, 2e-12);
  close(result.klAmend2, 1000, 2e-12);
  close(result.candidateLogMass, -Math.LN2);
});

test('large finite KL is not overflow merely because the two separately reported metrics sum to infinity', () => {
  const result = computed([{ tokenId:0, logprob:0 }, { tokenId:1, logprob:-1000 }],
    [{ tokenId:0, logprob:-1e308 }, { tokenId:1, logprob:0 }]);
  assert.equal(result.klT, 1e308);
  assert.equal(result.klAmend2, 1e308);
});

test('tiny reference weights retain representable contributions when multiplied by large log differences', () => {
  const tails = MAX_TOP_T_KL_ENTRIES - 1;
  for (const distance of [746, 740]) {
    const reference = Array.from({ length:tails + 1 }, (_unused, tokenId) =>
      ({ tokenId, logprob:tokenId === 0 ? -1 : -1 - distance }));
    const candidate = Array.from({ length:tails + 1 }, (_unused, tokenId) =>
      ({ tokenId, logprob:tokenId === 0 ? -1 : -1e308 }));
    const result = computed(reference, candidate);
    const expectedKl = Math.exp(Math.log(tails) + Math.log(1e308) - distance);
    close(result.klT, expectedKl, expectedKl * 5e-13);
    close(result.klAmend2, 1 + expectedKl, 2e-15);
    close(result.klAmend2 + result.candidateLogMass, result.klT, 2e-15);
  }
});

test('singleton support has zero conditional divergence regardless of the omitted mass', () => {
  const result = computed(scores([1], [0]), scores([0.125], [0]));
  assert.equal(result.klT, 0);
  close(result.klAmend2, Math.log(8));
  close(result.candidateMass, 0.125);
  assert.equal(result.supportSize, 1);
});

test('token IDs, not list positions, align the support and inputs are not mutated', () => {
  const reference = Object.freeze(scores([0.3, 0.1]).map(Object.freeze));
  const candidate = Object.freeze(scores([0.1, 0.3]).reverse().map(Object.freeze));
  const result = computed(reference, candidate);
  assert.deepEqual(result, computed([...reference].reverse(), [...candidate].reverse()));
  close(result.klT, Math.log(3) / 2);
});

test('a missing candidate token is UNKNOWN rather than intersection, zero, or floor-filled self agreement', () => {
  unavailable(scores([0.4, 0.1]), scores([0.4, 0.1], [7, 23]), 'UNKNOWN', 'MISSING_SUPPORT_LOGPROB');
  unavailable(scores([0.4, 0.1]), scores([0.4], [7]), 'UNKNOWN', 'MISSING_SUPPORT_LOGPROB');
});

test('duplicate IDs and malformed entry identities are invalid on either side', () => {
  const valid = scores([0.4, 0.1]);
  const duplicate = scores([0.4, 0.1], [7, 7]);
  unavailable(duplicate, valid, 'INVALID', 'DUPLICATE_TOKEN_ID');
  unavailable(valid, duplicate, 'INVALID', 'DUPLICATE_TOKEN_ID');
  for (const tokenId of [-1, -0, 0.5, 2147483648, NaN, '7']) {
    const malformed = [{ tokenId, logprob:-1 }];
    unavailable(malformed, valid, 'INVALID', 'TOKEN_ID');
    unavailable(valid, malformed, 'INVALID', 'TOKEN_ID');
  }
});

test('unbounded, empty, sparse or non-record inputs cannot produce metrics', () => {
  const valid = scores([0.4, 0.1]);
  for (const malformed of [null, undefined, {}, [], new Array(MAX_TOP_T_KL_ENTRIES + 1)]) {
    unavailable(malformed, valid, 'INVALID', 'ENTRY_COUNT');
    unavailable(valid, malformed, 'INVALID', 'ENTRY_COUNT');
  }
  for (const malformed of [[null], [[7, -1]], new Array(2), [{ tokenId:7 }],
    [{ tokenId:7, logprob:-1, decoded:'not-an-ID' }]]) {
    unavailable(malformed, valid, 'INVALID', 'ENTRY_FIELDS');
    unavailable(valid, malformed, 'INVALID', 'ENTRY_FIELDS');
  }
});

test('missing values and the frozen vLLM clamp sentinel remain UNKNOWN without metric substitution', () => {
  const valid = scores([0.4, 0.1]);
  for (const logprob of [null, undefined, -9999]) {
    const reason = logprob === -9999 ? 'AMBIGUOUS_CLAMPED_LOGPROB' : 'MISSING_LOGPROB';
    const malformed = [{ tokenId:7, logprob }, { tokenId:19, logprob:-2 }];
    unavailable(malformed, valid, 'UNKNOWN', reason);
    unavailable(valid, malformed, 'UNKNOWN', reason);
  }
});

test('nonfinite and positive scores are rejected, not treated as valid finite probabilities', () => {
  const valid = scores([0.4, 0.1]);
  for (const logprob of [NaN, Infinity, -Infinity, 0.01, '-1']) {
    const malformed = [{ tokenId:7, logprob }];
    unavailable(malformed, valid, 'INVALID', 'FINITE_LOGPROB_REQUIRED');
    unavailable(valid, malformed, 'INVALID', 'FINITE_LOGPROB_REQUIRED');
  }
});

test('normalization does not hide impossible raw probability mass, including candidate extras', () => {
  const valid = scores([0.4, 0.1]), excessive = scores([0.8, 0.8]);
  unavailable(excessive, valid, 'INVALID', 'PROBABILITY_MASS_EXCEEDS_ONE');
  unavailable(valid, excessive, 'INVALID', 'PROBABILITY_MASS_EXCEEDS_ONE');
  unavailable(valid, [...valid, { tokenId:88, logprob:Math.log(0.75) }],
    'INVALID', 'PROBABILITY_MASS_EXCEEDS_ONE');
});
