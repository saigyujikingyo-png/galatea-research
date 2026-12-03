import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import test from 'node:test';
import { FINITE_MEMORY_LIMITS, reconstructFiniteMemory } from '../src/finite-memory-reconstruction.ts';
import type { FiniteMemoryInput, FiniteMemoryResult } from '../src/finite-memory-reconstruction.ts';

type Mutable<T> = T extends readonly (infer V)[] ? Mutable<V>[]
  : T extends object ? { -readonly [K in keyof T]: Mutable<T[K]> } : T;
const copy = <T>(value: T): Mutable<T> => structuredClone(value) as Mutable<T>;
const sha = (s: string) => createHash('sha256').update(s, 'utf8').digest('hex');
const ref = (id: string, revision = 1) => ({ id, revision });
const origins = (ids: readonly string[]) => ({ direct: ids.map(id => ref(id)), closure: ids.map(id => ref(id)) });
const log = (p: number): number | 'ZERO' => p === 0 ? 'ZERO' : Math.log(p);
function fixture(): Mutable<FiniteMemoryInput> {
  const query = { id: 'synthetic-query', text: 'Which state does the synthetic record describe?' };
  const claimId = 'synthetic-parent-claim', claimText = 'The synthetic record has one of the declared states.';
  const domain = ref('synthetic-domain'), priorModel = ref('synthetic-prior-model'), observationModel = ref('synthetic-observation-model');
  const binding = { queryId: query.id, claimId, querySha256: sha(query.text), claimTextSha256: sha(claimText), domain };
  const input: FiniteMemoryInput = { query, claimId, claimText,
    domain: { ref: domain, definition: 'Only the declared finite alternatives; coverage outside this domain is unknown.',
      candidates: ['A', 'B', 'Z'].map(candidateId => ({ candidateId, role: 'VALUE', otherDefinition: null,
        origins: origins(['candidate-' + candidateId]) })) },
    prior: { model: priorModel, binding, origins: origins(['prior-source']),
      logP: [0.6, 0.4, 0].map((p, i) => ({ candidateId: ['A', 'B', 'Z'][i]!, value: log(p) })) },
    observation: { status: 'OBSERVED', id: 'synthetic-observation', origins: origins(['trace-source']) },
    observationModel: { model: observationModel, binding, observationId: 'synthetic-observation',
      kind: 'CONDITIONAL_OBSERVATION_ROW', conditionedOnPrior: priorModel, sharedSourceIds: [], origins: origins([]),
      logLikelihood: [0.2, 0.8, 1].map((p, i) => ({ candidateId: ['A', 'B', 'Z'][i]!, value: log(p) })) },
    sourceSnapshot: { id: 'synthetic-current-snapshot', states: [
      domain, priorModel, observationModel, ...['prior-source', 'trace-source', 'candidate-A', 'candidate-B', 'candidate-Z'].map(id => ref(id)),
    ].map(sourceRef => ({ ref: sourceRef, access: 'readable', reason: 'current' })) },
  };
  // Break shared fixture references so a scope mutation tests one binding, not both.
  return { ...copy(input), prior: copy(input.prior), observationModel: copy(input.observationModel) };
}
function two(): Mutable<FiniteMemoryInput> {
  const input = fixture();
  input.domain.candidates = input.domain.candidates.slice(0, 2);
  input.prior.logP = ['A', 'B'].map(candidateId => ({ candidateId, value: Math.log(0.5) }));
  input.observationModel!.logLikelihood = ['A', 'B'].map(candidateId => ({ candidateId, value: 0 }));
  return input;
}
function success(r: FiniteMemoryResult) {
  if (r.status !== 'POSTERIOR' && r.status !== 'PRIOR_ONLY') assert.fail('Expected a complete posterior, got ' + r.status);
  return r;
}
function failure(r: FiniteMemoryResult, status: 'REFUSED' | 'UNAVAILABLE', reason: string) {
  assert.equal(r.status, status);
  assert.ok('reason' in r); assert.equal(r.reason, reason); assert.equal(r.posterior, null);
}
function near(actual: number, expected: number, tolerance = 1e-12) {
  assert.ok(Math.abs(actual - expected) <= tolerance, 'Expected ' + actual + ' near ' + expected);
}
function missing(input = fixture()): Mutable<FiniteMemoryInput> {
  input.observation = { status: 'MISSING', id: input.observation.id, basis: 'CONFIRMED_NO_INFORMATION', origins: input.observation.origins };
  input.observationModel!.kind = 'EXPLICIT_UNINFORMATIVE_MISSING';
  input.observationModel!.logLikelihood = input.domain.candidates.map(c => ({ candidateId: c.candidateId, value: 0 }));
  return input;
}

test('finite golden posterior preserves exact structural zero and conditional reconstructed semantics', () => {
  const input = fixture(), r = success(reconstructFiniteMemory(input));
  assert.equal(r.status, 'POSTERIOR');
  near(r.posterior[0]!.probability, 3 / 11); near(r.posterior[1]!.probability, 8 / 11);
  assert.equal(r.posterior[2]!.probability, 0); assert.equal(r.posterior[2]!.logProbability, 'ZERO');
  near(r.logNormalizer, Math.log(0.44)); near(r.posterior.reduce((s, row) => s + row.probability, 0), 1);
  assert.equal(r.domain.condition, 'X_IN_C'); assert.equal(r.domain.coverage, 'COVERAGE_UNKNOWN'); assert.equal(r.domain.other, null);
  assert.equal(r.isReconstructed, true); assert.equal(r.verification, 'NOT_VERIFIED');
  assert.equal(r.sourceSemantics, 'CALLER_CURRENT_SNAPSHOT_NOT_AUTHORITY');
  assert.equal(r.queryId, input.query.id); assert.equal(r.claimId, input.claimId);
  assert.equal(r.claimTextSha256, sha(input.claimText));
  assert.ok(r.candidates[0]!.sourceRefs.some(source => source.id === 'prior-source' && source.revision === 1));
});

test('tables are bound by candidate ID, not row order, without dropping or adding candidates', () => {
  const input = fixture(), expected = success(reconstructFiniteMemory(input));
  input.prior.logP.reverse(); input.observationModel!.logLikelihood.reverse(); input.domain.candidates.reverse();
  const r = success(reconstructFiniteMemory(input));
  assert.deepEqual(r.posterior.map(row => row.candidateId), ['Z', 'B', 'A']);
  for (const row of r.posterior) near(row.probability, expected.posterior.find(v => v.candidateId === row.candidateId)!.probability);
  input.observationModel!.logLikelihood[0]!.candidateId = 'A';
  failure(reconstructFiniteMemory(input), 'UNAVAILABLE', 'MODEL_INCOMPLETE');
});

test('log-domain normalization recovers evidence whose direct floating products all underflow', () => {
  const input = two();
  input.observationModel!.logLikelihood[0]!.value = -1000;
  input.observationModel!.logLikelihood[1]!.value = -1001;
  assert.equal(Math.exp(-1000), 0); assert.equal(Math.exp(-1001), 0);
  const r = success(reconstructFiniteMemory(input));
  near(r.posterior[0]!.probability, 0.7310585786300049);
  near(r.posterior[1]!.probability, 0.2689414213699951);
  near(r.logNormalizer, -1000 + Math.log(0.5 * (1 + Math.exp(-1))));
});

test('linear posterior underflow is separate from structural zero and retains finite log posterior', () => {
  const input = two(); input.observationModel!.logLikelihood[1]!.value = -1000;
  const r = reconstructFiniteMemory(input);
  assert.equal(r.status, 'NUMERICAL_UNDERFLOW');
  if (r.status !== 'NUMERICAL_UNDERFLOW') assert.fail();
  assert.equal(r.posterior, null); assert.deepEqual(r.underflowCandidateIds, ['B']);
  assert.deepEqual(r.logPosterior.map(row => row.value), [0, -1000]);
  near(r.logNormalizer, Math.log(0.5)); assert.equal(r.verification, 'NOT_VERIFIED');
});

test('a shared extreme log-likelihood offset preserves prior odds rather than erasing them', () => {
  const input = fixture();
  input.observationModel!.logLikelihood.forEach(row => { row.value = -1e308; });
  const r = success(reconstructFiniteMemory(input));
  near(r.posterior[0]!.probability, 0.6); near(r.posterior[1]!.probability, 0.4);
  assert.equal(r.posterior[2]!.probability, 0); assert.equal(r.logNormalizer, -1e308);
});

test('all-zero likelihood or prior is ZERO_EVIDENCE without fabricated uniform/prior fallback', () => {
  for (const kind of ['likelihood', 'prior'] as const) {
    const input = fixture();
    for (const row of kind === 'prior' ? input.prior.logP : input.observationModel!.logLikelihood) row.value = 'ZERO';
    const r = reconstructFiniteMemory(input);
    assert.equal(r.status, 'ZERO_EVIDENCE'); assert.equal(r.posterior, null);
    assert.ok('reason' in r); assert.equal(r.reason, 'MODEL_INCOMPATIBLE');
  }
});

test('only explicit missing plus a complete uninformative model returns PRIOR_ONLY', () => {
  const input = missing(), r = success(reconstructFiniteMemory(input));
  assert.equal(r.status, 'PRIOR_ONLY'); near(r.posterior[0]!.probability, 0.6); near(r.posterior[1]!.probability, 0.4);
  assert.equal(r.posterior[2]!.probability, 0);
  const observed = fixture(); observed.observationModel!.logLikelihood.forEach(row => { row.value = 0; });
  assert.equal(reconstructFiniteMemory(observed).status, 'POSTERIOR');
  input.observationModel!.kind = 'CONDITIONAL_OBSERVATION_ROW';
  failure(reconstructFiniteMemory(input), 'UNAVAILABLE', 'MODEL_INCOMPATIBLE');
  input.observationModel!.kind = 'EXPLICIT_UNINFORMATIVE_MISSING'; input.observationModel!.logLikelihood[0]!.value = Math.log(0.9);
  failure(reconstructFiniteMemory(input), 'UNAVAILABLE', 'MODEL_INCOMPATIBLE');
});

test('missing model or a missing prior/likelihood entry never becomes an uninformative model', () => {
  for (const field of ['model', 'prior', 'likelihood'] as const) {
    const input = missing();
    if (field === 'model') input.observationModel = null;
    else if (field === 'prior') input.prior.logP.pop();
    else input.observationModel!.logLikelihood.pop();
    failure(reconstructFiniteMemory(input), 'UNAVAILABLE', field === 'model' ? 'MODEL_MISSING' : 'MODEL_INCOMPLETE');
  }
});

test('denial, revocation and expiry of S, y, candidate, model or ancestor block even missing observations', () => {
  for (const source of ['prior-source', 'trace-source', 'candidate-A', 'synthetic-prior-model', 'ancestor']) {
    for (const reason of ['not-granted', 'revoked', 'expired'] as const) {
      const input = missing();
      input.prior.origins.closure.push(ref('ancestor'));
      input.sourceSnapshot.states.push({ ref: ref('ancestor'), access: 'readable', reason: 'current' });
      const state = input.sourceSnapshot.states.find(s => s.ref.id === source)!;
      state.access = 'unreadable'; state.reason = reason;
      const r = reconstructFiniteMemory(input);
      failure(r, 'REFUSED', reason === 'not-granted' ? 'NOT_GRANTED' : reason.toUpperCase());
      assert.equal(r.observationState, 'MISSING');
      assert.ok(!JSON.stringify(r).includes(input.claimText));
    }
  }
});

test('unavailable or absent current states stay unavailable; observation refusal is never missing', () => {
  for (const reason of ['unknown', 'clock-unavailable', 'source-unavailable'] as const) {
    const input = missing(), state = input.sourceSnapshot.states.find(s => s.ref.id === 'prior-source')!;
    state.access = 'unknown'; state.reason = reason;
    failure(reconstructFiniteMemory(input), 'UNAVAILABLE', 'SOURCE_UNAVAILABLE');
  }
  const missingState = missing(); missingState.sourceSnapshot.states = missingState.sourceSnapshot.states.filter(s => s.ref.id !== 'prior-source');
  failure(reconstructFiniteMemory(missingState), 'UNAVAILABLE', 'SOURCE_STATUS_MISSING');
  const unavailable = missing();
  unavailable.observation = { status: 'UNAVAILABLE', id: unavailable.observation.id, reason: 'revoked', origins: origins([]) };
  failure(reconstructFiniteMemory(unavailable), 'REFUSED', 'REVOKED');
  unavailable.observation.reason = 'source-unavailable';
  failure(reconstructFiniteMemory(unavailable), 'UNAVAILABLE', 'SOURCE_UNAVAILABLE');
});

test('shared ancestry requires explicit conditional binding, including the same source ID across revisions', () => {
  const input = fixture();
  input.prior.origins.closure.push(ref('common-root', 1));
  input.observation.origins.closure.push(ref('common-root', 2));
  input.sourceSnapshot.states.push(...[1, 2].map(revision => ({ ref: ref('common-root', revision), access: 'readable' as const, reason: 'current' as const })));
  failure(reconstructFiniteMemory(input), 'UNAVAILABLE', 'DEPENDENCE_UNDECLARED');
  input.observationModel!.sharedSourceIds = ['common-root'];
  const r = success(reconstructFiniteMemory(input)); near(r.posterior[1]!.probability, 8 / 11);
  assert.equal(r.candidates[0]!.sourceRefs.filter(s => s.id === 'common-root').length, 2);
  input.observationModel!.conditionedOnPrior.revision++;
  failure(reconstructFiniteMemory(input), 'UNAVAILABLE', 'DEPENDENCE_UNDECLARED');
});

test('duplicate references do not multiply evidence, while omitted ancestors and model rows are rejected', () => {
  const input = fixture(), before = reconstructFiniteMemory(input);
  input.prior.origins.direct.push(copy(input.prior.origins.direct[0]!));
  input.prior.origins.closure.push(copy(input.prior.origins.closure[0]!));
  input.sourceSnapshot.states.push(copy(input.sourceSnapshot.states[0]!));
  assert.deepEqual(reconstructFiniteMemory(input), before);
  input.prior.origins.closure = [];
  failure(reconstructFiniteMemory(input), 'UNAVAILABLE', 'MODEL_INCOMPLETE');
});

test('query and parent claim bind exact UTF-8 text, IDs and domain revision without normalization', () => {
  for (const which of ['query-id', 'claim-id', 'query-text', 'claim-text', 'domain'] as const) {
    const input = fixture();
    if (which === 'query-id') input.query.id += '-changed';
    if (which === 'claim-id') input.claimId += '-changed';
    if (which === 'query-text') input.query.text += ' ';
    if (which === 'claim-text') input.claimText += ' ';
    if (which === 'domain') input.domain.ref.revision++;
    failure(reconstructFiniteMemory(input), 'UNAVAILABLE', 'SCOPE_MISMATCH');
  }
  const input = fixture(); input.claimText = '合成事实：é。';
  input.prior.binding.claimTextSha256 = sha(input.claimText); input.observationModel!.binding.claimTextSha256 = sha(input.claimText);
  assert.equal(success(reconstructFiniteMemory(input)).claimTextSha256, sha('合成事实：é。'));
  input.claimText = input.claimText.normalize('NFD');
  failure(reconstructFiniteMemory(input), 'UNAVAILABLE', 'SCOPE_MISMATCH');
});

test('OTHER is explicit, fully modeled and never upgrades unknown coverage', () => {
  const input = fixture(); input.domain.candidates[2]!.role = 'OTHER'; input.domain.candidates[2]!.otherDefinition = 'Every alternative outside A and B in this declared model.';
  const r = success(reconstructFiniteMemory(input));
  assert.deepEqual(r.domain.other, { candidateId: 'Z', definition: input.domain.candidates[2]!.otherDefinition });
  assert.equal(r.domain.coverage, 'COVERAGE_UNKNOWN');
  input.observationModel!.logLikelihood.pop();
  failure(reconstructFiniteMemory(input), 'UNAVAILABLE', 'MODEL_INCOMPLETE');
  const undefinedOther = fixture(); undefinedOther.domain.candidates[2]!.role = 'OTHER';
  failure(reconstructFiniteMemory(undefinedOther), 'UNAVAILABLE', 'MODEL_INCOMPLETE');
  const oracle = fixture();
  assert.throws(() => reconstructFiniteMemory({ ...oracle, domain: { ...oracle.domain, coverageComplete: true } } as never), /FINITE_MEMORY_INVALID_INPUT/);
});

test('nonfinite or invalid probabilities and overflowing arithmetic do not become zero evidence', () => {
  for (const value of [NaN, Infinity, -Infinity, 0.1]) {
    const input = fixture(); input.observationModel!.logLikelihood[0]!.value = value;
    failure(reconstructFiniteMemory(input), 'UNAVAILABLE', 'INVALID_INPUT');
  }
  const badPrior = fixture(); badPrior.prior.logP[0]!.value = Math.log(0.7);
  failure(reconstructFiniteMemory(badPrior), 'UNAVAILABLE', 'MODEL_INCOMPATIBLE');
  const overflow = two();
  overflow.prior.logP[0]!.value = 0; overflow.prior.logP[1]!.value = -1e308;
  overflow.observationModel!.logLikelihood[0]!.value = 'ZERO'; overflow.observationModel!.logLikelihood[1]!.value = -1e308;
  failure(reconstructFiniteMemory(overflow), 'UNAVAILABLE', 'NUMERICAL_FAILURE');
});

test('unrelated source states remain visible for V without becoming extra Bayesian evidence', () => {
  const input = fixture(), expected = success(reconstructFiniteMemory(input));
  input.sourceSnapshot.states.push({ ref: ref('external-witness'), access: 'unreadable', reason: 'revoked' });
  const r = success(reconstructFiniteMemory(input));
  assert.deepEqual(r.posterior, expected.posterior);
  assert.ok(r.sourceStates.some(s => s.ref.id === 'external-witness' && s.reason === 'revoked'));
  assert.ok(!r.candidates.some(c => c.sourceRefs.some(s => s.id === 'external-witness')));
  assert.throws(() => reconstructFiniteMemory({ ...input, nliLogits: [1, 2, 3] } as never), /FINITE_MEMORY_INVALID_INPUT/);
});

test('own-data capture rejects accessors, proxies, sparse arrays and inconsistent current state without invoking callbacks', () => {
  let calls = 0;
  const input = fixture(), accessor = { ...input, get claimText() { calls++; return input.claimText; } };
  assert.throws(() => reconstructFiniteMemory(accessor), /FINITE_MEMORY_INVALID_INPUT/);
  const proxy = new Proxy(input, { get() { calls++; throw new Error('must not execute'); }, ownKeys() { calls++; return []; } });
  assert.throws(() => reconstructFiniteMemory(proxy), /FINITE_MEMORY_INVALID_INPUT/);
  assert.equal(calls, 0);
  const sparse = fixture(); delete sparse.domain.candidates[0];
  assert.throws(() => reconstructFiniteMemory(sparse), /FINITE_MEMORY_INVALID_INPUT/);
  const wrong = fixture(); wrong.sourceSnapshot.states[0]!.reason = 'expired';
  assert.throws(() => reconstructFiniteMemory(wrong), /FINITE_MEMORY_INVALID_INPUT/);
  const conflict = fixture(); conflict.sourceSnapshot.states.push({ ref: copy(conflict.sourceSnapshot.states[0]!.ref), access: 'unreadable', reason: 'revoked' });
  assert.throws(() => reconstructFiniteMemory(conflict), /FINITE_MEMORY_INVALID_INPUT/);
});

test('result snapshots are deeply immutable and detached; inputs remain unchanged', () => {
  const input = fixture(), before = copy(input), r = success(reconstructFiniteMemory(input)), saved = JSON.stringify(r);
  assert.deepEqual(input, before);
  assert.ok(Object.isFrozen(r)); assert.ok(Object.isFrozen(r.posterior)); assert.ok(Object.isFrozen(r.sourceStates[0]!.ref));
  input.query.text = 'Changed after inference'; input.sourceSnapshot.states[0]!.ref.revision = 9;
  input.observationModel!.logLikelihood[0]!.value = 'ZERO';
  assert.equal(JSON.stringify(r), saved);
  assert.throws(() => Object.assign(r.posterior[0]!, { probability: 1 }), TypeError);
});

test('the declared 128-candidate boundary computes all rows; larger domains are rejected', () => {
  const input = fixture(), count = FINITE_MEMORY_LIMITS.candidates;
  input.domain.candidates = Array.from({ length: count }, (_, i) => ({ candidateId: 'candidate-' + i, role: 'VALUE', otherDefinition: null, origins: origins([]) }));
  input.prior.logP = input.domain.candidates.map(c => ({ candidateId: c.candidateId, value: Math.log(1 / count) }));
  input.observationModel!.logLikelihood = input.domain.candidates.map(c => ({ candidateId: c.candidateId, value: 0 }));
  const r = success(reconstructFiniteMemory(input));
  assert.equal(r.posterior.length, 128);
  for (const row of r.posterior) near(row.probability, 1 / 128);
  near(r.posterior.reduce((s, row) => s + row.probability, 0), 1);
  input.domain.candidates.push({ candidateId: 'overflow', role: 'VALUE', otherDefinition: null, origins: origins([]) });
  assert.throws(() => reconstructFiniteMemory(input), /FINITE_MEMORY_INVALID_INPUT/);
});
