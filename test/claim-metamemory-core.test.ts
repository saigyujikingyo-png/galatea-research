import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import test from 'node:test';
import { assessClaimMetamemory, evaluateClaimVerification } from '../src/claim-metamemory-core.ts';
import type { ClaimMetamemoryInput, ClaimVerificationInput, RelationEvidenceInput, VerificationAction, VerificationTool } from '../src/claim-metamemory-core.ts';
import { reconstructFiniteMemory } from '../src/finite-memory-reconstruction.ts';
import type { FiniteMemoryBinding, FiniteMemoryInput, FiniteMemoryResult } from '../src/finite-memory-reconstruction.ts';
import type { ClaimCandidate, ClaimEvidence, NliLogits } from '../src/cognitive-claim-assessment.ts';
import { assessClaims } from '../src/cognitive-claim-assessment.ts';
import { memoryFactPassages } from '../src/memory-fact-concepts.ts';
import type { FactExtractionRow, GroundedFact } from '../src/memory-fact-concepts.ts';
import { fitEntityPairScorer, resolveMemoryEntities, SYNTHETIC_FACT_EMBEDDING } from '../src/memory-entity-resolution.ts';
import type { EntityMentionPoint, EntityResolution } from '../src/memory-entity-resolution.ts';

// Declared finite numerical fixtures, never authenticated source/tool/model observations.
const sha = (text: string) => createHash('sha256').update(text, 'utf8').digest('hex');
const claimText = 'The synthetic lamp is blue.', queryText = 'What colour is the synthetic lamp?';
const domain = { id: 'synthetic-domain', revision: 1 }, prior = { id: 'synthetic-prior', revision: 1 };
const model = { id: 'synthetic-observation-model', revision: 1 };
const sourceA = { id: 'synthetic-source-A', revision: 1 }, sourceB = { id: 'synthetic-source-B', revision: 1 };
const bound: FiniteMemoryBinding = { queryId: 'query-1', claimId: 'claim-1', querySha256: sha(queryText), claimTextSha256: sha(claimText), domain };
const calibration = { modelKey: 'synthetic-nli-arithmetic-only', temperature: 1 };
function posterior(a = .6): Extract<FiniteMemoryResult, { status: 'POSTERIOR' | 'PRIOR_ONLY' }> {
  return { queryId: bound.queryId, claimId: bound.claimId, querySha256: bound.querySha256, claimTextSha256: bound.claimTextSha256,
    domain: { ref: domain, condition: 'X_IN_C', coverage: 'COVERAGE_UNKNOWN', other: { candidateId: 'other', definition: 'Every value except blue.' } },
    priorModel: prior, observationModel: model, observationState: 'OBSERVED', sourceSnapshotId: 'synthetic-snapshot',
    sourceStates: [domain, prior, model, sourceA, sourceB].map(ref => ({ ref, access: 'readable', reason: 'current' })),
    candidates: [{ candidateId: 'blue', sourceRefs: [sourceA] }, { candidateId: 'other', sourceRefs: [sourceB] }],
    isReconstructed: true, verification: 'NOT_VERIFIED', sourceSemantics: 'CALLER_CURRENT_SNAPSHOT_NOT_AUTHORITY',
    status: 'POSTERIOR', logNormalizer: 0,
    posterior: [{ candidateId: 'blue', probability: a, logProbability: a === 0 ? 'ZERO' : Math.log(a) },
      { candidateId: 'other', probability: 1 - a, logProbability: a === 1 ? 'ZERO' : Math.log(1 - a) }] };
}
function action(id: string, blue: number, other: number): VerificationAction {
  return { id, losses: [{ candidateId: 'other', loss: other }, { candidateId: 'blue', loss: blue }] };
}
function outcome(id: string, kind: 'OBSERVATION' | 'FAILURE', blue: number, other: number) {
  return { id, kind, likelihood: [{ candidateId: 'other', probability: other }, { candidateId: 'blue', probability: blue }] };
}
function tool(id = 'inspect', cost = .04): VerificationTool {
  return { id, modelId: 'synthetic-observation-table', modelApplicability: { status: 'APPLICABLE', domain }, cost: { value: cost, unit: 'loss' },
    outcomes: [outcome('saw-blue', 'OBSERVATION', .8, 0), outcome('saw-other', 'OBSERVATION', 0, .8),
      outcome('failed', 'FAILURE', .2, .2), outcome('impossible', 'OBSERVATION', 0, 0)] };
}
function problem(): ClaimVerificationInput {
  return { binding: bound, reconstruction: posterior(), lossUnit: 'loss',
    actions: [action('answer-blue', 0, 1), action('answer-other', 1, 0), action('abstain', .25, .25)], tools: [tool()] };
}
function available(input: ClaimVerificationInput) {
  const result = evaluateClaimVerification(input); assert.equal(result.status, 'AVAILABLE');
  if (result.status !== 'AVAILABLE') throw new Error('expected available finite decision model');
  return result;
}
function unavailable(input: ClaimVerificationInput, reason: string) {
  const result = evaluateClaimVerification(input); assert.equal(result.status, 'VOI_UNAVAILABLE');
  if (result.status !== 'VOI_UNAVAILABLE') throw new Error('expected unavailable finite decision model');
  assert.equal(result.reason, reason); assert.equal(Object.hasOwn(result, 'riskBeforeObservation'), false);
}
function near(actual: number, expected: number, tolerance = 1e-12) { assert(Math.abs(actual - expected) <= tolerance, `${actual} != ${expected}`); }
function evidence(logits: NliLogits | null, second = false): ClaimEvidence {
  const exactText = second ? 'The synthetic lamp is red.' : claimText;
  return { sourceRef: second ? sourceB : sourceA, sourceText: exactText, exactText,
    range: { unit: 'UTF8_BYTES', startInclusive: 0, endExclusive: Buffer.byteLength(exactText) },
    nliLogits: logits, claimEmbedding: null, evidenceEmbedding: null, missing: { nli: logits === null, embedding: true },
    scoreBinding: { claimText, evidenceText: exactText, nliModelKey: logits === null ? null : calibration.modelKey } };
}
function claim(e = [evidence([8, 0, -8])]): ClaimCandidate { return { id: bound.claimId, text: claimText, language: 'en', evidence: e }; }
function assessment(): ClaimMetamemoryInput {
  const p = problem(); return { binding: bound, reconstruction: posterior(), claim: claim(), calibration,
    verificationProblem: { lossUnit: p.lossUnit, actions: p.actions, tools: p.tools } };
}

test('finite Bayes risk includes failure, abstention and the same complete candidate domain', () => {
  const input = problem(), result = available(input), value = result.tools[0]!;
  near(result.riskBeforeObservation, .25); assert.equal(result.minimumRiskActionId, 'abstain');
  near(value.expectedRiskAfterObservation, .05); near(value.expectedValueOfInformation, .20); near(value.netValue, .16);
  assert.deepEqual(result.positiveToolIds, ['inspect']); assert.equal(result.verification, 'NOT_VERIFIED');
  const failure = value.outcomes.find(row => row.kind === 'FAILURE')!;
  near(failure.probability, .2); near(failure.minimumRisk!, .25);
  assert.deepEqual(failure.posterior!.map(row => row.candidateId), ['blue', 'other']);
  near(failure.posterior![0]!.probability, .6); near(failure.posterior![1]!.probability, .4);
  const impossible = value.outcomes.find(row => row.id === 'impossible')!;
  assert.equal(impossible.probability, 0); assert.equal(impossible.posterior, null); assert.equal(impossible.minimumRisk, null);
  assert.equal(impossible.minimumRiskActionId, null);
  assert.equal(Object.hasOwn(result, 'permission'), false); assert.equal(Object.hasOwn(result, 'execute'), false);
  assert(Object.isFrozen(result.tools)); assert(Object.isFrozen(failure.posterior));
  assert.equal(Object.isFrozen(input), false, 'capturing inputs must not freeze caller-owned objects');
});

test('candidate rows align by ID; tool/action/outcome order and exact ties are deterministic', () => {
  const input = problem(), tied = [tool('zeta'), tool('alpha')];
  const first = available({ ...input, tools: tied, actions: [...input.actions!, action('zz-abstain', .25, .25)] });
  const second = available({ ...input, tools: [...tied].reverse().map(t => ({ ...t, outcomes: [...t.outcomes!].reverse()
    .map(o => ({ ...o, likelihood: [...o.likelihood!].reverse() })) })),
    actions: [...input.actions!, action('zz-abstain', .25, .25)].reverse().map(a => ({ ...a, losses: [...a.losses!].reverse() })) });
  assert.deepEqual(first, second); assert.deepEqual(first.positiveToolIds, ['alpha', 'zeta']); assert.equal(first.minimumRiskActionId, 'abstain');
});

test('uninformative observations earn exactly zero EVI; actual negative net value is not recommended', () => {
  const noInformation = { ...tool(), outcomes: [outcome('ordinary', 'OBSERVATION', .7, .7), outcome('failed', 'FAILURE', .3, .3)] };
  const result = available({ ...problem(), tools: [noInformation] });
  assert.equal(result.tools[0]!.expectedValueOfInformation, 0); assert.equal(result.tools[0]!.netValue, -.04);
  assert.deepEqual(result.positiveToolIds, []);
  const costly = available({ ...problem(), tools: [tool('costly', .3)] }); near(costly.tools[0]!.netValue, -.1);
  assert.deepEqual(costly.positiveToolIds, []);
});

test('a state-dependent failure is an actual observation, not silently treated as no information', () => {
  const input = { ...problem(), actions: [action('answer-blue', 0, 1), action('answer-other', 1, 0)],
    tools: [{ ...tool('informative-failure', 0), outcomes: [outcome('success', 'OBSERVATION', 1, 0), outcome('failed', 'FAILURE', 0, 1)] }] };
  const result = available(input); near(result.riskBeforeObservation, .4); near(result.tools[0]!.expectedRiskAfterObservation, 0);
  near(result.tools[0]!.expectedValueOfInformation, .4);
  assert.equal(result.tools[0]!.outcomes.find(o => o.kind === 'FAILURE')!.minimumRiskActionId, 'answer-other');
});

test('unknown coverage cannot become global risk; only the explicit R OTHER model is admitted', () => {
  const r = posterior(); unavailable({ ...problem(), reconstruction: { ...r, domain: { ...r.domain, other: null } } }, 'COVERAGE_UNKNOWN');
  for (const patch of [{ queryId: 'other-query' }, { claimId: 'other-claim' }, { querySha256: sha('other query') },
    { claimTextSha256: sha('other claim') }, { domain: { ...domain, revision: 2 } }]) {
    unavailable({ ...problem(), binding: { ...bound, ...patch } }, 'BINDING_MISMATCH');
  }
  unavailable({ ...problem(), reconstruction: null }, 'POSTERIOR_UNAVAILABLE');
});

test('every loss/cost/model/outcome component must be known, including explicit FAILURE mass', () => {
  const p = problem(), t = tool();
  const cases: [Partial<ClaimVerificationInput>, string][] = [
    [{ actions: null }, 'ACTIONS_UNAVAILABLE'], [{ tools: [] }, 'TOOLS_UNAVAILABLE'],
    [{ actions: [{ id: 'incomplete', losses: [{ candidateId: 'blue', loss: 0 }] }] }, 'LOSS_UNAVAILABLE'],
    [{ actions: [{ id: 'unknown', losses: [{ candidateId: 'blue', loss: null }, { candidateId: 'other', loss: 1 }] }] }, 'LOSS_UNAVAILABLE'],
    [{ tools: [{ ...t, cost: { value: null, unit: 'loss' } }] }, 'COST_UNAVAILABLE'],
    [{ tools: [{ ...t, cost: { value: .1, unit: 'milliseconds' } }] }, 'LOSS_UNIT_MISMATCH'],
    [{ tools: [{ ...t, modelApplicability: { status: 'UNKNOWN', domain } }] }, 'MODEL_APPLICABILITY_UNKNOWN'],
    [{ tools: [{ ...t, modelApplicability: { status: 'OUT_OF_DOMAIN', domain } }] }, 'MODEL_OUT_OF_DOMAIN'],
    [{ tools: [{ ...t, modelApplicability: { status: 'APPLICABLE', domain: { ...domain, revision: 2 } } }] }, 'MODEL_OUT_OF_DOMAIN'],
    [{ tools: [{ ...t, modelApplicability: { status: 'APPLICABLE', domain: null } }] }, 'MODEL_APPLICABILITY_UNKNOWN'],
    [{ tools: [{ ...t, outcomes: null }] }, 'OBSERVATION_UNAVAILABLE'],
    [{ tools: [{ ...t, outcomes: t.outcomes!.map(o => ({ ...o, kind: 'OBSERVATION' as const })) }] }, 'FAILURE_UNMODELED'],
    [{ tools: [{ ...t, outcomes: t.outcomes!.map(o => o.id === 'failed' ? { ...o, likelihood: null } : o) }] }, 'OBSERVATION_UNAVAILABLE'],
  ];
  for (const [patch, reason] of cases) unavailable({ ...p, ...patch }, reason);
  unavailable({ ...p, tools: [t, { ...t, id: 'unknown-alternative', modelApplicability: { status: 'UNKNOWN', domain } }] }, 'MODEL_APPLICABILITY_UNKNOWN');
});

test('finite sums are normalized only within tolerance; large losses remain finite and product underflow is explicit', () => {
  const t = tool(), noisy = t.outcomes!.map(o => o.id === 'failed' ? outcome('failed', 'FAILURE', .2 + 1e-13, .2 + 1e-13) : o);
  near(available({ ...problem(), tools: [{ ...t, outcomes: noisy }] }).tools[0]!.expectedValueOfInformation, .2);
  assert.throws(() => evaluateClaimVerification({ ...problem(), tools: [{ ...t,
    outcomes: t.outcomes!.map(o => o.id === 'failed' ? outcome('failed', 'FAILURE', .3, .3) : o) }] }), /INVALID_INPUT/);
  const large = available({ ...problem(), actions: [action('answer-blue', 0, Number.MAX_VALUE),
    action('answer-other', Number.MAX_VALUE, 0), action('abstain', Number.MAX_VALUE / 4, Number.MAX_VALUE / 4)], tools: [tool('large-cost', Number.MAX_VALUE)] });
  assert(Number.isFinite(large.riskBeforeObservation)); assert(Number.isFinite(large.tools[0]!.netValue)); assert.deepEqual(large.positiveToolIds, []);
  unavailable({ ...problem(), reconstruction: posterior(Number.MIN_VALUE), tools: [{ ...tool(),
    outcomes: [outcome('ordinary', 'OBSERVATION', .5, .5), outcome('failed', 'FAILURE', .5, .5)] }] }, 'NUMERICAL_UNDERFLOW');
});

test('an irrelevant enormous loss cannot erase representable risks or change the minimum action', () => {
  const result = available({ ...problem(), reconstruction: posterior(.5),
    actions: [action('a', 2e-100, 2e-100), action('b', 1e-100, 1e-100), action('z', Number.MAX_VALUE, Number.MAX_VALUE)] });
  assert.equal(result.minimumRiskActionId, 'b'); assert.equal(result.riskBeforeObservation, 1e-100);
  assert.deepEqual(result.actionRisks, [{ id: 'a', risk: 2e-100 }, { id: 'b', risk: 1e-100 }, { id: 'z', risk: Number.MAX_VALUE }]);
  assert.equal(result.tools[0]!.expectedValueOfInformation, 0); assert.deepEqual(result.positiveToolIds, []);
  for (const observed of result.tools[0]!.outcomes.filter(row => row.probability > 0)) {
    assert.equal(observed.minimumRiskActionId, 'b'); assert.equal(observed.minimumRisk, 1e-100);
  }
  const tiny = available({ ...problem(), actions: [action('answer-blue', 0, 1e-100), action('answer-other', 1e-100, 0),
    action('abstain', .25e-100, .25e-100), action('unrelated', Number.MAX_VALUE, Number.MAX_VALUE)], tools: [tool('tiny', .04e-100)] });
  assert(Math.abs(tiny.riskBeforeObservation / .25e-100 - 1) < 1e-12);
  assert(Math.abs(tiny.tools[0]!.expectedValueOfInformation / .2e-100 - 1) < 1e-12);
  assert(Math.abs(tiny.tools[0]!.netValue / .16e-100 - 1) < 1e-12); assert.deepEqual(tiny.positiveToolIds, ['tiny']);
  unavailable({ ...problem(), reconstruction: posterior(.5), actions: [action('too-small', Number.MIN_VALUE, Number.MIN_VALUE)] }, 'NUMERICAL_UNDERFLOW');
});

test('bounded action/tool/outcome/candidate counts, duplicate IDs and nonfinite inputs reject without mutation', () => {
  const p = problem();
  for (const patch of [
    { actions: Array.from({ length: 17 }, (_, i) => action('action-' + i, 0, 1)) },
    { tools: Array.from({ length: 5 }, (_, i) => tool('tool-' + i)) },
    { tools: [{ ...tool(), outcomes: Array.from({ length: 17 }, (_, i) => outcome('outcome-' + i, i === 0 ? 'FAILURE' : 'OBSERVATION', 1 / 17, 1 / 17)) }] },
    { actions: [action('same', 0, 1), action('same', 1, 0)] },
    { actions: [action('not-finite', Infinity, 0)] },
    { tools: [tool('negative-cost', -1)] },
    { actions: [{ id: 'unbound', losses: [{ candidateId: 'alien', loss: 0 }] }] },
  ]) assert.throws(() => evaluateClaimVerification({ ...p, ...patch }), /INVALID_INPUT/);
  const r = posterior(), rows = Array.from({ length: 33 }, (_, i) => ({ candidateId: i === 32 ? 'other' : 'candidate-' + i,
    probability: 1 / 33, logProbability: Math.log(1 / 33) }));
  unavailable({ ...p, reconstruction: { ...r, candidates: rows.map(row => ({ candidateId: row.candidateId, sourceRefs: [sourceA] })), posterior: rows } }, 'DOMAIN_TOO_LARGE');
  let invoked = 0;
  const getterCost = Object.defineProperty({}, 'value', { enumerable: true, get() { invoked++; return .04; } });
  Object.defineProperty(getterCost, 'unit', { enumerable: true, value: 'loss' });
  assert.throws(() => evaluateClaimVerification({ ...p, tools: [{ ...tool(), cost: getterCost as VerificationTool['cost'] }] }), /INVALID_INPUT/);
  assert.equal(invoked, 0);
  assert.throws(() => evaluateClaimVerification(new Proxy(p, { ownKeys() { invoked++; return []; } })), /INVALID_INPUT/);
  assert.equal(invoked, 0);
});

test('the complete 32 by 16 by 4 by 16 boundary is a valid finite problem', () => {
  const r = posterior(), ids = Array.from({ length: 32 }, (_, i) => i === 31 ? 'other' : 'candidate-' + i);
  const reconstruction: FiniteMemoryResult = { ...r,
    candidates: ids.map(candidateId => ({ candidateId, sourceRefs: [sourceA] })),
    posterior: ids.map(candidateId => ({ candidateId, probability: 1 / 32, logProbability: Math.log(1 / 32) })) };
  const actions = Array.from({ length: 16 }, (_, i) => ({ id: 'action-' + i,
    losses: ids.map(candidateId => ({ candidateId, loss: i === 0 ? .25 : 1 })) }));
  const tools = Array.from({ length: 4 }, (_, i): VerificationTool => ({ ...tool('tool-' + i),
    outcomes: Array.from({ length: 16 }, (_, j) => ({ id: 'outcome-' + j, kind: j === 0 ? 'FAILURE' : 'OBSERVATION',
      likelihood: ids.map(candidateId => ({ candidateId, probability: 1 / 16 })) })) }));
  const value = available({ ...problem(), reconstruction, actions, tools });
  assert.equal(value.actionRisks.length, 16); assert.equal(value.tools.length, 4); assert.equal(value.riskBeforeObservation, .25);
  assert(value.tools.every(t => t.outcomes.length === 16 && t.outcomes.every(o => o.posterior!.length === 32)));
  assert(value.tools.every(t => t.expectedValueOfInformation === 0)); assert.deepEqual(value.positiveToolIds, []);
});

test('the actual legacy claim assessor supplies witnesses, citations, conflicts and recheck refs without creating likelihoods', () => {
  const c = claim([evidence([8, 0, -8]), evidence([-8, 0, 8], true)]), input = { ...assessment(), claim: c,
    sourceKinds: [{ ref: sourceA, kind: 'trace' as const }, { ref: sourceB, kind: 'evidence' as const }, { ref: prior, kind: 'schema' as const }] };
  const result = assessClaimMetamemory(input); assert.equal(result.status, 'ASSESSED');
  if (result.status !== 'ASSESSED') throw new Error('expected actual claim assessment');
  assert.deepEqual(result.witness, assessClaims({ claims: [c], calibration })[0]);
  assert.equal(result.witness.reason, 'conflicting-evidence'); assert.deepEqual(result.witness.conflictRefs, [sourceB]);
  assert.deepEqual(new Set(result.witness.recheckRefs.map(ref => ref.id)), new Set([sourceA.id, sourceB.id]));
  assert.deepEqual(result.reconstruction, input.reconstruction); assert.equal(result.verification, 'NOT_VERIFIED');
  assert.equal(result.retainedDetailIds, null); assert.equal(result.missingDetailIds, null);
  assert.equal(result.sourceKinds.find(row => row.ref.id === sourceA.id)!.kind, 'trace');
  assert.equal(result.sourceKinds.find(row => row.ref.id === prior.id)!.kind, 'schema');
  assert.equal(result.sourceKinds.find(row => row.ref.id === domain.id)!.kind, 'unknown');
  assert.deepEqual(result.verificationValue, evaluateClaimVerification(problem()));
  const supported = assessClaimMetamemory(assessment()); assert.equal(supported.status, 'ASSESSED');
  if (supported.status !== 'ASSESSED') throw new Error('expected original NLI support');
  assert.equal(supported.witness.classification, 'support'); assert.deepEqual(supported.witness.citations, [evidence([8, 0, -8])].map(e =>
    ({ sourceRef: e.sourceRef, range: e.range, exactText: e.exactText })));
  assert.deepEqual(supported.reconstruction.posterior, result.reconstruction.posterior, 'NLI witnesses cannot rewrite R posterior');
  assert.equal(supported.verification, 'NOT_VERIFIED');
});

test('source refusal and binding mismatch precede claim text or NLI access; unknown never becomes verification', () => {
  const original = posterior(), { posterior: _p, logNormalizer: _n, ...meta } = original;
  const refused: FiniteMemoryResult = { ...meta, status: 'REFUSED', reason: 'REVOKED', posterior: null,
    sourceStates: original.sourceStates.map(s => s.ref.id === sourceA.id ? { ...s, access: 'unreadable', reason: 'revoked' } : s) };
  let invoked = 0;
  const unread = Object.defineProperty({}, 'text', { enumerable: true, get() { invoked++; throw new Error('must not read'); } }) as ClaimCandidate;
  for (const patch of [{ reconstruction: refused }, { binding: { ...bound, queryId: 'different-query' } }]) {
    const result = assessClaimMetamemory({ ...assessment(), ...patch, claim: unread });
    assert.equal(result.status, 'UNAVAILABLE'); assert.equal(result.verification, 'NOT_VERIFIED');
    assert.equal(Object.hasOwn(result, 'witness'), false); assert.equal(Object.hasOwn(result, 'reconstruction'), false);
  }
  assert.equal(invoked, 0);
  const result = assessClaimMetamemory({ ...assessment(), reconstruction: refused });
  assert.equal(result.sourceIssues[0]!.reason, 'revoked');
  assert.equal(result.status, 'UNAVAILABLE'); if (result.status !== 'UNAVAILABLE') throw new Error('expected refusal');
  assert.equal(result.reconstructionReason, 'REVOKED');
  unavailable({ ...problem(), reconstruction: refused }, 'POSTERIOR_UNAVAILABLE');
});

test('NLI evidence cannot expand current R sources, including a new revision of the same ID', () => {
  for (const ref of [{ id: 'outside-snapshot', revision: 1 }, { ...sourceA, revision: 2 }]) {
    const e = { ...evidence([8, 0, -8]), sourceRef: ref }, result = assessClaimMetamemory({ ...assessment(), claim: claim([e]) });
    assert.equal(result.status, 'UNAVAILABLE'); if (result.status !== 'UNAVAILABLE') throw new Error('expected refused evidence');
    assert.equal(result.reason, 'EVIDENCE_SOURCE_UNAVAILABLE'); assert.deepEqual(result.sourceIssues[0]!.ref, ref);
    assert.equal(result.sourceIssues[0]!.access, 'unknown'); assert.equal(Object.hasOwn(result, 'witness'), false);
  }
  for (const reason of ['expired', 'not-granted', 'revoked'] as const) {
    const original = posterior(), stale = { ...original, sourceStates: original.sourceStates.map(s => s.ref.id === sourceA.id
      ? { ...s, access: 'unreadable' as const, reason } : s) };
    const result = assessClaimMetamemory({ ...assessment(), reconstruction: stale });
    assert.equal(result.status, 'UNAVAILABLE'); assert.equal(result.sourceIssues[0]!.reason, reason);
    unavailable({ ...problem(), reconstruction: stale }, 'SOURCE_UNAVAILABLE');
  }
});

test('claim binding, exact UTF8 citation and model-key failures are enforced by the real claim algorithm', () => {
  const mismatch = assessClaimMetamemory({ ...assessment(), claim: { ...claim(), text: claimText + ' changed' } });
  assert.equal(mismatch.status, 'UNAVAILABLE'); if (mismatch.status !== 'UNAVAILABLE') throw new Error('expected mismatch');
  assert.equal(mismatch.reason, 'CLAIM_TEXT_MISMATCH');
  const e = evidence([8, 0, -8]);
  assert.throws(() => assessClaimMetamemory({ ...assessment(), claim: claim([{ ...e, range: { ...e.range, endExclusive: 1 } }]) }),
    { code: 'CLAIM_CITATION_MISMATCH' });
  assert.throws(() => assessClaimMetamemory({ ...assessment(), claim: claim([{ ...e, scoreBinding: { ...e.scoreBinding, nliModelKey: 'wrong-model' } }]) }),
    { code: 'CLAIM_MODEL_MISMATCH' });
});

test('duplicate witnesses do not add evidence; missing NLI and missing detail inventories remain explicit', () => {
  const e = evidence([8, 0, -8]), once = assessClaimMetamemory(assessment());
  const twice = assessClaimMetamemory({ ...assessment(), claim: claim([e, e]) }); assert.deepEqual(twice, once);
  const missing = assessClaimMetamemory({ ...assessment(), claim: claim([evidence(null)]) });
  assert.equal(missing.status, 'ASSESSED'); if (missing.status !== 'ASSESSED') throw new Error('expected missing NLI assessment');
  assert.equal(missing.witness.reason, 'missing-nli'); assert.equal(missing.witness.supportScore, null);
  assert.equal(missing.witness.contradictionScore, null); assert.equal(missing.witness.missingNli, 1);
  assert.deepEqual(missing.reconstruction.posterior, posterior().posterior); assert.equal(missing.verification, 'NOT_VERIFIED');
  const conditional = posterior(), noOther = assessClaimMetamemory({ ...assessment(), reconstruction: { ...conditional, domain: { ...conditional.domain, other: null } } });
  assert.equal(noOther.status, 'ASSESSED'); if (noOther.status !== 'ASSESSED') throw new Error('expected conditional reconstruction');
  assert.equal(noOther.verificationValue!.status, 'VOI_UNAVAILABLE'); assert.deepEqual(noOther.reconstruction.posterior, conditional.posterior);
});

test('explicit missing-observation priors are usable, while zero evidence and numerical underflow never fall back', () => {
  const original = posterior(), priorOnly = { ...original, status: 'PRIOR_ONLY' as const, observationState: 'MISSING' as const };
  const assessed = assessClaimMetamemory({ ...assessment(), reconstruction: priorOnly });
  assert.equal(assessed.status, 'ASSESSED'); if (assessed.status !== 'ASSESSED') throw new Error('expected declared prior-only model');
  assert.equal(assessed.reconstruction.status, 'PRIOR_ONLY'); assert.equal(assessed.reconstruction.verification, 'NOT_VERIFIED');
  near(available({ ...problem(), reconstruction: priorOnly }).tools[0]!.netValue, .16);
  const { posterior: _p, logNormalizer: _n, ...meta } = original;
  const failures: FiniteMemoryResult[] = [
    { ...meta, status: 'ZERO_EVIDENCE', reason: 'MODEL_INCOMPATIBLE', posterior: null },
    { ...meta, status: 'NUMERICAL_UNDERFLOW', posterior: null, logNormalizer: 0,
      logPosterior: [{ candidateId: 'blue', value: -1000 }, { candidateId: 'other', value: 0 }], underflowCandidateIds: ['blue'] },
  ];
  for (const reconstruction of failures) {
    const result = assessClaimMetamemory({ ...assessment(), reconstruction }); assert.equal(result.status, 'UNAVAILABLE');
    assert.equal(JSON.stringify(result).includes(claimText), false); assert.equal(Object.hasOwn(result, 'witness'), false);
    unavailable({ ...problem(), reconstruction }, 'POSTERIOR_UNAVAILABLE');
  }
});

test('real UTF8 citation binding survives the new consumer without reinterpreting byte ranges as characters', () => {
  const text = '合成灯是蓝色。', prefix = '前缀🙂', full = prefix + text + '后缀';
  const specific = { ...bound, claimTextSha256: sha(text) }, r = { ...posterior(), claimTextSha256: specific.claimTextSha256 };
  const e: ClaimEvidence = { ...evidence([8, 0, -8]), sourceText: full, exactText: text,
    range: { unit: 'UTF8_BYTES', startInclusive: Buffer.byteLength(prefix), endExclusive: Buffer.byteLength(prefix + text) },
    scoreBinding: { claimText: text, evidenceText: text, nliModelKey: calibration.modelKey } };
  const input = { binding: specific, reconstruction: r, claim: { id: specific.claimId, text, language: 'zh', evidence: [e] }, calibration };
  const result = assessClaimMetamemory(input); assert.equal(result.status, 'ASSESSED');
  if (result.status !== 'ASSESSED') throw new Error('expected bound UTF8 citation');
  assert.equal(result.witness.citations[0]!.exactText, text); assert.deepEqual(result.witness.citations[0]!.range, e.range);
  assert.throws(() => assessClaimMetamemory({ ...input, claim: { ...input.claim, evidence: [{ ...e,
    range: { ...e.range, startInclusive: prefix.length, endExclusive: (prefix + text).length } }] } }), { code: 'CLAIM_CITATION_MISMATCH' });
});

test('the real R posterior feeds the original claim assessor and EVI; actual R refusal/mismatch remains unavailable', () => {
  const origins = (ref: typeof domain) => ({ direct: [ref], closure: [ref] });
  const input: FiniteMemoryInput = { query: { id: bound.queryId, text: queryText }, claimId: bound.claimId, claimText,
    domain: { ref: domain, definition: 'Blue or every other colour.', candidates: [
      { candidateId: 'blue', role: 'VALUE', otherDefinition: null, origins: origins(sourceA) },
      { candidateId: 'other', role: 'OTHER', otherDefinition: 'Every value except blue.', origins: origins(sourceB) }] },
    prior: { model: prior, binding: bound, origins: origins(prior),
      logP: [{ candidateId: 'blue', value: Math.log(.5) }, { candidateId: 'other', value: Math.log(.5) }] },
    observation: { status: 'OBSERVED', id: 'synthetic-trace', origins: origins(sourceA) },
    observationModel: { model, binding: bound, observationId: 'synthetic-trace', kind: 'CONDITIONAL_OBSERVATION_ROW',
      conditionedOnPrior: prior, sharedSourceIds: [], origins: origins(model),
      logLikelihood: [{ candidateId: 'blue', value: Math.log(.6) }, { candidateId: 'other', value: Math.log(.4) }] },
    sourceSnapshot: { id: 'synthetic-finite-composition', states: posterior().sourceStates } };
  const reconstruction = reconstructFiniteMemory(input); assert.equal(reconstruction.status, 'POSTERIOR');
  const result = assessClaimMetamemory({ ...assessment(), reconstruction }); assert.equal(result.status, 'ASSESSED');
  if (result.status !== 'ASSESSED' || result.reconstruction.posterior === null || result.verificationValue?.status !== 'AVAILABLE')
    throw new Error('expected real R/NLI/EVI composition');
  assert.deepEqual(result.witness, assessClaims({ claims: [claim()], calibration })[0]);
  near(result.reconstruction.posterior.find(row => row.candidateId === 'blue')!.probability, .6);
  near(result.verificationValue.tools[0]!.netValue, .16); assert.equal(result.verification, 'NOT_VERIFIED');
  const revoked = reconstructFiniteMemory({ ...input, sourceSnapshot: { ...input.sourceSnapshot,
    states: input.sourceSnapshot.states.map(s => s.ref.id === sourceA.id ? { ...s, access: 'unreadable', reason: 'revoked' } : s) } });
  assert.equal(revoked.status, 'REFUSED');
  const refused = assessClaimMetamemory({ ...assessment(), reconstruction: revoked, claim: {} as ClaimCandidate });
  assert.equal(refused.status, 'UNAVAILABLE'); if (refused.status !== 'UNAVAILABLE') throw new Error('expected R source refusal');
  assert.equal(refused.reconstructionReason, 'REVOKED'); assert.equal(Object.hasOwn(refused, 'witness'), false);
  const mismatched = reconstructFiniteMemory({ ...input, prior: { ...input.prior, binding: { ...bound, querySha256: sha('different query') } } });
  const mismatch = assessClaimMetamemory({ ...assessment(), reconstruction: mismatched, claim: {} as ClaimCandidate });
  assert.equal(mismatch.status, 'UNAVAILABLE'); if (mismatch.status !== 'UNAVAILABLE') throw new Error('expected R binding refusal');
  assert.equal(mismatch.reconstructionReason, 'SCOPE_MISMATCH');
});

test('actual R to claim assessment preserves the shared UTF16 identifier lengths for multibyte IDs', () => {
  const d = { id: '域'.repeat(128), revision: 1 }, p = { id: '先'.repeat(128), revision: 1 };
  const m = { id: '模'.repeat(128), revision: 1 }, s = { id: '源'.repeat(43), revision: 1 };
  const queryId = '问'.repeat(256), claimId = '述'.repeat(256), blue = '蓝'.repeat(256), other = '余'.repeat(256);
  const binding = { ...bound, queryId, claimId, domain: d }, origins = (ref: typeof domain) => ({ direct: [ref], closure: [ref] });
  const input: FiniteMemoryInput = { query: { id: queryId, text: queryText }, claimId, claimText,
    domain: { ref: d, definition: 'Blue or every other colour.', candidates: [
      { candidateId: blue, role: 'VALUE', otherDefinition: null, origins: origins(s) },
      { candidateId: other, role: 'OTHER', otherDefinition: 'Every value except blue.', origins: origins(s) }] },
    prior: { model: p, binding, origins: origins(p), logP: [{ candidateId: blue, value: Math.log(.5) }, { candidateId: other, value: Math.log(.5) }] },
    observation: { status: 'OBSERVED', id: '观'.repeat(256), origins: origins(s) },
    observationModel: { model: m, binding, observationId: '观'.repeat(256), kind: 'CONDITIONAL_OBSERVATION_ROW', conditionedOnPrior: p,
      sharedSourceIds: [], origins: origins(m), logLikelihood: [{ candidateId: blue, value: Math.log(.6) }, { candidateId: other, value: Math.log(.4) }] },
    sourceSnapshot: { id: '照'.repeat(256), states: [d, p, m, s].map(ref => ({ ref, access: 'readable', reason: 'current' })) } };
  const reconstruction = reconstructFiniteMemory(input); assert.equal(reconstruction.status, 'POSTERIOR');
  const original = problem(), rename = (candidateId: string) => candidateId === 'blue' ? blue : other;
  const verificationProblem = { lossUnit: original.lossUnit,
    actions: original.actions!.map(a => ({ ...a, losses: a.losses!.map(row => ({ ...row, candidateId: rename(row.candidateId) })) })),
    tools: original.tools!.map(t => ({ ...t, modelApplicability: { ...t.modelApplicability, domain: d },
      outcomes: t.outcomes!.map(o => ({ ...o, likelihood: o.likelihood!.map(row => ({ ...row, candidateId: rename(row.candidateId) })) })) })) };
  const result = assessClaimMetamemory({ binding, reconstruction, claim: { ...claim(), id: claimId,
    evidence: [{ ...evidence([8, 0, -8]), sourceRef: s }] }, calibration, verificationProblem });
  assert.equal(result.status, 'ASSESSED'); if (result.status !== 'ASSESSED' || result.verificationValue?.status !== 'AVAILABLE')
    throw new Error('expected compatible real R/NLI/EVI identifier contracts');
  assert.equal(result.witness.id, claimId); assert.deepEqual(result.witness.citations[0]!.sourceRef, s);
  near(result.verificationValue.tools[0]!.netValue, .16); assert.equal(result.verification, 'NOT_VERIFIED');
  assert.throws(() => evaluateClaimVerification({ ...problem(), binding: { ...bound, queryId: '问'.repeat(257) } }), /INVALID_INPUT/);
  assert.throws(() => evaluateClaimVerification({ ...problem(), binding: { ...bound, domain: { ...d, id: '源'.repeat(129) } } }), /INVALID_INPUT/);
});

// Handwritten structured assertions and synthetic NLI inputs. No extraction, hidden corpus or model calls.
const relationStart = '2030-01-01T00:00:00Z', relationEnd = '2030-01-03T00:00:00.000Z';
const relationAt = Date.parse('2030-01-02T00:00:00Z');
type RelationFixture = Partial<Pick<GroundedFact, 'polarity' | 'modality' | 'unresolved' | 'relation'>> & {
  value?: string; surfaceValue?: string; kind?: 'number' | 'text' | 'boolean'; unit?: string | null;
  name?: string; key?: string | null; prefix?: string; observedAt?: number; validFrom?: number | null; validTo?: number | null;
  time?: GroundedFact['time'];
};
function relationFixture(id: string, options: RelationFixture = {}): FactExtractionRow {
  const name = options.name ?? 'Device', key = options.key === undefined ? 'Ab7' : options.key;
  const prefix = options.prefix ?? '', value = options.value ?? '1', shown = options.surfaceValue ?? value;
  const lead = prefix + name + (key === null ? '' : ' (serial ' + key + ')') + ' reports ';
  const originalText = lead + shown + ' from ' + relationStart + ' until ' + relationEnd + '.';
  const fact: GroundedFact = { id: 'fact', span: [prefix.length, originalText.length], subject: 'subject', relation: options.relation ?? 'setting',
    value: { kind: options.kind ?? 'number', value, unit: options.unit ?? null, mention: null, span: [lead.length, lead.length + shown.length] },
    polarity: options.polarity ?? 'positive', modality: options.modality ?? 'asserted', unresolved: options.unresolved ?? [],
    time: options.time ?? { kind: 'explicit', start: relationStart, end: relationEnd,
      span: [lead.length + shown.length + 6, originalText.length - 1] } };
  const identityStart = key === null ? 0 : prefix.length + name.length + 9;
  return { memory: { memoryId: id, revision: 1, rootEventRefs: [{ id, revision: 1 }], originalText, language: 'en',
    observedAt: options.observedAt ?? relationAt - 1, validFrom: options.validFrom ?? null, validTo: options.validTo ?? null, revoked: false },
    status: 'COMPLETE', reason: null, facts: [fact], mentions: [{ id: 'subject', span: [prefix.length, prefix.length + name.length],
      context: [0, originalText.length], kind: 'named', entityType: 'device', canonical: name,
      identity: key === null ? null : { namespace: 'serial', value: key, span: [identityStart, identityStart + key.length] }, unresolved: false }],
    claims: 'MODEL_CLAIMS_NOT_AUTHENTICATED' };
}
function relationEntityFixture(rows: readonly FactExtractionRow[]): EntityResolution {
  const points = new Map<string, EntityMentionPoint>();
  for (const row of rows) {
    const passages = memoryFactPassages([row]).filter(p => p.kind === 'mention');
    if (row.status !== 'COMPLETE') continue;
    row.mentions.forEach((m, i) => {
      const p = passages[i]!;
      points.set(p.id, { id: p.id, surface: row.memory.originalText.slice(...m.span), context: p.text,
        start: m.span[0] - m.context[0], end: m.span[1] - m.context[0], kind: m.kind, entityType: m.entityType,
        canonical: m.canonical, unresolved: m.unresolved, identity: m.identity === null ? null : { ...m.identity,
          span: [m.identity.span[0] - m.context[0], m.identity.span[1] - m.context[0]] },
        vector: { id: p.id, kind: 'mention', textSha256: p.textSha256, modelId: SYNTHETIC_FACT_EMBEDDING.modelId,
          modelRevision: SYNTHETIC_FACT_EMBEDDING.revision, provenance: 'SYNTHETIC_TEST_ONLY',
          embedding384: Array.from({ length: 384 }, (_, j) => j === 0 ? 1 : 0) } });
    });
  }
  // The existing anchored resolver requires no fitting steps for explicit identity anchors.
  const scorer = fitEntityPairScorer({ mode: 'SYNTHETIC_TEST_ONLY', fit: [], calibration: [], algorithm: 'anchored-diagonal-v1' });
  return resolveMemoryEntities({ mentions: [...points.values()], mode: 'SYNTHETIC_TEST_ONLY', scorer });
}
function relationInput(rows: readonly FactExtractionRow[], options: RelationFixture = {}, logits: NliLogits = [8, 0, -8],
  queryRow?: FactExtractionRow): ClaimMetamemoryInput {
  const query = queryRow ?? relationFixture('relation-query', options), qtext = query.memory.originalText;
  const p = assessment(), old = posterior(), claimTextSha256 = sha(qtext);
  const states = new Map(old.sourceStates.map(s => [JSON.stringify(s.ref), s]));
  for (const row of rows) for (const ref of [{ id: row.memory.memoryId, revision: row.memory.revision }, ...row.memory.rootEventRefs])
    states.set(JSON.stringify(ref), { ref, access: 'readable', reason: 'current' });
  return { ...p, binding: { ...bound, claimTextSha256 }, reconstruction: { ...old, claimTextSha256, sourceStates: [...states.values()] },
    claim: { id: bound.claimId, text: qtext, language: 'en', evidence: rows.map(row => ({
      sourceRef: { id: row.memory.memoryId, revision: row.memory.revision }, sourceText: row.memory.originalText, exactText: row.memory.originalText,
      range: { unit: 'UTF8_BYTES', startInclusive: 0, endExclusive: Buffer.byteLength(row.memory.originalText, 'utf8') },
      nliLogits: logits, claimEmbedding: null, evidenceEmbedding: null, missing: { nli: false, embedding: true },
      scoreBinding: { claimText: qtext, evidenceText: row.memory.originalText, nliModelKey: calibration.modelKey } })) },
    relationEvidence: { query: { row: query, factId: 'fact', at: relationAt }, asOf: relationAt, evidence: rows,
      entities: relationEntityFixture([query, ...rows]), cardinality: 'SINGLE_VALUE_AT_INSTANT', timeSemantics: 'UTC_HALF_OPEN_EXPLICIT_BOUNDS' } };
}
function relational(input: ClaimMetamemoryInput) {
  const result = assessClaimMetamemory(input); assert.equal(result.status, 'ASSESSED');
  if (result.status !== 'ASSESSED' || result.relationCheck === undefined || result.relationAdvice === undefined) throw new Error('expected actual opt-in consumer');
  return { result, check: result.relationCheck, advice: result.relationAdvice };
}
function withRelation(input: ClaimMetamemoryInput, patch: Partial<RelationEvidenceInput>): ClaimMetamemoryInput {
  return { ...input, relationEvidence: { ...input.relationEvidence!, ...patch } };
}

test('relation opt-in consumes existing rows/identity and preserves the entire legacy NLI/posterior/VOI result', () => {
  const input = relationInput([relationFixture('relation-A', { name: 'Alias' })]), before = structuredClone(input);
  const { result, check, advice } = relational(input);
  assert.equal(check.status, 'SUPPORTED'); assert.equal(check.facts[0]!.subject, 'SAME');
  assert.equal(check.semantics, 'STRUCTURED_MODEL_CLAIMS_ONLY'); assert.equal(check.verification, 'NOT_VERIFIED');
  assert.equal(advice.action, null); assert.deepEqual(advice.recheckRefs, []);
  const { relationEvidence: _input, ...legacyInput } = input;
  const { relationCheck: _check, relationAdvice: _advice, ...legacyResult } = result;
  assert.equal(JSON.stringify(legacyResult), JSON.stringify(assessClaimMetamemory(legacyInput)));
  assert.deepEqual(input, before); assert(Object.isFrozen(check.facts)); assert(Object.isFrozen(advice));
  assert.deepEqual(result.witness, assessClaims({ claims: [input.claim], calibration })[0]);
  assert.deepEqual(result.verificationValue, evaluateClaimVerification({ ...problem(), binding: input.binding, reconstruction: input.reconstruction }));
  assert.equal(Object.hasOwn(assessClaimMetamemory(assessment()), 'relationCheck'), false);
});

test('different clusters/LOCAL and missing or inconsistent identities remain unknown; exact opaque discriminators can exclude', () => {
  const plain = relationInput([relationFixture('relation-A')]);
  const original = plain.relationEvidence!.entities;
  for (const resolution of ['RESOLVED', 'LOCAL'] as const) {
    const entities = { ...original, assignments: original.assignments.map(a => ({ ...a, entityId: a.mentionId, resolution })) };
    assert.equal(relational(withRelation(plain, { entities })).check.status, 'UNKNOWN');
  }
  assert.equal(relational(withRelation(plain, { entities: { ...original, assignments: [] } })).check.status, 'UNKNOWN');
  assert.equal(relational(withRelation(plain, { entities: { ...original, status: 'INCOMPLETE', reason: 'EDGE_CAP' } })).check.status, 'UNKNOWN');
  for (const key of ['ab7', '\uFF21b7', 'different']) {
    const input = relationInput([relationFixture('relation-A', { key })]);
    const trace = relational(input).check.facts[0]!;
    assert.equal(trace.subject, 'DIFFERENT'); assert.equal(trace.applicability, 'EXCLUDED');
    const entities = { ...input.relationEvidence!.entities,
      assignments: input.relationEvidence!.entities.assignments.map(a => ({ ...a, entityId: 'inconsistent-shared-entity' })) };
    const inconsistent = relational(withRelation(input, { entities })).check;
    assert.equal(inconsistent.status, 'UNKNOWN'); assert.equal(inconsistent.facts[0]!.subject, 'UNKNOWN');
  }
  const local = relationInput([relationFixture('relation-A', { key: null })]);
  assert.equal(relational(local).check.status, 'UNKNOWN');
  const hiddenClash = relationInput([relationFixture('relation-A', { key: 'K1' }), relationFixture('relation-B', { key: 'K2', value: '2' })], { key: null });
  const entities = { ...hiddenClash.relationEvidence!.entities,
    assignments: hiddenClash.relationEvidence!.entities.assignments.map(a => ({ ...a, entityId: 'one-group', resolution: 'RESOLVED' as const })) };
  const unresolved = relational(withRelation(hiddenClash, { entities })).check;
  assert.equal(unresolved.status, 'UNKNOWN'); assert(unresolved.facts.every(f => f.subject === 'UNKNOWN'));
  assert(unresolved.facts.every(f => f.reasons.includes('IDENTITY_CONFLICT')));
  assert.deepEqual(unresolved.conflicts, []);
});

test('world intervals are half-open, round-trip UTC, and independent of recorded cutoff or memory metadata', () => {
  const row = relationFixture('relation-A'), input = relationInput([row], { time: { kind: 'unspecified', start: null, end: null, span: null } });
  const at = (time: number) => withRelation(input, { query: { ...input.relationEvidence!.query, at: time } });
  assert.equal(relational(at(Date.parse(relationStart))).check.status, 'SUPPORTED');
  const excluded = relational(at(Date.parse(relationEnd))).check;
  assert.equal(excluded.status, 'UNKNOWN'); assert(excluded.facts[0]!.reasons.includes('OUTSIDE_VALIDITY'));
  const late = relationInput([relationFixture('relation-A', { observedAt: relationAt + 1 })]);
  assert(relational(late).check.facts[0]!.reasons.includes('RECORDED_AFTER_AS_OF'));
  assert.equal(relational(withRelation(late, { asOf: relationAt + 1 })).check.status, 'SUPPORTED');
  const times: GroundedFact['time'][] = [
    { kind: 'unspecified', start: null, end: null, span: null },
    { kind: 'unresolved', start: null, end: null, span: null },
    ...[null, '2030-01-03', 'tomorrow', '2030-02-30T00:00:00Z', '2030-01-03T00:00:00+00:00', '2030-01-03T00:00:00.0Z', relationStart]
      .map(end => ({ kind: 'explicit' as const, start: relationStart, end, span: row.facts[0]!.time.span })),
  ];
  for (const time of times) {
    const r = relationFixture('relation-A', { time, validFrom: relationAt - 100, validTo: relationAt + 100 });
    assert.equal(relational(relationInput([r])).check.status, 'UNKNOWN');
  }
  const expiredMetadata = relationFixture('relation-A', { validFrom: 0, validTo: 1 });
  assert.equal(relational(relationInput([expiredMetadata])).check.status, 'SUPPORTED', 'current source snapshot owns availability; memory window is not fact validity');
});

test('polarity and explicit cardinality govern implications and conflicts, including two values unlike the query', () => {
  for (const [queryPolarity, factPolarity, value, expected] of [
    ['positive', 'positive', '1', 'SUPPORTED'], ['positive', 'negative', '1', 'REFUTED'],
    ['negative', 'negative', '1', 'SUPPORTED'], ['negative', 'positive', '1', 'REFUTED'],
    ['positive', 'positive', '2', 'REFUTED'], ['negative', 'positive', '2', 'SUPPORTED'],
    ['positive', 'negative', '2', 'UNKNOWN'], ['negative', 'negative', '2', 'UNKNOWN'],
  ] as const) {
    const input = relationInput([relationFixture('relation-A', { value, polarity: factPolarity })], { polarity: queryPolarity });
    assert.equal(relational(input).check.status, expected);
  }
  const two = relationInput([relationFixture('relation-A', { value: '2' }), relationFixture('relation-B', { value: '3', observedAt: relationAt })]);
  const conflict = relational(two);
  assert.equal(conflict.check.status, 'CONFLICT'); assert.equal(conflict.check.conflicts.length, 1);
  assert(conflict.check.facts.every(f => f.implication === 'REFUTE'));
  assert.equal(conflict.advice.action, 'lookup');
  assert.deepEqual(conflict.advice.recheckRefs.map(r => r.id), ['relation-A', 'relation-B']);
  assert.equal(relational(withRelation(two, { cardinality: 'UNSPECIFIED' })).check.status, 'UNKNOWN');
  const coexist = relationInput([relationFixture('relation-A'), relationFixture('relation-B', { value: '2' })]);
  assert.equal(relational(withRelation(coexist, { cardinality: 'UNSPECIFIED' })).check.status, 'SUPPORTED');
  const explicitNegation = relationInput([relationFixture('relation-A'), relationFixture('relation-B', { polarity: 'negative' })]);
  assert.equal(relational(withRelation(explicitNegation, { cardinality: 'UNSPECIFIED' })).check.status, 'CONFLICT');
  const textDifference = relationInput([relationFixture('relation-A', { kind: 'text', value: 'azure' })], { kind: 'text', value: 'blue' });
  assert.equal(relational(textDifference).check.status, 'UNKNOWN');
  assert.equal(relational(relationInput([relationFixture('relation-A', { kind: 'boolean', value: 'false' })],
    { kind: 'boolean', value: 'true' })).check.status, 'REFUTED');
});

test('canonical decimal equality is exact beyond IEEE precision; unsupported spellings are rejected only in structured values', () => {
  for (const value of ['9007199254740993', '-9007199254740993', '0.000000000000000000000000000001', '100000000000000000000000000000000']) {
    assert.equal(relational(relationInput([relationFixture('relation-A', { value })], { value })).check.status, 'SUPPORTED');
  }
  const pair = relationInput([relationFixture('relation-A', { value: '9007199254740993' })], { value: '9007199254740992' });
  assert.equal(relational(pair).check.status, 'REFUTED');
  assert.equal(relational(relationInput([relationFixture('relation-A', { value: '-1' })])).check.status, 'REFUTED');
  for (const [surfaceValue, value] of [['1.0', '1'], ['1e0', '1'], ['+1', '1'], ['-0', '0']] as const) {
    const normalized = relationInput([relationFixture('relation-A', { surfaceValue, value })], { value });
    assert.equal(relational(normalized).check.status, 'SUPPORTED');
    const row = normalized.relationEvidence!.evidence[0]!;
    const malformed = { ...row, facts: [{ ...row.facts[0]!, value: { ...row.facts[0]!.value, value: surfaceValue } }] };
    assert.throws(() => assessClaimMetamemory(withRelation(normalized, { evidence: [malformed] })), /FACT_CONCEPT_NUMBER/);
  }
  const units = relationInput([relationFixture('relation-A', { value: '1', unit: 'cm' })], { value: '1', unit: 'm' });
  assert.equal(relational(units).check.status, 'UNKNOWN');
  const preciseFraction = relationInput([relationFixture('relation-A', { value: '1.00000000000000000001' })], { value: '1' });
  assert.equal(relational(preciseFraction).check.status, 'REFUTED');
});

test('entity-valued relations reuse bound object mentions and retain unknown object identity', () => {
  const entityRow = (id: string, key: string | null): FactExtractionRow => {
    const base = relationFixture(id, { kind: 'text', value: key === null ? 'Target' : 'Target (id ' + key + ')' });
    const f = base.facts[0]!, start = f.value.span![0], size = base.memory.originalText.length;
    return { ...base, facts: [{ ...f, value: { kind: 'entity', value: null, unit: null, mention: 'object', span: f.value.span } }],
      mentions: [...base.mentions, { id: 'object', span: [start, start + 6], context: [0, size], kind: 'named',
        entityType: 'object', canonical: 'Target', unresolved: false,
        identity: key === null ? null : { namespace: 'object-id', value: key, span: [start + 11, start + 11 + key.length] } }] };
  };
  const query = entityRow('relation-query', 'O1');
  for (const [key, expected] of [['O1', 'SUPPORTED'], ['O2', 'REFUTED'], [null, 'UNKNOWN']] as const) {
    const input = relationInput([entityRow('relation-A', key)], {}, [8, 0, -8], query);
    assert.equal(relational(input).check.status, expected);
  }
});

test('nonasserted plans and unrelated facts are excluded; relevant unknowns are not concealed by support', () => {
  for (const modality of ['uncertain', 'hypothetical', 'desired'] as const) {
    const input = relationInput([relationFixture('relation-A'), relationFixture('relation-B', { value: '2', modality })]);
    const check = relational(input).check;
    assert.equal(check.status, 'SUPPORTED'); assert(check.facts[1]!.reasons.includes('NON_ASSERTED'));
  }
  const unrelated = relationInput([relationFixture('relation-A'), relationFixture('relation-B', { relation: 'other-slot', key: null })]);
  assert.equal(relational(unrelated).check.status, 'SUPPORTED');
  const ambiguous = [relationFixture('relation-B', { key: null }),
    relationFixture('relation-B', { time: { kind: 'unspecified', start: null, end: null, span: null } }),
    relationFixture('relation-B', { unresolved: ['value'] }),
    { ...relationFixture('relation-B'), status: 'INCOMPLETE' as const, reason: 'SYNTHETIC_INCOMPLETE', facts: [], mentions: [] }];
  for (const row of ambiguous) {
    const { check, advice } = relational(relationInput([relationFixture('relation-A'), row]));
    assert.equal(check.status, 'UNKNOWN'); assert.equal(advice.action, 'lookup');
    assert(advice.recheckRefs.some(ref => ref.id === 'relation-B'));
  }
  const input = relationInput([relationFixture('relation-A')]);
  const q = input.relationEvidence!.query.row;
  const unresolvedQuery = { ...q, facts: [{ ...q.facts[0]!, unresolved: ['subject'] }] };
  assert.equal(relational(withRelation(input, { query: { ...input.relationEvidence!.query, row: unresolvedQuery } })).check.status, 'UNKNOWN');
  const empty = relational(relationInput([]));
  assert.equal(empty.check.status, 'UNKNOWN'); assert.equal(empty.advice.action, 'retain-uncertain');
});

test('relation conflict advice is deterministic under duplicate/order changes and leaves original NLI and VOI unchanged', () => {
  const a = relationFixture('relation-A'), b = relationFixture('relation-B', { value: '2' });
  const first = relational(relationInput([a, b])), again = relational(relationInput([b, a, a]));
  assert.deepEqual(again.check, first.check); assert.deepEqual(again.advice, first.advice);
  const multi = { ...a, facts: [a.facts[0]!, { ...a.facts[0]!, id: 'second' }] };
  assert.deepEqual(relational(relationInput([multi, { ...multi, facts: [...multi.facts].reverse() }])).check,
    relational(relationInput([multi])).check);
  assert.equal(first.result.witness.classification, 'support'); assert.equal(first.result.witness.action, 'select');
  assert.equal(first.check.status, 'CONFLICT'); assert.equal(first.advice.action, 'lookup');
  assert.deepEqual(first.result.verificationValue, again.result.verificationValue);
  const refuted = relational(relationInput([relationFixture('relation-A', { value: '2' })]));
  assert.equal(refuted.check.status, 'REFUTED'); assert.equal(refuted.result.witness.classification, 'support');
  assert.equal(refuted.advice.action, 'lookup'); assert.deepEqual(refuted.advice.recheckRefs.map(ref => ref.id), ['relation-A']);
  const supported = relational(relationInput([a], {}, [-8, 0, 8]));
  assert.equal(supported.check.status, 'SUPPORTED'); assert.equal(supported.result.witness.classification, 'contradiction');
  assert.equal(supported.advice.action, 'lookup');
});

test('non-ASCII fact spans become actual UTF8 byte citations, and evidence outside the cited range stays unknown', () => {
  const row = relationFixture('relation-A', { prefix: '备注：\n', name: '设备' }), input = relationInput([row]);
  const citation = relational(input).check.facts[0]!.citation!;
  assert.equal(citation.range.startInclusive, Buffer.byteLength('备注：\n', 'utf8'));
  assert.notEqual(citation.range.startInclusive, row.facts[0]!.span[0]);
  assert.equal(Buffer.from(row.memory.originalText, 'utf8').subarray(citation.range.startInclusive, citation.range.endExclusive).toString('utf8'), citation.exactText);
  const e = input.claim.evidence[0]!, exactText = '备注：';
  const short = { ...e, exactText, range: { ...e.range, endExclusive: Buffer.byteLength(exactText, 'utf8') },
    scoreBinding: { ...e.scoreBinding, evidenceText: exactText } };
  const assessed = relational({ ...input, claim: { ...input.claim, evidence: [short] } });
  assert.equal(assessed.check.status, 'UNKNOWN'); assert.equal(assessed.check.facts[0]!.citation, null);
  assert(assessed.check.facts[0]!.reasons.includes('OUTSIDE_CITED_RANGE'));
});

test('stale/revoked relation sources and prior binding failures refuse before touching protected row content', () => {
  const input = relationInput([relationFixture('relation-A')]), row = input.relationEvidence!.evidence[0]!;
  let reads = 0;
  const unreadMemory = (patch: Partial<FactExtractionRow['memory']>) => Object.defineProperty({ ...row.memory, ...patch }, 'originalText',
    { enumerable: true, get() { reads++; throw new Error('protected original'); } }) as FactExtractionRow['memory'];
  for (const patch of [{ revision: 2 }, { revoked: true }]) {
    const raw = Object.defineProperty({ ...row, memory: unreadMemory(patch) }, 'facts',
      { enumerable: true, get() { reads++; throw new Error('protected facts'); } }) as FactExtractionRow;
    const result = assessClaimMetamemory(withRelation(input, { evidence: [raw] }));
    assert.equal(result.status, 'UNAVAILABLE'); assert.equal(reads, 0); assert.equal(Object.hasOwn(result, 'witness'), false);
    if (result.status === 'UNAVAILABLE') assert.equal(result.reason, 'EVIDENCE_SOURCE_UNAVAILABLE');
  }
  const revoked = { ...input.reconstruction, sourceStates: input.reconstruction.sourceStates.map(state => state.ref.id === 'relation-A'
    ? { ...state, access: 'unreadable' as const, reason: 'revoked' as const } : state) };
  const unreadRelation = Object.defineProperty({}, 'evidence', { enumerable: true, get() { reads++; throw new Error('protected relation'); } }) as RelationEvidenceInput;
  for (const patch of [{ reconstruction: revoked }, { binding: { ...input.binding, queryId: 'other-query' } },
    { claim: { ...input.claim, text: input.claim.text + ' changed' } }]) {
    assert.equal(assessClaimMetamemory({ ...input, ...patch, relationEvidence: unreadRelation }).status, 'UNAVAILABLE');
    assert.equal(reads, 0);
  }
  const root = { id: 'absent-root', revision: 1 };
  const missingRoot = { ...row, memory: unreadMemory({ rootEventRefs: [root] }) };
  assert.equal(assessClaimMetamemory(withRelation(input, { evidence: [missingRoot] })).status, 'UNAVAILABLE');
  assert.equal(reads, 0);
});

test('query/source text, revision-bound mentions and existing row limits remain bound through the real API', () => {
  const input = relationInput([relationFixture('relation-A')]), r = input.relationEvidence!, q = r.query.row;
  assert.throws(() => assessClaimMetamemory(withRelation(input, { query: { ...r.query, factId: 'absent' } })), /INVALID_INPUT/);
  assert.throws(() => assessClaimMetamemory(withRelation(input, { query: { ...r.query,
    row: { ...q, memory: { ...q.memory, originalText: q.memory.originalText + ' changed' } } } })), /INVALID_INPUT/);
  const row = r.evidence[0]!;
  assert.throws(() => assessClaimMetamemory(withRelation(input, { evidence: [{ ...row,
    memory: { ...row.memory, originalText: row.memory.originalText + ' changed' } }] })), /INVALID_INPUT/);
  assert.throws(() => assessClaimMetamemory(withRelation(input, { evidence: Array.from({ length: 129 }, () => row) })), /INVALID_INPUT/);
  assert.throws(() => assessClaimMetamemory(withRelation(input, { evidence: [{ ...row,
    facts: Array.from({ length: 5 }, (_, i) => ({ ...row.facts[0]!, id: 'fact' + i })) }] })), /FACT_CONCEPT_SCHEMA_CAP/);
  const other = relationInput([relationFixture('relation-A', { prefix: 'New revision text: ' })]);
  assert.equal(relational(withRelation(other, { entities: r.entities })).check.status, 'UNKNOWN');
});

test('relation P1: opaque identity needs exact original-span grounding', () => {
  const claimedKey = (row: FactExtractionRow): FactExtractionRow => ({ ...row,
    mentions: row.mentions.map(m => ({ ...m, identity: { ...m.identity!, value: 'Ab7' } })) });
  for (const rawKey of ['ab7', '\uFF21b7', 'XAb7']) {
    const forgedEvidence = claimedKey(relationFixture('relation-A', { key: rawKey }));
    const { check, advice } = relational(relationInput([forgedEvidence]));
    assert.equal(check.status, 'UNKNOWN', 'a normalized or partial identifier is not an exact identity witness');
    assert.equal(check.facts[0]!.subject, 'UNKNOWN');
    assert.equal(advice.action, 'lookup');
    assert(advice.recheckRefs.some(ref => ref.id === 'relation-A'));
    const forgedQuery = claimedKey(relationFixture('relation-query', { key: rawKey }));
    assert.equal(relational(relationInput([relationFixture('relation-A')], {}, [8, 0, -8], forgedQuery)).check.status, 'UNKNOWN');
  }
});

test('relation P1: a misgrounded member cannot lend its resolved group to keyless subjects', () => {
  const good = relationFixture('relation-A', { key: null });
  const raw = relationFixture('relation-B', { key: 'ab7', relation: 'other-slot' });
  const bad = { ...raw, mentions: raw.mentions.map(m => ({ ...m, identity: { ...m.identity!, value: 'Ab7' } })) };
  const input = relationInput([good, bad], { key: null });
  const entities = { ...input.relationEvidence!.entities, assignments: input.relationEvidence!.entities.assignments
    .map(a => ({ ...a, entityId: 'shared-with-misgrounded-member', resolution: 'RESOLVED' as const })) };
  const result = relational(withRelation(input, { entities }));
  assert.equal(result.check.status, 'UNKNOWN');
  assert.equal(result.check.facts.find(f => f.fact.sourceRef.id === 'relation-A')!.subject, 'UNKNOWN');
  assert.equal(result.advice.action, 'lookup');
});

test('relation P1: entity-valued objects also need exact identity grounding', () => {
  const objectRow = (id: string, rawKey: string): FactExtractionRow => {
    const row = relationFixture(id, { kind: 'text', value: 'Target (id ' + rawKey + ')' });
    const fact = row.facts[0]!, start = fact.value.span![0];
    return { ...row, facts: [{ ...fact, value: { kind: 'entity', value: null, unit: null, mention: 'object', span: fact.value.span } }],
      mentions: [...row.mentions, { id: 'object', span: [start, start + 6], context: [0, row.memory.originalText.length], kind: 'named',
        entityType: 'object', canonical: 'Target', unresolved: false,
        identity: { namespace: 'object-id', value: 'O1', span: [start + 11, start + 11 + rawKey.length] } }] };
  };
  const result = relational(relationInput([objectRow('relation-A', 'o1')], {}, [8, 0, -8], objectRow('relation-query', 'O1')));
  assert.equal(result.check.status, 'UNKNOWN');
  assert.equal(result.check.facts[0]!.subject, 'SAME');
  assert.equal(result.check.facts[0]!.implication, 'UNKNOWN');
  assert.equal(result.advice.action, 'lookup');
});
