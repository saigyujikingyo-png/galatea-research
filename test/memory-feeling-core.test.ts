import assert from 'node:assert/strict';
import test from 'node:test';
import { assessMemoryFeeling } from '../src/memory-feeling-core.ts';
import type { MemoryFeelingInput, MemoryFeelingLookup, MemoryFeelingRelevance, MemoryFeelingSource } from '../src/memory-feeling-core.ts';
import { assessMemoryConfidence } from '../src/memory-confidence-core.ts';
import { DECISION_OPTIONS } from '../src/cognitive-decision-codec.ts';
import type { DecisionVector } from '../src/cognitive-decision-codec.ts';
import { selectDecision } from '../src/cognitive-decision-policy.ts';
import type { DecisionMask } from '../src/cognitive-decision-policy.ts';

// New synthetic mechanism cases. These declarations are not native permission,
// factual labels, calibration evidence, model calls or a memory-quality benchmark.
const queryId = 'synthetic-current-query';
const first = { id: 'synthetic-note-a', revision: 1 };
const second = { id: 'synthetic-note-b', revision: 1 };
const readable = (ref = first): MemoryFeelingSource => ({ ref, access: 'readable', reason: 'current' });
const lookup = (reason: MemoryFeelingLookup['reason'] = 'accepted'): MemoryFeelingLookup => ({
  queryId, status: reason === null ? 'not-attempted' : 'completed', reason, matchedRefs: reason === 'accepted' ? [first] : [],
});
function relevance(p: number | null): MemoryFeelingRelevance {
  return { queryId, assessment: { semantics: 'ESTIMATED_TOP_RELEVANCE_NOT_FACTUAL_TRUTH', pTopRelevant: p,
    entropyBits: p === null ? null : p === 0 || p === 1 ? 0 : -p * Math.log2(p) - (1 - p) * Math.log2(1 - p),
    terminalAction: 'unknown', expectedSupportLoss: 0.25, knownSignals: 3, unknownSignals: ['coverage', 'sourceFreshness'] } };
}
function input(overrides: Partial<MemoryFeelingInput> = {}): MemoryFeelingInput {
  return { queryId, mode: 'heuristic', demand: 1, lookup: lookup(), notes: [readable()], conflict: false,
    relevance: relevance(0.8), consult: { queryId, status: 'ELIGIBLE', netValue: 0.3, lossScale: 1,
      estimatedIncremental: { calls: 0, tokens: 0, latencyMs: 5 } }, ...overrides };
}
const near = (actual: number, expected: number) => assert(Math.abs(actual - expected) < 1e-12, `${actual} != ${expected}`);
const invalid = (value: unknown) => assert.throws(() => assessMemoryFeeling(value as MemoryFeelingInput), /MEMORY_FEELING_INVALID_INPUT/);

test('readable pool and matched notes differ; neither claims truth or already-read content', () => {
  const pool = assessMemoryFeeling(input({ lookup: lookup(null) }));
  assert.equal(pool.state, 'unknown'); assert.equal(pool.hintScope, 'readable-pool-only');
  assert.deepEqual(pool.readableHints, [first]); assert.equal(pool.components.unresolved, null);
  const matched = assessMemoryFeeling(input({ relevance: relevance(0.01) }));
  assert.equal(matched.state, 'have_notes'); assert.equal(matched.hintScope, 'query-matched');
  assert.equal(matched.semantics, 'MEMORY_ACCESS_AND_RELEVANCE_NOT_TRUTH');
  assert.equal(matched.numericalSemantics, 'FIXED_HEURISTIC_NOT_MEASURED_FEELING');
  near(matched.strain, 0.495); assert.equal('truth' in matched, false); assert.equal('read' in matched, false);
});

test('only an explicit reported impression is retained; unknown and absent are not fabricated memories', () => {
  const missing = input({ lookup: lookup(null), notes: [], relevance: null, consult: null });
  const unknown = assessMemoryFeeling(missing);
  assert.equal(unknown.impression, 'unknown'); assert.equal(unknown.state, 'unknown');
  const impression = assessMemoryFeeling({ ...missing, impression: 'reported' });
  assert.equal(impression.state, 'impression_only'); assert.deepEqual(impression.readableHints, []);
  assert.equal(assessMemoryFeeling({ ...missing, impression: 'absent' }).state, 'unknown');
  assert.equal(assessMemoryFeeling(input({ impression: 'reported' })).state, 'have_notes');
});

test('completed zero match is scoped not-found; policy refusal and unknown execution are not absence', () => {
  for (const reason of ['empty-index', 'no-lexical-match'] as const) {
    const result = assessMemoryFeeling(input({ lookup: lookup(reason), notes: [], relevance: relevance(1) }));
    assert.equal(result.state, 'not_found'); assert.equal(result.lookupReason, reason);
    assert.equal(result.components.unresolved, 1); assert.equal(result.consultValue, null);
  }
  for (const reason of ['policy-not-qualified', 'below-threshold'] as const) {
    const result = assessMemoryFeeling(input({ lookup: lookup(reason) }));
    assert.equal(result.state, 'unknown'); assert.equal(result.lookupReason, reason);
    assert.equal(result.components.unresolved, 1); assert.equal(result.hintScope, 'readable-pool-only');
  }
  const pending = assessMemoryFeeling(input({ lookup: { ...lookup(null), status: 'unknown' } }));
  assert.equal(pending.state, 'unknown'); assert.equal(pending.components.unresolved, null);
  assert.equal(pending.consultValue, null); assert.equal(pending.consultReason, 'lookup-unresolved');
});

test('revocation and expiry stay explicit; currentness failure with unknown cause does not invent revocation', () => {
  for (const reason of ['expired', 'revoked', 'not-granted', 'source-unavailable', 'unknown'] as const) {
    const result = assessMemoryFeeling(input({ notes: [{ ref: first, access: 'unreadable', reason }], impression: 'reported' }));
    assert.equal(result.state, 'unavailable'); assert.equal(result.impression, 'reported');
    assert.equal(result.components.unresolved, 1); assert.equal(result.components.inaccessible, 1);
    near(result.strain, 0.75); assert.deepEqual(result.readableHints, []);
    assert.equal(result.sourceIssues[0]!.reason, reason); assert.equal(result.consultValue, null);
  }
  const uncertain = assessMemoryFeeling(input({ notes: [{ ref: first, access: 'unknown', reason: 'clock-unavailable' }] }));
  assert.equal(uncertain.state, 'unknown'); assert.equal(uncertain.components.inaccessible, null);
  assert.deepEqual(uncertain.sourceIssues.map(issue => issue.reason), ['clock-unavailable']);
  const unavailable = assessMemoryFeeling(input({ lookup: { ...lookup(null), status: 'unavailable' } }));
  assert.equal(unavailable.state, 'unavailable'); assert.equal(unavailable.lookupReason, null);
  assert.equal(unavailable.consultReason, 'lookup-unresolved');
});

test('query binding is independent for lookup, confidence and consultation value', () => {
  const oldLookup = assessMemoryFeeling(input({ lookup: { ...lookup(), queryId: 'old' } }));
  assert.equal(oldLookup.state, 'unknown'); assert.equal(oldLookup.hintScope, 'readable-pool-only');
  assert.equal(oldLookup.components.unresolved, null); assert.equal(oldLookup.consultValue, null);
  assert.deepEqual(oldLookup.queryMismatches, ['lookup']); assert.equal(oldLookup.lookupReason, null);
  const oldConfidence = assessMemoryFeeling(input({ relevance: { ...relevance(1), queryId: 'old' } }));
  assert.equal(oldConfidence.state, 'have_notes'); assert.equal(oldConfidence.components.unresolved, null);
  assert.deepEqual(oldConfidence.queryMismatches, ['relevance']);
  const oldConsult = assessMemoryFeeling(input({ consult: { ...input().consult!, queryId: 'old' } }));
  assert.equal(oldConsult.state, 'have_notes'); assert.equal(oldConsult.consultValue, null);
  assert.deepEqual(oldConsult.queryMismatches, ['consult']);
});

test('matching requires the exact revision, and one readable match does not erase another blocked source', () => {
  const wrongRevision = assessMemoryFeeling(input({ notes: [readable({ ...first, revision: 2 })] }));
  assert.equal(wrongRevision.state, 'unknown'); assert.equal(wrongRevision.hintScope, 'readable-pool-only');
  assert.equal(wrongRevision.components.unresolved, null); assert.deepEqual(wrongRevision.sourceIssues[0]!.ref, first);
  const partial = assessMemoryFeeling(input({ lookup: { ...lookup(), matchedRefs: [first, second] },
    notes: [readable(), { ref: second, access: 'unreadable', reason: 'revoked' }] }));
  assert.equal(partial.state, 'have_notes'); assert.deepEqual(partial.readableHints, [first]);
  assert.equal(partial.components.inaccessible, 1); near(partial.strain, 0.35);
  assert.equal(partial.sourceIssues[0]!.reason, 'revoked');
});

test('the frozen formula and unknown interval use fixed weights without pretending missing measurements are zero', () => {
  const exact = assessMemoryFeeling(input({ demand: 0.8, conflict: true }));
  near(exact.strain, 0.28); near(exact.strainBounds[0], 0.28); near(exact.strainBounds[1], 0.28);
  assert.deepEqual(exact.unknownSignals, []);
  const unknownRelevance = assessMemoryFeeling(input({ demand: 0.8, conflict: true, relevance: null }));
  near(unknownRelevance.strainBounds[0], 0.2); near(unknownRelevance.strainBounds[1], 0.6);
  near(unknownRelevance.strain, 0.4); assert.deepEqual(unknownRelevance.unknownSignals, ['unresolved']);
  const allUnknown = assessMemoryFeeling(input({ lookup: lookup(null), notes: [], conflict: null, relevance: null, consult: null }));
  assert.deepEqual(allUnknown.strainBounds, [0, 1]); assert.equal(allUnknown.strain, 0.5);
  assert.deepEqual(allUnknown.unknownSignals, ['unresolved', 'conflict', 'inaccessible']);
  const noDemand = assessMemoryFeeling(input({ demand: 0, lookup: lookup(null), notes: [], conflict: null }));
  assert.deepEqual(noDemand.strainBounds, [0, 0]); assert.equal(noDemand.strain, 0);
  assert.equal(noDemand.unknownSignals.length, 3);
});

test('an actual original confidence assessment is consumed as relevance, without running fit or granting access', () => {
  const assessment = assessMemoryConfidence({ schema: 'memory-confidence-query-v1', scope: 'native-4',
    centers: [0.5, 0.5, 0.5, 0.5, 0.5], coefficients: [Math.log(3), ...Array<number>(11).fill(0)],
    trainingFamilies: [], labeledRows: 0, unknownLabels: 0 },
  { scope: 'native-4', supportScore: 0.7, margin: null, disagreement: null, coverage: null, sourceFreshness: null,
    hasEligibleHit: true }, { unsupported: 1, abstain: 0.25 });
  const result = assessMemoryFeeling(input({ relevance: { queryId, assessment } }));
  near(result.components.unresolved!, 0.25); near(result.strain, 0.125);
  const inaccessible = assessMemoryFeeling(input({ relevance: { queryId, assessment },
    notes: [{ ref: first, access: 'unreadable', reason: 'unknown' }] }));
  assert.equal(inaccessible.state, 'unavailable'); assert.equal(inaccessible.components.unresolved, 1);
});

test('strain is monotone in demand, unresolved relevance, explicit conflict and lost readability', () => {
  let previous = -1;
  for (const p of [1, 0.75, 0.25, 0]) {
    const normal = assessMemoryFeeling(input({ relevance: relevance(p) }));
    assert(normal.strain >= previous); previous = normal.strain;
    const conflict = assessMemoryFeeling(input({ relevance: relevance(p), conflict: true }));
    assert(conflict.strain >= normal.strain);
    const unavailable = assessMemoryFeeling(input({ relevance: relevance(p), notes: [{ ref: first, access: 'unreadable', reason: 'expired' }] }));
    assert(unavailable.strain >= normal.strain);
    assert(assessMemoryFeeling(input({ relevance: relevance(p), demand: 0.4 })).strain <= normal.strain);
  }
});

test('consultation uses identified net value, all known costs and a readable path; finite ratios stay bounded', () => {
  for (const netValue of [-2, -0.5, 0, 0.5, 2]) {
    const result = assessMemoryFeeling(input({ consult: { ...input().consult!, netValue } }));
    assert.equal(result.consultValue, Math.max(-1, Math.min(1, netValue)));
  }
  for (const cost of ['calls', 'tokens', 'latencyMs'] as const) {
    const original = input().consult!;
    const result = assessMemoryFeeling(input({ consult: { ...original, estimatedIncremental: { ...original.estimatedIncremental, [cost]: null } } }));
    assert.equal(result.consultValue, null); assert.equal(result.consultReason, 'cost-unknown');
  }
  for (const status of ['NOT_IDENTIFIED', 'COST_UNKNOWN', 'BUDGET_UNKNOWN', 'CAP_EXCEEDED'] as const)
    assert.equal(assessMemoryFeeling(input({ consult: { ...input().consult!, status } })).consultValue, null);
  assert.equal(assessMemoryFeeling(input({ consult: { ...input().consult!, netValue: null } })).consultValue, null);
  assert.equal(assessMemoryFeeling(input({ consult: null })).consultValue, null);
  assert.equal(assessMemoryFeeling(input({ notes: [] })).consultValue, null);
  const huge = assessMemoryFeeling(input({ consult: { ...input().consult!, netValue: Number.MAX_VALUE, lossScale: Number.MIN_VALUE } }));
  assert.equal(huge.consultValue, 1);
});

test('categorical ablation preserves categories and missingness while removing every numerical suggestion', () => {
  const result = assessMemoryFeeling(input({ mode: 'categorical', conflict: null }));
  assert.equal(result.state, 'have_notes'); assert.equal(result.strain, 0);
  assert.deepEqual(result.strainBounds, [0, 0]); assert.equal(result.consultValue, 0);
  assert.equal(result.numericalSemantics, 'CATEGORICAL_BASELINE');
  assert.deepEqual(result.unknownSignals, ['conflict']);
  const missing = assessMemoryFeeling(input({ mode: 'categorical', consult: null }));
  assert.equal(missing.consultValue, null); assert.equal(missing.consultReason, 'no-estimate');
});

test('duplicate exact sources do not amplify state or advice; contradictory duplicate declarations are rejected', () => {
  const single = input(), repeated = input({ lookup: { ...lookup(), matchedRefs: [first, first, first] },
    notes: [readable(), readable(), readable()] });
  assert.deepEqual(assessMemoryFeeling(repeated), assessMemoryFeeling(single));
  invalid(input({ notes: [readable(), { ref: first, access: 'unreadable', reason: 'revoked' }] }));
  const source = { id: 'copy-source', revision: 1 }, mutable = input({ lookup: { ...lookup(), matchedRefs: [source] }, notes: [readable(source)] });
  const result = assessMemoryFeeling(mutable); source.id = 'changed-after-assessment';
  assert.equal(result.readableHints[0]!.id, 'copy-source');
  assert(Object.isFrozen(result) && Object.isFrozen(result.readableHints) && Object.isFrozen(result.readableHints[0]));
  assert(Object.isFrozen(result.strainBounds) && Object.isFrozen(result.components) && Object.isFrozen(result.sourceIssues));
});

test('malformed declarations, raw similarity extras and getter/proxy inputs are rejected before executing user code', () => {
  for (const demand of [NaN, Infinity, -0.1, 1.1]) invalid(input({ demand }));
  invalid({ ...input(), cosine: 0.999 });
  invalid(input({ notes: Array.from({ length: 5 }, () => readable()) }));
  invalid(input({ notes: [{ ref: first, access: 'readable', reason: 'revoked' }] }));
  invalid(input({ lookup: { ...lookup(), reason: 'below-threshold' } }));
  invalid(input({ lookup: { ...lookup(), matchedRefs: [] } }));
  invalid(input({ consult: { ...input().consult!, lossScale: 0 } }));
  let touched = 0;
  const accessor = { ...input() };
  Object.defineProperty(accessor, 'conflict', { enumerable: true, get() { touched++; return false; } });
  invalid(accessor);
  const nested = { ...input().consult!.estimatedIncremental };
  Object.defineProperty(nested, 'tokens', { enumerable: true, get() { touched++; return 0; } });
  invalid(input({ consult: { ...input().consult!, estimatedIncremental: nested } }));
  const proxy = new Proxy(input(), { getOwnPropertyDescriptor() { touched++; throw new Error('must not run'); } });
  invalid(proxy); assert.equal(touched, 0);
});

test('a maximum consult suggestion cannot enable a forbidden RECALL in the original seven-choice selector', () => {
  const assessment = assessMemoryFeeling(input({ consult: { ...input().consult!, netValue: 2 } }));
  const vector = Object.fromEntries(DECISION_OPTIONS.map(option => [option, 0])) as Record<keyof DecisionVector, number>;
  const mask = Object.fromEntries(DECISION_OPTIONS.map(option => [option, option === 'REST'])) as DecisionMask;
  const selected = selectDecision({ decision: { version: 4, z: { ...vector, RECALL: 4 }, payloads: { RECALL: { query: 'synthetic query' } } },
    mask, opportunityUtilities: { ...vector, RECALL: assessment.consultValue! }, seed: 31, initiative: false,
    modulation: { explorationTemperature: 0.5, proactiveThreshold: 0.5, restBias: 0.5, verbosity: 0.5, riskAversion: 0.5 } });
  assert.equal(selected.probabilities.RECALL, 0); assert.equal(selected.effectiveMask.RECALL, false);
  assert.equal(selected.selected?.option, 'REST');
  assert.equal('choice' in assessment, false); assert.equal('permission' in assessment, false);
});
