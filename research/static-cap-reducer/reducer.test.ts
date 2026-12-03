import assert from 'node:assert/strict';
import test from 'node:test';
import { hash } from '../../src/wf1-json.ts';
import { createSyntheticCapPlan } from '../synthetic-cap-feasibility/plan.ts';
import type { CapDatasetBinding, CapLanguageId, CapReviewMode, SyntheticCapAnnotation,
  SyntheticCapPlan, SyntheticCapResultRow } from '../synthetic-cap-feasibility/contracts.ts';
import { reduceSyntheticCapResults } from './reducer.ts';

type Row = SyntheticCapResultRow;
type Diagnostic = NonNullable<Row['diagnostic']>;
type Opportunity = SyntheticCapPlan['planned'][number];
function fixture() {
  const binding: CapDatasetBinding = { datasetSha256: hash('new in-memory reducer fixture manifest v1'),
    prompts: Array.from({ length: 6 }, (_, family) => (['zh', 'en', 'ja'] as const).map(languageId => ({
      promptId: `fixture-${family}-${languageId}`, languageId, split: 'dev' as const,
      templateFamilyId: `fixture-family-${family}`, promptSha256: hash(`new synthetic prompt ${family} ${languageId}`),
    }))).flat() };
  return { binding, plan: createSyntheticCapPlan(binding) };
}
type Fixture = ReturnType<typeof fixture>;
function diagnostic(overrides: Partial<Diagnostic> = {}): Diagnostic {
  return { format: 'RAW_TEXT_HTTP_STRUCTURE_V1', outcome: 'ACCEPTED', stage: 'CLEANUP', failureStage: null,
    settled: true, abortObserved: false, fetchStarted: true, httpStatus: 200, bytesRead: 50,
    bytesSaturated: false, eofObserved: true, cancelState: 'NOT_REQUESTED', json: 'PARSED',
    envelopeKind: 'OBJECT', choicesKind: 'ARRAY', choiceCount: 1, choiceKind: 'OBJECT', messageKind: 'OBJECT',
    finishReason: 'STOP', contentKind: 'NONEMPTY_STRING', reasoningKind: 'ABSENT', reasoningContentKind: 'ABSENT',
    vendorObserved: 0, vendorPresent: 0, vendorNonNull: 0, usageKind: 'OBJECT', usageUnverified: true,
    promptTokens: null, completionTokens: null, totalTokens: null, ...overrides };
}
function row(opportunity: Opportunity, overrides: Partial<Row> = {}): Row {
  return { ...opportunity, captureKind: 'SYNTHETIC_FIXTURE', collectionStatus: 'RECORDED',
    nativeResult: { kind: 'UNKNOWN', cycleId: 'new-synthetic-cycle', code: 'RAW_FAILURE' },
    diagnostic: null, publicText: null, ...overrides };
}
function selected(opportunity: Opportunity, option: 'SPEAK' | 'ASK' | 'REST' | 'SILENT' | 'RECALL' = 'SPEAK',
  publicText: string | null = 'New synthetic output.'): Row {
  const cycleId = 'new-synthetic-cycle';
  if (option === 'SPEAK' || option === 'ASK') return row(opportunity, { nativeResult: { kind: 'SELECTED', cycleId, option,
    delivery: { kind: 'UNKNOWN', serverEpoch: 'fixture-server', roomEpoch: 'fixture-room', operationId: opportunity.opportunityId } },
  diagnostic: diagnostic(), publicText });
  return row(opportunity, { nativeResult: { kind: 'SELECTED', cycleId, option, delivery: null }, diagnostic: diagnostic() });
}
function annotation(result: Row, reviewMode: CapReviewMode = 'STYLE_BLIND', labels: SyntheticCapAnnotation['labels'] = { semanticQuestion: 'YES' },
  reviewerId = 'declared-reviewer-a'): SyntheticCapAnnotation {
  return { opportunityId: result.opportunityId, responseSha256: hash(result.publicText ?? ''), reviewerId, reviewMode, labels };
}
function reduce(f: Fixture, rows: unknown, annotations: unknown = []) { return reduceSyntheticCapResults(f.plan, f.binding, rows, annotations); }
function opportunity(f: Fixture, languageId: CapLanguageId, capId: Opportunity['capId'], family = 0) {
  return f.plan.planned.find(item => item.promptId === `fixture-${family}-${languageId}` && item.capId === capId)!;
}

test('1: authoritative plan pairing, duplicates, mismatches and data-only bounded inputs', () => {
  const f = fixture(), rows = f.plan.planned.map(item => selected(item));
  const full = reduce(f, rows);
  assert.equal(full.totals.planned, 54);
  assert.equal(full.pairing.allRecordsPresentCount, 18);
  const missing = reduce(f, rows.slice(1));
  assert.equal(missing.totals.observed, 53);
  assert.equal(missing.totals.buckets.MISSING_RESULT.count, 1);
  assert.equal(missing.pairing.allRecordsPresentCount, 17);
  assert.deepEqual(missing.pairing.promptLanguages.find(pair => pair.promptId === rows[0]!.promptId)!.missingCapIds, [rows[0]!.capId]);
  assert.throws(() => reduce(f, [rows[0], rows[0], ...rows.slice(2)]), /CAP_RESULT_DUPLICATE/);
  assert.throws(() => reduce(f, [{ ...rows[0], opportunityId: 'unplanned' }]), /CAP_RESULT_OPPORTUNITY/);
  assert.throws(() => reduce(f, [{ ...rows[0], languageId: 'en' }]), /CAP_RESULT_OPPORTUNITY/);
  assert.throws(() => reduceSyntheticCapResults({ ...f.plan, planned: f.plan.planned.slice(1) }, f.binding, [], []));
  assert.throws(() => reduceSyntheticCapResults(f.plan, { ...f.binding, datasetSha256: hash('different dataset') }, [], []));
  let invoked = 0;
  const accessor = Object.defineProperty({ ...rows[0] }, 'publicText', { enumerable: true, get() { invoked++; return 'bad'; } });
  const proxy = new Proxy(rows, { get() { invoked++; throw new Error('trap must not execute'); } });
  const arrayGetter: unknown[] = [];
  Object.defineProperty(arrayGetter, '0', { enumerable: true, get() { invoked++; return rows[0]; } });
  assert.throws(() => reduce(f, [accessor]));
  assert.throws(() => reduce(f, proxy));
  assert.throws(() => reduce(f, arrayGetter));
  assert.throws(() => reduce(f, new Array(1)));
  assert.throws(() => reduce(f, [{ ...rows[0], extra: true }]));
  assert.throws(() => reduce(f, [Object.assign(Object.create({}), rows[0])]));
  const extraArrayField = [rows[0]];
  Object.defineProperty(extraArrayField, Symbol('extra'), { value: true });
  assert.throws(() => reduce(f, extraArrayField));
  assert.throws(() => reduce(f, [new Proxy(rows[0]!, { ownKeys() { invoked++; throw new Error('trap'); } })]));
  assert.throws(() => reduce(f, [{ ...rows[0], toJSON() { invoked++; return {}; } }]));
  assert.throws(() => reduce(f, [{ ...rows[0], publicText: 'x'.repeat(4097) }]));
  assert.throws(() => reduce(f, [...rows, rows[0]]));
  assert.equal(invoked, 0);
});

test('2: missing, explicit non-dispatch and native NOT_STARTED stay distinct', () => {
  const f = fixture(), [a, b, c] = f.plan.planned;
  const empty = reduce(f, []);
  assert.equal(empty.captureKind, null);
  assert.equal(empty.totals.buckets.MISSING_RESULT.count, 54);
  assert.equal(empty.totals.choice.ASK.fraction, null);
  assert.equal(empty.totals.usage.promptTokens.sumKnown, null);
  const rows = [row(a!, { collectionStatus: 'NOT_DISPATCHED', nativeResult: null }),
    row(b!, { collectionStatus: 'NOT_DISPATCHED', nativeResult: { kind: 'NOT_STARTED', code: 'PAUSED' } }),
    row(c!, { nativeResult: null, diagnostic: diagnostic({ fetchStarted: false, bytesRead: 0, outcome: 'PENDING' }) })];
  const result = reduce(f, rows);
  assert.equal(result.totals.buckets.NOT_DISPATCHED.count, 1);
  assert.equal(result.totals.buckets.NATIVE_NOT_STARTED.count, 1);
  assert.equal(result.totals.buckets.UNKNOWN.count, 1);
  assert.equal(result.totals.buckets.MISSING_RESULT.count, 51);
  assert.equal(result.pairing.allRecordsPresentCount, 1);
  assert.equal(result.pairing.allSelectionsCompleteCount, 0);
  assert.throws(() => reduce(f, [{ ...rows[0], diagnostic: diagnostic() }]), /CAP_RESULT_DISPATCH_CONFLICT/);
  assert.throws(() => reduce(f, [row(a!, { collectionStatus: 'NOT_DISPATCHED' })]), /CAP_RESULT_DISPATCH_CONFLICT/);
});

test('3: refusal, transport failure, RECALL and unknown/not-sent delivery retain native meanings', () => {
  const f = fixture(), ops = f.plan.planned;
  const rows = [row(ops[0]!, { nativeResult: { kind: 'REFUSED', cycleId: 'fixture-cycle', option: 'ACT', code: 'NO_BOUND_ACTION' }, diagnostic: diagnostic() }),
    row(ops[1]!, { diagnostic: diagnostic({ outcome: 'REJECTED', failureStage: 'FETCH' }) }),
    row(ops[2]!, { diagnostic: diagnostic({ outcome: 'REJECTED', failureStage: 'READ' }) }),
    selected(ops[3]!, 'RECALL'), selected(ops[4]!, 'SPEAK'),
    row(ops[5]!, { nativeResult: { kind: 'SELECTED', cycleId: 'fixture-cycle', option: 'ASK', delivery: { kind: 'NOT_SENT', code: 'NOT_CONNECTED' } },
      diagnostic: diagnostic(), publicText: 'Which date?' }), selected(ops[6]!, 'SILENT')];
  const result = reduce(f, rows);
  assert.equal(result.totals.buckets.NATIVE_REFUSED.count, 1);
  assert.equal(result.totals.buckets.UNKNOWN.count, 2);
  assert.equal(result.totals.buckets.INVALID.count, 0);
  assert.equal(result.totals.buckets.COMPLETE_SELECTION.count, 4);
  assert.deepEqual(result.totals.choice.ASK, { count: 1, denominator: 4, fraction: 0.25 });
  for (const input of rows) assert.deepEqual(result.opportunities.find(entry => entry.opportunityId === input.opportunityId)!.row!.nativeResult, input.nativeResult);
  assert.throws(() => reduce(f, [rows[0], { ...rows[1], captureKind: 'NATIVE_CAPTURE_UNVERIFIED' }]), /CAP_RESULT_MIXED_CAPTURE/);
  const declaredCapture = reduce(f, [{ ...rows[0], captureKind: 'NATIVE_CAPTURE_UNVERIFIED' }]);
  assert.equal(declaredCapture.captureKind, 'NATIVE_CAPTURE_UNVERIFIED');
  assert.equal(declaredCapture.nativeCollector, 'NOT_CONNECTED');
  assert.equal(declaredCapture.semantics, 'UNVERIFIED_RESEARCH_DECLARATIONS');
  assert.throws(() => reduce(f, [row(ops[0]!, { nativeResult: { kind: 'CANCELLED' } as unknown as Row['nativeResult'] })]));
});

test('4: invalid decisions and observed LENGTH never contribute ASK or rescued text', () => {
  const f = fixture(), ops = f.plan.planned;
  const invalid = row(ops[0]!, { nativeResult: { kind: 'UNKNOWN', cycleId: 'fixture-cycle', code: 'INVALID_DECISION' },
    diagnostic: diagnostic(), publicText: 'Question-like retained text?' });
  const truncated = row(ops[1]!, { diagnostic: diagnostic({ outcome: 'REJECTED', failureStage: 'FINISH_REASON', finishReason: 'LENGTH' }),
    publicText: 'Text that looks complete?' });
  const result = reduce(f, [invalid, truncated]);
  assert.equal(result.totals.buckets.INVALID.count, 1);
  assert.equal(result.totals.buckets.TRUNCATED.count, 1);
  assert.equal(result.totals.observations.nativeUnknown, 2);
  assert.equal(result.totals.observations.diagnosticLength, 1);
  assert.equal(result.totals.choice.ASK.denominator, 0);
  assert.equal(result.totals.publicText.trailingQuestionMarkProxy.fraction, null);
  assert.equal(result.totals.publicText.utf8Bytes.sumKnown, null);
  assert.throws(() => reduce(f, [{ ...selected(ops[0]!), diagnostic: diagnostic({ outcome: 'REJECTED' }) }]), /CAP_RESULT_SELECTION_CONFLICT/);
  assert.throws(() => reduce(f, [{ ...selected(ops[0]!), diagnostic: diagnostic({ finishReason: 'LENGTH' }) }]), /CAP_RESULT_SELECTION_CONFLICT/);
  for (const finishReason of ['CONTENT_FILTER', 'TOOL_CALLS', 'FUNCTION_CALL', 'OTHER_STRING', 'OTHER_TYPE', 'ABSENT', 'NULL'] as const)
    assert.throws(() => reduce(f, [{ ...selected(ops[0]!), diagnostic: diagnostic({ finishReason }) }]), /CAP_RESULT_SELECTION_CONFLICT/);
  assert.equal(reduce(f, [{ ...selected(ops[0]!), diagnostic: diagnostic({ finishReason: 'NOT_OBSERVED' }) }]).totals.choice.completeSelectionCount, 1);
  assert.throws(() => reduce(f, [invalid], [annotation(invalid)]), /CAP_ANNOTATION_NO_ELIGIBLE_TEXT/);
});

test('5: collector cancellation and cleanup cannot overwrite native UNKNOWN or prove provider stop', () => {
  const f = fixture();
  const rows = (['TIMEOUT', 'CURRENTNESS', 'PAUSED', 'FENCED'] as const).map((code, index) => row(f.plan.planned[index]!, {
    collectionStatus: 'CANCELLED', nativeResult: { kind: 'UNKNOWN', cycleId: 'fixture-cycle', code },
    diagnostic: diagnostic({ abortObserved: true, cancelState: 'FULFILLED' }),
  }));
  rows.push(row(f.plan.planned[4]!, { collectionStatus: 'CANCELLED', nativeResult: null, diagnostic: diagnostic({ abortObserved: true, cancelState: 'PENDING' }) }));
  rows.push(row(f.plan.planned[5]!, { nativeResult: null, diagnostic: diagnostic({ abortObserved: true, cancelState: 'REJECTED' }) }));
  const before = JSON.stringify(rows), result = reduce(f, rows);
  assert.equal(result.totals.buckets.UNKNOWN.count, 5);
  assert.equal(result.totals.buckets.CANCELLED.count, 1);
  assert.equal(result.totals.collectionStatuses.CANCELLED, 5);
  assert.equal(result.totals.observations.nativeUnknown, 4);
  assert.equal(result.totals.observations.abortObserved, 6);
  assert.equal(result.totals.observations.cancelFulfilled, 4);
  for (const input of rows) {
    const output = result.opportunities.find(entry => entry.opportunityId === input.opportunityId)!.row!;
    assert.deepEqual(output.nativeResult, input.nativeResult);
    assert.deepEqual(output.diagnostic, input.diagnostic);
    assert.notEqual(output, input);
    assert.ok(Object.isFrozen(output));
  }
  assert.equal(JSON.stringify(rows), before);
  assert.equal(result.diagnosticBinding, 'UNVERIFIED');
});

test('6: usage stays component-wise, includes failures, preserves zero and rejects sum overflow', () => {
  const f = fixture();
  const rows = [row(opportunity(f, 'zh', 'cap256'), { diagnostic: diagnostic({ promptTokens: 10, totalTokens: 999 }) }),
    row(opportunity(f, 'zh', 'cap512'), { diagnostic: diagnostic({ completionTokens: 0 }) }),
    row(opportunity(f, 'en', 'cap256'), { nativeResult: { kind: 'REFUSED', cycleId: 'fixture-cycle', option: 'THINK', code: 'NO_BOUND_ACTION' },
      diagnostic: diagnostic({ promptTokens: 0, completionTokens: 300 }) })];
  const { usage } = reduce(f, rows).totals;
  assert.deepEqual(usage.promptTokens, { knownCount: 2, missingCount: 1, sumKnown: 10, meanKnown: 5 });
  assert.deepEqual(usage.completionTokens, { knownCount: 2, missingCount: 1, sumKnown: 300, meanKnown: 150 });
  assert.deepEqual(usage.totalTokens, { knownCount: 1, missingCount: 2, sumKnown: 999, meanKnown: 999 });
  assert.deepEqual(usage.completeTriple, { count: 0, denominator: 3, fraction: 0 });
  assert.equal(usage.source, 'PROVIDER_UNVERIFIED');
  const zero = reduce(f, [row(f.plan.planned[0]!, { diagnostic: diagnostic({ promptTokens: 0, completionTokens: 0, totalTokens: 0 }) })]).totals.usage;
  assert.equal(zero.promptTokens.sumKnown, 0);
  assert.equal(zero.completeTriple.count, 1);
  const negativeZero = reduce(f, [row(f.plan.planned[0]!, {
    diagnostic: diagnostic({ promptTokens: -0, completionTokens: -0, totalTokens: -0 }),
  })]);
  for (const component of ['promptTokens', 'completionTokens', 'totalTokens'] as const) {
    assert.ok(Object.is(negativeZero.opportunities[0]!.row!.diagnostic![component], -0));
    assert.equal(negativeZero.totals.usage[component].knownCount, 1);
    assert.equal(negativeZero.totals.usage[component].sumKnown, 0);
  }
  assert.throws(() => reduce(f, [row(f.plan.planned[0]!, { diagnostic: diagnostic({ promptTokens: Number.MAX_SAFE_INTEGER }) }),
    row(f.plan.planned[1]!, { diagnostic: diagnostic({ promptTokens: 1 }) })]), /WF1_NUMBER/);
  for (const invalid of [-1, 0.5, Number.POSITIVE_INFINITY, '0']) assert.throws(() => reduce(f,
    [row(f.plan.planned[0]!, { diagnostic: { ...diagnostic(), promptTokens: invalid } as Diagnostic })]));
});

test('7: ASK, punctuation and exact-text unverified reviewer tables have independent denominators', () => {
  const f = fixture();
  const zh = selected(opportunity(f, 'zh', 'cap256'), 'ASK', ' 甲😀 ？ \n');
  const en = selected(opportunity(f, 'en', 'cap256'), 'SPEAK', ' Would you   choose A? \n');
  const ja = selected(opportunity(f, 'ja', 'cap256'), 'SPEAK', '山　😀？');
  const noMark = selected(opportunity(f, 'en', 'cap512'), 'ASK', 'Please provide a date.');
  const noText = selected(opportunity(f, 'en', 'cap1024'), 'ASK', null);
  const rest = selected(opportunity(f, 'ja', 'cap512'), 'REST');
  const rows = [zh, en, ja, noMark, noText, rest];
  const annotations = [annotation(zh, 'STYLE_BLIND', { semanticQuestion: 'NO', numericRepetition: 'UNCERTAIN' }),
    annotation(zh, 'FACT_AWARE', { semanticQuestion: 'YES', unsupportedClaim: 'YES' }),
    annotation(en, 'STYLE_BLIND', { semanticQuestion: 'YES' }, 'declared-reviewer-b')];
  const result = reduce(f, rows, annotations);
  assert.deepEqual(result.totals.choice.ASK, { count: 3, denominator: 6, fraction: 0.5 });
  assert.deepEqual(result.totals.publicText.trailingQuestionMarkProxy, { count: 3, denominator: 4, fraction: 0.75 });
  assert.equal(result.totals.publicText.missingCount, 1);
  const zhCell = result.byCapLanguage.find(cell => cell.capId === 'cap256' && cell.languageId === 'zh')!;
  assert.equal(zhCell.languageLength.sumKnown, 3);
  assert.equal(zhCell.publicText.utf16Units.sumKnown, 8);
  assert.equal(zhCell.publicText.utf8Bytes.sumKnown, 14);
  assert.equal(result.byCapLanguage.find(cell => cell.capId === 'cap256' && cell.languageId === 'en')!.languageLength.sumKnown, 4);
  assert.equal(result.byCapLanguage.find(cell => cell.capId === 'cap256' && cell.languageId === 'ja')!.languageLength.sumKnown, 3);
  assert.equal(result.reviewerCount, 2);
  assert.equal(result.reviewGroups.length, 3);
  const styleA = result.totals.declaredAnnotations.find(group => group.reviewMode === 'STYLE_BLIND' && group.reviewerId === 'declared-reviewer-a')!;
  assert.equal(styleA.labels.find(label => label.label === 'semanticQuestion')!.NO, 1);
  assert.equal(styleA.labels.find(label => label.label === 'semanticQuestion')!.unassessed, 3);
  assert.equal(styleA.labels.find(label => label.label === 'numericRepetition')!.yesFractionAssessed, null);
  assert.equal(result.annotationProvenance, 'DECLARED_UNVERIFIED');
  assert.throws(() => reduce(f, rows, [...annotations, annotation(zh, 'STYLE_BLIND', {}, 'different-reviewer')]), /CAP_ANNOTATION_DUPLICATE_MODE/);
  assert.throws(() => reduce(f, rows, [annotation(zh, 'STYLE_BLIND', { unsupportedClaim: 'YES' })]));
  assert.throws(() => reduce(f, [{ ...zh, publicText: zh.publicText!.trim() }], [annotations[0]]), /CAP_ANNOTATION_TEXT_HASH/);
  assert.throws(() => reduce(f, [{ ...zh, publicText: zh.publicText!.replace('甲', '乙') }], [annotations[0]]), /CAP_ANNOTATION_TEXT_HASH/);
  assert.throws(() => reduce(f, [{ ...zh, publicText: '\ud800' }]), /CAP_RESULT_TEXT_UTF8/);
  const withNul = { ...zh, publicText: 'a\u0000b' };
  const nulResult = reduce(f, [withNul], [annotation(withNul)]);
  assert.equal(nulResult.opportunities.find(entry => entry.opportunityId === withNul.opportunityId)!.row!.publicText, 'a\u0000b');
  assert.equal(nulResult.totals.publicText.utf16Units.sumKnown, 3);
  assert.equal(nulResult.totals.publicText.utf8Bytes.sumKnown, 3);
  assert.equal(nulResult.annotations[0]!.responseSha256, hash('a\u0000b'));
  assert.throws(() => reduce(f, [{ ...withNul, publicText: 'ab' }], [annotation(withNul)]), /CAP_ANNOTATION_TEXT_HASH/);
  const composed = { ...zh, publicText: 'é' };
  assert.throws(() => reduce(f, [{ ...composed, publicText: 'e\u0301' }], [annotation(composed)]), /CAP_ANNOTATION_TEXT_HASH/);
  assert.throws(() => reduce(f, rows, [annotation(rest)]), /CAP_ANNOTATION_NO_ELIGIBLE_TEXT/);
  assert.throws(() => reduce(f, rows, [annotation(noText)]), /CAP_ANNOTATION_NO_ELIGIBLE_TEXT/);
});

test('8: whole-array size, six translation clusters and all-cap text/label/assessment coverage', () => {
  const f = fixture(), rows = f.plan.planned.map(item => selected(item, 'SPEAK', '界'.repeat(4096)));
  assert.ok(Buffer.byteLength(JSON.stringify(rows), 'utf8') > 262_144);
  const firstPrompt = rows.filter(item => item.promptId === rows[0]!.promptId);
  const annotations = firstPrompt.map((item, index) => annotation(item, 'STYLE_BLIND',
    { semanticQuestion: (['YES', 'NO', 'UNCERTAIN'] as const)[index]! }));
  const result = reduce(f, rows, annotations);
  assert.equal(result.familyClusterCount, 6);
  assert.equal(result.familyClusters.length, 6);
  assert.ok(result.familyClusters.every(cluster => cluster.promptLanguages.length === 3 && cluster.planned === 9));
  assert.equal(result.pairing.promptLanguageDenominator, 18);
  assert.equal(result.pairing.allSelectionsCompleteCount, 18);
  assert.equal(result.pairing.allTextPresentCount, 18);
  const coverage = result.pairing.annotationPairCoverage[0]!.labels.find(item => item.label === 'semanticQuestion')!;
  assert.equal(coverage.promptLanguageDenominator, 18);
  assert.equal(coverage.allCapsLabelPresentCount, 1);
  assert.equal(coverage.allCapsAssessedCount, 0);
  const twoLabels = reduce(f, rows, annotations.slice(0, 2));
  assert.equal(twoLabels.pairing.allTextPresentCount, 18);
  const incomplete = twoLabels.pairing.promptLanguages.find(pair => pair.promptId === firstPrompt[0]!.promptId)!.declaredAnnotations[0]!.labels[0]!;
  assert.equal(incomplete.plannedDenominator, 3);
  assert.equal(incomplete.assessedDenominator, 2);
  assert.equal(incomplete.unassessed, 1);
  assert.equal(incomplete.allPlannedLabelsPresent, false);
  const noOutputRows = rows.map(item => item.opportunityId === firstPrompt[2]!.opportunityId
    ? selected(item, 'REST') : item);
  const noOutput = reduce(f, noOutputRows, annotations.slice(0, 2));
  assert.equal(noOutput.pairing.allSelectionsCompleteCount, 18);
  assert.equal(noOutput.pairing.allTextPresentCount, 17);
  const label = noOutput.pairing.promptLanguages.find(pair => pair.promptId === firstPrompt[0]!.promptId)!.declaredAnnotations[0]!.labels[0]!;
  assert.equal(label.unavailableText, 1);
  assert.equal(label.NO, 1);
  assert.equal(label.assessedDenominator, 2);
  assert.equal(label.allPlannedAssessed, false);
  assert.throws(() => reduce(f, rows.map(item => ({ ...item, extra: 'x'.repeat(40_000) }))));
});
