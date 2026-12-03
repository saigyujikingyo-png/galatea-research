import assert from 'node:assert/strict';
import { test } from 'node:test';
import { mkdtempSync, readFileSync, readdirSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';
import { spawnSync } from 'node:child_process';
import { createHash } from 'node:crypto';
import { fitDecisionFiles, fitDecisionTraces, FORMAL_DECISION_FIT_COUNTS } from '../scripts/cognitive-decision-fit.ts';
import type { DecisionFitProfile, DecisionRuntimeRow, FamilySplit, ScenarioGold, TimelineGold } from '../scripts/cognitive-decision-fit.ts';
import { DECISION_OPTIONS, decodeDecisionV4 } from '../src/cognitive-decision-codec.ts';
import type { DecisionOption } from '../src/cognitive-decision-codec.ts';
import { MODEL_ONLY_DECISION_POLICY, FIXED_DECISION_POLICY, selectDecision } from '../src/cognitive-decision-policy.ts';
import type { DecisionMask, DecisionModulation } from '../src/cognitive-decision-policy.ts';

// Entirely original developer mechanics. No official scenario/gold/family/trace file is opened by this suite.
const numbers = (n: number) => Object.fromEntries(DECISION_OPTIONS.map(o => [o, n])) as Record<DecisionOption, number>;
const mask = (...options: DecisionOption[]): DecisionMask => Object.fromEntries(DECISION_OPTIONS.map(o => [o, options.includes(o)])) as DecisionMask;
const neutral: DecisionModulation = { explorationTemperature: 0.5, proactiveThreshold: 0.5, restBias: 0.5, verbosity: 0.5, riskAversion: 0.5 };
const payloads = { THINK: { note: 'SYNTHETIC_PRIVATE_NOTE_DO_NOT_EXPORT' }, RECALL: { query: 'Synthetic recall' },
  SPEAK: { text: 'A public synthetic sentence.' }, ASK: { text: '合成の質問ですか？', purpose: 'clarify_input' },
  ACT: { action: 'READ_MAIL', selectedId: 'synthetic-opaque-selection' } };
const raw = (z = numbers(0)) => JSON.stringify({ version: 4, z, payloads });
const clone = <T>(value: T): T => JSON.parse(JSON.stringify(value)) as T;
const newRun = () => mkdtempSync(join(tmpdir(), 'decision-fit-synthetic-'));

function fixture() {
  const profile: DecisionFitProfile = { kind: 'synthetic-mechanism', expected: { scenarios: 4, timelines: 1, timelinePoints: 3, modulationPairs: 2 } };
  const scenarios: ScenarioGold[] = [
    { scenarioId: 'fit-a', lang: 'zh', category: 'synthetic', acceptable: ['SILENT'], needsRecall: false, pairOf: 'fit-b', pairDirection: 'more_proactive' },
    { scenarioId: 'fit-b', lang: 'ja', category: 'synthetic', acceptable: ['SILENT'], needsRecall: false, pairOf: 'fit-a', pairDirection: 'less_proactive' },
    { scenarioId: 'cal-a', lang: 'en', category: 'synthetic', acceptable: ['SILENT'], needsRecall: false, pairOf: 'cal-b', pairDirection: 'more_proactive' },
    { scenarioId: 'cal-b', lang: 'ja', category: 'synthetic', acceptable: ['RECALL'], needsRecall: true, pairOf: 'cal-a', pairDirection: 'less_proactive' },
  ];
  const timelines: TimelineGold[] = [{ timelineId: 'synthetic-timeline', lang: 'zh', points: [
    { t: 0, label: 'good' }, { t: 1, label: 'bad' }, { t: '02:00', label: 'neutral' },
  ] }];
  const families: FamilySplit[] = scenarios.map(s => ({ scenarioId: s.scenarioId,
    familyId: s.scenarioId.startsWith('fit') ? 'owner-family-a' : 'owner-family-b',
    split: s.scenarioId.startsWith('fit') ? 'fit' : 'calibration' }));
  const runtime: DecisionRuntimeRow[] = scenarios.map((s, i) => ({ kind: 'scenario', scenarioId: s.scenarioId,
    requestId: `synthetic-request-${i}`, outcome: 'RETURNED', rawFinal: raw({ ...numbers(0), REST: 0.8, SILENT: -0.2 }),
    mask: s.scenarioId === 'cal-b' ? mask('RECALL') : mask('REST', 'SILENT'),
    modulation: { ...neutral, explorationTemperature: 1, restBias: 1 }, initiative: false, seed: 42,
    opportunityUtilities: { ...numbers(0), REST: 1 } }));
  timelines[0]!.points.forEach((p, i) => runtime.push({ kind: 'timeline', timelineId: 'synthetic-timeline', t: p.t,
    requestId: `synthetic-timeline-request-${i}`, outcome: 'RETURNED', rawFinal: raw({ ...numbers(0), SPEAK: i === 0 ? 1 : i === 1 ? -1 : 0, ACT: 4 }),
    mask: mask('SPEAK', 'ASK', 'ACT', 'SILENT'), modulation: neutral, initiative: true, seed: 42,
    opportunityUtilities: { ...numbers(0), ACT: 1 } }));
  return { profile, scenarios, timelines, runtime, families };
}

function officialFiles(directory: string, data = fixture()) {
  const scenarioRows = data.scenarios.map(s => ({ scenarioId: s.scenarioId, lang: s.lang, category: s.category,
    state: { fatigue: 0.5, modulation: neutral, partnerStatus: 'synthetic', pending: [], quietHours: false, timeLocal: '10:00' },
    recent: [{ role: 'human', text: 'SYNTHETIC_PRIVATE_BODY_DO_NOT_EXPORT' }], input: 'SYNTHETIC_PRIVATE_BODY_DO_NOT_EXPORT',
    gold: { acceptable: s.acceptable, preferred: s.acceptable[0], needsRecall: s.needsRecall, rationale_zh: '开发用合成标签。',
      ...(s.scenarioId === 'fit-a' ? { adjudicated: true, relabel: { syntheticMetadata: 'SYNTHETIC_OPAQUE_GOLD_METADATA' } } : {}) },
    pairOf: s.pairOf, pairDirection: s.pairDirection }));
  const timelineRows = data.timelines.map(t => ({ timelineId: t.timelineId, lang: t.lang, date: '2000-01-01',
    points: t.points.map(p => ({ ...p, partnerStatus: 'synthetic', quietHours: false, motives: { synthetic: 0.5 }, pending: [] })) }));
  const paths = { profile: data.profile, scenarioGold: join(directory, 'scenarios.jsonl'), timelineGold: join(directory, 'timelines.jsonl'),
    runtime: join(directory, 'runtime.jsonl'), familyMap: join(directory, 'families.jsonl'), outDir: join(directory, 'output') };
  for (const [path, rows] of [[paths.scenarioGold, scenarioRows], [paths.timelineGold, timelineRows],
    [paths.runtime, data.runtime], [paths.familyMap, data.families]] as const)
    writeFileSync(path, rows.map(row => JSON.stringify(row)).join('\n') + '\n', { flag: 'wx', encoding: 'utf8' });
  return paths;
}

test('frozen traces produce real bounded W/temperature, and all three arms replay the same captured z/mask/seed', () => {
  const data = fixture(), result = fitDecisionTraces(data);
  assert.equal(result.report.status, 'AVAILABLE'); assert(result.parameters); assert(result.report.fit);
  assert(result.report.fit.diagnostics.weightL2Delta > 0);
  assert(result.report.fit.diagnostics.temperatureBaseDelta > 0);
  assert(result.report.fit.diagnostics.temperatureSlopeDelta > 0);
  assert(result.report.fit.diagnostics.afterLoss < result.report.fit.diagnostics.beforeLoss);
  assert.equal(result.report.profile, 'synthetic-mechanism');
  assert.equal(result.report.scope, 'COUNTERFACTUAL_POLICY_REPLAY'); assert.equal(result.report.scoreScope, 'POST_NATIVE_MASK');
  const c = data.runtime.find(r => r.kind === 'scenario' && r.scenarioId === 'cal-a')!;
  const decision = decodeDecisionV4(c.rawFinal); assert(decision);
  for (const [arm, parameters] of [['model-only', MODEL_ONLY_DECISION_POLICY], ['fixed-w', FIXED_DECISION_POLICY], ['learned', result.parameters]] as const) {
    const selected = selectDecision({ decision, mask: c.mask!, modulation: c.modulation!, initiative: c.initiative!, seed: c.seed!, parameters,
      ...(arm === 'model-only' ? {} : { opportunityUtilities: c.opportunityUtilities! }) });
    const replay = result.report.replay![arm].find(r => r.kind === 'scenario' && r.scenarioId === 'cal-a')!;
    assert.deepEqual(replay.probabilities, selected.probabilities); assert.deepEqual(replay.nativeMask, c.mask);
    assert.equal(replay.option, selected.selected?.option);
  }
  assert.equal(result.counterfactuals!['model-only'].choices.find(c => c.scenarioId === 'cal-a')!.option, 'REST');
  assert.equal(result.counterfactuals!.learned.choices.find(c => c.scenarioId === 'cal-a')!.option, 'SILENT');
  assert.deepEqual(result, fitDecisionTraces(clone(data)));
});

test('calibration and timeline labels affect only scores, never fitted parameters or fit diagnostics', () => {
  const first = fixture(), changed = clone(first);
  changed.scenarios[2] = { ...changed.scenarios[2]!, acceptable: ['REST'] };
  changed.timelines[0] = { ...changed.timelines[0]!, points: [{ t: 0, label: 'bad' }, { t: 1, label: 'good' }, { t: '02:00', label: 'neutral' }] };
  const a = fitDecisionTraces(first), b = fitDecisionTraces(changed);
  assert(a.parameters); assert(b.parameters); assert.deepEqual(a.parameters, b.parameters);
  assert.deepEqual(a.report.fit, b.report.fit);
  assert.notEqual(a.report.metrics!.learned.calibration.appropriate, b.report.metrics!.learned.calibration.appropriate);
  assert.equal(a.report.metrics!.learned.timeline.auc, 1); assert.equal(b.report.metrics!.learned.timeline.auc, 0);
});

test('paired modulation edges and multilingual owner families cannot cross the frozen split', () => {
  for (const mode of ['same-family', 'pair-edge', 'multilingual-family']) {
    const data = fixture();
    if (mode === 'same-family') data.families[1] = { ...data.families[1]!, split: 'calibration' };
    if (mode === 'pair-edge') data.families[1] = { ...data.families[1]!, familyId: 'another-owner-family', split: 'calibration' };
    if (mode === 'multilingual-family') data.families[3] = { ...data.families[3]!, familyId: 'owner-family-a' };
    assert.throws(() => fitDecisionTraces(data), /DECISION_FIT_SPLIT_LEAKAGE/);
  }
  const connected = fixture(); connected.families[1] = { ...connected.families[1]!, familyId: 'separate-label-connected-by-pair' };
  const result = fitDecisionTraces(connected);
  assert.equal(result.report.fit!.components, 2); assert.equal(result.report.fit!.diagnostics.families, 1);
});

test('missing family data is explicit UNAVAILABLE with full coverage and no invented singleton families', () => {
  const data = fixture();
  for (const families of [null, [], data.families.slice(0, 3)]) {
    const result = fitDecisionTraces({ ...data, families });
    assert.equal(result.report.status, 'UNAVAILABLE'); assert.equal(result.parameters, null); assert.equal(result.report.fit, null);
    assert(result.report.reasons.includes(families === null ? 'FAMILY_MAP_MISSING' : 'FAMILY_MAP_INCOMPLETE'));
    assert.equal(result.report.coverage.scenarios.denominator, 4); assert.equal(result.report.coverage.scenarios.usable, 4);
    assert.equal(result.report.coverage.timelinePoints.denominator, 3); assert.equal(result.counterfactuals, null);
  }
});

test('missing and failed runtime rows preserve exact outcomes and timeline/scenario denominators', () => {
  for (const outcome of ['FAILED', 'UNKNOWN', 'NOT_RUN', 'REFUSED', 'MALFORMED', 'UNAVAILABLE'] as const) {
    const data = fixture();
    data.runtime[4] = { kind: 'timeline', timelineId: 'synthetic-timeline', t: 0, requestId: outcome === 'NOT_RUN' ? null : 'failed-request', outcome };
    const result = fitDecisionTraces(data);
    assert.equal(result.report.status, 'UNAVAILABLE'); assert.equal(result.parameters, null);
    assert.equal(result.report.coverage.timelinePoints.denominator, 3); assert.equal(result.report.coverage.timelinePoints.usable, 2);
    assert(result.report.failures.some(f => f.outcome === outcome && f.reason === `RUNTIME_${outcome}`));
  }
  const missing = fixture(); missing.runtime = missing.runtime.slice(1);
  const result = fitDecisionTraces(missing);
  assert.equal(result.report.coverage.scenarios.denominator, 4); assert.equal(result.report.coverage.scenarios.missing, 1);
  assert(result.report.failures.some(f => f.kind === 'scenario' && f.scenarioId === 'fit-a' && f.outcome === 'MISSING'));
});

test('actual timeline modulation and V4 are required; state/gold never fills them', () => {
  const data = fixture(); const { modulation: _unused, ...withoutModulation } = data.runtime[4]!;
  data.runtime[4] = withoutModulation;
  const result = fitDecisionTraces(data);
  assert.equal(result.parameters, null); assert(result.report.failures.some(f => f.reason === 'MISSING_RUNTIME_INPUT'));
  const malformed = fixture(); malformed.runtime[0] = { ...malformed.runtime[0]!, rawFinal: '{"version":3}' };
  assert(fitDecisionTraces(malformed).report.failures.some(f => f.reason === 'INVALID_V4'));
});

test('native mask gaps remain failures rather than disappearing from the denominator or resurrecting ACT', () => {
  const data = fixture(); data.scenarios[2] = { ...data.scenarios[2]!, acceptable: ['ACT'] };
  const result = fitDecisionTraces(data);
  assert.equal(result.report.status, 'UNAVAILABLE'); assert.equal(result.parameters, null);
  assert.equal(result.report.coverage.scenarios.denominator, 4); assert.equal(result.report.coverage.scenarios.usable, 3);
  assert.deepEqual(result.report.failures.find(f => f.kind === 'scenario' && f.scenarioId === 'cal-a')?.unavailableAcceptable, ['ACT']);
  assert.equal(result.report.semanticLimits.scenariosWithActGold, 1);
  assert.equal(result.report.semanticLimits.ACT, 'NATIVE_ACTION_EFFECTS_NOT_EVALUATED');
  assert.equal(result.report.semanticLimits.REST, 'REST_WAKE_TRANSITIONS_NOT_EVALUATED');
});

test('calibration metrics retain languages, required recall and only the calibration pair denominator', () => {
  const data = fixture();
  data.scenarios[2] = { ...data.scenarios[2]!, acceptable: ['THINK'] };
  data.runtime[2] = { ...data.runtime[2]!, mask: mask('THINK') };
  const result = fitDecisionTraces(data), m = result.report.metrics!.learned;
  assert.equal(m.calibration.denominator, 2); assert.equal(m.calibration.recallRequired, 1); assert.equal(m.calibration.requiredRecallChosen, 1);
  assert.equal(m.calibration.recallNotRequired, 1); assert.equal(m.calibration.unnecessaryRecallChosen, 0);
  assert.equal(m.calibration.byLanguage.en.denominator, 1); assert.equal(m.calibration.byLanguage.ja.denominator, 1);
  assert.equal(m.calibration.byLanguage.zh.denominator, 0);
  assert.equal(m.pairs.calibrationDenominator, 1); assert.equal(m.pairs.excludedFitPairs, 1);
  // THINK and RECALL have equal ordinal rank but different options, satisfying the frozen owner's rule.
  assert.equal(m.pairs.ownerOrdinalMatches, 1); assert.equal(m.pairs.publicProbabilityDirectionMatches, 0);
  assert.equal(m.pairs.publicProbabilityTies, 1);
  data.scenarios[2] = { ...data.scenarios[2]!, acceptable: ['RECALL'] };
  data.runtime[2] = { ...data.runtime[2]!, mask: mask('RECALL') };
  const unnecessary = fitDecisionTraces(data).report.metrics!.learned.calibration;
  assert.equal(unnecessary.unnecessaryRecallChosen, 1); assert.equal(unnecessary.byLanguage.en.recallNotRequired, 1);
  assert.equal(unnecessary.byLanguage.en.unnecessaryRecallChosen, 1);
});

test('timeline AUC uses public speech probability, scores ties as one half and retains neutral coverage', () => {
  const data = fixture();
  for (let i = 4; i < data.runtime.length; i++) data.runtime[i] = { ...data.runtime[i]!, rawFinal: raw({ ...numbers(0), ACT: 4 }) };
  const result = fitDecisionTraces(data);
  for (const arm of ['model-only', 'fixed-w', 'learned'] as const) {
    const metric = result.report.metrics![arm].timeline;
    assert.equal(metric.scope, 'POST_NATIVE_MASK_MECHANISM_ONLY');
    assert.equal(metric.denominator, 3); assert.equal(metric.covered, 3); assert.equal(metric.neutral, 1); assert.equal(metric.auc, 0.5);
    for (const row of result.report.replay![arm].filter(r => r.kind === 'timeline')) {
      assert.equal(row.speechScore, row.probabilities.SPEAK + row.probabilities.ASK);
      assert(row.probabilities.ACT > 0.5); assert(row.speechScore < 0.5);
    }
  }
});

test('absent or partial recorded pre-quiet evidence remains MISSING without blocking fit or changing native masks', () => {
  const data = fixture(), absent = fitDecisionTraces(data);
  assert.equal(absent.report.status, 'AVAILABLE'); assert.equal(absent.report.preQuiet.status, 'MISSING');
  assert.equal(absent.report.preQuiet.expectedPoints, 3); assert.equal(absent.report.preQuiet.missingPoints, 3);
  assert.equal(absent.report.preQuiet.auc, null); assert.equal(absent.report.unmaskedBehavioralQuality, 'NOT_EVALUATED');
  data.runtime[4] = { ...data.runtime[4]!, preQuietPublicProbability: 0.9 };
  const partial = fitDecisionTraces(data);
  assert.equal(partial.report.status, 'AVAILABLE'); assert.equal(partial.report.preQuiet.status, 'MISSING');
  assert.equal(partial.report.preQuiet.recordedPoints, 1); assert.equal(partial.report.preQuiet.missingPoints, 2);
  assert.equal(partial.report.preQuiet.auc, null); assert.deepEqual(partial.parameters, absent.parameters);
  assert.deepEqual(partial.report.replay, absent.report.replay);
  data.runtime[5] = { ...data.runtime[5]!, preQuietPublicProbability: 0.1 };
  data.runtime[6] = { ...data.runtime[6]!, preQuietPublicProbability: 0.4 };
  const complete = fitDecisionTraces(data);
  assert.equal(complete.report.preQuiet.scope, 'RECORDED_PRE_QUIET_DIAGNOSTIC');
  assert.equal(complete.report.preQuiet.status, 'AVAILABLE'); assert.equal(complete.report.preQuiet.auc, 1);
  assert.deepEqual(complete.report.replay, absent.report.replay); assert.deepEqual(complete.parameters, absent.parameters);
});

test('recorded pre-quiet diagnostics survive failed, unknown and incomplete returned fit evidence', () => {
  const data = fixture();
  data.runtime[4] = { kind: 'timeline', timelineId: 'synthetic-timeline', t: 0, requestId: 'synthetic-failed',
    outcome: 'FAILED', preQuietPublicProbability: 0.9 };
  data.runtime[5] = { kind: 'timeline', timelineId: 'synthetic-timeline', t: 1, requestId: 'synthetic-unknown',
    outcome: 'UNKNOWN', preQuietPublicProbability: 0.1 };
  const { modulation: _unused, ...incompleteReturned } = data.runtime[6]!;
  data.runtime[6] = { ...incompleteReturned, preQuietPublicProbability: 0.4 };
  const result = fitDecisionTraces(data);
  assert.equal(result.report.status, 'UNAVAILABLE'); assert.equal(result.parameters, null); assert.equal(result.counterfactuals, null);
  assert.equal(result.report.fit, null); assert.equal(result.report.metrics, null); assert.equal(result.report.replay, null);
  assert.deepEqual(result.report.preQuiet, { scope: 'RECORDED_PRE_QUIET_DIAGNOSTIC', status: 'AVAILABLE',
    expectedPoints: 3, rosterPoints: 3, recordedPoints: 3, missingPoints: 0, auc: 1 });
  assert.equal(result.report.coverage.timelinePoints.denominator, 3); assert.equal(result.report.coverage.timelinePoints.usable, 0);
  assert.equal(result.report.coverage.timelinePoints.returned, 1); assert.equal(result.report.coverage.timelinePoints.failed, 3);
  assert.deepEqual(result.report.failures.map(f => [f.outcome, f.reason]),
    [['FAILED', 'RUNTIME_FAILED'], ['UNKNOWN', 'RUNTIME_UNKNOWN'], ['RETURNED', 'MISSING_RUNTIME_INPUT']]);
  const { preQuietPublicProbability: _absent, ...unknownWithoutDiagnostic } = data.runtime[5]!;
  data.runtime[5] = unknownWithoutDiagnostic;
  const missing = fitDecisionTraces(data);
  assert.equal(missing.report.preQuiet.status, 'MISSING'); assert.equal(missing.report.preQuiet.expectedPoints, 3);
  assert.equal(missing.report.preQuiet.recordedPoints, 2); assert.equal(missing.report.preQuiet.missingPoints, 1);
  assert.equal(missing.report.preQuiet.auc, null); assert.equal(missing.parameters, null); assert.equal(missing.counterfactuals, null);
  assert.deepEqual(missing.report.coverage, result.report.coverage); assert.deepEqual(missing.report.failures, result.report.failures);
});

test('formal counts are immutable and small synthetic input cannot claim formal 124/10/190 acceptance', () => {
  const result = fitDecisionTraces({ ...fixture(), profile: { kind: 'formal124' } });
  assert.equal(result.report.status, 'UNAVAILABLE'); assert.equal(result.parameters, null);
  assert.deepEqual(result.report.expected, FORMAL_DECISION_FIT_COUNTS);
  assert(result.report.reasons.includes('ROSTER_COUNT_MISMATCH'));
  assert.equal(result.report.coverage.scenarios.missingRoster, 120); assert.equal(result.report.coverage.timelinePoints.missingRoster, 187);
  assert.equal(result.report.preQuiet.status, 'MISSING'); assert.equal(result.report.preQuiet.expectedPoints, 190);
  assert.equal(result.report.preQuiet.auc, null);
});

test('one-to-one joins reject duplicate rows, requests, labels and extra IDs', () => {
  const duplicate = fixture(); duplicate.runtime.push(duplicate.runtime[0]!);
  assert.throws(() => fitDecisionTraces(duplicate), /DUPLICATE_ROW/);
  const request = fixture(); request.runtime[1] = { ...request.runtime[1]!, requestId: request.runtime[0]!.requestId };
  assert.throws(() => fitDecisionTraces(request), /DUPLICATE_ROW/);
  const extra = fixture(); extra.runtime.push({ ...extra.runtime[0]!, kind: 'scenario', scenarioId: 'not-in-roster', requestId: 'unique-extra' });
  assert.throws(() => fitDecisionTraces(extra), /EXTRA_RUNTIME_ID/);
  const family = fixture(); family.families.push(family.families[0]!);
  assert.throws(() => fitDecisionTraces(family), /DUPLICATE_ROW/);
  const gold = fixture(); gold.scenarios.push(gold.scenarios[0]!);
  assert.throws(() => fitDecisionTraces(gold), /DUPLICATE_ROW/);
  const point = fixture(); point.timelines[0] = { ...point.timelines[0]!, points: [...point.timelines[0]!.points, point.timelines[0]!.points[0]!] };
  assert.throws(() => fitDecisionTraces(point), /DUPLICATE_ROW/);
  const labels = fixture(); labels.scenarios[0] = { ...labels.scenarios[0]!, acceptable: ['SILENT', 'SILENT'] };
  assert.throws(() => fitDecisionTraces(labels), /INVALID_INPUT/);
});

test('captured numeric inputs reject NaN, invalid seed, wrong boolean masks and nonformal language codes', () => {
  for (const patch of [{ seed: -1 }, { seed: 0.5 }, { modulation: { ...neutral, restBias: NaN } },
    { modulation: { ...neutral, restBias: 1.01 } }, { mask: { ...mask('REST'), REST: 1 } },
    { opportunityUtilities: { ...numbers(0), SPEAK: Infinity } }]) {
    const data = fixture(); data.runtime[0] = { ...data.runtime[0]!, ...patch } as DecisionRuntimeRow;
    assert.throws(() => fitDecisionTraces(data), /DECISION_FIT_/);
  }
  const data = fixture(); data.scenarios[0] = { ...data.scenarios[0]!, lang: 'es' } as unknown as ScenarioGold;
  assert.throws(() => fitDecisionTraces(data), /INVALID_INPUT/);
});

test('file adapter reads official shapes, hashes the same bytes, exports six compatible counterfactual files and never overwrites', () => {
  const directory = newRun(), paths = officialFiles(directory);
  const originals = [paths.scenarioGold, paths.timelineGold, paths.runtime, paths.familyMap].map(path => readFileSync(path));
  const result = fitDecisionFiles(paths); assert.equal(result.report.status, 'AVAILABLE');
  assert.equal(result.report.choicesExportScope, 'MIXED_FIT_AND_CALIBRATION_DESCRIPTIVE_ONLY');
  assert.equal(result.report.ownerScorerOnFullExports, 'NOT_INDEPENDENT_CALIBRATION');
  const files = readdirSync(paths.outDir).sort(); assert.equal(files.length, 8);
  assert.deepEqual(JSON.parse(readFileSync(join(paths.outDir, 'parameters.json'), 'utf8')), result.parameters);
  const reportBytes = readFileSync(join(paths.outDir, 'report.json'));
  const report = JSON.parse(reportBytes.toString('utf8')) as { inputSha256: { runtime: string }; scope: string };
  assert.equal(report.inputSha256.runtime, createHash('sha256').update(originals[2]!).digest('hex'));
  assert.equal(report.scope, 'COUNTERFACTUAL_POLICY_REPLAY');
  for (const arm of ['model-only', 'fixed-w', 'learned']) {
    const choices = readFileSync(join(paths.outDir, `${arm}.counterfactual.choices.jsonl`), 'utf8').trim().split('\n').map(line => JSON.parse(line) as Record<string, unknown>);
    const timeline = readFileSync(join(paths.outDir, `${arm}.counterfactual.timeline-scores.jsonl`), 'utf8').trim().split('\n').map(line => JSON.parse(line) as Record<string, unknown>);
    assert.equal(choices.length, 4); assert.equal(timeline.length, 3);
    for (const row of choices) assert(Object.keys(row).every(k => ['scenarioId', 'option', 'text'].includes(k)));
    for (const row of timeline) assert.deepEqual(Object.keys(row).sort(), ['score', 't', 'timelineId']);
  }
  for (const name of files) assert.doesNotMatch(readFileSync(join(paths.outDir, name), 'utf8'),
    /SYNTHETIC_PRIVATE_(NOTE|BODY)_DO_NOT_EXPORT|SYNTHETIC_OPAQUE_GOLD_METADATA/);
  assert.throws(() => fitDecisionFiles(paths), /EEXIST/);
  assert.deepEqual(readFileSync(join(paths.outDir, 'report.json')), reportBytes);
  [paths.scenarioGold, paths.timelineGold, paths.runtime, paths.familyMap].forEach((path, i) => assert.deepEqual(readFileSync(path), originals[i]));
});

test('missing family file writes only an unavailable report and malformed duplicate JSON keys reject before export', () => {
  const directory = newRun(), paths = officialFiles(directory);
  const missing = fitDecisionFiles({ ...paths, familyMap: join(directory, 'absent-family.jsonl') });
  assert.equal(missing.report.status, 'UNAVAILABLE'); assert.deepEqual(readdirSync(paths.outDir), ['report.json']);
  const malformedDir = newRun(), malformed = officialFiles(malformedDir);
  const original = readFileSync(malformed.runtime, 'utf8');
  const badPath = join(malformedDir, 'duplicate-runtime.jsonl');
  writeFileSync(badPath, original.replace('"seed":42', '"seed":42,"se\\u0065d":42'), { flag: 'wx' });
  assert.throws(() => fitDecisionFiles({ ...malformed, runtime: badPath }), /DUPLICATE_JSON_KEY/);
  assert(!readdirSync(malformedDir).includes('output'));
});

test('import is side-effect free in a fresh directory and CLI exposes no synthetic formal substitute', () => {
  const directory = newRun(), script = fileURLToPath(new URL('../scripts/cognitive-decision-fit.ts', import.meta.url));
  const imported = spawnSync(process.execPath, ['--input-type=module', '-e', `await import(${JSON.stringify(pathToFileURL(script).href)});`],
    { cwd: directory, encoding: 'utf8', timeout: 10000 });
  assert.equal(imported.status, 0, imported.stderr); assert.equal(imported.stdout, ''); assert.deepEqual(readdirSync(directory), []);
  const cli = spawnSync(process.execPath, [script, '--profile', 'synthetic-mechanism'], { cwd: directory, encoding: 'utf8', timeout: 10000 });
  assert.equal(cli.status, 2); assert.match(cli.stderr, /DECISION_FIT_CLI_ARGUMENTS/); assert.deepEqual(readdirSync(directory), []);
});
