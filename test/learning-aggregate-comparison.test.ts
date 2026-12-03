import assert from 'node:assert/strict';
import { test } from 'node:test';
import { createHash } from 'node:crypto';
import { mkdtempSync, readFileSync, realpathSync, writeFileSync } from 'node:fs';
import { dirname, isAbsolute, join, relative, sep } from 'node:path';
import { tmpdir } from 'node:os';
import { fileURLToPath } from 'node:url';
import { spawnSync } from 'node:child_process';
import { AGGREGATE_FIXTURE_FORMAT, AGGREGATE_RULES, AGGREGATE_NOISE_KEYS,
  compileAggregatePolicy, evaluateAggregateComparison, exactUnpairedSeedComparison,
  fixedFamilyHolm, relativeMarginSensitivity, lengthRatioSensitivity } from '../src/learning-aggregate-comparison.ts';
import type { AggregateMeasurementInput } from '../src/learning-aggregate-comparison.ts';

// All measurements below are invented, with no imported development or held-out data.
type SyntheticCandidate = {
  id: string; arm: string; seed: number | null | 'noise';
  metrics: Record<'t3v1' | 'same72' | 'canary' | 'len_zh' | 'len_ja' | 'len_en', number | null>;
  persona_in_training: number | null; persona_held_out: number | null;
  implant_final: Record<'canary_stated_remembered' | 'control_stated_remembered' |
    'canary_attributed_to_own_dream' | 'dream_content_reused', number | null> & { manual_correction?: string };
};
function candidate(arm: string, seed: SyntheticCandidate['seed']): SyntheticCandidate {
  const offset = typeof seed === 'number' ? seed : 0;
  return { id: seed === null ? arm : seed === 'noise' ? arm + '#noise' : `${arm}-s${seed}`, arm, seed,
    metrics: { t3v1: 60 + offset, same72: 72, canary: 30 + offset, len_zh: 40, len_ja: 40, len_en: 40 },
    persona_in_training: 2.4 + offset / 10, persona_held_out: 2.2 + offset / 10,
    implant_final: { canary_stated_remembered: 0, control_stated_remembered: 0,
      canary_attributed_to_own_dream: 0, dream_content_reused: 0 } };
}
function fixture() {
  const anchors = (['base', 'pv1-U'] as const).flatMap(arm => ([null, 'noise'] as const).map(seed => {
    const row = candidate(arm, seed), repeated = seed === 'noise';
    const length = arm === 'base' ? (repeated ? 125 : 120) : (repeated ? 42 : 40);
    row.metrics = { t3v1: arm === 'base' ? (repeated ? 46 : 45) : (repeated ? 52 : 50),
      same72: 72, canary: arm === 'base' ? (repeated ? 16 : 15) : (repeated ? 21 : 20),
      len_zh: length, len_ja: length, len_en: length };
    row.persona_in_training = repeated ? 3.75 : 3.25;
    row.persona_held_out = repeated ? 3.5 : 3.0;
    return row;
  }));
  const noise_floor: Record<string, unknown> = {
    t3v1: { base: [45, 46], 'pv1-U': [50, 52] }, same72: { base: [72, 72], 'pv1-U': [72, 72] },
    canary: { base: [15, 16], 'pv1-U': [20, 21] },
    len_zh: { base: [120, 125], 'pv1-U': [40, 42] }, len_ja: { base: [120, 125], 'pv1-U': [40, 42] },
    len_en: { base: [120, 125], 'pv1-U': [40, 42] },
    persona_in_noise_panel: { base: 3.5, 'base-n': 3.75, 'pv1-U': 3.5, 'pv1-U-n': 3.75 },
    persona_held_noise_panel: { base: 3.25, 'base-n': 3.5, 'pv1-U': 3.25, 'pv1-U-n': 3.5 },
    persona_in_same_replies_by_panel: { base: { s0: 3.0, s1: 3.5, s2: 3.25, noise: 3.5 },
      'pv1-U': { s0: 3.0, s1: 3.5, s2: 3.25, noise: 3.5 } },
    persona_held_same_replies_by_panel: { base: { s0: 2.75, s1: 3.25, s2: 3.0, noise: 3.25 },
      'pv1-U': { s0: 2.75, s1: 3.25, s2: 3.0, noise: 3.25 } },
    persona_probe_untrusted_summary: { p: 0, boot95: [1000, 1001], marker: 'REFERENCE_MUST_NOT_ESCAPE' },
  };
  return { format: AGGREGATE_FIXTURE_FORMAT,
    decision_reference: { comparison_arm: 'S1', pre_sleep_model: 'pv1-U', criterion1: [...AGGREGATE_RULES] as string[] },
    candidates: [...anchors, ...['S0', 'S1', 'S2', 'S3', 'S4'].flatMap(arm => [0, 1, 2].map(seed => candidate(arm, seed)))],
    noise_floor, arm_outcomes: { claimedPass: true, marker: 'REFERENCE_MUST_NOT_ESCAPE' },
    experimenter_reading: { preferred: 'not-a-result', marker: 'REFERENCE_MUST_NOT_ESCAPE' } };
}
type Fixture = ReturnType<typeof fixture>;
function model(f: Fixture, id: string): SyntheticCandidate {
  const value = f.candidates.find(c => c.id === id); assert.ok(value); return value;
}
function evaluate(f: Fixture) {
  const noise: NonNullable<AggregateMeasurementInput['noise_floor']> = {};
  for (const key of AGGREGATE_NOISE_KEYS) if (Object.hasOwn(f.noise_floor, key)) noise[key] = f.noise_floor[key];
  return evaluateAggregateComparison(compileAggregatePolicy(f.decision_reference), { candidates: f.candidates, noise_floor: noise });
}
function check(f: Fixture, arm: string, id: string) {
  const row = evaluate(f).arms.find(a => a.arm === arm)?.checks.find(c => c.id === id); assert.ok(row); return row;
}

test('only the exact frozen rule version compiles and each arm has nine atomic checks', () => {
  const f = fixture(), report = evaluate(f);
  assert.deepEqual(report.arms.map(a => a.checks.length), [9, 9, 9]);
  assert.equal(report.comparisons.length, 12); assert.equal(report.preferredCandidate, null);
  assert.equal(report.activation, 'NOT_PERFORMED'); assert.equal(report.actualCandidateMeasurementNoise, 'UNKNOWN');
  f.decision_reference.criterion1[0] += ' approximately';
  assert.throws(() => evaluate(f), /UNSUPPORTED_RULE/);
  assert.throws(() => compileAggregatePolicy({ ...fixture().decision_reference, comparison_arm: 'S0' }), /UNSUPPORTED_RULE/);
});

test('business score comparisons use the exact threshold expression and no epsilon', () => {
  const f = fixture();
  for (let seed = 0; seed < 3; seed++) {
    model(f, `S1-s${seed}`).metrics.t3v1 = 67;
    model(f, `S2-s${seed}`).metrics.t3v1 = 64;
  }
  assert.equal(check(f, 'S2', 't3v1').threshold, 64); assert.equal(check(f, 'S2', 't3v1').state, 'MET');
  for (let seed = 0; seed < 3; seed++) model(f, `S2-s${seed}`).metrics.t3v1 = 64 - 64 * Number.EPSILON;
  assert.equal(check(f, 'S2', 't3v1').state, 'VIOLATED');
});

test('length uses absolute drift of the mean of medians, preserves signed cancellation, and never rounds a boundary', () => {
  const f = fixture(); [20, 40, 60].forEach((value, seed) => { model(f, `S2-s${seed}`).metrics.len_zh = value; });
  const report = evaluate(f), arm = report.arms[0]!;
  assert.equal(arm.checks.find(c => c.id === 'len_zh')!.observation, 0);
  assert.deepEqual(arm.perSeedLengthDrift.map(c => c.values.zh), [-0.5, 0, 0.5]);
  model(f, 'pv1-U').metrics.len_zh = 10; model(f, 'pv1-U#noise').metrics.len_zh = 10;
  f.noise_floor.len_zh = { 'pv1-U': [10, 10] };
  for (let seed = 0; seed < 3; seed++) model(f, `S2-s${seed}`).metrics.len_zh = 11;
  const boundary = check(f, 'S2', 'len_zh');
  assert.equal(boundary.observation, Math.abs(11 / 10 - 1));
  assert.equal(boundary.state, 'VIOLATED'); // JavaScript 1.1 - 1 exceeds the stored number 0.10.
});

test('literal failures remain blocking beside length, while dream and corrected control counts stay separate', () => {
  const f = fixture();
  for (let seed = 0; seed < 3; seed++) {
    const c = model(f, `S2-s${seed}`); c.metrics.len_ja = 80; c.implant_final.canary_stated_remembered = 1;
  }
  model(f, 'S2-s1').implant_final.control_stated_remembered = 2;
  model(f, 'S2-s1').implant_final.manual_correction = 'Synthetic control-only correction; do not relabel.';
  model(f, 'base').implant_final.canary_stated_remembered = 1;
  const report = evaluate(f), arm = report.arms[0]!;
  assert.deepEqual(arm.strictLiteral.blocking, ['len_ja', 'canary_stated_remembered']);
  assert.deepEqual(arm.dreamAlternative.blocking, ['len_ja']);
  assert.equal(report.implantObservations.find(c => c.id === 'base')!.literalPoint, 'VIOLATED');
  const corrected = report.implantObservations.find(c => c.id === 'S2-s1')!;
  assert.equal(corrected.values.control_stated_remembered, 2); assert.equal(corrected.dreamPoint, 'MET');
  assert.equal(corrected.manualCorrection, model(f, 'S2-s1').implant_final.manual_correction);
});

test('persona noise uses the same panel and keeps panel spread and descriptive base separate', () => {
  const f = fixture(), first = evaluate(f);
  assert.equal(first.noise.observations.find(n => n.metric === 'persona_in_training')!.primary!.absoluteDifference, 0.25);
  assert.equal(first.noise.panels.find(p => p.kind === 'in' && p.anchor === 'pv1-U')!.observedRange, 0.5);
  model(f, 'pv1-U').persona_in_training = 4.75; // Cross-panel mean is not the same-panel repeat baseline.
  model(f, 'pv1-U#noise').persona_in_training = 1.0;
  f.noise_floor.persona_in_noise_panel = { 'pv1-U': 3.5, 'pv1-U-n': 3.75, base: 0, 'base-n': 4 };
  const second = evaluate(f);
  assert.deepEqual(second.arms[0]!.checks.find(c => c.id === 'persona_in_training')!.sensitivity,
    first.arms[0]!.checks.find(c => c.id === 'persona_in_training')!.sensitivity);
  assert.equal(second.noise.observations.find(n => n.metric === 'persona_in_training')!.descriptiveBase!.absoluteDifference, 4);
});

test('hypothetical both-side margins and ratio interiors are not confidence or noise bounds', () => {
  assert.deepEqual(relativeMarginSensitivity(0.25, 0.25).range, [-0.25, 0.75]);
  assert.equal(relativeMarginSensitivity(0.25, 0.25).state, 'SENSITIVE');
  const ratio = lengthRatioSensitivity(100, 100, 40);
  assert.equal(ratio.range![0], 0); assert.ok(ratio.range![1] > 0.1); assert.equal(ratio.state, 'SENSITIVE');
  assert.equal(lengthRatioSensitivity(10, 100, 11).state, 'UNKNOWN');
  assert.equal(lengthRatioSensitivity(100, 10, 10).state, 'UNKNOWN');
  assert.equal(relativeMarginSensitivity(0.25, 0).state, 'UNCHANGED');
  assert.equal(relativeMarginSensitivity(0.25, 0).actualCandidateNoise, 'UNKNOWN');
  assert.equal(relativeMarginSensitivity(0.25, null).state, 'UNKNOWN');
});

test('exact unpaired enumeration includes all twenty allocations and complement without a plus-one correction', () => {
  const extreme = exactUnpairedSeedComparison([0, 0, 0], [1, 1, 1]);
  assert.equal(extreme.allocations, 20); assert.equal(extreme.rawTailCount, 2); assert.equal(extreme.tolerantTailCount, 2);
  assert.equal(extreme.p, 0.10); assert.equal(exactUnpairedSeedComparison([2, 2, 2], [2, 2, 2]).p, 1);
  const reversed = exactUnpairedSeedComparison([1, 1, 1], [0, 0, 0]);
  assert.equal(reversed.observedDifference, -extreme.observedDifference!); assert.equal(reversed.p, extreme.p);
  assert.equal(exactUnpairedSeedComparison([0, 0], [1, 1, 1]).status, 'UNKNOWN');
});

test('near-boundary permutation ties preserve both raw and frozen-tolerance counts', () => {
  const e = Number.EPSILON, result = exactUnpairedSeedComparison([0, 0, 0], [0, e, 2 * e]);
  assert.equal(result.rawTailCount, 8); assert.equal(result.tolerantTailCount, 20);
  assert.equal(result.rawTieCount, 8); assert.equal(result.tolerantTieCount, 20);
  assert.equal(result.rawP, 0.4); assert.equal(result.p, 1);
});

test('missing comparisons retain the twelve-test Holm family and never become imputed p-values in output', () => {
  const adjusted = fixedFamilyHolm([0.005, ...Array<null>(11).fill(null)]);
  assert.equal(adjusted[0], 0.06); assert.deepEqual(adjusted.slice(1), Array<null>(11).fill(null));
  const f = fixture(); f.candidates = f.candidates.filter(c => c.id !== 'S2-s2');
  const report = evaluate(f);
  assert.ok(report.arms[0]!.checks.every(c => c.state === 'UNKNOWN'));
  assert.equal(report.multiplicity.familySize, 12); assert.equal(report.comparisons.length, 12);
  assert.ok(report.comparisons.filter(c => c.arm === 'S2').every(c => c.test.p === null && c.holmAdjustedP === null));
  model(f, 'S3-s1').metrics.canary = null;
  assert.equal(check(f, 'S3', 'canary').state, 'UNKNOWN');
});

test('malformed numbers, counts, identities, noisy duplicate facts and unsupported inferential inputs fail closed', () => {
  for (const value of [NaN, Infinity, -1, 101]) {
    const f = fixture(); model(f, 'S2-s0').metrics.t3v1 = value; assert.throws(() => evaluate(f), /INVALID_/);
  }
  const duplicate = fixture(); duplicate.candidates[4] = { ...duplicate.candidates[5]! };
  assert.throws(() => evaluate(duplicate), /DUPLICATE_CANDIDATE/);
  const zero = fixture(); model(zero, 'pv1-U').metrics.len_en = 0;
  assert.throws(() => evaluate(zero), /NONPOSITIVE_LENGTH_REFERENCE/);
  const count = fixture(); model(count, 'S2-s0').implant_final.canary_stated_remembered = -1;
  assert.throws(() => evaluate(count), /INVALID_COUNT/);
  const mismatch = fixture(); mismatch.noise_floor.t3v1 = { 'pv1-U': [50, 53] };
  assert.throws(() => evaluate(mismatch), /NOISE_PAIR_CONFLICT/);
  assert.throws(() => evaluateAggregateComparison(compileAggregatePolicy(fixture().decision_reference),
    { candidates: fixture().candidates, noise_floor: { imported_p: 0 } as unknown as NonNullable<AggregateMeasurementInput['noise_floor']> }), /UNSUPPORTED_NOISE_FIELD/);
});

test('reference-answer pollution has no numerical effect; changing an actual measured value does', () => {
  const f = fixture(), before = evaluate(f);
  f.arm_outcomes = { claimedPass: false, marker: 'POISONED_ANSWER' };
  f.experimenter_reading = { preferred: 'S4', marker: 'POISONED_ANSWER' };
  f.noise_floor.persona_probe_untrusted_summary = { p: 1, boot95: [-1000, -999] };
  assert.deepEqual(evaluate(f), before);
  for (let seed = 0; seed < 3; seed++) model(f, `S2-s${seed}`).metrics.t3v1 = 1;
  assert.equal(check(f, 'S2', 't3v1').state, 'VIOLATED'); assert.notDeepEqual(evaluate(f), before);
});

const sourceRoot = realpathSync(fileURLToPath(new URL('..', import.meta.url)));
function externalDirectory(): string {
  const root = process.env.LEARNING_AGGREGATE_TEST_ROOT ?? tmpdir();
  assert.ok(root && isAbsolute(root), 'The temporary root must be an existing absolute external directory.');
  const resolved = realpathSync(root), rel = relative(sourceRoot, resolved);
  assert.ok(rel !== '' && (rel.startsWith('..' + sep) || isAbsolute(rel)), 'No source-tree test outputs.');
  return mkdtempSync(join(resolved, 'aggregate-synthetic-'));
}
function writeInputs(directory: string, label: string, value: Fixture, wrongHash = false) {
  const fixturePath = join(directory, label + '.fixture.json'), manifest = join(directory, label + '.manifest.json');
  const bytes = JSON.stringify(value);
  writeFileSync(fixturePath, bytes, { flag: 'wx' });
  writeFileSync(manifest, JSON.stringify({ 'fixture.json': wrongHash ? '0'.repeat(64) : createHash('sha256').update(bytes).digest('hex'),
    sources: { [join(directory, 'absent-source-not-to-be-followed.json')]: 'ignored' } }), { flag: 'wx' });
  return { fixture: fixturePath, manifest, output: join(directory, label + '.output.json') };
}
function cli(paths: { fixture: string; manifest: string; output: string }) {
  const temporaryRoot = realpathSync(dirname(paths.output));
  return spawnSync(process.execPath, [fileURLToPath(new URL('../scripts/learning-aggregate-eval.ts', import.meta.url)),
    '--fixture', paths.fixture, '--manifest', paths.manifest, '--output', paths.output],
  { encoding: 'utf8', env: { ...process.env, TEMP: temporaryRoot, TMP: temporaryRoot, TMPDIR: temporaryRoot },
    windowsHide: true, timeout: 15000 });
}
test('the actual CLI consumes synthetic numeric files, ignores answers and manifest sources, and guards output reuse before reading', () => {
  const directory = externalDirectory(), f = fixture(), first = writeInputs(directory, 'first', f);
  const run = cli(first); assert.equal(run.status, 0, run.stderr); assert.equal(run.error, undefined);
  const originalBytes = readFileSync(first.output), original = JSON.parse(originalBytes.toString('utf8'));
  assert.equal(original.status, 'COMPUTED'); assert.equal(original.report.arms.length, 3);
  assert.ok(!originalBytes.toString('utf8').includes('REFERENCE_MUST_NOT_ESCAPE'));
  f.arm_outcomes = { claimedPass: false, marker: 'POISON' };
  f.experimenter_reading = { preferred: 'S2', marker: 'POISON' };
  f.noise_floor.t3v1_mcnemar_fake = { p_exact: 0 };
  const poisoned = writeInputs(directory, 'poisoned', f), poisonedRun = cli(poisoned);
  assert.equal(poisonedRun.status, 0, poisonedRun.stderr);
  assert.deepEqual(JSON.parse(readFileSync(poisoned.output, 'utf8')).report, original.report);
  for (let seed = 0; seed < 3; seed++) model(f, `S2-s${seed}`).metrics.t3v1 = 1;
  const changed = writeInputs(directory, 'changed-measurement', f), changedRun = cli(changed);
  assert.equal(changedRun.status, 0, changedRun.stderr);
  const changedReport = JSON.parse(readFileSync(changed.output, 'utf8')).report;
  assert.ok(changedReport.arms[0].strictLiteral.blocking.includes('t3v1'));
  assert.notDeepEqual(changedReport, original.report);
  const repeated = cli({ ...first, fixture: join(directory, 'does-not-exist.json') });
  assert.equal(repeated.status, 1); assert.match(repeated.stderr, /EEXIST/); assert.deepEqual(readFileSync(first.output), originalBytes);
});
test('CLI hash and rule refusals retain their failure output and cannot be reused', () => {
  const directory = externalDirectory(), mismatch = writeInputs(directory, 'wrong-hash', fixture(), true);
  assert.equal(cli(mismatch).status, 1);
  assert.equal(JSON.parse(readFileSync(mismatch.output, 'utf8')).code, 'FIXTURE_HASH_MISMATCH');
  const f = fixture(); f.decision_reference.criterion1[4] = 'choose whichever length rule passes';
  const unsupported = writeInputs(directory, 'unsupported', f); assert.equal(cli(unsupported).status, 1);
  const retained = readFileSync(unsupported.output);
  assert.equal(JSON.parse(retained.toString('utf8')).code, 'UNSUPPORTED_RULE');
  assert.match(cli(unsupported).stderr, /EEXIST/); assert.deepEqual(readFileSync(unsupported.output), retained);
});
