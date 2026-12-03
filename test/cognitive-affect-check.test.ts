import assert from 'node:assert/strict';
import { spawnSync } from 'node:child_process';
import { createHash } from 'node:crypto';
import { existsSync, mkdirSync, mkdtempSync, readFileSync, readdirSync, realpathSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { isAbsolute, join, relative, sep } from 'node:path';
import { test } from 'node:test';
import type { TestContext } from 'node:test';
import { fileURLToPath } from 'node:url';
import type { CognitiveAffectCheckReport } from '../scripts/cognitive-affect-check.ts';
import { AFFECT_FEATURE_SCHEMA } from '../src/affect-feature-contract.ts';
import { DECISION_OPTIONS } from '../src/cognitive-decision-codec.ts';
import { DECISION_FEATURES } from '../src/cognitive-decision-policy.ts';

// All artifacts are generated untrained H8. Positive tests spawn the exact public CLI,
// including both files and both independent pins per role. Nothing runs on import from the script.
// Root supplies an external test root and all three TEMP bindings; every result is retained.
const SOURCE = realpathSync(fileURLToPath(new URL('../', import.meta.url)));
const SCRIPT = fileURLToPath(new URL('../scripts/cognitive-affect-check.ts', import.meta.url));
const BODY = [20, 20, 80, 80, 40, 40, 0, 0, 100, 100, 60, 60, 30, 30, 70, 70];
const hash = (bytes: Uint8Array) => createHash('sha256').update(bytes).digest('hex');
function rootFor(t: TestContext): string {
  const parent = realpathSync(tmpdir()), local = relative(SOURCE, parent);
  assert(local === '..' || local.startsWith('..' + sep) || isAbsolute(local), 'TEMP_MUST_BE_OUTSIDE_SOURCE');
  assert(!parent.toLowerCase().includes('onedrive'));
  const same = (a: string, b: string) => process.platform === 'win32' ? a.toLowerCase() === b.toLowerCase() : a === b;
  for (const name of ['TEMP', 'TMP', 'TMPDIR']) {
    const value = process.env[name]; assert(value && isAbsolute(value)); assert(same(realpathSync(value), parent));
  }
  if (process.platform === 'win32') assert(/^d:\\/iu.test(parent.replace(/^\\\\\?\\/u, '')));
  const root = mkdtempSync(join(parent, 'cognitive-affect-cli-test-'));
  writeFileSync(join(root, 'INDEX.md'), 'Retained synthetic-untrained H8 public CLI success and refusal tests.\n', { flag: 'wx' });
  t.diagnostic('COGNITIVE_AFFECT_CHECK_TEMP_RETAINED: ' + root); return root;
}
function h8(root: string, name: string, variant: 'low' | 'high' = 'low') {
  const h = 8, bytes = Buffer.alloc(6176), bias = 3 * h * 48 + 3 * h * h;
  const tau = bias + 6 * h, output = tau + h, outputBias = output + 16 * h;
  const put = (index: number, value: number) => bytes.writeFloatLE(value, index * 4);
  // E's input-dependent fixture. Only heads 8/12 differ, preserving both original motive targets.
  put(2 * h * 48, 0.6); put(2 * h * 48 + 1, 0.3); put(2 * h * 48 + 4, 0.4);
  put((2 * h + 1) * 48 + 4, 0.9);
  for (let i = 0; i < h; i++) { put(bias + h + i, -2); put(tau + i, 3_600_000); }
  for (let i = 0; i < 16; i++) { put(output + i * h, 0.6); put(output + i * h + 1, 0.3); put(outputBias + i, 0.2); }
  put(outputBias + 8, variant === 'low' ? -3 : 3); put(outputBias + 12, variant === 'low' ? 3 : -3);
  const weightsSha256 = hash(bytes), manifestBytes = Buffer.from(JSON.stringify({ format: 'affect-leaky-gru-v1',
    featureSchema: AFFECT_FEATURE_SCHEMA, hiddenSize: 8, weightsSha256 }) + '\n');
  const weights = join(root, name + '.f32le'), manifest = join(root, name + '.json');
  writeFileSync(weights, bytes, { flag: 'wx' }); writeFileSync(manifest, manifestBytes, { flag: 'wx' });
  return { manifest, weights, manifestSha256: hash(manifestBytes), weightsSha256, bytes, manifestBytes };
}
type PublicArtifact = ReturnType<typeof h8>;
function argumentsFor(root: string, initial: PublicArtifact, trained: PublicArtifact, overrides: Record<string, string> = {}): string[] {
  const values: Record<string, string> = {};
  for (const [name, model] of [['initial', initial], ['trained', trained]] as const) {
    values['--' + name + '-manifest'] = model.manifest; values['--' + name + '-manifest-sha256'] = model.manifestSha256;
    values['--' + name + '-weights'] = model.weights; values['--' + name + '-weights-sha256'] = model.weightsSha256;
  }
  values['--expected-hidden-size'] = '8'; values['--report'] = join(root, 'report.json');
  return Object.entries({ ...values, ...overrides }).flatMap(([key, value]) => [key, value]);
}
function invoke(root: string, args: readonly string[], extraEnv: Record<string, string> = {}) {
  const child = spawnSync(process.execPath, [SCRIPT, ...args], { cwd: SOURCE, encoding: 'utf8', timeout: 60_000,
    maxBuffer: 2 * 1024 * 1024, windowsHide: true,
    env: { ...process.env, TEMP: root, TMP: root, TMPDIR: root, ...extraEnv } });
  assert.ifError(child.error); assert.equal(child.signal, null); return child;
}
const reportAt = (root: string) => JSON.parse(readFileSync(join(root, 'report.json'), 'utf8')) as CognitiveAffectCheckReport;
const nativeDirectories = (root: string) => readdirSync(root).filter(name => name.startsWith('cognitive-affect-check-'));
function assertCoordinates(actual: { delta: Readonly<Record<string, number>>; maximumAbsoluteDifference: number; tag: string }, expected: Record<string, number>) {
  assert.deepEqual(actual.delta, expected);
  const maximum = Math.max(...Object.values(expected).map(Math.abs));
  assert.equal(actual.maximumAbsoluteDifference, maximum); assert.equal(actual.tag, maximum > 1e-12 ? 'DIFFERENCE_OBSERVED' : 'NOT_OBSERVED');
}

test('public H8 CLI runs 32 original native steps with matched seeds, source ages, masks and retained MODEL_ONLY motives', t => {
  const root = rootFor(t), initial = h8(root, 'initial', 'low'), trained = h8(root, 'trained', 'high');
  const child = invoke(root, argumentsFor(root, initial, trained)); assert.equal(child.status, 0, child.stderr + child.stdout);
  const report = reportAt(root); assert.deepEqual(JSON.parse(child.stdout), report);
  assert.equal(report.status, 'PASS'); assert.equal(report.failure, null); assert.deepEqual(report.cleanupFailures, []);
  assert.equal(report.expectedHiddenSize, 8); assert.equal(report.qualification, 'SYNTHETIC_NATIVE_MECHANISM_ONLY');
  assert.deepEqual(report.mechanism, { expectedSteps: 32, completedSteps: 32, matchedSeedPairs: 16 });
  assert.equal(report.protocol.quality, 'NOT_EVALUATED'); assert.equal(report.protocol.execution, 'NOT_CONNECTED');
  assert.match(report.protocol.modelOnly, /RETAINS_ORIGINAL_MOTIVE_UTILITIES/);
  assert.match(report.protocol.motives, /DERIVED_FROM_ORIGINAL_UTILITIES/);
  for (const [name, model, startMono, startWall] of [['initial', initial, 1000, 100_000], ['trained', trained, 33_000, 132_000]] as const) {
    const audit = report.artifacts[name]; assert(audit); assert.equal(audit.hiddenSize, 8); assert.equal(audit.parameterCount, 1544);
    assert.equal(audit.manifestSha256, model.manifestSha256); assert.equal(audit.weightsSha256, model.weightsSha256);
    const rows = report.rows[name]; assert.equal(rows.length, 16);
    for (const [step, row] of rows.entries()) {
      assert.equal(row.step, step); assert.equal(row.bodyInput, BODY[step]); assert.equal(row.elapsedMs, 2000 * step);
      assert.equal(row.monotonicMs, startMono + 2000 * step); assert.equal(row.wallMs, startWall + 2000 * step);
      assert.equal(row.memoryAgeMs, 2000 * step); assert.equal(row.memoryExpiresAtWallMs, startWall + 60_000);
      assert.equal(row.selectedCount, 2); assert.equal(row.poolLimit, 4); assert.equal(row.featureValues[4], 0.5);
      assert.equal(row.consumedRootsAndChannels, 2); assert.equal(row.consumedBodySequence, step + 1);
      assert.deepEqual(row.featureMask, Array.from({ length: 16 }, (_, i) => [0, 1, 4].includes(i)));
      assert.equal(row.seed, report.rows.initial[step]!.seed);
      const origin = report.rows.initial[0]!.source;
      assert.deepEqual(row.source.run, origin.run); assert.equal(row.source.run.artifactId, null); assert(row.source.run.id.length > 0);
      assert.deepEqual(row.source.selectedRefs, origin.selectedRefs); assert.equal(row.source.selectedRefs.length, 2);
      assert.deepEqual(row.source.rootRefs, origin.rootRefs); assert.equal(row.source.rootRefs.length, 2);
      assert.equal(row.source.nativeCapturedAtWallMs, row.wallMs);
      assert.equal(row.source.body.sequence, step + 1); assert.equal(row.source.body.capturedAtMonotonicMs, row.monotonicMs);
      assert.equal(row.source.body.binding.clockDomain, 'synthetic-cognitive-affect-monotonic');
      assert.equal(row.source.body.binding.deviceId, 'synthetic-device'); assert(row.source.body.binding.sourceEpoch.length > 0);
      assert.deepEqual(row.source.body.binding, rows[0]!.source.body.binding);
      assert.deepEqual(row.source.policy, { sameHostObject: true, modelDigest: model.weightsSha256,
        stateGeneration: row.stateGeneration, asOfMonotonicMs: row.monotonicMs });
      assert.equal(row.source.affectCurrent, true); assert.equal(row.source.affectTimeCurrent, true);
      assert.equal(row.nativeSelection.draw, row.modelOnlySelection.draw);
      assert.equal(row.motivesFromUtilities.affiliation, (row.utilities.SPEAK + 1) / 2);
      assert.equal(row.motivesFromUtilities.withdrawal, (row.utilities.REST + 1) / 2);
      assert.deepEqual(row.actualMask, row.requestedMask);
      assert.equal(row.parameterEffect.direction, 'MODEL_ONLY_MINUS_FIXED');
      assertCoordinates(row.parameterEffect.probabilities, Object.fromEntries(DECISION_OPTIONS.map(key =>
        [key, row.modelOnlySelection.probabilities[key] - row.nativeSelection.probabilities[key]])));
      assertCoordinates(row.parameterEffect.biases, Object.fromEntries(DECISION_OPTIONS.map(key =>
        [key, row.modelOnlySelection.biases[key] - row.nativeSelection.biases[key]])));
      assert.equal(row.parameterEffect.temperature.delta, row.modelOnlySelection.temperature - row.nativeSelection.temperature);
      assert.equal(row.parameterEffect.maximumAbsoluteDifference, Math.max(row.parameterEffect.probabilities.maximumAbsoluteDifference,
        row.parameterEffect.biases.maximumAbsoluteDifference, Math.abs(row.parameterEffect.temperature.delta)));
      for (const option of DECISION_OPTIONS) {
        assert.equal(row.modelOnlySelection.biases[option], 0.25 * row.utilities[option]);
        const allowed = option !== 'ACT' && (step < 12 || (option !== 'SPEAK' && option !== 'ASK'));
        assert.equal(row.actualMask[option], allowed);
        if (!allowed) for (const selection of [row.nativeSelection, row.modelOnlySelection]) {
          assert.equal(selection.probabilities[option], 0); assert.notEqual(selection.selectedOption, option);
        }
      }
    }
    assert.deepEqual(rows[0]!.motivesFromUtilities, { affiliation: 0.5, withdrawal: 0.5 });
    assert.notDeepEqual(rows[0]!.rawPredictions, rows[3]!.rawPredictions, 'native Body changes reach the recurrent model');
  }
  assert.notEqual(report.rows.initial[0]!.source.body.binding.ownerEpoch, report.rows.trained[0]!.source.body.binding.ownerEpoch);
  assert.notEqual(report.rows.initial[0]!.source.body.binding.sourceEpoch, report.rows.trained[0]!.source.body.binding.sourceEpoch);
  assert(report.comparison); assert.equal(report.comparison.rawPredictions.tag, 'DIFFERENCE_OBSERVED');
  assert.equal(report.comparison.modulation.tag, 'DIFFERENCE_OBSERVED');
  assert.equal(report.comparison.nativeProbabilities.tag, 'DIFFERENCE_OBSERVED');
  assert.equal(report.comparison.utilities.tag, 'NOT_OBSERVED');
  assert.equal(report.comparison.modelOnlyProbabilities.tag, 'NOT_OBSERVED');
  assert.equal(report.comparison.motives.tag, 'NOT_OBSERVED'); assert.equal(report.comparison.direction, 'TRAINED_MINUS_INITIAL');
  assert.equal(report.comparison.steps.length, 16);
  for (const [step, comparison] of report.comparison.steps.entries()) {
    assert.equal(comparison.step, step); const left = report.rows.initial[step]!, right = report.rows.trained[step]!;
    assertCoordinates(comparison.coordinates.rawPredictions, Object.fromEntries(left.rawPredictions.map((v, i) => [String(i), right.rawPredictions[i]! - v])));
    assertCoordinates(comparison.coordinates.modulation, Object.fromEntries(DECISION_FEATURES.map(key => [key, right.modulation[key] - left.modulation[key]])));
    assertCoordinates(comparison.coordinates.motives, { affiliation: right.motivesFromUtilities.affiliation - left.motivesFromUtilities.affiliation,
      withdrawal: right.motivesFromUtilities.withdrawal - left.motivesFromUtilities.withdrawal });
    assertCoordinates(comparison.coordinates.utilities, Object.fromEntries(DECISION_OPTIONS.map(key => [key, right.utilities[key] - left.utilities[key]])));
    assertCoordinates(comparison.coordinates.nativeProbabilities, Object.fromEntries(DECISION_OPTIONS.map(key =>
      [key, right.nativeSelection.probabilities[key] - left.nativeSelection.probabilities[key]])));
    assertCoordinates(comparison.coordinates.modelOnlyProbabilities, Object.fromEntries(DECISION_OPTIONS.map(key =>
      [key, right.modelOnlySelection.probabilities[key] - left.modelOnlySelection.probabilities[key]])));
  }
  const comparisonReport: NonNullable<CognitiveAffectCheckReport['comparison']> = report.comparison;
  for (const key of ['rawPredictions', 'modulation', 'motives', 'utilities', 'nativeProbabilities', 'modelOnlyProbabilities'] as const) {
    const maxima: Readonly<Record<string, number>> = comparisonReport[key].maximumAbsoluteByCoordinate;
    const coordinates: readonly string[] = Object.keys(maxima);
    for (const coordinate of coordinates) {
      const expected: number = Math.max(...comparisonReport.steps.map((row): number => Math.abs(row.coordinates[key].delta[coordinate]!)));
      const actual: number | undefined = maxima[coordinate];
      assert.equal(actual, expected);
    }
  }
  assert.equal(nativeDirectories(root).length, 1);
  const serialized = JSON.stringify(report);
  for (const secret of ['SYNTHETIC_SOURCE_TEXT_', 'Synthetic public candidate.', 'storageDEK', root, initial.manifest])
    assert(!serialized.includes(secret), 'no source text, candidate payload, key or absolute path in report');
});

test('identical public artifacts pass all mechanisms with NOT_OBSERVED and fresh state at translated times', t => {
  const root = rootFor(t), model = h8(root, 'same');
  const child = invoke(root, argumentsFor(root, model, model)); assert.equal(child.status, 0, child.stderr + child.stdout);
  const report = reportAt(root); assert.equal(report.status, 'PASS'); assert(report.comparison);
  for (const value of [report.comparison.rawPredictions, report.comparison.modulation, report.comparison.motives, report.comparison.utilities,
    report.comparison.nativeProbabilities, report.comparison.modelOnlyProbabilities]) {
    assert.equal(value.maximumAbsoluteDifference, 0); assert.equal(value.tag, 'NOT_OBSERVED');
    assert(Object.values(value.maximumAbsoluteByCoordinate).every(n => n === 0));
  }
  assert.equal(report.comparison.maximumAbsoluteDifference, 0); assert.equal(report.comparison.tag, 'NOT_OBSERVED');
  assert.equal(report.comparison.selectedOptionChanges, 0);
});

for (const arm of ['initial', 'trained'] as const) for (const part of ['manifest', 'weights'] as const) {
  test('public CLI refuses the independent ' + arm + ' ' + part + ' digest before native state', t => {
    const root = rootFor(t), initial = h8(root, 'initial'), trained = h8(root, 'trained', 'high');
    const child = invoke(root, argumentsFor(root, initial, trained, { ['--' + arm + '-' + part + '-sha256']: '0'.repeat(64) }));
    assert.equal(child.status, 1); const report = reportAt(root);
    assert.equal(report.status, 'FAIL'); assert.equal(report.failure, 'COGNITIVE_AFFECT_CHECK_' + part.toUpperCase() + '_SHA256_MISMATCH');
    assert.equal(report.mechanism.completedSteps, 0); assert.deepEqual(nativeDirectories(root), []);
  });
}

test('manifest pins cover exact bytes and weights pins cover changed bytes, independently of JSON meaning', t => {
  const root = rootFor(t), model = h8(root, 'original');
  const spaced = join(root, 'spaced.json'); writeFileSync(spaced, Buffer.concat([model.manifestBytes, Buffer.from(' ')]), { flag: 'wx' });
  const changed = join(root, 'changed.f32le'), bytes = Buffer.from(model.bytes); bytes[0] = bytes[0]! ^ 1;
  writeFileSync(changed, bytes, { flag: 'wx' });
  for (const [part, file] of [['manifest', spaced], ['weights', changed]] as const) {
    const output = join(root, part + '-rejected.json');
    const child = invoke(root, argumentsFor(root, model, model, { ['--initial-' + part]: file, '--report': output }));
    assert.equal(child.status, 1);
    const report = JSON.parse(readFileSync(output, 'utf8')) as CognitiveAffectCheckReport;
    assert.equal(report.failure, 'COGNITIVE_AFFECT_CHECK_' + part.toUpperCase() + '_SHA256_MISMATCH');
    assert.equal(report.mechanism.completedSteps, 0);
  }
  assert.deepEqual(nativeDirectories(root), []);
});

test('declared H576 never accepts an H8 artifact and manifest membership is still checked by the original loader', t => {
  const root = rootFor(t), model = h8(root, 'h8');
  const child = invoke(root, argumentsFor(root, model, model, { '--expected-hidden-size': '576' }));
  assert.equal(child.status, 1); assert.equal(reportAt(root).failure, 'COGNITIVE_AFFECT_CHECK_MODEL_SHAPE');
  const manifest = JSON.parse(model.manifestBytes.toString('utf8')) as Record<string, unknown>;
  const invalid = Buffer.from(JSON.stringify({ ...manifest, weightsSha256: '0'.repeat(64) }));
  const file = join(root, 'wrong-member.json'); writeFileSync(file, invalid, { flag: 'wx' });
  const output = join(root, 'wrong-member-report.json');
  const other = invoke(root, argumentsFor(root, model, model, { '--initial-manifest': file,
    '--initial-manifest-sha256': hash(invalid), '--report': output }));
  assert.equal(other.status, 1);
  const report = JSON.parse(readFileSync(output, 'utf8')) as CognitiveAffectCheckReport;
  assert.equal(report.status, 'FAIL'); assert.equal(report.mechanism.completedSteps, 0); assert.deepEqual(nativeDirectories(root), []);
});

for (const malformed of ['missing', 'duplicate', 'unknown', 'hidden', 'digest'] as const) {
  test('public CLI refuses ' + malformed + ' arguments without output or native state', t => {
    const root = rootFor(t), model = h8(root, 'h8'); let args = argumentsFor(root, model, model);
    if (malformed === 'missing') args = args.slice(2);
    if (malformed === 'duplicate') args[0] = '--trained-manifest';
    if (malformed === 'unknown') args[0] = '--artifact';
    if (malformed === 'hidden') args[args.indexOf('--expected-hidden-size') + 1] = '16';
    if (malformed === 'digest') args[args.indexOf('--initial-manifest-sha256') + 1] = 'A'.repeat(64);
    const child = invoke(root, args); assert.equal(child.status, 1); assert.match(child.stderr, /COGNITIVE_AFFECT_CHECK_ARGUMENTS/);
    assert(!existsSync(join(root, 'report.json'))); assert.deepEqual(nativeDirectories(root), []);
  });
}

test('NEW report reservation preserves an existing failed result and prevents native creation', t => {
  const root = rootFor(t), model = h8(root, 'h8'), sentinel = Buffer.from('RETAINED_PREVIOUS_FAILURE\n');
  writeFileSync(join(root, 'report.json'), sentinel, { flag: 'wx' });
  const child = invoke(root, argumentsFor(root, model, model));
  assert.equal(child.status, 1); assert.match(child.stderr, /COGNITIVE_AFFECT_CHECK_NEW_REPORT_REQUIRED/);
  assert.deepEqual(readFileSync(join(root, 'report.json')), sentinel); assert.deepEqual(nativeDirectories(root), []);
});

test('TEMP binding mismatch refuses before reserving output', t => {
  const root = rootFor(t), model = h8(root, 'h8'), other = join(root, 'other-temp'); mkdirSync(other);
  const child = invoke(root, argumentsFor(root, model, model), { TMPDIR: other });
  assert.equal(child.status, 1); assert.match(child.stderr, /COGNITIVE_AFFECT_CHECK_TEMP_BINDINGS_MISMATCH/);
  assert(!existsSync(join(root, 'report.json'))); assert.deepEqual(nativeDirectories(root), []);
});

test('source-tree artifact paths and oversized manifests refuse without native creation', t => {
  const root = rootFor(t), model = h8(root, 'h8');
  const child = invoke(root, argumentsFor(root, model, model, { '--initial-manifest': join(SOURCE, 'package.json') }));
  assert.equal(child.status, 1); assert.equal(reportAt(root).failure, 'COGNITIVE_AFFECT_CHECK_EXTERNAL_PATH_REQUIRED');
  const huge = join(root, 'oversize.json'), output = join(root, 'oversize-report.json');
  writeFileSync(huge, Buffer.alloc(4097, 32), { flag: 'wx' });
  const other = invoke(root, argumentsFor(root, model, model, { '--initial-manifest': huge, '--report': output }));
  assert.equal(other.status, 1);
  const report = JSON.parse(readFileSync(output, 'utf8')) as CognitiveAffectCheckReport;
  assert.equal(report.failure, 'COGNITIVE_AFFECT_CHECK_FILE_LIMIT'); assert.deepEqual(nativeDirectories(root), []);
});
