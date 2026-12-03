/** Explicit local numeric consumer. Never follows manifest.sources or invokes a model. */
import { createHash } from 'node:crypto';
import { closeSync, fstatSync, openSync, readFileSync, realpathSync, writeFileSync } from 'node:fs';
import { basename, dirname, isAbsolute, join, relative, resolve, sep } from 'node:path';
import { fileURLToPath } from 'node:url';
import { AGGREGATE_FIXTURE_FORMAT, AGGREGATE_NOISE_KEYS, AggregateComparisonError,
  compileAggregatePolicy, evaluateAggregateComparison } from '../src/learning-aggregate-comparison.ts';
import type { AggregateMeasurementInput } from '../src/learning-aggregate-comparison.ts';

const hash = (bytes: Uint8Array | string): string => createHash('sha256').update(bytes).digest('hex');
const fail = (code: string): never => { throw new AggregateComparisonError(code); };
const record = (value: unknown): Record<string, unknown> => {
  if (value === null || typeof value !== 'object' || Array.isArray(value)) return fail('INVALID_OBJECT');
  return value as Record<string, unknown>;
};
function readBounded(path: string): Buffer {
  const file = openSync(path, 'r');
  try {
    const stat = fstatSync(file);
    if (!stat.isFile() || stat.size > 1024 * 1024) fail('INPUT_SIZE_BOUND');
    const bytes = readFileSync(file);
    if (bytes.length > 1024 * 1024) fail('INPUT_SIZE_BOUND');
    return bytes;
  } finally { closeSync(file); }
}
function parse(bytes: Buffer): Record<string, unknown> {
  let parsed: unknown;
  try { parsed = JSON.parse(bytes.toString('utf8')) as unknown; } catch { return fail('INVALID_JSON'); }
  return record(parsed);
}
function externalOutput(path: string): string {
  if (!isAbsolute(path)) fail('ABSOLUTE_OUTPUT_REQUIRED');
  const output = join(realpathSync(dirname(resolve(path))), basename(resolve(path)));
  const source = realpathSync(fileURLToPath(new URL('..', import.meta.url))), rel = relative(source, output);
  if (rel === '' || !(rel.startsWith('..' + sep) || isAbsolute(rel))) fail('OUTPUT_INSIDE_SOURCE');
  return output;
}
const errorCode = (error: unknown): string => {
  if (error instanceof AggregateComparisonError) return error.code;
  const code = error !== null && typeof error === 'object' && 'code' in error ? error.code : null;
  return typeof code === 'string' && /^[A-Z_0-9]+$/.test(code) ? code : 'AGGREGATE_CONSUMER_ERROR';
};
export function runLearningAggregateEval(paths: Readonly<{ fixture: string; manifest: string; output: string }>) {
  if (!isAbsolute(paths.fixture) || !isAbsolute(paths.manifest)) fail('ABSOLUTE_INPUTS_REQUIRED');
  const output = externalOutput(paths.output);
  // Reserve the sole output BEFORE reading or computing; reuse fails without another consumption.
  // A failed attempt leaves its failure record here. No cleanup, fallback output, or retry.
  const destination = openSync(output, 'wx');
  let result: { format: string; status: string; fixtureSha256: string; manifestSha256: string; policySha256: string;
    hashMeaning: string; report: ReturnType<typeof evaluateAggregateComparison> } | null = null;
  let failed = false, failure: unknown;
  try {
    const fixtureBytes = readBounded(paths.fixture), manifestBytes = readBounded(paths.manifest);
    const manifest = parse(manifestBytes), digest = manifest['fixture.json'];
    if (typeof digest !== 'string' || !/^[a-f0-9]{64}$/.test(digest)) fail('INVALID_MANIFEST_DIGEST');
    const fixtureSha256 = hash(fixtureBytes);
    if (fixtureSha256 !== digest) fail('FIXTURE_HASH_MISMATCH');
    const fixture = parse(fixtureBytes);
    if (fixture.format !== AGGREGATE_FIXTURE_FORMAT) fail('UNSUPPORTED_FIXTURE_FORMAT');
    const reference = record(fixture.decision_reference);
    const policy = compileAggregatePolicy({ criterion1: reference.criterion1,
      comparison_arm: reference.comparison_arm, pre_sleep_model: reference.pre_sleep_model });
    const rawNoise = fixture.noise_floor == null ? {} : record(fixture.noise_floor);
    const noise: NonNullable<AggregateMeasurementInput['noise_floor']> = {};
    for (const key of AGGREGATE_NOISE_KEYS) if (Object.hasOwn(rawNoise, key)) noise[key] = rawNoise[key];
    // No arm_outcomes, experimenter_reading, p-values, confidence intervals, or prose is passed to the algorithm.
    const report = evaluateAggregateComparison(policy, { candidates: fixture.candidates, noise_floor: noise });
    result = { format: 'learning-aggregate-eval-v1', status: 'COMPUTED', fixtureSha256,
      manifestSha256: hash(manifestBytes), policySha256: hash(JSON.stringify(policy)),
      hashMeaning: 'BYTE_INTEGRITY_NOT_AUTHENTICATION', report };
  } catch (error) { failed = true; failure = error; }
  try {
    writeFileSync(destination, JSON.stringify(result ?? { format: 'learning-aggregate-eval-v1', status: 'FAILED',
      code: errorCode(failure), scope: 'DEVELOPMENT_AGGREGATE_ONLY', activation: 'NOT_PERFORMED', evidenceRetained: true }, null, 2) + '\n');
  } finally { closeSync(destination); }
  if (failed) throw failure;
  if (result === null) return fail('AGGREGATE_CONSUMER_ERROR');
  return result;
}
if (process.argv[1] && resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
  try {
    const args = process.argv.slice(2), options = new Map<string, string>();
    if (args.length !== 6) fail('USAGE_EXPECTS_FIXTURE_MANIFEST_OUTPUT');
    for (let i = 0; i < args.length; i += 2) {
      const key = args[i]!, value = args[i + 1]!;
      if (!['--fixture', '--manifest', '--output'].includes(key) || options.has(key)) fail('INVALID_ARGUMENT');
      options.set(key, value);
    }
    const output = options.get('--output')!;
    const result = runLearningAggregateEval({ fixture: options.get('--fixture')!, manifest: options.get('--manifest')!, output });
    process.stdout.write(JSON.stringify({ status: result.status, output, fixtureSha256: result.fixtureSha256 }) + '\n');
  } catch (error) { process.stderr.write(errorCode(error) + '\n'); process.exitCode = 1; }
}
