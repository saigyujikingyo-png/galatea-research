/** Explicit, finite cross-runtime check of a synthetic affect-network export.
 * This command neither trains nor activates a model and never starts a host. */
import { createHash } from 'node:crypto';
import { readFileSync, statSync, writeFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { createAffectNetwork, inspectAffectWeights, loadAffectWeights } from '../src/affect-network.ts';

const TOLERANCE = 2e-5;
const options = ['--manifest', '--weights', '--sha256', '--golden', '--report'] as const;
const args = process.argv.slice(2);
function refuse(message: string): never { throw new Error(message); }
function object(value: unknown, keys: readonly string[]): Record<string, unknown> {
  if (value === null || typeof value !== 'object' || Array.isArray(value)
    || Object.keys(value).length !== keys.length || Object.keys(value).some(key => !keys.includes(key))) {
    refuse('AFFECT_CHECK_INVALID_GOLDEN');
  }
  return value as Record<string, unknown>;
}
function bytes(path: string, limit: number): Buffer {
  const stat = statSync(path);
  if (!stat.isFile() || stat.size > limit) refuse('AFFECT_CHECK_FILE_LIMIT');
  const data = readFileSync(path);
  if (data.length > limit) refuse('AFFECT_CHECK_FILE_LIMIT');
  return data;
}
function hash(value: Uint8Array): string { return createHash('sha256').update(value).digest('hex'); }
function main(): void {
  if (args.length !== options.length * 2) refuse('AFFECT_CHECK_ARGUMENTS');
  const values = new Map<string, string>();
  for (let i = 0; i < args.length; i += 2) {
    const key = args[i]!, value = args[i + 1]!;
    if (!(options as readonly string[]).includes(key) || values.has(key) || !value) refuse('AFFECT_CHECK_ARGUMENTS');
    values.set(key, value);
  }
  const expected = values.get('--sha256')!;
  if (!/^[a-f0-9]{64}$/.test(expected)) refuse('AFFECT_CHECK_ARGUMENTS');
  const manifestBytes = bytes(resolve(values.get('--manifest')!), 4096);
  const weightBytes = bytes(resolve(values.get('--weights')!), 64 * 1024 * 1024);
  const goldenBytes = bytes(resolve(values.get('--golden')!), 4 * 1024 * 1024);
  const golden = object(JSON.parse(goldenBytes.toString('utf8')) as unknown, ['format', 'weightsSha256', 'frames']);
  if (golden.format !== 'affect-core-golden-v1' || golden.weightsSha256 !== expected
    || !Array.isArray(golden.frames) || golden.frames.length < 1 || golden.frames.length > 256) {
    refuse('AFFECT_CHECK_INVALID_GOLDEN');
  }
  const weights = loadAffectWeights(JSON.parse(manifestBytes.toString('utf8')) as unknown, weightBytes, expected);
  const identity = inspectAffectWeights(weights);
  const network = createAffectNetwork(weights);
  let maximumAbsoluteError = 0;
  const errors: Array<{ frame: number; maximumAbsoluteError: number }> = [];
  try {
    for (const [index, raw] of golden.frames.entries()) {
      const frame = object(raw, ['input', 'predictions']);
      if (!Array.isArray(frame.predictions) || frame.predictions.length !== 16
        || frame.predictions.some(value => typeof value !== 'number' || !Number.isFinite(value))) {
        refuse('AFFECT_CHECK_INVALID_GOLDEN');
      }
      const output = network.step(frame.input as Parameters<typeof network.step>[0]);
      if (output.status !== 'available') refuse('AFFECT_CHECK_FORWARD_UNAVAILABLE');
      let frameError = 0;
      for (let i = 0; i < 16; i++) frameError = Math.max(frameError, Math.abs(output.predictions[i]! - frame.predictions[i]));
      maximumAbsoluteError = Math.max(maximumAbsoluteError, frameError);
      errors.push({ frame: index, maximumAbsoluteError: frameError });
    }
  } finally { network.close(); }
  const passed = maximumAbsoluteError <= TOLERANCE;
  const report = {
    format: 'affect-core-cross-runtime-check-v1', qualification: 'SYNTHETIC_NUMERIC_CHECK_ONLY',
    status: passed ? 'PASS' : 'FAIL', modelDigest: expected, hiddenSize: identity.hiddenSize,
    parameterCount: identity.parameterCount, frames: errors.length, tolerance: TOLERANCE,
    maximumAbsoluteError, errors, manifestSha256: hash(manifestBytes), goldenSha256: hash(goldenBytes),
    nodeVersion: process.version, training: 'NOT_PERFORMED', activation: 'NOT_PERFORMED',
  };
  // A check cannot overwrite an earlier result. Runtime evidence stays at the explicit caller path.
  writeFileSync(resolve(values.get('--report')!), JSON.stringify(report, null, 2) + '\n', { flag: 'wx', mode: 0o600 });
  process.stdout.write(JSON.stringify({ status: report.status, frames: report.frames, maximumAbsoluteError, tolerance: TOLERANCE }) + '\n');
  if (!passed) process.exitCode = 1;
}
try { main(); }
catch (error) {
  // Do not publish file paths, private inputs, or the contents of malformed artifacts.
  const message = error instanceof Error && /^AFFECT_CHECK_[A-Z_]+$/.test(error.message)
    ? error.message : 'AFFECT_CHECK_FAILED';
  process.stderr.write(message + '\n'); process.exitCode = 1;
}
