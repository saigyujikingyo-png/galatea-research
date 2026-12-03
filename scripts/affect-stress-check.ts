/** Finite AFF-STRESS feature-frame benchmark: production H576 network and shared private numeric outputs.
 * This does not start a native feature Host, authenticate sources/Body, train, score, or activate anything. */
import { createHash } from 'node:crypto';
import { closeSync, fstatSync, openSync, readSync, realpathSync, statSync, writeSync } from 'node:fs';
import { dirname, isAbsolute, join, relative, resolve, sep } from 'node:path';
import { fileURLToPath } from 'node:url';
import { createAffectNetwork, inspectAffectWeights, loadAffectWeights } from '../src/affect-network.ts';
import type { AffectFrame } from '../src/affect-network.ts';
import { advanceAffectOutput, AFFECT_OUTPUT_CENTER, AFFECT_OUTPUT_SLEW_POLICY, AFFECT_SHADOW_MAPPING,
  mapAffectOutputTarget } from '../src/affect-output-dynamics.ts';
import type { AffectOutputTarget } from '../src/affect-output-dynamics.ts';

const FLAGS = ['--artifact-dir', '--expected-sha256', '--input', '--output'] as const;
const NAMES = ['explorationTemperature', 'proactiveThreshold', 'restBias', 'verbosity', 'riskAversion',
  'affiliation', 'withdrawal'] as const;
const INPUT_LIMIT = 16 * 1024 * 1024, STEP_LIMIT = 32_768, TRAJECTORY_LIMIT = 256;
type Row = Readonly<{ trajectoryId: string; step: number; tMs: number;
  frame: Readonly<Omit<AffectFrame, 'elapsedMs'>> }>;
function refuse(code: string): never { throw new Error('AFFECT_STRESS_' + code); }
function check(condition: unknown, code: string): asserts condition { if (!condition) refuse(code); }
function object(value: unknown, required: readonly string[], optional: readonly string[] = []): Record<string, unknown> {
  check(value !== null && typeof value === 'object' && !Array.isArray(value), 'INPUT_FORMAT');
  const row = value as Record<string, unknown>, keys = Object.keys(row);
  check(required.every(key => Object.hasOwn(row, key)) && keys.every(key => required.includes(key) || optional.includes(key)), 'INPUT_FORMAT');
  return row;
}
function integer(value: unknown): number {
  check(typeof value === 'number' && Number.isSafeInteger(value) && value >= 0, 'INPUT_NUMBER'); return value;
}
function argumentsForCheck(): Map<string, string> {
  const args = process.argv.slice(2), result = new Map<string, string>();
  check(args.length === FLAGS.length * 2, 'ARGUMENTS');
  for (let i = 0; i < args.length; i += 2) {
    const key = args[i]!, value = args[i + 1]!;
    check((FLAGS as readonly string[]).includes(key) && !result.has(key) && value.length > 0 && !value.includes('\0'), 'ARGUMENTS');
    result.set(key, value);
  }
  check(/^[a-f0-9]{64}$/u.test(result.get('--expected-sha256')!), 'ARGUMENTS');
  for (const flag of ['--artifact-dir', '--input', '--output']) check(isAbsolute(result.get(flag)!), 'ABSOLUTE_PATH_REQUIRED');
  return result;
}
function bytes(path: string, maximum: number): Buffer {
  const fd = openSync(path, 'r');
  try {
    const metadata = fstatSync(fd);
    check(metadata.isFile() && metadata.size > 0 && metadata.size <= maximum, 'FILE_LIMIT');
    const data = Buffer.alloc(metadata.size + 1);
    let used = 0;
    while (used < data.length) {
      const count = readSync(fd, data, used, data.length - used, null);
      if (count === 0) break;
      used += count;
    }
    check(used === metadata.size && fstatSync(fd).size === metadata.size, 'FILE_CHANGED');
    return data.subarray(0, used);
  } finally { closeSync(fd); }
}
function utf8(data: Buffer): string {
  const text = data.toString('utf8');
  check(Buffer.from(text, 'utf8').equals(data) && !text.includes('\0'), 'FILE_ENCODING'); return text;
}
function inside(root: string, candidate: string): boolean {
  const path = relative(root, candidate);
  return path === '' || (path !== '..' && !path.startsWith('..' + sep) && !isAbsolute(path));
}
function cDrive(path: string): boolean {
  const local = path.replaceAll('/', '\\');
  const normal = local.startsWith('\\\\?\\') || local.startsWith('\\\\.\\') ? local.slice(4) : local;
  return normal.slice(0, 2).toLowerCase() === 'c:';
}
function outputPath(path: string): string {
  const declared = resolve(path), parent = realpathSync(dirname(declared));
  const source = realpathSync(fileURLToPath(new URL('../', import.meta.url)));
  check(statSync(parent).isDirectory() && !inside(source, parent)
    && !declared.toLowerCase().includes('onedrive') && !parent.toLowerCase().includes('onedrive'), 'OUTPUT_DIRECTORY');
  check(process.platform !== 'win32' || (!cDrive(declared) && !cDrive(parent)), 'C_DRIVE_OUTPUT_REFUSED');
  return declared;
}

/** Data adapter only. Optional segment is discarded without inspecting its value or including it in
 * the network/output system's inputs. All inference rows are label-free. */
export function parseAffectStressInput(data: Buffer): readonly Row[] {
  check(Buffer.isBuffer(data) && data.byteLength > 0 && data.byteLength <= INPUT_LIMIT, 'FILE_LIMIT');
  const lines = utf8(data).split(/\r?\n/u).filter(line => line.trim() !== '');
  check(lines.length > 0 && lines.length <= STEP_LIMIT, 'STEP_LIMIT');
  const rows: Row[] = [], seen = new Set<string>();
  let previous: Row | null = null;
  for (const line of lines) {
    check(Buffer.byteLength(line, 'utf8') <= 16_384, 'LINE_LIMIT');
    const row = object(JSON.parse(line) as unknown, ['trajectoryId', 'step', 'kind', 'tMs', 'values', 'mask', 'ageMs'], ['segment']);
    check(typeof row.trajectoryId === 'string' && /^[A-Za-z0-9_-]{1,80}$/u.test(row.trajectoryId), 'TRAJECTORY_ID');
    const trajectoryId = row.trajectoryId, step = integer(row.step), tMs = integer(row.tMs);
    check(row.kind === 'event' || row.kind === 'tick', 'INPUT_KIND');
    check(Array.isArray(row.values) && Array.isArray(row.mask) && Array.isArray(row.ageMs)
      && row.values.length === 16 && row.mask.length === 16 && row.ageMs.length === 16, 'INPUT_SHAPE');
    const values: number[] = [], mask: boolean[] = [], agesMs: number[] = [];
    for (let i = 0; i < 16; i++) {
      const value: unknown = row.values[i], present: unknown = row.mask[i];
      check(typeof present === 'boolean' && typeof value === 'number' && Number.isFinite(value)
        && value >= (i === 5 || i === 11 ? -1 : 0) && value <= 1 && (present || value === 0), 'INPUT_FEATURE');
      values.push(value); mask.push(present); agesMs.push(integer(row.ageMs[i]));
    }
    if (previous === null || previous.trajectoryId !== trajectoryId) {
      check(step === 0 && !seen.has(trajectoryId) && seen.size < TRAJECTORY_LIMIT, 'TRAJECTORY_ORDER');
      seen.add(trajectoryId);
    } else check(step === previous.step + 1 && tMs >= previous.tMs, 'STEP_ORDER');
    const captured: Row = Object.freeze({ trajectoryId, step, tMs, frame: Object.freeze({
      values: Object.freeze(values), mask: Object.freeze(mask), agesMs: Object.freeze(agesMs), event: row.kind === 'event',
    }) });
    rows.push(captured); previous = captured;
  }
  return Object.freeze(rows);
}
function vector(target: AffectOutputTarget): readonly number[] {
  const m = target.modulation;
  return Object.freeze([m.explorationTemperature, m.proactiveThreshold, m.restBias, m.verbosity, m.riskAversion,
    target.motives.affiliation, target.motives.withdrawal]);
}
function outputs(values: readonly number[]): Readonly<Record<typeof NAMES[number], number>> {
  check(values.length === NAMES.length && values.every(value => Number.isFinite(value) && value >= 0 && value <= 1), 'OUTPUT_NUMERIC');
  return Object.freeze(Object.fromEntries(NAMES.map((name, index) => [name, values[index]!])) as Record<typeof NAMES[number], number>);
}
function line(fd: number, value: unknown): void {
  const data = Buffer.from(JSON.stringify(value) + '\n', 'utf8');
  let offset = 0;
  while (offset < data.length) {
    const written = writeSync(fd, data, offset, data.length - offset, null);
    check(written > 0, 'OUTPUT_WRITE'); offset += written;
  }
}
function hash(data: Uint8Array): string { return createHash('sha256').update(data).digest('hex'); }

function main(): void {
  const args = argumentsForCheck(), expected = args.get('--expected-sha256')!;
  const directory = realpathSync(args.get('--artifact-dir')!);
  check(statSync(directory).isDirectory(), 'ARTIFACT_DIRECTORY');
  const manifest = bytes(join(directory, 'manifest.json'), 4_096), weightBytes = bytes(join(directory, 'weights.f32le'), 64 * 1024 * 1024);
  const weights = loadAffectWeights(JSON.parse(utf8(manifest)) as unknown, weightBytes, expected), identity = inspectAffectWeights(weights);
  check(identity.hiddenSize === 576 && identity.parameterCount === 1_091_536, 'EXPECTED_H576_EXPORT');
  const inputBytes = bytes(args.get('--input')!, INPUT_LIMIT), rows = parseAffectStressInput(inputBytes);
  const output = outputPath(args.get('--output')!);
  const fd = openSync(output, 'wx', 0o600); // Never replace evidence, even after an earlier partial failure.
  let network: ReturnType<typeof createAffectNetwork> | null = null;
  let trajectories = 0, completed = 0;
  try {
    network = createAffectNetwork(weights);
    const absent = Object.freeze(Array<boolean>(16).fill(false)), zero = Object.freeze(Array<number>(16).fill(0));
    const restPrediction = network.step({ values: zero, mask: absent, agesMs: zero, elapsedMs: 0, event: false });
    check(restPrediction.status === 'available', 'REST_UNAVAILABLE');
    // A zero latent has the learned output bias. Its mapped all-missing target is the declared no-input rest;
    // the first read's explicit engineering CENTER is different and is not falsely called model rest.
    const rest = outputs(vector(mapAffectOutputTarget(restPrediction.predictions, absent)));
    line(fd, { ranges: Object.fromEntries(NAMES.map(name => [name, [0, 1]])), rest });
    let previousRow: Row | null = null, smoothed = AFFECT_OUTPUT_CENTER, previousTarget: readonly number[] | null = null;
    for (const row of rows) {
      const first = previousRow?.trajectoryId !== row.trajectoryId;
      if (first) { network.reset(); smoothed = AFFECT_OUTPUT_CENTER; previousTarget = null; trajectories++; }
      const elapsedMs = first ? 0 : row.tMs - previousRow!.tMs;
      const prediction = network.step({ ...row.frame, elapsedMs });
      check(prediction.status === 'available' && prediction.modelDigest === expected, 'NETWORK_UNAVAILABLE');
      const target = vector(mapAffectOutputTarget(prediction.predictions, row.frame.mask));
      if (previousTarget !== null) smoothed = advanceAffectOutput(smoothed, previousTarget, elapsedMs);
      // Hold the newly observed target for the NEXT interval, exactly as the native smoother does.
      previousTarget = target; previousRow = row;
      line(fd, { trajectoryId: row.trajectoryId, step: row.step, outputs: outputs(smoothed) }); completed++;
    }
  } finally { network?.close(); closeSync(fd); }
  process.stdout.write(JSON.stringify({ format: 'affect-stress-numeric-run-v1', status: 'COMPLETED',
    qualification: 'PRODUCTION_NETWORK_AND_SHARED_NUMERIC_KERNEL_ONLY', modelSha256: identity.sha256,
    hiddenSize: identity.hiddenSize, parameterCount: identity.parameterCount, inputSha256: hash(inputBytes),
    trajectories, steps: completed, mapping: AFFECT_SHADOW_MAPPING.version, policy: AFFECT_OUTPUT_SLEW_POLICY.version,
    initialRead: 'EXPLICIT_ENGINEERING_CENTER', rest: 'ZERO_LATENT_ALL_MASKED_READOUT_TARGET',
    scoring: 'NOT_PERFORMED', nativeAuthority: 'NOT_EVALUATED', device: 'NOT_EVALUATED', training: 'NOT_PERFORMED', nodeVersion: process.version,
  }) + '\n');
}
const entry = process.argv[1] === undefined ? null : resolve(process.argv[1]);
const ownFile = fileURLToPath(import.meta.url);
if (entry !== null && (process.platform === 'win32' ? entry.toLowerCase() === ownFile.toLowerCase() : entry === ownFile)) {
  try { main(); }
  catch (error) {
    const code = error instanceof Error && /^AFFECT_STRESS_[A-Z_]+$/u.test(error.message) ? error.message : 'AFFECT_STRESS_FAILED';
    process.stderr.write(code + '\n'); process.exitCode = 1;
  }
}
