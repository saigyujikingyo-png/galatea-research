import { createHash } from 'node:crypto';
import { mkdirSync, readFileSync, realpathSync, statSync, writeFileSync } from 'node:fs';
import { basename, dirname, isAbsolute, join, relative, resolve, sep } from 'node:path';
import { fileURLToPath } from 'node:url';
import { CLAIM_CLASSIFICATION_LIMITS, CLAIM_LABELS, scoreClaimClassifications } from '../../../src/claim-classification-metrics.ts';
import type { ClaimClassificationGold, ClaimClassificationPrediction } from '../../../src/claim-classification-metrics.ts';

const SOURCE_ROOT = resolve(dirname(fileURLToPath(import.meta.url)), '../../..');
const MAX_BYTES = 16 * 1024 * 1024;
const OPTIONS = ['--predictions', '--predictions-sha256', '--gold', '--gold-sha256', '--out'] as const;

function invalid(reason: string): never { throw new Error('TEMPORAL_BIAS_' + reason); }
function digest(value: unknown): string {
  if (typeof value !== 'string' || !/^[a-f0-9]{64}$/.test(value)) invalid('INVALID_SHA256');
  return value;
}
function sha256(bytes: Uint8Array): string { return createHash('sha256').update(bytes).digest('hex'); }
function localPath(path: string): string {
  if (!isAbsolute(path) || /^[/\\]{2}/.test(path)) invalid('LOCAL_ABSOLUTE_PATH_REQUIRED');
  return path;
}
function pinned(path: string, expected: string): string {
  digest(expected);
  const actual = localPath(realpathSync(localPath(path)));
  if (!statSync(actual).isFile() || statSync(actual).size > MAX_BYTES) invalid('INVALID_FILE');
  const bytes = readFileSync(actual);
  if (bytes.length > MAX_BYTES) invalid('FILE_LIMIT');
  if (sha256(bytes) !== expected) invalid('FILE_HASH_MISMATCH');
  const text = bytes.toString('utf8');
  if (!Buffer.from(text, 'utf8').equals(bytes)) invalid('INVALID_UTF8');
  return text;
}
function object(value: unknown): Record<string, unknown> {
  if (value === null || typeof value !== 'object' || Array.isArray(value)) invalid('INVALID_JSON_OBJECT');
  return value as Record<string, unknown>;
}
function jsonl(text: string, allowEmpty: boolean): unknown[] {
  if (text === '' && allowEmpty) return [];
  const lines = text.split('\n');
  if (lines.at(-1) === '') lines.pop();
  if (lines.length < 1 || lines.length > CLAIM_CLASSIFICATION_LIMITS.items) invalid('ROW_COUNT_LIMIT');
  return lines.map(line => {
    if (!line.trim()) invalid('BLANK_JSONL_ROW');
    return JSON.parse(line) as unknown;
  });
}
function identifier(value: unknown): string {
  if (typeof value !== 'string' || !value.trim() || value.length > CLAIM_CLASSIFICATION_LIMITS.identifierCodeUnits)
    invalid('INVALID_ITEM_ID');
  return value;
}
function outputDirectory(path: string): string {
  localPath(path);
  const absolute = resolve(path), parent = localPath(realpathSync(dirname(absolute)));
  const actual = join(parent, basename(absolute)), within = relative(SOURCE_ROOT, actual);
  if (actual.split(/[/\\]/).some(part => /^onedrive(?:\s|$)/i.test(part))
    || within === '' || (within !== '..' && !within.startsWith('..' + sep) && !isAbsolute(within)))
    invalid('OUTPUT_MUST_BE_OUTSIDE_SOURCE_AND_ONEDRIVE');
  mkdirSync(actual, { mode: 0o700 });
  return actual;
}
function write(directory: string, name: string, value: unknown): string {
  const bytes = Buffer.from(JSON.stringify(value) + '\n', 'utf8');
  writeFileSync(join(directory, name), bytes, { flag: 'wx', mode: 0o600 });
  return sha256(bytes);
}
function argumentsOf(argv: readonly string[]): Map<string, string> {
  if (argv.length !== OPTIONS.length * 2) invalid('INVALID_ARGUMENTS');
  const options = new Map<string, string>();
  for (let index = 0; index < argv.length; index += 2) {
    const key = argv[index]!, value = argv[index + 1]!;
    if (!(OPTIONS as readonly string[]).includes(key) || options.has(key) || !value) invalid('INVALID_ARGUMENTS');
    options.set(key, value);
  }
  return options;
}

/** Only a pinned-file adapter. R retains sole ownership of all scoring and bootstrap math. */
export function runTemporalBiasScore(argv: readonly string[]): { exitCode: number; summary: Record<string, unknown> } {
  const options = argumentsOf(argv), get = (key: string): string => options.get(key)!;

  // Complete prediction-byte verification and validation before opening any gold file.
  const predictionsSha256 = digest(get('--predictions-sha256'));
  const seen = new Set<string>();
  const prediction: ClaimClassificationPrediction[] = jsonl(pinned(get('--predictions'), predictionsSha256), true).map(raw => {
    const row = object(raw), keys = Object.keys(row);
    if (keys.length !== 2 || !Object.hasOwn(row, 'itemId') || !Object.hasOwn(row, 'label')) invalid('INVALID_PREDICTION_FIELDS');
    const itemId = identifier(row.itemId);
    if (seen.has(itemId)) invalid('DUPLICATE_PREDICTION_ID');
    seen.add(itemId);
    if (!(CLAIM_LABELS as readonly unknown[]).includes(row.label)) invalid('INVALID_PREDICTION_LABEL');
    return { itemId, label: row.label };
  });

  const goldSha256 = digest(get('--gold-sha256'));
  const gold: ClaimClassificationGold[] = jsonl(pinned(get('--gold'), goldSha256), false).map(raw => {
    const row = object(raw); // Original private metadata stays on the gold side of the boundary.
    const hasFact = Object.hasOwn(row, 'fact');
    if (hasFact && Object.hasOwn(row, 'factId') && row.fact !== row.factId) invalid('GOLD_FAMILY_CONFLICT');
    // No inferred item families, label rules, group rules or altered scoring.
    return { itemId: row.itemId, label: row.label, group: row.type,
      familyId: hasFact ? row.fact : row.factId, language: row.lang } as ClaimClassificationGold;
  });
  const metrics = scoreClaimClassifications({ gold, prediction });
  const directory = outputDirectory(get('--out'));
  const metricsSha256 = write(directory, 'metrics.json', metrics);
  const complete = metrics.status === 'SCORED' && metrics.overall.missing === 0 && metrics.overall.invalid === 0;
  const summary = { status: metrics.status, predictionsSha256, goldSha256, metricsSha256,
    items: gold.length, scored: prediction.length, completePredictions: complete,
    gates: metrics.status === 'SCORED' ? metrics.gates : null,
    refusal: metrics.status === 'REFUSED' ? metrics.reason : null };
  write(directory, 'score.json', summary);
  return { exitCode: metrics.status === 'REFUSED' ? 1 : complete && metrics.gates.decision === 'PASS' ? 0 : 2, summary };
}

if (process.argv[1] && resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
  try {
    const result = runTemporalBiasScore(process.argv.slice(2));
    console.log(JSON.stringify(result.summary));
    process.exitCode = result.exitCode;
  } catch (error) {
    const reason = error instanceof Error ? error.message : '';
    console.error(JSON.stringify({ status: 'REFUSED',
      reason: /^TEMPORAL_BIAS_[A-Z0-9_]+$/.test(reason) ? reason : 'IO_OR_INVALID_INPUT' }));
    process.exitCode = 1;
  }
}
