import { mkdirSync, readFileSync, realpathSync, statSync, writeFileSync } from 'node:fs';
import { basename, dirname, isAbsolute, join, relative, resolve, sep } from 'node:path';
import { fileURLToPath } from 'node:url';
import { CLAIM_TASK_POLICY, claimTaskPolicyForVersion, claimTaskSha256, consumeClaimNliTasks, prepareClaimNliTasks,
  validatePreparedClaimNliTasks } from '../src/claim-task-evaluation.ts';
import type { ClaimClassLabel, ClaimClassificationGold, ClaimClassificationPrediction } from '../src/claim-classification-metrics.ts';

const SOURCE_ROOT = dirname(dirname(fileURLToPath(import.meta.url)));
const SOURCE_FILE_BYTES = 16 * 1024 * 1024;
// Prepared data repeats the input/pairs plus member bindings. Check its exact serialized size before writing.
// A <=16 MiB worker input becomes at most two copies of its pair strings plus <4 KiB/row of fixed
// worker metadata (217 rows); the 64 MiB score ceiling covers that expansion without an unbounded read.
const DERIVED_FILE_BYTES = 64 * 1024 * 1024;
const LABELS: readonly string[] = ['entails', 'contradicts', 'neutral'];
function invalid(code: string): never { throw new Error('CLAIM_TASK_' + code); }
function hash(value: unknown): string {
  if (typeof value !== 'string' || !/^[a-f0-9]{64}$/.test(value)) invalid('INVALID_SHA256');
  return value;
}
function object(value: unknown): Record<string, unknown> {
  if (value === null || typeof value !== 'object' || Array.isArray(value)) invalid('INVALID_JSON_OBJECT');
  return value as Record<string, unknown>;
}
function fields(value: unknown, keys: readonly string[]): Record<string, unknown> {
  const row = object(value), names = Object.keys(row);
  if (names.length !== keys.length || names.some(key => !keys.includes(key))) invalid('INVALID_FIELDS');
  return row;
}
function pinned(path: string, digest: string, maximum = SOURCE_FILE_BYTES): string {
  hash(digest);
  if (!isAbsolute(path) || /^[/\\]{2}/.test(path) || statSync(path).size > maximum) invalid('INVALID_FILE');
  const bytes = readFileSync(path);
  if (bytes.length > maximum) invalid('FILE_LIMIT');
  const content = bytes.toString('utf8');
  if (!Buffer.from(content, 'utf8').equals(bytes)) invalid('INVALID_UTF8');
  if (claimTaskSha256(content) !== digest) invalid('FILE_HASH_MISMATCH');
  return content;
}
function jsonl(content: string): unknown[] {
  const lines = content.split('\n');
  if (lines.at(-1) === '') lines.pop();
  if (lines.length > CLAIM_TASK_POLICY.maxItems) invalid('ITEM_LIMIT');
  return lines.map(line => {
    if (!line.trim()) invalid('BLANK_JSONL_ROW');
    return JSON.parse(line) as unknown;
  });
}
const json = (value: unknown): string => JSON.stringify(value) + '\n';
const lines = (value: readonly unknown[]): string => value.map(row => JSON.stringify(row) + '\n').join('');
function outputDirectory(path: string): string {
  if (!isAbsolute(path) || /^[/\\]{2}/.test(path)) invalid('INVALID_OUTPUT_DIRECTORY');
  const absolute = resolve(path), parent = realpathSync(dirname(absolute));
  const actual = join(parent, basename(absolute));
  const within = relative(SOURCE_ROOT, actual);
  if (actual.split(/[/\\]/).some(part => /^onedrive(?:\s|$)/i.test(part))
    || within === '' || (within !== '..' && !within.startsWith('..' + sep) && !isAbsolute(within))) invalid('OUTPUT_MUST_BE_OUTSIDE_SOURCE');
  mkdirSync(actual, { mode: 0o700 }); // Fresh directory only; retain partial results, never overwrite/resume.
  return actual;
}
function write(directory: string, name: string, content: string): string {
  writeFileSync(join(directory, name), content, { encoding: 'utf8', flag: 'wx', mode: 0o600 });
  return claimTaskSha256(content);
}
function argumentsOf(argv: readonly string[]) {
  const stage = argv[0];
  const required = stage === 'prepare' ? ['--input', '--input-sha256', '--expected-items', '--out']
    : stage === 'consume' ? ['--prepared', '--prepared-sha256', '--scores', '--scores-sha256', '--worker-report', '--worker-report-sha256', '--out']
      : stage === 'score' ? ['--freeze', '--freeze-sha256', '--predictions', '--gold', '--gold-sha256', '--out'] : null;
  if (required === null || (argv.length - 1) % 2 !== 0) invalid('INVALID_ARGUMENTS');
  const allowed = stage === 'prepare' ? [...required, '--policy'] : [...required, '--expected-adapter-sha256'];
  const options = new Map<string, string>();
  for (let index = 1; index < argv.length; index += 2) {
    const key = argv[index]!, value = argv[index + 1]!;
    if (!allowed.includes(key) || options.has(key) || !value) invalid('INVALID_ARGUMENTS');
    options.set(key, value);
  }
  if (!required.every(key => options.has(key))) invalid('INVALID_ARGUMENTS');
  return { stage, get: (key: string): string => options.get(key)! };
}
function samePolicy(value: unknown): void {
  const row = fields(value, Object.keys(CLAIM_TASK_POLICY));
  const policy = claimTaskPolicyForVersion(row.version);
  if (Object.entries(policy).some(([key, value]) => row[key] !== value)) invalid('POLICY_MISMATCH');
}

/** No model process is started here. Root separately owns the original worker's bounded real run. */
export async function runClaimTaskEval(argv: readonly string[]): Promise<Readonly<{ exitCode: number; summary: unknown }>> {
  const { stage, get } = argumentsOf(argv);
  if (stage === 'prepare') {
    const expectedText = get('--expected-items'), expected = Number(expectedText);
    if (!/^[1-9][0-9]*$/.test(expectedText) || expected > CLAIM_TASK_POLICY.maxItems) invalid('INVALID_EXPECTED_ITEMS');
    const inputSha256 = hash(get('--input-sha256'));
    const prepared = prepareClaimNliTasks(jsonl(pinned(get('--input'), inputSha256)), get('--policy'));
    if (prepared.items.length !== expected) invalid('ITEM_COUNT_MISMATCH');
    const preparedJson = json(prepared), pairsJson = lines(prepared.requests);
    if (Buffer.byteLength(preparedJson, 'utf8') > DERIVED_FILE_BYTES) invalid('PREPARED_FILE_LIMIT');
    if (Buffer.byteLength(pairsJson, 'utf8') > SOURCE_FILE_BYTES) invalid('WORKER_INPUT_LIMIT');
    const directory = outputDirectory(get('--out'));
    const preparedSha256 = write(directory, 'prepared.json', preparedJson);
    const pairsSha256 = write(directory, 'pairs.jsonl', pairsJson);
    const summary = { status: 'PREPARED', policy: prepared.policy, expectedItems: expected,
      inputSha256, preparedSha256, pairsSha256 };
    write(directory, 'prepare.json', json(summary));
    return { exitCode: 0, summary };
  }
  if (stage === 'consume') {
    const expectedAdapterSha256 = get('--expected-adapter-sha256') === undefined ? undefined : hash(get('--expected-adapter-sha256'));
    const preparedSha256 = hash(get('--prepared-sha256')), scoresSha256 = hash(get('--scores-sha256'));
    const workerReportSha256 = hash(get('--worker-report-sha256'));
    const prepared = validatePreparedClaimNliTasks(JSON.parse(pinned(get('--prepared'), preparedSha256, DERIVED_FILE_BYTES)));
    const scores = jsonl(pinned(get('--scores'), scoresSha256, DERIVED_FILE_BYTES));
    const workerReport: unknown = JSON.parse(pinned(get('--worker-report'), workerReportSha256));
    const result = consumeClaimNliTasks(prepared, scores, workerReport, expectedAdapterSha256);
    const directory = outputDirectory(get('--out'));
    const predictionsSha256 = write(directory, 'predictions.jsonl', lines(result.prediction));
    const assessmentSha256 = write(directory, 'assessment.json', json(result));
    const frozen = { version: 'CLAIM_TASK_PREDICTIONS/1', stage: 'PREDICTIONS_FROZEN', policy: result.policy,
      preparedSha256, scoresSha256, workerReportSha256, predictionsSha256, assessmentSha256,
      consumptionStatus: result.status, modelKey: result.modelKey,
      items: prepared.items.map(item => ({ itemId: item.itemId, language: item.lang })),
      scored: result.prediction.length, unavailable: result.items.length - result.prediction.length,
      ...(expectedAdapterSha256 === undefined ? {} : { adapterSha256: expectedAdapterSha256 }) };
    const freezeSha256 = write(directory, 'freeze.json', json(frozen));
    return { exitCode: result.status === 'COMPLETE' ? 0 : 2,
      summary: { status: result.status, items: result.items.length, scored: result.prediction.length,
        unavailable: result.items.length - result.prediction.length, predictionsSha256, assessmentSha256, freezeSha256 } };
  }

  // Validate a caller-pinned freeze and exact prediction bytes before opening any gold file.
  const freezeSha256 = hash(get('--freeze-sha256'));
  const expectedAdapterSha256 = get('--expected-adapter-sha256') === undefined ? undefined : hash(get('--expected-adapter-sha256'));
  const frozen = fields(JSON.parse(pinned(get('--freeze'), freezeSha256)), ['version', 'stage', 'policy', 'preparedSha256',
    'scoresSha256', 'workerReportSha256', 'predictionsSha256', 'assessmentSha256', 'consumptionStatus', 'modelKey', 'items', 'scored', 'unavailable',
    ...(expectedAdapterSha256 === undefined ? [] : ['adapterSha256'])]);
  if (frozen.version !== 'CLAIM_TASK_PREDICTIONS/1' || frozen.stage !== 'PREDICTIONS_FROZEN') invalid('FREEZE_REQUIRED');
  samePolicy(frozen.policy);
  if (expectedAdapterSha256 === undefined && typeof frozen.modelKey === 'string' && frozen.modelKey.includes(';adapter='))
    invalid('ADAPTER_IDENTITY_MISMATCH');
  if (expectedAdapterSha256 !== undefined && (frozen.adapterSha256 !== expectedAdapterSha256
    || object(frozen.policy).version !== CLAIM_TASK_POLICY.version
    || !(typeof frozen.modelKey === 'string' && frozen.modelKey.endsWith(';adapter=' + expectedAdapterSha256)
      || frozen.modelKey === null && frozen.consumptionStatus === 'WORKER_FAILED' && frozen.scored === 0))) invalid('ADAPTER_IDENTITY_MISMATCH');
  for (const key of ['preparedSha256', 'scoresSha256', 'workerReportSha256', 'predictionsSha256', 'assessmentSha256']) hash(frozen[key]);
  if (!Array.isArray(frozen.items) || frozen.items.length < 1 || frozen.items.length > CLAIM_TASK_POLICY.maxItems) invalid('INVALID_FROZEN_ITEMS');
  const expected = new Map<string, string>();
  for (const raw of frozen.items) {
    const item = fields(raw, ['itemId', 'language']);
    if (typeof item.itemId !== 'string' || !item.itemId.trim() || item.itemId.length > 256 || expected.has(item.itemId)
      || !['zh', 'en', 'ja'].includes(item.language as string)) invalid('INVALID_FROZEN_ITEMS');
    expected.set(item.itemId, item.language as string);
  }
  const predictionsSha256 = hash(frozen.predictionsSha256);
  const seen = new Set<string>();
  const prediction: ClaimClassificationPrediction[] = jsonl(pinned(get('--predictions'), predictionsSha256)).map(raw => {
    const row = fields(raw, ['itemId', 'label']);
    if (typeof row.itemId !== 'string' || !expected.has(row.itemId)) invalid('UNKNOWN_PREDICTION_ID');
    if (seen.has(row.itemId)) invalid('DUPLICATE_PREDICTION_ID'); seen.add(row.itemId);
    if (!LABELS.includes(row.label as string)) invalid('INVALID_PREDICTION_LABEL');
    return Object.freeze({ itemId: row.itemId, label: row.label as ClaimClassLabel });
  });
  if (frozen.scored !== prediction.length || frozen.unavailable !== expected.size - prediction.length
    || !['COMPLETE', 'PARTIAL', 'WORKER_FAILED'].includes(frozen.consumptionStatus as string)
    || (frozen.consumptionStatus === 'COMPLETE' && prediction.length !== expected.size)) invalid('FREEZE_COUNTS_MISMATCH');

  const { scoreClaimClassifications } = await import('../src/claim-classification-metrics.ts');
  const goldSha256 = hash(get('--gold-sha256'));
  const goldRows = jsonl(pinned(get('--gold'), goldSha256));
  const goldIds = new Set<string>();
  const gold: ClaimClassificationGold[] = goldRows.map(raw => {
    const row = object(raw); // Private scorer metadata may contain additional fields; none enter prediction.
    if (typeof row.itemId !== 'string' || !expected.has(row.itemId) || goldIds.has(row.itemId)
      || row.lang !== expected.get(row.itemId)) invalid('GOLD_ID_OR_LANGUAGE_MISMATCH');
    goldIds.add(row.itemId);
    const hasFact = Object.hasOwn(row, 'fact');
    if (hasFact && Object.hasOwn(row, 'factId') && row.fact !== row.factId) invalid('GOLD_FAMILY_CONFLICT');
    // Canonical fact and legacy factId share R's validation; missing/invalid values never become item families.
    return Object.freeze({ itemId: row.itemId, label: row.label, group: row.type,
      familyId: hasFact ? row.fact : row.factId, language: row.lang }) as ClaimClassificationGold;
  });
  if (goldIds.size !== expected.size) invalid('GOLD_COVERAGE_MISMATCH');
  const metrics = scoreClaimClassifications({ gold, prediction });
  const directory = outputDirectory(get('--out'));
  const metricsSha256 = write(directory, 'metrics.json', json(metrics));
  const summary = { status: metrics.status, freezeSha256, predictionsSha256, goldSha256, metricsSha256,
    consumptionStatus: frozen.consumptionStatus, items: expected.size, scored: prediction.length,
    completePredictions: prediction.length === expected.size,
    gates: metrics.status === 'SCORED' ? metrics.gates : null,
    refusal: metrics.status === 'REFUSED' ? metrics.reason : null };
  write(directory, 'score.json', json(summary));
  return { exitCode: metrics.status === 'REFUSED' ? 1 : metrics.gates.decision === 'PASS'
    && frozen.consumptionStatus === 'COMPLETE' && prediction.length === expected.size ? 0 : 2, summary };
}

if (process.argv[1] && resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
  try { const result = await runClaimTaskEval(process.argv.slice(2)); console.log(JSON.stringify(result.summary)); process.exitCode = result.exitCode; }
  catch (error) {
    const message = error instanceof Error ? error.message : '';
    console.error(JSON.stringify({ status: 'REFUSED', reason: /^CLAIM_TASK_[A-Z0-9_]+$/.test(message) ? message : 'IO_OR_RUNTIME_FAILURE' }));
    process.exitCode = 1;
  }
}
