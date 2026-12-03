/**
 * Fixed synthetic-anchor bridge to Python's visible-query provider contract.
 * CLI: node scripts/reconstruction-projection-provider.ts --queries FILE
 *   --queries-sha256 LOWER_SHA256 --output-dir NEW_ABSOLUTE_DIRECTORY
 * Import performs no IO, fitting or projection. No semantic/Student quality claim.
 */
import { createHash } from 'node:crypto';
import { closeSync, mkdirSync, openSync, readFileSync, statSync, writeFileSync } from 'node:fs';
import { dirname, isAbsolute, join, resolve } from 'node:path';
import { performance } from 'node:perf_hooks';
import { pathToFileURL } from 'node:url';
import { TextDecoder } from 'node:util';
import {
  exportRepresentationMigration, fitRepresentationMigration,
  importRepresentationMigration, projectRepresentation,
} from '../src/representation-migration-core.ts';
import type { Anchor, Feature, ProjectedRepresentation, RepresentationSpace } from '../src/representation-migration-core.ts';

export const QUERY_FORMAT = 'memory-reconstruction-visible-query/v1';
export const PROVIDER_FORMAT = 'memory-reconstruction-projection-provider/v1';
export const SOURCE_DIMENSION = 55;
export const TARGET_DIMENSION = 384;
export const ANCHOR_FAMILIES = 55;
export const ANCHOR_COUNT = 110;
export const SEED = 20261105;
export const LAMBDA = 1e-6;

// Exact ordered Schema/asdict shape in reconstruct.py; every vocabulary is ASCII.
export const BASE_SCHEMA = {
  schema_id: 'synthetic-scene/v1',
  fields: [
    { key: 'shape', categories: ['round', 'square'] },
    { key: 'tone', categories: ['t0', 't1', 't2', 't3'] },
    { key: 'region', categories: ['r0', 'r1'] },
    { key: 'phase', categories: ['p0', 'p1'] },
    { key: 'inscription', categories: ['i0', 'i1', 'i2', 'i3', 'i4', 'i5', 'i6', 'i7'] },
    { key: 'badge', categories: ['ordinary', 'rare'] },
  ],
  cues: [
    { key: 'switch_a', categories: ['off', 'on'] },
    { key: 'switch_b', categories: ['off', 'on'] },
    { key: 'zone', categories: ['z0', 'z1'] },
    { key: 'season', categories: ['s0', 's1'] },
    { key: 'beacon', categories: ['b0', 'b1', 'b2', 'b3', 'b4', 'b5', 'b6', 'b7',
      'b8', 'b9', 'b10', 'b11', 'b12', 'b13', 'b14', 'b15'] },
  ],
  expectedProjectionSpaceId: null,
} as const;

function demand(condition: unknown, message: string): asserts condition {
  if (!condition) throw new Error(message);
}
function object(value: unknown): Record<string, unknown> {
  demand(value !== null && typeof value === 'object' && !Array.isArray(value), 'Expected JSON object');
  return value as Record<string, unknown>;
}
function exactKeys(value: Record<string, unknown>, keys: readonly string[]): void {
  demand(Object.keys(value).length === keys.length && keys.every(key => Object.hasOwn(value, key)),
    'Unexpected or missing fields');
}
function sha256(bytes: string | Uint8Array): string {
  return createHash('sha256').update(bytes).digest('hex');
}
/** Python sorted, compact JSON for the ASCII string/boolean/null query/schema domain. */
export function canonicalJson(value: unknown): string {
  if (value === null) return 'null';
  if (typeof value === 'string' || typeof value === 'boolean') return JSON.stringify(value);
  if (typeof value === 'number') {
    demand(Number.isFinite(value), 'Nonfinite canonical number');
    return JSON.stringify(value);
  }
  if (Array.isArray(value)) return '[' + value.map(canonicalJson).join(',') + ']';
  const record = object(value);
  return '{' + Object.keys(record).sort().map(key =>
    JSON.stringify(key) + ':' + canonicalJson(record[key])).join(',') + '}';
}
export const QUERY_SCHEMA_FINGERPRINT = sha256(canonicalJson(BASE_SCHEMA));
export const SOURCE_SPACE = Object.freeze({
  id: 'reconstruction-visible-base/v1/sha256/' + QUERY_SCHEMA_FINGERPRINT,
  dimension: SOURCE_DIMENSION,
});
export const TARGET_SPACE = Object.freeze({
  id: 'reconstruction-synthetic-affine-migration/v1/seed-20261105/55-to-384',
  dimension: TARGET_DIMENSION,
});
export const NAMESPACES = Object.freeze({
  anchorFamily: 'reconstruction-migration-anchor-family/v1',
  anchorIdentity: 'reconstruction-migration-anchor-identity/v1',
  anchorSource: 'reconstruction-migration-anchor-source/v1',
  queryIdentity: 'reconstruction-migration-query-identity/v1',
  querySource: 'reconstruction-migration-query-source/v1',
});
const SHA256_HEX = /^[0-9a-f]{64}$/;
const FIELD_KEYS = BASE_SCHEMA.fields.map(field => field.key);
const CUE_KEYS = BASE_SCHEMA.cues.map(cue => cue.key);

export interface VisibleQuery {
  readonly format: typeof QUERY_FORMAT;
  readonly query_schema_fingerprint: string;
  readonly observed_values: Readonly<Record<string, string>>;
  readonly observed_mask: Readonly<Record<string, boolean>>;
  readonly cue_values: Readonly<Record<string, string>>;
  readonly query_key: string;
  readonly base_encoding: readonly number[];
}

/** JSON.parse owns syntax; this token pass additionally rejects duplicate members. */
function uniqueJson(text: string): unknown {
  const parsed: unknown = JSON.parse(text);
  const tokens = text.match(/"(?:[^"\\]|\\[\s\S])*"|[{}\[\]:,]/g) ?? [];
  const stack: (Set<string> | null)[] = [];
  for (let i = 0; i < tokens.length; i++) {
    const token = tokens[i]!;
    if (token === '{') stack.push(new Set());
    else if (token === '[') stack.push(null);
    else if (token === '}' || token === ']') stack.pop();
    else if (token.startsWith('"') && tokens[i + 1] === ':') {
      const keys = stack[stack.length - 1];
      demand(keys instanceof Set, 'Invalid JSON member');
      const key = JSON.parse(token) as string;
      demand(!keys.has(key), 'Duplicate JSON member');
      keys.add(key);
    }
  }
  return parsed;
}

function validateQuery(raw: unknown): VisibleQuery {
  const row = object(raw);
  exactKeys(row, ['format', 'query_schema_fingerprint', 'observed_values', 'observed_mask',
    'cue_values', 'query_key', 'base_encoding']);
  demand(row.format === QUERY_FORMAT, 'Wrong query format');
  demand(row.query_schema_fingerprint === QUERY_SCHEMA_FINGERPRINT, 'Wrong query schema');
  const values = object(row.observed_values), mask = object(row.observed_mask), cues = object(row.cue_values);
  exactKeys(mask, FIELD_KEYS);
  demand(Object.keys(values).every(key => FIELD_KEYS.some(field => field === key)), 'Unknown observed field');
  demand(Object.keys(cues).every(key => CUE_KEYS.some(cue => cue === key)), 'Unknown cue');
  const encoding = Array<number>(SOURCE_DIMENSION).fill(0);
  let offset = 0;
  for (const field of BASE_SCHEMA.fields) {
    const present = mask[field.key];
    demand(typeof present === 'boolean', 'Nonboolean observed mask');
    if (!present) demand(!Object.hasOwn(values, field.key), 'Hidden observed payload');
    else {
      const value = values[field.key];
      demand(typeof value === 'string', 'Missing observed value');
      const slot = field.categories.findIndex(category => category === value);
      demand(slot >= 0, 'Unknown observed category');
      encoding[offset + slot] = 1;
      encoding[offset + field.categories.length] = 1;
    }
    offset += field.categories.length + 1;
  }
  for (const cue of BASE_SCHEMA.cues) {
    if (Object.hasOwn(cues, cue.key)) {
      const value = cues[cue.key];
      demand(typeof value === 'string', 'Cue export must omit absent/null cues');
      const slot = cue.categories.findIndex(category => category === value);
      demand(slot >= 0, 'Unknown cue category');
      encoding[offset + slot] = 1;
      encoding[offset + cue.categories.length] = 1;
    }
    offset += cue.categories.length + 1;
  }
  demand(offset === SOURCE_DIMENSION, 'Frozen schema width mismatch');
  const supplied = row.base_encoding;
  demand(Array.isArray(supplied) && supplied.length === SOURCE_DIMENSION &&
    supplied.every((value: unknown, i: number) => typeof value === 'number' &&
      Number.isFinite(value) && (value === 0 || value === 1) && value === encoding[i]),
  'base_encoding must exactly match the 55 visible binary slots');
  const payload = { format: row.format, query_schema_fingerprint: row.query_schema_fingerprint,
    observed_values: values, observed_mask: mask, cue_values: cues };
  demand(typeof row.query_key === 'string' && SHA256_HEX.test(row.query_key) &&
    row.query_key === sha256(canonicalJson(payload)), 'Wrong query key');
  // Return our re-encoding, never an unchecked embedding supplied by the caller.
  return { ...payload, format: QUERY_FORMAT, query_schema_fingerprint: QUERY_SCHEMA_FINGERPRINT,
    observed_values: values as Record<string, string>, observed_mask: mask as Record<string, boolean>,
    cue_values: cues as Record<string, string>, query_key: row.query_key, base_encoding: encoding };
}

/** Hash and parse this same byte buffer. No reread, query deduplication or repair. */
export function parseVisibleQueries(bytes: Uint8Array, expectedSha256: string): VisibleQuery[] {
  demand(SHA256_HEX.test(expectedSha256) && sha256(bytes) === expectedSha256, 'Query SHA256 mismatch');
  const text = new TextDecoder('utf-8', { fatal: true, ignoreBOM: true }).decode(bytes);
  demand(!text.startsWith('\uFEFF'), 'Query BOM is forbidden');
  const lines = text.split('\n');
  if (lines[lines.length - 1] === '') lines.pop();
  const keys = new Set<string>();
  const queries = lines.map(line => {
    demand(line.trim().length > 0, 'Blank query row');
    const query = validateQuery(uniqueJson(line));
    demand(!keys.has(query.query_key), 'Duplicate query_key');
    keys.add(query.query_key);
    return query;
  });
  return queries.sort((a, b) => a.query_key < b.query_key ? -1 : a.query_key > b.query_key ? 1 : 0);
}


/** No query argument: truth is used only for the 110 non-categorical training anchors. */
export function createSyntheticAnchors() {
  let state = SEED >>> 0;
  const random = (): number => {
    state = (state + 0x6D2B79F5) >>> 0;
    let word = Math.imul(state ^ (state >>> 15), state | 1);
    word ^= word + Math.imul(word ^ (word >>> 7), word | 61);
    return ((word ^ (word >>> 14)) >>> 0) / 4294967296;
  };
  // Draw ALL W[i][j] in i-major/j-minor order, THEN b[j] in ascending j.
  const weights = Array.from({ length: SOURCE_DIMENSION }, () =>
    Array.from({ length: TARGET_DIMENSION }, () => (2 * random() - 1) / Math.sqrt(SOURCE_DIMENSION)));
  const bias = Array.from({ length: TARGET_DIMENSION }, () => 2 * random() - 1);
  const anchors: Anchor[] = [];
  for (let axis = 0; axis < ANCHOR_FAMILIES; axis++) {
    const axisId = 'axis-' + String(axis).padStart(2, '0');
    for (const amplitude of [-2, 2]) {
      const suffix = '/' + axisId + (amplitude < 0 ? '/minus' : '/plus');
      const identity = NAMESPACES.anchorIdentity + suffix;
      const sourceRef = { id: NAMESPACES.anchorSource + suffix, revision: 1 };
      const values = Array<number>(SOURCE_DIMENSION).fill(0);
      values[axis] = amplitude;
      anchors.push({ familyId: NAMESPACES.anchorFamily + '/' + axisId,
        source: { identity, sourceRef: { ...sourceRef }, spaceId: SOURCE_SPACE.id, values },
        target: { identity, sourceRef: { ...sourceRef }, spaceId: TARGET_SPACE.id,
          values: bias.map((b, j) => b + amplitude * weights[axis]![j]!) } });
    }
  }
  return { anchors, anchorsSha256: sha256(JSON.stringify(anchors)),
    truthSha256: sha256(JSON.stringify({ weights, bias })) };
}

function queryFeature(query: VisibleQuery): Feature {
  return { identity: NAMESPACES.queryIdentity + '/' + query.query_key,
    sourceRef: { id: NAMESPACES.querySource + '/' + query.query_key, revision: 1 },
    spaceId: SOURCE_SPACE.id, values: query.base_encoding };
}
function validateProjection(feature: ProjectedRepresentation, input: Feature, space: RepresentationSpace): void {
  const record = object(feature), ref = object(record.sourceRef), target = object(record.targetSpace);
  exactKeys(record, ['identity', 'sourceRef', 'spaceId', 'values', 'targetSpace']);
  exactKeys(ref, ['id', 'revision']);
  exactKeys(target, ['id', 'dimension']);
  demand(record.identity === input.identity && ref.id === input.sourceRef.id &&
    typeof ref.revision === 'number' && Number.isSafeInteger(ref.revision) && ref.revision >= 1 &&
    ref.revision === input.sourceRef.revision, 'Projected identity/sourceRef mismatch');
  demand(record.spaceId === space.id && target.id === space.id && target.dimension === TARGET_DIMENSION &&
    space.dimension === TARGET_DIMENSION, 'Projected space mismatch');
  // Float32 range, not rounding: preserve the full native Feature and numeric values.
  const float32Max = (2 - 2 ** -23) * 2 ** 127;
  demand(Array.isArray(record.values) && record.values.length === TARGET_DIMENSION &&
    record.values.every((value: unknown) => typeof value === 'number' && Number.isFinite(value) &&
      Math.abs(value) <= float32Max), 'Projection must contain 384 finite float32-compatible values');
}
function elapsed(start: number): number {
  const ms = performance.now() - start;
  demand(Number.isFinite(ms) && ms >= 0, 'Invalid captured timing');
  return ms;
}
function sourceHashes() {
  return Object.fromEntries([
    'scripts/reconstruction-projection-provider.ts', 'src/representation-migration-core.ts',
    'src/contracts.ts', 'research/memory-reconstruction-core/reconstruct.py',
    'research/memory-reconstruction-core/PROTOCOL.md',
  ].map(path => {
    const bytes = readFileSync(new URL('../' + path, import.meta.url));
    return [path, { sha256: sha256(bytes), bytes: bytes.length }];
  }));
}

export interface ProviderOptions {
  readonly queries: string;
  readonly queriesSha256: string;
  readonly outputDir: string;
}
function validateOptions(options: ProviderOptions): void {
  demand(typeof options.queries === 'string' && options.queries.length > 0, 'Missing queries file');
  demand(typeof options.queriesSha256 === 'string' && SHA256_HEX.test(options.queriesSha256),
    'queries-sha256 must be lowercase SHA256');
  demand(typeof options.outputDir === 'string' && isAbsolute(options.outputDir),
    'output-dir must be absolute');
}
export function parseProviderArgs(args: readonly string[]): ProviderOptions {
  demand(args.length === 6, 'Expected --queries FILE --queries-sha256 LOWER_SHA256 --output-dir NEW_ABSOLUTE_DIRECTORY');
  const flags = new Map<string, string>();
  for (let i = 0; i < args.length; i += 2) {
    const flag = args[i]!, value = args[i + 1]!;
    demand(['--queries', '--queries-sha256', '--output-dir'].includes(flag) &&
      !flags.has(flag) && value.length > 0 && !value.startsWith('--'), 'Unknown, duplicate or empty CLI option');
    flags.set(flag, value);
  }
  const options = { queries: flags.get('--queries')!, queriesSha256: flags.get('--queries-sha256')!,
    outputDir: flags.get('--output-dir')! };
  validateOptions(options);
  return options;
}

/** One exclusive attempt; callers must never reuse a consumed or partial output directory. */
export function runProjectionProvider(options: ProviderOptions) {
  const totalStart = performance.now();
  validateOptions(options);
  demand(statSync(dirname(options.outputDir)).isDirectory(), 'Output parent must exist');
  mkdirSync(options.outputDir); // Nonrecursive and exclusive, including an existing empty directory.
  let writingMs = 0;
  const writeExclusive = (name: string, data: string) => {
    const bytes = Buffer.from(data, 'utf8');
    const start = performance.now();
    writeFileSync(join(options.outputDir, name), bytes, { flag: 'wx' });
    writingMs += elapsed(start);
    return { bytes: bytes.length, sha256: sha256(bytes) };
  };
  const queryBytes = readFileSync(options.queries); // This exact buffer is later hashed AND parsed.
  const generated = createSyntheticAnchors();
  const index = {
    format: 'reconstruction-projection-provider-plan/v1', state: 'PREPARED_NOT_RUN',
    mode: 'fixed-synthetic-anchors/v1',
    queries: { sha256: sha256(queryBytes), expectedSha256: options.queriesSha256,
      bytes: queryBytes.length, expectedSchemaFingerprint: QUERY_SCHEMA_FINGERPRINT,
      baseSchema: BASE_SCHEMA, mandatoryBaseEncodingWidth: SOURCE_DIMENSION },
    sourceFiles: sourceHashes(),
    migration: { sourceSpace: SOURCE_SPACE, targetSpace: TARGET_SPACE, lambda: LAMBDA, plannedFitCalls: 1 },
    anchors: {
      origin: 'Fixed axis anchors outside all valid binary categorical visible encodings; no scene generator',
      familyCount: ANCHOR_FAMILIES, anchorCount: ANCHOR_COUNT, namespaces: NAMESPACES, revision: 1,
      sourceRule: 'axis i=0..54, points -2*e_i then +2*e_i; all other coordinates zero',
      seed: SEED, prng: 'Mulberry32 uint32; increment 0x6D2B79F5 modulo 2^32; output uint32/2^32',
      truthRule: 'Wtrue[55][384]: i ascending then j ascending, (2*r-1)/sqrt(55); then b[384]: j ascending, 2*r-1',
      targetRule: 'Only anchor targets: y[j]=b[j]+amplitude*Wtrue[i][j]; never query prediction',
      anchorsSha256: generated.anchorsSha256, truthSha256: generated.truthSha256,
      hashEncoding: 'UTF-8 JSON.stringify without newline; anchors array; truth object {weights,bias}',
      trainingConsumption: { anchors: ANCHOR_COUNT, anchorFamilies: ANCHOR_FAMILIES,
        queries: 0, queryFamilies: 0, replicas: 0, goldValues: 0 },
    },
    outputs: ['INDEX.json', 'migration-model.json', 'projection-features.jsonl', 'provider.json', 'receipt.json'],
    theoreticalCoefficientMultiplicationsPerQuery: SOURCE_DIMENSION * TARGET_DIMENSION,
    scope: 'Synthetic native migration provider plumbing only; no Student, NN, semantic quality or formal evaluation',
  };
  const indexFile = writeExclusive('INDEX.json', JSON.stringify(index, null, 2) + '\n');
  // Rejections after this point leave the immutable plan and all partial files in place.
  const queries = parseVisibleQueries(queryBytes, options.queriesSha256);
  const fitStart = performance.now();
  const fit = fitRepresentationMigration({ sourceSpace: SOURCE_SPACE, targetSpace: TARGET_SPACE,
    anchors: generated.anchors, lambda: LAMBDA });
  const fitMs = elapsed(fitStart);
  if (!fit.ok) throw new Error('Native fit failed: ' + fit.error.code + ': ' + fit.error.message);
  const serializedModel = exportRepresentationMigration(fit.model);
  const modelFile = writeExclusive('migration-model.json', serializedModel);
  const model = importRepresentationMigration(serializedModel);
  const featureHash = createHash('sha256');
  let projectionMs = 0, outputBytes = 0, projectedCount = 0;
  const openStart = performance.now();
  const fd = openSync(join(options.outputDir, 'projection-features.jsonl'), 'wx');
  writingMs += elapsed(openStart);
  try {
    for (const query of queries) {
      const input = queryFeature(query);
      const projectStart = performance.now();
      const projection = projectRepresentation(model, input);
      projectionMs += elapsed(projectStart);
      validateProjection(projection, input, model.targetSpace);
      const bytes = Buffer.from(JSON.stringify({ query_key: query.query_key, projection }) + '\n', 'utf8');
      const writeStart = performance.now();
      writeFileSync(fd, bytes);
      writingMs += elapsed(writeStart);
      featureHash.update(bytes);
      outputBytes += bytes.length;
      projectedCount++;
    }
  } finally {
    const closeStart = performance.now();
    closeSync(fd);
    writingMs += elapsed(closeStart);
  }
  const featuresFile = { bytes: outputBytes, sha256: featureHash.digest('hex') };
  const provider = { format: PROVIDER_FORMAT, path: 'projection-features.jsonl', sha256: featuresFile.sha256,
    query_schema_fingerprint: QUERY_SCHEMA_FINGERPRINT, expectedProjectionSpaceId: model.targetSpace.id };
  const providerFile = writeExclusive('provider.json', JSON.stringify(provider, null, 2) + '\n');
  const costs = {
    fitMs, modelBytes: modelFile.bytes, projectionMs, writingMs, outputBytes,
    totalMs: elapsed(totalStart),
    fitScope: 'Exactly one original fitRepresentationMigration call on fixed anchors',
    projectionScope: 'Sum of original projectRepresentation calls, including its native model/input validation',
    writingScope: 'Synchronous create/write/close of INDEX/model/features/provider; excludes serialization, hashing and receipt',
    totalScope: 'Function entry through provider.json write/hash; excludes receipt serialization/write and caller/Student/NN',
    coefficientMultiplicationsPerQuery: SOURCE_DIMENSION * TARGET_DIMENSION,
    coefficientMultiplicationsTotal: projectedCount * SOURCE_DIMENSION * TARGET_DIMENSION,
  };
  demand([costs.fitMs, costs.projectionMs, costs.writingMs, costs.totalMs].every(value =>
    Number.isFinite(value) && value >= 0), 'Invalid final timing');
  const receipt = {
    format: 'reconstruction-projection-provider-receipt/v1', state: 'COMPLETED_SYNTHETIC_PROVIDER',
    files: { 'INDEX.json': indexFile, 'migration-model.json': modelFile,
      'projection-features.jsonl': featuresFile, 'provider.json': providerFile },
    queries: { sha256: sha256(queryBytes), bytes: queryBytes.length,
      query_schema_fingerprint: QUERY_SCHEMA_FINGERPRINT },
    coverage: { requiredUnique: queries.length, projected: projectedCount, missing: queries.length - projectedCount,
      fraction: queries.length === 0 ? null : projectedCount / queries.length,
      queryKeysSha256: sha256(canonicalJson(queries.map(query => query.query_key))) },
    fitCalls: 1, fitDiagnostics: fit.diagnostics, trainingCounts: index.anchors.trainingConsumption,
    sourceSpace: model.sourceSpace, targetSpace: model.targetSpace, costs,
    quality: 'NOT_EVALUATED', studentOrNeuralExecution: 'NOT_RUN', formalEvaluation: 'NOT_RUN',
  };
  writeExclusive('receipt.json', JSON.stringify(receipt, null, 2) + '\n');
  return receipt;
}

if (process.argv[1] && import.meta.url === pathToFileURL(resolve(process.argv[1])).href) {
  try {
    const receipt = runProjectionProvider(parseProviderArgs(process.argv.slice(2)));
    process.stdout.write(JSON.stringify(receipt) + '\n');
  } catch (error) {
    process.stderr.write('Projection provider failed; partial outputs retained: ' +
      (error instanceof Error ? error.message : String(error)) + '\n');
    process.exitCode = 1;
  }
}
