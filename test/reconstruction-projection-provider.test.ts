import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { existsSync, mkdirSync, mkdtempSync, readFileSync, readdirSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { spawnSync } from 'node:child_process';
import { test } from 'node:test';
import { fileURLToPath } from 'node:url';
import {
  ANCHOR_COUNT, ANCHOR_FAMILIES, BASE_SCHEMA, LAMBDA, NAMESPACES, PROVIDER_FORMAT,
  QUERY_FORMAT, QUERY_SCHEMA_FINGERPRINT, SEED, SOURCE_DIMENSION, SOURCE_SPACE, TARGET_DIMENSION, TARGET_SPACE,
  canonicalJson, createSyntheticAnchors, parseProviderArgs, parseVisibleQueries, runProjectionProvider,
} from '../scripts/reconstruction-projection-provider.ts';
import type { VisibleQuery } from '../scripts/reconstruction-projection-provider.ts';
import { exportRepresentationMigration, importRepresentationMigration, projectRepresentation } from '../src/representation-migration-core.ts';
import type { ProjectedRepresentation } from '../src/representation-migration-core.ts';

const SCRIPT_URL = new URL('../scripts/reconstruction-projection-provider.ts', import.meta.url);
const SCHEMA_GOLDEN = 'afaededdf9e48c19d0a1f4d3b6d0b4d4aac4a04f4f1903cf00009cdc5566035f';
const QUERY_GOLDEN = '1e9bcdd12b283a38a76ba50f4bdbfdcc7dd1a846eb15f6c86e661f649daccaee';
// Literal sorted ASCII payload: Python json.dumps(..., sort_keys=True, separators=(',', ':')).
// This is a source-authored protocol fixture, not a claim that Python was executed.
const CANONICAL_QUERY = '{"cue_values":{"beacon":"b15","switch_a":"on"},"format":"memory-reconstruction-visible-query/v1","observed_mask":{"badge":false,"inscription":false,"phase":false,"region":false,"shape":true,"tone":true},"observed_values":{"shape":"square","tone":"t2"},"query_schema_fingerprint":"' + SCHEMA_GOLDEN + '"}';
const GOLDEN_ONE_SLOTS = [1, 2, 5, 7, 27, 28, 53, 54];

function sha(bytes: string | Uint8Array): string { return createHash('sha256').update(bytes).digest('hex'); }
function golden(): VisibleQuery {
  return { format: QUERY_FORMAT, query_schema_fingerprint: SCHEMA_GOLDEN,
    observed_values: { shape: 'square', tone: 't2' },
    observed_mask: { shape: true, tone: true, region: false, phase: false, inscription: false, badge: false },
    cue_values: { beacon: 'b15', switch_a: 'on' }, query_key: QUERY_GOLDEN,
    base_encoding: Array.from({ length: 55 }, (_, i) => GOLDEN_ONE_SLOTS.includes(i) ? 1 : 0) };
}
function payload(query: VisibleQuery) {
  return { format: query.format, query_schema_fingerprint: query.query_schema_fingerprint,
    observed_values: query.observed_values, observed_mask: query.observed_mask, cue_values: query.cue_values };
}
function anotherQuery(): VisibleQuery {
  const row: VisibleQuery = { ...golden(), observed_values: { shape: 'round' },
    observed_mask: { shape: true, tone: false, region: false, phase: false, inscription: false, badge: false },
    cue_values: {}, base_encoding: Array.from({ length: 55 }, (_, i) => i === 0 || i === 2 ? 1 : 0) };
  return { ...row, query_key: sha(canonicalJson(payload(row))) };
}
function jsonl(rows: readonly unknown[]): Buffer {
  return Buffer.from(rows.map(row => JSON.stringify(row) + '\n').join(''), 'utf8');
}
function parse(bytes: Buffer): VisibleQuery[] { return parseVisibleQueries(bytes, sha(bytes)); }
function fixtureRoot(): string {
  // Parent execution binds its approved external TEMP/TMP/TMPDIR before loading tests.
  // Retain all fixtures, including partial runs; never delete failure evidence here.
  return mkdtempSync(join(tmpdir(), 'reconstruction-projection-provider-'));
}
function optionsAt(root: string, rows: readonly unknown[] = [golden()]) {
  const queries = join(root, 'queries.jsonl'), bytes = jsonl(rows);
  writeFileSync(queries, bytes, { flag: 'wx' });
  return { queries, queriesSha256: sha(bytes), outputDir: join(root, 'output') };
}

test('frozen Python-compatible schema/key golden and all 55 visible slots', () => {
  assert.equal(QUERY_SCHEMA_FINGERPRINT, SCHEMA_GOLDEN);
  assert.equal(canonicalJson(payload(golden())), CANONICAL_QUERY);
  assert.equal(sha(CANONICAL_QUERY), QUERY_GOLDEN);
  assert.equal(BASE_SCHEMA.schema_id, 'synthetic-scene/v1');
  assert.equal(BASE_SCHEMA.fields.length, 6);
  assert.equal(BASE_SCHEMA.cues.length, 5);
  assert.equal(BASE_SCHEMA.expectedProjectionSpaceId, null);
  assert.equal(BASE_SCHEMA.fields.reduce((n, field) => n + field.categories.length + 1, 0) +
    BASE_SCHEMA.cues.reduce((n, cue) => n + cue.categories.length + 1, 0), 55);
  const bytes = Buffer.from(JSON.stringify(golden(), null, 0) + '\r\n');
  const rows = parse(bytes);
  assert.deepEqual(rows, [golden()]);
  assert.equal(rows[0]!.base_encoding.length, 55);
  assert.deepEqual(rows[0]!.base_encoding.flatMap((value, i) => value === 1 ? [i] : []), GOLDEN_ONE_SLOTS);
  assert.notEqual(sha(canonicalJson(golden())), QUERY_GOLDEN); // Optional encoding is outside the digest.
  assert.deepEqual(parse(Buffer.from(canonicalJson(golden()))), rows); // Object order / final LF independent.
  assert.deepEqual(parse(Buffer.alloc(0)), []);
});

test('anchors are deterministic, isolated, full-axis and independent of all queries', () => {
  const first = createSyntheticAnchors(), second = createSyntheticAnchors();
  assert.deepEqual(first, second);
  assert.equal(SEED, 20261105);
  assert.equal(LAMBDA, 1e-6);
  assert.equal(first.anchors.length, ANCHOR_COUNT);
  assert.equal(ANCHOR_COUNT, 110);
  assert.equal(ANCHOR_FAMILIES, 55);
  assert.equal(new Set(first.anchors.map(anchor => anchor.familyId)).size, 55);
  assert.equal(new Set(first.anchors.map(anchor => anchor.source.identity)).size, 110);
  assert.equal(new Set(first.anchors.map(anchor => anchor.source.sourceRef.id)).size, 110);
  assert.equal(first.anchorsSha256, sha(JSON.stringify(first.anchors)));
  assert.match(first.truthSha256, /^[0-9a-f]{64}$/);
  for (let axis = 0; axis < 55; axis++) {
    const minus = first.anchors[2 * axis]!, plus = first.anchors[2 * axis + 1]!;
    assert.equal(minus.familyId, plus.familyId);
    for (const [anchor, amplitude] of [[minus, -2], [plus, 2]] as const) {
      assert.deepEqual(anchor.source.values, Array.from({ length: 55 }, (_, i) => i === axis ? amplitude : 0));
      assert.ok(anchor.source.values.some(value => ![0, 1].includes(value)));
      assert.equal(anchor.source.identity, anchor.target.identity);
      assert.deepEqual(anchor.source.sourceRef, anchor.target.sourceRef);
      assert.equal(anchor.source.sourceRef.revision, 1);
      assert.ok(anchor.familyId.startsWith(NAMESPACES.anchorFamily + '/'));
      assert.ok(anchor.source.identity.startsWith(NAMESPACES.anchorIdentity + '/'));
      assert.ok(anchor.source.sourceRef.id.startsWith(NAMESPACES.anchorSource + '/'));
      assert.ok(!anchor.source.identity.startsWith(NAMESPACES.queryIdentity + '/'));
      assert.ok(!anchor.source.sourceRef.id.startsWith(NAMESPACES.querySource + '/'));
      assert.equal(anchor.source.spaceId, SOURCE_SPACE.id);
      assert.equal(anchor.target.spaceId, TARGET_SPACE.id);
      assert.equal(anchor.target.values.length, TARGET_DIMENSION);
      assert.ok(anchor.target.values.every(Number.isFinite));
    }
  }
  assert.ok(SOURCE_SPACE.id.includes(SCHEMA_GOLDEN));
  assert.equal(SOURCE_DIMENSION * TARGET_DIMENSION, 21120);
  assert.notEqual(TARGET_SPACE.id, 'synthetic-visible-conditioning/v1');
});

test('reject tampered hash, schema, key, encoding, extra fields and visibility violations', () => {
  const original = jsonl([golden()]);
  assert.throws(() => parseVisibleQueries(original, '0'.repeat(64)), /SHA256/);
  assert.throws(() => parseVisibleQueries(original, sha(original).toUpperCase()), /SHA256/);
  const cases: [string, (row: Record<string, unknown>) => void][] = [
    ['format', row => { row.format = 'other/v1'; }],
    ['schema', row => { row.query_schema_fingerprint = '0'.repeat(64); }],
    ['key', row => { row.query_key = '0'.repeat(64); }],
    ['uppercase key', row => { row.query_key = QUERY_GOLDEN.toUpperCase(); }],
    ['missing encoding', row => { delete row.base_encoding; }],
    ['wrong width', row => { row.base_encoding = [0, 1]; }],
    ['injected binary embedding', row => { (row.base_encoding as number[])[0] = 1; }],
    ['nonbinary embedding', row => { (row.base_encoding as number[])[0] = 0.5; }],
    ['boolean encoding', row => { (row.base_encoding as unknown[])[0] = false; }],
    ['null encoding', row => { (row.base_encoding as unknown[])[0] = null; }],
    ['hidden payload', row => { (row.observed_values as Record<string, unknown>).region = 'r0'; }],
    ['unknown field', row => { (row.observed_values as Record<string, unknown>).alien = 'r0'; }],
    ['unknown cue', row => { (row.cue_values as Record<string, unknown>).alien = 'on'; }],
    ['missing mask', row => { delete (row.observed_mask as Record<string, unknown>).shape; }],
    ['nonboolean mask', row => { (row.observed_mask as Record<string, unknown>).shape = 1; }],
    ['extra mask', row => { (row.observed_mask as Record<string, unknown>).alien = false; }],
    ['missing visible value', row => { delete (row.observed_values as Record<string, unknown>).shape; }],
    ['unknown category', row => { (row.observed_values as Record<string, unknown>).shape = 'circle'; }],
    ['unknown cue category', row => { (row.cue_values as Record<string, unknown>).beacon = 'b16'; }],
    ['null cue', row => { (row.cue_values as Record<string, unknown>).beacon = null; }],
  ];
  for (const key of ['gold', 'family', 'replica', 'language', 'sourceRef', 'projection']) {
    cases.push(['extra ' + key, row => { row[key] = 'forbidden'; }]);
  }
  for (const [label, mutate] of cases) {
    const row = JSON.parse(JSON.stringify(golden())) as Record<string, unknown>;
    mutate(row);
    assert.throws(() => parse(jsonl([row])), Error, label);
  }
  assert.throws(() => parse(Buffer.from(JSON.stringify(golden()).replace('"base_encoding":[0', '"base_encoding":[1e999'))),
    /base_encoding/);
});

test('strict JSONL bytes reject blank/invalid/duplicate rows and duplicate JSON members', () => {
  const line = JSON.stringify(golden());
  for (const text of ['\n', ' \n', line + '\n\n', '{bad json}', line + '\n{}', '\uFEFF' + line]) {
    assert.throws(() => parse(Buffer.from(text)));
  }
  assert.throws(() => parse(Buffer.from([0xff])), /encoded data|encoding|valid/i);
  assert.throws(() => parse(jsonl([golden(), golden()])), /Duplicate query_key/);
  assert.throws(() => parse(Buffer.from(line.replace('"format":', '"format":"discarded","format":'))), /Duplicate JSON member/);
  assert.throws(() => parse(Buffer.from(line.replace('"shape":"square"', '"shape":"round","shape":"square"'))),
    /Duplicate JSON member/);
  assert.deepEqual(parse(Buffer.from(line + '\n')).map(row => row.query_key), [QUERY_GOLDEN]);
});

test('CLI accepts exactly the frozen three options', () => {
  const outputDir = join(tmpdir(), 'unused-provider-path'), queriesSha256 = 'a'.repeat(64);
  const args = ['--queries', 'queries.jsonl', '--queries-sha256', queriesSha256, '--output-dir', outputDir];
  assert.deepEqual(parseProviderArgs(args), { queries: 'queries.jsonl', queriesSha256, outputDir });
  for (const invalid of [args.slice(0, -2), [...args, '--model', 'model.json'],
    ['--queries', 'a', '--queries', 'b', '--output-dir', outputDir],
    ['--queries', 'a', '--queries-sha256', queriesSha256.toUpperCase(), '--output-dir', outputDir],
    ['--queries', 'a', '--queries-sha256', queriesSha256, '--output-dir', 'relative'],
  ]) assert.throws(() => parseProviderArgs(invalid));
});


test('one small CLI run uses the original exported/imported model for every full Feature', () => {
  const root = fixtureRoot();
  const inputRows = [golden(), anotherQuery()].sort((a, b) => a.query_key < b.query_key ? 1 : -1);
  const options = optionsAt(root, inputRows);
  const child = spawnSync(process.execPath, [fileURLToPath(SCRIPT_URL), '--queries', options.queries,
    '--queries-sha256', options.queriesSha256, '--output-dir', options.outputDir], {
    encoding: 'utf8', maxBuffer: 2 * 1024 * 1024,
    env: { ...process.env, TEMP: root, TMP: root, TMPDIR: root },
  });
  assert.equal(child.error, undefined);
  assert.equal(child.status, 0, child.stderr);
  const receipt = JSON.parse(readFileSync(join(options.outputDir, 'receipt.json'), 'utf8')) as ReturnType<typeof runProjectionProvider>;
  assert.deepEqual(JSON.parse(child.stdout), receipt);
  assert.equal(receipt.state, 'COMPLETED_SYNTHETIC_PROVIDER');
  assert.deepEqual(readdirSync(options.outputDir).sort(),
    ['INDEX.json', 'migration-model.json', 'projection-features.jsonl', 'provider.json', 'receipt.json'].sort());
  const indexBytes = readFileSync(join(options.outputDir, 'INDEX.json'));
  const index = JSON.parse(indexBytes.toString('utf8')) as {
    state: string;
    queries: { sha256: string; expectedSchemaFingerprint: string };
    migration: { plannedFitCalls: number };
    anchors: { familyCount: number; anchorCount: number; anchorsSha256: string; truthSha256: string };
    sourceFiles: Record<string, { sha256: string; bytes: number }>;
  };
  assert.equal(index.state, 'PREPARED_NOT_RUN'); // Never rewritten to success.
  assert.equal(index.queries.sha256, options.queriesSha256);
  assert.equal(index.queries.expectedSchemaFingerprint, SCHEMA_GOLDEN);
  assert.equal(index.migration.plannedFitCalls, 1);
  assert.equal(index.anchors.anchorCount, 110);
  assert.equal(index.anchors.familyCount, 55);
  const anchors = createSyntheticAnchors();
  assert.equal(index.anchors.anchorsSha256, anchors.anchorsSha256);
  assert.equal(index.anchors.truthSha256, anchors.truthSha256);
  assert.deepEqual(Object.keys(index.sourceFiles).sort(), [
    'scripts/reconstruction-projection-provider.ts', 'src/representation-migration-core.ts',
    'src/contracts.ts', 'research/memory-reconstruction-core/reconstruct.py',
    'research/memory-reconstruction-core/PROTOCOL.md',
  ].sort());
  for (const [path, recorded] of Object.entries(index.sourceFiles)) {
    const bytes = readFileSync(new URL('../' + path, import.meta.url));
    assert.deepEqual(recorded, { sha256: sha(bytes), bytes: bytes.length });
  }
  for (const [name, recorded] of Object.entries(receipt.files)) {
    const bytes = readFileSync(join(options.outputDir, name));
    assert.deepEqual(recorded, { bytes: bytes.length, sha256: sha(bytes) });
  }
  const modelText = readFileSync(join(options.outputDir, 'migration-model.json'), 'utf8');
  const model = importRepresentationMigration(modelText);
  assert.equal(exportRepresentationMigration(model), modelText);
  assert.deepEqual(model.sourceSpace, SOURCE_SPACE);
  assert.deepEqual(model.targetSpace, TARGET_SPACE);
  assert.equal(model.lambda, LAMBDA);
  assert.equal(model.training.length, 110);
  assert.equal(new Set(model.training.map(row => row.familyId)).size, 55);
  const featuresBytes = readFileSync(join(options.outputDir, 'projection-features.jsonl'));
  const rows = featuresBytes.toString('utf8').trimEnd().split('\n').map(line =>
    JSON.parse(line) as { query_key: string; projection: ProjectedRepresentation });
  const queries = parseVisibleQueries(readFileSync(options.queries), options.queriesSha256);
  assert.deepEqual(rows.map(row => row.query_key), queries.map(query => query.query_key));
  assert.equal(rows.length, inputRows.length);
  for (let i = 0; i < queries.length; i++) {
    const query = queries[i]!, row = rows[i]!;
    const input = { identity: NAMESPACES.queryIdentity + '/' + query.query_key,
      sourceRef: { id: NAMESPACES.querySource + '/' + query.query_key, revision: 1 },
      spaceId: SOURCE_SPACE.id, values: query.base_encoding };
    // Reference is the ORIGINAL API on the exported/imported model, never Wtrue.
    const expected = projectRepresentation(model, input);
    assert.deepEqual(row.projection, expected);
    assert.deepEqual(Object.keys(row).sort(), ['projection', 'query_key']);
    assert.deepEqual(Object.keys(row.projection).sort(), ['identity', 'sourceRef', 'spaceId', 'targetSpace', 'values']);
    assert.deepEqual(Object.keys(row.projection.sourceRef).sort(), ['id', 'revision']);
    assert.equal(row.projection.identity, input.identity);
    assert.deepEqual(row.projection.sourceRef, input.sourceRef);
    assert.ok(Number.isSafeInteger(row.projection.sourceRef.revision));
    assert.ok(row.projection.sourceRef.revision >= 1);
    assert.equal(row.projection.values.length, 384);
    assert.ok(row.projection.values.every(value => Number.isFinite(value) && Number.isFinite(Math.fround(value))));
    assert.deepEqual(row.projection.targetSpace, TARGET_SPACE);
    assert.ok(model.training.every(training => training.identity !== input.identity &&
      training.sourceRef.id !== input.sourceRef.id));
  }
  const config = JSON.parse(readFileSync(join(options.outputDir, 'provider.json'), 'utf8')) as unknown;
  assert.deepEqual(config, { format: PROVIDER_FORMAT, path: 'projection-features.jsonl',
    sha256: sha(featuresBytes), query_schema_fingerprint: SCHEMA_GOLDEN, expectedProjectionSpaceId: model.targetSpace.id });
  assert.deepEqual(receipt.coverage, { requiredUnique: 2, projected: 2, missing: 0, fraction: 1,
    queryKeysSha256: sha(canonicalJson(queries.map(query => query.query_key))) });
  assert.deepEqual(receipt.trainingCounts, { anchors: 110, anchorFamilies: 55,
    queries: 0, queryFamilies: 0, replicas: 0, goldValues: 0 });
  assert.equal(receipt.fitCalls, 1);
  assert.equal(receipt.fitDiagnostics.anchorCount, 110);
  assert.equal(receipt.fitDiagnostics.sourceCenteredRankEstimate, 55);
  assert.equal(receipt.fitDiagnostics.underdetermined, false);
  assert.equal(receipt.costs.modelBytes, Buffer.byteLength(modelText));
  assert.equal(receipt.costs.outputBytes, featuresBytes.length);
  assert.equal(receipt.costs.coefficientMultiplicationsPerQuery, 21120);
  assert.equal(receipt.costs.coefficientMultiplicationsTotal, 42240);
  for (const ms of [receipt.costs.fitMs, receipt.costs.projectionMs, receipt.costs.writingMs, receipt.costs.totalMs]) {
    assert.ok(Number.isFinite(ms) && ms >= 0);
  }
  assert.equal(receipt.quality, 'NOT_EVALUATED');
  assert.equal(receipt.studentOrNeuralExecution, 'NOT_RUN');
  assert.equal(receipt.formalEvaluation, 'NOT_RUN');
  const beforeReplay = Object.fromEntries(readdirSync(options.outputDir).map(name =>
    [name, sha(readFileSync(join(options.outputDir, name)))]));
  assert.throws(() => runProjectionProvider(options), /EEXIST/);
  const afterReplay = Object.fromEntries(readdirSync(options.outputDir).map(name =>
    [name, sha(readFileSync(join(options.outputDir, name)))]));
  assert.deepEqual(afterReplay, beforeReplay);
});

test('failed query validation leaves the exclusive pre-fit INDEX and blocks replay', () => {
  const root = fixtureRoot(), options = optionsAt(root);
  assert.throws(() => runProjectionProvider({ ...options, queriesSha256: '0'.repeat(64) }), /SHA256/);
  assert.deepEqual(readdirSync(options.outputDir), ['INDEX.json']);
  const before = readFileSync(join(options.outputDir, 'INDEX.json'));
  assert.throws(() => runProjectionProvider(options), /EEXIST/);
  assert.deepEqual(readFileSync(join(options.outputDir, 'INDEX.json')), before);
  assert.equal(existsSync(join(options.outputDir, 'receipt.json')), false);
});

test('pre-existing directories/files and nonexistent parents stop without overwrite', () => {
  const root = fixtureRoot(), options = optionsAt(root);
  mkdirSync(options.outputDir);
  assert.throws(() => runProjectionProvider(options), /EEXIST/);
  assert.deepEqual(readdirSync(options.outputDir), []);
  for (const name of ['INDEX.json', 'migration-model.json', 'projection-features.jsonl', 'provider.json', 'receipt.json']) {
    writeFileSync(join(options.outputDir, name), 'preserve', { flag: 'wx' });
  }
  assert.throws(() => runProjectionProvider(options), /EEXIST/);
  for (const name of readdirSync(options.outputDir)) {
    assert.equal(readFileSync(join(options.outputDir, name), 'utf8'), 'preserve');
  }
  const missingParent = join(root, 'missing-parent');
  assert.throws(() => runProjectionProvider({ ...options, outputDir: join(missingParent, 'output') }), /ENOENT/);
  assert.equal(existsSync(missingParent), false);
});

test('direct import has no filesystem, CLI, fit or output side effects', () => {
  const root = fixtureRoot(), options = optionsAt(root);
  const child = spawnSync(process.execPath, ['--input-type=module', '-e',
    'await import(' + JSON.stringify(SCRIPT_URL.href) + ');', '--', '--queries', options.queries,
    '--queries-sha256', options.queriesSha256, '--output-dir', options.outputDir], {
    cwd: root, encoding: 'utf8', env: { ...process.env, TEMP: root, TMP: root, TMPDIR: root },
  });
  assert.equal(child.error, undefined);
  assert.equal(child.status, 0, child.stderr);
  assert.equal(child.stdout, '');
  assert.equal(child.stderr, '');
  assert.deepEqual(readdirSync(root), ['queries.jsonl']);
});
