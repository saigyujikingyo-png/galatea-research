import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { readFileSync, writeFileSync } from 'node:fs';
import { rankFusion, uniformFusionModel } from '../../src/multimodal-memory-fusion.ts';

const [, , inputPath, outPath] = process.argv;
if (!inputPath || !outPath) throw new Error('usage: node grade.mjs FEATURES.json RESULT.json');
const original = readFileSync(inputPath);
const captured = JSON.parse(original);
const hash = bytes => createHash('sha256').update(bytes).digest('hex');
const pins = JSON.parse(readFileSync(new URL('./model-pins.json', import.meta.url), 'utf8'));
assert.deepEqual(captured.source, pins);
assert.deepEqual(Object.keys(captured.features).sort(), ['afternoon', 'morning', 'query']);
assert.equal(captured.schema, 1);
assert.equal(captured.device, 'cpu');
assert.equal(new Set(captured.rgb_sha256).size, 12);
for (const rows of Object.values(captured.features)) {
  assert.equal(rows.length, 12);
  for (const row of rows) {
    assert.equal(row.length, 384);
    assert.ok(row.every(Number.isFinite));
  }
}
const profile = Object.keys(pins).sort().map(key => pins[key]).join('.');
const model = uniformFusionModel();

function item(id, imageIndex, view, spaceId = profile) {
  const source = { id: 'pixels-' + id, revision: 1 };
  const values = captured.features[view][imageIndex];
  const features = [{ modality: 'image', spaceId, values, quality: 1,
    missingMask: values.map(() => false), provenance: { mediaSourceRef: source,
      encoderId: 'dinov2-small', encoderRevision: captured.source['model.safetensors'], kind: 'embedding' } }];
  const scene = { version: 2, ref: { id, revision: 1 }, scopeRef: 'synthetic',
    epoch: { generation: 0, consentRevision: 0 }, occurredAt: null, recordedAt: 1,
    applicability: { from: null, to: null }, sourceRefs: [source], tracks: [], objects: [],
    claims: [], relations: [], anchors: [], geometry: { kind: 'unknown' }, residuals: [] };
  return { id, scene, features, objects: [] };
}

function runCase(caseId, query, episodes, askedPeriod, revoked, expected) {
  // The current-view check applies to both arms before any score or source selection.
  const isCurrent = candidate => candidate.id !== revoked;
  const score = subset => rankFusion(query, subset.map(e => e.item), model, isCurrent)
    .filter(hit => hit.score !== null).map(({id, score}) => ({id, score}));
  const baseline = score(episodes);
  const bound = score(askedPeriod ? episodes.filter(e => e.period === askedPeriod) : episodes);
  const vectorPick = baseline[0]?.id ?? null;
  const tied = bound.length > 1 && Math.abs(bound[0].score - bound[1].score) <= 1e-12;
  const eventPick = tied ? null : bound[0]?.id ?? null;
  return {caseId, expected, candidateOrder: episodes.map(e => e.item.id), vectorPick, eventPick,
    visualScores: baseline, boundScores: bound};
}

const rows = [];
for (let i = 0; i < 12; i++) {
  const id = 'scene-' + String(i).padStart(2, '0');
  // Stable IDs are independent of the query. Reverse which ID is morning in half the scenes.
  const morning = item(id + (i % 2 ? '-b' : '-a'), i, 'morning');
  const afternoon = item(id + (i % 2 ? '-a' : '-b'), i, 'afternoon');
  const episodes = [{period: 'morning', item: morning}, {period: 'afternoon', item: afternoon}];
  const q = item(id + '-query', i, 'query');
  const distractor = item(afternoon.id, (i + 1) % 12, 'afternoon');
  const distinct = [episodes[0], {period: 'afternoon', item: distractor}];
  if (i % 2) distinct.reverse();
  rows.push(runCase(id + '/distinct', q, distinct, null, null, morning.id));
  rows.push(runCase(id + '/am', q, episodes, 'morning', null, morning.id));
  rows.push(runCase(id + '/pm', q, episodes, 'afternoon', null, afternoon.id));
  rows.push(runCase(id + '/unspecified', q, episodes, null, null, null));
  rows.push(runCase(id + '/revoked', q, episodes, 'morning', morning.id, null));
  rows.push(runCase(id + '/wrong-space', item(id + '-foreign', i, 'query', profile + '-incompatible'), episodes, null, null, null));
}

const groups = {};
for (const row of rows) {
  const group = row.caseId.split('/')[1];
  const totals = groups[group] ??= {n: 0, vector: {correct:0, falseAttribution:0, missed:0},
    bound: {correct:0, falseAttribution:0, missed:0}};
  totals.n++;
  for (const [field, arm] of [['vectorPick', 'vector'], ['eventPick', 'bound']]) {
    const pick = row[field];
    if (pick === row.expected) totals[arm].correct++;
    else if (pick === null) totals[arm].missed++;
    else totals[arm].falseAttribution++;
  }
}
const repeatCount = captured.features.query.filter((v, i) =>
  ['morning', 'afternoon'].every(view => v.every((x, j) => Object.is(x, captured.features[view][i][j])))).length;
const result = {schema:1, featureReceipt:hash(original), sources:captured.source, toolchain:{
  torch:captured.torch, transformers:captured.transformers, node:process.version},
  bitIdenticalNumberRowsAcrossThreePasses:repeatCount, groups, rows};
writeFileSync(outPath, JSON.stringify(result, null, 2) + '\n', {flag: 'wx'});
console.log(JSON.stringify({rows:rows.length, repeatCount, groups}));
