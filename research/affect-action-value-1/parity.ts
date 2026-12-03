/** CPU-only reference consumer of actual native f32 artifacts; no policy or model calls. */
import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { loadLiveNetworkN2, readLiveNetworkN2, readLiveNetworkN2Hidden, startLiveNetworkN2 } from '../../src/affect-live-network-n2.ts';
import type { LiveNetworkN2Event } from '../../src/affect-live-network-n2.ts';
import { captureActionValueGoal, loadActionValue, readActionValues } from '../../src/cognitive-action-value.ts';
const sha = (bytes: Uint8Array) => createHash('sha256').update(bytes).digest('hex');
const args = process.argv.slice(2), values = new Map<string, string>();
assert.equal(args.length, 8);
for (let i = 0; i < args.length; i += 2) {
  assert.ok(['--native', '--bundle-sha', '--input', '--output'].includes(args[i]!));
  assert.ok(!values.has(args[i]!)); values.set(args[i]!, args[i + 1]!);
}
const root = values.get('--native')!, bundleBytes = readFileSync(join(root, 'bundle.json'));
assert.equal(sha(bundleBytes), values.get('--bundle-sha'));
const bundle = JSON.parse(bundleBytes.toString('utf8'));
assert.equal(bundle.format, 'affect-action-value-bundle-v1');
assert.ok(['P', 'I', 'MC'].includes(bundle.arm));
const backboneManifestBytes = readFileSync(join(root, 'backbone', 'manifest.json'));
assert.equal(sha(backboneManifestBytes), bundle.backbone.manifestSha256);
const backboneManifest = JSON.parse(backboneManifestBytes.toString('utf8'));
const backbone = loadLiveNetworkN2(backboneManifest, readFileSync(join(root, 'backbone', 'weights.f32')), bundle.backbone.weightsSha256);
assert.equal(bundle.value === null, bundle.arm === 'P');
let value = null;
if (bundle.value !== null) {
  const manifestBytes = readFileSync(join(root, 'value', 'manifest.json'));
  assert.equal(sha(manifestBytes), bundle.value.manifestSha256);
  const manifest = JSON.parse(manifestBytes.toString('utf8'));
  // The hidden read contains a weight hash, not original manifest bytes. Bind the
  // latter here at the real file-loading boundary, before using the pure head.
  assert.deepEqual(manifest.backbone, { format: backboneManifest.format,
    manifestSha256: bundle.backbone.manifestSha256, weightsSha256: bundle.backbone.weightsSha256 });
  assert.equal(manifest.target, bundle.arm === 'I' ? 'immediate' : 'monte-carlo');
  value = loadActionValue(manifest, readFileSync(join(root, 'value', 'weights.f32')), bundle.value.weightsSha256);
}
const inputBytes = readFileSync(values.get('--input')!), input = JSON.parse(inputBytes.toString('utf8'));
assert.deepEqual(Object.keys(input).sort(), ['events', 'points', 'startMs']);
assert.ok(Array.isArray(input.events) && Array.isArray(input.points));
const events = input.events as LiveNetworkN2Event[];
let session = startLiveNetworkN2(backbone, input.startMs), cut = 0;
const rows = [];
for (const point of input.points) {
  assert.deepEqual(Object.keys(point).sort(), ['atMs', 'eventCut', 'goal']);
  assert.ok(Number.isSafeInteger(point.eventCut) && point.eventCut >= cut && point.eventCut <= events.length);
  assert.ok(point.eventCut === events.length || events[point.eventCut]!.arrivalMs >= point.atMs);
  session = readLiveNetworkN2(backbone, session, point.atMs, events.slice(cut, point.eventCut)).session; cut = point.eventCut;
  const hidden = readLiveNetworkN2Hidden(backbone, session); assert.ok(hidden);
  const utilities = value === null || point.goal === null ? null : readActionValues(value, hidden, captureActionValueGoal(point.goal));
  rows.push({ atMs: session.atMs, hidden: session.hidden, predictions: session.predictions,
    utilities: utilities === null ? null : ['THINK', 'RECALL', 'SPEAK', 'ASK', 'ACT', 'REST', 'SILENT'].map(k => utilities[k as keyof typeof utilities]) });
}
writeFileSync(values.get('--output')!, JSON.stringify({ pid: process.pid, dtype: 'native-f64',
  inputSha256: sha(inputBytes), bundleSha256: values.get('--bundle-sha'), rows }, null, 2) + '\n', { flag: 'wx' });
