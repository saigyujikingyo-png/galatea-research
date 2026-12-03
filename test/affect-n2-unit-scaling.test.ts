import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import test from 'node:test';
import { LIVE_N2_INPUT_UNITS, N2_B12_UNIT_CENTERS, N2_B12_UNIT_SCALES, scaleN2MaskedValue } from '../src/affect-n2-unit-scaling.ts';
import { liveNetworkN2TensorLayout, loadLiveNetworkN2, readLiveNetworkN2, startLiveNetworkN2 } from '../src/affect-live-network-n2.ts';
import type { LiveNetworkN2Event, LiveNetworkN2Manifest } from '../src/affect-live-network-n2.ts';
const versions = { native19: 'synthetic-native', B12: 'synthetic-prosody-b/2', D6: 'synthetic-m1-d6', E64: 'disabled' };
function artifact(units = false, identity = false) {
  const shape = { hidden: 1, projection: 1, layers: 1 as const, gainMode: 'fixed' as const };
  const layout = liveNetworkN2TensorLayout(shape), bytes = new Uint8Array(4 * layout.reduce((n, t) => n + t.length, 0));
  const view = new DataView(bytes.buffer);
  for (const t of layout) for (let i = 0; i < t.length; i++) {
    const v = t.name.endsWith('.tauMs') ? 30000 : t.name === 'groups.B12.weight' && [4, 16, 24, 25].includes(i) ? .25
      : t.name === 'layers.0.weight_ih' && i === 2 ? 1 : t.name === 'heads.weight' ? .3 : 0;
    view.setFloat32(4 * (t.offset + i), v, true);
  }
  const sha = createHash('sha256').update(bytes).digest('hex');
  const manifest: LiveNetworkN2Manifest = { format: 'affect-live-n2', ...shape, sourceVersions: versions, e64Binding: null, weightsSha256: sha,
    ...(units ? { inputUnits: LIVE_N2_INPUT_UNITS } : {}), ...(identity ? { measurementProfile: 'source-sample-v1' as const } : {}) };
  return { bytes, sha, manifest, weights: loadLiveNetworkN2(manifest, bytes, sha) };
}
function ev(at: number, age: number | null, value = -32, mask = true, seq?: number): LiveNetworkN2Event {
  return { arrivalMs: at, externalStimulus: false, groups: { B12: { sourceVersion: versions.B12,
    values: Array.from({ length: 12 }, (_, i) => i === 4 ? value : 0), mask: Array.from({ length: 12 }, (_, i) => i === 4 && mask), ageMs: age,
    ...(seq === undefined ? {} : { measurement: { sourceEpoch: 'synthetic-epoch', sampleSeq: seq } }) } } };
}
test('fixed physical scales preserve masks and already dimensionless groups without clipping', () => {
  assert.deepEqual(N2_B12_UNIT_CENTERS, [0, 0, 0, 0, -28, 0, 0, 0, 0, 0, 0, 4.5]);
  assert.deepEqual(N2_B12_UNIT_SCALES, [12, 12, 12, 12, 5, 5, 5, 5, 2, 1, 1, 1.5]);
  assert.equal(scaleN2MaskedValue('B12', 4, -32, true), -.8);
  assert.equal(scaleN2MaskedValue('B12', 4, 0, true), 5.6);
  assert.equal(scaleN2MaskedValue('B12', 4, 0, false), 0);
  assert.equal(scaleN2MaskedValue('B12', 11, 0, true), -3);
  assert.equal(scaleN2MaskedValue('B12', 0, 240, true), 20);
  for (const group of ['native19', 'D6', 'E64'] as const) assert.equal(scaleN2MaskedValue(group, 0, -23, true), -23);
  assert.throws(() => scaleN2MaskedValue('B12', 0, Infinity, false));
});
test('manifest opt-in is explicit, immutable and does not change tensor bytes/layout', () => {
  const raw = artifact(), scaled = artifact(true);
  assert.deepEqual(raw.bytes, scaled.bytes); assert.equal(Object.hasOwn(raw.weights, 'inputUnits'), false);
  assert.equal(scaled.weights.inputUnits, LIVE_N2_INPUT_UNITS); assert(Object.isFrozen(scaled.weights));
  for (const invalid of [null, undefined, 'raw-v1', {}, 'physical-units-v2'])
    assert.throws(() => loadLiveNetworkN2({ ...raw.manifest, inputUnits: invalid }, raw.bytes, raw.sha));
});
test('actual native forward matches an independent centered-level scalar and missing is not observed zero', () => {
  const a = artifact(true); const read = (e: LiveNetworkN2Event) => readLiveNetworkN2(a.weights, startLiveNetworkN2(a.weights, 1000), 1000, [e]).session;
  // B12 db contribution -.8, mask 1, fresh-age-known 1, each weighted .25; GRU z=.5.
  assert.equal(read(ev(1000, 0)).hidden[0]![0], Math.tanh(.3) / 2);
  assert.equal(read(ev(1000, null, 99, false)).hidden[0]![0], 0);
  assert.notEqual(read(ev(1000, null, 0, true)).hidden[0]![0], 0);
});
test('unit conversion leaves unknown/fresh age distinction, arrival time and physical sample dedup unchanged', () => {
  const a = artifact(true, true); const begin = startLiveNetworkN2(a.weights, 1000), e = ev(31000, 30000, -32, true, 1);
  const first = readLiveNetworkN2(a.weights, begin, 31000, [e]).session;
  const duplicate = readLiveNetworkN2(a.weights, first, 32000, [ev(32000, 31000, -32, true, 1)]).session;
  const query = readLiveNetworkN2(a.weights, first, 32000, []).session;
  assert.deepEqual(duplicate.hidden, query.hidden); assert.deepEqual(duplicate.predictions, query.predictions);
  assert.equal(duplicate.lastEventMs, 31000); assert.equal(duplicate.measurementReports?.[0]?.status, 'duplicate');
  assert.equal(begin.atMs, 1000); assert.equal(first.atMs, 31000); assert.equal(first.measurementReports?.[0]?.ageMs, 30000);
  const fresh = readLiveNetworkN2(a.weights, begin, 31000, [ev(31000, 0, -32, true, 2)]).session;
  const unknown = readLiveNetworkN2(a.weights, begin, 31000, [ev(31000, null, -32, true, 2)]).session;
  assert.notDeepEqual(fresh.hidden, unknown.hidden);
});
test('raw default retains prior scalar arithmetic, while a cold units load preserves split-query state', () => {
  const raw = artifact();const old = readLiveNetworkN2(raw.weights, startLiveNetworkN2(raw.weights, 0), 0, [ev(0, 0)]).session;
  assert.equal(old.hidden[0]![0], Math.tanh((-32 + 1 + 1) * .25) / 2);
  const a = artifact(true), cold = loadLiveNetworkN2(JSON.parse(JSON.stringify(a.manifest)), a.bytes.slice(), a.sha);
  const one = readLiveNetworkN2(a.weights, startLiveNetworkN2(a.weights, 1000), 32000, [ev(31000, 30000)]).session;
  let split = readLiveNetworkN2(cold, startLiveNetworkN2(cold, 1000), 21000, []).session;
  split = readLiveNetworkN2(cold, split, 32000, [ev(31000, 30000)]).session;
  assert.deepEqual(split.hidden, one.hidden); assert.deepEqual(split.predictions, one.predictions);
});
