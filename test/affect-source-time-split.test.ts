import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import test from 'node:test';
import { liveNetworkN2TensorLayout, loadLiveNetworkN2, startLiveNetworkN2,
  readLiveNetworkN2, settleLiveNetworkN2, LIVE_NETWORK_N2_WRITE_PROFILE,
  LIVE_NETWORK_N2_TASK_PROFILE, LIVE_NETWORK_N2_MEASUREMENT_PROFILE } from '../src/affect-live-network-n2.ts';
import type { LiveNetworkN2Observation, LiveNetworkN2Event,
  LiveNetworkN2Session } from '../src/affect-live-network-n2.ts';

const versions = { native19: 'synthetic-native/1', B12: 'synthetic-B/1', D6: 'synthetic-D/1',
  E64: 'synthetic-disabled/1', T15: 'core-task-feedback/1' };
type FixtureGroup = keyof typeof versions;
const dimensions = { native19: 19, B12: 12, D6: 6, E64: 64, T15: 15 };
function fixture(split = true, missingD = 0) {
  const config = { hidden: 2, projection: 1, layers: 1 as const, gainMode: 'fixed' as const,
    taskFeedbackProfile: LIVE_NETWORK_N2_TASK_PROFILE } as const;
  const layout = liveNetworkN2TensorLayout(config);
  const data = new Float32Array(layout.reduce((n, r) => n + r.length, 0));
  const set = (name: string, index: number, value: number) => { data[layout.find(r => r.name === name)!.offset + index] = value; };
  for (const g of Object.keys(dimensions)) set(`groups.${g}.weight`, g === 'T15' ? 2 : 0, 1);
  set('groups.D6.missing', 0, missingD);
  set('layers.0.weight_ih', 4, 1); set('layers.0.weight_ih', 5, 1);
  set('layers.0.tauMs', 0, 10000); set('layers.0.tauMs', 1, 10000);
  const bytes = new Uint8Array(data.buffer);
  const sha = createHash('sha256').update(bytes).digest('hex');
  const manifest = { format: 'affect-live-n2', ...config, sourceVersions: versions, e64Binding: null,
    measurementProfile: LIVE_NETWORK_N2_MEASUREMENT_PROFILE, weightsSha256: sha,
    ...(split ? { writeProfile: LIVE_NETWORK_N2_WRITE_PROFILE } : {}) };
  return { manifest, bytes, sha, weights: loadLiveNetworkN2(manifest, bytes, sha) };
}
function obs(g: FixtureGroup, value: number, seq = 0): LiveNetworkN2Observation {
  const values = new Array<number>(dimensions[g]).fill(0), mask = new Array<boolean>(dimensions[g]).fill(false);
  if (g === 'T15') { values[0] = values[3] = 1; values[2] = value; mask[0] = mask[2] = mask[3] = true; }
  else { values[0] = value; mask[0] = true; }
  return { sourceVersion: versions[g], values, mask, ageMs: null,
    ...(g === 'B12' || g === 'D6' ? { measurement: { sourceEpoch: `synthetic-${g}`, sampleSeq: seq } } : {}) };
}
function event(t: number, g: FixtureGroup, value: number, seq = 0): LiveNetworkN2Event {
  return { arrivalMs: t, externalStimulus: false, groups: { [g]: obs(g, value, seq) } };
}
function near(a: number, b: number) { assert.ok(Math.abs(a-b) < 2e-14, `${a} != ${b}`); }
function same(a: LiveNetworkN2Session, b: LiveNetworkN2Session) {
  assert.equal(a.mode, 'live'); assert.equal(b.mode, 'live');
  for (let i = 0; i < 2; i++) near(a.hidden[0]![i]!, b.hidden[0]![i]!);
}
const initial = Math.tanh(1)/2;

test('write profile is explicit, shape-limited and leaves weights/layout unchanged', () => {
  const a = fixture(), b = fixture(false);
  assert.deepEqual(a.bytes, b.bytes); assert.equal(a.sha, b.sha);
  for (const patch of [{ writeProfile: 'other' }, { layers: 2 }, { hidden: 3 },
    { measurementProfile: undefined }, { taskFeedbackProfile: undefined }]) {
    assert.throws(() => loadLiveNetworkN2({ ...a.manifest, ...patch }, a.bytes, a.sha));
  }
  assert.equal(Object.hasOwn(b.weights, 'writeProfile'), false);
});

test('same-time new sample preserves slow but actually writes fast; T15 immediately writes both', () => {
  const { weights: w } = fixture();
  const first = readLiveNetworkN2(w, startLiveNetworkN2(w, 0), 0, [event(0, 'B12', 1)]).session;
  const next = readLiveNetworkN2(w, first, 0, [event(0, 'B12', 0, 1)]).session;
  near(first.hidden[0]![0]!, initial); near(next.hidden[0]![0]!, initial); near(next.hidden[0]![1]!, initial/2);
  const result = readLiveNetworkN2(w, next, 0, [event(0, 'T15', -1)]).session;
  near(result.hidden[0]![0]!, (-Math.tanh(1)+initial)/2);
  near(result.hidden[0]![1]!, (-Math.tanh(1)+initial/2)/2);
});

test('source elapsed crosses query partitions instead of resetting at each read', () => {
  const { weights: w } = fixture(); const start = startLiveNetworkN2(w, 0);
  const first = readLiveNetworkN2(w, start, 0, [event(0, 'B12', 1)]).session;
  const one = readLiveNetworkN2(w, first, 4000, [event(4000, 'B12', 0, 1)]).session;
  const query = readLiveNetworkN2(w, first, 1700.125, []).session;
  const split = readLiveNetworkN2(w, query, 4000, [event(4000, 'B12', 0, 1)]).session;
  same(one, split); near(one.hidden[0]![0]!, initial*Math.exp(-.45));
  near(one.hidden[0]![1]!, initial*Math.exp(-.4)/2);
  const settled = settleLiveNetworkN2(query, { neutralChoice: 'SPEAK', choice: 'SPEAK' });
  same(split, readLiveNetworkN2(w, settled, 4000, [event(4000, 'B12', 0, 1)]).session);
});

test('constant zero candidate has density-independent slow carry, while fast carry differs', () => {
  const { weights: w } = fixture();
  const first = readLiveNetworkN2(w, startLiveNetworkN2(w, 0), 0, [event(0, 'B12', 1)]).session;
  const one = readLiveNetworkN2(w, first, 4000, [event(4000, 'B12', 0, 1)]).session;
  const four = readLiveNetworkN2(w, first, 4000, [1,2,3,4].map(i => event(i*1000, 'B12', 0, i))).session;
  near(one.hidden[0]![0]!, four.hidden[0]![0]!);
  near(four.hidden[0]![1]!, initial*Math.exp(-.4)/16);
  assert.notEqual(one.hidden[0]![1], four.hidden[0]![1]);
});

test('late first source is explicitly an ordinary learned-gate write and can overwrite slow history', () => {
  const { weights: w } = fixture();
  const first = readLiveNetworkN2(w, startLiveNetworkN2(w, 0), 0, [event(0, 'B12', 1)]).session;
  const late = readLiveNetworkN2(w, first, 4000, [event(4000, 'D6', 0)]).session;
  near(late.hidden[0]![0]!, initial*Math.exp(-.4)/2);
  const ordinary = readLiveNetworkN2(w, first, 4000, [event(4000, 'B12', 0, 1)]).session;
  assert.ok(late.hidden[0]![0]! < ordinary.hidden[0]![0]!);
  const merged: LiveNetworkN2Event = { arrivalMs: 0, externalStimulus: false, groups: { B12: obs('B12', 1), D6: obs('D6', 1) } };
  const both = readLiveNetworkN2(w, startLiveNetworkN2(w, 0), 0, [merged]).session;
  near(both.hidden[0]![0]!, Math.tanh(2)/2); // one event, not two GRU updates
});

test('duplicates do not consume source time and immutable branches retain their own clocks', () => {
  const { weights: w } = fixture();
  const first = readLiveNetworkN2(w, startLiveNetworkN2(w, 0), 0, [event(0, 'B12', 1)]).session;
  const saved = JSON.stringify(first);
  const duplicate = readLiveNetworkN2(w, first, 2000, [event(2000, 'B12', 1)]).session;
  assert.equal(duplicate.measurementReports![0]!.status, 'duplicate');
  const withDuplicate = readLiveNetworkN2(w, duplicate, 4000, [event(4000, 'B12', 0, 1)]).session;
  same(withDuplicate, readLiveNetworkN2(w, first, 4000, [event(4000, 'B12', 0, 1)]).session);
  readLiveNetworkN2(w, first, 2000, [event(2000, 'D6', 0)]);
  assert.equal(JSON.stringify(first), saved);
  const later = readLiveNetworkN2(w, first, 4000, [event(4000, 'D6', 0)]).session;
  near(later.hidden[0]![0]!, initial*Math.exp(-.4)/2);
});

test('source clocks are independent and current multi-source elapsed is divided by four', () => {
  const { weights: w } = fixture();
  const first = readLiveNetworkN2(w, startLiveNetworkN2(w, 0), 1000, [event(0, 'B12', 1), event(1000, 'D6', 1)]).session;
  const next = readLiveNetworkN2(w, first, 5000, [{ arrivalMs: 5000, externalStimulus: false,
    groups: { B12: obs('B12', 0, 1), D6: obs('D6', 0, 1) } }]).session;
  near(next.hidden[0]![0]!, first.hidden[0]![0]!*Math.exp(-.4)*Math.exp(-.5*2250/10000));
  const cold = loadLiveNetworkN2(fixture().manifest, fixture().bytes, fixture().sha);
  same(readLiveNetworkN2(w, startLiveNetworkN2(w, 0), 1000, [event(0, 'B12', 1)]).session,
    readLiveNetworkN2(cold, startLiveNetworkN2(cold, 0), 1000, [event(0, 'B12', 1)]).session);
});

test('missing is not observed zero and invalid input permanently falls back without partial mutation', () => {
  const f = fixture(); const s = startLiveNetworkN2(f.weights, 0);
  const bad = { ...event(0, 'B12', 1), arrivalMs: Number.NaN };
  const failed = readLiveNetworkN2(f.weights, s, 1, [bad]).session;
  assert.equal(failed.mode, 'fallback'); assert.deepEqual(s.hidden, [[0,0]]);
  const valid = readLiveNetworkN2(f.weights, failed, 2, [event(2, 'B12', 1)]).session;
  assert.equal(valid.mode, 'fallback'); assert.deepEqual(valid.hidden, [[0,0]]);
  const missing = { ...obs('B12', 1), mask: new Array<boolean>(12).fill(false) };
  const masked = readLiveNetworkN2(f.weights, s, 0, [{ arrivalMs: 0, externalStimulus: false, groups: { B12: missing } }]).session;
  near(masked.hidden[0]![0]!, 0);
  const distinct = fixture(true, 1).weights;
  const absent = readLiveNetworkN2(distinct, startLiveNetworkN2(distinct, 0), 0, [event(0, 'native19', 0)]).session;
  const present = readLiveNetworkN2(distinct, startLiveNetworkN2(distinct, 0), 0, [{ arrivalMs: 0, externalStimulus: false,
    groups: { native19: obs('native19', 0), D6: obs('D6', 0) } }]).session;
  near(absent.hidden[0]![0]!, initial); near(present.hidden[0]![0]!, 0);
});