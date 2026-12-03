import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { spawnSync } from 'node:child_process';
import test from 'node:test';
import { LIVE_NETWORK_N2_FORMAT, LIVE_NETWORK_N2_MEASUREMENT_PROFILE, liveNetworkN2TensorLayout,
  loadLiveNetworkN2, readLiveNetworkN2, settleLiveNetworkN2, startLiveNetworkN2 } from '../src/affect-live-network-n2.ts';
import type { LiveNetworkN2Event, LiveNetworkN2Observation, LiveNetworkN2Session } from '../src/affect-live-network-n2.ts';

const versions = { native19: 'synthetic/n', B12: 'synthetic/b', D6: 'synthetic/d', E64: 'disabled' };
const near = (a: number, b: number) => assert.ok(Math.abs(a - b) <= 1e-12, `${a} != ${b}`);
function artifact(aligned = true) {
  const shape = { hidden: 1, projection: 1, layers: 1, gainMode: 'fixed' } as const;
  const layout = liveNetworkN2TensorLayout(shape), last = layout.at(-1)!;
  const bytes = Buffer.alloc(4 * (last.offset + last.length));
  for (const item of layout) {
    if (item.name.endsWith('tauMs')) bytes.writeFloatLE(30_000, item.offset * 4);
    if (item.name === 'layers.0.bias_ih') bytes.writeFloatLE(Math.atanh(.8), (item.offset + 2) * 4);
  }
  const sha = createHash('sha256').update(bytes).digest('hex');
  const manifest = { format: LIVE_NETWORK_N2_FORMAT, ...shape, sourceVersions: versions, e64Binding: null, weightsSha256: sha,
    ...(aligned ? { measurementProfile: LIVE_NETWORK_N2_MEASUREMENT_PROFILE } : {}) };
  return { bytes, sha, manifest, weights: loadLiveNetworkN2(manifest, bytes, sha) };
}
function group(name: 'B12' | 'D6', seq: number, ageMs: number | null = 0, epoch = 'synthetic-epoch'): LiveNetworkN2Observation {
  const n = name === 'B12' ? 12 : 6;
  return { sourceVersion: versions[name], values: new Array<number>(n).fill(.2), mask: new Array<boolean>(n).fill(false), ageMs,
    measurement: { sourceEpoch: epoch, sampleSeq: seq } };
}
function event(at: number, seq: number, ageMs: number | null = at): LiveNetworkN2Event {
  return { arrivalMs: at, externalStimulus: false, groups: { D6: group('D6', seq, ageMs) } };
}
function numeric(a: LiveNetworkN2Session, b: LiveNetworkN2Session) {
  assert.equal(a.mode, 'live'); assert.equal(b.mode, 'live');
  a.hidden.forEach((h, l) => h.forEach((v, i) => near(v, b.hidden[l]![i]!)));
  for (const name of ['predictions', 'excessRaw', 'excess'] as const) a[name].forEach((v, i) => near(v, b[name][i]!));
  assert.deepEqual(a.modulation, b.modulation);
  assert.deepEqual([a.atMs, a.lastEventMs, a.lastExternalMs], [b.atMs, b.lastEventMs, b.lastExternalMs]);
}

test('profile is explicit, has no tensor delta, and the frozen legacy cadence counterexample remains', () => {
  const old = artifact(false), fresh = artifact();
  assert.deepEqual(old.bytes, fresh.bytes);
  assert.equal(old.sha, '0e8e050b65f1022fc4ad983070945eaff7d8ba72bb20d3d7e34e93cd80e54d15');
  assert.equal(Object.hasOwn(old.weights, 'measurementProfile'), false);
  const e = event(0, 0), { measurement: _identity, ...observation } = e.groups.D6!;
  const legacy = { ...e, groups: { D6: observation } };
  const start = startLiveNetworkN2(old.weights, 0);
  assert.equal(Object.hasOwn(start, 'measurementReports'), false);
  const first = readLiveNetworkN2(old.weights, start, 0, [legacy]).session;
  const quiet = readLiveNetworkN2(old.weights, first, 1000, []).session;
  const repeated = readLiveNetworkN2(old.weights, first, 1000, [{ ...legacy, arrivalMs: 1000 }]).session;
  near(quiet.hidden[0]![0]!, .3868864436458951); near(repeated.hidden[0]![0]!, .5934432253930833);
  assert.equal(Object.hasOwn(repeated, 'measurementReports'), false);
  for (const invalid of [null, 'dedup', undefined]) assert.throws(() => loadLiveNetworkN2(
    { ...old.manifest, measurementProfile: invalid }, old.bytes, old.sha));
  assert.equal(readLiveNetworkN2(old.weights, start, 0, [e]).session.mode, 'fallback');
  assert.equal(readLiveNetworkN2(fresh.weights, startLiveNetworkN2(fresh.weights, 0), 0, [legacy]).session.mode, 'fallback');
});

test('same physical sample is query-only even with changed age, masks all false, or external flag', () => {
  const a = artifact(), start = startLiveNetworkN2(a.weights, 0);
  const first = readLiveNetworkN2(a.weights, start, 0, [event(0, 7, null)]).session;
  const before = JSON.stringify(first), repeated = { ...event(1000, 7, 1900), externalStimulus: true };
  const input = JSON.stringify(repeated);
  const got = readLiveNetworkN2(a.weights, first, 1000, [repeated]).session;
  numeric(got, readLiveNetworkN2(a.weights, first, 1000, []).session);
  near(got.hidden[0]![0]!, .3868864436458951);
  assert.deepEqual(got.measurementReports, [{ group: 'D6', sourceEpoch: 'synthetic-epoch', sampleSeq: 7,
    arrivalMs: 1000, ageMs: 1900, status: 'duplicate' }]);
  assert.equal(JSON.stringify(first), before); assert.equal(JSON.stringify(repeated), input);
  const split = readLiveNetworkN2(a.weights, first, 500, []).session;
  numeric(got, readLiveNetworkN2(a.weights, split, 1000, [repeated]).session);
});

test('late first samples are consumed once and mixed duplicate/new groups equal the new-group stream', () => {
  const a = artifact(), start = startLiveNetworkN2(a.weights, 0);
  const first: LiveNetworkN2Event = { arrivalMs: 0, externalStimulus: false,
    groups: { B12: group('B12', 1), D6: group('D6', 3) } };
  const late = event(100, 2, 2500);
  const mixed: LiveNetworkN2Event = { arrivalMs: 200, externalStimulus: false,
    groups: { D6: group('D6', 3, null), B12: group('B12', 2, 900) } };
  const got = readLiveNetworkN2(a.weights, start, 300, [first, late, mixed]).session;
  const clean = readLiveNetworkN2(a.weights, start, 300,
    [first, late, { ...mixed, groups: { B12: mixed.groups.B12! } }]).session;
  numeric(got, clean);
  assert.deepEqual(got.measurementReports!.map(r => [r.group, r.sampleSeq, r.status, r.ageMs]), [
    ['B12', 1, 'new', 0], ['D6', 3, 'new', 0], ['D6', 2, 'new', 2500],
    ['B12', 2, 'new', 900], ['D6', 3, 'duplicate', null]]);
  assert.equal(got.lastEventMs, 200);
});

test('256 sequence positions retain holes; seen and unseen old entries never re-enter', () => {
  const a = artifact(); let state = startLiveNetworkN2(a.weights, 0);
  const sequence = [0, 255, 0, 256, 0, 1, 512, 256, 257, 511, 257];
  const expected = ['new', 'new', 'duplicate', 'new', 'out_of_window', 'new', 'new', 'out_of_window', 'new', 'new', 'duplicate'];
  sequence.forEach((seq, i) => {
    const previous = state;
    state = readLiveNetworkN2(a.weights, previous, i, [event(i, seq)]).session;
    assert.equal(state.measurementReports![0]!.status, expected[i]);
    if (expected[i] !== 'new') numeric(state, readLiveNetworkN2(a.weights, previous, i, []).session);
  });
  const high = readLiveNetworkN2(a.weights, state, 20, [event(20, Number.MAX_SAFE_INTEGER)]).session;
  assert.equal(high.mode, 'live');
  const old = readLiveNetworkN2(a.weights, high, 21, [event(21, 512)]).session;
  assert.equal(old.measurementReports![0]!.status, 'out_of_window');
  numeric(old, readLiveNetworkN2(a.weights, high, 21, []).session);
});

test('new identities may have identical values; payload/epoch conflicts and malformed duplicate inputs reject', () => {
  const a = artifact(), start = startLiveNetworkN2(a.weights, 0);
  const first = readLiveNetworkN2(a.weights, start, 0, [event(0, 5)]).session;
  const newSample = readLiveNetworkN2(a.weights, first, 1000, [event(1000, 6)]).session;
  near(newSample.hidden[0]![0]!, .5934432253930833);
  const mutations: ((e: LiveNetworkN2Event) => void)[] = [
    e => { (e.groups.D6!.values as number[])[0] = .3; },
    e => { (e.groups.D6!.mask as boolean[])[0] = true; },
  ];
  for (const mutate of mutations) {
    const bad = structuredClone(event(1000, 5)); mutate(bad);
    assert.equal(readLiveNetworkN2(a.weights, first, 1000, [bad]).session.mode, 'fallback');
  }
  const invalid = [
    { ...event(1000, 5), groups: { D6: group('D6', 5, 0, 'new-epoch') } },
    event(1000, -1), event(1000, 1.5), event(1000, Number.MAX_SAFE_INTEGER + 1),
    { ...event(1000, 5), groups: { D6: { ...group('D6', 5), sourceVersion: 'other' } } },
    { ...event(1000, 5), groups: { D6: { ...group('D6', 5), values: [NaN, 0, 0, 0, 0, 0] } } },
  ];
  for (const e of invalid) assert.equal(readLiveNetworkN2(a.weights, first, 1000, [e]).session.mode, 'fallback');
  // Rejected branches did not modify the original session's epoch or window.
  assert.equal(readLiveNetworkN2(a.weights, first, 1000, [event(1000, 5)]).session.measurementReports![0]!.status, 'duplicate');
});

test('independent groups, native facts, settlement, and immutable session branches retain their proper clocks', () => {
  const a = artifact(), initial = startLiveNetworkN2(a.weights, 0);
  const first: LiveNetworkN2Event = { arrivalMs: 0, externalStimulus: false,
    groups: { B12: group('B12', 1000), D6: group('D6', 0) } };
  const state = readLiveNetworkN2(a.weights, initial, 0, [first]).session;
  const settled = settleLiveNetworkN2(state, { neutralChoice: 'SILENT', choice: 'SILENT' });
  const same = readLiveNetworkN2(a.weights, settled, 1, [{ ...first, arrivalMs: 1 }]).session;
  assert.deepEqual(same.measurementReports!.map(r => r.status), ['duplicate', 'duplicate']);
  const branch = readLiveNetworkN2(a.weights, state, 1, [event(1, 1)]).session;
  assert.equal(branch.measurementReports![0]!.status, 'new');
  assert.equal(readLiveNetworkN2(a.weights, state, 2, [event(2, 1)]).session.measurementReports![0]!.status, 'new');
  const native: LiveNetworkN2Event = { arrivalMs: 10, externalStimulus: true,
    groups: { native19: { sourceVersion: versions.native19, values: Array(19).fill(0), mask: Array(19).fill(false), ageMs: null } } };
  const once = readLiveNetworkN2(a.weights, state, 10, [native]).session;
  const twice = readLiveNetworkN2(a.weights, once, 10, [native]).session;
  assert.notDeepEqual(once.hidden, twice.hidden); assert.equal(twice.lastExternalMs, 10);
  const quiet = readLiveNetworkN2(a.weights, twice, 600_010, [event(600_010, 0, null)]).session;
  assert.equal(quiet.lastExternalMs, 10); assert.deepEqual(quiet.excess, [0, 0, 0]);
});

test('invalid arrival order is not concealed by duplicate-only filtering', () => {
  const a = artifact(), start = startLiveNetworkN2(a.weights, 0);
  assert.equal(readLiveNetworkN2(a.weights, start, 20, [event(10, 1), event(9, 1)]).session.mode, 'fallback');
  assert.equal(readLiveNetworkN2(a.weights, start, 20, [event(0, 1), event(21, 1)]).session.mode, 'fallback');
});

test('a fresh Node loads the same profile/bytes and replays the same bounded sample sequence', () => {
  const a = artifact(), events = [event(0, 3, null), event(50, 2, 400), event(100, 3, 900), event(150, 300), event(200, 3)];
  const expected = readLiveNetworkN2(a.weights, startLiveNetworkN2(a.weights, 0), 300, events).session;
  const source = new URL('../src/affect-live-network-n2.ts', import.meta.url).href;
  const script = `import fs from 'node:fs'; const x=JSON.parse(fs.readFileSync(0,'utf8'));
    const M=await import(${JSON.stringify(source)}); const w=M.loadLiveNetworkN2(x.manifest,Buffer.from(x.bytes,'base64'),x.sha);
    console.log(JSON.stringify(M.readLiveNetworkN2(w,M.startLiveNetworkN2(w,0),300,x.events).session));`;
  const result = spawnSync(process.execPath, ['--experimental-strip-types', '--input-type=module', '-e', script], {
    input: JSON.stringify({ manifest: a.manifest, bytes: a.bytes.toString('base64'), sha: a.sha, events }),
    encoding: 'utf8', timeout: 30_000, maxBuffer: 1_000_000,
  });
  assert.equal(result.error, undefined); assert.equal(result.status, 0, result.stderr);
  assert.deepEqual(JSON.parse(result.stdout), expected);
});
