import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { spawnSync } from 'node:child_process';
import test from 'node:test';
import { LIVE_NETWORK_N2_DIMENSIONS, LIVE_NETWORK_N2_FORMAT, LIVE_NETWORK_N2_GROUPS, LIVE_NETWORK_N2_HEADS,
  chooseLiveAffectN2, failLiveNetworkN2, liveNetworkN2E64SourceVersion, liveNetworkN2TensorLayout, liveNetworkN2Groups,
  loadLiveNetworkN2, readLiveNetworkN2, readLiveNetworkN2Hidden, settleLiveNetworkN2, startLiveNetworkN2 } from '../src/affect-live-network-n2.ts';
import type { LiveNetworkN2E64Binding, LiveNetworkN2Event, LiveNetworkN2Group, LiveNetworkN2Manifest,
  LiveNetworkN2Observation, LiveNetworkN2Session, LiveNetworkN2Shape } from '../src/affect-live-network-n2.ts';
import { LIVE_AFFECT_NEUTRAL_MODULATION } from '../src/affect-live-state.ts';

// Pure synthetic forward tests: no trained model, microphone, network or native producer.
const sig = (x: number) => 1 / (1 + Math.exp(-x));
const near = (a: number, b: number, eps = 1e-12) => assert.ok(Math.abs(a - b) <= eps, `${a} != ${b}`);
const binding: LiveNetworkN2E64Binding = { modelSha256: '0'.repeat(64), preprocessVersion: 'synthetic-nolex-test-v1', language: 'zh' };
const versions = { native19: 'synthetic-native19-v1', B12: 'synthetic-B12-v1', D6: 'synthetic-D6-v1', E64: liveNetworkN2E64SourceVersion(binding) };
function artifact(options: Partial<LiveNetworkN2Shape> = {}, change: (t: Record<string, number[]>) => void = () => {}, withE = true) {
  const config: LiveNetworkN2Shape = { hidden: 1, projection: 1, layers: 1, gainMode: 'fixed', ...options };
  const layout = liveNetworkN2TensorLayout(config), t: Record<string, number[]> = {};
  for (const entry of layout) t[entry.name] = new Array<number>(entry.length).fill(entry.name.endsWith('.tauMs') ? 60_000 : 0);
  change(t);
  const bytes = new Uint8Array(4 * layout.reduce((s, x) => s + x.length, 0)), view = new DataView(bytes.buffer);
  for (const entry of layout) t[entry.name]!.forEach((v, i) => view.setFloat32(4 * (entry.offset + i), v, true));
  const sha = createHash('sha256').update(bytes).digest('hex');
  const manifest: LiveNetworkN2Manifest = { format: LIVE_NETWORK_N2_FORMAT, ...config, sourceVersions: { ...versions, ...(config.taskFeedbackProfile === undefined ? {} : { T15: 'core-task-feedback/1' }) },
    e64Binding: withE ? binding : null, weightsSha256: sha };
  return { bytes, sha, manifest, weights: loadLiveNetworkN2(manifest, bytes, sha) };
}
function observation(g: LiveNetworkN2Group, value = 0, ageMs: number | null = null, mask = true): LiveNetworkN2Observation {
  assert.ok(g !== 'V12', 'LEGACY_FIXTURE_HAS_NO_VISUAL_CAPTURE');
  const n = LIVE_NETWORK_N2_DIMENSIONS[g];
  return { sourceVersion: g === 'T15' ? 'core-task-feedback/1' : g === 'P16' ? 'core-physiology/1' : g === 'A12' ? 'ambient-attention/1' : versions[g], values: Array.from({ length: n }, (_, i) => i === 0 ? value : 0), mask: new Array<boolean>(n).fill(mask), ageMs };
}
function event(arrivalMs = 0, g: LiveNetworkN2Group = 'B12', value = 1, ageMs: number | null = null, externalStimulus = true): LiveNetworkN2Event {
  return { arrivalMs, externalStimulus, groups: { [g]: observation(g, value, ageMs) } };
}
function responseWeights(t: Record<string, number[]>) {
  t['groups.B12.weight']![0] = 1;
  t['layers.0.weight_ih']![2] = 1;
  t['heads.weight'] = new Array<number>(7).fill(2);
}
function sessionNear(a: LiveNetworkN2Session, b: LiveNetworkN2Session, eps = 1e-12) {
  a.hidden.forEach((row, l) => row.forEach((v, i) => near(v, b.hidden[l]![i]!, eps)));
  for (const name of ['predictions', 'excessRaw', 'excess'] as const) a[name].forEach((v, i) => near(v, b[name][i]!, eps));
  for (const k of Object.keys(a.modulation) as (keyof typeof a.modulation)[]) near(a.modulation[k], b.modulation[k], eps);
  assert.deepEqual([a.atMs, a.lastEventMs, a.lastExternalMs, a.mode, a.fallback, a.quietStreak, a.activeStreak],
    [b.atMs, b.lastEventMs, b.lastExternalMs, b.mode, b.fallback, b.quietStreak, b.activeStreak]);
}

test('the independent scalar count, fixed tensor order and seven conditional head names', () => {
  assert.deepEqual(LIVE_NETWORK_N2_HEADS, ['p1_10', 'p1_30', 'p1_120', 'p2_10', 'p2_30', 'p2_120', 'p3_next']);
  for (const layers of [1, 2] as const) {
    const H = 3, d = 2, fixed = liveNetworkN2TensorLayout({ hidden: H, projection: d, layers, gainMode: 'fixed' });
    const learned = liveNetworkN2TensorLayout({ hidden: H, projection: d, layers, gainMode: 'learned' });
    // Sum n=101, four [2n+2] projections with a bias and missing each, then gap.
    const expected = 220 * d + 3 * H * d + 3 * H * H + 7 * H
      + (layers - 1) * (6 * H * H + 7 * H) + 7 * H + 7;
    assert.equal(fixed.reduce((s, x) => s + x.length, 0), expected);
    assert.equal(learned.reduce((s, x) => s + x.length, 0) - expected, 4 * (d + H + 3));
    assert.equal(fixed.some(x => x.name.includes('gain')), false);
    assert.deepEqual(fixed.slice(0, 3).map(x => [x.name, x.shape]), [
      ['groups.native19.weight', [d, 40]], ['groups.native19.bias', [d]], ['groups.native19.missing', [d]]]);
    assert.deepEqual(fixed.at(-2)!.shape, [7, H]);
    fixed.forEach((x, i) => assert.equal(x.offset, i === 0 ? 0 : fixed[i - 1]!.offset + fixed[i - 1]!.length));
  }
});

test('one unit follows a hand calculation, keeps original state immutable, and maps only heads 1/4/6', () => {
  const a = artifact({}, t => { responseWeights(t); t['heads.weight'] = [9, 2, 8, 7, 3, 6, 4]; });
  const start = startLiveNetworkN2(a.weights, 1000), original = JSON.stringify(start);
  const got = readLiveNetworkN2(a.weights, start, 1000, [event(1000)]).session;
  const h = Math.tanh(1) / 2;
  near(got.hidden[0]![0]!, h);
  [9, 2, 8, 7, 3, 6, 4].forEach((w, i) => near(got.predictions[i]!, sig(w * h)));
  near(got.modulation.restBias, .5 - .2 * (2 * sig(2 * h) - 1));
  near(got.modulation.verbosity, .5 - .2 * (2 * sig(3 * h) - 1));
  near(got.modulation.riskAversion, .5 + .2 * (2 * sig(4 * h) - 1));
  assert.equal(JSON.stringify(start), original);
  assert.ok(Object.isFrozen(got) && Object.isFrozen(got.hidden) && Object.isFrozen(got.hidden[0]));
});

test('absent group, measured zero and present-but-missing coordinates are three different inputs', () => {
  const a = artifact({}, t => {
    t['groups.B12.weight']![12] = 2; t['groups.B12.missing']![0] = -2; t['layers.0.weight_ih']![2] = 1;
  });
  const read = (groups: LiveNetworkN2Event['groups']) => readLiveNetworkN2(a.weights, startLiveNetworkN2(a.weights, 0), 0,
    [{ arrivalMs: 0, externalStimulus: false, groups }]).session.hidden[0]![0]!;
  near(read({ D6: observation('D6') }), Math.tanh(-2) / 2);
  near(read({ B12: observation('B12', 0) }), Math.tanh(2) / 2);
  near(read({ B12: observation('B12', 987, null, false) }), 0);
});

test('age unknown and fresh zero are distinct, and delay does not backdate an arrival', () => {
  const a = artifact({}, t => {
    t['groups.B12.weight']![24] = 2; t['groups.B12.weight']![25] = 1; t['layers.0.weight_ih']![2] = 1;
  });
  const read = (age: number | null) => readLiveNetworkN2(a.weights, startLiveNetworkN2(a.weights, 1000), 31_000,
    [event(31_000, 'B12', 0, age)]).session;
  near(read(null).hidden[0]![0]!, 0);
  near(read(0).hidden[0]![0]!, Math.tanh(1) / 2);
  near(read(30_000).hidden[0]![0]!, Math.tanh(1 + 2 * Math.log1p(30) / Math.log1p(3600)) / 2);
  assert.deepEqual([read(30_000).atMs, read(30_000).lastEventMs], [31_000, 31_000]);
  assert.equal(read(90_000).mode, 'live'); // a sample may predate session start
});

test('two layers use the new lower state and reset gates the entire recurrent candidate bias', () => {
  const a = artifact({ layers: 2 }, t => {
    responseWeights(t); t['layers.1.weight_ih']![2] = 2; t['layers.1.bias_hh']![2] = 1;
  });
  const got = readLiveNetworkN2(a.weights, startLiveNetworkN2(a.weights, 0), 0, [event()]).session;
  const h0 = Math.tanh(1) / 2, h1 = Math.tanh(2 * h0 + .5) / 2;
  near(got.hidden[0]![0]!, h0); near(got.hidden[1]![0]!, h1); near(got.predictions[1]!, sig(2 * h1));
});

test('zero initialized learned gains are exactly fixed, without inactive fixed parameters', () => {
  for (const layers of [1, 2] as const) {
    const set = (t: Record<string, number[]>) => {
      for (const [k, values] of Object.entries(t)) {
        if (k.endsWith('.tauMs')) continue;
        if (k.includes('gain')) continue;
        values.forEach((_, i) => { values[i] = ((i * 7 + k.length) % 11 - 5) / 10; });
      }
    };
    const fixed = artifact({ hidden: 3, projection: 2, layers }, set), learned = artifact({ hidden: 3, projection: 2, layers, gainMode: 'learned' }, set);
    const events = [event(0), event(30_000, 'D6', .2, null, false), event(30_000, 'E64', .3, 1500, false), event(45_000, 'native19', 1)];
    assert.deepEqual(readLiveNetworkN2(fixed.weights, startLiveNetworkN2(fixed.weights, 0), 50_000, events).session,
      readLiveNetworkN2(learned.weights, startLiveNetworkN2(learned.weights, 0), 50_000, events).session);
  }
});

test('learned gain independently consumes projection, age-known, observed fraction and bias', () => {
  for (const component of ['gainProjection', 'gainAgeKnown', 'gainObservedFraction', 'gainBias'] as const) {
    const a = artifact({ gainMode: 'learned' }, t => { responseWeights(t); t[`groups.B12.${component}`]![0] = 2; });
    const obs = observation('B12', 1, 0), e: LiveNetworkN2Event = { arrivalMs: 0, externalStimulus: false, groups: { B12: obs } };
    const got = readLiveNetworkN2(a.weights, startLiveNetworkN2(a.weights, 0), 0, [e]).session;
    near(got.hidden[0]![0]!, Math.tanh(2 * sig(2)) / 2);
    if (component === 'gainAgeKnown') {
      const unknown = { ...e, groups: { B12: { ...obs, ageMs: null } } };
      near(readLiveNetworkN2(a.weights, startLiveNetworkN2(a.weights, 0), 0, [unknown]).session.hidden[0]![0]!, Math.tanh(1) / 2);
    }
    if (component === 'gainObservedFraction') {
      const half = { ...e, groups: { B12: { ...obs, mask: obs.mask.map((_, i) => i < 6) } } };
      near(readLiveNetworkN2(a.weights, startLiveNetworkN2(a.weights, 0), 0, [half]).session.hidden[0]![0]!, Math.tanh(2 * sig(1)) / 2);
    }
  }
});

test('every group gain reads the same old decayed top state; absent groups are never gated', () => {
  const a = artifact({ layers: 2, gainMode: 'learned' }, t => {
    responseWeights(t); t['groups.D6.weight']![0] = 1;
    t['layers.1.weight_ih']![2] = 1;
    t['groups.B12.gainHidden']![0] = 2; t['groups.D6.gainHidden']![0] = 3;
    t['groups.E64.missing']![0] = .5; t['groups.E64.gainBias']![0] = 100;
  });
  const first = readLiveNetworkN2(a.weights, startLiveNetworkN2(a.weights, 0), 0, [event()]).session;
  const oldLow = first.hidden[0]![0]! * Math.exp(-1), oldTop = first.hidden[1]![0]! * Math.exp(-1);
  const e: LiveNetworkN2Event = { arrivalMs: 60_000, externalStimulus: false, groups: { B12: observation('B12', 1), D6: observation('D6', 1) } };
  const got = readLiveNetworkN2(a.weights, first, 60_000, [e]).session;
  const x = 2 * sig(2 * oldTop) + 2 * sig(3 * oldTop) + .5;
  const low = .5 * Math.tanh(x) + .5 * oldLow, top = .5 * Math.tanh(low) + .5 * oldTop;
  near(got.hidden[0]![0]!, low); near(got.hidden[1]![0]!, top);
});

test('same-time arrival order is preserved and one read, per-event reads and extra quiet reads agree', () => {
  const a = artifact({ hidden: 2, projection: 2, layers: 2, gainMode: 'learned' }, t => {
    for (const [k, values] of Object.entries(t)) if (!k.endsWith('.tauMs')) values.forEach((_, i) => { values[i] = ((i * 13 + k.length * 3) % 17 - 8) / 10; });
  });
  const events = [event(1000, 'B12', 1, 0), event(3000, 'D6', -2, 500, false), event(3000, 'B12', .5, null),
    event(33_000, 'E64', -.3, 1500, false), event(100_000, 'native19', 1)];
  const whole = readLiveNetworkN2(a.weights, startLiveNetworkN2(a.weights, 0), 400_000, events).session;
  let split = startLiveNetworkN2(a.weights, 0);
  for (const e of events) {
    split = readLiveNetworkN2(a.weights, split, (split.atMs + e.arrivalMs) / 2, []).session;
    split = readLiveNetworkN2(a.weights, split, e.arrivalMs, [e]).session;
  }
  split = readLiveNetworkN2(a.weights, split, 250_000, []).session;
  split = readLiveNetworkN2(a.weights, split, 400_000, []).session;
  assert.equal(whole.mode, 'live'); sessionNear(whole, split);
  const swapped = readLiveNetworkN2(a.weights, startLiveNetworkN2(a.weights, 0), 400_000, [events[0]!, events[2]!, events[1]!, ...events.slice(3)]).session;
  assert.ok(whole.hidden.flat().some((v, i) => Math.abs(v - swapped.hidden.flat()[i]!) > 1e-10));
});

test('gap uses the last event, not a query; queries never apply projection, missing vectors or GRU', () => {
  const a = artifact({}, t => { t['gap.weight']![0] = 1; t['gap.bias']![0] = 1; t['layers.0.weight_ih']![2] = 1; });
  const start = startLiveNetworkN2(a.weights, 0), before = readLiveNetworkN2(a.weights, start, 20_000, []).session;
  assert.deepEqual(before.hidden, [[0]]); assert.equal(before.lastEventMs, 0);
  const got = readLiveNetworkN2(a.weights, before, 30_000, [event(30_000)]).session;
  near(got.hidden[0]![0]!, Math.tanh(1 + Math.log1p(30) / Math.log1p(3600)) / 2);
  const after = readLiveNetworkN2(a.weights, got, 90_000, []).session;
  near(after.hidden[0]![0]!, got.hidden[0]![0]! * Math.exp(-1));
});

test('continuing D/E samples do not defeat quiet cap, while an explicit external fact resets it', () => {
  const a = artifact({}, t => {
    responseWeights(t); t['groups.D6.weight']![0] = 1; t['groups.E64.weight']![0] = 1;
    t['heads.weight'] = new Array<number>(7).fill(20);
  });
  let state = readLiveNetworkN2(a.weights, startLiveNetworkN2(a.weights, 0), 0, [event()]).session;
  for (let i = 1; i <= 400; i++) state = readLiveNetworkN2(a.weights, state, i * 1500,
    [event(i * 1500, i % 2 ? 'D6' : 'E64', 1, 0, false)]).session;
  assert.equal(state.mode, 'live'); assert.equal(state.lastExternalMs, 0);
  assert.ok(state.predictions[1]! > .99 && state.excessRaw[1]! > .99);
  assert.deepEqual(state.excess, [0, 0, 0]); assert.deepEqual(state.modulation, LIVE_AFFECT_NEUTRAL_MODULATION);
  const reset = readLiveNetworkN2(a.weights, state, 600_000, [event(600_000)]).session;
  assert.equal(reset.lastExternalMs, 600_000); assert.ok(reset.excess[0]! > .99);
});

test('the cap endpoints and middle are a readout only, including saturated rest probabilities', () => {
  const a = artifact({}, t => { responseWeights(t); t['heads.bias'] = new Array<number>(7).fill(50); });
  const got = readLiveNetworkN2(a.weights, startLiveNetworkN2(a.weights, 0), 0, [event()]).session;
  assert.equal(a.weights.rest[1], 1); assert.equal(got.predictions[1], 1); assert.ok(got.excessRaw[1]! > .5);
  for (const [at, cap] of [[120_000, 1], [360_000, .5], [600_000, 0]]) {
    const current = readLiveNetworkN2(a.weights, got, at!, []).session;
    near(current.excess[0]!, Math.min(current.excessRaw[1]!, cap!));
    assert.equal(current.predictions.length, 7);
  }
});

test('strict artifact/source matching and E64 admission include preprocessing and held language', () => {
  const a = artifact();
  assert.throws(() => loadLiveNetworkN2({ ...a.manifest, format: 'affect-live-n1' }, a.bytes, a.sha));
  assert.throws(() => loadLiveNetworkN2({ ...a.manifest, extra: true }, a.bytes, a.sha));
  assert.throws(() => loadLiveNetworkN2({ ...a.manifest, e64Binding: { ...binding, language: 'en' } }, a.bytes, a.sha));
  assert.throws(() => loadLiveNetworkN2(a.manifest, a.bytes.subarray(4), a.sha));
  assert.throws(() => loadLiveNetworkN2(a.manifest, a.bytes, '1'.repeat(64)));
  const noE = artifact({}, () => {}, false);
  assert.equal(readLiveNetworkN2(noE.weights, startLiveNetworkN2(noE.weights, 0), 0, [event(0, 'E64')]).session.mode, 'fallback');
  const wrong = { ...event(), groups: { B12: { ...observation('B12'), sourceVersion: 'different-version' } } };
  assert.equal(readLiveNetworkN2(a.weights, startLiveNetworkN2(a.weights, 0), 0, [wrong]).session.mode, 'fallback');
  const sameBytesNewHandle = loadLiveNetworkN2(a.manifest, a.bytes, a.sha);
  assert.equal(readLiveNetworkN2(sameBytesNewHandle, startLiveNetworkN2(a.weights, 0), 0, [event()]).session.mode, 'fallback');
});

test('invalid times/shapes/nonfinite arithmetic fail neutral without partial mutation or later rearm', () => {
  const a = artifact({}, responseWeights), original = startLiveNetworkN2(a.weights, 1000);
  const bad: unknown[] = [event(999), event(2001), { ...event(1000), externalStimulus: 1 },
    { ...event(1000), groups: {} }, { ...event(1000), groups: { unknown: observation('B12') } },
    { ...event(1000), groups: { B12: { ...observation('B12'), mask: [] } } },
    { ...event(1000), groups: { B12: { ...observation('B12'), ageMs: -1 } } },
    { ...event(1000), groups: { B12: { ...observation('B12'), values: [NaN, ...new Array<number>(11).fill(0)] } } }];
  for (const e of bad) {
    const result = readLiveNetworkN2(a.weights, original, 2000, [e as LiveNetworkN2Event]).session;
    assert.equal(result.mode, 'fallback'); assert.deepEqual(result.hidden, original.hidden);
    assert.deepEqual(chooseLiveAffectN2(result), { source: 'neutral', modulation: LIVE_AFFECT_NEUTRAL_MODULATION });
    assert.equal(readLiveNetworkN2(a.weights, result, 3000, [event(3000)]).session.mode, 'fallback');
  }
  assert.equal(readLiveNetworkN2(a.weights, original, 2000, new Array<LiveNetworkN2Event>(257).fill(event(1000))).session.mode, 'fallback');
  const overflow = artifact({}, t => { responseWeights(t); t['groups.B12.weight']![0] = 1e30; });
  assert.equal(readLiveNetworkN2(overflow.weights, startLiveNetworkN2(overflow.weights, 0), 0, [event(0, 'B12', Number.MAX_VALUE)]).session.mode, 'fallback');
  assert.throws(() => artifact({}, t => { t['layers.0.tauMs']![0] = 0; }));
  assert.throws(() => artifact({}, t => { t['heads.bias']![0] = Infinity; }));
});

test('choice reporting: repeated quiet bias leaves the native network live and later events consumable', () => {
  const a = artifact({}, responseWeights);
  const before = readLiveNetworkN2(a.weights, startLiveNetworkN2(a.weights, 1000), 1000, [event(1000)]).session;
  let state = before;
  for (let i = 0; i < 8; i++) {
    state = settleLiveNetworkN2(state, { neutralChoice: 'SPEAK', choice: i % 2 ? 'SILENT' : 'REST' });
    assert.deepEqual([state.mode, state.fallback, state.quietStreak, state.activeStreak], ['live', null, i + 1, 0]);
    assert.equal(state.hidden, before.hidden); assert.equal(state.predictions, before.predictions);
    assert.equal(state.modulation, before.modulation); assert.ok(readLiveNetworkN2Hidden(a.weights, state));
    assert.deepEqual(chooseLiveAffectN2(state), { source: 'network', modulation: before.modulation });
  }
  const expected = readLiveNetworkN2(a.weights, before, 2000, [event(2000, 'B12', .2)]).session;
  const after = readLiveNetworkN2(a.weights, state, 2000, [event(2000, 'B12', .2)]).session;
  assert.deepEqual(after.hidden, expected.hidden); assert.deepEqual(after.predictions, expected.predictions);
  assert.deepEqual(after.modulation, expected.modulation); assert.equal(after.quietStreak, 8);
  assert.equal(after.lastEventMs, 2000); assert.ok(Object.isFrozen(after));
});

test('choice reporting: inverse-quiet active choices include thinking and action without implying speech', () => {
  const a = artifact({}, responseWeights);
  const before = readLiveNetworkN2(a.weights, startLiveNetworkN2(a.weights, 0), 0, [event(0)]).session;
  let state = before;
  const activeOptions = ['THINK', 'RECALL', 'ACT', 'SPEAK', 'ASK'] as const;
  for (let i = 0; i < 10; i++) {
    state = settleLiveNetworkN2(state, { neutralChoice: i % 2 ? 'SILENT' : 'REST', choice: activeOptions[i % activeOptions.length]! });
    assert.deepEqual([state.mode, state.fallback, state.quietStreak, state.activeStreak], ['live', null, 0, i + 1]);
    assert.equal(state.hidden, before.hidden); assert.equal(state.modulation, before.modulation);
  }
  assert.equal(settleLiveNetworkN2(state, { neutralChoice: null, choice: null }), state);
  state = settleLiveNetworkN2(state, { neutralChoice: 'ACT', choice: 'SILENT' });
  assert.deepEqual([state.quietStreak, state.activeStreak], [1, 0]);
  state = settleLiveNetworkN2(state, { neutralChoice: 'REST', choice: 'ACT' });
  assert.deepEqual([state.quietStreak, state.activeStreak], [0, 1]);
  state = settleLiveNetworkN2(state, { neutralChoice: 'THINK', choice: 'ASK' });
  assert.deepEqual([state.quietStreak, state.activeStreak], [0, 0]);
  for (const option of ['THINK', 'RECALL', 'ACT', 'REST', 'SILENT', 'SPEAK', 'ASK'] as const) {
    const same = settleLiveNetworkN2(before, { neutralChoice: option, choice: option });
    assert.deepEqual([same.quietStreak, same.activeStreak], [0, 0]);
  }
  assert.deepEqual([before.quietStreak, before.activeStreak], [0, 0]);
});

test('choice reporting: original numeric failure remains permanently neutral after either bias direction', () => {
  const a = artifact({}, responseWeights), start = startLiveNetworkN2(a.weights, 1000);
  assert.deepEqual(chooseLiveAffectN2(null), { source: 'neutral', modulation: LIVE_AFFECT_NEUTRAL_MODULATION });
  for (const choice of ['REST', 'SPEAK'] as const) {
    let state = readLiveNetworkN2(a.weights, start, 1000, [event(1000)]).session;
    for (let i = 0; i < 4; i++) state = settleLiveNetworkN2(state, { choice, neutralChoice: choice === 'REST' ? 'SPEAK' : 'REST' });
    assert.equal(state.mode, 'live');
    const failed = readLiveNetworkN2(a.weights, state, 999, []).session;
    assert.equal(failed.fallback?.reason, 'numeric'); assert.equal(readLiveNetworkN2Hidden(a.weights, failed), null);
    assert.deepEqual(failed.hidden, state.hidden);
    assert.deepEqual(chooseLiveAffectN2(failed), { source: 'neutral', modulation: LIVE_AFFECT_NEUTRAL_MODULATION });
    assert.equal(settleLiveNetworkN2(failed, { neutralChoice: 'SPEAK', choice: 'REST' }), failed);
    const later = readLiveNetworkN2(a.weights, failed, 2000, [event(2000)]).session;
    assert.equal(later.mode, 'fallback'); assert.equal(later.fallback?.reason, 'numeric');
    assert.deepEqual(later.hidden, failed.hidden);
  }
  assert.equal(settleLiveNetworkN2(start, { neutralChoice: null, choice: 'SPEAK' }).fallback?.reason, 'numeric');
  assert.equal(failLiveNetworkN2(start, -1).atMs, 1000);
});

test('copied export bytes cold-load in a fresh Node process with exactly the same two-layer session', () => {
  const a = artifact({ hidden: 3, projection: 2, layers: 2, gainMode: 'learned' }, t => {
    for (const [k, values] of Object.entries(t)) if (!k.endsWith('.tauMs')) values.forEach((_, i) => { values[i] = ((i * 3 + k.length) % 13 - 6) / 20; });
  });
  const events = [event(2000), event(2000, 'D6', .2, 1000, false), event(30_000, 'E64', .3, null, false)];
  const expected = readLiveNetworkN2(a.weights, startLiveNetworkN2(a.weights, 1000), 40_000, events).session;
  const moduleUrl = new URL('../src/affect-live-network-n2.ts', import.meta.url).href;
  const script = `import fs from 'node:fs'; import * as n from ${JSON.stringify(moduleUrl)};
    const a=JSON.parse(fs.readFileSync(0,'utf8')); const w=n.loadLiveNetworkN2(a.manifest,Buffer.from(a.bytes,'base64'),a.sha);
    process.stdout.write(JSON.stringify(n.readLiveNetworkN2(w,n.startLiveNetworkN2(w,1000),40000,a.events).session));`;
  const child = spawnSync(process.execPath, ['--input-type=module', '-e', script], {
    input: JSON.stringify({ manifest: a.manifest, bytes: Buffer.from(a.bytes).toString('base64'), sha: a.sha, events }),
    encoding: 'utf8', timeout: 10_000, maxBuffer: 1_000_000, windowsHide: true });
  assert.equal(child.error, undefined); assert.equal(child.signal, null); assert.equal(child.status, 0, child.stderr);
  assert.deepEqual(JSON.parse(child.stdout), expected);
});


const priorBaseline = () => ({ estimator: 'scene-macro-known-v1', probabilities: [.2, .3, .8, .1, .2, .4, .1],
  trainManifestSha256: '1'.repeat(64), labelRuleSha256: '2'.repeat(64) });
const priorLogit = (p: number) => { const q = Math.max(1e-6, Math.min(1 - 1e-6, p)); return Math.fround(Math.log(q) - Math.log1p(-q)); };
function priorArtifact(options: Partial<LiveNetworkN2Shape> = {}, probabilities = priorBaseline().probabilities) {
  const a = artifact(options, t => { responseWeights(t); t['heads.bias'] = probabilities.map(priorLogit); });
  const manifest = { ...a.manifest, format: 'affect-live-n2-prior-v1',
    readoutBaseline: { ...priorBaseline(), probabilities: [...probabilities] } };
  return { ...a, manifest, weights: loadLiveNetworkN2(manifest, a.bytes, a.sha) };
}

test('prior format anchors zero state and exposes a below-half conditional risk through the same n2 session', () => {
  const a = priorArtifact(), s = startLiveNetworkN2(a.weights, 1000);
  assert.equal(a.weights.format, 'affect-live-n2-prior-v1');
  priorBaseline().probabilities.forEach((p, i) => near(s.predictions[i]!, sig(priorLogit(p))));
  assert.deepEqual(s.modulation, LIVE_AFFECT_NEUTRAL_MODULATION);
  const quiet = readLiveNetworkN2(a.weights, s, 30_000, []).session;
  assert.deepEqual(quiet.predictions, s.predictions); assert.deepEqual(quiet.excessRaw, [0, 0, 0, 0, 0, 0, 0]);
  const next = readLiveNetworkN2(a.weights, s, 1000, [event(1000)]).session;
  assert.ok(next.predictions[6]! > a.weights.rest[6]! && next.predictions[6]! < .5);
  near(next.excessRaw[6]!, (next.predictions[6]! - a.weights.rest[6]!) / (1 - a.weights.rest[6]!));
  assert.ok(next.modulation.verbosity < .5 && next.modulation.riskAversion > .5);
  assert.equal(chooseLiveAffectN2(next).source, 'network');
});

test('prior format validates exact provenance, finite priors and every serialized frozen bias', () => {
  const a = priorArtifact();
  const bad: unknown[] = [
    { ...a.manifest, format: LIVE_NETWORK_N2_FORMAT },
    { ...a.manifest, readoutBaseline: undefined },
    { ...a.manifest, readoutBaseline: { ...a.manifest.readoutBaseline, estimator: 'posthoc' } },
    { ...a.manifest, readoutBaseline: { ...a.manifest.readoutBaseline, probabilities: [NaN, .3, .8, .1, .2, .4, .1] } },
    { ...a.manifest, readoutBaseline: { ...a.manifest.readoutBaseline, probabilities: [1.1, .3, .8, .1, .2, .4, .1] } },
    { ...a.manifest, readoutBaseline: { ...a.manifest.readoutBaseline, probabilities: [.3] } },
    { ...a.manifest, readoutBaseline: { ...a.manifest.readoutBaseline, trainManifestSha256: 'unknown' } },
    { ...a.manifest, readoutBaseline: { ...a.manifest.readoutBaseline, labelRuleSha256: 'unknown' } },
    { ...a.manifest, readoutBaseline: { ...a.manifest.readoutBaseline, extra: true } },
  ];
  const missing = { ...a.manifest } as Record<string, unknown>; delete missing.readoutBaseline; bad.push(missing);
  for (const m of bad) assert.throws(() => loadLiveNetworkN2(m, a.bytes, a.sha), /LIVE_NETWORK_N2_INPUT/);
  const changed = Uint8Array.from(a.bytes); new DataView(changed.buffer).setFloat32(changed.byteLength - 4, .1, true);
  const sha = createHash('sha256').update(changed).digest('hex');
  assert.throws(() => loadLiveNetworkN2({ ...a.manifest, weightsSha256: sha }, changed, sha), /LIVE_NETWORK_N2_INPUT/);
  const extreme = priorArtifact({}, [0, 1, .8, .1, .2, .4, .1]);
  assert.ok(extreme.weights.rest.every(p => p > 0 && p < 1));
});

test('prior metadata is copied without getters and does not change old-format output shape', () => {
  const a = priorArtifact(); const before = JSON.stringify(a.weights);
  a.manifest.readoutBaseline.probabilities[0] = .99;
  assert.equal(JSON.stringify(a.weights), before);
  let calls = 0;
  const probabilities = [.2, .3, .8, .1, .2, .4, .1];
  Object.defineProperty(probabilities, '0', { get() { calls++; return .2; }, enumerable: true });
  assert.throws(() => loadLiveNetworkN2({ ...a.manifest, readoutBaseline: { ...priorBaseline(), probabilities } }, a.bytes, a.sha));
  assert.equal(calls, 0);
  const old = artifact({}, responseWeights);
  assert.equal(Object.hasOwn(old.weights, 'readoutBaseline'), false);
  assert.equal(old.weights.format, LIVE_NETWORK_N2_FORMAT);
});

test('prior artifact cold-load preserves fixed or learned stacked queries and quiet behavior', () => {
  for (const gainMode of ['fixed', 'learned'] as const) {
    const a = priorArtifact({ hidden: 1, projection: 1, layers: 2, gainMode });
    const events = [event(2000), event(2000, 'D6', .2, 1000, false), event(30_000, 'B12', .3, null, false)];
    const start = startLiveNetworkN2(a.weights, 1000);
    const expected = readLiveNetworkN2(a.weights, start, 40_000, events).session;
    const first = readLiveNetworkN2(a.weights, start, 2000, events.slice(0, 2)).session;
    sessionNear(readLiveNetworkN2(a.weights, first, 40_000, events.slice(2)).session, expected);
    const moduleUrl = new URL('../src/affect-live-network-n2.ts', import.meta.url).href;
    const script = `import fs from 'node:fs'; import * as n from ${JSON.stringify(moduleUrl)};
      const a=JSON.parse(fs.readFileSync(0,'utf8')); const w=n.loadLiveNetworkN2(a.manifest,Buffer.from(a.bytes,'base64'),a.sha);
      process.stdout.write(JSON.stringify(n.readLiveNetworkN2(w,n.startLiveNetworkN2(w,1000),40000,a.events).session));`;
    const child = spawnSync(process.execPath, ['--input-type=module', '-e', script], {
      input: JSON.stringify({ manifest: a.manifest, bytes: Buffer.from(a.bytes).toString('base64'), sha: a.sha, events }),
      encoding: 'utf8', timeout: 10_000, maxBuffer: 1_000_000, windowsHide: true });
    assert.equal(child.error, undefined); assert.equal(child.signal, null); assert.equal(child.status, 0, child.stderr);
    assert.deepEqual(JSON.parse(child.stdout), expected);
  }
});


test('value consumers read the same immutable native hidden state without advancing or reviving it', () => {
  const a = artifact({}, responseWeights), b = artifact({}, responseWeights);
  const start = startLiveNetworkN2(a.weights, 0);
  const session = readLiveNetworkN2(a.weights, start, 2000, [event(1000)]).session;
  const before = JSON.stringify(session);
  const first = readLiveNetworkN2Hidden(a.weights, session);
  assert.ok(first);
  assert.equal(first.atMs, 2000);
  assert.equal(first.weightsSha256, a.sha);
  assert.strictEqual(first.topHidden, session.hidden.at(-1));
  assert.ok(Object.isFrozen(first) && Object.isFrozen(first.topHidden));
  assert.deepEqual(readLiveNetworkN2Hidden(a.weights, session), first);
  assert.equal(JSON.stringify(session), before);
  assert.equal(readLiveNetworkN2Hidden(a.weights, { ...session }), null);
  assert.equal(readLiveNetworkN2Hidden(b.weights, session), null);
  assert.equal(readLiveNetworkN2Hidden({ ...a.weights }, session), null);
  const fallback = readLiveNetworkN2(a.weights, session, 1999, []).session;
  assert.equal(fallback.mode, 'fallback');
  assert.equal(readLiveNetworkN2Hidden(a.weights, fallback), null);
});


function boundedArtifact(a: ReturnType<typeof artifact>) {
  const manifest = { ...a.manifest, transitionProfile: 'rms-bounded-v1' as const };
  return { ...a, manifest, weights: loadLiveNetworkN2(manifest, a.bytes, a.sha) };
}

test('retention: explicit T15 adds only its declared block and rejects missing or forged bindings', () => {
  const base = { hidden: 16, projection: 64, layers: 1, gainMode: 'learned' } as const;
  const old = liveNetworkN2TensorLayout(base), current = liveNetworkN2TensorLayout({ ...base, taskFeedbackProfile: 'observed-task-v1' });
  assert.equal(current.reduce((n, r) => n + r.length, 0) - old.reduce((n, r) => n + r.length, 0), 2259);
  assert.deepEqual(LIVE_NETWORK_N2_GROUPS, ['native19', 'B12', 'D6', 'E64']);
  assert.deepEqual(liveNetworkN2Groups({ taskFeedbackProfile: 'observed-task-v1' }), [...LIVE_NETWORK_N2_GROUPS, 'T15']);
  const a = artifact({ taskFeedbackProfile: 'observed-task-v1' });
  assert.deepEqual(current.filter(r => r.name.startsWith('groups.T15.')).map(r => r.shape),
    [[64, 32], [64], [64], [64], [16], [1], [1], [1]]);
  const { taskFeedbackProfile: _, ...without } = a.manifest;
  assert.throws(() => loadLiveNetworkN2(without, a.bytes, a.sha));
  const { T15: __, ...sources } = a.manifest.sourceVersions;
  assert.throws(() => loadLiveNetworkN2({ ...a.manifest, sourceVersions: sources }, a.bytes, a.sha));
  assert.throws(() => loadLiveNetworkN2({ ...a.manifest, sourceVersions: { ...sources, T15: 'other/1' } }, a.bytes, a.sha));
  for (const transitionProfile of [null, undefined, 'other'])
    assert.throws(() => loadLiveNetworkN2({ ...a.manifest, transitionProfile }, a.bytes, a.sha));
  assert.throws(() => loadLiveNetworkN2({ ...a.manifest, updateInitialization: 'chrono-4-32-v1' }, a.bytes, a.sha));
  const legacy = artifact();
  assert.equal(readLiveNetworkN2(legacy.weights, startLiveNetworkN2(legacy.weights, 0), 0, [event(0, 'T15')]).session.mode, 'fallback');
});

test('retention: RMS bound is after the complete group/missing/gap sum, without clipping', () => {
  const a = artifact({ projection: 2 }, t => {
    t['groups.B12.weight']![0] = 2; t['groups.B12.bias'] = [1, -1];
    t['groups.D6.missing'] = [1, 2]; t['gap.bias'] = [1, -2];
    t['layers.0.weight_ih']![4] = 1; t['layers.0.weight_ih']![5] = .5;
  });
  const b = boundedArtifact(a);
  const old = readLiveNetworkN2(a.weights, startLiveNetworkN2(a.weights, 0), 0, [event()]).session;
  const now = readLiveNetworkN2(b.weights, startLiveNetworkN2(b.weights, 0), 0, [event()]).session;
  // x=[5,-1], s=sqrt(1+(25+1)/2)=sqrt(14), n=tanh((5-.5)/s).
  near(old.hidden[0]![0]!, .5 * Math.tanh(4.5));
  near(now.hidden[0]![0]!, .5 * Math.tanh(4.5 / Math.sqrt(14)));
  assert.notEqual(old.hidden[0]![0], now.hidden[0]![0]);
  const huge = boundedArtifact(artifact({}, t => {
    t['groups.B12.weight']![0] = 1; t['layers.0.weight_ih']![2] = 1;
  }));
  const large = readLiveNetworkN2(huge.weights, startLiveNetworkN2(huge.weights, 0), 0, [event(0, 'B12', 1e300)]).session;
  assert.equal(large.mode, 'live'); near(large.hidden[0]![0]!, .5 * Math.tanh(1));
});

test('retention: same-time records remain distinct, chrono bias retains but accepts contradictory T15', () => {
  const setup = (t: Record<string, number[]>) => {
    t['groups.native19.weight']![0] = 1; t['groups.T15.weight']![2] = 1;
    t['layers.0.weight_ih']![2] = 1;
  };
  const a = artifact({ taskFeedbackProfile: 'observed-task-v1' }, setup);
  const c = artifact({ taskFeedbackProfile: 'observed-task-v1' }, t => { setup(t); t['layers.0.bias_ih']![1] = Math.log(3); });
  const cue = event(0, 'native19', 1, null, true);
  for (const candidate of [a, boundedArtifact(a), c, boundedArtifact(c)]) {
    const first = readLiveNetworkN2(candidate.weights, startLiveNetworkN2(candidate.weights, 0), 0, [cue]).session;
    const separate = [event(0, 'B12', 0, null, false), event(0, 'D6', 0, null, false), event(0, 'native19', 0, null, false)];
    const after = readLiveNetworkN2(candidate.weights, first, 0, separate).session;
    const joined = readLiveNetworkN2(candidate.weights, first, 0, [{ arrivalMs: 0, externalStimulus: false,
      groups: { B12: observation('B12'), D6: observation('D6'), native19: observation('native19') } }]).session;
    const z = candidate.sha === c.sha ? sig(Math.fround(Math.log(3))) : .5;
    near(after.hidden[0]![0]!, first.hidden[0]![0]! * z ** 3);
    near(joined.hidden[0]![0]!, first.hidden[0]![0]! * z);
    assert.notEqual(after.hidden[0]![0], joined.hidden[0]![0]);
    const negative = observation('T15'); const values = [...negative.values]; values[2] = -1;
    const revised = readLiveNetworkN2(candidate.weights, first, 0, [{ arrivalMs: 0, externalStimulus: false,
      groups: { T15: { ...negative, values } } }]).session;
    assert.ok(revised.hidden[0]![0]! < 0, 'new result must be incorporated, not discarded');
    assert.equal(revised.lastExternalMs, 0);
  }
});

test('retention: T15 survives sample filtering; arbitrary query splits, quiet and cold load agree', () => {
  const a = boundedArtifact(artifact({ hidden: 2, projection: 3, layers: 2, gainMode: 'learned', taskFeedbackProfile: 'observed-task-v1' }, t => {
    for (const [key, values] of Object.entries(t)) if (!key.endsWith('.tauMs'))
      values.forEach((_, i) => { values[i] = Math.sin(i + key.length) / 3; });
  }));
  const manifest = { ...a.manifest, measurementProfile: 'source-sample-v1' as const };
  const weights = loadLiveNetworkN2(manifest, a.bytes, a.sha);
  const first = event(1000, 'native19', 1, null, true);
  const dense = { ...event(1010, 'B12', .2, 400, false), groups: { B12: {
    ...observation('B12', .2, 400), measurement: { sourceEpoch: 'test', sampleSeq: 1 } } } };
  const task = event(1010, 'T15', .3, null, false), later = event(1037, 'T15', -.7, null, false);
  const events = [first, dense, task, later];
  const one = readLiveNetworkN2(weights, startLiveNetworkN2(weights, 1000), 2000, events).session;
  let split = readLiveNetworkN2(weights, startLiveNetworkN2(weights, 1000), 1005, [first]).session;
  split = readLiveNetworkN2(weights, split, 1010, [dense]).session;
  split = readLiveNetworkN2(weights, split, 1020, [task]).session;
  split = readLiveNetworkN2(weights, split, 2000, [later]).session;
  sessionNear(one, split); assert.equal(one.mode, 'live'); assert.equal(one.lastExternalMs, 1000);
  const duplicateMixed = { ...task, groups: { ...dense.groups, ...task.groups } };
  const pre = readLiveNetworkN2(weights, startLiveNetworkN2(weights, 1000), 1010, [first, dense]).session;
  const mixed = readLiveNetworkN2(weights, pre, 1010, [duplicateMixed]).session;
  sessionNear(mixed, readLiveNetworkN2(weights, pre, 1010, [task]).session);
  assert.equal(mixed.measurementReports![0]!.status, 'duplicate');
  const cold = loadLiveNetworkN2(manifest, Uint8Array.from(a.bytes), a.sha);
  assert.deepEqual(readLiveNetworkN2(cold, startLiveNetworkN2(cold, 1000), 2000, events).session, one);
  const quiet = readLiveNetworkN2(weights, one, 601000, [event(601000, 'T15', 1, null, false)]).session;
  assert.equal(quiet.lastExternalMs, 1000); assert.deepEqual(quiet.modulation, LIVE_AFFECT_NEUTRAL_MODULATION);
});
