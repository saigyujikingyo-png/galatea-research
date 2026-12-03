import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import test from 'node:test';
import { chooseLiveAffect, failLiveNetwork, loadLiveNetwork, readLiveNetwork, settleLiveNetwork, startLiveNetwork, toBaselineEvents,
  LIVE_NETWORK_FORMAT, LIVE_NETWORK_KINDS, LIVE_NETWORK_LIMITS } from '../src/affect-live-network.ts';
import type { LiveNetworkEvent, LiveNetworkSession, LiveNetworkWeights } from '../src/affect-live-network.ts';
import { liveAffectModulation, readLiveAffect, startLiveAffect, LIVE_AFFECT_NEUTRAL_MODULATION } from '../src/affect-live-state.ts';

// Random and hand-set weights test the arithmetic, the bounds and the fallback order. Nothing here is a trained network.
const S = 1000, MIN = 60 * S, N = LIVE_NETWORK_LIMITS.inputs;
const near = (actual: number, expected: number, tolerance = 1e-9) =>
  assert.ok(Math.abs(actual - expected) <= tolerance, `${actual} is not ${expected}`);
type Raw = { H: number; wih: number[]; whh: number[]; bih: number[]; bhh: number[]; tau: number[]; wout: number[]; bout: number[] };
function zeros(H: number, tauMs = 60_000): Raw {
  const fill = (size: number, value = 0) => new Array<number>(size).fill(value);
  return { H, wih: fill(3 * H * N), whh: fill(3 * H * H), bih: fill(3 * H), bhh: fill(3 * H), tau: fill(H, tauMs), wout: fill(3 * H), bout: fill(3) };
}
function random(H: number, seed: number): Raw {
  let s = seed >>> 0;
  const next = () => { s = (Math.imul(s, 1664525) + 1013904223) >>> 0; return s / 4294967296; };
  const fill = (size: number, scale: number) => Array.from({ length: size }, () => (next() * 2 - 1) * scale);
  return { H, wih: fill(3 * H * N, 1.5), whh: fill(3 * H * H, 1), bih: fill(3 * H, 0.5), bhh: fill(3 * H, 0.5),
    tau: Array.from({ length: H }, () => 5_000 + next() * 600_000), wout: fill(3 * H, 3), bout: fill(3, 1) };
}
/** Bytes in the stated tensor order, the values as stored (rounded to f32), and the loaded handle. */
function pack(raw: Raw): { bytes: Uint8Array; sha: string; stored: Raw; weights: LiveNetworkWeights } {
  const all = [...raw.wih, ...raw.whh, ...raw.bih, ...raw.bhh, ...raw.tau, ...raw.wout, ...raw.bout];
  const f32 = Float32Array.from(all), bytes = new Uint8Array(f32.buffer.slice(0)), sha = createHash('sha256').update(bytes).digest('hex');
  let offset = 0;
  const take = (size: number) => Array.from(f32.subarray(offset, offset += size));
  const H = raw.H, stored: Raw = { H, wih: take(3 * H * N), whh: take(3 * H * H), bih: take(3 * H), bhh: take(3 * H), tau: take(H), wout: take(3 * H), bout: take(3) };
  return { bytes, sha, stored, weights: loadLiveNetwork({ format: LIVE_NETWORK_FORMAT, inputs: N, hidden: H, weightsSha256: sha }, bytes, sha) };
}
const sig = (v: number) => 1 / (1 + Math.exp(-v));
/** An independent forward pass, written gate by gate from the GRUCell equations. */
function reference(w: Raw, startMs: number, toMs: number, events: readonly LiveNetworkEvent[]) {
  const H = w.H;
  let h = new Array<number>(H).fill(0), at = startMs, last = startMs, external = startMs;
  const leak = (until: number) => { h = h.map((v, i) => v * Math.exp(-(until - at) / w.tau[i]!)); at = until; };
  for (const event of events) {
    if (event.kind !== 'own_speech') external = event.tMs;
    const x = new Array<number>(N).fill(0), values = event.values ?? {};
    x[LIVE_NETWORK_KINDS.indexOf(event.kind)] = event.kind === 'own_speech' ? 0.1 : 1;
    const scaled: Record<string, (v: number) => number> = { arousal: v => v, turnEnd: v => v, overlap: v => Math.min(v, 5) / 5,
      loud: v => Math.max(-3, Math.min(3, v)) / 3, pitchMove: v => Math.max(-3, Math.min(3, v)) / 3, rate: v => Math.max(-3, Math.min(3, v)) / 3 };
    ['arousal', 'loud', 'pitchMove', 'rate', 'overlap', 'turnEnd'].forEach((name, i) => {
      const value = (values as Record<string, number | undefined>)[name];
      if (value !== undefined) { x[7 + i] = scaled[name]!(value); x[13 + i] = 1; }
    });
    x[19] = Math.min(1, Math.log1p((event.tMs - last) / 1000) / Math.log1p(3600));
    leak(event.tMs);
    const dot = (matrix: number[], row: number, width: number, vector: number[]) => vector.reduce((sum, v, j) => sum + matrix[row * width + j]! * v, 0);
    const next = h.map((hi, i) => {
      const r = sig(dot(w.wih, i, N, x) + w.bih[i]! + dot(w.whh, i, H, h) + w.bhh[i]!);
      const z = sig(dot(w.wih, H + i, N, x) + w.bih[H + i]! + dot(w.whh, H + i, H, h) + w.bhh[H + i]!);
      const n = Math.tanh(dot(w.wih, 2 * H + i, N, x) + w.bih[2 * H + i]! + r * (dot(w.whh, 2 * H + i, H, h) + w.bhh[2 * H + i]!));
      return (1 - z) * n + z * hi;
    });
    h = next; last = event.tMs;
  }
  leak(toMs);
  const predictions = [0, 1, 2].map(k => sig(h.reduce((sum, v, i) => sum + w.wout[k * H + i]! * v, w.bout[k]!)));
  // The excess in its plain form, which is accurate while the biases are moderate, and the cap in silence.
  const excessRaw = predictions.map((p, k) => { const rest = sig(w.bout[k]!); return Math.max(0, Math.min(1, (p - rest) / (1 - rest))); });
  const quiet = toMs - external, ceiling = quiet <= 120_000 ? 1 : quiet >= 600_000 ? 0 : (600_000 - quiet) / 480_000;
  return { h, predictions, excessRaw, excess: excessRaw.map(d => Math.min(d, ceiling)) };
}
function stream(seed: number, count: number, fromMs = 0): LiveNetworkEvent[] {
  let s = seed >>> 0, t = fromMs;
  const next = () => { s = (Math.imul(s, 1664525) + 1013904223) >>> 0; return s / 4294967296; };
  return Array.from({ length: count }, () => {
    t += Math.floor(next() * 20_000);
    const kind = LIVE_NETWORK_KINDS[Math.floor(next() * LIVE_NETWORK_KINDS.length)]!;
    const values = kind === 'partner_arousal' ? { arousal: next() }
      : kind === 'addressed' && next() < 0.6 ? { arousal: next(), loud: next() * 8 - 4, pitchMove: next() * 4 - 2, rate: next() * 2 - 1, overlap: next() * 7, turnEnd: next() } : undefined;
    return values === undefined ? { kind, tMs: t } : { kind, tMs: t, values };
  });
}
const numbers = (session: LiveNetworkSession) => [session.modulation.explorationTemperature, session.modulation.proactiveThreshold,
  session.modulation.restBias, session.modulation.verbosity, session.modulation.riskAversion];

test('one unit worked by hand: an addressed utterance, the decay, and the readout', () => {
  const raw = zeros(1);
  raw.wih[2 * N + 0] = 2; raw.wout[0] = 4; raw.bout = [-1, 0.5, -2];
  const { weights, stored } = pack(raw), start = startLiveNetwork(weights, 0);
  assert.deepEqual(start.hidden, [0]);
  near(weights.rest[0]!, sig(-1)); near(weights.rest[1]!, sig(0.5));
  assert.deepEqual(start.modulation, LIVE_AFFECT_NEUTRAL_MODULATION);
  const read = readLiveNetwork(weights, start, 0, [{ kind: 'addressed', tMs: 0 }]).session;
  // r = z = 1/2 because every other weight is zero; the candidate is tanh(2); so h = tanh(2) / 2.
  const h = Math.tanh(2) / 2, p = sig(4 * h + stored.bout[0]!), d = (p - sig(-1)) / (1 - sig(-1));
  near(read.hidden[0]!, h); near(read.predictions[0]!, p); near(read.excessRaw[0]!, d); near(read.excess[0]!, d);
  near(read.modulation.restBias, 0.5 - 0.2 * d);
  assert.deepEqual([read.excess[1], read.excess[2], read.modulation.verbosity, read.modulation.riskAversion], [0, 0, 0.5, 0.5]);
  assert.deepEqual([read.lastEventMs, read.lastExternalMs], [0, 0]);
  const later = readLiveNetwork(weights, read, MIN, []).session;
  near(later.hidden[0]!, h * Math.exp(-1));
  near(readLiveNetwork(weights, read, 10 * 60 * MIN, []).session.modulation.restBias, 0.5, 1e-12);
});

test('her own completed speech enters at one tenth, and an absent value is masked rather than read as zero', () => {
  const own = zeros(1); own.wih[2 * N + 6] = 3;
  const a = pack(own);
  near(readLiveNetwork(a.weights, startLiveNetwork(a.weights, 0), 0, [{ kind: 'own_speech', tMs: 0 }]).session.hidden[0]!, Math.tanh(0.3) / 2);
  const mask = zeros(1); mask.wih[2 * N + 13] = 3;
  const b = pack(mask), start = startLiveNetwork(b.weights, 0);
  near(readLiveNetwork(b.weights, start, 0, [{ kind: 'addressed', tMs: 0, values: { arousal: 0 } }]).session.hidden[0]!, Math.tanh(3) / 2);
  near(readLiveNetwork(b.weights, start, 0, [{ kind: 'addressed', tMs: 0 }]).session.hidden[0]!, 0);
});

test('the forward pass agrees with an independent reference on random weights and event streams', () => {
  for (const [H, seed] of [[1, 11], [3, 12], [8, 13], [16, 14]] as const) {
    const { weights, stored } = pack(random(H, seed)), events = stream(seed * 7, 40);
    const toMs = events.at(-1)!.tMs + 5 * S;
    const actual = readLiveNetwork(weights, startLiveNetwork(weights, 0), toMs, events).session, expected = reference(stored, 0, toMs, events);
    assert.equal(actual.mode, 'live');
    actual.hidden.forEach((value, i) => near(value, expected.h[i]!, 1e-12));
    actual.predictions.forEach((value, k) => near(value, expected.predictions[k]!, 1e-12));
    actual.excessRaw.forEach((value, k) => near(value, expected.excessRaw[k]!, 1e-12));
    actual.excess.forEach((value, k) => near(value, expected.excess[k]!, 1e-12));
    const modulation = liveAffectModulation({ arousal: expected.excess[0]!, pressure: expected.excess[1]!, doubt: expected.excess[2]! });
    near(actual.modulation.restBias, modulation.restBias, 1e-12); near(actual.modulation.riskAversion, modulation.riskAversion, 1e-12);
  }
});

test('one read, a read per event, and reads with empty reads in between all end in the same session', () => {
  for (const [H, seed, quietMs] of [[8, 21, 3 * S], [16, 23, 5 * MIN], [3, 25, 11 * MIN]] as const) {
    const { weights } = pack(random(H, seed)), events = stream(seed + 1, 30);
    // Two events at one time keep their order.
    events.splice(10, 0, { kind: 'failed', tMs: events[10]!.tMs });
    assert.equal(events[10]!.tMs, events[11]!.tMs);
    const toMs = events.at(-1)!.tMs + quietMs;
    const whole = readLiveNetwork(weights, startLiveNetwork(weights, 0), toMs, events).session;
    // A read per event at the event's own time, then one empty read to the end.
    let each = startLiveNetwork(weights, 0);
    for (const event of events) each = readLiveNetwork(weights, each, event.tMs, [event]).session;
    each = readLiveNetwork(weights, each, toMs, []).session;
    // Seven events at a time, with an empty read before and after each part.
    let parts = startLiveNetwork(weights, 0);
    for (let i = 0; i < events.length; i += 7) {
      const part = events.slice(i, i + 7), last = part.at(-1)!.tMs;
      parts = readLiveNetwork(weights, parts, Math.floor((parts.atMs + part[0]!.tMs) / 2), []).session;
      parts = readLiveNetwork(weights, parts, last, part).session;
      parts = readLiveNetwork(weights, parts, last, []).session;
    }
    parts = readLiveNetwork(weights, parts, Math.floor((parts.atMs + toMs) / 2), []).session;
    parts = readLiveNetwork(weights, parts, toMs, []).session;
    for (const session of [each, parts]) {
      whole.hidden.forEach((value, i) => near(session.hidden[i]!, value, 1e-12));
      whole.predictions.forEach((value, k) => near(session.predictions[k]!, value, 1e-12));
      whole.excessRaw.forEach((value, k) => near(session.excessRaw[k]!, value, 1e-12));
      whole.excess.forEach((value, k) => near(session.excess[k]!, value, 1e-12));
      numbers(whole).forEach((value, k) => near(numbers(session)[k]!, value, 1e-12));
      assert.deepEqual([session.mode, session.fallback, session.atMs, session.lastEventMs, session.lastExternalMs, session.quietStreak, session.activeStreak],
        [whole.mode, whole.fallback, whole.atMs, whole.lastEventMs, whole.lastExternalMs, whole.quietStreak, whole.activeStreak]);
    }
    assert.equal(whole.mode, 'live');
  }
  // Two events at one time are taken in the order given, in one read or in two; the other order gives another state.
  const { weights } = pack(random(8, 27)), startle: LiveNetworkEvent = { kind: 'startle', tMs: 5 * S }, addressed: LiveNetworkEvent = { kind: 'addressed', tMs: 5 * S };
  const start = startLiveNetwork(weights, 0), together = readLiveNetwork(weights, start, 5 * S, [startle, addressed]).session;
  const apart = readLiveNetwork(weights, readLiveNetwork(weights, start, 5 * S, [startle]).session, 5 * S, [addressed]).session;
  const reversed = readLiveNetwork(weights, start, 5 * S, [addressed, startle]).session;
  together.hidden.forEach((value, i) => near(apart.hidden[i]!, value, 1e-15));
  assert.ok(together.hidden.some((value, i) => Math.abs(value - reversed.hidden[i]!) > 1e-3));
});

test('whatever the weights: neutral at rest, each number on its own side within 0.2, each step within 0.2, and neutral after ten quiet minutes', () => {
  for (let trial = 0; trial < 40; trial++) {
    const { weights } = pack(random(trial % 2 === 0 ? 8 : 16, 100 + trial));
    let session = startLiveNetwork(weights, 0), previous = numbers(session), now = 0;
    assert.deepEqual(previous, [0.5, 0.5, 0.5, 0.5, 0.5]);
    const events = stream(500 + trial, 60);
    for (let i = 0; i < events.length; i += 3) {
      const part = events.slice(i, i + 3); now = part.at(-1)!.tMs + 1;
      session = readLiveNetwork(weights, session, now, part).session;
      if (session.mode !== 'live') break;
      const current = numbers(session);
      assert.deepEqual(current.slice(0, 2), [0.5, 0.5]);
      assert.ok(current[2]! >= 0.3 && current[2]! <= 0.5 && current[3]! >= 0.3 && current[3]! <= 0.5 && current[4]! >= 0.5 && current[4]! <= 0.7, `trial ${trial}`);
      current.forEach((value, k) => assert.ok(Math.abs(value - previous[k]!) <= 0.2 + 1e-12, `trial ${trial}: step`));
      previous = current;
    }
    assert.equal(session.mode, 'live', `trial ${trial}`);
    const quiet = readLiveNetwork(weights, session, now + 10 * MIN, []).session;
    assert.deepEqual([numbers(quiet), quiet.excess, quiet.mode], [[0.5, 0.5, 0.5, 0.5, 0.5], [0, 0, 0], 'live'], `trial ${trial}`);
  }
});

test('an unusable event or time falls back with the reason and never throws; a network that fell back stays off', () => {
  const { weights } = pack(random(3, 31)), live = readLiveNetwork(weights, startLiveNetwork(weights, 0), S, [{ kind: 'addressed', tMs: 0 }]).session;
  const bad: readonly unknown[][] = [[{ kind: 'dance', tMs: 2 * S }], [{ kind: 'addressed', tMs: 0.5 * S }], [{ kind: 'addressed', tMs: 9 * S }],
    [{ kind: 'partner_arousal', tMs: 2 * S }], [{ kind: 'addressed', tMs: 2 * S, values: { arousal: 1.5 } }],
    [{ kind: 'addressed', tMs: 2 * S, values: { loud: Number.NaN } }], [{ kind: 'addressed', tMs: 2 * S, values: { overlap: -1 } }], [null]];
  for (const events of bad) {
    const read = readLiveNetwork(weights, live, 4 * S, events as never);
    assert.deepEqual([read.session.mode, read.session.fallback?.reason, read.modulation], ['fallback', 'numeric', LIVE_AFFECT_NEUTRAL_MODULATION]);
  }
  assert.equal(readLiveNetwork(weights, live, 0.5 * S, []).session.fallback?.reason, 'numeric');
  assert.equal(readLiveNetwork(pack(random(8, 32)).weights, live, 4 * S, []).session.fallback?.reason, 'numeric');
  const failed = failLiveNetwork(live, 2 * S);
  assert.deepEqual([failed.mode, failed.fallback], ['fallback', { reason: 'numeric', sinceMs: 2 * S }]);
  const much = readLiveNetwork(weights, failed, 10_000 * S, [{ kind: 'startle', tMs: 9_000 * S }]);
  assert.deepEqual([much.session.mode, much.modulation, much.session.atMs], ['fallback', LIVE_AFFECT_NEUTRAL_MODULATION, 10_000 * S]);
  assert.equal(settleLiveNetwork(live, { neutralChoice: 'SPEAK', choice: null }).fallback?.reason, 'numeric');
});

// Staying quiet is one of her choices, not a fault. The streaks below are a record; nothing here acts on them.
test('rounds in a row turned quiet are counted and never switch the network off', () => {
  const { weights } = pack(random(3, 41)), quiet = { neutralChoice: 'SPEAK', choice: 'REST' } as const;
  let session = startLiveNetwork(weights, 0);
  session = settleLiveNetwork(session, quiet); session = settleLiveNetwork(session, { neutralChoice: 'SPEAK', choice: 'SPEAK' });
  assert.deepEqual([session.quietStreak, session.activeStreak], [0, 0]);
  for (let i = 1; i <= 12; i++) {
    session = settleLiveNetwork(session, i % 2 === 0 ? quiet : { neutralChoice: 'ASK', choice: 'SILENT' });
    assert.deepEqual([session.mode, session.fallback, session.quietStreak, session.activeStreak], ['live', null, i, 0]);
  }
  // After a dozen such rounds the network still takes events and still gives its own numbers.
  const read = readLiveNetwork(weights, session, 2 * S, [{ kind: 'addressed', tMs: S }]).session;
  assert.deepEqual([read.mode, read.fallback, read.quietStreak, read.activeStreak], ['live', null, 12, 0]);
  assert.ok(read.hidden.some(value => value !== 0));
  // No length is a threshold: thousands of such rounds, one way and then the other, leave the network on.
  let long = startLiveNetwork(weights, 0);
  for (let i = 0; i < 5000; i++) long = settleLiveNetwork(long, quiet);
  assert.deepEqual([long.mode, long.fallback, long.quietStreak, long.activeStreak], ['live', null, 5000, 0]);
  for (let i = 0; i < 5000; i++) long = settleLiveNetwork(long, { neutralChoice: 'REST', choice: 'SPEAK' });
  assert.deepEqual([long.mode, long.fallback, long.quietStreak, long.activeStreak], ['live', null, 0, 5000]);
});

test('rounds turned active are counted the same way; an unchanged round ends both streaks, a round without a choice ends neither', () => {
  const { weights } = pack(random(3, 43));
  const active = { neutralChoice: 'REST', choice: 'SPEAK' } as const, quiet = { neutralChoice: 'ACT', choice: 'SILENT' } as const;
  let session = startLiveNetwork(weights, 0);
  for (let i = 1; i <= 5; i++) {
    session = settleLiveNetwork(session, i % 2 === 0 ? active : { neutralChoice: 'SILENT', choice: 'THINK' });
    assert.deepEqual([session.mode, session.fallback, session.quietStreak, session.activeStreak], ['live', null, 0, i]);
  }
  session = settleLiveNetwork(session, quiet);
  assert.deepEqual([session.quietStreak, session.activeStreak], [1, 0]);
  session = settleLiveNetwork(session, active);
  assert.deepEqual([session.quietStreak, session.activeStreak], [0, 1]);
  // Quiet stays quiet, active stays active, also when the option changes within its kind.
  for (const same of [{ neutralChoice: 'REST', choice: 'SILENT' }, { neutralChoice: 'SPEAK', choice: 'ASK' }, { neutralChoice: 'THINK', choice: 'THINK' }] as const) {
    const afterQuiet = settleLiveNetwork(settleLiveNetwork(settleLiveNetwork(startLiveNetwork(weights, 0), quiet), quiet), same);
    assert.deepEqual([afterQuiet.quietStreak, afterQuiet.activeStreak, afterQuiet.mode], [0, 0, 'live']);
    const afterActive = settleLiveNetwork(settleLiveNetwork(settleLiveNetwork(startLiveNetwork(weights, 0), active), active), same);
    assert.deepEqual([afterActive.quietStreak, afterActive.activeStreak, afterActive.mode], [0, 0, 'live']);
  }
  const held = settleLiveNetwork(settleLiveNetwork(settleLiveNetwork(startLiveNetwork(weights, 0), quiet), quiet), { neutralChoice: null, choice: null });
  assert.deepEqual([held.quietStreak, held.activeStreak, held.mode], [2, 0, 'live']);
});

test('over a long run of rounds the two counts match an independent count and the network stays on', () => {
  const { weights } = pack(random(8, 47)), options = ['THINK', 'RECALL', 'SPEAK', 'ASK', 'ACT', 'REST', 'SILENT'] as const;
  let s = 99 >>> 0;
  const next = () => { s = (Math.imul(s, 1664525) + 1013904223) >>> 0; return s / 4294967296; };
  const isQuiet = (option: string) => option === 'REST' || option === 'SILENT';
  let session = startLiveNetwork(weights, 0), quiet = 0, active = 0, longestQuiet = 0, longestActive = 0;
  for (let i = 0; i < 2000; i++) {
    const neutralChoice = options[Math.floor(next() * 7)]!, choice = options[Math.floor(next() * 7)]!;
    session = settleLiveNetwork(session, { neutralChoice, choice });
    quiet = !isQuiet(neutralChoice) && isQuiet(choice) ? quiet + 1 : 0;
    active = isQuiet(neutralChoice) && !isQuiet(choice) ? active + 1 : 0;
    longestQuiet = Math.max(longestQuiet, quiet); longestActive = Math.max(longestActive, active);
    assert.deepEqual([session.mode, session.fallback, session.quietStreak, session.activeStreak], ['live', null, quiet, active], `round ${i}`);
  }
  // The run really contains streaks of three and more in both directions.
  assert.ok(longestQuiet >= 3 && longestActive >= 3, `${longestQuiet} ${longestActive}`);
});

test('a fault still switches the network off for the session, with the counts left as they were', () => {
  const { weights } = pack(random(3, 45)), quiet = { neutralChoice: 'SPEAK', choice: 'REST' } as const;
  let session = startLiveNetwork(weights, 0);
  for (let i = 0; i < 4; i++) session = settleLiveNetwork(session, quiet);
  assert.deepEqual([session.mode, session.quietStreak], ['live', 4]);
  // A round that cannot be used.
  for (const round of [{ neutralChoice: 'SPEAK', choice: null }, { neutralChoice: null, choice: 'REST' }, { neutralChoice: 'DANCE', choice: 'REST' }, null]) {
    const off = settleLiveNetwork(session, round as never);
    assert.deepEqual([off.mode, off.fallback?.reason, off.quietStreak, off.activeStreak, off.modulation], ['fallback', 'numeric', 4, 0, LIVE_AFFECT_NEUTRAL_MODULATION]);
  }
  // A number that is not finite, a value out of its range, an unknown kind, a time that goes back.
  const at = readLiveNetwork(weights, session, 2 * S, []).session;
  const bad: readonly unknown[][] = [[{ kind: 'addressed', tMs: 3 * S, values: { loud: Number.NaN } }], [{ kind: 'addressed', tMs: 3 * S, values: { turnEnd: 1.5 } }],
    [{ kind: 'addressed', tMs: 3 * S, values: { overlap: Number.POSITIVE_INFINITY } }], [{ kind: 'dance', tMs: 3 * S }], [{ kind: 'addressed', tMs: S }]];
  for (const events of bad) {
    const read = readLiveNetwork(weights, at, 4 * S, events as never).session;
    assert.deepEqual([read.mode, read.fallback?.reason, read.quietStreak, read.modulation], ['fallback', 'numeric', 4, LIVE_AFFECT_NEUTRAL_MODULATION]);
  }
  assert.equal(readLiveNetwork(weights, at, S, []).session.fallback?.reason, 'numeric');
  // Once off it stays off: settling counts nothing more and a later read gives neutral numbers.
  const off = failLiveNetwork(session, 3 * S), settled = settleLiveNetwork(off, quiet);
  assert.deepEqual([settled.mode, settled.quietStreak, settled.fallback], ['fallback', 4, { reason: 'numeric', sinceMs: 3 * S }]);
  const later = readLiveNetwork(weights, settled, 100 * MIN, [{ kind: 'addressed', tMs: 50 * MIN }]);
  assert.deepEqual([later.session.mode, later.modulation], ['fallback', LIVE_AFFECT_NEUTRAL_MODULATION]);
});

test('a large bias does not swallow the excess: large positive, large negative, a tiny positive logit, and none', () => {
  // One unit, h = tanh(2) / 2 after one event. Head 0 and head 1 get a logit of about 1 from the state, head 2 a tiny one.
  const raw = zeros(1); raw.wih[2 * N + 0] = 2;
  const h = Math.tanh(2) / 2;
  raw.wout = [1 / h, 1 / h, 2e-9]; raw.bout = [40, -40, 0];
  const { weights, stored } = pack(raw);
  const read = readLiveNetwork(weights, startLiveNetwork(weights, 0), 0, [{ kind: 'addressed', tMs: 0 }]).session;
  const a = stored.wout.map(w => w * h);
  near(a[0]!, 1, 1e-6);
  // Bias 40: both probabilities round to 1, and the excess is still 1 - exp(-a), about 0.632.
  assert.deepEqual([weights.rest[0], read.predictions[0]], [1, 1]);
  near(read.excessRaw[0]!, 1 - Math.exp(-a[0]!), 1e-12);
  assert.ok(read.excessRaw[0]! > 0.63 && read.excessRaw[0]! < 0.64, String(read.excessRaw[0]));
  near(read.modulation.restBias, 0.5 - 0.2 * read.excessRaw[0]!, 1e-12);
  // Bias -40: both probabilities are about 1e-17 and the excess is their difference, tiny and positive.
  const tiny = Math.exp(-40 + a[1]!) * (1 - Math.exp(-a[1]!));
  assert.ok(read.excessRaw[1]! > 0 && Math.abs(read.excessRaw[1]! / tiny - 1) < 1e-12, String(read.excessRaw[1]));
  // A logit of about 1e-9 at bias 0: the excess is half of it, without the cancellation of subtracting two probabilities.
  assert.ok(a[2]! > 0 && a[2]! < 2e-9);
  assert.ok(Math.abs(read.excessRaw[2]! / a[2]! - 0.5) < 1e-8, String(read.excessRaw[2]! / a[2]!));
  // A logit at or below zero gives exactly zero, whatever the bias.
  const below = zeros(1); below.wih[2 * N + 0] = 2; below.wout = [-3, 0, -1e-9]; below.bout = [40, -40, 0];
  const none = pack(below), quiet = readLiveNetwork(none.weights, startLiveNetwork(none.weights, 0), 0, [{ kind: 'addressed', tMs: 0 }]).session;
  assert.deepEqual([quiet.excessRaw, quiet.excess, quiet.modulation, quiet.mode], [[0, 0, 0], [0, 0, 0], LIVE_AFFECT_NEUTRAL_MODULATION, 'live']);
  assert.ok(quiet.predictions[2]! < none.weights.rest[2]!);
});

// One unit that any event drives close to 1 and that holds for half an hour: z-gate bias -10, candidate bias 3.
function holding(): Raw { const raw = zeros(1, 1_800_000); raw.bih[1] = -10; raw.bih[2] = 3; raw.wout[0] = 10; return raw; }

test('how often the state is read changes neither the mode nor the numbers, even with an excess near its ceiling', () => {
  const { weights } = pack(holding()), event: LiveNetworkEvent = { kind: 'addressed', tMs: 0 };
  const direct = readLiveNetwork(weights, startLiveNetwork(weights, 0), 120 * S, [event]).session;
  const first = readLiveNetwork(weights, startLiveNetwork(weights, 0), 0, [event]).session;
  near(first.excessRaw[0]!, 0.999904558, 1e-8);
  const split = readLiveNetwork(weights, first, 120 * S, []).session;
  let often = first;
  for (let second = 1; second <= 120; second++) often = readLiveNetwork(weights, often, second * S, []).session;
  for (const session of [direct, split, often]) {
    assert.deepEqual([session.mode, session.fallback], ['live', null]);
    near(session.excessRaw[0]!, 0.999818695, 1e-8); near(session.excess[0]!, direct.excess[0]!, 1e-12);
    near(session.modulation.restBias, direct.modulation.restBias, 1e-12);
  }
  // Events every second for five minutes keep it near the ceiling, and it stays live.
  let held = first;
  for (let second = 1; second <= 300; second++) held = readLiveNetwork(weights, held, second * S, [{ kind: 'addressed', tMs: second * S }]).session;
  assert.deepEqual([held.mode, held.excess[0]! > 0.98], ['live', true]);
});

test('in silence the readout is capped: full for two minutes after the last event that was not her own speech, zero from ten', () => {
  const { weights } = pack(holding()), start = readLiveNetwork(weights, startLiveNetwork(weights, 0), 0, [{ kind: 'addressed', tMs: 0 }]).session;
  const at = (ms: number) => readLiveNetwork(weights, start, ms, []).session;
  near(at(2 * MIN).excess[0]!, at(2 * MIN).excessRaw[0]!, 0);
  near(at(6 * MIN).excess[0]!, 0.5, 1e-12);
  assert.ok(at(6 * MIN).excessRaw[0]! > 0.99);
  near(at(6 * MIN).modulation.restBias, 0.4, 1e-12);
  const silent = at(10 * MIN);
  assert.ok(silent.excessRaw[0]! > 0.99, String(silent.excessRaw[0]));
  assert.deepEqual([silent.excess, silent.modulation, silent.mode], [[0, 0, 0], LIVE_AFFECT_NEUTRAL_MODULATION, 'live']);
  // The predictions are not touched by the cap.
  near(silent.predictions[0]!, sig(10 * silent.hidden[0]!), 1e-12);
  // Her own speech does not restart the cap; an event from outside does.
  const talking = Array.from({ length: 20 }, (_, i): LiveNetworkEvent => ({ kind: 'own_speech', tMs: (i + 1) * 30 * S }));
  const own = readLiveNetwork(weights, start, 10 * MIN + S, talking).session;
  assert.deepEqual([own.lastEventMs, own.lastExternalMs, own.excess[0]], [10 * MIN, 0, 0]);
  assert.ok(own.excessRaw[0]! > 0.99);
  const outside = readLiveNetwork(weights, start, 10 * MIN + S, [...talking.slice(0, 19), { kind: 'addressed', tMs: 590 * S }]).session;
  assert.ok(outside.excess[0]! > 0.99 && outside.lastExternalMs === 590 * S);

  // Two cases where decay alone does not bring the excess down in ten minutes, or lets it rise again in silence.
  const slow = zeros(1, 1_800_000); slow.bih[1] = -10; slow.bih[2] = Math.atanh(0.5 / (1 - sig(-10))); slow.wout[0] = 2;
  const one = pack(slow), oneStart = readLiveNetwork(one.weights, startLiveNetwork(one.weights, 0), 0, [{ kind: 'addressed', tMs: 0 }]).session;
  near(oneStart.hidden[0]!, 0.5, 1e-7);
  const oneLater = readLiveNetwork(one.weights, oneStart, 10 * MIN, []).session;
  near(oneLater.excessRaw[0]!, 0.343685, 2e-6);
  assert.equal(oneLater.excess[0], 0);
  const mixed = zeros(2); mixed.tau = [1_800_000, 300_000]; mixed.bih[2] = mixed.bih[3] = -10;
  mixed.bih[4] = mixed.bih[5] = Math.atanh(0.5 / (1 - sig(-10))); mixed.wout[0] = 2; mixed.wout[1] = -16;
  const two = pack(mixed), twoStart = readLiveNetwork(two.weights, startLiveNetwork(two.weights, 0), 0, [{ kind: 'addressed', tMs: 0 }]).session;
  const ten = readLiveNetwork(two.weights, twoStart, 10 * MIN, []).session, twenty = readLiveNetwork(two.weights, twoStart, 20 * MIN, []).session;
  assert.equal(ten.excessRaw[0], 0);
  near(twenty.excessRaw[0]!, 0.181416, 2e-6);
  assert.deepEqual([ten.excess[0], twenty.excess[0], twenty.modulation], [0, 0, LIVE_AFFECT_NEUTRAL_MODULATION]);
  for (const ms of [30 * S, 3 * MIN, 5 * MIN, 9 * MIN + 59 * S]) {
    const session = readLiveNetwork(two.weights, twoStart, ms, []).session, ceiling = ms <= 2 * MIN ? 1 : (10 * MIN - ms) / (8 * MIN);
    near(session.excess[0]!, Math.min(session.excessRaw[0]!, ceiling), 1e-15);
  }
});

test('the choice uses the network while it is live and neutral numbers otherwise; the baseline is only a comparison', () => {
  const { weights } = pack(random(3, 51)), events: LiveNetworkEvent[] = [{ kind: 'addressed', tMs: 0, values: { arousal: 0.4 } },
    { kind: 'own_speech', tMs: 2 * S }, { kind: 'interrupted', tMs: 3 * S }, { kind: 'partner_arousal', tMs: 4 * S, values: { arousal: 1 } }];
  assert.deepEqual(toBaselineEvents(events), [{ kind: 'addressed', tMs: 0 }, { kind: 'partner_arousal', tMs: 0, value: 0.4 },
    { kind: 'interrupted', tMs: 3 * S }, { kind: 'partner_arousal', tMs: 4 * S, value: 1 }]);
  const network = readLiveNetwork(weights, startLiveNetwork(weights, 0), 5 * S, events).session;
  const baseline = readLiveAffect(startLiveAffect(0), 5 * S, toBaselineEvents(events));
  assert.deepEqual(chooseLiveAffect(network), { source: 'network', modulation: network.modulation });
  // The baseline has a live state of its own on the same events, and it is never what the choice falls back to.
  assert.equal(baseline.session.mode, 'live');
  assert.ok(baseline.modulation.restBias < 0.5);
  const off = failLiveNetwork(network, 5 * S);
  assert.deepEqual(chooseLiveAffect(off), { source: 'neutral', modulation: LIVE_AFFECT_NEUTRAL_MODULATION });
  assert.deepEqual(chooseLiveAffect(null), { source: 'neutral', modulation: LIVE_AFFECT_NEUTRAL_MODULATION });
});

test('weights load only in the stated layout, and a session starts only on loaded weights', () => {
  const raw = random(2, 61), { bytes, sha, weights } = pack(raw), manifest = { format: LIVE_NETWORK_FORMAT, inputs: N, hidden: 2, weightsSha256: sha };
  assert.deepEqual([weights.format, weights.hidden, weights.sha256, weights.rest.length], [LIVE_NETWORK_FORMAT, 2, sha, 3]);
  const refused = (m: unknown, b: Uint8Array = bytes, s: string = sha) => assert.throws(() => loadLiveNetwork(m, b, s), /^Error: LIVE_NETWORK_INPUT$/);
  refused({ ...manifest, hidden: 3 }); refused({ ...manifest, inputs: 19 }); refused({ ...manifest, format: 'affect-leaky-gru-v1' });
  refused({ ...manifest, extra: 1 }); refused({ ...manifest, hidden: 0 }); refused({ ...manifest, hidden: 65 }); refused(null);
  refused(manifest, bytes.subarray(4)); refused(manifest, bytes, sha.replace(/^./, c => c === '0' ? '1' : '0'));
  const flipped = Uint8Array.from(bytes); flipped[0] = flipped[0]! ^ 1; refused(manifest, flipped);
  for (const tau of [4_000, 2_000_000, Number.NaN]) {
    const other = { ...raw, tau: [tau, 60_000] }, all = Float32Array.from([...other.wih, ...other.whh, ...other.bih, ...other.bhh, ...other.tau, ...other.wout, ...other.bout]);
    const b = new Uint8Array(all.buffer), s = createHash('sha256').update(b).digest('hex');
    refused({ ...manifest, weightsSha256: s }, b, s);
  }
  assert.throws(() => startLiveNetwork({ ...weights }, 0), /^Error: LIVE_NETWORK_INPUT$/);
  assert.throws(() => startLiveNetwork(weights, Number.NaN), /^Error: LIVE_NETWORK_INPUT$/);
});
