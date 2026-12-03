import assert from 'node:assert/strict';
import test from 'node:test';
import { failLiveAffect, liveAffectModulation, readLiveAffect, settleLiveAffect, startLiveAffect,
  LIVE_AFFECT_DYNAMICS, LIVE_AFFECT_LIMITS, LIVE_AFFECT_NEUTRAL_MODULATION, LIVE_AFFECT_VERSION } from '../src/affect-live-state.ts';
import type { LiveAffectEvent, LiveAffectSession, LiveAffectState } from '../src/affect-live-state.ts';
import { decodeDecisionV4, DECISION_OPTIONS } from '../src/cognitive-decision-codec.ts';
import type { DecisionOption } from '../src/cognitive-decision-codec.ts';
import { FIXED_DECISION_POLICY, selectDecision } from '../src/cognitive-decision-policy.ts';
import type { DecisionMask, DecisionModulation } from '../src/cognitive-decision-policy.ts';

// Mechanism fixtures invented here. Times are milliseconds on one synthetic monotonic clock.
const S = 1000, MIN = 60 * S;
const near = (actual: number, expected: number, tolerance = 1e-6) =>
  assert.ok(Math.abs(actual - expected) <= tolerance, `${actual} is not ${expected}`);
const at = (kind: 'addressed' | 'startle' | 'interrupted' | 'failed' | 'not_found', tMs: number): LiveAffectEvent => ({ kind, tMs });
function after(events: readonly LiveAffectEvent[], toMs: number, session: LiveAffectSession = startLiveAffect(0)) {
  return readLiveAffect(session, toMs, events);
}
const numbers = (modulation: DecisionModulation) => [modulation.explorationTemperature, modulation.proactiveThreshold,
  modulation.restBias, modulation.verbosity, modulation.riskAversion];
const all = Object.fromEntries(DECISION_OPTIONS.map(option => [option, true])) as DecisionMask;
const payloads = { THINK: { note: 'Synthetic note.' }, RECALL: { query: 'Synthetic query' }, SPEAK: { text: 'Synthetic words.' },
  ASK: { text: 'Which synthetic plan?', purpose: 'clarify_input' }, ACT: { action: 'READ_MAIL', selectedId: 'synthetic-id' } };
/** The real policy with the fixed weights; returns each option's bias for this modulation. */
function biases(modulation: DecisionModulation, initiative = false): Record<DecisionOption, number> {
  const decision = decodeDecisionV4(JSON.stringify({ version: 4, z: Object.fromEntries(DECISION_OPTIONS.map(o => [o, 0])), payloads }));
  assert.ok(decision);
  return { ...selectDecision({ decision, mask: all, modulation, initiative, seed: 1, parameters: FIXED_DECISION_POLICY }).biases };
}

test('with no events she stays neutral and the five numbers are the neutral constants', () => {
  const start = startLiveAffect(0);
  assert.deepEqual(start.state, { arousal: 0, pressure: 0, doubt: 0 });
  const read = after([], 10 * MIN);
  assert.deepEqual(read.session.state, { arousal: 0, pressure: 0, doubt: 0 });
  assert.deepEqual(read.modulation, LIVE_AFFECT_NEUTRAL_MODULATION);
  assert.deepEqual(numbers(read.modulation), [0.5, 0.5, 0.5, 0.5, 0.5]);
  assert.equal(read.session.mode, 'live');
  assert.equal(LIVE_AFFECT_VERSION, 'affect-live-v0');
});

test('speech addressed to her raises arousal, which lowers the rest bias and then fades', () => {
  const read = after([at('addressed', 0)], 1 * S);
  near(read.session.state.arousal, 0.295041);
  near(read.modulation.restBias, 0.440992);
  assert.deepEqual([read.modulation.verbosity, read.modulation.riskAversion], [0.5, 0.5]);
  const later = readLiveAffect(read.session, 1 * S + MIN, []);
  near(later.session.state.arousal, 0.295041 * Math.exp(-1));
  near(readLiveAffect(read.session, 31 * MIN, []).session.state.arousal, 0, 1e-12);
});

test('each kind of event moves its own value by its own step', () => {
  const state = (events: readonly LiveAffectEvent[]) => after(events, 0).session.state;
  assert.deepEqual(state([at('interrupted', 0)]), { arousal: 0.3, pressure: 0.5, doubt: 0 });
  assert.deepEqual(state([at('failed', 0)]), { arousal: 0, pressure: 0, doubt: 0.4 });
  assert.deepEqual(state([at('not_found', 0)]), { arousal: 0, pressure: 0, doubt: 0.3 });
  assert.deepEqual(state([at('startle', 0)]), { arousal: 0.6, pressure: 0, doubt: 0 });
  assert.deepEqual(state([{ kind: 'partner_arousal', tMs: 0, value: 1 }]), { arousal: 0.5, pressure: 0, doubt: 0 });
  assert.deepEqual(state([{ kind: 'partner_arousal', tMs: 0, value: 0 }]), { arousal: 0, pressure: 0, doubt: 0 });
  near(state([{ kind: 'partner_arousal', tMs: 0, value: 0.4 }]).arousal, 0.2);
  const interrupted = after([at('interrupted', 0)], 0).modulation;
  near(interrupted.restBias, 0.44); near(interrupted.verbosity, 0.4);
  near(after([at('failed', 0)], 0).modulation.riskAversion, 0.58);
});

test('repeated events approach one without reaching it, so nothing saturates by accumulation', () => {
  let previous = 0;
  for (let count = 1; count <= 50; count++) {
    const arousal = after(Array.from({ length: count }, () => at('startle', 0)), 0).session.state.arousal;
    assert.ok(arousal > previous || arousal === previous && arousal > 0.999999, `count ${count}`);
    assert.ok(arousal <= 1);
    previous = arousal;
  }
  // An utterance addressed to her every ten seconds for an hour settles well below one.
  const hour = Array.from({ length: 360 }, (_, i) => at('addressed', i * 10 * S));
  let session = startLiveAffect(0);
  for (let i = 0; i < 360; i += 6) session = readLiveAffect(session, (i + 6) * 10 * S, hour.slice(i, i + 6).map(e => e)).session;
  assert.equal(session.mode, 'live');
  assert.ok(session.state.arousal > 0.5 && session.state.arousal < 0.8, String(session.state.arousal));
});

test('events count at their own times, and splitting the interval between reads changes nothing', () => {
  const early = after([at('addressed', 0)], MIN).session.state.arousal;
  const late = after([at('addressed', 59 * S)], MIN).session.state.arousal;
  assert.ok(late > early);
  const events: LiveAffectEvent[] = [at('addressed', 2 * S), at('interrupted', 5 * S), at('failed', 9 * S), at('failed', 9 * S),
    { kind: 'partner_arousal', tMs: 11 * S, value: 0.7 }, at('addressed', 14 * S), at('not_found', 14 * S), at('startle', 19 * S)];
  // One read; a read per event and an empty read to the end; two parts with empty reads before, between and after.
  const whole = after(events, 20 * S);
  let each = readLiveAffect(startLiveAffect(0), 0, []);
  for (const event of events) each = readLiveAffect(each.session, event.tMs, [event]);
  each = readLiveAffect(each.session, 20 * S, []);
  let parts = readLiveAffect(startLiveAffect(0), 1 * S, []);
  parts = readLiveAffect(parts.session, 7 * S, events.slice(0, 2));
  parts = readLiveAffect(parts.session, 8 * S, []);
  parts = readLiveAffect(parts.session, 19 * S, events.slice(2));
  parts = readLiveAffect(parts.session, 19 * S, []);
  parts = readLiveAffect(parts.session, 20 * S, []);
  for (const read of [each, parts]) {
    for (const key of ['arousal', 'pressure', 'doubt'] as const) near(read.session.state[key], whole.session.state[key], 1e-12);
    numbers(whole.modulation).forEach((value, i) => near(numbers(read.modulation)[i]!, value, 1e-12));
    assert.deepEqual([read.session.mode, read.session.fallback, read.session.atMs, read.session.rearmed, read.session.rearmsLeft, read.session.quietStreak],
      [whole.session.mode, whole.session.fallback, whole.session.atMs, whole.session.rearmed, whole.session.rearmsLeft, whole.session.quietStreak]);
  }
  assert.equal(whole.session.mode, 'live');
});

test('every reading stays within 0.3 to 0.7 and moves by at most 0.2 between readings', () => {
  let seed = 20261112, session = startLiveAffect(0), now = 0, previous = numbers(LIVE_AFFECT_NEUTRAL_MODULATION), readings = 0;
  const next = () => { seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0; return seed / 4294967296; };
  const kinds = ['addressed', 'startle', 'interrupted', 'failed', 'not_found'] as const;
  for (let round = 0; round < 200; round++) {
    const events: LiveAffectEvent[] = [];
    let t = now;
    for (let i = Math.floor(next() * 4); i > 0; i--) {
      t += Math.floor(next() * 3000);
      events.push(next() < 0.3 ? { kind: 'partner_arousal', tMs: t, value: next() } : at(kinds[Math.floor(next() * kinds.length)]!, t));
    }
    now = t + Math.floor(next() * 20_000);
    const read = readLiveAffect(session, now, events);
    session = read.session.mode === 'live' ? read.session : startLiveAffect(now);
    const current = numbers(read.modulation);
    current.forEach((value, i) => {
      assert.ok(value >= 0.3 && value <= 0.7, `round ${round}: ${value}`);
      assert.ok(Math.abs(value - previous[i]!) <= LIVE_AFFECT_LIMITS.excursion + 1e-12, `round ${round}: jump`);
    });
    // Each number stays on its own side of 0.5; the 0.2 step bound follows from this, not from the 0.3 to 0.7 range.
    assert.deepEqual([read.modulation.explorationTemperature, read.modulation.proactiveThreshold], [0.5, 0.5]);
    assert.ok(read.modulation.restBias <= 0.5 && read.modulation.verbosity <= 0.5 && read.modulation.riskAversion >= 0.5, `round ${round}: side`);
    previous = current; readings++;
  }
  assert.equal(readings, 200);
});

test('through the real policy with the fixed weights, the state gives exactly the stated biases', () => {
  const state: LiveAffectState = { arousal: 0.8, pressure: 0.5, doubt: 0.25 };
  const { arousal: a, pressure: p, doubt: q } = state, bias = biases(liveAffectModulation(state));
  near(bias.SPEAK, 0.05 * a - 0.1 * p - 0.1 * q, 1e-12);
  near(bias.ASK, 0.05 * a - 0.05 * p - 0.05 * q, 1e-12);
  near(bias.ACT, 0.1 * a - 0.1 * q, 1e-12);
  near(bias.RECALL, 0.05 * q, 1e-12);
  near(bias.THINK, 0, 1e-12);
  near(bias.SILENT, -0.1 * a, 1e-12);
  near(bias.REST, -0.2 * a, 1e-12);
  // Speaking and thinking tied: arousal favours speaking, pressure and doubt favour thinking first.
  assert.ok(biases(liveAffectModulation({ arousal: 0.295, pressure: 0, doubt: 0 })).SPEAK > 0);
  assert.ok(biases(liveAffectModulation({ arousal: 0.3, pressure: 0.5, doubt: 0 })).SPEAK < 0);
  // Silence and rest tied: while aroused, rest loses to silence.
  const aroused = biases(liveAffectModulation({ arousal: 0.4, pressure: 0, doubt: 0 }));
  assert.ok(aroused.REST < aroused.SILENT && aroused.SILENT < 0);
});

test('no setting within the bounds can move two options apart by a whole point', () => {
  const gap = (initiative: boolean, corner: (i: number) => number) => {
    const bias = biases({ explorationTemperature: corner(0), proactiveThreshold: corner(1), restBias: corner(2),
      verbosity: corner(3), riskAversion: corner(4) }, initiative), values = DECISION_OPTIONS.map(option => bias[option]);
    return Math.max(...values) - Math.min(...values);
  };
  let withInitiative = 0, withoutInitiative = 0;
  for (let bits = 0; bits < 32; bits++) {
    const corner = (i: number) => (bits >> i & 1) === 1 ? 0.7 : 0.3;
    withInitiative = Math.max(withInitiative, gap(true, corner)); withoutInitiative = Math.max(withoutInitiative, gap(false, corner));
  }
  near(withInitiative, 0.55, 1e-12);
  near(withoutInitiative, 0.45, 1e-12);
  let live = 0;
  for (let bits = 0; bits < 8; bits++) {
    const bias = biases(liveAffectModulation({ arousal: bits & 1, pressure: bits >> 1 & 1, doubt: bits >> 2 & 1 }));
    const values = DECISION_OPTIONS.map(option => bias[option]);
    live = Math.max(live, Math.max(...values) - Math.min(...values));
  }
  near(live, 0.3, 1e-12);
});

test('with fractional scores the state can reorder two options up to 0.30 apart, and 0.30 itself is a boundary', () => {
  // Scores may be fractional, so "ties only" is not a guarantee. A leads B by `gap` under neutral modulation;
  // the final scores are the neutral scores plus the biases, compared exactly as the policy compares them.
  const corners = Array.from({ length: 8 }, (_, bits) => biases(liveAffectModulation({ arousal: bits & 1, pressure: bits >> 1 & 1, doubt: bits >> 2 & 1 })));
  const overtaken = (gap: number) => corners.some(bias => DECISION_OPTIONS.some(a => DECISION_OPTIONS.some(b => a !== b && bias[b] > gap + bias[a])));
  for (let step = 0; step <= 20; step++) {
    const gap = step / 20;
    if (step === 6) continue; // 0.30, the boundary: below
    assert.equal(overtaken(gap), gap < 0.3, `gap ${gap}`);
  }
  // At exactly 0.30 the two final scores are equal in exact arithmetic. In floating point one pair comes out
  // a rounding step apart, so the order does change there: full arousal lifts ACT by 0.1 and lowers REST by 0.2.
  const aroused = biases(liveAffectModulation({ arousal: 1, pressure: 0, doubt: 0 }));
  near(aroused.ACT, 0.1, 1e-15); near(aroused.REST, -0.2, 1e-15);
  const act = 0 + aroused.ACT, rest = 0.3 + aroused.REST;
  assert.ok(Math.abs(act - rest) <= 1e-15, `${act} and ${rest}`);
  assert.equal(overtaken(0.3), act > rest);
  // Nothing in this file or its tests decides that case; the policy's tie rule does.
  assert.equal(overtaken(0.3 + 1e-9), false);
  assert.equal(overtaken(0.3 - 1e-9), true);
});

test('three rounds in a row turned quiet by the state fall back to neutral, resume once, and then stay off', () => {
  const quiet = { neutralChoice: 'SPEAK', choice: 'SILENT' } as const, same = { neutralChoice: 'SPEAK', choice: 'SPEAK' } as const;
  let session = after([at('interrupted', 0)], 0).session;
  session = settleLiveAffect(session, quiet); session = settleLiveAffect(session, quiet);
  assert.equal(session.quietStreak, 2);
  // A round that was not turned quiet, or was quiet anyway, breaks the streak.
  assert.equal(settleLiveAffect(session, same).quietStreak, 0);
  assert.equal(settleLiveAffect(session, { neutralChoice: 'REST', choice: 'SILENT' }).quietStreak, 0);
  assert.equal(settleLiveAffect(session, { neutralChoice: null, choice: null }).quietStreak, 2);
  session = settleLiveAffect(session, quiet);
  assert.deepEqual([session.mode, session.fallback, session.state], ['fallback', { reason: 'quiet-streak', sinceMs: 0 }, { arousal: 0, pressure: 0, doubt: 0 }]);
  const during = readLiveAffect(session, 179 * S, [at('startle', 10 * S)]);
  assert.deepEqual([during.session.mode, during.modulation, during.session.state.arousal], ['fallback', LIVE_AFFECT_NEUTRAL_MODULATION, 0]);
  const resumed = readLiveAffect(during.session, 180 * S, [at('startle', 179 * S)]);
  assert.deepEqual([resumed.session.mode, resumed.session.rearmed, resumed.session.rearmsLeft, resumed.session.fallback], ['live', true, 0, null]);
  assert.deepEqual(resumed.session.state, { arousal: 0, pressure: 0, doubt: 0 });
  near(readLiveAffect(resumed.session, 181 * S, [at('addressed', 181 * S)]).session.state.arousal, 0.3);
  let again = resumed.session;
  for (let i = 0; i < 3; i++) again = settleLiveAffect(again, quiet);
  assert.equal(again.mode, 'fallback');
  const muchLater = readLiveAffect(again, 10_000 * S, [at('addressed', 9_000 * S)]);
  assert.deepEqual([muchLater.session.mode, muchLater.session.rearmed, muchLater.modulation], ['fallback', true, LIVE_AFFECT_NEUTRAL_MODULATION]);
});

test('how often the state is read changes neither the mode nor the numbers, even with a value near its ceiling', () => {
  // Five startles at 0 and five more at two minutes: arousal is above 0.98 at both ends and far below in between.
  const five = (tMs: number) => Array.from({ length: 5 }, () => at('startle', tMs)), events = [...five(0), ...five(120 * S)];
  const once = readLiveAffect(startLiveAffect(0), 120 * S, events);
  let twice = readLiveAffect(startLiveAffect(0), 0, five(0));
  assert.ok(twice.session.state.arousal > 0.98, String(twice.session.state.arousal));
  twice = readLiveAffect(twice.session, 60 * S, []);
  assert.ok(twice.session.state.arousal < 0.5, String(twice.session.state.arousal));
  twice = readLiveAffect(twice.session, 120 * S, five(120 * S));
  let often = readLiveAffect(startLiveAffect(0), 0, five(0));
  for (let second = 1; second <= 120; second++) often = readLiveAffect(often.session, second * S, second === 120 ? five(120 * S) : []);
  for (const read of [once, twice, often]) {
    assert.deepEqual([read.session.mode, read.session.fallback], ['live', null]);
    assert.ok(read.session.state.arousal > 0.98);
    near(read.session.state.arousal, once.session.state.arousal, 1e-12);
    near(read.modulation.restBias, once.modulation.restBias, 1e-12);
  }
  // Staying near the ceiling is not a reason to fall back here: startles every second for five minutes stay live.
  let held = startLiveAffect(0);
  for (let second = 0; second <= 300; second++) held = readLiveAffect(held, second * S, five(second * S)).session;
  assert.deepEqual([held.mode, held.state.arousal > 0.98], ['live', true]);
  assert.deepEqual(Object.keys(LIVE_AFFECT_LIMITS).sort(), ['cooldownMs', 'events', 'excursion', 'quietStreak', 'rearms']);
});

test('a failure or unusable input never throws: the round gets neutral numbers and the reason is recorded', () => {
  const live = after([at('addressed', 0)], S).session;
  const failed = failLiveAffect(live, 2 * S);
  assert.deepEqual([failed.mode, failed.fallback, failed.state.arousal], ['fallback', { reason: 'numeric', sinceMs: 2 * S }, 0]);
  assert.equal(failLiveAffect(failed, 3 * S), failed);
  const bad: readonly (readonly unknown[])[] = [[{ kind: 'dance', tMs: 2 * S }], [{ kind: 'addressed', tMs: 0.5 * S }], [{ kind: 'addressed', tMs: 9 * S }],
    [{ kind: 'partner_arousal', tMs: 2 * S, value: 1.5 }], [{ kind: 'partner_arousal', tMs: 2 * S }], [at('addressed', 3 * S), at('addressed', 2 * S)],
    [null], [{ kind: 'addressed', tMs: Number.NaN }]];
  for (const events of bad) {
    const read = readLiveAffect(live, 4 * S, events as never);
    assert.deepEqual([read.session.mode, read.session.fallback?.reason, read.modulation], ['fallback', 'numeric', LIVE_AFFECT_NEUTRAL_MODULATION]);
  }
  assert.equal(readLiveAffect(live, 4 * S, 'events' as never).session.fallback?.reason, 'numeric');
  assert.equal(readLiveAffect(live, 0.5 * S, []).session.fallback?.reason, 'numeric');
  assert.equal(readLiveAffect(live, Number.NaN, []).session.fallback?.reason, 'numeric');
  assert.equal(readLiveAffect(live, 4 * S, Array.from({ length: 257 }, () => at('addressed', 2 * S))).session.fallback?.reason, 'numeric');
  assert.equal(settleLiveAffect(live, { neutralChoice: 'DANCE', choice: 'SPEAK' } as never).fallback?.reason, 'numeric');
  assert.equal(settleLiveAffect(live, { neutralChoice: 'SPEAK', choice: null }).fallback?.reason, 'numeric');
});

test('a session cannot start at an unusable time', () => {
  for (const value of [Number.NaN, -1, Number.POSITIVE_INFINITY, '0']) assert.throws(() => startLiveAffect(value as never), /^Error: LIVE_AFFECT_INPUT$/);
  assert.deepEqual(Object.keys(LIVE_AFFECT_DYNAMICS.tauMs).length + Object.keys(LIVE_AFFECT_DYNAMICS.step).length, 10);
});
