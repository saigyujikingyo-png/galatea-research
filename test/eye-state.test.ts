import assert from 'node:assert/strict';
import { test } from 'node:test';
import { EYE_PARAMETERS, createEyeState, reduceEyeState, captureEyeAttention, commitEyeAttention, readEyeState } from '../src/eye-state.ts';
import type { EyeState, EyeWakeRequest, EyeRequestEvidence, EyeReflexOpen, EyeSensoryStatus, EyeReflexSettings, EyeEvent } from '../src/eye-state.ts';

const binding = { body_id: 'synthetic-camera', session: 'synthetic-session-1', clock: 'edge-monotonic' };
const close = { ...binding, kind: 'close_eyes' as const, action: 'close-1', nonce: 'nonce-1', origin: 'engineering' as const };
const ref = (event: EyeWakeRequest) => ({ body_id: event.body_id, session: event.session, seq: event.seq });
const near = (actual: number, expected: number) => assert.ok(Math.abs(actual - expected) < 1e-12, `${actual} != ${expected}`);
function initial(): EyeState {
  return createEyeState({ motion_threshold: { value: 0.15, source: 'edge-eyelid/MOTION_THRESHOLD' } });
}
function ready(): EyeState {
  const linked = reduceEyeState(initial(), { ...binding, kind: 'bind_session', seq: 0 }).state;
  return reduceEyeState(linked, close).state;
}
function request(seq = 1, t = 100, changes: Partial<EyeWakeRequest> = {}): EyeWakeRequest {
  return { ...binding, kind: 'wake_request', seq, cause: 'brighter', magnitude: 3 * Math.LN2,
    suddenness: 1, late: false, repeats: 0, self_caused: false, self_caused_by: null,
    close_action: close.action, close_nonce: close.nonce, t, t_evaluated: t, t_reported: t,
    reflex: null, ...changes };
}
function opening(seq = 1, changes: Partial<EyeWakeRequest> = {}): EyeWakeRequest {
  return request(seq, 100, { reflex: { evaluated: true, mode: 'enabled', action: 'opening', reached: true }, ...changes });
}
function completion(seq = 2, changes: Partial<EyeReflexOpen> = {}): EyeReflexOpen {
  return { ...binding, kind: 'reflex_open', seq, outcome: 'opened', frame_ready: true, cause: 'brighter',
    request_session: binding.session, request_seq: 1, close_action: close.action, close_nonce: close.nonce,
    t: 102, why: null, ...changes };
}
function status(seq = 1, changes: Partial<EyeSensoryStatus> = {}): EyeSensoryStatus {
  return { ...binding, kind: 'sensory_status', seq, state: 'closed', frame_ready: false,
    action: close.action, nonce: close.nonce, t: 100, why: null, ...changes };
}
function settings(A = 0.5): EyeReflexSettings {
  return { params: { version: 'eye-reflex/1', intensity_cap: 3, repeat_discount: 0.5,
    window_s: 300, threshold: 0.8, arousal_neutral: 0.5 }, mode: { light: 'shadow', motion: 'shadow' },
    q: { light: null, motion: null }, A, H: 0.5 };
}

test('defaults are explicitly unbound sleep and affect; only the original six Core constants exist', () => {
  const state = initial(), view = readEyeState(state);
  assert.deepEqual(state.sleep, { bound: false, source: 'UNBOUND' });
  assert.deepEqual(view.A, { value: 0.5, source: 'neutral-config' });
  assert.equal(view.affectConsumer, 'UNBOUND');
  assert.equal(view.desired, 'UNBOUND');
  assert.equal(view.opensOpportunity, false);
  assert.deepEqual(view.reflex_mode, { light: 'off', motion: 'off' }); // absent settings are not a grant
  assert.equal(Object.keys(EYE_PARAMETERS).length, 7); // version plus the six specified constants
  assert.throws(() => createEyeState({ motion_threshold: { value: 0, source: 'synthetic' } }));
});

test('the V5 I times U table and both inclusive medium boundaries use explicit provenance', () => {
  const state = ready();
  for (const [multiple, strength, level] of [[1, 1 / 3, 'medium'], [2, 2 / 3, 'medium'], [3, 1, 'strong'], [0.9, 0.3, 'weak']] as const) {
    const out = reduceEyeState(state, request(1, 100, { magnitude: multiple * Math.LN2 }), []);
    near(out.assessment!.s, strength);
    assert.equal(out.assessment!.level, level);
    assert.equal(out.assessment!.q_source, 'UNBOUND');
    assert.equal(out.assessment!.A_source, 'neutral-config');
    assert.equal(out.history.length, 1);
    assert.equal(out.pulse!.affectConsumer, 'UNBOUND');
    assert.equal(out.opensOpportunity, false);
  }
  let expected = reduceEyeState(state, { kind: 'expectation', habit: 'light',
    value: { start: 90, end: 110, q: 0.7, clock: binding.clock, source: 'engineering-expectation' } }).state;
  near(reduceEyeState(expected, request(), []).assessment!.s, 0.3);
  expected = reduceEyeState(expected, { kind: 'expectation', habit: 'light',
    value: { start: 90, end: 110, q: 0.9, clock: binding.clock, source: 'replacement' } }).state;
  const out = reduceEyeState(expected, request(), []);
  near(out.assessment!.s, 0.1);
  assert.equal(out.assessment!.q_source, 'replacement');
});

test('journal n shares light habituation, uses the prior journal prefix and exact edge window endpoints', () => {
  const now = request(9, 300);
  const prefix: EyeRequestEvidence[] = [
    request(1, 0), // exactly 300 seconds old: included
    request(2, 1, { cause: 'darker', magnitude: -Math.LN2 }), // light class: included
    request(3, 300), // same evaluation time: excluded
    request(4, 301), // future evaluation time: excluded
    request(5, 200, { cause: 'motion', magnitude: 0.3 }),
    request(6, 200, { self_caused: true, self_caused_by: 'screen' }),
    request(10, 200), // earlier journal row; wire seq does not determine arrival order
    request(1, 0), // duplicate ref must not count twice
  ];
  const out = reduceEyeState(ready(), now, prefix);
  assert.equal(out.assessment!.n, 3);
  near(out.assessment!.s, 0.125);
  assert.equal(out.state.repeatsMismatchCount, 1);
  assert.equal(reduceEyeState(ready(), request(9, 300.001), [request(1, 0)]).assessment!.n, 0);
  assert.equal(reduceEyeState(ready(), request(2, 100), [request(1, 100)]).assessment!.n, 0);
});

test('no borrowed repetition counts across bodies, sessions or clock domains, and no unbound journal fallback', () => {
  const prior = [request(1, 90, { body_id: 'other' }), request(2, 90, { session: 'other' }), request(3, 90, { clock: 'other' })];
  assert.equal(reduceEyeState(ready(), request(4), prior).assessment!.n, 0);
  assert.throws(() => reduceEyeState(ready(), request()), /EYE_JOURNAL_PREFIX_REQUIRED/);
});

test('admitted out-of-order wire sequences preserve history, attention and pulse in journal order', () => {
  const third = request(3, 120), second = request(2, 110);
  const afterThird = reduceEyeState(ready(), third, []).state;
  // Ingress admitted this lower wire seq later. The already recorded row has a
  // future evaluation time relative to it, so it must not habituate this request.
  const late = reduceEyeState(afterThird, second, [third]);
  assert.equal(late.status, 'applied');
  assert.equal(late.history.length, 1);
  assert.equal(late.pulse!.ref.seq, 2);
  assert.equal(late.assessment!.n, 0);
  assert.deepEqual(late.state.pending.map(entry => entry.ref.seq), [3, 2]);
  const repeat = reduceEyeState(late.state, second, [third, second]);
  assert.equal(repeat.status, 'duplicate');
  assert.equal(repeat.pulse, null);
  assert.equal(repeat.history.length, 0);
  assert.deepEqual(repeat.state, late.state);
});

test('habit count uses the supplied prior journal prefix even when its wire seq is higher', () => {
  const prior = request(9, 100), current = request(2, 120);
  const out = reduceEyeState(ready(), current, [prior]);
  assert.equal(out.assessment!.n, 1);
  near(out.assessment!.s, 0.5);
});

test('delayed support start does not move q or n attribution and does not suppress shadow attention', () => {
  const state = reduceEyeState(ready(), { kind: 'expectation', habit: 'light',
    value: { start: 34, end: 36, q: 0.7, clock: binding.clock, source: 'engineering' } }).state;
  // S6b: detector support at 33, evaluation at 35; its evaluated two-second window has S=0.
  const ev = opening(3, { t: 33, t_evaluated: 35, t_reported: 35.1, suddenness: 0, late: true });
  const out = reduceEyeState(state, ev, [request(1, 20)]);
  assert.equal(out.assessment!.n, 1);
  near(out.assessment!.q, 0.7);
  near(out.assessment!.s, 0.15);
  assert.equal(out.state.opening, null);
  assert.equal(out.pulse!.t, 33);
  assert.equal(out.pulse!.t_evaluated, 35);
  assert.equal(captureEyeAttention(out.state).items.length, 1);
  assert.equal(out.opensOpportunity, false);
});

test('q expiration, different clocks and an explicit replacement have no implicit lifetime extension', () => {
  let state = reduceEyeState(ready(), { kind: 'expectation', habit: 'light',
    value: { start: 90, end: 100, q: 1, clock: binding.clock, source: 'engineering' } }).state;
  assert.equal(reduceEyeState(state, request(1, 100), []).assessment!.q, 1);
  assert.equal(reduceEyeState(state, request(1, 100.001), []).assessment!.q, 0);
  state = reduceEyeState(state, { kind: 'expectation', habit: 'light',
    value: { start: 90, end: 110, q: 0.2, clock: 'unbound-clock', source: 'engineering' } }).state;
  assert.equal(reduceEyeState(state, request(), []).assessment!.q_source, 'clock-unbound');
  state = reduceEyeState(state, { kind: 'expectation', habit: 'light', value: null }).state;
  assert.equal(reduceEyeState(state, request(), []).assessment!.q_source, 'UNBOUND');
});

test('self-caused requests only count; darker and motion produce their own attention and shadow pulse', () => {
  let state = ready();
  const own = request(1, 100, { self_caused: true, self_caused_by: 'both' });
  const ignored = reduceEyeState(state, own, []);
  assert.equal(ignored.assessment!.s, 0);
  assert.equal(ignored.history.length, 0);
  assert.equal(ignored.pulse, null);
  assert.equal(ignored.state.selfCausedCount, 1);
  state = ignored.state;
  const dark = request(2, 101, { cause: 'darker', magnitude: -3 * Math.LN2 });
  const darker = reduceEyeState(state, dark, [own]);
  assert.equal(darker.assessment!.s, 1);
  assert.equal(darker.pulse!.cause, 'darker');
  const motion = reduceEyeState(darker.state, request(3, 102, { cause: 'motion', magnitude: 0.3 }), [own, dark]);
  near(motion.assessment!.s, 2 / 3);
  assert.equal(motion.assessment!.threshold_source, 'edge-eyelid/MOTION_THRESHOLD');
  assert.deepEqual(captureEyeAttention(motion.state).items.map(item => item.cause), ['darker', 'motion']);
});

test('capture is read-only, aggregates by cause and consumes only actual covered refs after commit', () => {
  let state = ready();
  const first = request(1, 100), second = request(2, 120), dark = request(3, 140, { cause: 'darker', magnitude: -3 * Math.LN2 });
  state = reduceEyeState(state, first, []).state;
  state = reduceEyeState(state, second, [first]).state;
  state = reduceEyeState(state, dark, [first, second]).state;
  const before = JSON.stringify(state), captured = captureEyeAttention(state);
  assert.equal(JSON.stringify(state), before);
  assert.deepEqual(captureEyeAttention(state), captured); // THINK reuse never consumes or emits
  assert.equal(captured.items[0]!.count, 2);
  assert.equal(captured.items[0]!.strongest, 'strong');
  assert.equal(captured.items[0]!.latest_t, 120);
  const lateArrival = request(4, 160);
  state = reduceEyeState(state, lateArrival, [first, second, dark]).state;
  state = commitEyeAttention(state, captured, captured.items[0]!.refs);
  assert.deepEqual(state.pending.map(entry => entry.ref.seq), [3, 4]);
  assert.deepEqual(commitEyeAttention(state, captured, captured.items[0]!.refs), state);
  assert.throws(() => commitEyeAttention(state, captured, [ref(lateArrival)]), /EYE_COVERAGE_NOT_CAPTURED/);
  assert.deepEqual(state.pending.map(entry => entry.ref.seq), [3, 4]);
});

test('duplicate admitted refs and JSON cold recovery do not create another pulse or lose pending attention', () => {
  const ev = request(), first = reduceEyeState(ready(), ev, []);
  const restored = JSON.parse(JSON.stringify(first.state)) as EyeState;
  const original = JSON.stringify(restored), duplicate = reduceEyeState(restored, ev, [ev]);
  assert.equal(duplicate.status, 'duplicate');
  assert.equal(duplicate.pulse, null);
  assert.equal(duplicate.history.length, 0);
  assert.equal(JSON.stringify(restored), original);
  assert.equal(Object.isFrozen(restored), false); // even freezing caller state would be a mutation
  assert.deepEqual(captureEyeAttention(duplicate.state), captureEyeAttention(first.state));
});

test('sleep stays UNBOUND until explicitly supplied; bound sleeping aggregates once and preserves own closure', () => {
  let state = ready();
  const first = reduceEyeState(state, request(), []);
  assert.equal(first.history[0]!.kind, 'visual_request');
  if (first.history[0]!.kind === 'visual_request') assert.equal(first.history[0]!.sleep_source, 'UNBOUND');
  state = reduceEyeState(first.state, { kind: 'sleep', value: { bound: true, asleep: true, source: 'synthetic-native-sleep' } }).state;
  assert.deepEqual(readEyeState(state).reflex_mode, { light: 'off', motion: 'off' });
  for (const ev of [request(2, 110), request(3, 120, { cause: 'darker', magnitude: -Math.LN2 })]) {
    const out = reduceEyeState(state, ev, []);
    assert.equal(out.history.length, 0);
    assert.equal(out.pulse, null);
    state = out.state;
  }
  const unknown = reduceEyeState(state, { kind: 'sleep', value: { bound: false, source: 'UNBOUND' } });
  assert.equal(unknown.history.length, 0); // losing the binding is not waking
  const wake = reduceEyeState(unknown.state, { kind: 'sleep', value: { bound: true, asleep: false, source: 'synthetic-native-sleep' } });
  assert.deepEqual(wake.history, [{ kind: 'sleep_visual_summary', counts: { brighter: 1, darker: 1, motion: 0 }, total: 2 }]);
  assert.equal(wake.state.intent.state, 'CLOSED');
  assert.equal(readEyeState(wake.state).desired, 'closed');
  assert.equal(reduceEyeState(wake.state, { kind: 'sleep', value: { bound: true, asleep: false, source: 'synthetic-native-sleep' } }).history.length, 0);
});

test('unselected or shadow reflex requests never clear intention; a valid opening request remains closed in intent', () => {
  for (const reflex of [null, { evaluated: false, mode: null, action: 'none' } as const,
    { evaluated: true, mode: 'shadow', action: 'shadow', reached: true } as const]) {
    const out = reduceEyeState(ready(), request(1, 100, { reflex }), []);
    assert.equal(out.state.intent.state, 'CLOSED');
    assert.equal(out.state.opening, null);
  }
  const out = reduceEyeState(ready(), opening(), []);
  assert.equal(out.state.intent.state, 'CLOSED');
  assert.equal(out.state.device.state, 'opening');
  assert.equal(readEyeState(out.state).desired, 'closed');
});

test('only the exact current session, trigger seq, close action/nonce and real frame confirmation end closure', () => {
  const state = reduceEyeState(ready(), opening(), []).state;
  for (const change of [{ request_session: 'old-session' }, { request_seq: 99 }, { close_action: 'other' },
    { close_nonce: 'other' }, { frame_ready: false }, { cause: 'motion' as const }, { session: 'other' }]) {
    const out = reduceEyeState(state, completion(2, change));
    assert.equal(out.state.intent.state, 'CLOSED');
    assert.equal(out.history.length, 0);
  }
  const done = reduceEyeState(state, completion());
  assert.equal(done.state.intent.state, 'OPEN');
  assert.equal(done.state.intent.source, 'reflex-confirmed');
  assert.equal(done.state.device.frame_ready, true);
  assert.equal(done.state.close, null);
  assert.equal(done.history[0]!.kind, 'eye_reflex_opened');
  assert.equal(captureEyeAttention(done.state).items[0]!.reflex_opened, true);
  assert.equal(reduceEyeState(done.state, completion()).history.length, 0);
});

test('a delayed close-A reflex cannot cancel close-B; a new session loses old settings, not own intention', () => {
  let state = reduceEyeState(ready(), opening(), []).state;
  state = reduceEyeState(state, { ...close, action: 'close-2', nonce: 'nonce-2' }).state;
  const stale = reduceEyeState(state, completion());
  assert.equal(stale.state.intent.state, 'CLOSED');
  assert.equal(stale.state.close!.action, 'close-2');
  state = reduceEyeState(state, { ...binding, session: 'synthetic-session-2', kind: 'bind_session', seq: 0 }).state;
  assert.equal(state.intent.state, 'CLOSED');
  assert.equal(state.settings, null);
  assert.equal(state.close, null);
  assert.equal(reduceEyeState(state, completion()).status, 'foreign');
});

test('failure and open-mode stubs preserve intention; status is distinct from physical first-frame completion', () => {
  const state = reduceEyeState(ready(), opening(), []).state;
  const failed = reduceEyeState(state, completion(2, { outcome: 'failed', frame_ready: false, why: 'synthetic-switch-failed' }));
  assert.equal(failed.state.intent.state, 'CLOSED');
  assert.equal(failed.history[0]!.kind, 'eye_reflex_failed');
  const stub = reduceEyeState(state, status(2, { state: 'open', action: null, nonce: null, frame_ready: false }));
  assert.equal(stub.state.device.state, 'open');
  assert.equal(stub.state.device.frame_ready, false);
  assert.equal(stub.state.intent.state, 'CLOSED');
  const channelFailure = reduceEyeState(ready(), status(1, { state: 'failed', action: null, nonce: null, why: 'camera_unavailable' }));
  assert.equal(channelFailure.state.intent.state, 'CLOSED');
  assert.equal(channelFailure.state.device.state, 'failed');
  assert.equal(channelFailure.pulse, null);
});

test('new close rebinds or atomically replaces settings; duplicate commands and rejected settings cannot revive old data', () => {
  const state = reduceEyeState(reduceEyeState(initial(), { ...binding, kind: 'bind_session', seq: 0 }).state,
    { ...close, reflex: settings() }).state;
  const duplicate = reduceEyeState(state, { ...close, determined: true, reflex: settings(1) });
  assert.deepEqual(readEyeState(state).reflex_mode, { light: 'shadow', motion: 'shadow' });
  assert.equal(duplicate.status, 'duplicate');
  assert.equal(duplicate.state.intent.H, 0.5);
  assert.equal(duplicate.state.settings!.A, 0.5);
  const rebound = reduceEyeState(state, { ...close, action: 'close-2', nonce: 'nonce-2' }).state;
  assert.equal(rebound.settings!.A, 0.5);
  const replaced = reduceEyeState(rebound, { ...close, action: 'close-3', nonce: 'nonce-3', determined: true, reflex: settings(1) }).state;
  assert.equal(replaced.settings!.A, 1);
  assert.equal(replaced.intent.H, 1);
  const rejected = reduceEyeState(replaced, status(1, { action: 'close-3', nonce: 'nonce-3', why: 'reflex_range' })).state;
  assert.equal(rejected.settings, null);
  assert.equal(rejected.intent.state, 'CLOSED');
});

test('a subject open choice ends intention before the device changes; sleep overrides it without undoing the choice', () => {
  let state = reduceEyeState(ready(), status()).state;
  state = reduceEyeState(state, { ...binding, kind: 'open_eyes', action: 'open-1', nonce: 'open-nonce-1', origin: 'subject' }).state;
  assert.equal(state.intent.state, 'OPEN');
  assert.equal(state.device.state, 'closed');
  assert.equal(state.device.frame_ready, false);
  assert.equal(readEyeState(state).desired, 'open');
  state = reduceEyeState(state, { kind: 'sleep', value: { bound: true, asleep: true, source: 'synthetic-native-sleep' } }).state;
  state = reduceEyeState(state, { ...close, origin: 'sleep', action: 'sleep-close', nonce: 'sleep-nonce' }).state;
  assert.equal(state.intent.state, 'OPEN');
  assert.equal(readEyeState(state).desired, 'closed');
  state = reduceEyeState(state, { kind: 'sleep', value: { bound: true, asleep: false, source: 'synthetic-native-sleep' } }).state;
  assert.equal(readEyeState(state).desired, 'open');
});

test('journal replay and explicit coverage reconstruct the same state without a separate persistent store', () => {
  const first = request(1, 100), second = request(2, 120);
  const afterFirst = reduceEyeState(ready(), first, []).state;
  const captured = captureEyeAttention(afterFirst);
  const live = reduceEyeState(commitEyeAttention(afterFirst, captured, captured.coveredRefs), second, [first]).state;
  const events: EyeEvent[] = [{ ...binding, kind: 'bind_session', seq: 0 }, close, first];
  let replayed = initial();
  const prefix: EyeRequestEvidence[] = [];
  for (const event of events) {
    replayed = reduceEyeState(replayed, event, prefix).state;
    if (event.kind === 'wake_request') prefix.push(event);
  }
  // The original journal's actual covered refs, not a fresh implicit consume-all.
  replayed = commitEyeAttention(replayed, JSON.parse(JSON.stringify(captured)), captured.coveredRefs);
  replayed = reduceEyeState(replayed, second, prefix).state;
  assert.deepEqual(replayed, live);
  assert.deepEqual(replayed.pending.map(entry => entry.ref.seq), [2]);
  assert.equal(replayed.pending[0]!.strength.n, 1);
  near(replayed.pending[0]!.strength.s, 0.5);
  assert.equal(readEyeState(replayed).opensOpportunity, false);
});
