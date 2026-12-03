import assert from 'node:assert/strict';
import { mkdtempSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import test from 'node:test';
import type { TestContext } from 'node:test';
import { checkEffectorCommand, decodeEdgeRecord, EDGE_IFACE, EYE_IFACE } from '../src/edge-percept-contract.ts';
import type { EffectorCommand, EyeCommand, WakeRequestRecord, SensoryStatusRecord, ReflexOpenRecord } from '../src/edge-percept-contract.ts';
import type { EyeReflexSettings } from '../src/eye-state.ts';
import { createEyeState, reduceEyeState } from '../src/eye-state.ts';
import type { EyeJournalEntry } from '../src/percept-history.ts';
import { createManualLiveChoiceClock } from '../src/passive-time.ts';
import { createPerceptualCycle, readNativePerceptualCommit } from '../src/perceptual-cycle.ts';
import type { PerceptualCycleOptions } from '../src/perceptual-cycle.ts';
import { PerceptualJournal } from '../src/perceptual-journal.ts';

const B = 'synthetic-eye-body', S = 'synthetic-session', C = 'synthetic-edge-clock';
const nonce = 'ab'.repeat(16);
const near = (a: number, b: number) => assert.ok(Math.abs(a - b) < 1e-10, `${a} != ${b}`);
function settings(): EyeReflexSettings {
  return { params: { version: 'eye-reflex/1', intensity_cap: 3, repeat_discount: .5,
    window_s: 300, threshold: .8, arousal_neutral: .5 }, mode: { light: 'shadow', motion: 'shadow' },
  q: { light: null, motion: null }, A: null, H: .5 };
}
function wake(seq: number, t = 100, extra: Partial<WakeRequestRecord> = {}): WakeRequestRecord {
  return { iface: EYE_IFACE, kind: 'wake_request', sense: 'camera', body_id: B, session: S, seq,
    cause: 'brighter', magnitude: Math.LN2 * 3, suddenness: 1, late: false, repeats: 0,
    reflex: null, self_caused: false, self_caused_by: null, close_action: null, close_nonce: null,
    t, t_evaluated: t, t_reported: t, clock: C, ...extra };
}
function status(seq: number, extra: Partial<SensoryStatusRecord> = {}): SensoryStatusRecord {
  return { iface: EYE_IFACE, kind: 'sensory_status', sense: 'camera', body_id: B, session: S, seq,
    state: 'closed', frame_ready: true, action: null, nonce: null, why: null, t: 100, clock: C, ...extra };
}
function opened(seq: number, extra: Partial<ReflexOpenRecord> = {}): ReflexOpenRecord {
  return { iface: EYE_IFACE, kind: 'reflex_open', body_id: B, session: S, seq, outcome: 'opened', frame_ready: true,
    cause: 'brighter', request_session: S, request_seq: 2, close_action: 'close', close_nonce: nonce,
    params_version: 'eye-reflex/1', switch_s: .2, first_frame_s: .1, why: null, t: 100, clock: C, ...extra };
}
function fixture(t: TestContext, enabled = true, send?: PerceptualCycleOptions['send']) {
  const directory = mkdtempSync(join(tmpdir(), 'eye-native-'));
  const wall = createManualLiveChoiceClock(100), mono = createManualLiveChoiceClock(100), sent: EffectorCommand[] = [];
  const options: PerceptualCycleOptions = { instanceDirectory: directory, journalId: 'synthetic-eye-journal',
    body: { body_id: B, label: 'synthetic body' }, observationVersion: 'V2', clock: wall.sample, monotonic: mono.sample,
    ...(enabled ? { eyes: { clock: C, motion_threshold: { value: .15, source: 'synthetic-calibration' } } } : {}),
    send(command) { sent.push(command); return send?.(command) ?? 'handed_over'; } };
  let cycle = createPerceptualCycle(options);
  t.after(() => cycle.close()); // preserve each synthetic instance, including failures
  const f = { get cycle() { return cycle; }, options, wall, mono, sent,
    advance(to: number) { wall.advanceTo(to); mono.advanceTo(to); },
    echo(seq = 1, edge = 100, session = S) {
      const probe = cycle.probe();
      assert.equal(cycle.receive({ iface: EDGE_IFACE, kind: 'link_echo', body_id: B, session, seq,
        nonce: probe.nonce, clocks: { [C]: edge } }).outcome, 'ADMITTED');
    },
    closeEyes(id = 'engineering-close') { return cycle.eyes!.command({ requestId: id, kind: 'close_eyes' }); },
    injectQ(start: number, end: number, q: number) { cycle.eyes!.inject({ kind: 'expectation', habit: 'light',
      value: { start, end, q, clock: 'core-monotonic', source: 'not-retained-as-real-source' } }); },
    cold(extra: Partial<PerceptualCycleOptions> = {}) { cycle.close(); cycle = createPerceptualCycle({ ...options, ...extra }); return cycle; },
    records() {
      cycle.close(); const journal = PerceptualJournal.open({ instanceDirectory: directory, journalId: options.journalId, bodyId: B });
      try { return journal.recover().records; } finally { journal.close(); }
    },
  };
  return f;
}
function eyeRows(f: ReturnType<typeof fixture>): EyeJournalEntry[] {
  return f.records().flatMap(r => r.stream === 'events' && (r.value as { event: string }).event === 'eye' ? [r.value as EyeJournalEntry] : []);
}

test('kind/version dispatch keeps old 0.3 bytes and accepts only new 0.4 eye kinds', () => {
  const old = { iface: EDGE_IFACE, kind: 'text_arrival', body_id: B, session: S, seq: 1,
    device: 'chat', item: 'opaque', sender_label: null, t_arrival: 100, clock: C, size: null };
  assert.equal(JSON.stringify(decodeEdgeRecord(old)), JSON.stringify(old));
  assert.throws(() => decodeEdgeRecord({ ...old, iface: EYE_IFACE }));
  for (const record of [wake(2), status(3), opened(4)]) {
    assert.deepEqual(decodeEdgeRecord(record), record);
    assert.throws(() => decodeEdgeRecord({ ...record, iface: EDGE_IFACE }));
    assert.throws(() => decodeEdgeRecord({ ...record, level: 'strong' }));
  }
});

/** Exact scalar formula in frozen edge 88ef6a4 eyelid.py:191-195; the
 * detector reports max(last three qualifying values), not a probability. */
function edgeMotion(previous: readonly number[], grid: readonly number[]): number {
  const delta = grid.map((value, index) => value - previous[index]!);
  const sorted = [...delta].sort((a, b) => a - b), half = sorted.length / 2;
  const median = (sorted[half - 1]! + sorted[half]!) / 2;
  const meanChange = delta.reduce((sum, value) => sum + Math.abs(value - median), 0) / grid.length;
  return meanChange / Math.max(grid.reduce((sum, value) => sum + value, 0) / grid.length, 1);
}
function motionRun(): number[] {
  const low = Array<number>(144).fill(8), mixed = [...Array<number>(72).fill(8), ...Array<number>(72).fill(248)];
  return [edgeMotion(mixed, low), edgeMotion(low, mixed), edgeMotion(mixed, low)];
}

test('real edge motion formula reports 15 and the closed codec/native ingress must admit it', t => {
  const run = motionRun(); assert.deepEqual(run, [15, .9375, 15]);
  const request = wake(2, 100, { cause: 'motion', magnitude: Math.max(...run) });
  assert.equal((decodeEdgeRecord(request) as WakeRequestRecord).magnitude, 15);
  const f = fixture(t); f.echo(); f.closeEyes();
  assert.equal(f.cycle.receive(request).outcome, 'ADMITTED');
  const rows = eyeRows(f), recorded = rows.find(r => r.record.kind === 'wake_request')!;
  assert.equal(recorded.assessment!.I, 1); assert.equal(recorded.assessment!.s, 1);
  assert.equal(recorded.pulse!.strength, 1);
});

test('pure eye reducer admits the same edge motion 15 while retaining the original intensity cap', () => {
  const binding = { body_id: B, session: S, clock: C };
  let state = reduceEyeState(createEyeState({ motion_threshold: { value: .15, source: 'synthetic' } }),
    { ...binding, kind: 'bind_session', seq: 0 }).state;
  state = reduceEyeState(state, { ...binding, kind: 'close_eyes', action: 'close', nonce, origin: 'engineering' }).state;
  const result = reduceEyeState(state, wake(1, 100, { cause: 'motion', magnitude: Math.max(...motionRun()) }), []);
  assert.equal(result.assessment!.I, 1); assert.equal(result.assessment!.s, 1);
  for (const magnitude of [-.1, Infinity, NaN]) assert.throws(() => reduceEyeState(state, wake(2, 100, { cause: 'motion', magnitude }), []));
});

test('eye wire rejects impossible timing, signed magnitudes, self-cause and frame claims', () => {
  for (const bad of [{ t: 101 }, { t_reported: 99 }, { magnitude: -1 }, { cause: 'darker', magnitude: 1 },
    { cause: 'motion', magnitude: -.1 }, { cause: 'motion', magnitude: Infinity }, { cause: 'motion', magnitude: NaN },
    { self_caused: true }, { close_action: 'close' }, { sense: 'mic' }]) {
    assert.throws(() => decodeEdgeRecord({ ...wake(1), ...bad }));
  }
  assert.throws(() => decodeEdgeRecord(opened(1, { frame_ready: false })));
  assert.throws(() => decodeEdgeRecord(opened(1, { first_frame_s: null })));
  assert.throws(() => decodeEdgeRecord(status(1, { state: 'failed', frame_ready: true })));
  assert.throws(() => decodeEdgeRecord(status(1, { action: 'close', nonce: null })));
  assert.doesNotThrow(() => decodeEdgeRecord(status(1, { state: 'open', frame_ready: false })));
});

test('unevaluated reflex is not evaluated-below-threshold; detailed edge diagnostics stay typed', () => {
  const skipped = { evaluated: false, why_not: 'late', mode: 'shadow', params_version: 'eye-reflex/1', action: 'none' } as const;
  assert.deepEqual((decodeEdgeRecord(wake(1, 100, { reflex: skipped })) as WakeRequestRecord).reflex, skipped);
  assert.throws(() => decodeEdgeRecord(wake(1, 100, { reflex: { ...skipped, I: 0 } })));
  const full = { evaluated: true, why_not: null, mode: 'shadow', params_version: 'eye-reflex/1', action: 'shadow',
    I: 1, S: 1, U: .5, n: 1, q: 0, A: .5, H: .5, g: 1, E: .5, Eg: .5, threshold: .8, reached: false } as const;
  assert.deepEqual((decodeEdgeRecord(wake(1, 100, { reflex: full })) as WakeRequestRecord).reflex, full);
  assert.throws(() => decodeEdgeRecord(wake(1, 100, { reflex: { ...full, mode: 'off' } })));
});

test('commands have original action/nonce, no seq; nested getters never run', () => {
  const command: EyeCommand = { iface: EYE_IFACE, kind: 'close_eyes', body_id: B, session: S,
    action: 'close', nonce, reason: 'engineering-check', reflex: settings() };
  assert.deepEqual(checkEffectorCommand(command), command);
  assert.throws(() => checkEffectorCommand({ ...command, seq: 1 } as EyeCommand));
  let called = 0;
  const bad = { ...wake(1), get magnitude() { called++; return 1; } };
  assert.throws(() => decodeEdgeRecord(bad)); assert.equal(called, 0);
  assert.throws(() => checkEffectorCommand({ ...command, kind: 'open_eyes' }));
});

test('absent opt-in has no eye state or prompt and rejects new records without a new opportunity', t => {
  const f = fixture(t, false); f.echo();
  assert.equal(f.cycle.eyes, undefined);
  assert.deepEqual(JSON.parse(f.cycle.port.capture().text), { now: {}, earlier: [] });
  assert.deepEqual(f.cycle.receive(wake(2)), { outcome: 'REFUSED', code: 'EYES_NOT_CONFIGURED', salient: null });
  assert.equal(eyeRows(f).length, 0);
});

test('one shared identity accepts late seq and rejects conflicting kinds; eye alone never triggers', t => {
  const f = fixture(t); f.echo(); f.closeEyes();
  assert.deepEqual(f.cycle.receive(wake(8)), { outcome: 'ADMITTED', code: null, salient: null });
  assert.equal(f.cycle.receive(wake(3, 95)).outcome, 'ADMITTED');
  assert.equal(f.cycle.eyes!.read().attention.items[0]!.count, 2);
  assert.equal(f.cycle.eyes!.read().ingressMaxSeq, 8);
  assert.equal(f.cycle.receive(wake(8)).outcome, 'DUPLICATE');
  assert.equal(f.cycle.receive(status(8)).code, 'SEQ_CONFLICT');
  const rows = eyeRows(f).filter(r => r.record.kind === 'wake_request');
  assert.equal(rows.length, 2); assert.equal(rows.filter(r => r.pulse !== null).length, 2);
  assert.deepEqual(rows.map(r => r.assessment!.n), [0, 0]); // future event in journal prefix is excluded
});

test('engineering command is once-only and cannot consume unpresented event/attention cuts', t => {
  const f = fixture(t); f.echo(); f.closeEyes();
  f.cycle.receive(wake(2));
  const before = f.cycle.eyes!.read().attention;
  const first = f.cycle.eyes!.command({ requestId: 'explicit-open', kind: 'open_eyes' });
  const replay = f.cycle.eyes!.command({ requestId: 'explicit-open', kind: 'close_eyes' });
  assert.deepEqual(first, replay); assert.equal(f.sent.length, 2);
  assert.deepEqual(f.cycle.eyes!.read().attention, before);
  assert.deepEqual(readNativePerceptualCommit(f.cycle.port, 'explicit-open')!.covers, { history: [0, 0], events: [0, 0] });
  const p = JSON.parse(f.cycle.port.capture().text);
  assert.equal(p.now.eyes.intent.source, 'not your own choice'); assert.equal(p.now.eyes.attention[0].count, 1);
  assert.equal(Object.hasOwn(p.now.eyes, 'arousal'), false);
  assert.equal(f.cycle.eyes!.read().A.source, 'neutral-config');
});

test('original capture/commit covers shown refs only; later eye and reused THINK snapshot are safe', t => {
  const f = fixture(t); f.echo(); f.closeEyes(); f.cycle.receive(wake(2));
  const snapshot = f.cycle.port.capture();
  f.cycle.receive(wake(3, 100, { cause: 'motion', magnitude: .45 }));
  f.cycle.port.commit({ requestId: 'root', snapshot, action: null, validateBeforeSend: () => true });
  assert.deepEqual(f.cycle.eyes!.read().attention.items.map(x => x.cause), ['motion']);
  f.cycle.port.commit({ requestId: 'think-child', snapshot, action: null, validateBeforeSend: () => true });
  assert.equal(f.cycle.eyes!.read().attention.items.length, 1);
  f.cold(); assert.deepEqual(f.cycle.eyes!.read().attention.items.map(x => x.cause), ['motion']);
  assert.equal(f.sent.length, 1);
});

test('RTT midpoint is not a q proof; the whole original interval must fit the Core window', t => {
  const f = fixture(t); const probe = f.cycle.probe(); f.advance(102);
  assert.equal(f.cycle.receive({ iface: EDGE_IFACE, kind: 'link_echo', body_id: B, session: S, seq: 1,
    nonce: probe.nonce, clocks: { [C]: 10 } }).outcome, 'ADMITTED');
  f.closeEyes(); f.injectQ(105, 106, .7); f.advance(107);
  f.cycle.receive(wake(2, 14.5));
  const row = eyeRows(f).find(r => r.record.kind === 'wake_request')!;
  assert.equal(row.assessment!.q, 0); assert.equal(row.assessment!.q_source, 'UNBOUND');
  near(row.assessment!.s, 1);
});

test('q rechecks drift and a normal tighter echo without requiring generation to change', t => {
  const f = fixture(t); f.echo(1, 10); f.closeEyes(); f.injectQ(1100, 1101, .7); f.advance(1100.5);
  f.cycle.receive(wake(2, 1010.5)); // [1099.4995,1101.5005], not contained
  f.echo(3, 1010.5); // same generation, exact new original anchor
  f.cycle.receive(wake(4, 1010.5));
  const rows = eyeRows(f).filter(r => r.record.kind === 'wake_request');
  assert.deepEqual(rows.map(r => r.assessment!.q), [0, .7]);
  assert.equal(rows[1]!.assessment!.q_source, 'engineering');
});

test('same-name clock step clears q even if a later timestamp fits the old Core window', t => {
  const f = fixture(t); f.echo(1, 10); f.closeEyes(); f.injectQ(105, 106, .7);
  f.advance(101); f.echo(2, 9); f.advance(106);
  f.cycle.receive(wake(3, 13.5));
  assert.equal(f.cycle.eyes!.read().expectations.light, null);
  assert.equal(eyeRows(f).find(r => r.record.kind === 'wake_request')!.assessment!.q, 0);
});

test('clock-step and cold-handshake boundaries exclude earlier timelines from n without erasing pending', t => {
  const f = fixture(t); f.advance(1000); f.echo(1, 1000); f.closeEyes();
  f.advance(1001); f.cycle.receive(wake(2, 1001));
  f.advance(1002); f.echo(3, 2); // original clock generation changes
  f.advance(2004); f.cycle.receive(wake(4, 1004)); // now beyond since=1002.002
  assert.equal(f.cycle.eyes!.read().attention.items[0]!.count, 2);
  f.cold(); // no proof of monotonic continuity across this process boundary
  assert.equal(f.cycle.eyes!.read().attention.items[0]!.count, 2);
  f.echo(5, 1004); f.advance(2005); f.cycle.receive(wake(6, 1005));
  const rows = eyeRows(f).filter(r => r.record.kind === 'wake_request');
  assert.deepEqual(rows.map(r => r.assessment!.n), [0, 0, 0]);
  assert.deepEqual(rows.map(r => r.assessment!.U), [1, 1, 1]);
});

test('wire q stays null because same-name edge clock rollback can revive an old until', t => {
  const f = fixture(t); f.echo(); f.injectQ(100, 200, .7);
  f.cycle.eyes!.command({ requestId: 'rollback-q', kind: 'close_eyes', reflex: settings() });
  const sentQ = (f.sent[0] as EyeCommand).reflex!.q.light;
  f.advance(150); f.echo(2, 50); f.advance(230);
  assert.equal(f.cycle.eyes!.read().expectations.light, null);
  // Frozen edge Reflex.assess tests only t<=until in the named clock. There is
  // no Core generation there: at Core230/edge130 a previously sent q can survive.
  if (sentQ !== null) {
    assert.ok(sentQ.until !== null && 130 <= sentQ.until);
    t.diagnostic(JSON.stringify({ coreNow: 230, edgeNow: 130, expiredCoreEnd: 200, oldSentQ: sentQ, edgeWouldStillUseQ: true }));
  }
  assert.equal(sentQ, null);
});

test('downstream q remains null while inbound Core q still uses its complete window proof', t => {
  const f = fixture(t); const probe = f.cycle.probe(); f.advance(102);
  f.cycle.receive({ iface: EDGE_IFACE, kind: 'link_echo', body_id: B, session: S, seq: 1,
    nonce: probe.nonce, clocks: { [C]: 10 } });
  f.injectQ(100, 200, .7);
  f.cycle.eyes!.command({ requestId: 'q-close', kind: 'close_eyes', reflex: settings() });
  const command = f.sent[0] as EyeCommand;
  assert.deepEqual(command.reflex!.q, { light: null, motion: null });
  assert.equal(command.reflex!.A, null); assert.equal(f.cycle.eyes!.read().A.source, 'neutral-config');
  const malicious = { ...settings(), q: { light: { value: .9, until: 9999, clock: C }, motion: null } };
  assert.throws(() => f.cycle.eyes!.command({ requestId: 'unproved', kind: 'close_eyes', reflex: malicious }));
  assert.throws(() => f.cycle.eyes!.command({ requestId: 'enabled', kind: 'close_eyes',
    reflex: { ...settings(), mode: { light: 'enabled', motion: 'off' } } }));
  assert.equal(f.sent.length, 1);
  f.cycle.receive(wake(2, 10));
  near(eyeRows(f).find(r => r.record.kind === 'wake_request')!.assessment!.q, .7);
});

test('cold replay preserves historical q/A strength, clears live sources and never resends', t => {
  const f = fixture(t); f.echo(); f.closeEyes(); f.injectQ(90, 110, .8);
  f.cycle.eyes!.inject({ kind: 'arousal', value: { value: .9, source: 'claimed-real' } });
  f.cycle.receive(wake(2));
  near(f.cycle.eyes!.read().attention.items[0]!.max_strength, .2);
  f.cold();
  const read = f.cycle.eyes!.read(); near(read.attention.items[0]!.max_strength, .2);
  assert.equal(read.intent.state, 'CLOSED'); assert.equal(read.binding, null); assert.equal(read.command, null);
  assert.deepEqual(read.expectations, { light: null, motion: null }); assert.equal(read.A.value, .5);
  assert.throws(() => f.cycle.eyes!.command({ requestId: 'premature', kind: 'open_eyes' }));
  assert.equal(f.cycle.eyes!.command({ requestId: 'engineering-close', kind: 'close_eyes' }).commands[0]!.state, 'UNKNOWN');
  f.echo(3); f.cycle.receive(wake(4)); near(f.cycle.eyes!.read().attention.items[0]!.max_strength, 1);
  f.cold(); // second cold replay must respect the first cold process boundary
  near(f.cycle.eyes!.read().attention.items[0]!.max_strength, 1);
  assert.equal(f.sent.length, 1);
  const rows = eyeRows(f).filter(r => r.record.kind === 'wake_request');
  assert.deepEqual(rows.map(r => [r.assessment!.q, r.assessment!.A]), [[.8, .9], [0, .5]]);
});

test('engineering sleep source stays explicit; wake emits one aggregate, not individual sleep pulses', t => {
  const f = fixture(t); f.echo(); f.closeEyes();
  f.cycle.eyes!.inject({ kind: 'sleep', value: { bound: true, asleep: true, source: 'pretend-physical' } });
  f.cycle.receive(wake(2)); f.cycle.receive(wake(3, 100, { cause: 'darker', magnitude: -Math.LN2 }));
  assert.equal(f.cycle.eyes!.read().attention.items.length, 0);
  f.cycle.eyes!.inject({ kind: 'sleep', value: { bound: true, asleep: false, source: 'pretend-physical' } });
  const snapshot = f.cycle.port.capture(), parsed = JSON.parse(snapshot.text);
  assert.deepEqual(parsed.now.eyes.sleep, { reported: 'awake' });
  assert.equal(f.cycle.eyes!.read().sleep.source, 'engineering');
  assert.equal(parsed.now.eyes.history.filter((h: { what: string }) => h.what === 'visual changes during indicated sleep').length, 1);
  f.cycle.port.commit({ requestId: 'awake', snapshot, action: null, validateBeforeSend: () => true });
  assert.equal(JSON.parse(f.cycle.port.capture().text).now.eyes.history, undefined);
  assert.equal(eyeRows(f).filter(r => r.pulse !== null).length, 0);
});

test('cold reconstruction uses the recorded past strength even if current motion calibration differs', t => {
  const f = fixture(t); f.echo(); f.closeEyes();
  f.cycle.receive(wake(2, 100, { cause: 'motion', magnitude: .45 }));
  near(f.cycle.eyes!.read().attention.items[0]!.max_strength, 1);
  f.cold({ eyes: { clock: C, motion_threshold: { value: .9, source: 'different-current-calibration' } } });
  near(f.cycle.eyes!.read().attention.items[0]!.max_strength, 1);
});

test('two cold starts cannot resurrect an old engineering asleep source and lose new pending attention', t => {
  const f = fixture(t); f.echo(); f.closeEyes();
  f.cycle.eyes!.inject({ kind: 'sleep', value: { bound: true, asleep: true, source: 'synthetic' } });
  f.cold(); f.echo(2); f.cycle.receive(wake(3));
  assert.equal(f.cycle.eyes!.read().attention.items[0]!.count, 1);
  f.cold();
  assert.equal(f.cycle.eyes!.read().attention.items[0]!.count, 1);
  assert.equal(f.cycle.eyes!.read().sleep.bound, false);
  const rows = eyeRows(f);
  assert.equal(rows.filter(r => r.resetSources).length, 1);
  assert.equal(rows.filter(r => r.pulse !== null).length, 1);
});

test('nonce-matched reflex rejection clears all old settings without rewriting own intent', t => {
  const f = fixture(t); f.echo();
  f.cycle.eyes!.command({ requestId: 'configured-close', kind: 'close_eyes', reflex: settings() });
  const command = f.sent[0] as EyeCommand;
  assert.equal(f.cycle.eyes!.read().reflex_mode.light, 'shadow');
  f.cycle.receive(status(2, { action: command.action, nonce: 'cd'.repeat(16), why: 'reflex_range' }));
  assert.equal(f.cycle.eyes!.read().reflex_mode.light, 'shadow');
  f.cycle.receive(status(3, { action: command.action, nonce: command.nonce, why: 'reflex_range' }));
  assert.deepEqual(f.cycle.eyes!.read().reflex_mode, { light: 'off', motion: 'off' });
  assert.equal(f.cycle.eyes!.read().intent.state, 'CLOSED');
});

test('not-sent and thrown sends retain original once states; physical failure never opens intention', t => {
  let count = 0;
  const f = fixture(t, true, () => { count++; if (count === 1) return 'not_sent'; throw new Error('synthetic-send'); });
  f.echo();
  assert.equal(f.closeEyes('not-sent').commands[0]!.state, 'NOT_SENT');
  assert.equal(f.cycle.eyes!.read().intent.state, 'CLOSED'); assert.equal(f.cycle.eyes!.read().command, null);
  assert.equal(f.closeEyes('unknown').commands[0]!.state, 'UNKNOWN');
  const cmd = f.sent[1] as EyeCommand;
  f.cycle.receive(status(2, { state: 'failed', frame_ready: false, why: 'camera_failed', action: cmd.action, nonce: cmd.nonce }));
  assert.equal(f.cycle.eyes!.read().intent.state, 'CLOSED'); assert.equal(f.cycle.eyes!.read().device.state, 'failed');
  f.cold();
  assert.equal(f.closeEyes('not-sent').commands[0]!.state, 'NOT_SENT');
  assert.equal(f.closeEyes('unknown').commands[0]!.state, 'UNKNOWN');
  assert.equal(f.sent.length, 2);
});

test('reflex-open requires matching current close and triggering seq; open stub is not physical success', t => {
  const f = fixture(t); f.echo(); f.closeEyes(); const cmd = f.sent[0] as EyeCommand;
  f.cycle.receive(status(2, { state: 'open', frame_ready: false, action: cmd.action, nonce: cmd.nonce }));
  assert.equal(f.cycle.eyes!.read().intent.state, 'CLOSED');
  f.cycle.receive(opened(3, { close_action: cmd.action, close_nonce: cmd.nonce, request_seq: 999 }));
  assert.equal(f.cycle.eyes!.read().intent.state, 'CLOSED');
  const reflex = { evaluated: true, why_not: null, mode: 'enabled', params_version: 'eye-reflex/1', action: 'opening',
    I: 1, S: 1, U: 1, n: 0, q: 0, A: .5, H: .5, g: 1, E: 1, Eg: 1, threshold: .8, reached: true } as const;
  f.cycle.receive(wake(4, 100, { close_action: cmd.action, close_nonce: cmd.nonce, reflex }));
  f.cycle.receive(opened(5, { close_action: cmd.action, close_nonce: cmd.nonce, request_seq: 4 }));
  assert.equal(f.cycle.eyes!.read().intent.state, 'OPEN');
  assert.equal(f.cycle.eyes!.read().device.frame_ready, true);
  assert.equal(f.cycle.eyes!.read().attention.items[0]!.reflex_opened, true);
  // Synthetic receipt mapping only: this API still never sends an enabled setting.
});
