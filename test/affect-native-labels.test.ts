import assert from 'node:assert/strict';
import { spawnSync } from 'node:child_process';
import { mkdtempSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { createPerceptualCycle, readNativePerceptualAffectSession } from '../src/perceptual-cycle.ts';
import { createManualLiveChoiceClock } from '../src/passive-time.ts';
import { fileURLToPath } from 'node:url';
import test from 'node:test';
import { recordNativeAffectFact } from '../src/affect-event-input.ts';
import type { AffectNativeFact } from '../src/affect-event-input.ts';
import { EDGE_IFACE } from '../src/edge-percept-contract.ts';
import type { SayCommand, WriteCommand, PlaybackRecord, WriteReceiptRecord } from '../src/edge-percept-contract.ts';
import { buildNativeN1Scene, labelNativeHorizons } from '../research/affect-live-n1/native-labels.ts';
import type { NativeN1SceneInput, LabelTime } from '../research/affect-live-n1/native-labels.ts';

const PROCESS = 'synthetic-process';
function input(patch: Partial<NativeN1SceneInput> = {}): NativeN1SceneInput {
  return { sceneId: 'scene-one', familyId: 'family-one',
    source: { kind: 'controlled-synthetic', recordRef: 'simulation-source' },
    start: { recordRef: 'start-row', processId: PROCESS,
      affectSession: { startMs: 0, timeBasis: 'CORE_MONOTONIC_MS' } }, endMs: 400000,
    records: [], commands: [], attempts: [], playbacks: [], receipts: [],
    coverage: [{ recordRef: 'complete-coverage', startMs: 0, endMs: 400000 }], insertedQuiet: [], ...patch };
}
function heard(tMs: number, seq: number, patch: Partial<AffectNativeFact> = {}) {
  const fact = { kind: 'heard', tMs, timeBasis: 'CORE_RECEIVE_MONOTONIC_MS',
    ref: { body_id: 'body', session: 'session', seq }, body_id: 'body', session: 'session',
    actionId: null, nonce: null, requestId: null, addressed: 'to_her', current: true, late: false,
    segment: seq, edgeTime: { t: tMs / 1000, clock: 'edge-clock' }, observedCoreWallSeconds: 1000,
    ...patch } as AffectNativeFact;
  return { recordRef: 'heard-' + seq, processId: PROCESS, affect: recordNativeAffectFact(fact) };
}
function time(tMs: number, ref = 'start-proof'): LabelTime {
  return { source: 'core', processId: PROCESS, recordRef: ref, tMs };
}
function command(n = 1, kind: 'say' | 'write' = 'say') {
  const base = { iface: EDGE_IFACE, body_id: 'body', session: 'session', action: 'action-' + n,
    nonce: String(n).padStart(32, '0'), text: 'Synthetic output.' };
  const c: SayCommand | WriteCommand = kind === 'say' ? { ...base, kind, lang: 'en' } : { ...base, kind, device: 'chat' };
  return { recordRef: 'command-' + n, command: c };
}
function playback(n = 1, at = 5000) {
  return { recordRef: 'playback-start-' + n, commandRef: 'command-' + n, start: time(at, 'playback-clock-' + n) };
}
function attempt(n = 1, at = 4000) {
  return { recordRef: 'send-entry-' + n, commandRef: 'command-' + n, kind: 'send-entry' as const,
    at: time(at, 'entry-clock-' + n) };
}
function receipt(n = 1, patch: Partial<PlaybackRecord> = {}, receivedMs = 9000) {
  const c = command(n).command;
  const r: PlaybackRecord = { iface: EDGE_IFACE, kind: 'playback', body_id: c.body_id, session: c.session,
    seq: n + 100, action: c.action, nonce: c.nonce, played_units: [...c.text].length, total_units: [...c.text].length,
    complete: true, interrupted_by: null, t_start: 5, t_end: 9, clock: 'edge-clock', ...patch };
  return { recordRef: 'receipt-' + n, receipt: r, receivedMs };
}
function writeReceipt(state: WriteReceiptRecord['state'], delivery: WriteReceiptRecord['delivery'],
  why: WriteReceiptRecord['why'], seq = 101) {
  const c = command(1, 'write').command;
  return { recordRef: 'write-receipt-' + seq, receivedMs: 9000 + seq,
    receipt: { iface: EDGE_IFACE, kind: 'write_receipt' as const, body_id: c.body_id, session: c.session,
      seq, action: c.action, nonce: c.nonce, state, delivery, why, typing_s: 1, t: 9, clock: 'edge-clock' } };
}
function dispatch(state: 'NOT_SENT' | 'HANDED_OVER' | 'UNKNOWN', tMs = 5000) {
  const c = command().command;
  return { recordRef: 'dispatch', processId: PROCESS, affect: recordNativeAffectFact({
    kind: 'dispatch', command: 'SAY', state, tMs, timeBasis: 'CORE_DISPATCH_MONOTONIC_MS',
    ref: null, body_id: c.body_id, session: c.session, actionId: c.action, nonce: c.nonce, requestId: 'request-one' }) };
}
function sayScene(patch: Partial<NativeN1SceneInput> = {}) {
  return input({ commands: [command()], attempts: [attempt()], playbacks: [playback()], receipts: [receipt()], ...patch });
}

test('strict future targets, inclusive horizon end, and positives before a complete observation window', () => {
  const s = input({ records: [heard(0, 1), heard(10000, 2), heard(30000, 3)], endMs: 30000,
    coverage: [{ recordRef: 'coverage', startMs: 0, endMs: 30000 }] });
  assert.equal(labelNativeHorizons(s, 0).p1_10.targetRef, 'heard-2');
  assert.equal(labelNativeHorizons(s, 10000).p1_10.y, 0);
  assert.equal(labelNativeHorizons(s, 30000).p1_30.status, 'censored');
  assert.equal(labelNativeHorizons({ ...s, coverage: [] }, 0).p1_120.y, 1);
  assert.equal(labelNativeHorizons(input({ records: [heard(0, 1)] }), 0).p1_30.y, 0);
});
test('coverage holes prevent negatives and unexposed labels; adjacent complete intervals join', () => {
  const gap = input({ coverage: [{ recordRef: 'a', startMs: 0, endMs: 9999 }, { recordRef: 'b', startMs: 10001, endMs: 400000 }] });
  const h = labelNativeHorizons(gap, 0);
  assert.equal(h.p1_30.status, 'censored'); assert.equal(h.p2_30.status, 'censored'); assert.equal(h.p3_next.status, 'censored');
  const joined = input({ coverage: [{ recordRef: 'a', startMs: 0, endMs: 10000 }, { recordRef: 'b', startMs: 10000, endMs: 400000 }] });
  assert.equal(labelNativeHorizons(joined, 0).p1_30.y, 0);
  assert.equal(labelNativeHorizons(joined, 0).p3_next.status, 'unexposed');
});
test('p2 uses a real start; a receipt request-time fallback cannot create exposure', () => {
  assert.equal(labelNativeHorizons(sayScene(), 0).p2_30.y, 0);
  const missing = sayScene({ playbacks: [], receipts: [receipt(1, { t_start: 0 })] });
  const h = labelNativeHorizons(missing, 0).p2_30;
  assert.equal(h.status, 'unknown'); assert.equal(h.reason, 'UNPROVED_START_CLOCK');
});
test('first unknown playback or send is never replaced with later successful evidence', () => {
  const s = sayScene({ commands: [command(), command(2)], attempts: [attempt(), attempt(2, 10000)],
    playbacks: [playback(), playback(2, 11000)], receipts: [receipt(2, { t_start: 11, t_end: 12 }, 12000)] });
  const h = labelNativeHorizons(s, 0);
  assert.equal(h.p2_30.status, 'censored'); assert.equal(h.p2_30.targetRef, 'playback-start-1');
  assert.equal(h.p3_next.status, 'censored'); assert.equal(h.p3_next.targetRef, 'send-entry-1');
});
test('uncertain starts crossing either boundary remain unknown; exact current start is not future', () => {
  for (const [lo, hi] of [[0, 1], [29999, 30001]]) {
    const s = sayScene({ playbacks: [{ ...playback(), start: { source: 'edge-mapped', recordRef: 'edge-time',
      processId: PROCESS, clock: 'edge-clock', coreLowerMs: lo!, coreUpperMs: hi!, anchorRefs: ['probe', 'echo'] } }],
      receipts: [receipt(1, { t_end: 33 }, 33000)] });
    assert.equal(labelNativeHorizons(s, 0).p2_30.reason, 'START_CROSSES_WINDOW');
  }
  const current = sayScene({ playbacks: [playback(1, 0)] });
  assert.equal(labelNativeHorizons(current, 0).p2_30.status, 'unexposed');
});
test('cross-process times and edge intervals without anchors cannot establish a first target', () => {
  for (const start of [ { ...time(900000), processId: 'foreign-process' },
    { source: 'edge-mapped' as const, recordRef: 'unanchored', processId: PROCESS, clock: 'edge-clock',
      coreLowerMs: 5000, coreUpperMs: 5000, anchorRefs: [] } ]) {
    const s = sayScene({ playbacks: [{ ...playback(), start }] });
    assert.equal(labelNativeHorizons(s, 0).p2_30.reason, 'UNPROVED_START_CLOCK');
  }
});
test('anchored starts fully inside the window are usable; overlapping first targets are unknown', () => {
  const mapped: LabelTime = { source: 'edge-mapped', recordRef: 'mapped', processId: PROCESS,
    clock: 'edge-clock', coreLowerMs: 4000, coreUpperMs: 6000, anchorRefs: ['probe', 'echo'] };
  const s = sayScene({ playbacks: [{ ...playback(), start: mapped }] });
  assert.equal(labelNativeHorizons(s, 0).p2_30.y, 0);
  const ambiguous = { ...s, commands: [command(), command(2)], playbacks: [...s.playbacks, playback(2, 6000)] };
  assert.equal(labelNativeHorizons(ambiguous, 0).p2_30.reason, 'FIRST_TARGET_ORDER_UNKNOWN');
});
test('a gap before the first observed target prevents claiming it was first', () => {
  const s = sayScene({ coverage: [{ recordRef: 'after-gap', startMs: 3000, endMs: 400000 }] });
  assert.equal(labelNativeHorizons(s, 0).p2_30.reason, 'FIRST_TARGET_COVERAGE_GAP');
});
for (const [by, p2, p3] of [
  ['speech_to_her', 1, null], ['fault', null, 1], ['stopped', null, null], ['voice_off', null, null],
] as const) test('playback outcome ' + by + ' keeps interruption, failure and cancellation distinct', () => {
  const s = sayScene({ receipts: [receipt(1, { complete: false, played_units: 1, interrupted_by: by })] });
  const h = labelNativeHorizons(s, 0);
  assert.equal(h.p2_30.y, p2); assert.equal(h.p3_next.y, p3);
  if (p3 === null) assert.equal(h.p3_next.status, 'unknown');
});
test('only entered send plus proven NOT_SENT is a failed attempt; guard refusal is not one', () => {
  const sent = input({ commands: [command()], attempts: [attempt()], records: [dispatch('NOT_SENT')] });
  assert.equal(labelNativeHorizons(sent, 0).p3_next.y, 1);
  const guard = { ...sent, attempts: [{ ...attempt(), kind: 'guard-rejected' as const }] };
  assert.equal(labelNativeHorizons(guard, 0).p3_next.status, 'unexposed');
  const unproved = { ...sent, attempts: [] };
  assert.equal(labelNativeHorizons(unproved, 0).p3_next.status, 'unknown');
  assert.throws(() => labelNativeHorizons({ ...sent, attempts: [...sent.attempts, { ...attempt(), recordRef: 'guard', kind: 'guard-rejected' }] }, 0), /GUARD_AND_ATTEMPT/);
});
test('synchronous complete terminal survives a subsequent UNKNOWN dispatch result', () => {
  const s = sayScene({ records: [dispatch('UNKNOWN', 10000)] });
  assert.equal(labelNativeHorizons(s, 0).p3_next.y, 0);
  assert.equal(labelNativeHorizons({ ...s, receipts: [] }, 0).p3_next.status, 'unknown');
});
test('WRITE success requires client receipt; UNKNOWN/cancel is masked and tool failure is positive', () => {
  const base = input({ commands: [command(1, 'write')], attempts: [attempt()] });
  const h = (rows: NativeN1SceneInput['receipts']) => labelNativeHorizons({ ...base, receipts: rows }, 0).p3_next;
  assert.equal(h([writeReceipt('sent', 'UNKNOWN', null)]).status, 'unknown');
  assert.equal(h([writeReceipt('unsent', null, 'stopped')]).status, 'unknown');
  assert.equal(h([writeReceipt('unsent', null, 'speech_to_her_while_typing')]).status, 'unknown');
  assert.equal(h([writeReceipt('unsent', null, 'tool_unavailable')]).y, 1);
  assert.equal(h([writeReceipt('handed_over', 'UNKNOWN', null), writeReceipt('sent', 'CLIENT_REPORTED_RECEIVED', null, 102)]).y, 0);
});
test('deduplication preserves events and labels while rebinding is refused', () => {
  const row = heard(1000, 1), s = sayScene({ records: [row] });
  const one = buildNativeN1Scene(s), two = buildNativeN1Scene({ ...s, records: [row, structuredClone(row)],
    attempts: [attempt(), attempt()], receipts: [receipt(), receipt()] });
  assert.deepEqual(one.scene, two.scene); assert.equal(two.audit.duplicatesRemoved, 3);
  assert.throws(() => buildNativeN1Scene({ ...s, records: [row, { ...heard(2000, 1), recordRef: row.recordRef }] }), /REFERENCE_REBOUND/);
  assert.throws(() => buildNativeN1Scene({ ...s, commands: [command(), { ...command(), recordRef: 'another', command: { ...command().command, nonce: 'f'.repeat(32) } }] }), /ACTION_REBOUND/);
  assert.throws(() => buildNativeN1Scene({ ...s, receipts: [receipt(1, { nonce: 'f'.repeat(32) })] }), /RECEIPT_BINDING/);
});
test('same native fact under another row reference is deduplicated, not a second stimulus', () => {
  const row = heard(1000, 1);
  const out = buildNativeN1Scene(input({ records: [row, { ...row, recordRef: 'alias' }] }));
  assert.equal(out.scene.events.length, 1); assert.equal(out.audit.duplicatesRemoved, 1);
});
test('grid restarts at each distinct event; inserted quiet is explicit, not every empty readout', () => {
  const s = input({ records: [heard(0, 1), heard(25000, 2)], endMs: 65000,
    coverage: [{ recordRef: 'coverage', startMs: 0, endMs: 65000 }],
    insertedQuiet: [{ recordRef: 'inserted', startMs: 30000, endMs: 45000 }] });
  const out = buildNativeN1Scene(s);
  assert.deepEqual(out.scene.points.map(p => p.asOfMs), [0,10000,20000,25000,35000,45000,55000,65000]);
  assert.deepEqual(out.scene.points.filter(p => p.phase === 'inserted_quiet').map(p => p.asOfMs), [35000,45000]);
  assert.deepEqual(Object.keys(out.scene.points[0]!.labels.p1).sort(), ['status','targetRef','y']);
});
test('canonical native projection rejects invented features and preserves missing versus observed zero', () => {
  const zero = heard(0, 1, { turnEnd: 0 } as Partial<AffectNativeFact>);
  const missing = heard(1000, 2), out = buildNativeN1Scene(input({ records: [zero, missing] }));
  assert.deepEqual(out.scene.events[0]!.values, { turnEnd: 0 });
  assert.equal(Object.hasOwn(out.scene.events[1]!, 'values'), false);
  assert.throws(() => buildNativeN1Scene(input({ records: [{ ...zero,
    affect: { ...zero.affect, event: { kind: 'addressed', tMs: 0, values: { turnEnd: .9 } } } }] })), /EVENT_PROJECTION/);
  assert.throws(() => buildNativeN1Scene(input({ records: [{ ...zero, processId: 'another' }] })), /PROCESS/);
});
test('equal-time inputs retain source order and produce a single current readout', () => {
  const a = heard(1000, 1), b = heard(1000, 2);
  const out = buildNativeN1Scene(input({ records: [b, a] }));
  assert.deepEqual(out.scene.events.map(e => e.recordRef), ['heard-2','heard-1']);
  assert.equal(out.scene.points.filter(p => p.asOfMs === 1000).length, 1);
  assert.equal(out.scene.points[0]!.labels.p1.y, 0);
});
test('seven horizons reuse the same source and differ only in the declared future window', () => {
  const h = labelNativeHorizons(input({ records: [heard(60000, 1)] }), 0);
  assert.equal(h.p1_10.y, 0); assert.equal(h.p1_30.y, 0); assert.equal(h.p1_120.y, 1);
  assert.deepEqual(Object.keys(h).sort(), ['p1_10','p1_30','p1_120','p2_10','p2_30','p2_120','p3_next'].sort());
});
test('read-only construction does not mutate its source or depend on later caller mutations', () => {
  const s = input({ records: [heard(0, 1)] }), before = structuredClone(s);
  const out = buildNativeN1Scene(s);
  assert.deepEqual(s, before);
  assert.deepEqual(out.scene, buildNativeN1Scene(structuredClone(s)).scene);
  (s.source as { kind: string }).kind = 'native';
  assert.equal(out.audit.source.kind, 'controlled-synthetic');
});
test('actual Python trainer validates the unchanged numeric-v1 scene without fitting', {
  skip: process.env.AFFECT_N1_PYTHON === undefined ? 'explicit existing CPU Python/Torch required' : false,
}, () => {
  const python = process.env.AFFECT_N1_PYTHON!;
  const root = fileURLToPath(new URL('../', import.meta.url));
  const scene = buildNativeN1Scene(sayScene({ records: [heard(0, 1), heard(20000, 2)] })).scene;
  const code = 'import importlib.util,json,pathlib,sys\np=pathlib.Path(sys.argv[1])/\"research/affect-live-n1/train.py\"\ns=importlib.util.spec_from_file_location(\"native_label_shape\",p)\nm=importlib.util.module_from_spec(s)\nsys.modules[s.name]=m\ns.loader.exec_module(m)\nx=json.load(sys.stdin)\nm.validate_scene(x,{\"sceneId\":x[\"sceneId\"],\"familyId\":x[\"familyId\"]})\nprint(\"NUMERIC_V1_ACCEPTED_NO_FIT\")';
  const child = spawnSync(python, ['-B', '-c', code, root], { input: JSON.stringify(scene), encoding: 'utf8',
    timeout: 30000, env: { ...process.env, CUDA_VISIBLE_DEVICES: '', PYTHONDONTWRITEBYTECODE: '1' } });
  assert.equal(child.status, 0, child.stderr); assert.match(child.stdout, /NUMERIC_V1_ACCEPTED_NO_FIT/);
});

test('an explicit unknown first target remains bound despite a later complete target', () => {
  const s = sayScene({ commands: [command(), command(2)], attempts: [attempt(), attempt(2, 10000)],
    playbacks: [playback(), playback(2, 11000)], receipts: [
      receipt(1, { complete: false, played_units: 1, interrupted_by: 'stopped' }),
      receipt(2, { t_start: 11, t_end: 12 }, 12000)] });
  const h = labelNativeHorizons(s, 0);
  assert.equal(h.p2_30.status, 'unknown'); assert.equal(h.p2_30.targetRef, 'playback-start-1');
  assert.equal(h.p3_next.status, 'unknown'); assert.equal(h.p3_next.targetRef, 'send-entry-1');
});
test('a known terminal before asOf rules out a future target even when the original start is unproved', () => {
  const s = sayScene({ attempts: [], playbacks: [] });
  const h = labelNativeHorizons(s, 10000);
  assert.equal(h.p2_30.status, 'unexposed'); assert.equal(h.p3_next.status, 'unexposed');
});
test('a cancellation can be a failed input without being a p3 execution failure', () => {
  const c = command(1, 'write').command, r = writeReceipt('unsent', null, 'stopped');
  const fact: AffectNativeFact = { kind: 'written', tMs: r.receivedMs, timeBasis: 'CORE_RECEIVE_MONOTONIC_MS',
    ref: { body_id: c.body_id, session: c.session, seq: 101 }, body_id: c.body_id, session: c.session,
    actionId: c.action, nonce: c.nonce, requestId: 'request-one', state: 'unsent', delivery: null,
    edgeTime: { t: 9, clock: 'edge-clock' }, observedCoreWallSeconds: 1000 };
  const record = { recordRef: 'cancel-fact', processId: PROCESS, affect: recordNativeAffectFact(fact) };
  assert.equal(record.affect.event?.kind, 'failed');
  const s = input({ commands: [command(1, 'write')], attempts: [attempt()], receipts: [r], records: [record] });
  assert.equal(labelNativeHorizons(s, 0).p3_next.status, 'unknown');
});
test('contradictory terminals and an outcome earlier than a proved start are refused', () => {
  assert.throws(() => buildNativeN1Scene(sayScene({ receipts: [receipt(), {
    ...receipt(1, { complete: false, played_units: 1, interrupted_by: 'fault', seq: 102 }),
    recordRef: 'contradictory' }] })), /TERMINAL_REBOUND/);
  assert.throws(() => labelNativeHorizons(sayScene({ playbacks: [playback(1, 10000)] }), 0), /TERMINAL_BEFORE_START/);
});

test('the existing 256 same-time input limit is enforced before producing numeric-v1', () => {
  const rows = Array.from({ length: 257 }, (_, i) => heard(0, i + 1));
  assert.equal(buildNativeN1Scene(input({ records: rows.slice(0, 256) })).scene.events.length, 256);
  assert.throws(() => buildNativeN1Scene(input({ records: rows })), /SAME_TIME_EVENT_LIMIT/);
});
test('guard rejection cannot coexist with an admitted execution receipt', () => {
  assert.throws(() => buildNativeN1Scene(sayScene({ attempts: [{ ...attempt(), kind: 'guard-rejected' }] })), /GUARD_RECEIPT/);
});

for (const mode of ['SAY', 'WRITE'] as const) test('native not_sent ' + mode + ' preserves the actual dispatch-axis outcome and target', t => {
  const directory = mkdtempSync(join(tmpdir(), 'native-label-not-sent-'));
  writeFileSync(join(directory, 'INDEX.json'), JSON.stringify({ synthetic: true, mode, retain: true }) + '\n');
  t.diagnostic('retained synthetic fixture: ' + directory);
  const clock = createManualLiveChoiceClock(0), facts: AffectNativeFact[] = [];
  const commands: Array<NativeN1SceneInput['commands'][number]> = [];
  const attempts: Array<NativeN1SceneInput['attempts'][number]> = [];
  const owner = createPerceptualCycle({ instanceDirectory: directory, journalId: 'synthetic-not-sent',
    body: { body_id: 'body', label: 'Synthetic body' }, observationVersion: 'V2', clock: clock.sample, monotonic: clock.sample,
    affectEventSink(batch) { facts.push(...batch); },
    send(c) {
      assert(c.kind === 'say' || c.kind === 'write');
      commands.push({ recordRef: 'original-command', command: c });
      attempts.push({ recordRef: 'actual-send-entry', commandRef: 'original-command', kind: 'send-entry',
        at: time(clock.read() * 1000, 'actual-send-clock') });
      return 'not_sent';
    } });
  t.after(() => owner.close());
  const start = readNativePerceptualAffectSession(owner.port); assert(start);
  assert.equal(owner.receive({ iface: EDGE_IFACE, kind: 'link_echo', body_id: 'body', session: 'session', seq: 1,
    nonce: owner.probe().nonce, clocks: { 'edge-clock': 0 } }).outcome, 'ADMITTED');
  clock.advanceTo(5);
  const committed = owner.port.commit({ requestId: 'original-output', snapshot: owner.port.capture(),
    action: { kind: 'output', option: 'SPEAK', utterance: mode === 'SAY'
      ? { mode, say: 'Synthetic output.' } : { mode, write: 'Synthetic output.' } }, validateBeforeSend: () => true });
  assert.equal(committed.commands[0]!.state, 'NOT_SENT');
  assert.deepEqual(facts.map(f => [f.kind, f.ref, f.timeBasis]), [
    [mode === 'SAY' ? 'said' : 'written', null, 'CORE_DISPATCH_MONOTONIC_MS'], ['dispatch', null, 'CORE_DISPATCH_MONOTONIC_MS']]);
  const s = input({ start: { recordRef: 'original-start', processId: PROCESS, affectSession: start }, commands, attempts,
    records: facts.map((fact, i) => ({ recordRef: 'actual-fact-' + i, processId: PROCESS, affect: recordNativeAffectFact(fact) })) });
  writeFileSync(join(directory, 'original-source.json'), JSON.stringify(s, null, 2) + '\n');
  const built = buildNativeN1Scene(s), h = labelNativeHorizons(s, 0);
  assert.deepEqual(built.scene.events.map(event => [event.kind, event.tMs]), [['failed', 5000]]);
  assert.equal(h.p3_next.y, 1); assert.equal(h.p3_next.targetRef, 'actual-send-entry');
  assert.equal(h.p2_30.status, 'unexposed');
  const badClock = structuredClone(s);
  Object.assign(badClock.records[0]!.affect.fact, { timeBasis: 'CORE_RECEIVE_MONOTONIC_MS' });
  assert.throws(() => buildNativeN1Scene(badClock), /FACT_CLOCK/);
  const badReceivedClock = structuredClone(s);
  Object.assign(badReceivedClock.records[0]!.affect.fact, { ref: { body_id: 'body', session: 'session', seq: 2 } });
  assert.throws(() => buildNativeN1Scene(badReceivedClock), /FACT_CLOCK/);
  const badState = structuredClone(s);
  const badFact = badState.records[0]!.affect.fact;
  Object.assign(badFact, badFact.kind === 'said' ? { complete: true } : { state: 'sent' });
  assert.throws(() => buildNativeN1Scene(badState), /LOCAL_NOT_SENT/);
});
