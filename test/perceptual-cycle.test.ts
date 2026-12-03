import assert from 'node:assert/strict';
import { mkdtempSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import test from 'node:test';
import type { TestContext } from 'node:test';
import { decodeEdgeRecord, EDGE_IFACE } from '../src/edge-percept-contract.ts';
import type { EffectorCommand, HeardRecord, ReadCommand, SayCommand, WriteCommand } from '../src/edge-percept-contract.ts';
import { createManualLiveChoiceClock } from '../src/passive-time.ts';
import { createPerceptualCycle } from '../src/perceptual-cycle.ts';
import type { PerceptualCycle, PerceptualCycleOptions } from '../src/perceptual-cycle.ts';
import type { NativePerceptualSnapshot, PerceptualAction } from '../src/perceptual-cycle-port.ts';

const BODY = 'synthetic-body', SESSION = 'synthetic-session', EDGE_CLOCK = 'synthetic-clock';
type View = {
  now: {
    heard?: { heard: string; confidence: number; or_maybe?: { heard: string; confidence: number }[];
      addressed: string; addressed_confidence: number; reported_late?: boolean; turn?: unknown; overlap_guess?: string;
      context_role?: string; prior_processing?: unknown }[];
    hearing?: { heard_so_far: string; turn?: unknown };
    unread?: { item: string; progress: string }[];
    read?: { read: string | null; complete: boolean; context_role?: string; prior_processing?: unknown }[];
    your_output?: Record<string, unknown>[];
    ongoing?: Record<string, unknown>[];
    noticed?: Record<string, unknown>[];
  };
  earlier: Record<string, unknown>[];
};
const parsed = (snapshot: NativePerceptualSnapshot): View => JSON.parse(snapshot.text) as View;
const view = (owner: PerceptualCycle) => parsed(owner.port.capture());
function heard(seq: number, patch: Partial<HeardRecord> = {}): HeardRecord {
  return { iface: EDGE_IFACE, kind: 'observed', sense: 'mic', body_id: BODY, session: SESSION, seq,
    artifact: { asr: 'synthetic-artifact-hash' }, label_ns: 'synthetic-label-space', calib: { asr: 'synthetic-calibration' },
    t_start: 99, t_end: 100, clock: EDGE_CLOCK, clock_unc: 0, valid_until: null, stage: 'final', segment: seq,
    content: '听到的字', confidence: 0.7, alternatives: [{ content: '另一种可能', confidence: 0.2 }],
    lang: 'zh', affect_other: null, events: [], track_id: 'opaque-track', speaker_hyp: { label: 'untrusted-name', confidence: 0.6 },
    addressed: { value: 'to_her', confidence: 0.8 }, retain: 'text', self_output: false,
    raw_ref: { cache: 'synthetic-raw-cache', offset: 0, until: 120 }, ...patch };
}
function arrival(seq: number, item = 'opaque-message') {
  return { iface: EDGE_IFACE, kind: 'text_arrival', body_id: BODY, session: SESSION, seq,
    device: 'chat', item, sender_label: 'Reader', t_arrival: 100, clock: EDGE_CLOCK, size: 'short' } as const;
}
function played(command: SayCommand, seq: number, patch: Record<string, unknown> = {}) {
  return { iface: EDGE_IFACE, kind: 'playback', body_id: BODY, session: command.session, seq,
    action: command.action, nonce: command.nonce, played_units: [...command.text].length, total_units: [...command.text].length,
    complete: true, interrupted_by: null, t_start: 100, t_end: 101, clock: EDGE_CLOCK, ...patch };
}
function written(command: WriteCommand, seq: number, patch: Record<string, unknown> = {}) {
  return { iface: EDGE_IFACE, kind: 'write_receipt', body_id: BODY, session: command.session, seq,
    action: command.action, nonce: command.nonce, state: 'sent', delivery: 'UNKNOWN', why: null,
    typing_s: 1, t: 101, clock: EDGE_CLOCK, ...patch };
}
function read(command: ReadCommand, seq: number, patch: Record<string, unknown> = {}) {
  return { iface: EDGE_IFACE, kind: 'read_result', body_id: BODY, session: command.session, seq, action: command.action,
    nonce: command.nonce, device: command.device, item: command.item, sender_label: 'Reader',
    text: 'ABC', from: command.from, upto: command.from + 3, total: command.from + 3, complete: true, read_s: 1,
    interrupted_by: null, t_start: 100, t_end: 101, clock: EDGE_CLOCK, ...patch };
}
function fixture(t: TestContext, handler?: (command: EffectorCommand) => unknown, observer?: () => void) {
  // The runner can bind TEMP/TMP/TMPDIR to its own source-external evidence directory. No fixed machine path.
  const directory = mkdtempSync(join(tmpdir(), 'perceptual-cycle-'));
  const wall = createManualLiveChoiceClock(1000, observer), mono = createManualLiveChoiceClock(1000, observer);
  const sent: EffectorCommand[] = [];
  const options: PerceptualCycleOptions = { instanceDirectory: directory, journalId: 'synthetic-journal',
    body: { body_id: BODY, label: 'synthetic body' }, clock: wall.sample, monotonic: mono.sample,
    send: command => { sent.push(command); return handler === undefined ? 'handed_over' : handler(command) as 'handed_over' | 'not_sent'; } };
  const owner = createPerceptualCycle(options);
  t.after(() => owner.close()); // preserve synthetic directories as runner evidence, including failures
  let sequence = 0;
  const next = () => ++sequence;
  function connect(session = SESSION, edge = 100) {
    const probe = owner.probe();
    const record = { iface: EDGE_IFACE, kind: 'link_echo', body_id: BODY, session, seq: next(),
      nonce: probe.nonce, clocks: { [EDGE_CLOCK]: edge } };
    assert.equal(owner.receive(record).outcome, 'ADMITTED');
    return record;
  }
  return { owner, options, directory, sent, wall, mono, next, connect,
    advance: (to: number) => { wall.advanceTo(to); mono.advanceTo(to); } };
}
const speak: PerceptualAction = { kind: 'output', option: 'SPEAK', utterance: { mode: 'SAY', say: '你好' } };
const both: PerceptualAction = { kind: 'output', option: 'ASK',
  utterance: { mode: 'BOTH', say: '你好', write: 'Only written detail', lang: 'zh-CN',
    prosody: { rate: -0.3, pitch: 0.2, energy: 1 }, priority: 'urgent' } };
function commit(owner: PerceptualCycle, requestId: string, action: PerceptualAction | null,
  validateBeforeSend: () => boolean = () => true, snapshot = owner.port.capture()) {
  return owner.port.commit({ requestId, snapshot, action, validateBeforeSend });
}

test('final hearing keeps uncertainty and legal content while renderer omits transport metadata', t => {
  const f = fixture(t); f.connect();
  const words = '会议日期 2026-11-09，编号 123e4567-e89b-12d3-a456-426614174000。';
  assert.equal(f.owner.receive(heard(f.next(), { content: words,
    turn: { endProbability: 0.72, backchannel: true, event: 'continuing' } })).salient, 'heard');
  const snapshot = f.owner.port.capture(), item = parsed(snapshot).now.heard![0]!;
  assert.equal(item.heard, words);
  assert.equal(item.confidence, 0.7);
  assert.deepEqual(item.or_maybe, [{ heard: '另一种可能', confidence: 0.2 }]);
  assert.equal(item.addressed, 'to_you'); assert.equal(item.addressed_confidence, 0.8);
  assert.deepEqual(item.turn, { endProbability: 0.72, backchannel: true, event: 'continuing' });
  for (const hidden of [BODY, SESSION, EDGE_CLOCK, 'synthetic-artifact-hash', 'synthetic-raw-cache', 'opaque-track', 'untrusted-name',
    'COGNITIVE_DECISION_V5', 'raw_ref', 'label_ns', 'artifact', 'DEV_BYPASS']) assert.equal(snapshot.text.includes(hidden), false);
});

test('double-talk labels reach current and earlier hearing as an overlap guess', t => {
  const f = fixture(t); f.connect();
  assert.equal(f.owner.receive(heard(f.next(), { content: 'Synthetic overlapping words',
    events: ['double_talk', 'synthetic-debug-label'] })).salient, 'heard');
  const snapshot = f.owner.port.capture(), item = parsed(snapshot).now.heard![0]!;
  assert.equal(item.heard, 'Synthetic overlapping words');
  assert.equal(item.overlap_guess, 'voices overlapping');
  for (const hidden of ['double_talk', 'synthetic-debug-label', 'untrusted-name'])
    assert.equal(snapshot.text.includes(hidden), false);
  commit(f.owner, 'overlap-observed', null, () => true, snapshot);
  const later = view(f.owner);
  assert.equal(later.now.heard, undefined);
  assert.equal(later.earlier[0]!.overlap_guess, 'voices overlapping');
  assert.equal(f.sent.length, 0); // Perception alone does not create an action.
});

test('processing view ties earlier input to its own choice and actual output reports, not a later choice', t => {
  const f = fixture(t); f.connect();
  f.owner.receive(heard(f.next(), { content: 'Synthetic question A' }));
  const first = f.owner.port.capture();
  assert.equal(parsed(first).now.heard![0]!.context_role, 'new_observation');
  assert.equal(parsed(first).now.heard![0]!.prior_processing, undefined);
  commit(f.owner, 'processing-A', both, () => true, first);
  const say = f.sent[0] as SayCommand, write = f.sent[1] as WriteCommand;
  assert.deepEqual(view(f.owner).earlier[0]!.prior_processing, {
    state: 'included_in_prior_choice', actions: [
      { kind: 'SAY', result: 'awaiting_report' }, { kind: 'WRITE', result: 'awaiting_report' },
    ],
  });
  f.owner.receive(heard(f.next(), { content: 'Synthetic question B' }));
  commit(f.owner, 'processing-B', null);
  f.advance(1001);
  f.owner.receive(played(say, f.next(), { played_units: 1, complete: false, interrupted_by: 'speech_to_her' }));
  f.owner.receive(written(write, f.next(), { state: 'handed_over' }));
  const beforeDelivery = f.owner.port.capture();
  assert.deepEqual(parsed(beforeDelivery).earlier[0]!.prior_processing, {
    state: 'included_in_prior_choice', actions: [
      { kind: 'SAY', result: 'partly_spoken' },
      { kind: 'WRITE', result: 'handed_to_chat_tool', delivery: 'not_confirmed_yet' },
    ],
  });
  f.owner.receive(written(write, f.next(), { delivery: 'CLIENT_REPORTED_RECEIVED' }));
  f.owner.receive(heard(f.next(), { content: 'Synthetic question C', t_start: 100, t_end: 101 }));
  const current = f.owner.port.capture(), result = parsed(current);
  assert.notEqual(current.digest, beforeDelivery.digest);
  assert.equal(result.earlier[0]!.context_role, 'earlier_context');
  assert.deepEqual(result.earlier[0]!.prior_processing, {
    state: 'included_in_prior_choice', actions: [
      { kind: 'SAY', result: 'partly_spoken' }, { kind: 'WRITE', result: 'sent', delivery: 'received' },
    ],
  });
  assert.deepEqual(result.earlier[1]!.prior_processing, { state: 'included_in_prior_choice', actions: [] });
  assert.equal(result.now.heard![0]!.context_role, 'new_observation');
  assert.equal(result.now.heard![0]!.prior_processing, undefined);
  for (const hidden of ['answered', 'processing-A', say.action, say.nonce, write.action])
    assert.equal(current.text.includes(hidden), false);
  assert.equal(f.sent.length, 2);
});

test('processing view marks only committed input and never consumes a later observation or duplicates a choice', t => {
  const f = fixture(t); f.connect();
  f.owner.receive(heard(f.next(), { content: 'Synthetic older input' }));
  const older = f.owner.port.capture();
  // An abandoned/failed inference has no commit. Re-capture must still show a new observation.
  assert.equal(view(f.owner).now.heard![0]!.context_role, 'new_observation');
  f.owner.receive(heard(f.next(), { content: 'Synthetic later input' }));
  commit(f.owner, 'processing-null', null, () => true, older);
  const after = view(f.owner);
  assert.deepEqual(after.earlier[0]!.prior_processing, { state: 'included_in_prior_choice', actions: [] });
  assert.equal(after.now.heard![0]!.heard, 'Synthetic later input');
  assert.equal(after.now.heard![0]!.context_role, 'new_observation');
  assert.equal(after.now.heard![0]!.prior_processing, undefined);
  commit(f.owner, 'processing-null', speak);
  assert.deepEqual(view(f.owner), after);
  assert.equal(f.sent.length, 0);
});

test('processing view distinguishes a READ attempt and partial received text from an answer', t => {
  const f = fixture(t); f.connect();
  f.owner.receive(heard(f.next(), { content: 'Synthetic request to read' }));
  f.owner.receive(arrival(f.next()));
  commit(f.owner, 'processing-read', { kind: 'read', item: '1' });
  assert.equal(view(f.owner).now.read, undefined);
  assert.deepEqual(view(f.owner).earlier[0]!.prior_processing, {
    state: 'included_in_prior_choice', actions: [{ kind: 'READ', result: 'awaiting_report' }],
  });
  f.advance(1001);
  f.owner.receive(read(f.sent[0] as ReadCommand, f.next(), { text: 'A', upto: 1, total: 3,
    complete: false, interrupted_by: 'speech_to_her' }));
  const partial = view(f.owner);
  assert.equal(partial.now.read![0]!.context_role, 'new_observation');
  assert.equal(partial.now.read![0]!.complete, false);
  assert.deepEqual(partial.earlier[0]!.prior_processing, {
    state: 'included_in_prior_choice', actions: [{ kind: 'READ', result: 'read_partly' }],
  });
  commit(f.owner, 'processing-read-body', null);
  const body = view(f.owner).earlier.find(item => item.read === 'A')!;
  assert.equal(body.context_role, 'earlier_context');
  assert.deepEqual(body.prior_processing, { state: 'included_in_prior_choice', actions: [] });
  assert.equal(f.sent.length, 1);
});

test('double-talk projection neither guesses unmarked overlap nor restores self-echo words', t => {
  const f = fixture(t); f.connect();
  f.owner.receive(heard(f.next(), { content: 'Synthetic ordinary words', events: ['Double_Talk', 'laughter'] }));
  f.owner.receive(heard(f.next(), { content: 'Synthetic own echo', events: ['double_talk'], self_output: true }));
  const snapshot = f.owner.port.capture(), observed = parsed(snapshot).now.heard!;
  assert.equal(observed.length, 1);
  assert.equal(observed[0]!.heard, 'Synthetic ordinary words');
  assert.equal(Object.hasOwn(observed[0]!, 'overlap_guess'), false);
  assert.equal(snapshot.text.includes('Synthetic own echo'), false);
  assert.equal(snapshot.text.includes('overlap_guess'), false);
});

test('turn observation is optional, closed own data and bounded probability; no guessed defaults', t => {
  const f = fixture(t); f.connect();
  const plain = decodeEdgeRecord(heard(f.next()));
  assert.equal(Object.hasOwn(plain, 'turn'), false);
  let calls = 0;
  const getter = { get endProbability() { calls++; return 0.8; }, backchannel: false, event: 'ended' };
  for (const turn of [null, undefined, {}, { endProbability: 1.01, backchannel: false, event: 'ended' },
    { endProbability: NaN, backchannel: false, event: 'ended' }, { endProbability: 0.5, backchannel: 1, event: 'ended' },
    { endProbability: 0.5, backchannel: false, event: 'ended', extra: true }, getter]) {
    assert.throws(() => decodeEdgeRecord({ ...heard(f.next()), turn }));
  }
  assert.equal(calls, 0);
  assert.equal(f.owner.receive(heard(f.next(), { stage: 'partial', segment: 50,
    turn: { endProbability: 0.1, backchannel: false, event: 'started' } })).outcome, 'ADMITTED');
  assert.deepEqual(view(f.owner).now.hearing!.turn, { endProbability: 0.1, backchannel: false, event: 'started' });
});

test('third-party and self-echo words never become heard content; unread arrivals contain cues only', t => {
  const f = fixture(t); f.connect();
  f.owner.receive(heard(f.next(), { content: 'private-third-party', addressed: { value: 'other', confidence: 1 } }));
  f.owner.receive(heard(f.next(), { content: 'own-echo-secret', self_output: true, stage: 'partial', segment: 70 }));
  assert.equal(f.owner.receive({ ...arrival(f.next()), text: 'unread-body-secret' }).outcome, 'REFUSED');
  f.owner.receive(arrival(f.next()));
  const snapshot = f.owner.port.capture();
  for (const text of ['private-third-party', 'own-echo-secret', 'unread-body-secret', 'opaque-message']) assert.equal(snapshot.text.includes(text), false);
  assert.deepEqual(snapshot.readableItems, ['1']);
  assert.equal(parsed(snapshot).now.unread![0]!.progress, 'unread');
  assert.equal(parsed(snapshot).now.hearing, undefined);
});

test('BOTH keeps independent command texts/nonces and normalized voice intent; only receipts say what happened', t => {
  const f = fixture(t); f.connect(); let guards = 0;
  const result = commit(f.owner, 'both-once', both, () => { guards++; return true; });
  assert.equal(guards, 2); assert.equal(f.sent.length, 2);
  const say = f.sent.find((c): c is SayCommand => c.kind === 'say')!, write = f.sent.find((c): c is WriteCommand => c.kind === 'write')!;
  assert.notEqual(say.action, write.action); assert.notEqual(say.nonce, write.nonce);
  assert.equal(say.text, '你好'); assert.equal(write.text, 'Only written detail');
  assert.deepEqual(say.prosody, { rate: -0.3, pitch: 0.2, energy: 1 }); assert.equal(say.priority, 'urgent');
  assert.equal(Object.hasOwn(write, 'prosody'), false); assert.equal(Object.hasOwn(write, 'lang'), false);
  assert.deepEqual(result.commands.map(c => c.state), ['HANDED_OVER', 'HANDED_OVER']);
  assert.equal(view(f.owner).now.your_output, undefined);
  f.advance(1001);
  f.owner.receive(played(say, f.next(), { played_units: 1, complete: false, interrupted_by: 'speech_to_her' }));
  f.owner.receive(written(write, f.next(), { state: 'handed_over' }));
  f.owner.receive(written(write, f.next()));
  f.owner.receive(written(write, f.next(), { delivery: 'CLIENT_REPORTED_RECEIVED' }));
  const output = view(f.owner).now.your_output!;
  assert.equal(output[0]!.you_said, '你'); assert.equal(output[0]!.unsaid, '好');
  assert.equal(output[1]!.you_wrote, 'Only written detail'); assert.equal(output[1]!.delivery, 'received');
});

test('WRITE uses the original escaped-NUL writing contract and never emits speech', t => {
  const f = fixture(t); f.connect();
  const result = commit(f.owner, 'write-only', { kind: 'output', option: 'SPEAK', utterance: { mode: 'WRITE', write: 'A\0B' } });
  assert.equal(f.sent.length, 1); assert.equal(f.sent[0]!.kind, 'write');
  assert.equal(result.commands[0]!.kind, 'WRITE');
  assert.equal(Object.hasOwn(f.sent[0]!, 'priority'), false);
  assert.equal(Object.hasOwn(f.sent[0]!, 'prosody'), false);
});

test('quiet commit persists only displayed cuts; a duplicate request neither calls a guard nor sends', t => {
  const f = fixture(t); f.connect(); f.owner.receive(heard(f.next()));
  const first = commit(f.owner, 'quiet-once', null, () => { throw new Error('quiet has no send'); });
  assert.deepEqual(first.commands, []);
  assert.equal(view(f.owner).now.heard, undefined);
  assert.equal(view(f.owner).earlier[0]!.heard, '听到的字');
  const repeated = commit(f.owner, 'quiet-once', speak, () => { throw new Error('duplicate has no send'); });
  assert.deepEqual(repeated, first); assert.equal(f.sent.length, 0);
});

test('new input leaves a fixed snapshot valid and its commit does not consume later input', t => {
  const f = fixture(t); f.connect(); f.owner.receive(heard(f.next(), { content: 'first' }));
  const earlier = f.owner.port.capture();
  f.owner.receive(heard(f.next(), { content: 'second' }));
  const later = f.owner.port.capture();
  assert.equal(earlier.current(), true); assert.equal(earlier.timeCurrent(), true);
  assert.notEqual(earlier.digest, later.digest);
  commit(f.owner, 'show-earlier', null, () => true, earlier);
  assert.deepEqual(view(f.owner).now.heard!.map(item => item.heard), ['second']);
  assert.throws(() => commit(f.owner, 'forged', speak, () => true, { ...later }), /PERCEPTUAL_SNAPSHOT_STALE/);
});

test('every independent send rechecks the original guard; truthy is not literal true', t => {
  const f = fixture(t); f.connect(); let calls = 0;
  const result = commit(f.owner, 'guard-each', both, () => ++calls === 1);
  assert.equal(calls, 2); assert.equal(f.sent.length, 1);
  assert.deepEqual(result.commands.map(c => c.state), ['HANDED_OVER', 'NOT_SENT']);
  const no = commit(f.owner, 'guard-truthy', speak, () => 'true' as unknown as boolean);
  assert.equal(no.commands[0]!.state, 'NOT_SENT'); assert.equal(f.sent.length, 1);
  const duplicate = commit(f.owner, 'guard-each', both, () => { throw new Error('no repeated guard'); });
  assert.deepEqual(duplicate, result); assert.equal(f.sent.length, 1);
});

test('a send throw or non-typed return stays UNKNOWN without retry and accepts the original late nonce', t => {
  let calls = 0;
  const f = fixture(t, () => { if (++calls === 1) throw new Error('lost acknowledgement'); return { ok: true }; }); f.connect();
  const first = commit(f.owner, 'uncertain-send', both);
  assert.deepEqual(first.commands.map(c => c.state), ['UNKNOWN', 'UNKNOWN']); assert.equal(f.sent.length, 2);
  assert.deepEqual(commit(f.owner, 'uncertain-send', both), first); assert.equal(f.sent.length, 2);
  const say = f.sent[0] as SayCommand;
  f.advance(1001);
  assert.equal(f.owner.receive(played(say, f.next(), { nonce: 'f'.repeat(32) })).outcome, 'REFUSED');
  assert.equal(f.owner.receive(played(say, f.next())).outcome, 'ADMITTED');
  assert.equal(view(f.owner).now.your_output![0]!.you_said, '你好');
});

test('READ handles a receipt delivered synchronously before send returns, with no take-before-read', async t => {
  let owner: PerceptualCycle, next: () => number;
  const f = fixture(t, command => {
    assert.equal(command.kind, 'read');
    f.advance(1001); assert.equal(owner.receive(read(command as ReadCommand, next())).outcome, 'ADMITTED');
    return 'handed_over';
  });
  owner = f.owner; next = f.next; f.connect(); owner.receive(arrival(f.next()));
  const before = owner.port.capture(); assert.equal(before.text.includes('ABC'), false);
  const result = commit(owner, 'read-first-receipt', { kind: 'read', item: before.readableItems[0]! }, () => true, before);
  assert.equal(await owner.port.waitRead(result.readActionId!, new AbortController().signal), 'COMPLETED');
  assert.equal(view(owner).now.read![0]!.read, 'ABC'); assert.deepEqual(owner.port.capture().readableItems, []);
  assert.equal(f.sent.length, 1);
});

test('READ waits on its original receipt, preserves partial progress and aborts waiting without resending', async t => {
  const f = fixture(t); f.connect(); f.owner.receive(arrival(f.next()));
  const result = commit(f.owner, 'read-interrupted', { kind: 'read', item: '1' });
  const pending = f.owner.port.waitRead(result.readActionId!, new AbortController().signal);
  f.advance(1001);
  f.owner.receive(read(f.sent[0] as ReadCommand, f.next(), { text: 'A', upto: 1, total: 3, complete: false, interrupted_by: 'speech_to_her' }));
  assert.equal(await pending, 'INTERRUPTED');
  const next = commit(f.owner, 'read-remainder', { kind: 'read', item: '1' });
  assert.equal((f.sent[1] as ReadCommand).from, 1);
  const abort = new AbortController(), waiting = f.owner.port.waitRead(next.readActionId!, abort.signal);
  abort.abort();
  assert.equal(await waiting, 'UNKNOWN'); assert.equal(f.sent.length, 2);
  f.owner.receive(read(f.sent[1] as ReadCommand, f.next(), { text: 'BC', upto: 3, total: 3 }));
  assert.equal(await f.owner.port.waitRead(next.readActionId!, new AbortController().signal), 'COMPLETED');
  assert.equal(f.sent.length, 2);
});

test('READ typed not_sent and unusable nonce-bound receipts return UNKNOWN without another send', async t => {
  const a = fixture(t, () => 'not_sent'); a.connect(); a.owner.receive(arrival(a.next()));
  const no = commit(a.owner, 'read-not-sent', { kind: 'read', item: '1' });
  assert.equal(no.commands[0]!.state, 'NOT_SENT');
  assert.equal(await a.owner.port.waitRead(no.readActionId!, new AbortController().signal), 'UNKNOWN');
  const b = fixture(t); b.connect(); b.owner.receive(arrival(b.next()));
  const maybe = commit(b.owner, 'read-malformed', { kind: 'read', item: '1' });
  const pending = b.owner.port.waitRead(maybe.readActionId!, new AbortController().signal);
  assert.equal(b.owner.receive(read(b.sent[0] as ReadCommand, b.next(), { item: 'wrong-item' })).outcome, 'REFUSED');
  assert.equal(await pending, 'UNKNOWN'); assert.equal(b.sent.length, 1);
});

test('restart preserves displayed cuts and sequence tombstones but restores no session, partial or dispatch', t => {
  const f = fixture(t); const echo = f.connect(), final = heard(f.next());
  f.owner.receive(final);
  f.owner.receive(heard(f.next(), { stage: 'partial', segment: 90, content: 'volatile-partial' }));
  commit(f.owner, 'persisted-output', speak);
  const say = f.sent[0] as SayCommand;
  f.owner.close();
  const reopened = createPerceptualCycle(f.options); t.after(() => reopened.close());
  const snapshot = reopened.port.capture();
  assert.equal(snapshot.outputAvailable, false); assert.equal(parsed(snapshot).now.hearing, undefined);
  assert.equal(parsed(snapshot).now.heard, undefined);
  assert.deepEqual(parsed(snapshot).earlier[0]!.prior_processing, {
    state: 'included_in_prior_choice', actions: [{ kind: 'SAY', result: 'unknown' }],
  });
  assert.equal(reopened.receive(final).outcome, 'DUPLICATE');
  assert.equal(reopened.receive({ ...final, content: 'changed' }).code, 'SEQ_CONFLICT');
  assert.equal(reopened.receive(echo).outcome, 'DUPLICATE');
  assert.equal(reopened.port.capture().outputAvailable, false);
  const duplicate = commit(reopened, 'persisted-output', speak);
  assert.equal(duplicate.commands[0]!.state, 'UNKNOWN'); assert.equal(f.sent.length, 1);
  assert.equal(reopened.receive(played(say, f.next())).outcome, 'ADMITTED');
  assert.equal(view(reopened).now.your_output![0]!.you_said, '你好');
  assert.deepEqual(view(reopened).earlier[0]!.prior_processing, {
    state: 'included_in_prior_choice', actions: [{ kind: 'SAY', result: 'spoken_in_full' }],
  });
});

test('session rotation invalidates snapshots and waiting reads, while old reports can still reconcile', async t => {
  const f = fixture(t); f.connect(); f.owner.receive(arrival(f.next()));
  const captured = f.owner.port.capture(), result = commit(f.owner, 'old-read', { kind: 'read', item: '1' }, () => true, captured);
  const waiting = f.owner.port.waitRead(result.readActionId!, new AbortController().signal);
  f.connect('new-session');
  assert.equal(captured.current(), false); assert.equal(captured.timeCurrent(), false);
  assert.equal(await waiting, 'UNKNOWN');
  assert.throws(() => commit(f.owner, 'stale-session', speak, () => true, captured), /PERCEPTUAL_SNAPSHOT_STALE/);
  assert.equal(f.owner.receive(heard(f.next(), { content: 'old-session-backfill' })).salient, null);
  assert.equal(f.owner.receive(read(f.sent[0] as ReadCommand, f.next())).outcome, 'ADMITTED');
  assert.equal(view(f.owner).now.read![0]!.read, 'ABC');
});

test('partial display expires without revoking the fixed decision and timeCurrent stays passive', t => {
  let samples = 0;
  const f = fixture(t, undefined, () => samples++); f.connect();
  f.owner.receive(heard(f.next(), { stage: 'partial', segment: 80 }));
  const first = f.owner.port.capture(), before = samples;
  assert.equal(first.timeCurrent(), true); assert.equal(samples, before);
  f.advance(1004);
  const second = f.owner.port.capture();
  assert.equal(first.current(), true); assert.equal(second.current(), true);
  f.advance(1008.001);
  const count = samples;
  assert.equal(first.timeCurrent(), true); assert.equal(second.timeCurrent(), true); assert.equal(samples, count);
  assert.equal(view(f.owner).now.hearing, undefined);
});

for (const stage of ['final', 'partial'] as const) {
  test('stepped clock rejects a crossing uncertainty interval for ' + stage + ' and accepts a fully new interval', t => {
    const f = fixture(t); f.connect(SESSION, 100); // zero RTT: Core 1000, edge 100
    const beforeStep = f.owner.port.capture();
    f.advance(1010); f.connect(SESSION, 10); // since = 110.01, new offset = 1000
    assert.equal(beforeStep.timeCurrent(), false);
    f.advance(1110);
    const crossed = f.owner.receive(heard(f.next(), { stage, segment: 60, t_start: 110, t_end: 111, clock_unc: 2 }));
    if (stage === 'final') {
      assert.equal(crossed.outcome, 'ADMITTED'); assert.equal(crossed.salient, null);
      assert.equal(view(f.owner).now.heard![0]!.reported_late, true);
      assert.equal(view(f.owner).now.heard![0]!.context_role, 'new_observation');
      assert.equal(view(f.owner).now.heard![0]!.prior_processing, undefined);
    } else {
      assert.equal(crossed.code, 'PARTIAL_NOT_CURRENT'); assert.equal(view(f.owner).now.hearing, undefined);
    }
    f.advance(1113);
    const clear = f.owner.receive(heard(f.next(), { stage, segment: 61, t_start: 112, t_end: 113, clock_unc: 2 }));
    assert.equal(clear.outcome, 'ADMITTED');
    if (stage === 'final') assert.equal(clear.salient, 'heard');
    else assert.equal(view(f.owner).now.hearing!.heard_so_far, '听到的字');
  });
}

test('close revokes snapshots and a guard that closes the owner cannot send', t => {
  const f = fixture(t); f.connect(); const snapshot = f.owner.port.capture();
  assert.throws(() => commit(f.owner, 'close-in-guard', speak, () => { f.owner.close(); return true; }, snapshot));
  assert.equal(f.sent.length, 0); assert.equal(snapshot.current(), false); assert.equal(snapshot.timeCurrent(), false);
});

test('clock sampling failure permanently revokes snapshots; unsupported custom passive clocks are refused', t => {
  let broken = false;
  const f = fixture(t, undefined, () => { if (broken) throw new Error('clock failure'); }); f.connect();
  const snapshot = f.owner.port.capture(); broken = true;
  assert.equal(snapshot.current(), false); assert.equal(snapshot.timeCurrent(), false);
  assert.equal(f.owner.receive(heard(f.next())).outcome, 'REFUSED');
  assert.throws(() => createPerceptualCycle({ ...f.options, clock: () => 1000 }), /PASSIVE_CLOCK_REQUIRED/);
});
