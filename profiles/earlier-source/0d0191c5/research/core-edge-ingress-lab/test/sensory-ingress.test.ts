import assert from 'node:assert/strict';
import { mkdtempSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { test } from 'node:test';
import { createDevTruthLedger } from '../src/dev-truth-ledger.ts';
import type { ReadCommand } from '../src/edge-percept-contract.ts';
import type { ReadingRow } from '../src/effector-ledger.ts';
import { createJsonlStore, createMemoryStore } from '../src/jsonl-store.ts';
import type { RecordStore } from '../src/jsonl-store.ts';
import { perceptCandidate, perceptEvidence } from '../src/percept-history.ts';
import type { HeardEntry } from '../src/percept-history.ts';
import { arrival, BODY, eventOnly, fakeClock, heard, makeCore, memoryStores, playback, readItem, readResult, say, SESSION, userJson } from './fixtures.ts';
import type { Stores } from './fixtures.ts';

const fileStores = (dir: string): Stores => ({ history: createJsonlStore(join(dir, 'h.jsonl')), events: createJsonlStore(join(dir, 'e.jsonl')),
  said: createJsonlStore(join(dir, 's.jsonl')), written: createJsonlStore(join(dir, 'w.jsonl')),
  reading: createJsonlStore(join(dir, 'r.jsonl')), cycles: createJsonlStore(join(dir, 'c.jsonl')), faults: createJsonlStore(join(dir, 'f.jsonl')) });
const stored = (core: ReturnType<typeof makeCore>) => JSON.stringify([core.stores.history.all(), core.stores.events.all(),
  core.stores.faults.all(), core.stores.said.all(), core.stores.written.all(), core.stores.reading.all()]);

test('S2-1/S2-4: speech to her enters history as a percept: top, confidence, alternatives, device, modality, voice guess', () => {
  const core = makeCore();
  assert.deepEqual(core.ingress.receive(heard()), { outcome: 'ADMITTED', code: null, salient: 'heard' });
  const entry = core.history.entries()[0] as HeardEntry;
  assert.equal(entry.top, '今天下午三点开会。');
  assert.equal(entry.confidence, 0.82);
  assert.deepEqual(entry.alternatives, [{ content: '今天下午四点开会。', confidence: 0.15 }]);
  assert.equal(entry.modality, 'voice');
  assert.deepEqual(entry.device, { body_id: BODY.body_id, sense: 'mic' });
  assert.deepEqual(entry.speaker, { voice: 'voice A', confidence: 0.91 });
  assert.equal(entry.track_id, 'v1');
  assert.deepEqual(entry.addressed, { value: 'to_her', confidence: 0.88 });
  assert.deepEqual(entry.events, ['Speech']);
});

test('S2-1 / v0.3: the edge speaker label is never stored; Core maps the session track to its own voice label', () => {
  const core = makeCore();
  core.ingress.receive(heard({ speaker_hyp: { label: '妈妈', confidence: 0.8 }, track_id: 't7' }));
  core.ingress.receive(heard({ speaker_hyp: { label: '妈妈', confidence: 0.8 }, track_id: 't8' }));
  assert.ok(!stored(core).includes('妈妈'));
  assert.deepEqual(core.history.entries().map(e => (e as HeardEntry).speaker?.voice), ['voice A', 'voice B']);
});

test('S2-1: speech not meant for her becomes "someone was talking" in the event log only, with no words', () => {
  const core = makeCore();
  const result = core.ingress.receive(eventOnly({ t_start: 5, t_end: 7.2 }));
  assert.deepEqual([result.outcome, result.salient], ['ADMITTED', null]);
  assert.equal(core.history.entries().length, 0, 'not in the dialogue history');
  assert.deepEqual(Object.keys(core.history.events()[0]!).sort(), ['addressed', 'clock', 'event', 'observed', 'received', 'ref', 'segment', 't_end', 't_start']);
});

test('S2-1: a faulty edge record with third-party words is refused, yet she still notices someone talking', () => {
  // Before Core has admitted anything from a session (no echo, no record), a refused record's session name is
  // unverified free text: no event is kept.
  const fresh = makeCore({ link: false });
  assert.equal(fresh.ingress.receive(heard({ addressed: { value: 'other', confidence: 0.9 }, content: '隔壁说明天去机场' })).code, 'THIRD_PARTY_TEXT');
  assert.equal(fresh.history.events().length, 0);
  const core = makeCore();
  core.ingress.receive(eventOnly());   // the session is known (the fixture's link echo already established it)
  const r1 = core.ingress.receive(heard({ addressed: { value: 'other', confidence: 0.9 }, content: '隔壁说明天去机场' }));
  const r2 = core.ingress.receive(eventOnly({ content: '他们在说搬家' }));
  assert.deepEqual([r1.code, r2.code], ['THIRD_PARTY_TEXT', 'EVENT_ONLY_CARRIES_TEXT']);
  core.ingress.receive(eventOnly({ seq: 1_000_001, content: '重发的同一条' }));
  core.ingress.receive(eventOnly({ seq: 1_000_001, content: '重发的同一条' }));
  assert.deepEqual(core.history.events().map(e => e.event), ['someone_spoke', 'someone_spoke', 'someone_spoke', 'someone_spoke'], 'a retransmission adds no second event');
  assert.equal(core.history.entries().length, 0);
  assert.ok(!stored(core).includes('机场') && !stored(core).includes('搬家'));
});

test('S2-1: unknown or low-confidence addressees keep no words but still leave the event; the policy can keep unknown', () => {
  const core = makeCore();
  const unknown = core.ingress.receive(heard({ addressed: { value: 'unknown', confidence: 0.5 }, content: '也许是对她说的' }));
  const faint = core.ingress.receive(heard({ addressed: { value: 'to_her', confidence: 0.02 }, content: '几乎不像对她说的' }));
  assert.deepEqual([unknown.code, faint.code], ['TEXT_DROPPED', 'TEXT_DROPPED']);
  assert.equal(core.history.entries().length, 0);
  assert.equal(core.history.events().length, 2);
  assert.ok(!stored(core).includes('也许') && !stored(core).includes('几乎'));
  const keep = makeCore({ policy: { unknownAddressee: 'keep_text' } });
  assert.equal(keep.ingress.receive(heard({ addressed: { value: 'unknown', confidence: 0.5 } })).code, null);
  assert.equal((keep.history.entries()[0] as HeardEntry).addressed.value, 'unknown');
});

test('S2-1: spoken to without words caught: an event without text, still a reason for a moment', () => {
  const core = makeCore();
  assert.equal(core.ingress.receive(eventOnly({ addressed: { value: 'to_her', confidence: 0.7 } })).salient, 'heard');
  const now = userJson(core.cycle.run('heard').messages).now as { noticed: unknown[] };
  assert.deepEqual(now.noticed, [{ what: 'someone was talking', addressed: 'to_you', words: 'not caught', when: 'just now', length: 'a few seconds' }]);
});

test('blocker 1: a partial hypothesis never outlives its segment, a refusal, another heard record or a few seconds', () => {
  const partial = (segment: number, content: string, t = 96.5) => heard({ stage: 'partial', segment, content, confidence: 0.6, alternatives: [], t_end: t });
  const cases: [string, (core: ReturnType<typeof makeCore>) => void][] = [
    ['final refused as third party', c => c.ingress.receive(heard({ segment: 1, addressed: { value: 'other', confidence: 0.9 } }))],
    ['final dropped as unknown', c => c.ingress.receive(heard({ segment: 1, addressed: { value: 'unknown', confidence: 0.5 } }))],
    ['final refused by any field', c => c.ingress.receive(heard({ segment: 1, confidence: 7 }))],
    ['event_only without segment', c => c.ingress.receive(eventOnly())],
    ['her own echo', c => c.ingress.receive(heard({ segment: 1, self_output: true, retain: 'event_only', content: null, confidence: null, alternatives: [] }))],
    ['a few Core seconds passing', c => c.clock.advance(9)],
  ];
  for (const [name, end] of cases) {
    const core = makeCore();
    core.ingress.receive(partial(1, '隔壁说明天去机场'));
    assert.equal(core.ingress.hearing()?.content, '隔壁说明天去机场', name);
    end(core);
    assert.equal(core.ingress.hearing(), null, name);
    const prompt = core.cycle.run('check').messages.map(m => m.content).join('');
    assert.ok(!prompt.includes('机场'), name + ': the half-heard words are gone from her prompt');
  }
  // Another utterance (another segment, someone else) does not end it, nor does the edge clock: only Core time does.
  const other = makeCore();
  other.ingress.receive(partial(1, '我想问你'));
  other.ingress.receive(heard({ segment: 2, t_end: 500 }));
  other.ingress.receive(arrival({ t_arrival: 900 }));
  assert.equal(other.ingress.hearing()?.content, '我想问你', 'another segment and edge time leave the slot');
  other.clock.advance(8.5);
  assert.equal(other.ingress.hearing(), null);
  // A partial that arrives after its segment's final is refused; it cannot reopen the slot.
  const late = makeCore();
  late.ingress.receive(heard({ segment: 5 }));
  assert.equal(late.ingress.receive(partial(5, '迟到的半句')).code, 'PARTIAL_AFTER_FINAL');
  assert.equal(late.ingress.hearing(), null);
});

test('S2-1: late reports (v0.2 §6 backfill, expired by the anchored clock) go to history marked late and trigger no moment', () => {
  const core = makeCore();   // the body's clock read 100 at Core time 1000
  core.ingress.receive(heard({ t_start: 99, t_end: 100 }));
  const old = core.ingress.receive(heard({ t_start: 10, t_end: 11 }));
  const expired = core.ingress.receive(heard({ t_start: 95, t_end: 96, valid_until: 97 }));
  assert.deepEqual([old.salient, expired.salient], [null, null]);
  assert.deepEqual(core.history.entries().map(e => (e as HeardEntry).late), [false, true, true]);
});

test('her own voice echo is not the other party', () => {
  const core = makeCore();
  core.ingress.receive(heard({ self_output: true, addressed: { value: 'unknown', confidence: 0.2 }, retain: 'event_only',
    content: null, confidence: null, alternatives: [] }));
  assert.equal(core.history.entries().length, 0);
  assert.equal(core.history.events()[0]?.event, 'self_echo');
});

test('records are idempotent per (session, seq); conflicts are refused; the fault log keeps no free text', () => {
  const core = makeCore();
  const record = heard();
  assert.equal(core.ingress.receive(record).outcome, 'ADMITTED');
  assert.equal(core.ingress.receive(structuredClone(record)).outcome, 'DUPLICATE');
  assert.equal(core.ingress.receive({ ...record, content: '改过的话' }).code, 'SEQ_CONFLICT');
  assert.equal(core.ingress.receive(heard({ body_id: 'other-body' })).code, 'BODY_BINDING');
  core.ingress.receive({ ...heard(), kind: '隔壁的秘密在kind里' });
  core.ingress.receive(heard({ session: '隔壁的秘密在session里', confidence: 9 }));
  const faults = JSON.stringify(core.stores.faults.all());
  assert.ok(!faults.includes('改过的话') && !faults.includes('秘密'), faults);
  assert.equal(core.history.entries().length, 1);
});

test('a new edge session (the edge restarted) is heard; voice labels never repeat across sessions', () => {
  const core = makeCore();
  core.ingress.receive(heard({ track_id: 'v1' }));
  assert.equal(core.ingress.receive(heard({ session: 's2', seq: 1, track_id: 'v1', t_start: 2, t_end: 3 })).outcome, 'ADMITTED');
  assert.deepEqual(core.history.entries().map(e => (e as HeardEntry).speaker?.voice), ['voice A', 'voice B']);
  assert.equal(core.ingress.currentSession(), 's1', 'a record of another session is kept but does not move her commands');
  assert.equal(core.link({ 'edge-mono': 4 }, 's2').outcome, 'ADMITTED');
  assert.equal(core.ingress.currentSession(), 's2', 'the body answering a probe from its new session rotates it');
});

test('S2-4: a mishearing stays as heard in history and memory evidence; dev truth lives only in the dev ledger', () => {
  const core = makeCore();
  const record = heard({ content: '明天下午三点见。', confidence: 0.71, alternatives: [{ content: '明天下午四点见。', confidence: 0.22 }] });
  core.ingress.receive(record);
  const truth = createDevTruthLedger(createMemoryStore());
  truth.record({ ref: { body_id: BODY.body_id, session: SESSION, seq: record.seq as number }, role: 'user',
    fixture: 'synthetic-1', truth_text: '明天下午四点半见。', percept_retained: true });
  const entry = core.history.entries()[0]!;
  const evidence = perceptEvidence(entry)!, memory = perceptCandidate(entry)!;
  assert.equal(evidence.content, '明天下午三点见。');
  assert.equal(memory.kind, 'percept_candidate', 'a verbatim percept, not a memory');
  assert.equal(memory.content, '明天下午三点见。');
  assert.equal(memory.certainty, 'probable');
  assert.deepEqual(memory.alternatives, ['明天下午四点见。']);
  for (const kept of [core.stores.history.all(), core.stores.events.all(), [evidence], [memory]])
    assert.ok(!JSON.stringify(kept).includes('四点半'), 'the dev truth never reaches her stores or memory');
  assert.throws(() => truth.record({ ref: { body_id: BODY.body_id, session: SESSION, seq: 99 }, role: 'party',
    fixture: 'party-1', truth_text: '别人的话', percept_retained: false }), /DEV_TRUTH_THIRD_PARTY_TEXT/u);
});

test('durable state: after a restart unread cues, voice labels, the time sense and seen reports all come back', () => {
  const dir = mkdtempSync(join(tmpdir(), 'ingress-'));
  const first = makeCore({ stores: fileStores(dir) });
  const a = arrival({ t_arrival: 90 }), h = heard({ track_id: 'mother' });
  first.ingress.receive(a); first.ingress.receive(h);
  first.brain.queue.push(say('嗯。'));
  const command = first.cycle.run('heard').commands[0]!;
  const report = playback(command, 2, 2);
  assert.equal(first.ingress.receive(report).outcome, 'ADMITTED');
  // Core restarts five hours later (Core's clock, not the edge's, says how long ago things were). The body's clock kept
  // running; a fresh probe anchors it again, since anchors are never taken from storage.
  const second = makeCore({ stores: fileStores(dir), clock: fakeClock(1000 + 5 * 3600), link: { clocks: { 'edge-mono': 100 + 5 * 3600 } } });
  assert.deepEqual(second.ingress.cues().map(c => [c.handle, c.item]), [['1', 'msg-a']]);
  assert.equal(second.ingress.receive(h).outcome, 'DUPLICATE');
  assert.equal(second.ingress.receive(a).outcome, 'DUPLICATE');
  assert.equal(second.ingress.receive(report).outcome, 'DUPLICATE', 'a replayed playback after restart is a duplicate');
  // By the new anchor a record from long before is a late report.
  second.ingress.receive(heard({ track_id: 'mother', t_start: 3000, t_end: 3001, content: '很久以前的话。', alternatives: [] }));
  assert.equal(second.history.entries().flatMap(e => e.entry === 'heard' && e.top === '很久以前的话。' ? [e.late] : [])[0], true, 'the time sense comes back with the link');
  second.ingress.receive(heard({ track_id: 'visitor', t_start: 18_095, t_end: 18_096 }));
  second.ingress.receive(heard({ track_id: 'mother', t_start: 18_096, t_end: 18_097 }));
  const voices = second.history.entries().flatMap(e => e.entry === 'heard' ? [[e.track_id, e.speaker?.voice]] : []);
  assert.deepEqual(voices, [['mother', 'voice A'], ['mother', 'voice A'], ['visitor', 'voice B'], ['mother', 'voice A']]);
  const now = userJson(second.cycle.run('restart').messages).now as { unread: { when: string }[] };
  assert.equal(now.unread[0]!.when, 'a few hours ago', 'an old cue still looks old after the restart');
});

test('blocker 6: a crash between the history append and the ledger row is repaired from her history', () => {
  const stores = memoryStores();
  const core = makeCore({ stores });
  core.ingress.receive(arrival({ device: 'mail', item: 'letter-1', size: null }));
  core.brain.queue.push(readItem('1'));
  const command = core.cycle.run('arrival').commands[0] as ReadCommand;
  let crash = true;
  const flaky: RecordStore<ReadingRow> = { append: (row: ReadingRow) => { if (crash && row.row === 'read') throw new Error('power cut'); stores.reading.append(row); },
    all: () => stores.reading.all(), size: () => stores.reading.size() };
  const crashed = makeCore({ stores: { ...stores, reading: flaky } });
  const body = '周六上午去公园。';
  const result = crashed.ingress.receive(readResult(command, body, [...body].length));
  assert.deepEqual([result.outcome, result.code], ['REFUSED', 'INTERNAL']);
  assert.ok(stores.history.all().some(e => e.entry === 'read' && e.text === body), 'her history got it first');
  assert.equal(stores.reading.all().filter(r => r.row === 'read').length, 0);
  crash = false;
  const restarted = makeCore({ stores });
  assert.equal(stores.reading.all().filter(r => r.row === 'read').length, 1, 'the missing ledger row is rebuilt');
  assert.equal(restarted.ingress.cues().length, 0, 'the letter counts as read');
});
