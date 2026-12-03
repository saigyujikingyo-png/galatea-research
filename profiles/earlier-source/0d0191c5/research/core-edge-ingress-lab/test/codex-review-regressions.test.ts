/** Regressions for the Codex review of the PR #167 snapshot (blocking findings P1-1, P1-2, P2-3) and for the
 * non-author review of the fix (F1-F10); see PORTING.md §10. Each test names its finding. */
import assert from 'node:assert/strict';
import { test } from 'node:test';
import { MomentStorageError } from '../src/cue-read-cycle.ts';
import type { EffectorCommand, ReadCommand } from '../src/edge-percept-contract.ts';
import type { ReadingRow, SaidRow } from '../src/effector-ledger.ts';
import type { RecordStore } from '../src/jsonl-store.ts';
import type { HeardEntry, HistoryEntry } from '../src/percept-history.ts';
import { arrival, both, DEFAULT_CLOCKS, eventOnly, fakeClock, heard, linkEcho, makeCore, memoryStores, playback, readItem, readResult, receipt,
  say, userJson, write } from './fixtures.ts';

const lastHeard = (core: ReturnType<typeof makeCore>) => core.history.entries().filter((e): e is HeardEntry => e.entry === 'heard').at(-1)!;
const status = (core: ReturnType<typeof makeCore>) => core.ledgers.outstanding(core.ingress.now()).map(o => [o.action, o.status]);
/** The moment ran but storage failed while recording how a command went: a MomentStorageError with the result. */
const storageFailure = (run: () => unknown): MomentStorageError => {
  try { run(); } catch (error) {
    assert.ok(error instanceof MomentStorageError, String(error));
    assert.match((error.cause as Error).message, /disk full/u);
    return error;
  }
  return assert.fail('expected a MomentStorageError');
};

// ---- P1-1: a throw does not prove that a command never left Core ----

test('P1-1: a send that throws after the body took the command is UNKNOWN, never "not said"; the late reports settle it', () => {
  const accepted: EffectorCommand[] = [];
  const core = makeCore({ send: c => { accepted.push(c); throw new Error('acknowledgement lost'); } });
  core.ingress.receive(heard());
  core.brain.queue.push(both('我在这儿。', '我写给你了。'));
  const result = core.cycle.run('heard');
  assert.deepEqual([result.notSent, result.unknown], [[], ['say-1', 'write-1']]);
  assert.equal(accepted.length, 2, 'the body has both commands');
  assert.deepEqual(status(core), [['say-1', 'unknown'], ['write-1', 'unknown']]);
  assert.equal(core.history.entries().filter(e => e.entry === 'said' || e.entry === 'wrote').length, 0, 'no claim about what the body did');
  assert.deepEqual(userJson(core.cycle.run('quiet').messages).now.ongoing,
    [{ saying: '我在这儿。', status: 'unknown' }, { typing: '我写给你了。', status: 'unknown' }]);
  // The body did act. Its reports carry the original nonces and settle both; nothing was sent twice.
  const [spoken, written] = accepted as [EffectorCommand, EffectorCommand];
  const n = [...'我在这儿。'].length;
  assert.equal(core.ingress.receive(playback(spoken, n, n)).outcome, 'ADMITTED');
  assert.equal(core.ingress.receive(receipt(written, 'sent', 'CLIENT_REPORTED_RECEIVED')).outcome, 'ADMITTED');
  assert.deepEqual(status(core), []);
  assert.deepEqual(core.history.entries().flatMap(e => e.entry === 'said' ? [[e.said, e.unsaid]] : e.entry === 'wrote' ? [[e.text, e.state]] : []),
    [['我在这儿。', ''], ['我写给你了。', 'sent']]);
  assert.equal(accepted.length, 2);
});

test('P1-1: a read whose send threw is UNKNOWN and does not lock reading; its late result still settles it', () => {
  const accepted: EffectorCommand[] = [];
  const core = makeCore({ send: c => { if (c.kind !== 'read') return 'handed_over'; accepted.push(c); throw new Error('timeout'); } });
  core.ingress.receive(arrival());
  core.brain.queue.push(readItem('1'));
  assert.deepEqual(core.cycle.run('arrival').unknown, ['read-1']);
  assert.deepEqual(status(core), [['read-1', 'unknown']]);
  const text = '周六上午去公园。';
  assert.equal(core.ingress.receive(readResult(accepted[0] as ReadCommand, text, [...text].length)).salient, 'read');
  assert.deepEqual([status(core), core.ingress.cues().length], [[], 0]);
});

test('P1-1: only the typed not_sent proves failure; any other answer is UNKNOWN', () => {
  const core = makeCore({ send: () => 'ok' as never });
  core.ingress.receive(heard());
  core.brain.queue.push(say('嗯。'));
  const result = core.cycle.run('heard');
  assert.deepEqual([result.notSent, result.unknown], [[], ['say-1']]);
  assert.deepEqual(status(core), [['say-1', 'unknown']]);
  const proven = makeCore({ send: () => 'not_sent' });
  proven.ingress.receive(heard());
  proven.brain.queue.push(write('收到。'));
  assert.deepEqual(proven.cycle.run('heard').notSent, ['write-1']);
  assert.deepEqual(proven.history.entries().flatMap(e => e.entry === 'wrote' ? [[e.state, e.why]] : []), [['unsent', 'tool_unavailable']]);
});

// ---- P1-2: only the body answering Core's probe decides where her commands go ----

test('P1-2: s1 -> s2 -> late s1 records (heard and a receipt): kept and reconciled, but her commands stay with s2', () => {
  const core = makeCore();
  core.ingress.receive(heard());
  core.brain.queue.push(write('我写给你。'));
  const w = core.cycle.run('heard').commands[0]!;
  assert.equal(w.session, 's1');
  const before = [core.history.entries().length, core.history.events().length];
  assert.equal(core.link({ 'edge-mono': 4 }, 's2').outcome, 'ADMITTED', 'the body restarted: s2 answers the probe');
  assert.deepEqual([core.history.entries().length, core.history.events().length], before, 'the link writes nothing into her history');
  assert.equal(core.ingress.currentSession(), 's2');
  // Late records of s1 (the default session of the fixtures): one heard, one receipt for her write.
  assert.equal(core.ingress.receive(heard({ content: '刚才那句。', alternatives: [] })).outcome, 'ADMITTED');
  assert.equal(core.ingress.currentSession(), 's2', 'a late heard record does not move her commands back');
  assert.equal(core.ingress.receive(receipt(w, 'sent', 'CLIENT_REPORTED_RECEIVED')).outcome, 'ADMITTED', 'the old session still settles her write');
  assert.equal(core.ingress.currentSession(), 's2', 'nor does a receipt');
  assert.ok(core.history.entries().some(e => e.entry === 'heard' && e.top === '刚才那句。'));
  assert.ok(core.history.entries().some(e => e.entry === 'wrote' && e.state === 'sent'));
  core.brain.queue.push(say('我听到了。'));
  assert.equal(core.cycle.run('heard').commands[0]!.session, 's2');
});

test('P1-2: a replaced session never becomes current again; only the latest probe can be answered, once', () => {
  const core = makeCore();
  core.link({ 'edge-mono': 4 }, 's2');
  assert.equal(core.link(DEFAULT_CLOCKS, 's1').code, 'SESSION_RETIRED');
  assert.equal(core.ingress.currentSession(), 's2');
  const first = core.ingress.probe(), second = core.ingress.probe();
  assert.equal(core.ingress.receive(linkEcho(first, { session: 's3' })).code, 'LINK_NONCE', 'an echo of an earlier probe');
  assert.equal(core.ingress.receive(linkEcho({ ...second, nonce: 'e'.repeat(32) }, { session: 's3' })).code, 'LINK_NONCE', 'a guessed nonce');
  assert.equal(core.ingress.currentSession(), 's2');
  assert.equal(core.ingress.receive(linkEcho(second, { session: 's3' })).outcome, 'ADMITTED');
  assert.equal(core.ingress.receive(linkEcho(second, { session: 's4' })).code, 'LINK_NONCE', 'one echo per probe');
  assert.equal(core.ingress.currentSession(), 's3');
});

// ---- P2-3: "now" needs a trusted anchor of the record's own clock, with its uncertainty ----

test('P2-3: after a long silence an old record is late by the anchored clock, not "now"', () => {
  const core = makeCore();                         // edge-mono 100 <-> Core 1000
  assert.equal(core.ingress.receive(heard()).salient, 'heard');
  core.cycle.run('heard');
  core.clock.advance(3600);                        // an hour without any record
  // Observed right after the last record but delivered only now. It is newer than anything else of its domain, so
  // comparing with the newest record of the domain would have called it "now".
  const old = core.ingress.receive(heard({ t_start: 97, t_end: 98, content: '一个小时前说的。', alternatives: [] }));
  assert.equal(old.salient, null);
  assert.equal(lastHeard(core).late, true);
  const shown = (userJson(core.cycle.run('quiet').messages).now.heard as { heard: string; when: string; reported_late?: boolean }[])[0]!;
  assert.deepEqual([shown.heard, shown.when, shown.reported_late], ['一个小时前说的。', 'a few hours ago', true]);
});

test('P2-3: when the very first record is a backlog, it is late (and so is an old "spoken to you" or partial)', () => {
  const core = makeCore({ link: { clocks: { 'edge-mono': 5000 } } });   // the body has been up for a while
  const first = core.ingress.receive(heard({ t_start: 3999, t_end: 4000 }));
  assert.deepEqual([first.outcome, first.salient], ['ADMITTED', null]);
  assert.equal(lastHeard(core).late, true);
  assert.equal(core.ingress.receive(eventOnly({ addressed: { value: 'to_her', confidence: 0.8 }, t_start: 3990, t_end: 3991 })).salient, null);
  assert.equal(core.ingress.receive(heard({ stage: 'partial', segment: 9, content: '我想', confidence: 0.6, alternatives: [], t_start: 3999,
    t_end: 4000 })).code, 'PARTIAL_NOT_CURRENT');
  assert.equal(core.ingress.hearing(), null);
});

test('P2-3: without an anchor nothing is current, and no age is claimed for it', () => {
  const core = makeCore({ link: false });
  const r = core.ingress.receive(heard());
  assert.deepEqual([r.outcome, r.salient], ['ADMITTED', null]);
  assert.deepEqual([lastHeard(core).late, lastHeard(core).observed], [true, null]);
  core.link();   // linked now; the earlier entry stays undated
  const shown = (userJson(core.cycle.run('quiet').messages).now.heard as { when: string; reported_late?: boolean }[]);
  assert.deepEqual(shown.map(h => [h.when, h.reported_late]), [['not sure when', true]]);
});

test('P2-3: raw times of different clock domains are never compared', () => {
  const core = makeCore();                         // only (s1, edge-mono) is anchored
  assert.equal(core.ingress.receive(heard({ clock: 'edge-wall', t_start: 99, t_end: 99.5 })).salient, null, 'another clock');
  assert.equal(core.ingress.receive(heard({ session: 's2', seq: 1, t_start: 99, t_end: 99.5 })).salient, null, 'another session');
  assert.deepEqual(core.history.entries().map(e => (e as HeardEntry).late), [true, true]);
});

test('P2-3: uncertainty counts: a slow probe, a coarse record clock or an edge time after receipt prove nothing current', () => {
  const slow = makeCore({ link: false });
  slow.link(DEFAULT_CLOCKS, 's1', 40);             // the echo took 40 Core seconds: the offset is known only within 40 s
  assert.equal(slow.ingress.receive(heard({ t_start: 99, t_end: 99.9 })).salient, null);
  slow.link({ 'edge-mono': 140 }, 's1', 0);        // a fast probe narrows it again
  assert.equal(slow.ingress.receive(heard({ t_start: 139, t_end: 139.5 })).salient, 'heard');
  const coarse = makeCore();
  assert.equal(coarse.ingress.receive(heard({ clock_unc: 45 })).salient, null, 'the record says its own time is uncertain by 45 s');
  const ahead = makeCore();                        // Core is at edge 100
  assert.equal(ahead.ingress.receive(heard({ t_start: 150, t_end: 160 })).salient, null);
  assert.deepEqual([lastHeard(ahead).late, lastHeard(ahead).observed], [true, null], 'observed after it was received: undatable');
});

test('P2-3: a looser echo does not replace a tighter anchor; a stepped clock does, and its old readings are undatable', () => {
  const core = makeCore();                         // tight: edge 100 <-> Core 1000
  const probe = core.ingress.probe();
  core.clock.advance(20);                          // the body read its clock as the echo left: edge 120 at Core 1020
  assert.equal(core.ingress.receive(linkEcho(probe, { clocks: { 'edge-mono': 120 } })).outcome, 'ADMITTED');
  // Observed at edge 108 = Core 1008, twelve seconds ago. The loose anchor alone could only say "up to 32 s ago".
  assert.equal(core.ingress.receive(heard({ t_start: 107, t_end: 108 })).salient, 'heard');
  // The body's clock was stepped forward. This echo is looser (5 s round trip) than the old anchor, but it contradicts
  // it, so only the new reading is right.
  core.link({ 'edge-mono': 9000 }, 's1', 5);
  assert.equal(core.ingress.receive(heard({ t_start: 8999, t_end: 8999.5 })).salient, 'heard');
  // A reading of the old timeline (observed about six seconds ago) is not given a made-up age of hours.
  assert.equal(core.ingress.receive(heard({ t_start: 118, t_end: 119, content: '跳变前说的。', alternatives: [] })).salient, null);
  assert.deepEqual([lastHeard(core).late, lastHeard(core).observed], [true, null]);
  const shown = (userJson(core.cycle.run('quiet').messages).now.heard as { heard: string; when: string }[]).find(h => h.heard === '跳变前说的。')!;
  assert.equal(shown.when, 'not sure when');
});

// ---- the non-author review of aa24632 (findings F1-F10, see PORTING.md §10) ----

test('F1: a partial is "being heard" only while its observation is at most partialSeconds old', () => {
  const core = makeCore();                         // edge 100 <-> Core 1000
  const partial = (segment: number, t_end: number) => heard({ stage: 'partial', segment, content: '我想问一下', confidence: 0.6, alternatives: [],
    t_start: t_end - 1, t_end });
  assert.equal(core.ingress.receive(partial(3, 75)).code, 'PARTIAL_NOT_CURRENT', 'observed 25 s ago: not "now" for a partial');
  assert.equal(core.ingress.hearing(), null);
  assert.equal(core.ingress.receive(partial(4, 95)).outcome, 'ADMITTED');   // observed 5 s ago
  core.clock.advance(2.5);
  assert.equal(core.ingress.hearing()?.content, '我想问一下');
  core.clock.advance(1);                           // now 8.5 s after it was said, though only 3.5 s after it arrived
  assert.equal(core.ingress.hearing(), null);
});

test('F2: a stepped-back wall clock proves nothing: "now" is measured on the monotonic clock', () => {
  const wall = fakeClock(1000), mono = fakeClock(5000);
  const core = makeCore({ clock: wall, monotonic: mono });   // edge 100 <-> monotonic 5000
  mono.advance(80); wall.set(1020);                // 80 s pass; the wall clock was stepped back by 60 s on the way
  const old = core.ingress.receive(heard({ t_start: 100, t_end: 101, content: '七十九秒前说的。', alternatives: [] }));
  assert.equal(old.salient, null, 'said about 79 s ago');
  const entry = lastHeard(core);
  assert.equal(entry.late, true);
  assert.ok(entry.observed !== null && Math.abs(wall() - entry.observed - 79) < 0.2, 'its age is written in wall time from the monotonic age');
  assert.equal(core.ingress.receive(heard({ t_start: 178, t_end: 179 })).salient, 'heard', 'what was just said is still now');
});

test('F3: drift widens an old anchor, valid_until is proven by its earliest bound, and drift lets a newer echo replace an old anchor', () => {
  const drifted = makeCore();
  drifted.clock.advance(50_000);                   // nearly 14 hours since the anchor, no probe in between
  assert.equal(drifted.ingress.receive(heard({ t_start: 50_089, t_end: 50_090 })).salient, null, 'by the old anchor alone, up to a minute ago');
  drifted.link({ 'edge-mono': 50_100 });           // a fresh probe
  assert.equal(drifted.ingress.receive(heard({ t_start: 50_095, t_end: 50_096 })).salient, 'heard');
  const slow = makeCore({ link: false });
  slow.link(DEFAULT_CLOCKS, 's1', 10);             // offset known within 10 s
  // Observed at most 5 s ago, valid until edge 107: by the earliest bound that moment may already have passed.
  assert.equal(slow.ingress.receive(heard({ t_start: 104, t_end: 105, valid_until: 107 })).salient, null);
  assert.equal(slow.ingress.receive(heard({ t_start: 104, t_end: 105, valid_until: 125 })).salient, 'heard');
  const old = makeCore();
  old.clock.advance(70_000);
  old.link({ 'edge-mono': 70_102 }, 's1', 5);      // looser than the old anchor was, but the old one has drifted for 70,000 s
  assert.equal(old.ingress.receive(heard({ t_start: 70_103, t_end: 70_104 })).salient, 'heard');
});

test('F4: if her history cannot record a proven failure, that output is UNKNOWN and the rest still go out', () => {
  const stores = memoryStores();
  let full = true;
  const history: RecordStore<HistoryEntry> = { append: (e: HistoryEntry) => { if (full && e.entry === 'said') throw new Error('disk full'); stores.history.append(e); },
    all: () => stores.history.all(), size: () => stores.history.size() };
  const core = makeCore({ stores: { ...stores, history }, send: c => c.kind === 'say' ? 'not_sent' : 'handed_over' });
  core.ingress.receive(heard());
  core.brain.queue.push(both('我在这儿。', '我写给你了。'));
  const error = storageFailure(() => core.cycle.run('heard'));
  assert.deepEqual([error.result.record.cycle, error.result.commands.map(c => c.action), error.result.notSent, error.result.unknown],
    [1, ['say-1', 'write-1'], [], ['say-1']], 'the moment happened; the caller gets what it was');
  assert.deepEqual(core.sent.map(c => c.action), ['write-1'], 'the other half still went out');
  assert.deepEqual(status(core), [['say-1', 'unknown'], ['write-1', 'in_progress']]);
  full = false;
  assert.deepEqual(userJson(core.cycle.run('quiet').messages).now.ongoing,
    [{ saying: '我在这儿。', status: 'unknown' }, { typing: '我写给你了。', status: 'in progress' }]);
});

test('F4: if only the ledger row fails, her history and the ledger state still agree (the row is rebuilt at the next start)', () => {
  const stores = memoryStores();
  let full = true;
  const said: RecordStore<SaidRow> = { append: (r: SaidRow) => { if (full && r.row === 'played') throw new Error('disk full'); stores.said.append(r); },
    all: () => stores.said.all(), size: () => stores.said.size() };
  const core = makeCore({ stores: { ...stores, said }, send: c => c.kind === 'say' ? 'not_sent' : 'handed_over' });
  core.ingress.receive(heard());
  core.brain.queue.push(both('我在这儿。', '我写给你了。'));
  const error = storageFailure(() => core.cycle.run('heard'));
  assert.deepEqual([error.result.notSent, error.result.unknown], [['say-1'], []], 'her history recorded it as never sent');
  assert.deepEqual(core.sent.map(c => c.action), ['write-1']);
  const now = userJson(core.cycle.run('quiet').messages).now;
  assert.deepEqual(now.your_output, [{ when: 'just now', you_said: null, unsaid: '我在这儿。', cut_off_by: 'your body failed to do it' }]);
  assert.deepEqual(now.ongoing, [{ typing: '我写给你了。', status: 'in progress' }], 'not also "still saying"');
  full = false;
  makeCore({ stores, link: false });
  assert.equal(stores.said.all().filter(r => r.row === 'played').length, 1, 'the missing row is rebuilt from her history');
});

test('F5: a refused record whose clock name is unusable is not dated by some other clock', () => {
  const core = makeCore({ link: { clocks: { edge: 100 } } });
  const r = core.ingress.receive(heard({ clock: 'x'.repeat(65), t_start: 98, t_end: 99 }));
  assert.deepEqual([r.outcome, r.salient], ['REFUSED', null]);
  const event = core.history.events().at(-1)!;
  assert.ok(event.event === 'someone_spoke' && event.observed === null && event.clock === '(unrecognised)');
});

test('F6: after a clock steps back, a backlog from before the step is never "now"', () => {
  const core = makeCore();                         // edge 100 <-> Core 1000
  core.clock.advance(10);
  core.link({ 'edge-mono': 10 });                  // stepped back: the body's clock now reads 10 at Core 1010
  core.clock.advance(5);
  // Observed at edge 12 on the OLD timeline (Core 912), delivered now. Through the new anchor it would look 3 s old.
  assert.equal(core.ingress.receive(heard({ t_start: 11, t_end: 12 })).salient, null);
  assert.equal(lastHeard(core).observed, null);
  core.clock.advance(105);                         // Core 1120: the new timeline is past everything the old one reached
  assert.equal(core.ingress.receive(heard({ t_start: 119, t_end: 120 })).salient, 'heard');
});

// ---- the non-author re-review of a49f7bb (N1-N6) ----

test('N1: once her history has a read, the unread cue follows it, even if the ledger row fails', () => {
  const stores = memoryStores();
  const reading: RecordStore<ReadingRow> = { append: (r: ReadingRow) => { if (r.row === 'read') throw new Error('disk full'); stores.reading.append(r); },
    all: () => stores.reading.all(), size: () => stores.reading.size() };
  const core = makeCore({ stores: { ...stores, reading } });
  core.ingress.receive(arrival({ item: 'letter-1', device: 'mail', size: null }));
  core.brain.queue.push(readItem('1'));
  const command = core.cycle.run('arrival').commands[0] as ReadCommand;
  const text = '周六上午去公园。';
  assert.equal(core.ingress.receive(readResult(command, text, [...text].length)).code, 'INTERNAL');
  assert.deepEqual(core.ingress.cues(), [], 'read to the end: no longer unread');
  core.brain.queue.push(readItem('1'));
  const next = core.cycle.run('read');
  const now = userJson(next.messages).now as { unread?: unknown; read: { read: string }[] };
  assert.deepEqual([now.unread, now.read[0]!.read], [undefined, text]);
  assert.deepEqual([next.record.code, next.commands.length], ['ITEM_NOT_OFFERED', 0], 'the letter is not offered for a second reading');
});

test('N3: after two steps back, a backlog of the first timeline is still undatable', () => {
  const core = makeCore();                         // edge 100 <-> Core 1000
  core.clock.advance(10);
  core.link({ 'edge-mono': 10 });                  // stepped back at Core 1010
  core.clock.advance(20);
  core.link({ 'edge-mono': 0 });                   // and back again at Core 1030
  core.clock.advance(105);                         // Core 1135
  assert.equal(core.ingress.receive(heard({ t_start: 104, t_end: 105 })).salient, null, 'said on the first timeline, about 130 s ago');
  assert.equal(lastHeard(core).observed, null);
});

test('N4: a consistent heartbeat after a step keeps undatable what the step made undatable', () => {
  const core = makeCore();
  core.clock.advance(10);
  core.link({ 'edge-mono': 10 });                  // stepped back at Core 1010
  core.clock.advance(5);
  core.link({ 'edge-mono': 15 });                  // a heartbeat that agrees with the new timeline
  core.clock.advance(5);
  assert.equal(core.ingress.receive(heard({ t_start: 11, t_end: 12 })).salient, null, 'a first-timeline reading (Core 912) is still undatable');
  assert.equal(core.ingress.receive(heard({ t_start: 112, t_end: 113 })).salient, null, 'the new timeline has not reached 113 yet either');
});

test('N5: a clock step is logged for developers, with the clock line and its size only', () => {
  const core = makeCore();
  core.clock.advance(10);
  core.link({ 'edge-mono': 10 });
  const fault = core.stores.faults.all().at(-1)!;
  assert.deepEqual([fault.code, fault.kind, fault.clock, fault.step], ['CLOCK_STEPPED', 'link_echo', 'edge-mono', -100.01]);
});

test('N6: after a step forward, a reading neither timeline can have had is undatable', () => {
  const core = makeCore();                         // edge 100 <-> Core 1000
  core.link({ 'edge-mono': 9000 }, 's1', 5);       // stepped forward: Core 1005 reads 9000
  // The old clock never got past about 105, and the new one read about 8995 or more since the old anchor.
  core.ingress.receive(heard({ t_start: 199, t_end: 200 }));
  assert.deepEqual([lastHeard(core).late, lastHeard(core).observed], [true, null]);
});

test('F10: when the body moves to a new session, what it was still doing in the old one is UNKNOWN; a late report still settles it', () => {
  const core = makeCore();
  core.ingress.receive(heard());
  core.brain.queue.push(say('马上就说完了。'));
  const spoken = core.cycle.run('heard').commands[0]!;
  assert.deepEqual(status(core), [['say-1', 'in_progress']]);
  core.link({ 'edge-mono': 4 }, 's2');
  assert.deepEqual(status(core), [['say-1', 'unknown']]);
  const n = [...'马上就说完了。'].length;
  assert.equal(core.ingress.receive(playback(spoken, n, 3)).outcome, 'ADMITTED');
  assert.deepEqual(status(core), []);
});
