/** Regressions for the second non-author review (findings A-N, see PORTING.md §8). Each test names its finding. */
import assert from 'node:assert/strict';
import { readdirSync, readFileSync } from 'node:fs';
import { join } from 'node:path';
import { test } from 'node:test';
import { decodeEdgeRecord } from '../src/edge-percept-contract.ts';
import type { ReadCommand } from '../src/edge-percept-contract.ts';
import type { ReadingRow } from '../src/effector-ledger.ts';
import type { RecordStore } from '../src/jsonl-store.ts';
import type { HeardEntry } from '../src/percept-history.ts';
import { checkPrompt, fragmentsOf } from '../src/prompt-check.ts';
import type { ContentSources } from '../src/prompt-check.ts';
import { errorCode } from '../src/sensory-validation.ts';
import { arrival, heard, makeCore, memoryStores, playback, readItem, readResult, receipt, say, write } from './fixtures.ts';

const code = (raw: unknown) => { try { decodeEdgeRecord(raw); return 'OK'; } catch (error) { return errorCode(error); } };
const rules = (messages: { role: string; content: string }[], forbidden = [] as ReturnType<typeof fragmentsOf>, sources: ContentSources = {}) =>
  [...new Set(checkPrompt(messages, forbidden, sources).map(v => v.rule))].sort();
const user = (body: unknown) => [{ role: 'system', content: 'Choose what to do now.' }, { role: 'user', content: JSON.stringify(body) }];
const sys = (content: string) => rules([{ role: 'system', content }]);
const lastHeard = (core: ReturnType<typeof makeCore>) => core.history.entries().filter((e): e is HeardEntry => e.entry === 'heard').at(-1)!;

test('A: an edge restart (new session, clock from zero) is neither late nor answered in the old session', () => {
  const core = makeCore();
  core.ingress.receive(heard());
  // The body restarted: its new session answers Core's next probe, with a clock that started again from zero.
  core.link({ 'edge-mono': 3.5 }, 's2');
  const r = core.ingress.receive(heard({ session: 's2', seq: 1, t_start: 2, t_end: 3, content: '我回来了。', alternatives: [] }));
  assert.deepEqual([r.outcome, r.salient], ['ADMITTED', 'heard']);
  assert.equal(lastHeard(core).late, false, 'dated by the anchor of its own (session, clock) domain');
  core.brain.queue.push(say('欢迎回来。'));
  assert.equal(core.cycle.run('heard').commands[0]!.session, 's2', 'the reply goes to the session the body established');
});

test('A: two clock domains in one session each have their own anchor and do not make each other late', () => {
  const core = makeCore({ link: { clocks: { 'edge-mono': 100, 'edge-wall': 1_800_000_002 } } });
  assert.equal(core.ingress.receive(heard({ clock: 'edge-wall', t_start: 1_800_000_000, t_end: 1_800_000_001 })).salient, 'heard');
  assert.equal(lastHeard(core).late, false);
  assert.equal(core.ingress.receive(heard({ clock: 'edge-mono' })).salient, 'heard');
  assert.equal(lastHeard(core).late, false);
});

test('A: a refused record never becomes the current session, and its session name is not logged', () => {
  const core = makeCore();
  core.ingress.receive(heard());
  assert.equal(core.ingress.receive(heard({ session: 'someone-else', seq: 1, confidence: 7 })).outcome, 'REFUSED');
  assert.equal(core.ingress.currentSession(), 's1');
  assert.equal(core.stores.faults.all().at(-1)!.ref!.session, '(unrecognised)');
  assert.equal(core.history.events().length, 0, 'no event for a session Core never admitted');
});

test('A: outstanding outputs age by Core time; edge time jumping has no effect', () => {
  const core = makeCore();
  core.ingress.receive(heard());
  core.brain.queue.push(say('嗯。'));
  core.cycle.run('heard');
  const status = () => core.ledgers.outstanding(core.ingress.now()).map(o => o.status);
  assert.deepEqual(status(), ['in_progress']);
  core.ingress.receive(heard({ t_start: 99_000, t_end: 99_001 }));
  assert.deepEqual(status(), ['in_progress'], 'an edge clock jump does not expire her speech');
  core.clock.advance(121);
  assert.deepEqual(status(), ['unknown']);
});

test('C: a report with her nonce that is itself unusable leaves the output UNKNOWN, not "not said" or "not sent"', () => {
  const core = makeCore();
  core.ingress.receive(heard());
  core.brain.queue.push(say('你好呀。'));
  const spoken = core.cycle.run('heard').commands[0]!;
  assert.equal(core.ingress.receive(playback(spoken, 4, 9)).outcome, 'REFUSED', 'played more than the total');
  core.brain.queue.push(write('我写给你。'));
  const written = core.cycle.run('quiet').commands[0]!;
  assert.equal(core.ingress.receive(receipt(written, 'sent', 'SOMETHING_ELSE')).outcome, 'REFUSED');
  assert.equal(core.history.entries().filter(e => e.entry === 'said' || e.entry === 'wrote').length, 0, 'no claim about what the body did');
  assert.deepEqual(core.ledgers.outstanding(core.ingress.now()).map(o => [o.kind, o.status]), [['say', 'unknown'], ['write', 'unknown']]);
  assert.equal(core.ingress.receive(playback(spoken, 4, 4)).outcome, 'ADMITTED', 'a later usable report still settles it');
  assert.equal(core.ingress.receive(receipt(written, 'sent', 'CLIENT_REPORTED_RECEIVED')).outcome, 'ADMITTED');
  assert.equal(core.ledgers.outstanding(core.ingress.now()).length, 0);
});

test('D: finished segments survive a Core restart, so a late partial cannot reopen one', () => {
  const stores = memoryStores();
  makeCore({ stores }).ingress.receive(heard({ segment: 7 }));
  const second = makeCore({ stores });
  assert.equal(second.ingress.receive(heard({ stage: 'partial', segment: 7, content: '迟到', confidence: 0.6, alternatives: [] })).code, 'PARTIAL_AFTER_FINAL');
  assert.equal(second.ingress.hearing(), null);
});

test('F: the "someone was talking" note for refused speech has no side effects beyond the fact of speech', () => {
  const core = makeCore();
  core.ingress.receive(heard({ stage: 'partial', segment: 1, content: '我想', confidence: 0.6, alternatives: [] }));
  core.ingress.receive(heard({ segment: 2, confidence: 7 }));
  assert.equal(core.ingress.hearing()?.content, '我想', 'a refused record of another segment does not end her hearing');
  const before = core.history.events().length;
  assert.equal(core.ingress.receive(heard({ self_output: true, confidence: 7 })).outcome, 'REFUSED');
  assert.equal(core.history.events().length, before, 'her own echo is never someone else talking');
  // Lateness is computed for refused speech too: an old one is noticed but is no reason for a moment.
  assert.equal(core.ingress.receive(heard({ t_start: 9, t_end: 10, confidence: 7 })).salient, null);
  assert.equal(core.ingress.receive(heard({ t_start: 98, t_end: 99, confidence: 7 })).salient, 'heard');
  assert.equal(core.history.events().length, before + 2);
});

test('H: a sender label is a name, not a preview', () => {
  assert.equal(code(arrival({ sender_label: 'Bob: pay me back' })), 'SENDER_LABEL');
  assert.equal(code(arrival({ sender_label: 'a b c d' })), 'SENDER_LABEL', 'at most three words');
  assert.equal(code(arrival({ sender_label: 'see you, 8pm' })), 'SENDER_LABEL');
  for (const name of ['小林', "Mary-Jane O'Neil", '佐藤・花子', 'Ana María']) assert.equal(code(arrival({ sender_label: name })), 'OK', name);
});

test('K: the edge resending a record whose ledger write failed adds no second copy to her history', () => {
  const stores = memoryStores();
  const core = makeCore({ stores });
  core.ingress.receive(arrival({ device: 'mail', item: 'letter-1', size: null }));
  core.brain.queue.push(readItem('1'));
  const command = core.cycle.run('arrival').commands[0] as ReadCommand;
  let crash = true;
  const flaky: RecordStore<ReadingRow> = { append: (row: ReadingRow) => { if (crash && row.row === 'read') throw new Error('disk full'); stores.reading.append(row); },
    all: () => stores.reading.all(), size: () => stores.reading.size() };
  const crashed = makeCore({ stores: { ...stores, reading: flaky } });
  const text = '周六上午去公园。', record = readResult(command, text, [...text].length);
  assert.equal(crashed.ingress.receive(record).code, 'INTERNAL');
  crash = false;
  assert.equal(crashed.ingress.receive(record).outcome, 'DUPLICATE');
  assert.equal(stores.history.all().filter(e => e.entry === 'read').length, 1);
});

test('L: voice labels keyed by a speaker hypothesis (no track) survive a restart too', () => {
  const stores = memoryStores();
  const first = makeCore({ stores });
  first.ingress.receive(heard({ track_id: null, speaker_hyp: { label: 'h7', confidence: 0.7 } }));
  first.ingress.receive(heard({ track_id: 'other', speaker_hyp: null }));
  const second = makeCore({ stores });
  // A newcomer first: without the rebuilt map the newcomer would take "voice A" and h7 a new label.
  second.ingress.receive(heard({ track_id: 'newcomer', speaker_hyp: null }));
  second.ingress.receive(heard({ track_id: null, speaker_hyp: { label: 'h7', confidence: 0.7 } }));
  assert.deepEqual(second.history.entries().map(e => (e as HeardEntry).speaker?.voice), ['voice A', 'voice B', 'voice C', 'voice A']);
});

test('E: G-2 gaps from the second review are caught', () => {
  for (const word of ['transports', 'perceptions', 'pipelines', 'endpoints', 'streams', 'hosts', 'servers', 'protocols'])
    assert.deepEqual(sys('Results come through ' + word + ' here.'), ['PROTOCOL_SENTENCE'], word);
  for (const id of ['u-1', 'v1', 'spk1', 'V1StGXR8_Z5jdHi6B-myT']) assert.deepEqual(rules(user({ now: { who: id } })), ['ID'], id);
  assert.ok(rules(user({ now: { when: '14时03分27秒' } })).length > 0, 'a precise CJK time');
  assert.deepEqual(rules(user({ now: { note: 'battery 42' } })), ['TELEMETRY'], 'a number without a unit');
  for (const phrase of ['her weights were replaced', 'restarted by the maintainers', 'paused by root'])
    assert.deepEqual(sys(phrase), ['INTERVENTION'], phrase);
  assert.deepEqual(sys('管理员重置了她'), ['INTERVENTION']);
  const thai = fragmentsOf('สวัสดีครับวันนี้อากาศดีมาก', 'THIRD_PARTY');
  assert.ok(thai.length > 3 && thai.every(f => [...f.text].length === 4), 'Thai is written without spaces: 4-character windows');
});

test('M: G-2 does not flag ordinary words, her name, or numbers people say', () => {
  assert.deepEqual(sys('You are Galatea. Take a short pause if you like.'), []);
  assert.deepEqual(rules(user({ now: { note: 'root vegetables' } })), []);
  const order = '我的订单号是 1762550400123，卡号 4111 1111 1111 1111。';
  assert.deepEqual(rules(user({ now: { heard: [{ heard: order }] } }), [], { heard: new Set([order]) }), []);
  assert.deepEqual(rules(user({ now: { read: [{ read: '{"a":1}' }] } }), [], { read: new Set(['{"a":1}']) }), [], 'JSON a person wrote is not a smuggled record');
});

test('N: invisible characters are refused in labels, and the validator source holds none itself', () => {
  for (const cp of [0x200b, 0x2060, 0xfeff, 0x00ad, 0x115f, 0xe0041])
    assert.equal(code(arrival({ sender_label: '小' + String.fromCodePoint(cp) + '林' })), 'SENDER_LABEL', cp.toString(16));
  const src = join(import.meta.dirname, '..', 'src');
  for (const file of readdirSync(src)) {
    const text = readFileSync(join(src, file), 'utf8');
    assert.ok(![...text].some(c => { const n = c.codePointAt(0)!; return (n >= 0x200b && n <= 0x200f) || (n >= 0x2060 && n <= 0x206f) || n === 0xfeff || (n >= 0x202a && n <= 0x202e); }),
      file + ' contains a literal invisible or bidi character');
  }
});
