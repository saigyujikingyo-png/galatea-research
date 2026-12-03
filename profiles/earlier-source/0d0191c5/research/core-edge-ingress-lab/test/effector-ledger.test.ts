import assert from 'node:assert/strict';
import { mkdtempSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { test } from 'node:test';
import { EDGE_IFACE } from '../src/edge-percept-contract.ts';
import type { SayCommand, WriteCommand } from '../src/edge-percept-contract.ts';
import { createEffectorLedgers } from '../src/effector-ledger.ts';
import { createJsonlStore, createMemoryStore } from '../src/jsonl-store.ts';
import type { RecordStore } from '../src/jsonl-store.ts';
import type { CycleRecord } from '../src/cue-read-cycle.ts';
import { both, BODY, heard, makeCore, memoryStores, nextNonce, playback, receipt, say, SESSION, userJson, write } from './fixtures.ts';
import type { Stores } from './fixtures.ts';

const sayCommand = (action: string, text: string): SayCommand => ({ iface: EDGE_IFACE, kind: 'say', body_id: BODY.body_id, session: SESSION,
  action, nonce: nextNonce(), text, lang: null });
const memoryLedgers = () => createEffectorLedgers({ said: createMemoryStore(), written: createMemoryStore(), reading: createMemoryStore() });
const fileStores = (dir: string): Stores => ({ history: createJsonlStore(join(dir, 'h.jsonl')), events: createJsonlStore(join(dir, 'e.jsonl')),
  said: createJsonlStore(join(dir, 's.jsonl')), written: createJsonlStore(join(dir, 'w.jsonl')),
  reading: createJsonlStore(join(dir, 'r.jsonl')), cycles: createJsonlStore(join(dir, 'c.jsonl')), faults: createJsonlStore(join(dir, 'f.jsonl')) });

const STAMP = Object.freeze({ received: 1000, observed: 1000 });

test('S2-3: SAY, WRITE and BOTH become independent effector commands; speech is never derived from writing', () => {
  const core = makeCore();
  core.ingress.receive(heard());
  core.brain.queue.push(say('嗯，三点见。', 'zh'), write('收到，三点见。'), both('好呀，我记下了。', '已记下：今天下午三点开会。'));
  const a = core.cycle.run('heard'), b = core.cycle.run('quiet'), c = core.cycle.run('quiet');
  assert.deepEqual(a.commands.map(x => [x.kind, (x as SayCommand).text, (x as SayCommand).lang]), [['say', '嗯，三点见。', 'zh']]);
  assert.deepEqual(b.commands.map(x => [x.kind, (x as WriteCommand).text]), [['write', '收到，三点见。']], 'WRITE makes no sound');
  assert.deepEqual(c.commands.map(x => [x.kind, (x as SayCommand | WriteCommand).text]),
    [['say', '好呀，我记下了。'], ['write', '已记下：今天下午三点开会。']], 'BOTH: the spoken text is her say, not her write');
  assert.notEqual(c.commands[0]!.nonce, c.commands[1]!.nonce);
  assert.deepEqual(core.stores.said.all().map(r => [r.row, r.action]), [['commanded', 'say-1'], ['commanded', 'say-3']]);
  assert.deepEqual(core.stores.written.all().map(r => [r.row, r.action]), [['commanded', 'write-2'], ['commanded', 'write-3']]);
});

test('S2-3 interruption gate: the unsaid part is marked unsaid, persists, and comes back to her as heard-self', () => {
  const dir = mkdtempSync(join(tmpdir(), 'ledger-'));
  const stores = () => ({ said: createJsonlStore<never>(join(dir, 'said.jsonl')), written: createJsonlStore<never>(join(dir, 'w.jsonl')),
    reading: createJsonlStore<never>(join(dir, 'r.jsonl')) });
  const ledgers = createEffectorLedgers(stores());
  const text = '好呀，我们慢慢聊。今天你想先说哪一件事？';
  const command = sayCommand('say-9', text);
  ledgers.commandSay(command, 9, { t: 1, clock: 'edge' });
  const prepared = ledgers.preparePlayback(playback(command, [...text].length, 13) as never, STAMP);
  ledgers.commit(prepared.row);
  assert.equal(prepared.entry.said, '好呀，我们慢慢聊。今天你想');
  assert.equal(prepared.entry.unsaid, '先说哪一件事？');
  const rows = stores().said.all() as readonly { row: string; unsaid?: string }[];
  assert.equal(rows.find(r => r.row === 'played')?.unsaid, '先说哪一件事？', 'the unsaid part is durable');
  assert.equal(createEffectorLedgers(stores()).outstanding(2).length, 0);
  const core = makeCore();
  core.ingress.receive(heard());
  core.brain.queue.push(say(text));
  const sent = core.cycle.run('heard').commands[0]!;
  core.ingress.receive(playback(sent, [...text].length, 2));
  const now = userJson(core.cycle.run('quiet').messages).now;
  assert.deepEqual(now.your_output, [{ when: 'just now', you_said: '好呀', unsaid: '，我们慢慢聊。今天你想先说哪一件事？', cut_off_by: 'someone speaking to you' }]);
});

test('the cut never splits a character or a grapheme cluster', () => {
  const ledgers = memoryLedgers();
  const text = '好👨‍👩‍👧啊';
  const command = sayCommand('say-1', text);
  ledgers.commandSay(command, 1, { t: 1, clock: 'edge' });
  assert.throws(() => ledgers.preparePlayback(playback(command, text.length, 3) as never, STAMP), /PLAYBACK_TOTAL_MISMATCH/u);
  const entry = ledgers.preparePlayback(playback(command, [...text].length, 2) as never, STAMP).entry;
  assert.deepEqual([entry.said, entry.unsaid], ['好', '👨‍👩‍👧啊'], 'a half-played family emoji counts as unsaid');
});

test('UNKNOWN is not resent: a command without a report is UNKNOWN after a restart, then ages out of her prompt', () => {
  const dir = mkdtempSync(join(tmpdir(), 'unknown-'));
  const first = makeCore({ stores: fileStores(dir) });
  first.ingress.receive(heard({ t_end: 100 }));
  first.brain.queue.push(say('马上就说完了。'));
  const sent = first.cycle.run('heard').commands[0]!;
  const second = makeCore({ stores: fileStores(dir) });
  assert.deepEqual(second.ledgers.outstanding(second.ingress.now()).map(o => [o.kind, o.status]), [['say', 'unknown']]);
  const quiet = second.cycle.run('restart');
  assert.equal(second.sent.length, 0, 'no resend after restart');
  assert.deepEqual(userJson(quiet.messages).now.ongoing, [{ saying: '马上就说完了。', status: 'unknown' }]);
  second.clock.advance(601);   // Core time, not edge time, ages it out
  second.ingress.receive(heard({ t_start: 900, t_end: 901, content: '过了很久。', alternatives: [] }));
  assert.equal(userJson(second.cycle.run('later').messages).now.ongoing, undefined, 'an old UNKNOWN no longer crowds her prompt');
  // A late report from the body may still settle it; it is not a reason to speak again.
  assert.equal(second.ingress.receive(playback(sent, [...'马上就说完了。'].length, 7)).outcome, 'ADMITTED');
  assert.equal(second.ledgers.outstanding(second.ingress.now()).length, 0);
});

test('should-fix 8: a crash after the ledger rows but before the cycle record leaves UNKNOWN, never a reused id', () => {
  const stores = memoryStores();
  let crash = true;
  const cycles: RecordStore<CycleRecord> = { append: (r: CycleRecord) => { if (crash) throw new Error('power cut'); stores.cycles.append(r); },
    all: () => stores.cycles.all(), size: () => stores.cycles.size() };
  const first = makeCore({ stores: { ...stores, cycles } });
  first.ingress.receive(heard());
  first.brain.queue.push(say('说到一半。'));
  assert.throws(() => first.cycle.run('heard'), /power cut/u);
  assert.equal(first.sent.length, 0, 'nothing left Core');
  crash = false;
  const second = makeCore({ stores, link: false });
  assert.deepEqual(second.ledgers.outstanding(second.ingress.now()).map(o => [o.action, o.status]), [['say-1', 'unknown']]);
  // After a Core restart nothing goes out until the body answers a probe: a reply never goes to a session that may be
  // gone, and a record arriving from the body is not enough.
  second.brain.queue.push(say('再说一次。'));
  const blind = second.cycle.run('restart');
  assert.deepEqual([blind.record.code, blind.commands.length], ['NO_BODY_SESSION', 0]);
  assert.equal(second.ingress.receive(heard({ content: '还在吗？', alternatives: [] })).salient, null, 'no anchor yet: not "now"');
  second.brain.queue.push(say('在吗？'));
  assert.equal(second.cycle.run('heard').record.code, 'NO_BODY_SESSION');
  assert.equal(second.link().outcome, 'ADMITTED');
  second.brain.queue.push(say('在的。'));
  assert.equal(second.cycle.run('heard').commands[0]!.action, 'say-4', 'no action id is ever reused');
});

test('P1-1: a command the port proves it never sent settles as failed; BOTH still sends its other half', () => {
  const core = makeCore({ send: c => c.kind === 'say' ? 'not_sent' : 'handed_over' });
  core.ingress.receive(heard());
  core.brain.queue.push(both('我在这儿。', '我在这儿，刚才没出声。'));
  const result = core.cycle.run('heard');
  assert.deepEqual([result.notSent, result.unknown], [['say-1'], []]);
  assert.deepEqual(core.sent.map(c => c.kind), ['write']);
  const now = userJson(core.cycle.run('quiet').messages).now as { your_output: unknown[]; ongoing?: unknown[] };
  assert.deepEqual(now.your_output, [{ when: 'just now', you_said: null, unsaid: '我在这儿。', cut_off_by: 'your body failed to do it' }]);
  assert.deepEqual(now.ongoing, [{ typing: '我在这儿，刚才没出声。', status: 'in progress' }]);
});

test('write receipts only move forward; forged or unsolicited reports are refused', () => {
  const core = makeCore();
  core.ingress.receive(heard());
  core.brain.queue.push(write('第一条。'), write('第二条。'), write('第三条。'));
  const w1 = core.cycle.run('quiet').commands[0]!, w2 = core.cycle.run('quiet').commands[0]!, w3 = core.cycle.run('quiet').commands[0]!;
  assert.equal(core.ingress.receive(receipt(w1, 'sent', 'UNKNOWN')).outcome, 'ADMITTED');
  assert.equal(core.ingress.receive(receipt(w1, 'sent', 'CLIENT_REPORTED_RECEIVED')).outcome, 'ADMITTED');
  assert.equal(core.ingress.receive(receipt(w1, 'unsent', null, 'stopped')).code, 'RECEIPT_REGRESSION', 'received is final');
  assert.equal(core.ingress.receive(receipt(w2, 'sent', 'UNKNOWN')).outcome, 'ADMITTED');
  assert.equal(core.ingress.receive(receipt(w2, 'unsent', null, 'stopped')).code, 'RECEIPT_REGRESSION', 'sent cannot become unsent');
  assert.equal(core.ingress.receive(receipt(w3, 'handed_over', 'UNKNOWN')).outcome, 'ADMITTED');
  assert.equal(core.ingress.receive(receipt(w3, 'unsent', null, 'tool_unavailable')).outcome, 'ADMITTED', 'handed over, then failed');
  assert.equal(core.ingress.receive(receipt({ ...w1, nonce: 'c'.repeat(32) }, 'sent', 'CLIENT_REPORTED_RECEIVED')).code, 'REPORT_NONCE');
  assert.equal(core.ingress.receive(receipt({ action: 'write-404', nonce: 'd'.repeat(32) }, 'sent', 'UNKNOWN')).code, 'UNSOLICITED_RECEIPT');
  assert.equal(core.ingress.receive(playback({ action: 'say-404', nonce: 'e'.repeat(32) }, 3, 3)).code, 'UNSOLICITED_PLAYBACK');
  const now = userJson(core.cycle.run('quiet').messages).now;
  assert.deepEqual(now.your_output, [
    { when: 'just now', you_wrote: '第一条。', state: 'sent', delivery: 'received' },
    { when: 'just now', you_wrote: '第二条。', state: 'sent', delivery: 'not confirmed yet' },
    { when: 'just now', you_wrote: '第三条。', state: 'not sent', why: 'the chat tool was not available' },
  ]);
});
