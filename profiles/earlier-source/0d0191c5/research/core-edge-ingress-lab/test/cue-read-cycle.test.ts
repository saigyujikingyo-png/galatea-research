import assert from 'node:assert/strict';
import { test } from 'node:test';
import { DEV_BYPASS } from '../src/dev-truth-ledger.ts';
import type { ReadCommand } from '../src/edge-percept-contract.ts';
import { arrival, heard, makeCore, memoryStores, readItem, readResult, say, userJson } from './fixtures.ts';

const BODY_TEXT = '周六上午去公园散步，下午回来休息，晚上一起做饭。';
const has = (messages: readonly { content: string }[], text: string) => messages.some(m => m.content.includes(text));

test('S2-2 unread-body probe: before her READ the prompt carries the cue only; after it, what she read', () => {
  const core = makeCore();
  core.ingress.receive(arrival({ item: 'letter-1', device: 'mail', size: null }));
  core.brain.queue.push(readItem('1'));
  const first = core.cycle.run('arrival');
  const now = userJson(first.messages).now;
  assert.deepEqual(now.unread, [{ item: '1', device: 'mail', from: '小林', when: 'just now', progress: 'unread' }]);
  for (const piece of ['周六上午', '公园散步', '一起做饭']) assert.ok(!has(first.messages, piece), 'no body before reading: ' + piece);
  // Her READ becomes a read command to the body; the operator chose nothing.
  const command = first.commands[0] as ReadCommand;
  assert.deepEqual([command.kind, command.device, command.item, command.from], ['read', 'mail', 'letter-1', 0]);
  assert.equal(core.stores.reading.all()[0]?.row, 'requested');
  const total = [...BODY_TEXT].length;
  assert.equal(core.ingress.receive(readResult(command, BODY_TEXT, total)).salient, 'read');
  const row = core.stores.reading.all()[1]!;
  assert.ok(row.row === 'read' && row.units_read === total && row.read_s >= 0.4 + total / 12 - 1e-9, 'the reading cost is recorded');
  const second = core.cycle.run('read');
  assert.ok(has(second.messages, BODY_TEXT), 'the body appears only as her read result');
  assert.equal((userJson(second.messages).now.read as { took: string }[])[0]!.took, 'a few seconds');
  assert.equal(core.ingress.cues().length, 0);
});

test('S2-2: reading can be interrupted; the rest stays unread and she can continue from where she stopped', () => {
  const core = makeCore();
  core.ingress.receive(arrival());
  core.brain.queue.push(readItem('1'));
  const command = core.cycle.run('arrival').commands[0] as ReadCommand;
  core.ingress.receive(readResult(command, BODY_TEXT, 9));
  const after = core.cycle.run('read');
  const now = userJson(after.messages).now;
  assert.equal((now.unread as { progress: string }[])[0]!.progress, 'partly read');
  assert.equal((now.read as { stopped_by: string }[])[0]!.stopped_by, 'someone speaking to you');
  assert.ok(!has(after.messages, '晚上一起做饭'), 'the unread remainder is not shown');
  core.brain.queue.push(readItem('1'));
  const next = core.cycle.run('quiet').commands[0] as ReadCommand;
  assert.equal(next.from, 9);
  core.ingress.receive(readResult(next, BODY_TEXT, [...BODY_TEXT].length));
  assert.equal(core.ingress.cues().length, 0);
});

test('S2-2: text never arrives unasked: unsolicited, mismatched or forged read results are refused and keep nothing', () => {
  const core = makeCore();
  core.ingress.receive(arrival());
  assert.equal(core.ingress.receive(readResult({ action: 'read-77', nonce: 'a'.repeat(32), device: 'chat', item: 'msg-a', from: 0 }, BODY_TEXT, 4)).code,
    'READ_NOT_REQUESTED');
  core.brain.queue.push(readItem('1'));
  const command = core.cycle.run('arrival').commands[0] as ReadCommand;
  assert.equal(core.ingress.receive(readResult({ ...command, nonce: 'b'.repeat(32) }, '伪造的内容在这里', 8)).code, 'REPORT_NONCE');
  assert.ok(!JSON.stringify(core.stores.history.all()).includes('伪造'));
  assert.ok(!JSON.stringify(core.stores.history.all()).includes('周六'));
  assert.equal(core.stores.reading.all().filter(r => r.row === 'read').length, 0, 'a forged report cannot cancel her read');
});

test('should-fix 5: a refused or lost read result does not lock reading; an empty message reads as nothing', () => {
  const core = makeCore();
  core.ingress.receive(arrival({ item: 'a' })); core.ingress.receive(arrival({ item: 'b', t_arrival: 21 }));
  core.brain.queue.push(readItem('1'));
  const command = core.cycle.run('arrival').commands[0] as ReadCommand;
  // The edge's timing is off: the result is refused as too fast, but it carries her command's nonce.
  const refused = core.ingress.receive(readResult(command, BODY_TEXT, [...BODY_TEXT].length, { read_s: 0.01 }));
  assert.deepEqual([refused.code, refused.salient], ['READ_TOO_FAST', 'read']);
  // An unusable report neither proves nor disproves what the body did: her read is UNKNOWN, not "failed".
  assert.deepEqual(core.ledgers.outstanding(core.ingress.now()).map(o => [o.kind, o.status]), [['read', 'unknown']]);
  const now = userJson(core.cycle.run('read').messages).now as { read?: unknown; unread: { progress: string }[] };
  assert.equal(now.read, undefined, 'no words reached her');
  assert.deepEqual(now.unread.map(u => u.progress), ['unread', 'unread'], 'the item is still unread, and no longer "reading now"');
  core.brain.queue.push(readItem('2'));
  const second = core.cycle.run('quiet');
  assert.equal(second.record.code, null, 'reading is not locked');
  const empty = second.commands[0] as ReadCommand;
  assert.equal(core.ingress.receive(readResult(empty, '', 0, { total: 0, complete: true, interrupted_by: null })).outcome, 'ADMITTED');
  assert.deepEqual(core.ingress.cues().map(c => c.item), ['a']);
});

test('S2-2: nobody but her picks the item; a READ for an item not offered does nothing and is not redirected', () => {
  const core = makeCore();
  assert.deepEqual(Object.keys(core.cycle), ['run']);
  assert.ok(!Object.keys(core.ingress).some(k => /select|choose|pick|consider|take/iu.test(k)));
  core.ingress.receive(arrival());
  core.brain.queue.push(readItem('9'));
  const result = core.cycle.run('arrival');
  assert.equal(result.commands.length, 0);
  assert.equal(result.record.code, 'ITEM_NOT_OFFERED');
});

test('should-fix 19: an item that arrives while the model is thinking was never offered to her', () => {
  const core = makeCore();
  core.ingress.receive(arrival({ item: 'first' }));
  core.brain.queue.push(readItem('2'));
  const brain = core.brain.complete;
  (core.brain as { complete: typeof brain }).complete = (messages) => { core.ingress.receive(arrival({ item: 'during', t_arrival: 25 })); return brain(messages); };
  const result = core.cycle.run('arrival');
  assert.equal(result.record.code, 'ITEM_NOT_OFFERED');
  assert.equal(result.commands.length, 0);
});

test('should-fix 12: a failed model call changes nothing; the next moment shows the same now', () => {
  const core = makeCore();
  core.ingress.receive(heard({ content: '你在吗？', alternatives: [] }));
  core.brain.queue.push(new Error('model unavailable'));
  assert.throws(() => core.cycle.run('heard'), /model unavailable/u);
  const retry = userJson(core.cycle.run('heard').messages);
  assert.deepEqual((retry.now.heard as { heard: string }[]).map(h => h.heard), ['你在吗？']);
  assert.equal(core.stores.cycles.size(), 1);
});

test('S2-2: take-before-call survives only behind the DEV_BYPASS marker and is stamped on the cycle record', () => {
  assert.throws(() => makeCore({ devTakeBeforeCall: { marker: 'nope' as typeof DEV_BYPASS, take: () => null } }), /DEV_BYPASS_MARKER_REQUIRED/u);
  const core = makeCore({ devTakeBeforeCall: { marker: DEV_BYPASS, take: () => ({ device: 'chat', from: null, text: '直接塞进来的消息' }) } });
  const result = core.cycle.run('dev');
  assert.ok(has(result.messages, '直接塞进来的消息'));
  assert.equal(result.record.dev_bypass, 'TAKE_BEFORE_CALL');
});

test('after a restart, percepts that arrived before it but were never shown still come as "now"', () => {
  const stores = memoryStores();
  const first = makeCore({ stores });
  first.ingress.receive(heard({ content: '第一句。', alternatives: [] }));
  first.cycle.run('heard');
  first.ingress.receive(heard({ content: '第二句，在重启之前到的。', alternatives: [] }));
  const second = makeCore({ stores });
  second.brain.queue.push(say('嗯。'));
  const now = userJson(second.cycle.run('restart').messages).now;
  assert.deepEqual((now.heard as { heard: string }[]).map(h => h.heard), ['第二句，在重启之前到的。']);
});

test('prompts stay bounded: talk folds into one line, unread lists at most ten', () => {
  const core = makeCore();
  for (let i = 0; i < 3000; i++) core.ingress.receive(heard({ addressed: { value: 'other', confidence: 0.9 }, retain: 'event_only',
    content: null, confidence: null, alternatives: [], t_start: 10 + i, t_end: 10.5 + i }));
  for (let i = 0; i < 25; i++) core.ingress.receive(arrival({ item: 'm' + i, t_arrival: 3020 + i }));
  const messages = core.cycle.run('quiet').messages;
  const now = userJson(messages).now as { noticed: unknown[]; unread: { item: string }[]; other_unread: string };
  assert.ok(now.noticed.length <= 6);
  assert.deepEqual(now.unread.map(u => u.item), ['1', '2', '3', '4', '5', '21', '22', '23', '24', '25'], 'the five oldest and the five newest');
  assert.equal(now.other_unread, 'many');
  // She can pick exactly what she was shown: a hidden item is not offered, a shown one is.
  core.brain.queue.push(readItem('12'));
  assert.equal(core.cycle.run('quiet').record.code, 'ITEM_NOT_OFFERED');
  core.brain.queue.push(readItem('25'));
  assert.equal(core.cycle.run('quiet').commands[0]!.kind, 'read');
  assert.ok(messages[1]!.content.length < 8000, 'size ' + messages[1]!.content.length);
});
